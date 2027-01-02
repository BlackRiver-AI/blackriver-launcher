"""Routeur résident BlackRiver Launcher (type llama-swap).

Un seul point d'entrée OpenAI-compatible (`/v1`) devant les moteurs lourds
Halogen Flash et DeepRiver Flash :

* chargement à la demande du modèle demandé par le client ;
* un seul gros moteur à la fois (jamais Halogen et DeepRiver ensemble) ;
* file d'attente : les requêtes du même modèle partagent le moteur chaud, une
  requête pour un autre modèle attend que les requêtes en cours se terminent ;
* TTL d'inactivité : le moteur est déchargé proprement après la période idle ;
* bail GPU exclusif pour RiverFlash/Riverfield : drain des requêtes, arrêt du
  moteur possédé, vérification de la libération GTT/KFD, puis recharge
  automatique au prochain usage LLM.

Le routeur n'arrête, n'adopte et ne démarre que des moteurs possédés par le
launcher (mêmes garde-fous que la CLI et la GUI). Un conteneur ou processus
étranger n'est jamais ciblé.
"""
from __future__ import annotations

import http.client
import json
import logging
import os
import queue
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

import brlauncher_core as core
import brlauncher_gufo as gufo_mod

LOOPBACK = "127.0.0.1"
LOG = logging.getLogger("blackriver.gateway")
# Intervalle des commentaires SSE `: keepalive` envoyés pendant qu'un flux
# OpenAI attend le bail GPU, le démarrage d'un moteur ou un premier token.
GATEWAY_SSE_KEEPALIVE_S = 10.0
SSE_KEEPALIVE_BYTES = b": keepalive\n\n"
OPENAI_PATHS = (
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/responses",
    "/v1/messages",
    "/v1/messages/count_tokens",
)


class GatewayError(RuntimeError):
    """Erreur HTTP présentable au client OpenAI-compatible."""

    def __init__(self, status: int, code: str, message: str, *, retry_after: int | None = None) -> None:
        super().__init__(message)
        self.status = int(status)
        self.code = code
        self.message = message
        self.retry_after = retry_after

    def openai_body(self) -> dict[str, Any]:
        return {"error": {"message": self.message, "type": "gateway_error", "code": self.code, "param": None}}


@dataclass(frozen=True)
class ModelRoute:
    model_id: str
    engine: str  # "halogen" | "deepriver"
    key: str  # clé de variante Halogen ou id de profil DeepRiver
    label: str
    available: bool = True
    context_window: int = 0


def build_routes(cfg: dict[str, Any] | None = None) -> dict[str, ModelRoute]:
    """Construit la table modèle -> moteur (lecture seule, aucun lancement)."""
    cfg = cfg or core.load_config()
    routes: dict[str, ModelRoute] = {}
    try:
        for row in core.list_halogen(cfg):
            # Une entrée catalogue non lançable (ex. poids SelfSynth sans programme)
            # n'est jamais exposée comme modèle routable : le gateway ne doit pas
            # tenter de démarrer un moteur qui n'existe pas.
            if not row.get("launchable", True):
                continue
            routes[row["dsh_id"]] = ModelRoute(
                model_id=row["dsh_id"],
                engine="halogen",
                key=row["key"],
                label=row.get("label") or row["key"],
                available=bool(row.get("available")),
                context_window=int(core.DSH_CONTEXT_WINDOW),
            )
    except Exception:
        LOG.exception("construction des routes Halogen impossible")
    try:
        for profile in core.list_deepriver(cfg):
            routes[profile["dsh_id"]] = ModelRoute(
                model_id=profile["dsh_id"],
                engine="deepriver",
                key=profile["id"],
                label=profile.get("label") or profile["id"],
                available=bool(profile.get("available")),
                context_window=int(profile.get("context_window") or core.DSH_CONTEXT_WINDOW),
            )
    except Exception:
        LOG.exception("construction des routes DeepRiver impossible")
    try:
        for row in gufo_mod.list_variants(cfg):
            engine = "omni" if row.get("modality") == "omni" else "gufo"
            routes[row["dsh_id"]] = ModelRoute(
                model_id=row["dsh_id"],
                engine=engine,
                key=row["key"],
                label=row.get("label") or row["key"],
                available=bool(row.get("available")),
                context_window=int(row.get("context") or core.DSH_CONTEXT_WINDOW),
            )
    except Exception:
        LOG.exception("construction des routes Gufo impossible")
    # Alias historique publié par DeepRiver (start.sh / harness) : route explicite
    # vers le profil Flash par défaut.
    alias = "blackriver-deepriver-flash-1214"
    default_profile = str((cfg.get("gateway") or {}).get("default_deepriver_profile") or "flash")
    if alias not in routes:
        for route in list(routes.values()):
            if route.engine == "deepriver" and route.key == default_profile:
                routes[alias] = ModelRoute(
                    model_id=alias,
                    engine="deepriver",
                    key=default_profile,
                    label=f"{route.label} (alias {alias})",
                    available=route.available,
                    context_window=route.context_window,
                )
                break
    return routes


def _engine_probe_url(route: ModelRoute, cfg: dict[str, Any]) -> str:
    if route.engine == "gufo":
        port = int((cfg.get("gufo") or {}).get("api_port") or 8744)
    elif route.engine == "omni":
        port = int((cfg.get("gufo") or {}).get("omni_port") or 8745)
    elif route.engine == "halogen":
        port = int(cfg["halogen"].get("api_port") or 8741)
    else:
        port = int(cfg["deepriver"].get("port") or 8092)
    return f"http://127.0.0.1:{port}/v1"


class GatewaySupervisor:
    """Superviseur de cycle de vie Halogen <-> DeepRiver et bail GPU."""

    def __init__(
        self,
        cfg: dict[str, Any] | None = None,
        *,
        routes: dict[str, ModelRoute] | None = None,
        adopt: bool = True,
        adopt_lease: bool = True,
        start_halogen_fn: Callable[..., dict[str, Any]] | None = None,
        stop_halogen_fn: Callable[..., dict[str, Any]] | None = None,
        start_deepriver_fn: Callable[..., dict[str, Any]] | None = None,
        stop_deepriver_fn: Callable[..., dict[str, Any]] | None = None,
        halogen_status_fn: Callable[..., dict[str, Any]] | None = None,
        deepriver_status_fn: Callable[..., dict[str, Any]] | None = None,
        start_gufo_fn: Callable[..., dict[str, Any]] | None = None,
        stop_gufo_fn: Callable[..., dict[str, Any]] | None = None,
        gufo_status_fn: Callable[..., dict[str, Any]] | None = None,
        start_omni_fn: Callable[..., dict[str, Any]] | None = None,
        stop_omni_fn: Callable[..., dict[str, Any]] | None = None,
        omni_status_fn: Callable[..., dict[str, Any]] | None = None,
        memory_fn: Callable[[], dict[str, Any]] | None = None,
        workloads_fn: Callable[[], list[dict[str, Any]]] | None = None,
        clock_fn: Callable[[], float] | None = None,
        wait_fn: Callable[[float], None] | None = None,
        logger: Callable[[str], None] | None = None,
        preempt_fn: Callable[[str], dict[str, Any]] | None = None,
    ) -> None:
        self.cfg = cfg or core.load_config()
        self.cond = threading.Condition(threading.RLock())
        self.routes: dict[str, ModelRoute] = routes if routes is not None else build_routes(self.cfg)
        self._clock = clock_fn or time.monotonic
        self._wait = wait_fn or time.sleep
        self.phase = "idle"
        self.active: ModelRoute | None = None
        self.active_url: str | None = None
        self.in_flight = 0
        self.last_used = self._now()
        self.lease: dict[str, Any] | None = None
        self.lease_requested = False
        self.last_error = ""
        # Callback de préemption Riverfield (parquage d'une stack possédée inactive).
        self.preempt_riverfield: Callable[[str], dict[str, Any]] | None = preempt_fn
        self._llm_waiters = 0
        self._lease_waiters = 0
        self._preempting = False
        self.switching_to: str | None = None
        self.stats: dict[str, int] = {
            "requests_total": 0,
            "switches": 0,
            "evictions": 0,
            "lease_acquisitions": 0,
            "lease_rejections": 0,
        }
        self._closed = False
        self._start_halogen = start_halogen_fn or core.start_halogen
        self._stop_halogen = stop_halogen_fn or core.stop_halogen
        self._start_deepriver = start_deepriver_fn or core.deepriver_start
        self._stop_deepriver = stop_deepriver_fn or core.deepriver_stop
        self._halogen_status = halogen_status_fn or core.halogen_status
        self._deepriver_status = deepriver_status_fn or core.deepriver_status
        self._start_gufo = start_gufo_fn or gufo_mod.start
        self._stop_gufo = stop_gufo_fn or gufo_mod.stop
        self._gufo_status = gufo_status_fn or gufo_mod.status
        self._start_omni = start_omni_fn or gufo_mod.omni_start
        self._stop_omni = stop_omni_fn or gufo_mod.omni_stop
        self._omni_status = omni_status_fn or gufo_mod.omni_status
        self._memory = memory_fn or core.host_memory
        self._workloads = workloads_fn or core.kfd_workloads
        self._log = logger or LOG.info
        if adopt_lease:
            self._adopt_lease_record()
        if adopt:
            self.adopt_running()

    # -- utilitaires --------------------------------------------------------
    def _now(self) -> float:
        return float(self._clock())

    def _gw(self) -> dict[str, Any]:
        return self.cfg.get("gateway") or {}

    def _log_line(self, message: str) -> None:
        try:
            self._log(message)
        except Exception:
            pass

    def _adopt_lease_record(self) -> None:
        record = core.read_state("gateway-lease.json")
        if not isinstance(record, dict):
            return
        if record.get("state") == "active" and record.get("owner"):
            self.lease = record
            self.lease_requested = True
            self.phase = "leased"
            self._log_line(f"bail GPU existant adopté au démarrage ({record.get('owner')})")

    def _write_lease_state(self, value: dict[str, Any] | None) -> None:
        try:
            if value is None:
                core.remove_state("gateway-lease.json")
            else:
                core.write_state("gateway-lease.json", value)
        except Exception:
            LOG.exception("écriture de l'état du bail impossible")

    def adopt_running(self) -> None:
        """Adopte un moteur déjà possédé/en cours (sans le redémarrer)."""
        with self.cond:
            if self.lease:
                return
            self._adopt_running_locked()

    def _adopt_running_locked(self) -> bool:
        """Adopte un moteur launcher déjà actif (verrou `cond` requis)."""
        try:
            hal = self._halogen_status(self.cfg, query_health=False)
        except Exception:
            hal = {}
        if hal.get("owned") and hal.get("running"):
            route = self.routes.get(str(hal.get("model_id") or ""))
            if route is not None and route.engine == "halogen":
                self.active = route
                self.active_url = _engine_probe_url(route, self.cfg)
                self.phase = "ready"
                self.last_used = self._now()
                return True
        try:
            dr = self._deepriver_status(self.cfg, query_health=False)
        except Exception:
            dr = {}
        if dr.get("owned") and dr.get("running"):
            route = None
            for candidate in self.routes.values():
                if candidate.engine == "deepriver" and candidate.key == str(dr.get("profile") or ""):
                    route = candidate
                    break
            if route is not None:
                self.active = route
                self.active_url = _engine_probe_url(route, self.cfg)
                self.phase = "ready"
                self.last_used = self._now()
                return True
        try:
            gs = self._gufo_status(self.cfg, query_health=False)
        except Exception:
            gs = {}
        if gs.get("owned") and gs.get("running"):
            route = self.routes.get(str(gs.get("variant") or ""))
            if route is not None and route.engine == "gufo":
                self.active = route
                self.active_url = _engine_probe_url(route, self.cfg)
                self.phase = "ready"
                self.last_used = self._now()
                return True
        try:
            os = self._omni_status(self.cfg, query_health=False)
        except Exception:
            os = {}
        if os.get("owned") and os.get("running"):
            route = self.routes.get(str(os.get("variant") or ""))
            if route is not None and route.engine == "omni":
                self.active = route
                self.active_url = _engine_probe_url(route, self.cfg)
                self.phase = "ready"
                self.last_used = self._now()
                return True
        return False

    def refresh_routes(self) -> dict[str, ModelRoute]:
        fresh = build_routes(self.cfg)
        with self.cond:
            # Conserver les routes chargées/adoptées même si le scan est momentanément vide.
            merged = dict(fresh)
            if self.active and self.active.model_id not in merged:
                merged[self.active.model_id] = self.active
            self.routes = merged
        return self.routes

    def snapshot(self) -> dict[str, Any]:
        with self.cond:
            now = self._now()
            ttl = float(self._gw().get("idle_ttl_s") or 0)
            idle_for = now - self.last_used if self.phase == "ready" else None
            return {
                "ok": self.phase not in ("error",),
                "phase": self.phase,
                "active_model": self.active.model_id if self.active else None,
                "active_engine": self.active.engine if self.active else None,
                "active_key": self.active.key if self.active else None,
                "active_url": self.active_url,
                "in_flight": self.in_flight,
                "switching_to": self.switching_to,
                "last_error": self.last_error,
                "idle_for_s": round(idle_for, 1) if idle_for is not None else None,
                "idle_ttl_s": ttl,
                "lease": dict(self.lease) if self.lease else None,
                "lease_requested": self.lease_requested,
                "waiting_llm": self._llm_waiters,
                "waiting_lease": self._lease_waiters,
                "preempting_riverfield": self._preempting,
                "stats": dict(self.stats),
                "routes": len(self.routes),
            }

    def list_models(self, *, refresh: bool = True) -> dict[str, Any]:
        if refresh:
            self.refresh_routes()
        with self.cond:
            routes = list(self.routes.values())
            active_id = self.active.model_id if self.active else None
        data = []
        for route in sorted(routes, key=lambda item: (item.engine, item.model_id)):
            data.append({
                "id": route.model_id,
                "object": "model",
                "created": 0,
                "owned_by": "blackriver-launcher",
                "engine": route.engine,
                "label": route.label,
                "available": route.available,
                "loaded": route.model_id == active_id,
                **({"context_window": route.context_window} if route.context_window else {}),
            })
        return {"object": "list", "data": data}

    # -- moteurs ------------------------------------------------------------
    def _engine_running(self, route: ModelRoute) -> bool:
        try:
            if route.engine == "gufo":
                status = self._gufo_status(self.cfg, query_health=False)
                return bool(status.get("owned") and status.get("running") and status.get("variant") == route.key)
            if route.engine == "omni":
                status = self._omni_status(self.cfg, query_health=False)
                return bool(status.get("owned") and status.get("running") and status.get("variant") == route.key)
            if route.engine == "halogen":
                status = self._halogen_status(self.cfg, query_health=False)
                return bool(status.get("owned") and status.get("running") and status.get("model_id") == route.model_id)
            status = self._deepriver_status(self.cfg, query_health=False)
            return bool(status.get("owned") and status.get("running") and status.get("profile") == route.key)
        except Exception:
            return False

    def _stop_active_engine(self, route: ModelRoute) -> None:
        if route.engine == "gufo":
            try:
                result = self._stop_gufo(self.cfg)
            except Exception as error:
                if "Aucun conteneur" in str(error) or "Aucun" in str(error):
                    return
                raise
        elif route.engine == "omni":
            try:
                result = self._stop_omni(self.cfg)
            except Exception as error:
                if "Aucun" in str(error):
                    return
                raise
        elif route.engine == "halogen":
            try:
                result = self._stop_halogen(self.cfg)
            except Exception as error:
                if "Aucun conteneur" in str(error) or "Aucune instance" in str(error):
                    return
                raise
        else:
            try:
                result = self._stop_deepriver(self.cfg)
            except Exception as error:
                if "Aucune instance" in str(error) or "Aucun" in str(error):
                    return
                raise
        self._log_line(f"moteur arrêté ({route.engine} / {route.label}) : déjà arrêté={result.get('already_stopped', False)}")
        self._wait_gpu_released()

    def _wait_gpu_released(self) -> None:
        timeout = core.timeout_or_none(self._gw().get("gpu_release_timeout_s"))
        deadline = None if timeout is None else self._now() + timeout
        guards = self.cfg.get("guards") or {}
        gtt_headroom = float(guards.get("gtt_headroom_gib", 2.0))
        while True:
            workloads = self._workloads() or []
            mem = self._memory() or {}
            gtt_total = float(mem.get("gtt_total_gib") or 0)
            gtt_free = float(mem.get("gtt_free_gib") or 0)
            memory_ok = gtt_total <= 0 or gtt_free >= gtt_headroom
            if not workloads and memory_ok:
                return
            if deadline is not None and self._now() >= deadline:
                detail = []
                if workloads:
                    detail.append("processus GPU encore actifs : " + ", ".join(f"{row.get('pid')} {str(row.get('cmdline', ''))[:80]}" for row in workloads[:3]))
                if not memory_ok:
                    detail.append(f"GTT libre {gtt_free:.1f} GiB < marge {gtt_headroom:.1f} GiB")
                raise GatewayError(503, "gpu_not_released", "Libération GPU incomplète : " + " ; ".join(detail))
            self._wait(1.0)

    def _wait_engine_ready(
        self,
        route: ModelRoute,
        timeout: float | None,
        *,
        cancel_event: threading.Event | None = None,
    ) -> None:
        limit = core.timeout_or_none(timeout)
        deadline = None if limit is None else self._now() + limit
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise GatewayError(499, "client_disconnected", "Le client s'est déconnecté.")
            if route.engine == "gufo":
                status = self._gufo_status(self.cfg, query_health=True)
                ready = bool(status.get("owned") and status.get("running") and status.get("ready"))
                model_ok = status.get("variant") == route.key
            elif route.engine == "omni":
                status = self._omni_status(self.cfg, query_health=True)
                ready = bool(status.get("owned") and status.get("running") and status.get("ready"))
                model_ok = status.get("variant") == route.key
            elif route.engine == "halogen":
                status = self._halogen_status(self.cfg, query_health=True)
                ready = bool(status.get("owned") and status.get("running") and status.get("ready"))
                model_ok = status.get("model_present") is not False
            else:
                status = self._deepriver_status(self.cfg, query_health=True)
                ready = bool(status.get("owned") and status.get("running") and status.get("ready"))
                model_ok = status.get("profile") == route.key
            if ready and model_ok:
                return
            if deadline is not None and self._now() >= deadline:
                raise GatewayError(504, "model_load_timeout", f"Le moteur {route.engine} n'est pas prêt après {limit:.0f}s.")
            self._wait(1.5)

    def _start_engine(self, route: ModelRoute, *, cancel_event: threading.Event | None = None) -> str:
        timeout = core.timeout_or_none(self._gw().get("startup_timeout_s"))
        if route.engine == "gufo":
            result = self._start_gufo(route.key, self.cfg)
            record = result.get("record") or {}
            if record.get("variant") != route.key:
                raise GatewayError(502, "model_mismatch", "Gufo a démarré une variante inattendue.")
        elif route.engine == "omni":
            result = self._start_omni(route.key, self.cfg)
            record = result.get("record") or {}
            if record.get("variant") != route.key:
                raise GatewayError(502, "model_mismatch", "Le preset omni a démarré une variante inattendue.")
        elif route.engine == "halogen":
            result = self._start_halogen(route.key, self.cfg, require_ready=True)
            record = result.get("record") or {}
            if record.get("model_id") != route.model_id:
                raise GatewayError(502, "model_mismatch", "Halogen a démarré un modèle inattendu.")
        else:
            result = self._start_deepriver(route.key, self.cfg)
            record = result.get("record") or {}
            if record.get("profile") != route.key:
                raise GatewayError(502, "model_mismatch", "DeepRiver a démarré un profil inattendu.")
        try:
            self._wait_engine_ready(route, timeout, cancel_event=cancel_event)
        except Exception:
            # Nettoyage uniquement du moteur que le launcher vient de créer.
            try:
                self._stop_active_engine(route)
            except Exception:
                pass
            raise
        return _engine_probe_url(route, self.cfg)

    @staticmethod
    def _same_backend(a: ModelRoute | None, b: ModelRoute | None) -> bool:
        return bool(a and b and a.engine == b.engine and a.key == b.key)

    def _switch_locked_route(self, route: ModelRoute, *, cancel_event: threading.Event | None = None) -> str:
        """Préparation hors verrou : arrête l'ancien moteur possédé puis démarre le nouveau."""
        old = self.active if self.active and not self._same_backend(self.active, route) else None
        if old is not None:
            self._log_line(f"bascule {old.model_id} -> {route.model_id}")
            self._stop_active_engine(old)
        return self._start_engine(route, cancel_event=cancel_event)

    # -- requêtes LLM --------------------------------------------------------
    def validate_model(self, model_id: str) -> ModelRoute:
        """Valide le modèle demandé sans acquérir de slot ni démarrer de moteur."""
        if not model_id or not isinstance(model_id, str):
            raise GatewayError(400, "invalid_model", "Le champ 'model' est requis.")
        with self.cond:
            route = self.routes.get(model_id)
        if route is None:
            self.refresh_routes()
            with self.cond:
                route = self.routes.get(model_id)
        if route is None:
            raise GatewayError(404, "model_not_found", f"Modèle inconnu du routeur : {model_id}")
        return route

    @staticmethod
    def _check_cancel(cancel_event: threading.Event | None) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise GatewayError(499, "client_disconnected", "Le client s'est déconnecté.")

    @staticmethod
    def _wait_step(deadline: float | None, now: float) -> float:
        if deadline is None:
            return 1.0
        return min(max(deadline - now, 0.01), 1.0)

    def acquire(
        self,
        model_id: str,
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[ModelRoute, str]:
        route = self.validate_model(model_id)
        limit = core.timeout_or_none(timeout) if timeout is not None else core.timeout_or_none(self._gw().get("queue_timeout_s"))
        deadline = None if limit is None else self._now() + limit
        with self.cond:
            while True:
                self._check_cancel(cancel_event)
                if self._closed:
                    raise GatewayError(503, "gateway_closed", "Le routeur est en cours d'arrêt.")
                if self.lease or self.lease_requested:
                    self._llm_waiters += 1
                    try:
                        while self.lease or self.lease_requested:
                            self._check_cancel(cancel_event)
                            if deadline is not None and deadline - self._now() <= 0:
                                raise GatewayError(503, "gpu_leased", "GPU réservé à un rendu ou à une bascule ; réessayez plus tard.", retry_after=30)
                            self.cond.wait(self._wait_step(deadline, self._now()))
                    finally:
                        self._llm_waiters -= 1
                    continue
                # Si le routeur est au repos, adopter un moteur lancé manuellement.
                if self.phase in ("idle", "error"):
                    self._adopt_running_locked()
                if self.phase == "ready" and self._same_backend(self.active, route):
                    # Même moteur (y compris alias DeepRiver) : réutiliser le moteur chaud.
                    self._check_cancel(cancel_event)
                    self.active = route
                    self.in_flight += 1
                    self.last_used = self._now()
                    self.stats["requests_total"] += 1
                    return route, self.active_url or _engine_probe_url(route, self.cfg)
                if self.phase in ("switching", "loading", "unloading", "draining"):
                    if deadline is not None and deadline - self._now() <= 0:
                        raise GatewayError(503, "gateway_busy", "Le routeur est occupé par une bascule ; réessayez plus tard.", retry_after=10)
                    self.cond.wait(self._wait_step(deadline, self._now()))
                    continue
                if self.phase == "ready" and self.active != route and self.in_flight > 0:
                    if deadline is not None and deadline - self._now() <= 0:
                        raise GatewayError(503, "gateway_busy", "Des requêtes du modèle précédent sont encore en cours.", retry_after=5)
                    self.cond.wait(self._wait_step(deadline, self._now()))
                    continue
                # Ce thread devient le seul chargeur/basculeur.
                self.phase = "loading" if self.active is None else "switching"
                self.switching_to = model_id
                self.last_error = ""
                break

        # Hors verrou : arrêt de l'ancien moteur possédé + démarrage du nouveau.
        url: str | None = None
        error: Exception | None = None
        try:
            url = self._switch_locked_route(route, cancel_event=cancel_event)
        except Exception as exc:  # noqa: BLE001
            error = exc
        with self.cond:
            self.switching_to = None
            if error is not None:
                self.phase = "error"
                self.last_error = getattr(error, "message", None) or str(error)
                # Si la bascule a échoué après arrêt de l'ancien, il n'y a plus de moteur actif.
                if self.active is not None and not self._engine_running(self.active):
                    self.active = None
                    self.active_url = None
                self.cond.notify_all()
                raise error if isinstance(error, GatewayError) else GatewayError(503, "engine_start_failed", str(error)) from error
            assert url is not None
            self.active = route
            self.active_url = url
            self.phase = "ready"
            self.last_used = self._now()
            if cancel_event is not None and cancel_event.is_set():
                self.cond.notify_all()
                raise GatewayError(499, "client_disconnected", "Le client s'est déconnecté.")
            self.in_flight += 1
            self.stats["requests_total"] += 1
            self.stats["switches"] += 1
            self.cond.notify_all()
            return route, url

    def release(self, route: ModelRoute | None = None) -> None:
        with self.cond:
            if self.in_flight > 0:
                self.in_flight -= 1
            self.last_used = self._now()
            self.cond.notify_all()

    def invalidate_if_dead(self) -> bool:
        """Si le moteur actif a disparu (arrêt manuel), libère l'état sans le relancer."""
        with self.cond:
            if self.phase != "ready" or not self.active or self.in_flight:
                return False
            route = self.active
        if self._engine_running(route):
            return False
        with self.cond:
            if self.phase == "ready" and self.active == route and self.in_flight == 0:
                self.active = None
                self.active_url = None
                self.phase = "idle"
                self.cond.notify_all()
                return True
        return False

    # -- TTL / éviction ------------------------------------------------------
    def evict_idle_once(self) -> bool:
        ttl = float(self._gw().get("idle_ttl_s") or 0)
        if ttl <= 0:
            return False
        with self.cond:
            if self.phase != "ready" or not self.active or self.in_flight or self.lease or self.lease_requested:
                return False
            if self._now() - self.last_used < ttl:
                return False
            route = self.active
            self.phase = "unloading"
            self.switching_to = None
        try:
            self._stop_active_engine(route)
        except Exception as error:  # noqa: BLE001
            with self.cond:
                self.phase = "error"
                self.last_error = getattr(error, "message", None) or str(error)
                self.cond.notify_all()
            return False
        with self.cond:
            if self.active == route:
                self.active = None
                self.active_url = None
            self.phase = "idle"
            self.last_used = self._now()
            self.stats["evictions"] += 1
            self.cond.notify_all()
        self._log_line(f"éviction TTL : {route.model_id}")
        return True

    def ttl_tick(self) -> None:
        try:
            self.evict_idle_once()
        except Exception:
            LOG.exception("tick d'éviction TTL")
        try:
            self.invalidate_if_dead()
        except Exception:
            LOG.exception("invalidation du moteur mort")
        try:
            self._maybe_preempt_riverfield()
        except Exception:
            LOG.exception("préemption Riverfield")

    def _maybe_preempt_riverfield(self) -> bool:
        """Préempte une stack Riverfield gardée chaude si un LLM ou un bail attend.

        N'agit que sur un bail Riverfield actif et hors verrou ``cond``. Le travail
        d'arrêt (potentiellement long) s'exécute dans un thread dédié ; la boucle
        du daemon reste réactive et les ticks suivants ne relancent rien tant que
        la préemption est en cours.
        """
        callback = self.preempt_riverfield
        if callback is None:
            return False
        with self.cond:
            if self._closed or self._preempting:
                return False
            lease = self.lease
            if not lease or lease.get("owner") != "riverfield":
                return False
            if str(lease.get("state") or "") != "active":
                return False
            if self._llm_waiters <= 0 and self._lease_waiters <= 0:
                return False
            self._preempting = True
            reason = "llm_waiting" if self._llm_waiters > 0 else "lease_waiting"

        def _worker() -> None:
            try:
                result = callback(reason)
                if isinstance(result, dict) and result.get("busy"):
                    LOG.debug("préemption Riverfield différée : %s", result.get("reason") or "occupé")
                elif isinstance(result, dict) and result.get("preempted"):
                    self._log_line(f"préemption Riverfield : stack possédée parquée ({reason})")
            except Exception:
                LOG.exception("préemption Riverfield impossible")
            finally:
                with self.cond:
                    self._preempting = False
                    self.cond.notify_all()

        threading.Thread(target=_worker, name="riverfield-preempt", daemon=True).start()
        return True

    # -- bail GPU exclusif ---------------------------------------------------
    def acquire_lease(
        self,
        owner: str,
        label: str = "riverflash",
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Draine les requêtes LLM en cours, arrête le moteur possédé et bloque les LLM."""
        if not owner or not str(owner).strip():
            raise GatewayError(400, "invalid_owner", "Le champ 'owner' est requis.")
        limit = core.timeout_or_none(timeout) if timeout is not None else core.timeout_or_none(self._gw().get("lease_drain_timeout_s"))
        deadline = None if limit is None else self._now() + limit
        with self.cond:
            self._check_cancel(cancel_event)
            # Un bail déjà détenu par le même propriétaire est idempotent, sauf
            # pendant une préemption Riverfield en cours : le parcage doit finir
            # avant d'accepter une nouvelle admission au même propriétaire.
            while self.lease and self.lease.get("owner") == owner and (
                self._preempting or str(self.lease.get("state") or "") != "active"
            ):
                self._check_cancel(cancel_event)
                if deadline is not None and deadline - self._now() <= 0:
                    self.stats["lease_rejections"] += 1
                    raise GatewayError(409, "lease_busy", "Le bail GPU est en cours de transition.")
                self.cond.wait(self._wait_step(deadline, self._now()))
            if self.lease and self.lease.get("owner") == owner:
                return dict(self.lease)
            if self.lease is not None and self.lease.get("owner") != owner:
                self._lease_waiters += 1
                try:
                    while self.lease is not None and self.lease.get("owner") != owner:
                        self._check_cancel(cancel_event)
                        if deadline is not None and deadline - self._now() <= 0:
                            raise GatewayError(409, "lease_busy", "Un autre bail GPU est déjà actif.")
                        self.cond.wait(self._wait_step(deadline, self._now()))
                finally:
                    self._lease_waiters -= 1
            if self.lease and self.lease.get("owner") == owner:
                return dict(self.lease)
            self.lease_requested = True
            self.lease = {
                "owner": owner,
                "label": label,
                "state": "draining",
                "requested_at": core._now_iso(),
            }
            try:
                # Adopter un moteur lancé manuellement avant de le drainer/arrêter.
                if self.phase in ("idle", "error"):
                    self._adopt_running_locked()
                # Laisser les requêtes déjà admises se terminer.
                while True:
                    self._check_cancel(cancel_event)
                    busy_transition = self.phase in ("switching", "loading", "unloading", "draining")
                    if self.in_flight == 0 and not busy_transition:
                        break
                    if deadline is not None and deadline - self._now() <= 0:
                        self.stats["lease_rejections"] += 1
                        raise GatewayError(409, "lease_drain_timeout", f"Les requêtes LLM ne se sont pas terminées dans {limit:.0f}s.")
                    self.cond.wait(self._wait_step(deadline, self._now()))
                self._check_cancel(cancel_event)
                route = self.active
                self.phase = "draining"
                self.lease["state"] = "stopping_engine"
                self._write_lease_state(dict(self.lease))
            except Exception:
                self.lease = None
                self.lease_requested = False
                self.cond.notify_all()
                raise

        try:
            if route is not None:
                self._stop_active_engine(route)
            else:
                # Même sans moteur actif, vérifier qu'aucun processus GPU étranger ne traîne.
                self._wait_gpu_released()
        except Exception as error:  # noqa: BLE001
            with self.cond:
                self.lease = None
                self.lease_requested = False
                self.phase = "error" if self.active else "idle"
                self.last_error = getattr(error, "message", None) or str(error)
                self.stats["lease_rejections"] += 1
                self.cond.notify_all()
            self._write_lease_state(None)
            raise error if isinstance(error, GatewayError) else GatewayError(503, "lease_failed", str(error)) from error

        with self.cond:
            self.active = None
            self.active_url = None
            self.phase = "leased"
            self.lease["state"] = "active"
            self.lease["started_at"] = core._now_iso()
            self.stats["lease_acquisitions"] += 1
            snapshot = dict(self.lease)
            self._write_lease_state(snapshot)
            self.cond.notify_all()
            self._log_line(f"bail GPU accordé ({owner} / {label})")
            return snapshot

    def release_lease(self, owner: str | None = None, *, force: bool = False) -> dict[str, Any]:
        with self.cond:
            if self.lease is None:
                return {"released": False, "message": "aucun bail actif"}
            if not force and owner and self.lease.get("owner") != owner:
                raise GatewayError(409, "lease_not_owner", "Ce bail GPU appartient à un autre propriétaire.")
            if not force and not owner and self.lease.get("owner"):
                raise GatewayError(400, "missing_owner", "Le champ 'owner' est requis (ou force=true).")
            previous = dict(self.lease)
            self.lease = None
            self.lease_requested = False
            if self.phase == "leased":
                self.phase = "idle"
            self.last_used = self._now()
            self.cond.notify_all()
        self._write_lease_state(None)
        self._log_line(f"bail GPU libéré ({previous.get('owner')})")
        return {"released": True, "previous": previous}

    def lease_snapshot(self) -> dict[str, Any]:
        with self.cond:
            return {"lease": dict(self.lease) if self.lease else None, "lease_requested": self.lease_requested, "phase": self.phase}

    def close(self) -> None:
        with self.cond:
            self._closed = True
            self.cond.notify_all()


class GatewayHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], supervisor: GatewaySupervisor, daemon_info: dict[str, Any] | None = None) -> None:
        self.supervisor = supervisor
        self.daemon_info = daemon_info or {}
        super().__init__(server_address, GatewayHandler)


class GatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "BlackRiverLauncherGateway/1.0"

    @property
    def supervisor(self) -> GatewaySupervisor:
        return self.server.supervisor  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args: Any) -> None:  # silence par défaut
        return

    def _send_json(self, status: int, payload: Any, *, extra_headers: dict[str, str] | None = None) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _read_body(self, limit: int = 64 * 1024 * 1024) -> bytes:
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            chunks: list[bytes] = []
            total = 0
            while True:
                line = self.rfile.readline(65536)
                if not line:
                    break
                try:
                    size = int(line.split(b";", 1)[0].strip(), 16)
                except ValueError as error:
                    raise GatewayError(400, "invalid_chunked", "Encodage chunked invalide.") from error
                if size == 0:
                    # consommer les trailers éventuels
                    while True:
                        trailer = self.rfile.readline(65536)
                        if trailer in (b"\r\n", b"\n", b""):
                            break
                    break
                total += size
                if total > limit:
                    raise GatewayError(413, "request_too_large", "Requête trop volumineuse.")
                data = self.rfile.read(size)
                if len(data) != size:
                    raise GatewayError(400, "incomplete_body", "Corps de requête incomplet.")
                chunks.append(data)
                self.rfile.read(2)  # CRLF
            return b"".join(chunks)
        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            raise GatewayError(400, "invalid_content_length", "Content-Length invalide.")
        if length < 0 or length > limit:
            raise GatewayError(413, "request_too_large", "Requête trop volumineuse.")
        chunks = []
        remaining = length
        while remaining > 0:
            chunk = self.rfile.read(min(remaining, 1024 * 1024))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        if remaining:
            raise GatewayError(400, "incomplete_body", "Corps de requête incomplet.")
        return b"".join(chunks)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/health", "/healthz"):
            payload = self.supervisor.snapshot()
            payload["daemon"] = getattr(self.server, "daemon_info", {})
            self._send_json(200, payload)
            return
        if path == "/v1/models":
            self._send_json(200, self.supervisor.list_models(refresh=True))
            return
        if path == "/v1/models/loaded":
            snap = self.supervisor.snapshot()
            self._send_json(200, {"active": snap.get("active_model"), "engine": snap.get("active_engine")})
            return
        if path in ("/lease", "/riverfield/admission"):
            if path == "/riverfield/admission":
                # Alias d'admission Riverfield : acquiert le bail (idempotent côté riverfield).
                self._handle_lease_acquire({"owner": "riverfield", "label": "riverfield-admission"})
            else:
                self._send_json(200, self.supervisor.lease_snapshot())
            return
        self._send_json(404, GatewayError(404, "not_found", "Route inconnue.").openai_body())

    def _handle_lease_acquire(self, payload: dict[str, Any]) -> None:
        try:
            owner = str(payload.get("owner") or "").strip()
            if not owner:
                raise GatewayError(400, "missing_owner", "Le champ 'owner' est requis.")
            timeout = payload.get("timeout")
            lease = self.supervisor.acquire_lease(
                owner,
                str(payload.get("label") or "external"),
                timeout=float(timeout) if timeout is not None else None,
            )
            self._send_json(200, {"admitted": True, "lease": lease})
        except GatewayError as error:
            headers = {"Retry-After": str(error.retry_after)} if error.retry_after else None
            self._send_json(error.status, error.openai_body(), extra_headers=headers)
        except Exception as error:  # noqa: BLE001
            self._send_json(500, GatewayError(500, "lease_error", str(error)).openai_body())

    def _handle_lease_release(self, payload: dict[str, Any]) -> None:
        try:
            owner = payload.get("owner")
            force = bool(payload.get("force"))
            if not owner and not force:
                raise GatewayError(400, "missing_owner", "Le champ 'owner' est requis (ou force=true).")
            result = self.supervisor.release_lease(str(owner) if owner else None, force=force)
            self._send_json(200, result)
        except GatewayError as error:
            self._send_json(error.status, error.openai_body())
        except Exception as error:  # noqa: BLE001
            self._send_json(500, GatewayError(500, "lease_error", str(error)).openai_body())

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/lease/acquire", "/riverfield/admission"):
            try:
                body = self._read_body(1024 * 1024)
                payload = json.loads(body.decode("utf-8")) if body else {}
                if not isinstance(payload, dict):
                    raise GatewayError(400, "invalid_json", "Objet JSON attendu.")
                if path == "/riverfield/admission":
                    payload.setdefault("owner", "riverfield")
                    payload.setdefault("label", "riverfield-admission")
                self._handle_lease_acquire(payload)
            except GatewayError as error:
                self._send_json(error.status, error.openai_body())
            except Exception as error:  # noqa: BLE001
                self._send_json(400, GatewayError(400, "invalid_json", str(error)).openai_body())
            return
        if path in ("/lease/release", "/riverfield/release"):
            try:
                body = self._read_body(1024 * 1024)
                payload = json.loads(body.decode("utf-8")) if body else {}
                if not isinstance(payload, dict):
                    raise GatewayError(400, "invalid_json", "Objet JSON attendu.")
                if path == "/riverfield/release" and not payload.get("force"):
                    payload["owner"] = "riverfield"
                self._handle_lease_release(payload)
            except GatewayError as error:
                self._send_json(error.status, error.openai_body())
            except Exception as error:  # noqa: BLE001
                self._send_json(400, GatewayError(400, "invalid_json", str(error)).openai_body())
            return
        if path in OPENAI_PATHS:
            self._proxy_openai(path)
            return
        self._send_json(404, GatewayError(404, "not_found", "Route inconnue.").openai_body())

    @staticmethod
    def _sse_boundary_end(data: bytes) -> int:
        """Position de fin du dernier événement SSE complet (frontière \n\n ou \r\n\r\n)."""
        end = -1
        for marker in (b"\n\n", b"\r\n\r\n"):
            index = data.rfind(marker)
            if index >= 0:
                end = max(end, index + len(marker))
        return max(end, 0)

    @staticmethod
    def _sse_error_frame(error: GatewayError) -> bytes:
        data = json.dumps(error.openai_body(), ensure_ascii=False).encode("utf-8")
        return b"event: error\ndata: " + data + b"\n\n"

    @staticmethod
    def _upstream_error(status: int, raw: bytes) -> GatewayError:
        message = f"Le moteur a répondu HTTP {status}."
        code = "upstream_error"
        parsed: Any = None
        if raw:
            try:
                parsed = json.loads(raw.decode("utf-8", "replace"))
            except Exception:
                parsed = None
        if isinstance(parsed, dict):
            err = parsed.get("error")
            if isinstance(err, dict):
                if err.get("message"):
                    message = str(err["message"])
                if err.get("code"):
                    code = str(err["code"])
            elif isinstance(err, str) and err:
                message = err
            elif parsed.get("message"):
                message = str(parsed["message"])
        elif raw:
            text = raw.decode("utf-8", "replace").strip()
            if text:
                message += " " + text[:300]
        return GatewayError(502, code, message)

    def _write_chunk(self, data: bytes) -> None:
        if not data:
            return
        self.wfile.write(f"{len(data):X}\r\n".encode("ascii"))
        self.wfile.write(data)
        self.wfile.write(b"\r\n")
        self.wfile.flush()

    def _finish_chunked(self) -> None:
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def _proxy_openai(self, path: str) -> None:
        try:
            body = self._read_body()
            try:
                payload = json.loads(body.decode("utf-8"))
            except Exception as error:
                raise GatewayError(400, "invalid_json", f"Corps JSON invalide : {error}") from error
            model_id = payload.get("model") if isinstance(payload, dict) else None
            route = self.supervisor.validate_model(str(model_id or ""))
        except GatewayError as error:
            headers = {"Retry-After": str(error.retry_after)} if error.retry_after else None
            self._send_json(error.status, error.openai_body(), extra_headers=headers)
            return
        except Exception as error:  # noqa: BLE001
            self._send_json(500, GatewayError(500, "gateway_error", str(error)).openai_body())
            return
        if isinstance(payload, dict) and payload.get("stream") is True:
            self._proxy_openai_stream(path, body, route)
            return
        self._proxy_openai_plain(path, body, route)

    def _proxy_openai_plain(self, path: str, body: bytes, route: ModelRoute) -> None:
        try:
            route, base_url = self.supervisor.acquire(route.model_id)
        except GatewayError as error:
            headers = {"Retry-After": str(error.retry_after)} if error.retry_after else None
            self._send_json(error.status, error.openai_body(), extra_headers=headers)
            return
        except Exception as error:  # noqa: BLE001
            self._send_json(500, GatewayError(500, "gateway_error", str(error)).openai_body())
            return

        parts = urlsplit(base_url)
        upstream_path = parts.path.rstrip("/") + path[len("/v1"):]
        timeout = core.timeout_or_none((self.supervisor.cfg.get("gateway") or {}).get("request_timeout_s"))
        conn: http.client.HTTPConnection | None = None
        headers_sent = False
        try:
            conn = http.client.HTTPConnection(parts.hostname or LOOPBACK, parts.port or 80, timeout=timeout)
            req_headers = {
                "Content-Type": self.headers.get("Content-Type") or "application/json",
                "Content-Length": str(len(body)),
                "Accept": self.headers.get("Accept") or "application/json, text/event-stream",
                "Connection": "close",
            }
            if self.headers.get("Authorization"):
                req_headers["Authorization"] = self.headers["Authorization"]
            if self.headers.get("User-Agent"):
                req_headers["User-Agent"] = self.headers["User-Agent"]
            conn.request("POST", upstream_path, body=body, headers=req_headers)
            response = conn.getresponse()
            content_type = response.getheader("Content-Type") or "application/json"
            upstream_length = response.getheader("Content-Length")
            chunked = upstream_length is None
            self.send_response(response.status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            if chunked:
                self.send_header("Transfer-Encoding", "chunked")
            else:
                self.send_header("Content-Length", upstream_length)
            self.end_headers()
            headers_sent = True
            while True:
                if upstream_length is not None:
                    if response.length == 0:
                        break
                    chunk = response.read1(65536)
                else:
                    chunk = response.read1(65536)
                if not chunk:
                    break
                if chunked:
                    self.wfile.write(f"{len(chunk):X}\r\n".encode("ascii") + chunk + b"\r\n")
                else:
                    self.wfile.write(chunk)
                self.wfile.flush()
            if chunked:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            # Le client a annulé ; le moteur reste possédé et sera réutilisé/évincé par TTL.
            pass
        except Exception as error:  # noqa: BLE001
            if not headers_sent:
                try:
                    self._send_json(502, GatewayError(502, "upstream_unreachable", f"Moteur injoignable : {error}").openai_body())
                except Exception:
                    pass
            else:
                # Flux interrompu : fermer la connexion pour ne pas laisser croire à un flux complet.
                self.close_connection = True
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            self.supervisor.release(route)

    def _proxy_openai_stream(self, path: str, body: bytes, route: ModelRoute) -> None:
        """Flux OpenAI : en-têtes SSE précoces, keepalives et erreurs en événements SSE.

        Le client reçoit 200 text/event-stream dès que le modèle et le JSON sont
        validés, avant toute attente de bail/file/démarrage. Le worker acquiert le
        moteur et relaie les octets upstream ; seul le thread handler écrit au client.
        """
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self.wfile.flush()
        except OSError:
            self.close_connection = True
            return

        cancel_event = threading.Event()
        out_queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=32)
        holder: dict[str, Any] = {"conn": None}
        holder_lock = threading.Lock()

        def _put(item: dict[str, Any]) -> None:
            while not cancel_event.is_set():
                try:
                    out_queue.put(item, timeout=0.5)
                    return
                except queue.Full:
                    continue

        def _close_upstream() -> None:
            with holder_lock:
                conn_obj = holder.get("conn")
                holder["conn"] = None
            if conn_obj is not None:
                # shutdown() réveille un getresponse()/read() bloqué même quand
                # le timeout socket est illimité (None) ; sans lui, le worker
                # resterait bloqué et garderait in_flight/route après déconnexion.
                sock = getattr(conn_obj, "sock", None)
                if sock is not None:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                try:
                    conn_obj.close()
                except Exception:
                    pass

        def _worker() -> None:
            upstream_route: ModelRoute | None = None
            conn_obj: http.client.HTTPConnection | None = None
            try:
                upstream_route, base_url = self.supervisor.acquire(
                    route.model_id, cancel_event=cancel_event
                )
                if cancel_event.is_set():
                    return
                parts = urlsplit(base_url)
                upstream_path = parts.path.rstrip("/") + path[len("/v1"):]
                timeout = core.timeout_or_none(
                    (self.supervisor.cfg.get("gateway") or {}).get("request_timeout_s")
                )
                conn_obj = http.client.HTTPConnection(
                    parts.hostname or LOOPBACK, parts.port or 80, timeout=timeout
                )
                with holder_lock:
                    if cancel_event.is_set():
                        return
                    holder["conn"] = conn_obj
                req_headers = {
                    "Content-Type": self.headers.get("Content-Type") or "application/json",
                    "Content-Length": str(len(body)),
                    "Accept": self.headers.get("Accept") or "text/event-stream",
                    "Connection": "close",
                }
                auth_header = self.headers.get("Authorization")
                if auth_header:
                    req_headers["Authorization"] = auth_header
                user_agent = self.headers.get("User-Agent")
                if user_agent:
                    req_headers["User-Agent"] = user_agent
                conn_obj.request("POST", upstream_path, body=body, headers=req_headers)
                response = conn_obj.getresponse()
                if response.status < 200 or response.status >= 300:
                    raw = response.read(65536)
                    _put({"type": "error", "error": self._upstream_error(response.status, raw)})
                    return
                while not cancel_event.is_set():
                    chunk = response.read1(65536)
                    if not chunk:
                        break
                    _put({"type": "data", "data": chunk})
                if not cancel_event.is_set():
                    _put({"type": "end"})
            except GatewayError as error:
                if not cancel_event.is_set():
                    _put({"type": "error", "error": error})
            except Exception as error:  # noqa: BLE001
                if not cancel_event.is_set():
                    _put({
                        "type": "error",
                        "error": GatewayError(502, "upstream_unreachable", f"Moteur injoignable : {error}"),
                    })
            finally:
                with holder_lock:
                    if holder.get("conn") is conn_obj:
                        holder["conn"] = None
                if conn_obj is not None:
                    try:
                        conn_obj.close()
                    except Exception:
                        pass
                if upstream_route is not None:
                    self.supervisor.release(upstream_route)

        worker = threading.Thread(target=_worker, name="gateway-sse-worker", daemon=True)
        worker.start()
        completed = False
        pending = b""
        interval = max(0.02, float(GATEWAY_SSE_KEEPALIVE_S))
        try:
            # Un premier commentaire force l'émission immédiate des en-têtes et amorce le flux.
            self._write_chunk(SSE_KEEPALIVE_BYTES)
            while True:
                try:
                    item = out_queue.get(timeout=interval)
                except queue.Empty:
                    self._write_chunk(SSE_KEEPALIVE_BYTES)
                    continue
                kind = item.get("type")
                if kind == "data":
                    pending += item.get("data") or b""
                    cut = self._sse_boundary_end(pending)
                    if cut:
                        self._write_chunk(pending[:cut])
                        pending = pending[cut:]
                elif kind == "end":
                    if pending:
                        self._write_chunk(pending)
                        pending = b""
                    self._finish_chunked()
                    completed = True
                    break
                elif kind == "error":
                    pending = b""
                    error = item.get("error")
                    if not isinstance(error, GatewayError):
                        error = GatewayError(502, "upstream_error", str(error or "Erreur du moteur"))
                    self._write_chunk(self._sse_error_frame(error))
                    self._finish_chunked()
                    completed = True
                    break
        except OSError:
            # Déconnexion du client (ou socket fermée) : le worker est annulé.
            pass
        finally:
            cancel_event.set()
            _close_upstream()
            if not completed:
                self.close_connection = True


def run_gateway_server(
    supervisor: GatewaySupervisor,
    host: str | None = None,
    port: int | None = None,
    daemon_info: dict[str, Any] | None = None,
) -> GatewayHTTPServer:
    gw = supervisor.cfg.get("gateway") or {}
    bind_host = host or str(gw.get("host") or LOOPBACK)
    bind_port = int(port if port is not None else (gw.get("port") or 8740))
    return GatewayHTTPServer((bind_host, bind_port), supervisor, daemon_info=daemon_info)


# ---------------------------------------------------------------------------
# Daemon unifié : gateway LLM 8740 + proxy NPU 8742 + MCP 8743
# ---------------------------------------------------------------------------

def _daemon_identity(pid: int, expected_starttime: str = "") -> tuple[bool, str, str]:
    """Vérifie qu'un PID est bien un `brlauncher gateway serve` (et non un autre processus)."""
    if not pid or pid <= 1 or not Path(f"/proc/{pid}").is_dir():
        return False, "", ""
    cmdline = core.read_proc_cmdline(pid)
    starttime = core.read_proc_starttime(pid)
    if not cmdline:
        return False, cmdline, starttime
    if expected_starttime and starttime != expected_starttime:
        return False, cmdline, starttime
    if "gateway" not in cmdline or "serve" not in cmdline:
        return False, cmdline, starttime
    if "brlauncher" not in cmdline and "brlauncher_gateway" not in cmdline:
        return False, cmdline, starttime
    return True, cmdline, starttime


def _configure_logging() -> None:
    log_path = core.state_dir() / "gateway.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger("blackriver")
    root.setLevel(logging.INFO)
    if not root.handlers:
        handler = logging.FileHandler(log_path, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        root.addHandler(handler)
        if os.environ.get("BRLAUNCHER_LOG_STDERR") or sys.stderr.isatty():
            stream = logging.StreamHandler()
            stream.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            root.addHandler(stream)
    logging.getLogger("blackriver.gateway").info("journal daemon : %s", log_path)


def serve_gateway(cfg: dict[str, Any] | None = None) -> int:
    """Boucle du daemon unifié (bloquant jusqu'à SIGTERM/SIGINT)."""
    cfg = cfg or core.load_config()
    _configure_logging()
    import brlauncher_mcp
    import brlauncher_npu
    import brlauncher_riverflash

    gw = cfg.get("gateway") or {}
    host = str(gw.get("host") or LOOPBACK)
    if host in ("0.0.0.0", ""):
        host = LOOPBACK
    port = int(gw.get("port") or 8740)
    mcp_port = int(gw.get("mcp_port") or 8743)

    supervisor = GatewaySupervisor(cfg)
    npu = brlauncher_npu.NpuManager(cfg, reload_config=True)
    npu.reconcile_startup()
    riverflash = brlauncher_riverflash.RiverFlashManager(cfg, supervisor)
    supervisor.preempt_riverfield = riverflash.preempt_for_gpu

    pid = os.getpid()
    starttime = core.read_proc_starttime(pid)
    daemon_info = {
        "pid": pid,
        "starttime": starttime,
        "started_at": core._now_iso(),
        "gateway_url": f"http://{host}:{port}",
        "mcp_url": f"http://{host}:{mcp_port}/mcp",
        "npu_port": int((cfg.get("npu") or {}).get("port") or 8742),
    }
    servers: list[tuple[str, ThreadingHTTPServer]] = []
    threads: list[threading.Thread] = []
    stop_event = threading.Event()

    def _on_signal(_signum: int, _frame: Any) -> None:
        stop_event.set()

    old_term = signal.signal(signal.SIGTERM, _on_signal)
    old_int = signal.signal(signal.SIGINT, _on_signal)
    gateway_server: GatewayHTTPServer | None = None
    npu_server: ThreadingHTTPServer | None = None
    mcp_server: ThreadingHTTPServer | None = None
    keep_lease = False
    try:
        gateway_server = run_gateway_server(supervisor, host, port, daemon_info=daemon_info)
        servers.append(("gateway", gateway_server))
        npu_server = brlauncher_npu.run_npu_server(npu, host=host, port=int((cfg.get("npu") or {}).get("port") or 8742))
        servers.append(("npu", npu_server))
        mcp_server = brlauncher_mcp.run_mcp_server(supervisor, npu, riverflash, host=host, port=mcp_port)
        servers.append(("mcp", mcp_server))

        for name, server in servers:
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.5}, name=f"brlauncher-{name}", daemon=True)
            thread.start()
            threads.append(thread)
        core.write_state("gateway.json", {
            **daemon_info,
            "host": host,
            "port": port,
            "npu_port": daemon_info["npu_port"],
            "mcp_port": mcp_port,
        })
        LOG.info("daemon prêt : LLM %s, NPU %s, MCP %s", daemon_info["gateway_url"], daemon_info["npu_port"], daemon_info["mcp_url"])
        riverflash.resume_jobs()

        last_tick = time.monotonic()
        while not stop_event.is_set():
            stop_event.wait(0.5)
            now = time.monotonic()
            if now - last_tick >= 2.0:
                last_tick = now
                try:
                    supervisor.ttl_tick()
                except Exception:
                    LOG.exception("tick superviseur")
                try:
                    npu.ttl_tick()
                except Exception:
                    LOG.exception("tick NPU")
                try:
                    riverflash.keep_warm_tick()
                except Exception:
                    LOG.exception("tick keep-warm Riverfield")
    finally:
        signal.signal(signal.SIGTERM, old_term)
        signal.signal(signal.SIGINT, old_int)
        LOG.info("arrêt du daemon demandé")
        for _name, server in servers:
            try:
                server.shutdown()
            except Exception:
                pass
        for _name, server in servers:
            try:
                server.server_close()
            except Exception:
                pass
        for thread in threads:
            try:
                thread.join(timeout=3)
            except Exception:
                pass
        keep_lease = riverflash.close()
        try:
            npu.close()
        except Exception:
            LOG.exception("arrêt du worker NPU possédé")
        if not keep_lease:
            try:
                if supervisor.lease is not None:
                    supervisor.release_lease(force=True)
                elif supervisor.phase not in ("idle",):
                    # Ne pas laisser un bail "requested" fantôme.
                    with supervisor.cond:
                        supervisor.lease_requested = False
                        if supervisor.phase in ("leased", "draining"):
                            supervisor.phase = "idle"
            except Exception:
                LOG.exception("nettoyage du bail à l'arrêt")
        supervisor.close()
        try:
            state = core.read_state("gateway.json")
            if state and int(state.get("pid") or 0) == os.getpid():
                core.remove_state("gateway.json")
        except Exception:
            pass
    return 0


def gateway_state(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """État local du daemon (state + identité PID vérifiée)."""
    cfg = cfg or core.load_config()
    record = core.read_state("gateway.json")
    out: dict[str, Any] = {
        "daemon_running": False,
        "state": record,
        "pid": None,
        "port": int((cfg.get("gateway") or {}).get("port") or 8740),
        "mcp_port": int((cfg.get("gateway") or {}).get("mcp_port") or 8743),
        "npu_port": int((cfg.get("npu") or {}).get("port") or 8742),
        "gateway_base_url": core.gateway_base_url(cfg),
        "stale_state": False,
    }
    if not record:
        return out
    pid = int(record.get("pid") or 0)
    ok, _cmdline, _start = _daemon_identity(pid, str(record.get("starttime") or ""))
    out["pid"] = pid if ok else None
    out["daemon_running"] = ok
    out["stale_state"] = not ok
    if ok:
        out["port"] = int(record.get("port") or out["port"])
        out["mcp_port"] = int(record.get("mcp_port") or out["mcp_port"])
        out["npu_port"] = int(record.get("npu_port") or out["npu_port"])
    return out


def _http_json_local(url: str, timeout: float = 1.5) -> Any:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except Exception:
        return None


def gateway_status(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Vue complète : daemon local + /health LLM + /health NPU + /health MCP."""
    cfg = cfg or core.load_config()
    state = gateway_state(cfg)
    base = core.gateway_base_url(cfg)
    host = "127.0.0.1"
    out = dict(state)
    out["llm"] = _http_json_local(f"{base}/health", 1.5) if state["daemon_running"] else None
    out["npu"] = _http_json_local(f"http://{host}:{state['npu_port']}/health", 1.5) if state["daemon_running"] else None
    out["mcp"] = _http_json_local(f"http://{host}:{state['mcp_port']}/health", 1.5) if state["daemon_running"] else None
    out["gufo"] = gufo_mod.status(cfg, query_health=False)
    out["omni"] = gufo_mod.omni_status(cfg, query_health=False)
    out["running"] = bool(state["daemon_running"] and out["llm"] is not None)
    return out


def start_gateway(cfg: dict[str, Any] | None = None, *, timeout: float = 30.0) -> dict[str, Any]:
    """Démarre le daemon unifié en arrière-plan (processus enfant possédé)."""
    cfg = cfg or core.load_config()
    status = gateway_state(cfg)
    if status["daemon_running"]:
        return {"already_running": True, **gateway_status(cfg)}
    if status["stale_state"]:
        core.remove_state("gateway.json")
    log_path = core.state_dir() / "gateway.start.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    # Vérifie les ports avant de lancer pour donner un message clair.
    for label, key, default in (("gateway", "port", 8740), ("npu", "port", 8742), ("mcp", "mcp_port", 8743)):
        port = int((cfg.get("gateway") or {}).get(key) or default) if label != "npu" else int((cfg.get("npu") or {}).get("port") or default)
        if core.port_in_use(port):
            raise core.LauncherError(f"Le port {port} ({label}) est déjà utilisé ; daemon non lancé.")
    script = str(core.launcher_dir() / "brlauncher")
    if not Path(script).is_file():
        script = str(Path(__file__).resolve().parent / "brlauncher")
    env = dict(os.environ)
    env["BRLAUNCHER_HOME"] = str(core.launcher_dir())
    with open(log_path, "ab") as out:
        process = subprocess.Popen(
            [sys.executable, script, "gateway", "serve"],
            cwd=str(core.launcher_dir()),
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env,
        )
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            tail = ""
            try:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            except Exception:
                pass
            raise core.LauncherError(f"Le daemon gateway s'est arrêté au démarrage (code {process.returncode}).\n{tail}")
        record = core.read_state("gateway.json")
        if record and int(record.get("pid") or 0) == process.pid:
            health = _http_json_local(core.gateway_base_url(cfg) + "/health", 1.0)
            if health is not None:
                return {"already_running": False, "pid": process.pid, **gateway_status(cfg)}
        time.sleep(0.25)
    try:
        process.terminate()
        process.wait(timeout=5)
    except Exception:
        pass
    raise core.LauncherError(f"Le daemon gateway n'est pas prêt après {timeout:.0f}s ; voir {log_path}")


def stop_gateway(cfg: dict[str, Any] | None = None, *, timeout: float = 30.0) -> dict[str, Any]:
    """Arrête uniquement le daemon possédé par le launcher (identité vérifiée)."""
    cfg = cfg or core.load_config()
    record = core.read_state("gateway.json")
    if not record:
        return {"stopped": False, "message": "aucun daemon gateway enregistré"}
    pid = int(record.get("pid") or 0)
    ok, cmdline, _start = _daemon_identity(pid, str(record.get("starttime") or ""))
    if not ok:
        if pid > 0 and Path(f"/proc/{pid}").is_dir():
            raise core.LauncherError(
                f"REFUS : le PID {pid} enregistré pour le daemon gateway existe mais son identité ne correspond plus ({cmdline[:120]})."
            )
        core.remove_state("gateway.json")
        return {"stopped": False, "message": "état obsolète nettoyé (processus absent)"}
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        core.remove_state("gateway.json")
        return {"stopped": False, "message": "processus déjà absent"}
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        ok_after, _, _ = _daemon_identity(pid, str(record.get("starttime") or ""))
        if not ok_after:
            try:
                state = core.read_state("gateway.json")
                if state and int(state.get("pid") or 0) == pid:
                    core.remove_state("gateway.json")
            except Exception:
                pass
            return {"stopped": True, "pid": pid, "gateway": gateway_status(cfg)}
        time.sleep(0.2)
    raise core.LauncherError(f"Le daemon gateway (pid {pid}) ne s'est pas arrêté après {timeout:.0f}s.")
