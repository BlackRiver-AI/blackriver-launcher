"""Intégration RiverFlash / Riverfield du BlackRiver Launcher.

Le launcher pilote les rendus vidéo RiverFlash via le serveur MCP local de
Freefield (`/mcp`, transport Streamable HTTP) tout en gardant le contrôle du
GPU :

- bail GPU exclusif via `GatewaySupervisor` avant tout rendu : les moteurs LLM
  possédés (Halogen/DeepRiver) sont drainés/déchargés puis les LLM restent
  bloqués jusqu'à la fin du job ;
- Freefield (`./start.sh --on-demand`) n'est démarré que s'il n'est pas déjà
  lancé ; s'il tourne déjà (instance externe), il n'est jamais arrêté ;
- s'il a été démarré par le launcher, `./stop.sh` n'est appelé que si tous les
  services en cours d'écoute sont bien ceux enregistrés par le launcher ; une
  instance ComfyUI externe attachée n'est jamais tuée (arrêt ciblé des seuls
  services possédés dans ce cas) ;
- les jobs sont persistés et repris au redémarrage du daemon.
"""
from __future__ import annotations

import copy
import http.client
import json
import logging
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import brlauncher_core as core

LOOPBACK = "127.0.0.1"
LOG = logging.getLogger("blackriver.riverflash")
PROTOCOL_VERSION = "2025-11-25"
CLIENT_INFO = {"name": "blackriver-launcher", "version": "1.0.0"}
DONE_STATUSES = ("succeeded", "failed", "canceled", "expired", "lost")
LEASE_OWNER = "riverfield"
DEFAULT_LABEL = "riverflash"
STATE_FILE = "riverflash.json"
JOBS_FILE = "riverflash-jobs.json"
MAX_HISTORY = 20
MAX_MCP_CONTENT_BYTES = 25 * 1024 * 1024
MAX_MCP_CONTENT_BLOCKS = 32
MAX_KEEP_WARM_TTL_S = 86400.0
MIN_KEEP_WARM_TTL_S = 5.0
DEFAULT_KEEP_WARM_TTL_S = 600.0
# Intervalle maximal entre deux interrogations de suivi d'un job upstream.
MAX_POLL_INTERVAL_S = 5.0
INVENTORY_TTL_S = 10.0
SECTION_ORDER = ("video", "image", "audio", "3d", "utility", "other")
H3_PROFILES = ("h3-ref2va-dwd2step-spark", "h3-fl2va-dwd2step-v8")
H3_MODEL_FILES: tuple[tuple[str, str], ...] = (
    ("diffusion_models", "minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
    ("text_encoders", "qwen3.8_27b_uncensored_heretic_w4a8_convrot_v2.safetensors"),
    ("plato_keys", "minimax_h3_32b_pk_lora_vision_qwen3.8_27b.safetensors"),
    ("plato_keys", "h3_qwen32b_token0_sink.safetensors"),
    ("vae", "minimax_h3_lynnreal_light_vae_int8_convrot.safetensors"),
    ("vae", "minimax_h3_audio_vae_fp32.safetensors"),
    ("loras", "pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors"),
    ("loras", "pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors"),
)

_inventory_cache: dict[tuple[Any, ...], tuple[float, dict[str, Any]]] = {}
_inventory_lock = threading.Lock()


def clear_inventory_cache() -> None:
    """Vide le cache d'inventaire (utile aux tests et après installation de modèles)."""
    with _inventory_lock:
        _inventory_cache.clear()

SERVICE_ENTRIES = {
    "backend": ("run-backend.sh", "infra/gateway.py"),
    "web": ("server/server.ts",),
    "mcp": ("mcp/server.ts",),
    "console": ("console/riverflash_console.py",),
}


class RiverFlashError(RuntimeError):
    """Erreur présentable de l'intégration RiverFlash."""

    def __init__(self, message: str, *, code: str = "riverflash_error", status: int = 503) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status = int(status)


# ---------------------------------------------------------------------------
# Découverte Freefield (.env, ports, binaire RiverFlash)
# ---------------------------------------------------------------------------

def _parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return values
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        values[key] = value
    return values


def _int_port(value: Any, default: int) -> int:
    try:
        port = int(str(value).strip())
        return port if 0 < port < 65536 else default
    except (TypeError, ValueError):
        return default


class FreefieldConfig:
    """Vue résolue de l'installation Freefield locale (sans exposer le token)."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        rf = cfg.get("riverflash") or {}
        self.freefield_dir = Path(str(rf.get("freefield_dir") or "~/freefield")).expanduser()
        self.env_path = self.freefield_dir / ".env"
        self.env = _parse_env_file(self.env_path)
        self.web_port = _int_port(self.env.get("PORT"), 3000)
        self.mcp_port = _int_port(self.env.get("RIVERFIELD_MCP_PORT"), 3010)
        self.console_port = _int_port(self.env.get("RIVERFIELD_CONSOLE_PORT"), 8790)
        self.log_dir = Path(
            os.environ.get("RIVERFIELD_LOG")
            or self.env.get("RIVERFIELD_LOG")
            or "/tmp/opencode/riverfield"
        ).expanduser()
        self.backend_port = self._backend_port()
        self.comfy_port = 8189
        self.proxy_port = 8190
        self._read_ports_env()
        mcp_override = str(rf.get("mcp_url") or "").strip()
        if mcp_override:
            self.mcp_url = mcp_override
        else:
            self.mcp_url = f"http://127.0.0.1:{self.mcp_port}/mcp"
        parts = urlsplit(self.mcp_url)
        self.mcp_health_url = f"{parts.scheme or 'http'}://{parts.netloc}/health"
        self.token_present = bool(self.env.get("RIVERFIELD_TOKEN"))
        self.token = str(self.env.get("RIVERFIELD_TOKEN") or "").strip()
        self.riverflash_bin = str(self.env.get("RIVERFLASH_BIN") or "").strip()
        self.riverflash_models = str(self.env.get("RIVERFLASH_MODELS") or "").strip()
        self.riverfield_url = str(self.env.get("RIVERFIELD_URL") or f"http://127.0.0.1:{self.web_port}")
        self.comfyui_root = Path(str(rf.get("comfyui_root") or "").strip() or self._discover_comfyui_root()).expanduser()

    def _discover_comfyui_root(self) -> str:
        for value in (os.environ.get("COMFYUI_ROOT"), self.env.get("COMFYUI_ROOT")):
            if value and value.strip():
                return value.strip()
        # run-backend.sh fixe COMFY_ROOT avant de lancer le serveur ; on le lit
        # sans exécuter le script et sans supposer qu'il soit présent.
        try:
            text = (self.freefield_dir / "run-backend.sh").read_text(encoding="utf-8", errors="replace")
            match = re.search(r'^COMFY_ROOT=["\']?([^"\'\n]+)["\']?', text, re.MULTILINE)
            if match:
                return str(Path(match.group(1).strip()) / "ComfyUI")
        except OSError:
            pass
        return str(Path.home() / "comfyui-vanilla-gfx1151" / "ComfyUI")

    def _backend_port(self) -> int:
        comfy_base = str(self.env.get("COMFY_BASE_URL") or "").strip()
        if comfy_base:
            parts = urlsplit(comfy_base)
            if parts.port:
                return int(parts.port)
        return 8000

    def _read_ports_env(self) -> None:
        try:
            lines = (self.log_dir / "ports.env").read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return
        values: dict[str, str] = {}
        for line in lines:
            if "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip()
        self.backend_port = _int_port(values.get("GATEWAY_PORT"), self.backend_port)
        self.comfy_port = _int_port(values.get("COMFY_PORT"), self.comfy_port)
        self.proxy_port = _int_port(values.get("PROXY_PORT"), self.proxy_port)

    def service_ports(self) -> dict[str, int]:
        return {
            "backend": self.backend_port,
            "web": self.web_port,
            "console": self.console_port,
            "mcp": self.mcp_port,
        }

    def pid_file(self, service: str) -> Path:
        return self.log_dir / f"{service}.pid"


# ---------------------------------------------------------------------------
# Configuration Riverfield (keep-warm, arrêt après rendu, workflow par défaut)
# ---------------------------------------------------------------------------

def _clamp_keep_warm_ttl(value: Any) -> float:
    try:
        ttl = float(value)
    except (TypeError, ValueError) as error:
        raise RiverFlashError("'keep_warm_ttl_s' doit être un nombre.", code="invalid_arguments", status=400) from error
    if not math.isfinite(ttl):
        raise RiverFlashError("'keep_warm_ttl_s' doit être un nombre fini.", code="invalid_arguments", status=400)
    if ttl < MIN_KEEP_WARM_TTL_S or ttl > MAX_KEEP_WARM_TTL_S:
        raise RiverFlashError(
            f"'keep_warm_ttl_s' doit être compris entre {MIN_KEEP_WARM_TTL_S:.0f} et {MAX_KEEP_WARM_TTL_S:.0f} secondes.",
            code="invalid_arguments",
            status=400,
        )
    return ttl


def update_riverfield_config(
    cfg: dict[str, Any],
    patch: dict[str, Any],
    *,
    save: bool = False,
) -> dict[str, Any]:
    """Valide et applique un patch de configuration `riverflash` ; retourne une copie.

    Aucune écriture disque sauf `save=True` (atomique via core.save_config).
    """
    if not isinstance(patch, dict):
        raise RiverFlashError("Configuration Riverfield invalide : objet JSON attendu.", code="invalid_arguments", status=400)
    allowed = {"keep_warm", "keep_warm_ttl_s", "stop_after_render", "workflow_id"}
    unknown = sorted(set(patch) - allowed)
    if unknown:
        raise RiverFlashError(
            "Clés de configuration Riverfield non prises en charge : " + ", ".join(unknown) + ".",
            code="invalid_arguments",
            status=400,
        )
    out = copy.deepcopy(cfg)
    rf = out.setdefault("riverflash", {})
    if "keep_warm" in patch:
        if not isinstance(patch["keep_warm"], bool):
            raise RiverFlashError("'keep_warm' doit être un booléen.", code="invalid_arguments", status=400)
        rf["keep_warm"] = patch["keep_warm"]
    if "keep_warm_ttl_s" in patch:
        ttl = _clamp_keep_warm_ttl(patch["keep_warm_ttl_s"])
        rf["keep_warm_ttl_s"] = int(ttl) if ttl.is_integer() else ttl
    if "stop_after_render" in patch:
        if not isinstance(patch["stop_after_render"], bool):
            raise RiverFlashError("'stop_after_render' doit être un booléen.", code="invalid_arguments", status=400)
        rf["stop_after_render"] = patch["stop_after_render"]
    if "workflow_id" in patch:
        value = patch["workflow_id"]
        if not isinstance(value, str) or not value.strip() or len(value.strip()) > 160:
            raise RiverFlashError("'workflow_id' doit être une chaîne non vide (160 caractères maximum).", code="invalid_arguments", status=400)
        rf["workflow_id"] = value.strip()
    if save:
        core.save_config(out)
    return out


# ---------------------------------------------------------------------------
# Inventaire local des apps/modèles Riverfield (lecture seule, sans réseau)
# ---------------------------------------------------------------------------

def _model_file_candidates(root: Path, dir_name: str, file_name: str) -> list[Path]:
    name = os.path.basename(file_name)
    candidates: list[Path] = []
    if dir_name and name:
        candidates.append(root / dir_name / name)
    if file_name:
        candidates.append(root / file_name)
    if dir_name and file_name:
        candidates.append(root / dir_name / file_name)
    unique: list[Path] = []
    for candidate in candidates:
        if candidate not in unique:
            unique.append(candidate)
    return unique


def _model_present(root: Path | None, dir_name: str, file_name: str) -> bool:
    if root is None:
        return False
    for candidate in _model_file_candidates(root, dir_name, file_name):
        try:
            if candidate.is_file() and candidate.stat().st_size > 0:
                return True
        except OSError:
            continue
    return False


def _dir_mtime_ns(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0


def _build_inventory(ff: FreefieldConfig) -> dict[str, Any]:
    apps_dir = ff.freefield_dir / "apps"
    rf_root = Path(ff.riverflash_models).expanduser() if ff.riverflash_models else None
    comfy_models_root = Path(ff.comfyui_root) / "models"
    bin_path = ff.riverflash_bin
    bin_present = bool(bin_path and Path(bin_path).exists())
    key = (
        str(ff.freefield_dir),
        str(rf_root) if rf_root else "",
        str(comfy_models_root),
        str(bin_path),
        _dir_mtime_ns(apps_dir),
        _dir_mtime_ns(rf_root) if rf_root else 0,
        _dir_mtime_ns(comfy_models_root),
    )
    now = time.monotonic()
    with _inventory_lock:
        cached = _inventory_cache.get(key)
        if cached and now - cached[0] <= INVENTORY_TTL_S:
            return cached[1]

    aggregates: dict[str, dict[str, Any]] = {
        "riverflash": {
            "root": str(rf_root) if rf_root else "",
            "configured": bool(ff.riverflash_models),
            "exists": bool(rf_root and rf_root.is_dir()),
            "required": {}, "optional": {}, "missing_required": [], "missing_optional": [],
        },
        "comfyui": {
            "root": str(comfy_models_root),
            "configured": True,
            "exists": comfy_models_root.is_dir(),
            "required": {}, "optional": {}, "missing_required": [], "missing_optional": [],
        },
    }
    apps: list[dict[str, Any]] = []
    if apps_dir.is_dir():
        for manifest in sorted(apps_dir.glob("*/app.json")):
            try:
                app = json.loads(manifest.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(app, dict) or app.get("hidden"):
                continue
            app_id = str(app.get("id") or manifest.parent.name)
            section = str(app.get("section") or "other")
            rf_flag = bool(app.get("riverflash"))
            declared: list[dict[str, Any]] = [m for m in (app.get("models") or []) if isinstance(m, dict)]
            # Riverfield ajoute les fichiers H3 manquants au manifeste pour les profils H3.
            profile = ((app.get("riverflash") or {}) if isinstance(app.get("riverflash"), dict) else {}).get("profile")
            if rf_flag and profile in H3_PROFILES:
                existing = {
                    (str(m.get("dir") or ""), os.path.basename(str(m.get("file") or "")))
                    for m in declared
                }
                for dir_name, file_name in H3_MODEL_FILES:
                    if (dir_name, file_name) not in existing:
                        declared.append({"dir": dir_name, "file": f"{dir_name}/{file_name}", "phase": "encode" if dir_name == "plato_keys" else None})
                        existing.add((dir_name, file_name))
            root = rf_root if rf_flag else comfy_models_root
            bucket = aggregates["riverflash" if rf_flag else "comfyui"]
            models: list[dict[str, Any]] = []
            missing_required: list[str] = []
            missing_optional: list[str] = []
            seen: set[tuple[str, str]] = set()
            for model in declared:
                file_raw = str(model.get("file") or "").strip()
                if not file_raw:
                    continue
                dir_name = str(model.get("dir") or "").strip()
                file_name = os.path.basename(file_raw)
                dedupe_key = (dir_name, file_name)
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)
                optional = bool(model.get("optional"))
                present = _model_present(root, dir_name, file_raw)
                rel = f"{dir_name}/{file_name}" if dir_name else file_name
                row: dict[str, Any] = {
                    "dir": dir_name,
                    "file": file_name,
                    "path": rel,
                    "optional": optional,
                    "available": present,
                }
                if model.get("gb") is not None:
                    row["gb"] = model.get("gb")
                if model.get("phase"):
                    row["phase"] = model.get("phase")
                models.append(row)
                bucket["optional" if optional else "required"][rel] = bucket["optional" if optional else "required"].get(rel, True) and present
                if not present:
                    (missing_optional if optional else missing_required).append(rel)
            if rf_flag:
                ready = bool(bin_present and rf_root and rf_root.is_dir() and not missing_required)
            else:
                ready = not missing_required
            draft = bool(app.get("draft")) or str(app.get("status") or "").lower() == "draft"
            apps.append({
                "id": app_id,
                "name": str(app.get("name") or app_id),
                "section": section,
                "summary": str(app.get("summary") or "")[:400],
                "draft": draft,
                "riverflash": rf_flag,
                "ready": ready,
                "models": models,
                "missing_required": missing_required,
                "missing_optional": missing_optional,
                "models_total": len(models),
                "models_available": sum(1 for m in models if m["available"]),
            })
    apps.sort(key=lambda row: (SECTION_ORDER.index(row["section"]) if row["section"] in SECTION_ORDER else len(SECTION_ORDER), row["section"], row["id"]))
    sections: dict[str, int] = {}
    for row in apps:
        sections[row["section"]] = sections.get(row["section"], 0) + 1
    models_summary: dict[str, Any] = {}
    for name, bucket in aggregates.items():
        required_keys = list(bucket["required"].keys())
        optional_keys = list(bucket["optional"].keys())
        missing_req = sorted(k for k, present in bucket["required"].items() if not present)
        missing_opt = sorted(k for k, present in bucket["optional"].items() if not present)
        models_summary[name] = {
            "root": bucket["root"],
            "configured": bucket["configured"],
            "exists": bucket["exists"],
            "required_total": len(required_keys),
            "required_present": len(required_keys) - len(missing_req),
            "optional_total": len(optional_keys),
            "missing_required": missing_req,
            "missing_optional": missing_opt,
        }
    inventory = {
        "available": apps_dir.is_dir(),
        "apps_dir": str(apps_dir),
        "total": len(apps),
        "ready": sum(1 for row in apps if row["ready"]),
        "sections": sections,
        "apps": apps,
        "models": models_summary,
        "riverflash_bin_present": bin_present,
        "updated_at": core._now_iso(),
    }
    with _inventory_lock:
        _inventory_cache[key] = (now, inventory)
        if len(_inventory_cache) > 16:
            for old_key in sorted(_inventory_cache, key=lambda k: _inventory_cache[k][0])[:-16]:
                _inventory_cache.pop(old_key, None)
    return inventory


# ---------------------------------------------------------------------------
# Client MCP Streamable HTTP minimal (JSON + SSE)
# ---------------------------------------------------------------------------

class FreefieldMcpClient:
    """Client JSON-RPC 2.0 sur `POST /mcp` (réponses JSON ou SSE)."""

    def __init__(self, url: str, *, timeout: float | None = None) -> None:
        self.url = url
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https"):
            raise RiverFlashError(f"URL MCP Freefield invalide : {url}", code="riverflash_config")
        self.scheme = parts.scheme
        self.host = parts.hostname or LOOPBACK
        self.port = parts.port or (443 if self.scheme == "https" else 80)
        self.path = parts.path or "/mcp"
        if parts.query:
            self.path += "?" + parts.query
        self.timeout = core.timeout_or_none(timeout)
        self.initialized = False
        self.negotiated_version = ""
        self._next_id = 0

    def _request_id(self) -> int:
        self._next_id += 1
        return self._next_id

    def _post(self, payload: dict[str, Any], *, timeout: float | None = None, expect_response: bool = True) -> Any:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "Content-Length": str(len(body)),
            "Connection": "close",
        }
        if self.initialized and self.negotiated_version:
            headers["MCP-Protocol-Version"] = self.negotiated_version
        conn_cls = http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
        # Un aucun délai (None) est volontaire : soumission, suivi et rendus longs
        # ne doivent jamais être coupés par un timeout socket arbitraire.
        effective_timeout = core.timeout_or_none(timeout) if timeout is not None else self.timeout
        conn = conn_cls(self.host, self.port, timeout=effective_timeout)
        try:
            conn.request("POST", self.path, body=body, headers=headers)
            response = conn.getresponse()
            content_type = (response.getheader("Content-Type") or "").lower()
            if not expect_response:
                response.read()
                if response.status >= 400:
                    raw = ""
                    raise RiverFlashError(
                        f"MCP Freefield a refusé la notification (HTTP {response.status}) {raw}".strip(),
                        code="riverflash_mcp_error",
                    )
                return None
            request_id = payload.get("id")
            if response.status >= 400:
                raw = response.read().decode("utf-8", "replace")
                message = f"MCP Freefield : HTTP {response.status}"
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        err = parsed.get("error")
                        if isinstance(err, dict) and err.get("message"):
                            message = str(err["message"])
                        elif parsed.get("message"):
                            message = str(parsed["message"])
                except Exception:
                    if raw.strip():
                        message += " : " + raw.strip()[:300]
                raise RiverFlashError(message, code="riverflash_mcp_error", status=502)
            if "text/event-stream" in content_type:
                message_obj = self._read_sse(response, request_id)
            else:
                raw_bytes = response.read()
                if not raw_bytes.strip():
                    raise RiverFlashError("MCP Freefield a renvoyé une réponse vide.", code="riverflash_mcp_protocol", status=502)
                try:
                    message_obj = json.loads(raw_bytes.decode("utf-8"))
                except Exception as error:
                    raise RiverFlashError(f"Réponse MCP Freefield non JSON : {error}", code="riverflash_mcp_protocol", status=502) from error
            if isinstance(message_obj, list):
                message_obj = next(
                    (item for item in message_obj if isinstance(item, dict) and item.get("id") == request_id),
                    message_obj[0] if message_obj else None,
                )
            if not isinstance(message_obj, dict):
                raise RiverFlashError("Réponse MCP Freefield invalide.", code="riverflash_mcp_protocol", status=502)
            if "error" in message_obj and message_obj["error"] is not None:
                err = message_obj["error"]
                text = err.get("message") if isinstance(err, dict) else str(err)
                raise RiverFlashError(f"MCP Freefield : {text}", code="riverflash_mcp_error", status=502)
            return message_obj.get("result")
        except RiverFlashError:
            raise
        except (OSError, http.client.HTTPException) as error:
            raise RiverFlashError(
                f"Serveur MCP Freefield injoignable ({self.url}) : {error}",
                code="riverflash_mcp_unreachable",
                status=503,
            ) from error
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def _read_sse(self, response: http.client.HTTPResponse, request_id: Any) -> Any:
        data_lines: list[str] = []
        total = 0
        while True:
            line = response.readline()
            if not line:
                break
            total += len(line)
            if total > 16 * 1024 * 1024:
                raise RiverFlashError("Flux SSE MCP Freefield trop volumineux.", code="riverflash_mcp_protocol", status=502)
            text = line.decode("utf-8", "replace").rstrip("\r\n")
            if text == "":
                if data_lines:
                    block = "\n".join(data_lines)
                    data_lines = []
                    try:
                        obj = json.loads(block)
                    except Exception:
                        continue
                    if isinstance(obj, list):
                        for item in obj:
                            if isinstance(item, dict) and item.get("id") == request_id:
                                return item
                    elif isinstance(obj, dict) and obj.get("id") == request_id:
                        return obj
                continue
            if text.startswith(":"):
                continue
            if text.startswith("data:"):
                data_lines.append(text[5:].lstrip(" "))
        if data_lines:
            try:
                obj = json.loads("\n".join(data_lines))
                if isinstance(obj, dict) and obj.get("id") == request_id:
                    return obj
            except Exception:
                pass
        raise RiverFlashError("Flux SSE MCP Freefield sans réponse JSON-RPC correspondante.", code="riverflash_mcp_protocol", status=502)

    def initialize(self, *, timeout: float | None = None) -> dict[str, Any]:
        request_id = self._request_id()
        result = self._post(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "method": "initialize",
                "params": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": CLIENT_INFO,
                },
            },
            timeout=timeout,
        )
        if not isinstance(result, dict):
            raise RiverFlashError("Initialisation MCP Freefield invalide.", code="riverflash_mcp_protocol", status=502)
        negotiated = str(result.get("protocolVersion") or PROTOCOL_VERSION)
        self.negotiated_version = negotiated
        self.initialized = True
        try:
            self._post(
                {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
                timeout=timeout,
                expect_response=False,
            )
        except RiverFlashError:
            # Certains serveurs répondent 202/204 sans corps ; une notification refusée
            # n'empêche pas la suite si initialize a réussi.
            pass
        return result

    @staticmethod
    def _result_text(result: dict[str, Any]) -> str:
        content = result.get("content")
        texts: list[str] = []
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                    texts.append(item["text"])
        return "\n".join(texts)

    def _call_tool_result(self, name: str, arguments: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        request_id = self._request_id()
        result = self._post(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            },
            timeout=timeout,
        )
        if not isinstance(result, dict):
            raise RiverFlashError(f"Réponse MCP Freefield invalide pour {name}.", code="riverflash_mcp_protocol", status=502)
        if bool(result.get("isError")):
            structured = result.get("structuredContent")
            text_value = self._result_text(result)
            payload: Any = structured
            if payload is None and text_value:
                try:
                    payload = json.loads(text_value)
                except Exception:
                    payload = None
            if isinstance(payload, dict):
                message = str(payload.get("error") or payload.get("message") or text_value or f"outil {name} en erreur")
                code = str(payload.get("code") or "riverflash_mcp_tool_error")
            else:
                message = str(payload) if payload is not None else (text_value or f"outil {name} en erreur")
                code = "riverflash_mcp_tool_error"
            raise RiverFlashError(message, code=code, status=502)
        return result

    def _payload_from_result(self, result: dict[str, Any]) -> Any:
        payload: Any = result.get("structuredContent")
        if payload is None:
            text_value = self._result_text(result)
            if text_value:
                try:
                    payload = json.loads(text_value)
                except Exception:
                    payload = {"text": text_value}
        if payload is None:
            payload = {}
        return payload

    @staticmethod
    def _sanitize_content(content: Any) -> list[dict[str, Any]]:
        """Conserve les blocs MCP (image base64 + texte) avec une borne de taille."""
        if not isinstance(content, list):
            return []
        blocks: list[dict[str, Any]] = []
        total = 0
        for item in content[:MAX_MCP_CONTENT_BLOCKS]:
            if not isinstance(item, dict):
                continue
            kind = item.get("type")
            if kind == "text":
                text = item.get("text")
                if not isinstance(text, str):
                    raise RiverFlashError("Bloc texte MCP Freefield invalide.", code="riverflash_mcp_protocol", status=502)
                total += len(text.encode("utf-8"))
                if total > MAX_MCP_CONTENT_BYTES:
                    raise RiverFlashError("Contenu MCP Freefield trop volumineux.", code="riverfield_content_too_large", status=413)
                blocks.append({"type": "text", "text": text})
            elif kind == "image":
                data = item.get("data")
                mime = item.get("mimeType")
                if not isinstance(data, str) or not data or not isinstance(mime, str) or not mime:
                    raise RiverFlashError("Bloc image MCP Freefield invalide.", code="riverflash_mcp_protocol", status=502)
                # Taille décodée approximative : contrôle avant transmission.
                approx = (len(data) * 3) // 4
                total += approx
                if total > MAX_MCP_CONTENT_BYTES:
                    raise RiverFlashError(
                        f"Contenu média Riverfield trop volumineux (> {MAX_MCP_CONTENT_BYTES // (1024 * 1024)} Mo).",
                        code="riverfield_content_too_large",
                        status=413,
                    )
                blocks.append({"type": "image", "data": data, "mimeType": mime})
        return blocks

    def call_tool(self, name: str, arguments: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        result = self._call_tool_result(name, arguments, timeout=timeout)
        payload = self._payload_from_result(result)
        if not isinstance(payload, dict):
            payload = {"result": payload}
        return payload

    def call_tool_with_content(
        self, name: str, arguments: dict[str, Any], *, timeout: float | None = None
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Comme call_tool, mais conserve aussi les blocs content (images incluses)."""
        result = self._call_tool_result(name, arguments, timeout=timeout)
        payload = self._payload_from_result(result)
        if not isinstance(payload, dict):
            payload = {"result": payload}
        blocks = self._sanitize_content(result.get("content"))
        return payload, blocks


# ---------------------------------------------------------------------------
# Utilitaires processus / sockets
# ---------------------------------------------------------------------------

def _http_get_json(url: str, timeout: float = 2.5) -> Any:
    try:
        request = urllib.request.Request(url)
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if not (200 <= response.status < 300):
                return None
            raw = response.read(4 * 1024 * 1024)
        return json.loads(raw.decode("utf-8"))
    except Exception:
        return None


def _decode_json_body(raw: str) -> Any:
    if not raw.strip():
        return {}
    try:
        return json.loads(raw)
    except ValueError:
        return {"text": raw[:1000]}


def _http_post_json(
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    token: str = "",
    timeout: float = 30.0,
) -> dict[str, Any]:
    """POST JSON local sans lever : ``ok``/``status``/``body``/``error``."""
    data = json.dumps(payload or {}).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read(4 * 1024 * 1024).decode("utf-8", "replace")
            return {
                "ok": 200 <= response.status < 300,
                "status": int(response.status),
                "body": _decode_json_body(raw),
            }
    except urllib.error.HTTPError as error:
        try:
            raw = error.read(4 * 1024 * 1024).decode("utf-8", "replace")
        except Exception:
            raw = ""
        return {
            "ok": False,
            "status": int(error.code),
            "body": _decode_json_body(raw),
            "error": f"HTTP {error.code}",
        }
    except Exception as error:
        return {"ok": False, "status": 0, "body": {}, "error": str(error)}


def _port_open(port: int, host: str = LOOPBACK, timeout: float = 0.3) -> bool:
    if not (0 < int(port) < 65536):
        return False
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            return sock.connect_ex((host, int(port))) == 0
    except OSError:
        return False


def _listener_pids(port: int) -> list[int]:
    result = core.run_cmd(["ss", "-H", "-ltnp", f"sport = :{int(port)}"], timeout=4)
    if result["code"] != 0:
        return []
    pids: list[int] = []
    for match in re.finditer(r"pid=(\d+)", result.get("stdout") or ""):
        pid = int(match.group(1))
        if pid not in pids:
            pids.append(pid)
    return pids


def _ppid(pid: int) -> int:
    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        index = text.rfind(")")
        if index < 0:
            return 0
        rest = text[index + 2:].split()
        # rest[0] = state (champ 3), ppid = champ 4 -> index 1
        return int(rest[1]) if len(rest) > 1 else 0
    except (OSError, ValueError):
        return 0


def _ancestors(pid: int, depth: int = 5) -> list[int]:
    out: list[int] = []
    current = pid
    for _ in range(depth):
        parent = _ppid(current)
        if parent <= 1 or parent in out:
            break
        out.append(parent)
        current = parent
    return out


def _proc_alive(pid: int) -> bool:
    if pid <= 1 or not Path(f"/proc/{pid}").is_dir():
        return False
    try:
        state = ""
        text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        index = text.rfind(")")
        if index >= 0:
            rest = text[index + 2:].split()
            state = rest[0] if rest else ""
        return state != "Z"
    except OSError:
        return False


def _cmd_matches_service(cmdline: str, service: str, freefield_dir: str, env: dict[str, str]) -> bool:
    if not cmdline:
        return False
    tokens = SERVICE_ENTRIES.get(service, ())
    if service == "console":
        console_dir = env.get("RIVERFIELD_CONSOLE_DIR") or ""
        if console_dir and console_dir not in cmdline:
            # Le processus console tourne avec cwd = RIVERFIELD_CONSOLE_DIR et
            # l'argument console/riverflash_console.py.
            pass
    return any(token in cmdline for token in tokens)


# ---------------------------------------------------------------------------
# Gestionnaire RiverFlash
# ---------------------------------------------------------------------------

class RiverFlashManager:
    """Cycle de vie Freefield + bail GPU + jobs RiverFlash via MCP."""

    def __init__(
        self,
        cfg: dict[str, Any] | None = None,
        supervisor: Any = None,
        *,
        freefield: FreefieldConfig | None = None,
    ) -> None:
        self.cfg = cfg or core.load_config()
        self.supervisor = supervisor
        rf = self.cfg.get("riverflash") or {}
        self.ff = freefield or FreefieldConfig(self.cfg)
        self.workflow_id = str(rf.get("workflow_id") or "h3-ref2va-riverflash")
        # 0/None/négatif/non fini => illimité. Un positif reste un plafond explicite.
        self.start_timeout = core.timeout_or_none(rf.get("start_timeout_s"))
        self.job_timeout = core.timeout_or_none(rf.get("job_timeout_s"))
        self.submit_timeout = core.timeout_or_none(rf.get("submit_timeout_s"))
        self.poll_interval = max(0.2, float(rf.get("poll_interval_s") or 5.0))
        self.stop_after_render = bool(rf.get("stop_after_render", True))
        self.keep_warm = bool(rf.get("keep_warm", False))
        try:
            ttl = float(rf.get("keep_warm_ttl_s") or DEFAULT_KEEP_WARM_TTL_S)
        except (TypeError, ValueError):
            ttl = DEFAULT_KEEP_WARM_TTL_S
        if not math.isfinite(ttl):
            ttl = DEFAULT_KEEP_WARM_TTL_S
        self.keep_warm_ttl_s = max(MIN_KEEP_WARM_TTL_S, min(MAX_KEEP_WARM_TTL_S, ttl))
        self._keep_warm_until: float | None = None
        self._keep_warm_label = ""
        self._last_keep_warm_stop: dict[str, Any] | None = None
        self._lock = threading.RLock()
        self._control_lock = threading.Lock()
        self._closing = False
        self._jobs: dict[str, dict[str, Any]] = {}
        self._history: list[str] = []
        self._active: dict[str, Any] | None = None
        self._job_threads: list[threading.Thread] = []
        self._cancel_events: dict[str, threading.Event] = {}
        self._load_persisted()

    # -- persistance --------------------------------------------------------
    def _load_persisted(self) -> None:
        data = core.read_state(JOBS_FILE)
        if not isinstance(data, dict):
            return
        history = data.get("history")
        if isinstance(history, list):
            for row in history:
                if isinstance(row, dict) and isinstance(row.get("id"), str):
                    self._jobs[row["id"]] = row
                    self._history.append(row["id"])
        active = data.get("active")
        if isinstance(active, dict) and isinstance(active.get("id"), str):
            self._jobs[active["id"]] = active
            self._active = active

    def _persist_jobs_locked(self) -> None:
        try:
            history = [self._jobs[jid] for jid in self._history[-MAX_HISTORY:] if jid in self._jobs]
            core.write_state(
                JOBS_FILE,
                {
                    "active": self._active if self._active and self._active.get("status") not in DONE_STATUSES else None,
                    "history": history,
                },
            )
        except Exception:
            LOG.exception("écriture de l'état des jobs RiverFlash impossible")

    def _read_runtime(self) -> dict[str, Any] | None:
        record = core.read_state(STATE_FILE)
        return record if isinstance(record, dict) else None

    def _write_runtime(self, record: dict[str, Any] | None) -> None:
        try:
            if record is None:
                core.remove_state(STATE_FILE)
            else:
                core.write_state(STATE_FILE, record)
        except Exception:
            LOG.exception("écriture de l'état RiverFlash impossible")

    # -- statut des services ------------------------------------------------
    def _mcp_health(self) -> bool:
        payload = _http_get_json(self.ff.mcp_health_url, timeout=2.5)
        return isinstance(payload, dict) and bool(payload.get("ok"))

    def _owned_entries(self) -> dict[str, dict[str, Any]]:
        record = self._read_runtime()
        if not record or not record.get("owned"):
            return {}
        pids = record.get("pids")
        if not isinstance(pids, dict):
            return {}
        out: dict[str, dict[str, Any]] = {}
        for service, entry in pids.items():
            if not isinstance(entry, dict):
                continue
            try:
                pid = int(entry.get("pid") or 0)
            except (TypeError, ValueError):
                continue
            if pid > 1:
                out[str(service)] = {"pid": pid, "starttime": str(entry.get("starttime") or "")}
        return out

    def _entry_alive(self, entry: dict[str, Any]) -> bool:
        pid = int(entry.get("pid") or 0)
        if not _proc_alive(pid):
            return False
        expected = str(entry.get("starttime") or "")
        return not expected or core.read_proc_starttime(pid) == expected

    def _listener_owned(self, pid: int, owned: dict[str, dict[str, Any]]) -> bool:
        alive = {name: entry for name, entry in owned.items() if self._entry_alive(entry)}
        for name, entry in alive.items():
            if entry["pid"] == pid:
                return True
        for ancestor in _ancestors(pid):
            if any(entry["pid"] == ancestor for entry in alive.values()):
                return True
        return False

    def _service_status(self) -> dict[str, Any]:
        owned = self._owned_entries()
        services: dict[str, Any] = {}
        any_listening = False
        all_owned = bool(owned)
        for name, port in self.ff.service_ports().items():
            pids = _listener_pids(port)
            listening = bool(pids) or _port_open(port)
            if listening:
                any_listening = True
            svc_owned = bool(owned) and all(self._listener_owned(pid, owned) for pid in pids) if pids else (not listening)
            if pids:
                all_owned = all_owned and svc_owned
            services[name] = {
                "port": port,
                "listening": listening,
                "listeners": pids,
                "owned": bool(owned) and svc_owned and (listening or bool(pids)),
            }
        mcp_ok = self._mcp_health()
        owned_running = bool(owned and any_listening and all_owned)
        return {
            "services": services,
            "any_listening": any_listening,
            "mcp_ok": mcp_ok,
            "owned": owned_running,
            "external": bool(any_listening and not owned_running),
            "owned_entries": owned,
        }

    # -- possession Freefield ----------------------------------------------
    def _read_pid_file(self, service: str) -> int:
        try:
            raw = self.ff.pid_file(service).read_text(encoding="utf-8", errors="replace").strip()
            return int(raw.splitlines()[0].strip())
        except Exception:
            return 0

    def _collect_owned_pids(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for service in SERVICE_ENTRIES:
            pid = self._read_pid_file(service)
            if pid > 1 and _proc_alive(pid):
                out[service] = {"pid": pid, "starttime": core.read_proc_starttime(pid)}
        # Repli : si un pid file manque, utiliser le listener lorsque le service
        # vient d'être démarré par start.sh.
        for service, port in self.ff.service_ports().items():
            if service in out:
                continue
            for pid in _listener_pids(port):
                if _proc_alive(pid):
                    out[service] = {"pid": pid, "starttime": core.read_proc_starttime(pid)}
                    break
        return out

    def _record_ownership(self, pids: dict[str, dict[str, Any]], *, external_comfy: bool, method: str) -> None:
        record = {
            "owned": True,
            "starting": False,
            "freefield_dir": str(self.ff.freefield_dir),
            "mcp_url": self.ff.mcp_url,
            "started_at": core._now_iso(),
            "daemon_pid": os.getpid(),
            "pids": pids,
            "ports": self.ff.service_ports(),
            "external_comfy_at_start": bool(external_comfy),
            "tokens": {
                "env_path": str(self.ff.env_path),
                "riverflash_bin": self.ff.riverflash_bin,
            },
        }
        previous = self._read_runtime()
        if previous and previous.get("run_method"):
            record["run_method"] = previous.get("run_method")
        record["run_method"] = method
        self._write_runtime(record)

    def _clear_ownership(self) -> None:
        record = self._read_runtime()
        if record and record.get("owned"):
            self._write_runtime(None)
        elif record is None:
            pass
        else:
            self._write_runtime(None)

    def _start_owned(self) -> dict[str, Any]:
        freefield_dir = self.ff.freefield_dir
        start_script = freefield_dir / "start.sh"
        if not start_script.is_file():
            raise RiverFlashError(
                f"Script Freefield introuvable : {start_script}",
                code="riverflash_not_installed",
                status=503,
            )
        external_comfy = _port_open(self.ff.comfy_port)
        self._write_runtime(
            {
                "owned": True,
                "starting": True,
                "freefield_dir": str(freefield_dir),
                "mcp_url": self.ff.mcp_url,
                "started_at": core._now_iso(),
                "daemon_pid": os.getpid(),
                "pids": self._collect_owned_pids(),
                "ports": self.ff.service_ports(),
                "external_comfy_at_start": external_comfy,
                "run_method": "start.sh --on-demand",
            }
        )
        env = dict(os.environ)
        if "RIVERFIELD_LOG" not in env:
            env["RIVERFIELD_LOG"] = str(self.ff.log_dir)
        # Le backend Freefield acquiert le bail GPU auprès du gateway BlackRiver
        # avant chaque admission de rendu (préemption transparente des LLM).
        env["BLACKRIVER_GATEWAY_URL"] = core.gateway_base_url(self.cfg)
        output_path = core.state_dir() / "riverflash-start.log"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        started_at = time.time()
        output_text = ""
        try:
            with open(output_path, "ab") as log_handle:
                process = subprocess.Popen(
                    ["./start.sh", "--on-demand"],
                    cwd=str(freefield_dir),
                    stdin=subprocess.DEVNULL,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    env=env,
                )
                if self._closing:
                    raise RiverFlashError("Le service RiverFlash s'arrête pendant le démarrage Freefield.", code="riverflash_closing", status=503)
                try:
                    # timeout=None (config illimitée) attend la fin réelle de start.sh
                    # sans jamais interrompre un démarrage long.
                    returncode = process.wait(timeout=self.start_timeout)
                except subprocess.TimeoutExpired as error:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except Exception:
                        try:
                            process.terminate()
                        except Exception:
                            pass
                    try:
                        process.wait(timeout=5)
                    except Exception:
                        pass
                    raise RiverFlashError(
                        f"Le démarrage Freefield n'a pas abouti en {self.start_timeout or 0:.0f}s ; voir {output_path}",
                        code="riverflash_start_timeout",
                        status=504,
                    ) from error
            try:
                output_text = output_path.read_text(encoding="utf-8", errors="replace")[-3000:]
            except OSError:
                output_text = ""
            if returncode != 0:
                raise RiverFlashError(
                    f"./start.sh --on-demand a échoué (code {returncode}) : {core._tail(output_text, 1200)}",
                    code="riverflash_start_failed",
                    status=503,
                )
            # Attendre que le MCP réponde (start.sh vérifie déjà chaque service).
            # Plafond = start_timeout configuré (None => illimité jusqu'à fermeture).
            health_deadline = None if self.start_timeout is None else time.time() + self.start_timeout
            while not self._mcp_health():
                if self._closing:
                    raise RiverFlashError("Le service RiverFlash s'arrête pendant le démarrage Freefield.", code="riverflash_closing", status=503)
                if health_deadline is not None and time.time() >= health_deadline:
                    break
                time.sleep(0.25)
            pids = self._collect_owned_pids()
            if not pids:
                raise RiverFlashError(
                    "Freefield démarré mais aucun PID de service possédé n'a été identifié.",
                    code="riverflash_ownership_missing",
                    status=503,
                )
            self._record_ownership(pids, external_comfy=external_comfy, method="start.sh --on-demand")
            LOG.info(
                "Freefield démarré par le launcher (%.1fs) : %s",
                time.time() - started_at,
                ", ".join(f"{name}={entry['pid']}" for name, entry in pids.items()),
            )
            return {"owned": True, "started": True, "pids": pids, "output": core._tail(output_text, 1200)}
        except RiverFlashError:
            self._cleanup_failed_start(external_comfy)
            raise
        except Exception as error:
            self._cleanup_failed_start(external_comfy)
            raise RiverFlashError(f"Échec du démarrage Freefield : {error}", code="riverflash_start_failed") from error

    def _cleanup_failed_start(self, external_comfy: bool) -> None:
        """Un start.sh échoué peut avoir laissé des services possédés : les arrêter."""
        try:
            st = self._service_status()
            if not st["any_listening"]:
                self._clear_ownership()
                return
            if not any(self._entry_alive(e) for e in (self._read_runtime() or {}).get("pids", {}).values()):
                return
            pids = self._collect_owned_pids()
            if pids:
                self._write_runtime(
                    {
                        "owned": True,
                        "starting": False,
                        "freefield_dir": str(self.ff.freefield_dir),
                        "mcp_url": self.ff.mcp_url,
                        "started_at": core._now_iso(),
                        "daemon_pid": os.getpid(),
                        "pids": pids,
                        "ports": self.ff.service_ports(),
                        "external_comfy_at_start": external_comfy,
                        "run_method": "start.sh --on-demand",
                    }
                )
                self._stop_owned()
        except Exception:
            LOG.exception("nettoyage après échec de démarrage Freefield")

    def _stop_owned(self) -> dict[str, Any]:
        """Arrête Freefield seulement si l'instance en cours est bien celle du launcher."""
        record = self._read_runtime()
        owned = self._owned_entries()
        if not record or not record.get("owned") or not owned:
            return {"stopped": False, "reason": "aucune instance Freefield possédée"}
        st = self._service_status()
        if not st["any_listening"]:
            self._clear_ownership()
            return {"stopped": False, "reason": "services déjà arrêtés"}
        # Vérifier que chaque listener appartient à l'instance possédée.
        for name, svc in st["services"].items():
            if not svc["listening"]:
                continue
            pids = svc["listeners"]
            if not pids:
                # Port ouvert sans PID visible (perms) : ne pas risquer un arrêt non possédé.
                LOG.warning("port %s (%s) en écoute sans PID identifiable ; arrêt refusé", svc["port"], name)
                return {"stopped": False, "reason": f"port {svc['port']} ({name}) non attribuable"}
            for pid in pids:
                if not self._listener_owned(pid, owned):
                    LOG.warning(
                        "listener %s du port %s (%s) n'appartient pas au launcher ; arrêt refusé",
                        pid, svc["port"], name,
                    )
                    return {
                        "stopped": False,
                        "reason": f"processus externe sur le port {svc['port']} ({name}, pid {pid})",
                    }
        external_comfy = bool(record.get("external_comfy_at_start"))
        ports_env: dict[str, str] = {}
        try:
            for line in (self.ff.log_dir / "ports.env").read_text(encoding="utf-8", errors="replace").splitlines():
                if "=" in line:
                    key, value = line.split("=", 1)
                    ports_env[key.strip()] = value.strip()
        except OSError:
            pass
        if ports_env.get("COMFY_EXTERNAL") == "1":
            external_comfy = True
        if external_comfy:
            # stop.sh arrêterait aussi le ComfyUI attaché (non possédé) : arrêt ciblé
            # des seuls processus enregistrés par le launcher.
            result = self._stop_owned_targeted(owned)
            return result
        stop_script = self.ff.freefield_dir / "stop.sh"
        if not stop_script.is_file():
            return self._stop_owned_targeted(owned)
        log_path = core.state_dir() / "riverflash-stop.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        if "RIVERFIELD_LOG" not in env:
            env["RIVERFIELD_LOG"] = str(self.ff.log_dir)
        try:
            with open(log_path, "ab") as log_handle:
                # Pas de timeout arbitraire sur l'arrêt : stop.sh termine les
                # services possédés ; un timeout laisserait des processus actifs.
                completed = subprocess.run(
                    ["./stop.sh"],
                    cwd=str(self.ff.freefield_dir),
                    stdin=subprocess.DEVNULL,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    timeout=None,
                    env=env,
                )
            returncode = completed.returncode
        except Exception as error:
            return {"stopped": False, "reason": f"stop.sh impossible : {error}"}
        deadline = time.time() + 10.0
        while time.time() < deadline:
            if not any(_listener_pids(port) or _port_open(port) for port in self.ff.service_ports().values()):
                break
            time.sleep(0.25)
        remaining = {
            name: pids for name, pids in ((name, _listener_pids(port)) for name, port in self.ff.service_ports().items()) if pids
        }
        if remaining:
            return {
                "stopped": False,
                "reason": "services encore en écoute après stop.sh",
                "remaining": remaining,
                "returncode": returncode,
            }
        self._clear_ownership()
        LOG.info("Freefield arrêté par stop.sh (code %s)", returncode)
        return {"stopped": True, "method": "stop.sh", "returncode": returncode}

    def _stop_owned_targeted(self, owned: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """Arrête uniquement les PID enregistrés (vérifiés par starttime)."""
        stopped: list[int] = []
        errors: list[str] = []
        for name, entry in owned.items():
            if not self._entry_alive(entry):
                continue
            pid = int(entry["pid"])
            try:
                os.kill(pid, signal.SIGTERM)
                stopped.append(pid)
            except ProcessLookupError:
                continue
            except OSError as error:
                errors.append(f"{name} pid {pid}: {error}")
        deadline = time.time() + 12.0
        while time.time() < deadline:
            alive = [entry["pid"] for entry in owned.values() if self._entry_alive(entry)]
            if not alive:
                break
            time.sleep(0.25)
        alive = [entry["pid"] for entry in owned.values() if self._entry_alive(entry)]
        # Les enfants du backend (gateway) doivent aussi disparaître avec leur parent.
        remaining = {
            name: pids
            for name, pids in ((name, _listener_pids(port)) for name, port in self.ff.service_ports().items())
            if pids
        }
        if alive or remaining:
            return {
                "stopped": False,
                "reason": "processus possédés encore actifs après SIGTERM",
                "alive": alive,
                "remaining": remaining,
                "errors": errors,
            }
        self._clear_ownership()
        LOG.info("Freefield arrêté de façon ciblée (pids %s)", stopped)
        return {"stopped": True, "method": "targeted-term", "pids": stopped}

    def _ensure_running(self) -> dict[str, Any]:
        """Retourne l'état Freefield en démarrant l'instance possédée si nécessaire."""
        st = self._service_status()
        if st["mcp_ok"]:
            return {
                "owned": bool(st["owned"]),
                "started": False,
                "external": bool(not st["owned"]),
                "mcp_ok": True,
                "services": st["services"],
            }
        if st["any_listening"]:
            busy = [f"{name}:{svc['port']}" for name, svc in st["services"].items() if svc["listening"]]
            raise RiverFlashError(
                "Des services occupent déjà les ports Freefield ("
                + ", ".join(busy)
                + ") sans MCP sain ; aucune action entreprise.",
                code="riverflash_port_conflict",
                status=409,
            )
        started = self._start_owned()
        st2 = self._service_status()
        if not st2["mcp_ok"]:
            raise RiverFlashError(
                "Freefield a démarré mais le serveur MCP ne répond pas sur /health.",
                code="riverflash_mcp_unreachable",
                status=503,
            )
        return {
            "owned": True,
            "started": True,
            "external": False,
            "mcp_ok": True,
            "services": st2["services"],
            "pids": started.get("pids"),
        }

    # -- MCP ---------------------------------------------------------------
    def _new_client(self, timeout: float | None = None) -> FreefieldMcpClient:
        return FreefieldMcpClient(self.ff.mcp_url, timeout=timeout)

    def _mcp_call(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        timeout: float | None = None,
        init_timeout: float | None = None,
    ) -> dict[str, Any]:
        client = self._new_client(timeout=timeout)
        client.initialize(timeout=init_timeout if init_timeout is not None else timeout)
        return client.call_tool(name, arguments, timeout=timeout)

    def _mcp_call_with_content(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        timeout: float | None = None,
        init_timeout: float | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        client = self._new_client(timeout=timeout)
        client.initialize(timeout=init_timeout if init_timeout is not None else timeout)
        return client.call_tool_with_content(name, arguments, timeout=timeout)

    # -- keep-warm / bail / préemption --------------------------------------
    def _iso_from_epoch(self, epoch: float | None) -> str | None:
        if epoch is None:
            return None
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch))

    def _arm_keep_warm_locked(self, label: str = "") -> None:
        if not self.keep_warm:
            self._keep_warm_until = None
            return
        self._keep_warm_until = time.time() + self.keep_warm_ttl_s
        self._keep_warm_label = label or self._keep_warm_label

    def _disarm_keep_warm(self) -> None:
        with self._lock:
            self._keep_warm_until = None

    def _keep_warm_snapshot(self) -> dict[str, Any]:
        with self._lock:
            deadline = self._keep_warm_until
        now = time.time()
        remaining = max(0.0, deadline - now) if deadline is not None else None
        return {
            "enabled": bool(self.keep_warm),
            "ttl_s": self.keep_warm_ttl_s,
            "armed": deadline is not None,
            "until": self._iso_from_epoch(deadline),
            "remaining_s": round(remaining, 1) if remaining is not None else None,
            "label": self._keep_warm_label or None,
            "last_stop": copy.deepcopy(self._last_keep_warm_stop),
        }

    def _lease_owned(self) -> bool:
        if self.supervisor is None:
            return False
        try:
            lease = self.supervisor.lease_snapshot().get("lease")
        except Exception:
            return False
        return bool(isinstance(lease, dict) and lease.get("owner") == LEASE_OWNER)

    def _acquire_lease_or_raise(self, label: str) -> dict[str, Any] | None:
        if self.supervisor is None:
            return None
        try:
            return self.supervisor.acquire_lease(LEASE_OWNER, label=label)
        except Exception as error:  # noqa: BLE001
            message = getattr(error, "message", None) or str(error)
            code = getattr(error, "code", "lease_error") or "lease_error"
            raise RiverFlashError(
                f"Bail GPU refusé : {message}",
                code=str(code),
                status=getattr(error, "status", 409),
            ) from error

    def _release_lease_if_owned(self) -> None:
        if self.supervisor is None:
            return
        try:
            lease = self.supervisor.lease_snapshot().get("lease")
            if lease and lease.get("owner") == LEASE_OWNER:
                self.supervisor.release_lease(LEASE_OWNER)
        except Exception as error:  # noqa: BLE001
            LOG.warning("libération du bail GPU Riverfield impossible : %s", error)

    def success_keeps_warm(self) -> bool:
        """Le keep-warm ne s'applique qu'à une stack possédée (jamais externe) sous bail."""
        return bool(self.keep_warm and self.supervisor is not None)

    def _active_record(self) -> dict[str, Any] | None:
        with self._lock:
            if self._active is not None and self._active.get("status") not in DONE_STATUSES:
                return self._active
        return None

    def _refuse_if_big_engine_running(self) -> None:
        running: list[str] = []
        try:
            hal = core.halogen_status(self.cfg, query_health=False)
            if isinstance(hal, dict) and hal.get("running"):
                running.append("Halogen Flash")
        except Exception:
            LOG.debug("vérification Halogen impossible avant démarrage Riverfield", exc_info=True)
        try:
            dr = core.deepriver_status(self.cfg, query_health=False)
            if isinstance(dr, dict) and dr.get("running"):
                running.append("DeepRiver Flash")
        except Exception:
            LOG.debug("vérification DeepRiver impossible avant démarrage Riverfield", exc_info=True)
        if running:
            raise RiverFlashError(
                f"{', '.join(running)} utilise déjà le GPU : arrêtez-le ou démarrez le daemon gateway "
                "(bail GPU exclusif) avant de lancer Riverfield.",
                code="riverfield_gpu_busy",
                status=409,
            )

    def _run_while_running(self, label: str, func: Any) -> Any:
        """Exécute un appel MCP Freefield en démarrant/arrêtant l'instance possédée si besoin."""
        with self._lock:
            busy = self._active is not None and self._active.get("status") not in DONE_STATUSES
        with self._control_lock:
            st = self._service_status()
            started_now = False
            lease_acquired = False
            if not st["mcp_ok"]:
                if busy:
                    raise RiverFlashError(
                        "Freefield n'est pas lancé pendant le rendu actif.",
                        code="riverflash_mcp_unreachable",
                        status=503,
                    )
                if st["any_listening"]:
                    ports = [f"{name}:{svc['port']}" for name, svc in st["services"].items() if svc["listening"]]
                    raise RiverFlashError(
                        "Des services occupent déjà les ports Freefield (" + ", ".join(ports) + ") sans MCP sain ; aucune action entreprise.",
                        code="riverflash_port_conflict",
                        status=409,
                    )
                if self.supervisor is not None:
                    self._acquire_lease_or_raise(f"riverfield:{label}")
                    lease_acquired = True
                try:
                    self._ensure_running()
                except Exception:
                    if lease_acquired:
                        self._release_lease_if_owned()
                    raise
                started_now = True
            try:
                result = func()
                if self.keep_warm and not started_now and self._lease_owned():
                    # La stack possédée était déjà chaude sous bail : prolonger son TTL.
                    with self._lock:
                        self._arm_keep_warm_locked(label)
                return result
            finally:
                if started_now:
                    keep = bool(self.keep_warm and self.supervisor is not None)
                    if keep:
                        with self._lock:
                            self._arm_keep_warm_locked(label)
                    else:
                        try:
                            self._stop_owned()
                        except Exception:
                            LOG.exception("arrêt Freefield après %s", label)
                        if lease_acquired:
                            self._release_lease_if_owned()

    def _native_render_active(self, owned: dict[str, dict[str, Any]]) -> bool:
        """Détecte un rendu natif RiverFlash (rf_cli) encore enfant d'un service possédé."""
        roots = {int(entry["pid"]) for entry in owned.values() if self._entry_alive(entry)}
        if not roots:
            return False
        binaries = {"rf_cli"}
        if self.ff.riverflash_bin:
            name = os.path.basename(self.ff.riverflash_bin)
            if name:
                binaries.add(name)
        try:
            entries = list(Path("/proc").iterdir())
        except OSError:
            return False
        for entry in entries:
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            if pid in roots or not _proc_alive(pid):
                continue
            cmdline = core.read_proc_cmdline(pid)
            if not cmdline:
                continue
            first = cmdline.split(None, 1)[0]
            if os.path.basename(first) not in binaries:
                continue
            if any(ancestor in roots for ancestor in _ancestors(pid)):
                return True
        return False

    def _park_riverfield_gpu(self, owned: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """Libère le GPU Riverfield sans arrêter l'UI, le backend, le MCP ni la console.

        - un rendu natif rf_cli actif ou un travail GPU Riverfield visible par
          /api/gpu (``running``, ``scheduler_busy``, ``inference_active``) est
          détecté avant toute action → busy (jamais interrompu, ferme la fenêtre
          entre l'admission accordée et le démarrage de rf_cli) ;
        - worker ComfyUI possédé : POST backend local /riverfield/workspace-comfy ;
          un 409 signifie une file/un rendu ComfyUI actif → busy (jamais interrompu) ;
        - agent natif intégré : POST web /api/agent/runtime/unload ;
        - Halogen possédé par Riverfield : GET web /api/halogen puis POST
          /api/halogen/stop s'il est configuré (jamais un conteneur externe,
          jamais un échec silencieux : busy si l'arrêt ne peut être prouvé) ;
        - un rendu natif rf_cli actif est détecté avant toute action → busy.
        """
        if self._native_render_active(owned):
            return {"parked": False, "busy": True, "reason": "rendu natif RiverFlash actif"}
        details: dict[str, Any] = {}

        if _port_open(self.ff.web_port):
            web_gpu = _http_get_json(
                f"http://127.0.0.1:{self.ff.web_port}/api/gpu", timeout=6.0
            )
            if isinstance(web_gpu, dict):
                details["web_gpu"] = {
                    "running": web_gpu.get("running"),
                    "scheduler_busy": web_gpu.get("scheduler_busy"),
                    "inference_active": web_gpu.get("inference_active"),
                    "worker_state": web_gpu.get("worker_state"),
                }
                if (bool(web_gpu.get("running")) or web_gpu.get("scheduler_busy")
                        or web_gpu.get("inference_active")):
                    return {
                        "parked": False,
                        "busy": True,
                        "reason": "rendu ou travail GPU Riverfield actif",
                        "details": details,
                    }

        backend_url = f"http://127.0.0.1:{self.ff.backend_port}/riverfield/workspace-comfy"
        response = _http_post_json(
            backend_url, {}, token=self.ff.token, timeout=35.0
        )
        details["comfyui"] = {
            "status": response.get("status"),
            "ok": bool(response.get("ok")),
        }
        if response.get("ok"):
            body = response.get("body")
            if isinstance(body, dict) and body.get("external"):
                details["comfyui"]["external"] = True
        elif response.get("status") == 409:
            return {
                "parked": False,
                "busy": True,
                "reason": "worker ComfyUI occupé (rendu ou file active)",
                "details": details,
            }
        elif response.get("status") == 0 and _port_open(self.ff.backend_port):
            return {
                "parked": False,
                "busy": True,
                "reason": f"backend local injoignable : {response.get('error')}",
                "details": details,
            }
        elif not response.get("ok") and response.get("status") != 0:
            LOG.warning(
                "parquage Riverfield : /riverfield/workspace-comfy a répondu %s",
                response.get("status"),
            )

        web_base = f"http://127.0.0.1:{self.ff.web_port}"
        response = _http_post_json(
            web_base + "/api/agent/runtime/unload", {}, timeout=30.0
        )
        details["agent"] = {
            "status": response.get("status"),
            "ok": bool(response.get("ok")),
        }
        if response.get("status") == 0 and _port_open(self.ff.web_port):
            return {
                "parked": False,
                "busy": True,
                "reason": f"serveur web injoignable (agent) : {response.get('error')}",
                "details": details,
            }
        if not response.get("ok") and response.get("status") not in (0, 404, 405):
            LOG.warning(
                "parquage Riverfield : /api/agent/runtime/unload a répondu %s",
                response.get("status"),
            )

        web_base = f"http://127.0.0.1:{self.ff.web_port}"
        if not _port_open(self.ff.web_port):
            details["halogen"] = {"skipped": True, "reason": "serveur web non démarré"}
            return {"parked": True, "busy": False, "details": details}

        halogen_state = _http_get_json(web_base + "/api/halogen", timeout=6.0)
        if isinstance(halogen_state, dict) and halogen_state.get("configured") is False:
            # Riverfield n'a aucun Halogen configuré (ex. preset Launcher hors de
            # son intégration) : aucun conteneur Riverfield ne peut détenir le GPU.
            details["halogen"] = {
                "status": 200,
                "ok": True,
                "skipped": True,
                "reason": "Halogen Riverfield non configuré",
            }
            return {"parked": True, "busy": False, "details": details}

        response = _http_post_json(
            web_base + "/api/halogen/stop", {}, timeout=130.0
        )
        details["halogen"] = {
            "status": response.get("status"),
            "ok": bool(response.get("ok")),
        }
        if response.get("ok") and isinstance(response.get("body"), dict):
            body = response["body"]
            details["halogen"]["result"] = body
            if body.get("stopped") and body.get("verifiedGone") is False:
                return {
                    "parked": False,
                    "busy": True,
                    "reason": "conteneur Halogen Riverfield encore présent",
                    "details": details,
                }
            if body.get("external"):
                details["halogen"]["external"] = True
        elif response.get("status") == 409:
            return {
                "parked": False,
                "busy": True,
                "reason": "arrêt Halogen Riverfield en cours",
                "details": details,
            }
        elif response.get("status") == 0:
            return {
                "parked": False,
                "busy": True,
                "reason": f"serveur web injoignable (Halogen) : {response.get('error')}",
                "details": details,
            }
        elif not response.get("ok") and response.get("status") not in (404, 405):
            # Ne jamais prétendre le GPU libéré si l'arrêt Halogen a échoué.
            return {
                "parked": False,
                "busy": True,
                "reason": f"arrêt Halogen Riverfield impossible (HTTP {response.get('status')})",
                "details": details,
            }
        return {"parked": True, "busy": False, "details": details}

    def preempt_for_gpu(self, reason: str = "gpu_requested") -> dict[str, Any]:
        """Parque le GPU Riverfield pour laisser passer un LLM sans arrêter la stack.

        Seul le GPU est libéré (worker ComfyUI, agent natif, Halogen possédé) :
        l'UI web, le backend, le MCP et la console restent vivants pour que le
        prochain clic Generate réacquière le bail et reparte sans Failed to fetch.
        N'attend jamais un verrou de contrôle : si une opération Riverfield est en
        cours, retourne immédiatement ``busy=True`` pour que l'appelant réessaie.
        """
        if self._active_record() is not None:
            return {"preempted": False, "busy": True, "reason": "rendu RiverFlash actif"}
        if not self._control_lock.acquire(blocking=False):
            return {"preempted": False, "busy": True, "reason": "opération Riverfield en cours"}
        try:
            if self._active_record() is not None:
                return {"preempted": False, "busy": True, "reason": "rendu RiverFlash actif"}
            st = self._service_status()
            if not st["owned"]:
                self._disarm_keep_warm()
                self._release_lease_if_owned()
                park_result = {
                    "stopped": False,
                    "reason": "instance externe non arrêtée" if st["any_listening"] else "aucune instance possédée",
                }
                return {
                    "preempted": False,
                    "busy": False,
                    "external": bool(st["external"]),
                    "reason": reason,
                    "park": park_result,
                }
            owned = self._owned_entries()
            park_result = self._park_riverfield_gpu(owned)
            if park_result.get("busy"):
                LOG.debug(
                    "parquage Riverfield différé pour le GPU (%s) : %s",
                    reason,
                    park_result.get("reason"),
                )
                return {
                    "preempted": False,
                    "busy": True,
                    "reason": park_result.get("reason") or "GPU Riverfield occupé",
                    "park": park_result,
                }
            self._disarm_keep_warm()
            self._release_lease_if_owned()
            LOG.info(
                "Riverfield parqué pour le GPU (%s) : services conservés, %s",
                reason,
                park_result.get("details"),
            )
            return {
                "preempted": True,
                "busy": False,
                "parked": True,
                "external": False,
                "reason": reason,
                "park": park_result,
            }
        finally:
            self._control_lock.release()

    def keep_warm_tick(self) -> bool:
        """Arrête l'instance possédée quand le TTL keep-warm est expiré (jamais une externe)."""
        now = time.time()
        if self._active_record() is not None:
            return False
        with self._lock:
            deadline = self._keep_warm_until
        if deadline is None:
            # Bail riverfield sans keep-warm armé : le libérer si la stack possédée a disparu.
            # Ne jamais conclure pendant un démarrage/arrêt sous verrou de contrôle : les PID
            # définitifs ne sont enregistrés qu'à la fin de start.sh, et libérer le bail en
            # pleine initialisation laisse ensuite le GPU occupé hors bail (LLM bloqués).
            if not self._lease_owned():
                return False
            if not self._control_lock.acquire(blocking=False):
                return False
            try:
                if self._active_record() is not None:
                    return False
                record = self._read_runtime()
                if isinstance(record, dict) and record.get("starting"):
                    return False
                owned = self._owned_entries()
                if not any(self._entry_alive(entry) for entry in owned.values()):
                    self._release_lease_if_owned()
            finally:
                self._control_lock.release()
            return False
        if now < deadline:
            return False
        if not self._control_lock.acquire(blocking=False):
            # Une opération Riverfield est en cours : ne pas bloquer la boucle du daemon.
            return False
        try:
            if self._active_record() is not None:
                return False
            with self._lock:
                if self._keep_warm_until is None or time.time() < self._keep_warm_until:
                    return False
            st = self._service_status()
            result: dict[str, Any]
            if st["owned"]:
                result = self._stop_owned()
            else:
                result = {"stopped": False, "reason": "aucune instance possédée"}
            if st["owned"] and not result.get("stopped"):
                with self._lock:
                    # Réessayer plus tard sans libérer le bail tant que la stack possédée tourne.
                    self._keep_warm_until = time.time() + 30.0
                LOG.warning("keep-warm Riverfield : arrêt impossible (%s), nouvelle tentative dans 30s", result.get("reason"))
                return False
            with self._lock:
                self._keep_warm_until = None
                self._last_keep_warm_stop = {
                    "at": core._now_iso(),
                    "stop": result,
                }
            self._release_lease_if_owned()
            LOG.info("keep-warm Riverfield expiré : stack possédée arrêtée (%s)", result.get("method") or result.get("reason"))
            return True
        finally:
            self._control_lock.release()

    def apply_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        next_cfg = update_riverfield_config(self.cfg, patch, save=True)
        rf = next_cfg.get("riverflash") or {}
        self.cfg = next_cfg
        self.workflow_id = str(rf.get("workflow_id") or "h3-ref2va-riverflash")
        self.start_timeout = core.timeout_or_none(rf.get("start_timeout_s"))
        self.job_timeout = core.timeout_or_none(rf.get("job_timeout_s"))
        self.submit_timeout = core.timeout_or_none(rf.get("submit_timeout_s"))
        self.stop_after_render = bool(rf.get("stop_after_render", True))
        self.keep_warm = bool(rf.get("keep_warm", False))
        try:
            ttl = float(rf.get("keep_warm_ttl_s") or DEFAULT_KEEP_WARM_TTL_S)
        except (TypeError, ValueError):
            ttl = DEFAULT_KEEP_WARM_TTL_S
        if not math.isfinite(ttl):
            ttl = DEFAULT_KEEP_WARM_TTL_S
        self.keep_warm_ttl_s = max(MIN_KEEP_WARM_TTL_S, min(MAX_KEEP_WARM_TTL_S, ttl))
        with self._lock:
            if not self.keep_warm:
                self._keep_warm_until = None
            elif self._keep_warm_until is not None:
                self._keep_warm_until = time.time() + self.keep_warm_ttl_s
        return {
            "ok": True,
            "keep_warm": self.keep_warm,
            "keep_warm_ttl_s": self.keep_warm_ttl_s,
            "stop_after_render": self.stop_after_render,
            "workflow_id": self.workflow_id,
        }

    # -- API pile / serveur de la stack possédée ----------------------------
    def urls(self) -> dict[str, str]:
        studio = self.ff.riverfield_url or f"http://127.0.0.1:{self.ff.web_port}"
        return {
            "studio": studio,
            "web": f"http://127.0.0.1:{self.ff.web_port}",
            "console": f"http://127.0.0.1:{self.ff.console_port}",
            "mcp": self.ff.mcp_url,
            "comfyui": f"http://127.0.0.1:{self.ff.comfy_port}",
        }

    def start(self, *, reason: str = "manual") -> dict[str, Any]:
        with self._control_lock:
            with self._lock:
                if self._closing:
                    raise RiverFlashError("Le service RiverFlash est en cours d'arrêt.", code="riverflash_closing", status=503)
            st = self._service_status()
            if st["mcp_ok"]:
                if st["owned"] and self.supervisor is not None:
                    self._acquire_lease_or_raise(f"riverfield:{reason}")
                with self._lock:
                    if self.keep_warm and st["owned"]:
                        self._arm_keep_warm_locked(reason)
                info = self._keep_warm_snapshot()
                return {
                    "ok": True,
                    "started": False,
                    "already_running": True,
                    "owned": bool(st["owned"]),
                    "external": bool(not st["owned"]),
                    "keep_warm_until": info.get("until"),
                    "urls": self.urls(),
                }
            if st["any_listening"]:
                ports = [f"{name}:{svc['port']}" for name, svc in st["services"].items() if svc["listening"]]
                raise RiverFlashError(
                    "Des services occupent déjà les ports Freefield (" + ", ".join(ports) + ") sans MCP sain ; aucune action entreprise.",
                    code="riverflash_port_conflict",
                    status=409,
                )
            if self.supervisor is None:
                self._refuse_if_big_engine_running()
            else:
                self._acquire_lease_or_raise(f"riverfield:{reason}")
            try:
                result = self._ensure_running()
            except Exception:
                if self.supervisor is not None:
                    self._release_lease_if_owned()
                raise
            with self._lock:
                if self.keep_warm and result.get("owned"):
                    self._arm_keep_warm_locked(reason)
            info = self._keep_warm_snapshot()
            return {
                "ok": True,
                "started": bool(result.get("started")),
                "already_running": False,
                "owned": bool(result.get("owned")),
                "external": bool(result.get("external")),
                "keep_warm_until": info.get("until"),
                "urls": self.urls(),
            }

    def stop(self, *, reason: str = "manual") -> dict[str, Any]:
        if self._active_record() is not None:
            raise RiverFlashError(
                "Un rendu RiverFlash est actif : arrêt refusé (attendez la fin ou annulez le job).",
                code="riverflash_busy",
                status=409,
            )
        with self._control_lock:
            if self._active_record() is not None:
                raise RiverFlashError(
                    "Un rendu RiverFlash est actif : arrêt refusé (attendez la fin ou annulez le job).",
                    code="riverflash_busy",
                    status=409,
                )
            st = self._service_status()
            if st["external"]:
                self._disarm_keep_warm()
                self._release_lease_if_owned()
                return {
                    "ok": True,
                    "stopped": False,
                    "external": True,
                    "reason": "instance Freefield externe (non possédée par le launcher) : elle n'est jamais arrêtée",
                }
            result = self._stop_owned()
            self._disarm_keep_warm()
            self._release_lease_if_owned()
            return {"ok": True, "external": False, **result}

    # -- parameter sanitising ----------------------------------------------
    def _build_workflow_args(self, params: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(params, dict):
            raise RiverFlashError("Paramètres de rendu invalides.", code="invalid_arguments", status=400)
        workflow_id = params.get("workflow_id") or self.workflow_id
        if not isinstance(workflow_id, str) or not workflow_id.strip() or len(workflow_id) > 160:
            raise RiverFlashError("'workflow_id' doit être une chaîne non vide (160 caractères maximum).", code="invalid_arguments", status=400)
        args: dict[str, Any] = {"workflow_id": workflow_id.strip()}
        optional_str = ("prompt", "duration_policy", "request_id", "preset")
        for key in optional_str:
            value = params.get(key)
            if value is None:
                continue
            if not isinstance(value, str):
                raise RiverFlashError(f"'{key}' doit être une chaîne.", code="invalid_arguments", status=400)
            if key == "duration_policy" and value not in ("max", "strict"):
                raise RiverFlashError("'duration_policy' doit être 'max' ou 'strict'.", code="invalid_arguments", status=400)
            if key == "prompt" and len(value) > 200000:
                raise RiverFlashError("'prompt' dépasse 200000 caractères.", code="invalid_arguments", status=400)
            if value:
                args[key] = value
        for key in ("creative_brief", "workflow_parameters", "production"):
            value = params.get(key)
            if value is None:
                continue
            if not isinstance(value, dict):
                raise RiverFlashError(f"'{key}' doit être un objet JSON.", code="invalid_arguments", status=400)
            args[key] = value
        refs = params.get("reference_assets")
        if refs is not None:
            if not isinstance(refs, list):
                raise RiverFlashError("'reference_assets' doit être une liste.", code="invalid_arguments", status=400)
            args["reference_assets"] = refs
        return args

    # -- validation des outils média (miroir des schémas Zod Riverfield) ----
    @staticmethod
    def _require_args(params: Any, allowed: set[str]) -> dict[str, Any]:
        if not isinstance(params, dict):
            raise RiverFlashError("Arguments invalides : objet JSON attendu.", code="invalid_arguments", status=400)
        unknown = sorted(set(params) - allowed)
        if unknown:
            raise RiverFlashError(
                "Champs non pris en charge : " + ", ".join(str(k) for k in unknown) + ".",
                code="invalid_arguments",
                status=400,
            )
        return params

    @staticmethod
    def _opt_str_arg(
        params: dict[str, Any],
        key: str,
        *,
        max_len: int,
        enum: tuple[str, ...] | None = None,
        non_empty: bool = False,
    ) -> str | None:
        if key not in params or params[key] is None:
            return None
        value = params[key]
        if not isinstance(value, str):
            raise RiverFlashError(f"'{key}' doit être une chaîne.", code="invalid_arguments", status=400)
        if len(value) > max_len:
            raise RiverFlashError(f"'{key}' dépasse {max_len} caractères.", code="invalid_arguments", status=400)
        if non_empty and not value.strip():
            raise RiverFlashError(f"'{key}' ne doit pas être vide.", code="invalid_arguments", status=400)
        if enum is not None and value not in enum:
            raise RiverFlashError(f"'{key}' doit être l'une des valeurs : {', '.join(enum)}.", code="invalid_arguments", status=400)
        return value

    @staticmethod
    def _opt_num_arg(
        params: dict[str, Any],
        key: str,
        *,
        minimum: float | None = None,
        maximum: float | None = None,
        integer: bool = False,
        exclusive_min: float | None = None,
    ) -> int | float | None:
        if key not in params or params[key] is None:
            return None
        value = params[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RiverFlashError(f"'{key}' doit être un nombre.", code="invalid_arguments", status=400)
        if integer and not isinstance(value, int):
            raise RiverFlashError(f"'{key}' doit être un entier.", code="invalid_arguments", status=400)
        if isinstance(value, float) and not math.isfinite(value):
            raise RiverFlashError(f"'{key}' doit être un nombre fini.", code="invalid_arguments", status=400)
        if minimum is not None and value < minimum:
            raise RiverFlashError(f"'{key}' doit être >= {minimum}.", code="invalid_arguments", status=400)
        if maximum is not None and value > maximum:
            raise RiverFlashError(f"'{key}' doit être <= {maximum}.", code="invalid_arguments", status=400)
        if exclusive_min is not None and value <= exclusive_min:
            raise RiverFlashError(f"'{key}' doit être > {exclusive_min}.", code="invalid_arguments", status=400)
        return value

    def _build_media_search_args(self, params: Any) -> dict[str, Any]:
        allowed = {
            "query", "character", "franchise", "location", "type", "production",
            "category", "tag", "asset_id", "limit", "offset",
        }
        params = self._require_args(params, allowed)
        args: dict[str, Any] = {}
        limits = {
            "query": 300, "character": 160, "franchise": 160, "location": 160,
            "production": 160, "category": 120, "tag": 120, "asset_id": 200,
        }
        for key, max_len in limits.items():
            value = self._opt_str_arg(params, key, max_len=max_len)
            if value is not None:
                args[key] = value
        media_type = self._opt_str_arg(params, "type", max_len=20, enum=("image", "video", "audio", "file", "film"))
        if media_type is not None:
            args["type"] = media_type
        limit = self._opt_num_arg(params, "limit", minimum=1, maximum=100, integer=True)
        if limit is not None:
            args["limit"] = limit
        offset = self._opt_num_arg(params, "offset", minimum=0, integer=True)
        if offset is not None:
            args["offset"] = offset
        return args

    def _build_media_inspect_args(self, params: Any) -> dict[str, Any]:
        allowed = {
            "production_id", "history_id", "asset_id", "candidate_id",
            "index", "kind", "timestamp", "frames",
        }
        params = self._require_args(params, allowed)
        args: dict[str, Any] = {}
        for key, max_len in (
            ("production_id", 160), ("history_id", 160), ("asset_id", 200), ("candidate_id", 200),
        ):
            value = self._opt_str_arg(params, key, max_len=max_len)
            if value is not None:
                args[key] = value
        kind = self._opt_str_arg(params, "kind", max_len=20, enum=("image", "frame", "contact_sheet", "metadata"))
        if kind is not None:
            args["kind"] = kind
        index = self._opt_num_arg(params, "index", minimum=0, maximum=16, integer=True)
        if index is not None:
            args["index"] = index
        timestamp = self._opt_num_arg(params, "timestamp", minimum=0, maximum=36000)
        if timestamp is not None:
            args["timestamp"] = timestamp
        frames = self._opt_num_arg(params, "frames", minimum=2, maximum=12, integer=True)
        if frames is not None:
            args["frames"] = frames
        return args

    def _build_assemble_args(self, params: Any) -> dict[str, Any]:
        allowed = {
            "asset_ids", "segments", "production_id", "episode_id", "production_title",
            "episode_title", "title", "category", "original_audio_volume", "audio_tracks",
            "audio_coverage", "duration_policy", "request_id",
        }
        params = self._require_args(params, allowed)
        args: dict[str, Any] = {}
        if params.get("asset_ids") is not None:
            value = params["asset_ids"]
            if not isinstance(value, list) or len(value) > 512:
                raise RiverFlashError("'asset_ids' doit être une liste de 512 identifiants maximum.", code="invalid_arguments", status=400)
            rows: list[str] = []
            for item in value:
                if not isinstance(item, str) or len(item) > 200:
                    raise RiverFlashError("'asset_ids' ne contient que des chaînes de 200 caractères maximum.", code="invalid_arguments", status=400)
                rows.append(item)
            args["asset_ids"] = rows
        if params.get("segments") is not None:
            value = params["segments"]
            if not isinstance(value, list) or len(value) > 512:
                raise RiverFlashError("'segments' doit être une liste de 512 segments maximum.", code="invalid_arguments", status=400)
            rows = []
            for item in value:
                if not isinstance(item, dict):
                    raise RiverFlashError("Chaque segment doit être un objet {history_id, file}.", code="invalid_arguments", status=400)
                extra = sorted(set(item) - {"history_id", "file"})
                if extra:
                    raise RiverFlashError("Champs de segment non pris en charge : " + ", ".join(map(str, extra)) + ".", code="invalid_arguments", status=400)
                history_id = item.get("history_id")
                file_name = item.get("file")
                if not isinstance(history_id, str) or not history_id or len(history_id) > 200:
                    raise RiverFlashError("'segments[].history_id' doit être une chaîne non vide (200 caractères maximum).", code="invalid_arguments", status=400)
                if not isinstance(file_name, str) or not file_name or len(file_name) > 240:
                    raise RiverFlashError("'segments[].file' doit être une chaîne non vide (240 caractères maximum).", code="invalid_arguments", status=400)
                rows.append({"history_id": history_id, "file": file_name})
            args["segments"] = rows
        if bool(args.get("asset_ids")) == bool(args.get("segments")):
            raise RiverFlashError(
                "Fournissez soit 'asset_ids' (vidéos de production), soit 'segments' (sorties History), mais pas les deux.",
                code="invalid_arguments",
                status=400,
            )
        slug_re = re.compile(r"^[a-z0-9][a-z0-9-]*$")
        for key in ("production_id", "episode_id"):
            value = self._opt_str_arg(params, key, max_len=128, non_empty=True)
            if value is not None:
                if not slug_re.match(value):
                    raise RiverFlashError(f"'{key}' doit être un slug minuscule (a-z, 0-9, tirets).", code="invalid_arguments", status=400)
                args[key] = value
        for key in ("production_title", "episode_title"):
            value = self._opt_str_arg(params, key, max_len=200)
            if value is not None:
                value = value.strip()
                if not value:
                    raise RiverFlashError(f"'{key}' ne doit pas être vide.", code="invalid_arguments", status=400)
                args[key] = value
        value = self._opt_str_arg(params, "title", max_len=200)
        if value is not None:
            args["title"] = value
        for key, choices in (
            ("category", ("episodes", "renders")),
            ("audio_coverage", ("any", "full")),
            ("duration_policy", ("max", "strict")),
        ):
            value = self._opt_str_arg(params, key, max_len=20, enum=choices)
            if value is not None:
                args[key] = value
        volume = self._opt_num_arg(params, "original_audio_volume", minimum=0, maximum=2)
        if volume is not None:
            args["original_audio_volume"] = volume
        request_id = self._opt_str_arg(params, "request_id", max_len=200)
        if request_id is not None:
            args["request_id"] = request_id
        if params.get("audio_tracks") is not None:
            tracks = params["audio_tracks"]
            if not isinstance(tracks, list) or len(tracks) > 64:
                raise RiverFlashError("'audio_tracks' doit être une liste de 64 pistes maximum.", code="invalid_arguments", status=400)
            track_allowed = {
                "asset_id", "production_id", "source_start_seconds", "timeline_start_seconds",
                "duration_seconds", "volume", "fade_in_seconds", "fade_out_seconds", "loop",
            }
            rows = []
            for item in tracks:
                if not isinstance(item, dict):
                    raise RiverFlashError("Chaque piste audio doit être un objet JSON.", code="invalid_arguments", status=400)
                extra = sorted(set(item) - track_allowed)
                if extra:
                    raise RiverFlashError("Champs de piste audio non pris en charge : " + ", ".join(map(str, extra)) + ".", code="invalid_arguments", status=400)
                asset_id = item.get("asset_id")
                if not isinstance(asset_id, str) or not asset_id.strip() or len(asset_id) > 200:
                    raise RiverFlashError("'audio_tracks[].asset_id' doit être une chaîne non vide (200 caractères maximum).", code="invalid_arguments", status=400)
                row: dict[str, Any] = {"asset_id": asset_id}
                production_id = item.get("production_id")
                if production_id is not None:
                    if not isinstance(production_id, str) or len(production_id) > 160:
                        raise RiverFlashError("'audio_tracks[].production_id' doit être une chaîne (160 caractères maximum).", code="invalid_arguments", status=400)
                    row["production_id"] = production_id
                for key, minimum, maximum, exclusive_min in (
                    ("source_start_seconds", 0, None, None),
                    ("timeline_start_seconds", 0, None, None),
                    ("duration_seconds", None, None, 0),
                    ("volume", 0, 2, None),
                    ("fade_in_seconds", 0, None, None),
                    ("fade_out_seconds", 0, None, None),
                ):
                    value = self._opt_num_arg(item, key, minimum=minimum, maximum=maximum, exclusive_min=exclusive_min)
                    if value is not None:
                        row[key] = value
                loop = item.get("loop")
                if loop is not None:
                    if not isinstance(loop, bool):
                        raise RiverFlashError("'audio_tracks[].loop' doit être un booléen.", code="invalid_arguments", status=400)
                    row["loop"] = loop
                rows.append(row)
            args["audio_tracks"] = rows
        return args

    def _request_summary(self, args: dict[str, Any]) -> dict[str, Any]:
        summary: dict[str, Any] = {"workflow_id": args.get("workflow_id")}
        if "prompt" in args:
            summary["prompt_chars"] = len(str(args["prompt"]))
        if "reference_assets" in args:
            summary["reference_assets"] = len(args["reference_assets"])
        if "production" in args and isinstance(args["production"], dict):
            summary["production_id"] = args["production"].get("production_id")
        if "workflow_parameters" in args and isinstance(args["workflow_parameters"], dict):
            summary["workflow_parameters_keys"] = sorted(str(k) for k in args["workflow_parameters"].keys())
            if "superprompt" in args["workflow_parameters"]:
                summary["superprompt"] = args["workflow_parameters"].get("superprompt")
        if "duration_policy" in args:
            summary["duration_policy"] = args["duration_policy"]
        if "request_id" in args:
            summary["request_id"] = args["request_id"]
        return summary

    # -- jobs ---------------------------------------------------------------
    def _public_job(self, record: dict[str, Any] | None) -> dict[str, Any] | None:
        if not record:
            return None
        keys = (
            "id", "job_id", "workflow_id", "status", "phase", "created_at", "submitted_at",
            "updated_at", "finished_at", "error", "error_code", "progress", "queue_position",
            "outputs", "owned_freefield", "cancel_requested", "wait", "wait_timed_out",
            "request", "result", "lease_started_at", "lease_released", "keep_warm_until",
            "freefield_stop",
        )
        return {key: record.get(key) for key in keys if key in record}

    def _cleanup_after_job(
        self,
        record: dict[str, Any],
        *,
        stop_freefield: bool,
        release_lease: bool = True,
    ) -> None:
        if stop_freefield:
            try:
                with self._control_lock:
                    result = self._stop_owned()
                record["freefield_stop"] = result
            except Exception as error:  # noqa: BLE001
                LOG.exception("arrêt Freefield après rendu")
                record["freefield_stop"] = {"stopped": False, "reason": str(error)}
        if not release_lease:
            return
        if self.supervisor is not None:
            try:
                lease = self.supervisor.lease_snapshot().get("lease")
                if lease is None:
                    return
                if lease.get("owner") == LEASE_OWNER:
                    self.supervisor.release_lease(LEASE_OWNER)
                    record["lease_released"] = True
            except Exception as error:  # noqa: BLE001
                LOG.warning("libération du bail GPU après rendu impossible : %s", error)
                record["lease_release_error"] = str(error)

    def _finalize_job(
        self,
        record: dict[str, Any],
        *,
        stop_freefield: bool,
        release_lease: bool = True,
    ) -> None:
        with self._lock:
            if record.get("finished_at") is None:
                record["finished_at"] = core._now_iso()
            job_id = record["id"]
            if job_id in self._jobs and job_id not in self._history:
                self._history.append(job_id)
            # _active reste posé pendant le nettoyage (arrêt Freefield, libération
            # du bail) : un nouveau rendu ne peut pas démarrer pendant que l'ancien
            # job relâche encore le bail ou arrête la stack.
            self._persist_jobs_locked()
        try:
            self._cleanup_after_job(record, stop_freefield=stop_freefield, release_lease=release_lease)
        finally:
            with self._lock:
                if self._active is record:
                    self._active = None
                self._persist_jobs_locked()

    def _update_record_locked(self, record: dict[str, Any], result: dict[str, Any]) -> None:
        record["raw_result"] = result
        status = result.get("status")
        if isinstance(status, str) and status:
            record["status"] = status
        progress = result.get("progress")
        if progress is not None:
            record["progress"] = progress
        outputs = result.get("outputs")
        if isinstance(outputs, list):
            record["outputs"] = outputs
        err = result.get("error")
        if err:
            record["error"] = str(err)
        if result.get("queue_position") is not None:
            record["queue_position"] = result.get("queue_position")
        if record.get("status") == "canceled" and not record.get("error_code"):
            record["error_code"] = "riverflash_canceled"
        record["phase"] = "rendering" if record.get("status") not in DONE_STATUSES else record.get("status")

    def _run_job(self, record: dict[str, Any]) -> dict[str, Any]:
        job_key = record["id"]
        deadline_raw = record.get("deadline_epoch")
        if deadline_raw is not None:
            deadline = float(deadline_raw)
        elif self.job_timeout is not None:
            deadline = time.time() + self.job_timeout
        else:
            deadline = None
        record["deadline_epoch"] = deadline
        lease_acquired = False
        submitted = False
        with self._lock:
            cancel_event = self._cancel_events.setdefault(job_key, threading.Event())
            if record.get("cancel_requested"):
                cancel_event.set()
        try:
            if record.get("cancel_requested"):
                raise RiverFlashError("Rendu annulé avant soumission.", code="riverflash_canceled", status=409)
            if self.supervisor is not None:
                with self._lock:
                    record["phase"] = "acquiring_lease"
                    record["status"] = "queued"
                    record["updated_at"] = core._now_iso()
                    self._persist_jobs_locked()
                try:
                    lease = self.supervisor.acquire_lease(
                        LEASE_OWNER,
                        label=str(record.get("workflow_id") or DEFAULT_LABEL),
                        cancel_event=cancel_event,
                    )
                except Exception as error:  # noqa: BLE001
                    if cancel_event.is_set() or getattr(error, "code", "") == "client_disconnected":
                        raise RiverFlashError(
                            "Rendu annulé avant soumission.", code="riverflash_canceled", status=409
                        ) from error
                    message = getattr(error, "message", None) or str(error)
                    code = getattr(error, "code", "lease_error") or "lease_error"
                    raise RiverFlashError(f"Bail GPU refusé : {message}", code=str(code), status=getattr(error, "status", 409)) from error
                lease_acquired = True
                with self._lock:
                    record["lease_started_at"] = lease.get("started_at")
                    record["phase"] = "starting_freefield"
                    self._persist_jobs_locked()
            if record.get("cancel_requested"):
                raise RiverFlashError("Rendu annulé avant soumission.", code="riverflash_canceled", status=409)
            with self._control_lock:
                freefield = self._ensure_running()
            with self._lock:
                record["owned_freefield"] = bool(freefield.get("owned"))
                record["freefield_started_by_launcher"] = bool(freefield.get("started")) or bool(freefield.get("owned"))
                record["phase"] = "submitting"
                self._persist_jobs_locked()
            if record.get("cancel_requested"):
                raise RiverFlashError("Rendu annulé avant soumission.", code="riverflash_canceled", status=409)
            # Soumission : 0/None = aucun timeout (un run_workflow peut être long).
            submit_raw = record.get("submit_timeout_s")
            timeout_total = core.timeout_or_none(submit_raw) if submit_raw is not None else self.submit_timeout
            submit_result = self._mcp_call("run_workflow", record["request_args"], timeout=timeout_total)
            submitted = True
            upstream_job_id = submit_result.get("job_id")
            if not isinstance(upstream_job_id, str) or not upstream_job_id:
                raise RiverFlashError(
                    "MCP Freefield n'a renvoyé aucun job_id pour run_workflow.",
                    code="riverflash_mcp_protocol",
                    status=502,
                )
            with self._lock:
                record["job_id"] = upstream_job_id
                record["submitted_at"] = core._now_iso()
                record.pop("request_args", None)
                self._update_record_locked(record, submit_result)
                record["phase"] = "rendering"
                self._persist_jobs_locked()
            # Boucle de suivi jusqu'à la fin réelle du job (deadline job éventuelle).
            _outcome, result = self._poll_until_done(record, deadline)
            with self._lock:
                self._update_record_locked(record, result)
                final_status = str(record.get("status") or "failed")
                if final_status not in DONE_STATUSES:
                    record["status"] = "failed"
                    record["error"] = record.get("error") or "état de job inattendu"
                record["phase"] = str(record.get("status"))
                keep_warm_hold = bool(
                    self.keep_warm
                    and final_status == "succeeded"
                    and record.get("owned_freefield")
                    and self.success_keeps_warm()
                )
                if keep_warm_hold:
                    self._arm_keep_warm_locked(str(record.get("workflow_id") or ""))
                    record["keep_warm_until"] = self._iso_from_epoch(self._keep_warm_until)
                stop_flag = bool(
                    not keep_warm_hold and self.stop_after_render and record.get("owned_freefield")
                )
            self._finalize_job(record, stop_freefield=stop_flag, release_lease=not keep_warm_hold)
            return self._public_job(record) or record
        except _ClosingDuringJob:
            # Laisser le job actif et persistant pour reprise au prochain démarrage.
            raise
        except Exception as error:  # noqa: BLE001
            message = getattr(error, "message", None) or str(error)
            code = getattr(error, "code", "riverflash_error")
            with self._lock:
                if submitted and record.get("job_id"):
                    # Le job upstream existe : on ne le marque pas terminé arbitrairement
                    # s'il peut encore tourner ; tentative d'annulation puis statut échoué.
                    record.setdefault("cancel_requested", True)
                    try:
                        self._mcp_call("job", {"job_id": record["job_id"], "cancel": True}, timeout=20)
                    except Exception:
                        pass
                if code == "riverflash_canceled":
                    record["status"] = "canceled"
                    record["phase"] = "canceled"
                    record["error"] = None
                    record["error_code"] = code
                    record["finished_at"] = core._now_iso()
                else:
                    record["status"] = "failed"
                    record["phase"] = "failed"
                    record["error"] = message
                    record["error_code"] = str(code)
                stop_flag = bool((self.stop_after_render and record.get("owned_freefield")) or (not submitted and record.get("owned_freefield")))
            if code != "riverflash_canceled":
                LOG.warning("job RiverFlash %s en échec : %s", job_key, message)
            self._finalize_job(record, stop_freefield=stop_flag)
            return self._public_job(record) or record
        finally:
            if not submitted and lease_acquired:
                # _finalize_job a déjà libéré le bail ; rien d'autre à faire.
                pass

    def _poll_until_done(
        self,
        record: dict[str, Any],
        deadline: float | None,
    ) -> tuple[str, dict[str, Any]]:
        job_id = str(record["job_id"])
        consecutive_errors = 0
        cancel_sent = False
        last_result: dict[str, Any] = dict(record.get("raw_result") or {})
        while True:
            if self._closing:
                # Le daemon s'arrête : laisser le job actif et persistant pour reprise.
                raise _ClosingDuringJob()
            if not cancel_sent and record.get("cancel_requested"):
                cancel_sent = True
                try:
                    self._mcp_call("job", {"job_id": job_id, "cancel": True}, timeout=20)
                except Exception:
                    # Annulation upstream best-effort ; le suivi continue jusqu'à
                    # l'état terminal réel (le job peut déjà être terminé).
                    pass
            now = time.time()
            if deadline is not None and now >= deadline:
                try:
                    self._mcp_call("job", {"job_id": job_id, "cancel": True}, timeout=20)
                except Exception:
                    pass
                limit = self.job_timeout
                suffix = f" ({limit:.0f}s)" if limit is not None else ""
                raise RiverFlashError(
                    f"Le job RiverFlash {job_id} n'a pas terminé dans le délai imparti{suffix}.",
                    code="riverflash_job_timeout",
                    status=504,
                )
            # Un poll unitaire reste court, mais son échec est transitoire et
            # retenté sans jamais faire échouer le job ni libérer le bail.
            poll_timeout = 25.0
            if deadline is not None:
                poll_timeout = max(1.0, min(poll_timeout, deadline - time.time()))
            try:
                result = self._mcp_call("job", {"job_id": job_id}, timeout=poll_timeout)
                consecutive_errors = 0
                last_result = result
                with self._lock:
                    self._update_record_locked(record, result)
                    record["updated_at"] = core._now_iso()
                    self._persist_jobs_locked()
                status = str(result.get("status") or "")
                if status in DONE_STATUSES:
                    return "done", result
            except _ClosingDuringJob:
                raise
            except Exception as error:  # noqa: BLE001
                consecutive_errors += 1
                if consecutive_errors == 1 or consecutive_errors % 12 == 0:
                    LOG.warning(
                        "suivi job RiverFlash %s : erreur transitoire %d (%s) — nouvelle tentative",
                        job_id, consecutive_errors, error,
                    )
            if deadline is None:
                sleep_for = self.poll_interval
            else:
                sleep_for = min(self.poll_interval, max(0.2, deadline - time.time()))
            # Dormir par petits pas pour réagir à l'arrêt du daemon.
            end_sleep = time.time() + sleep_for
            while time.time() < end_sleep:
                if self._closing:
                    raise _ClosingDuringJob()
                time.sleep(min(0.25, max(0.0, end_sleep - time.time())))
        return "done", last_result

    def _launch_job_thread(
        self,
        record: dict[str, Any],
        *,
        deadline: float | None,
        resumed_monitor: bool = False,
        done_event: threading.Event | None = None,
    ) -> None:
        def _worker() -> None:
            try:
                if resumed_monitor:
                    self._resume_monitor(record, deadline)
                else:
                    self._run_job(record)
            except _ClosingDuringJob:
                LOG.info("arrêt du daemon : job RiverFlash %s laissé actif pour reprise", record.get("id"))
            except Exception:  # noqa: BLE001
                LOG.exception("thread job RiverFlash en erreur")
            finally:
                with self._lock:
                    self._cancel_events.pop(record["id"], None)
                if done_event is not None:
                    done_event.set()

        thread = threading.Thread(target=_worker, name=f"riverflash-job-{record['id'][:8]}", daemon=True)
        self._job_threads = [t for t in self._job_threads if t.is_alive()]
        self._job_threads.append(thread)
        thread.start()

    def _resume_monitor(self, record: dict[str, Any], deadline: float | None) -> None:
        try:
            _outcome, result = self._poll_until_done(record, deadline)
            with self._lock:
                self._update_record_locked(record, result)
                final_status = str(record.get("status") or "failed")
                if final_status not in DONE_STATUSES:
                    record["status"] = "failed"
                    record["error"] = record.get("error") or "état de job inattendu"
                record["phase"] = str(record.get("status"))
                keep_warm_hold = bool(
                    self.keep_warm
                    and final_status == "succeeded"
                    and record.get("owned_freefield")
                    and self.success_keeps_warm()
                )
                if keep_warm_hold:
                    self._arm_keep_warm_locked(str(record.get("workflow_id") or ""))
                    record["keep_warm_until"] = self._iso_from_epoch(self._keep_warm_until)
                stop_flag = bool(
                    not keep_warm_hold and self.stop_after_render and record.get("owned_freefield")
                )
            self._finalize_job(record, stop_freefield=stop_flag, release_lease=not keep_warm_hold)
        except _ClosingDuringJob:
            LOG.info("arrêt du daemon : job RiverFlash %s toujours suivi", record.get("id"))
        except Exception as error:  # noqa: BLE001
            message = getattr(error, "message", None) or str(error)
            with self._lock:
                record["status"] = "failed"
                record["phase"] = "failed"
                record["error"] = message
                stop_flag = bool(self.stop_after_render and record.get("owned_freefield"))
            self._finalize_job(record, stop_freefield=stop_flag)

    # -- API publique -------------------------------------------------------
    def render(self, params: dict[str, Any], *, wait: bool = False, timeout: float | None = None) -> dict[str, Any]:
        args = self._build_workflow_args(params)
        if timeout is not None:
            if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout < 0:
                raise RiverFlashError(
                    "'timeout_s' doit être un nombre positif ou nul (0 = illimité).",
                    code="invalid_arguments",
                    status=400,
                )
        # 0/None = aucune limite. Un positif explicite reste un plafond.
        wait_total = core.timeout_or_none(timeout) if timeout is not None else self.job_timeout
        with self._lock:
            if self._closing:
                raise RiverFlashError("Le service RiverFlash est en cours d'arrêt.", code="riverflash_closing", status=503)
            if self._active is not None:
                raise RiverFlashError(
                    f"Un rendu RiverFlash est déjà actif (job {self._active.get('job_id') or self._active.get('id')}).",
                    code="riverflash_busy",
                    status=409,
                )
            now = time.time()
            deadline_epoch = None if self.job_timeout is None else now + self.job_timeout
            record: dict[str, Any] = {
                "id": uuid.uuid4().hex,
                "job_id": None,
                "workflow_id": args["workflow_id"],
                "status": "queued",
                "phase": "queued",
                "created_at": core._now_iso(),
                "created_at_epoch": now,
                "updated_at": core._now_iso(),
                "finished_at": None,
                "error": None,
                "progress": None,
                "outputs": None,
                "owned_freefield": False,
                "cancel_requested": False,
                "request": self._request_summary(args),
                "request_args": args,
                "wait": bool(wait),
                "deadline_epoch": deadline_epoch,
                "wait_timeout_s": wait_total,
            }
            self._jobs[record["id"]] = record
            self._active = record
            self._persist_jobs_locked()
        if wait:
            # Le job s'exécute dans un thread suivi ; l'appelant attend sa fin
            # au plus wait_total secondes (None = jusqu'à la fin réelle). Au-delà,
            # le job continue en arrière-plan et la phase réelle est retournée.
            done = threading.Event()
            self._launch_job_thread(record, deadline=deadline_epoch, done_event=done)
            if wait_total is None:
                done.wait()
            else:
                done.wait(timeout=wait_total)
            with self._lock:
                timed_out = not done.is_set() and record.get("finished_at") is None
                if timed_out:
                    record["wait"] = False
                    record["wait_timed_out"] = True
                    record["updated_at"] = core._now_iso()
                    self._persist_jobs_locked()
                public = self._public_job(record) or record
            if timed_out:
                public["tracking"] = "background"
                public["message"] = (
                    "Job RiverFlash toujours en cours et suivi en arrière-plan ; "
                    "interroger riverfield_job avec job_id (ou id) pour la progression."
                )
            return public
        self._launch_job_thread(record, deadline=deadline_epoch)
        with self._lock:
            return self._public_job(record) or record

    def job(self, job_id: str, *, cancel: bool = False) -> dict[str, Any]:
        if not isinstance(job_id, str) or not job_id.strip() or len(job_id) > 200:
            raise RiverFlashError("'job_id' invalide.", code="invalid_arguments", status=400)
        job_id = job_id.strip()
        with self._lock:
            local: dict[str, Any] | None = None
            for record in self._jobs.values():
                if record.get("job_id") == job_id or record.get("id") == job_id:
                    local = record
                    break
        if local and local.get("status") in DONE_STATUSES and not cancel:
            return {"job": self._public_job(local), "source": "local"}
        if local is not None and not local.get("job_id"):
            # Job local pas encore soumis au moteur : ne jamais interroger
            # l'upstream avec un UUID local qui lui est inconnu.
            if cancel:
                with self._lock:
                    local["cancel_requested"] = True
                    local["updated_at"] = core._now_iso()
                    self._cancel_events.setdefault(local["id"], threading.Event()).set()
                    self._persist_jobs_locked()
                return {
                    "job": self._public_job(local),
                    "source": "local",
                    "message": "Job pas encore soumis au moteur ; annulation demandée localement.",
                }
            return {
                "job": self._public_job(local),
                "source": "local",
                "message": "Job pas encore soumis au moteur ; aucun identifiant upstream à interroger.",
            }
        upstream_id = str(local.get("job_id")) if local else job_id
        if cancel:
            result = self._mcp_call("job", {"job_id": upstream_id, "cancel": True}, timeout=None)
            if local is not None:
                with self._lock:
                    local["cancel_requested"] = True
                    local["updated_at"] = core._now_iso()
                    self._cancel_events.setdefault(local["id"], threading.Event()).set()
                    self._persist_jobs_locked()
            return {"job": self._public_job(local) if local else None, "upstream": result, "source": "mcp"}
        try:
            result = self._mcp_call("job", {"job_id": upstream_id}, timeout=None)
        except RiverFlashError as error:
            if local is not None:
                return {"job": self._public_job(local), "source": "local", "warning": error.message}
            raise
        if local is not None:
            with self._lock:
                self._update_record_locked(local, result)
                local["updated_at"] = core._now_iso()
                self._persist_jobs_locked()
            return {"job": self._public_job(local), "source": "mcp"}
        return {"job": {"job_id": upstream_id, **result}, "source": "mcp"}

    def workflows(self, query: dict[str, Any] | None = None) -> dict[str, Any]:
        args: dict[str, Any] = {}
        for key in ("workflow_id", "query", "section", "modality"):
            value = (query or {}).get(key)
            if value is None:
                continue
            if not isinstance(value, str):
                raise RiverFlashError(f"'{key}' doit être une chaîne.", code="invalid_arguments", status=400)
            if len(value) > (160 if key == "workflow_id" else 200):
                raise RiverFlashError(f"'{key}' est trop long.", code="invalid_arguments", status=400)
            if value:
                args[key] = value
        modality = args.get("modality")
        if modality is not None and modality not in ("image", "video", "audio", "text"):
            raise RiverFlashError(
                "'modality' doit être image, video, audio ou text.",
                code="invalid_arguments",
                status=400,
            )
        return self._run_while_running(
            "workflows", lambda: self._mcp_call("workflows", args, timeout=None)
        )

    def media_search(self, params: Any) -> dict[str, Any]:
        args = self._build_media_search_args(params)
        return self._run_while_running(
            "media_search", lambda: self._mcp_call("media_search", args, timeout=None)
        )

    def media_inspect(self, params: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        args = self._build_media_inspect_args(params)
        return self._run_while_running(
            "media_inspect",
            lambda: self._mcp_call_with_content("media_inspect", args, timeout=None),
        )

    def assemble(self, params: Any) -> dict[str, Any]:
        args = self._build_assemble_args(params)
        # L'assemblage (concaténation perte-less, mixage audio) peut être long :
        # aucun plafond arbitraire, comme pour run_workflow.
        return self._run_while_running(
            "assemble", lambda: self._mcp_call("assemble", args, timeout=None)
        )

    def apps_inventory(self) -> dict[str, Any]:
        return _build_inventory(self.ff)

    def status(self) -> dict[str, Any]:
        st = self._service_status()
        with self._lock:
            active = self._public_job(self._active)
            history = [
                self._public_job(self._jobs[jid])
                for jid in reversed(self._history[-MAX_HISTORY:])
                if jid in self._jobs
            ]
        lease = None
        if self.supervisor is not None:
            try:
                lease = self.supervisor.lease_snapshot()
            except Exception:
                lease = None
        inventory = self.apps_inventory()
        keep_warm = self._keep_warm_snapshot()
        keep_warm["active"] = bool(keep_warm.get("armed") and (keep_warm.get("remaining_s") or 0) > 0)
        lease_obj = lease.get("lease") if isinstance(lease, dict) else None
        keep_warm["holding_gpu"] = bool(
            keep_warm["active"] and st["owned"] and isinstance(lease_obj, dict) and lease_obj.get("owner") == LEASE_OWNER
        )
        urls = self.urls()
        comfy_running = _port_open(self.ff.comfy_port)
        return {
            "ok": True,
            "freefield_dir": str(self.ff.freefield_dir),
            "mcp_url": self.ff.mcp_url,
            "mcp_reachable": bool(st["mcp_ok"]),
            "freefield": {
                "running": bool(st["any_listening"]),
                "mcp_ok": bool(st["mcp_ok"]),
                "owned": bool(st["owned"]),
                "external": bool(st["external"]),
                "services": st["services"],
            },
            "services": st["services"],
            "urls": urls,
            "comfyui": {
                "root": str(self.ff.comfyui_root),
                "models_root": str(self.ff.comfyui_root / "models"),
                "port": self.ff.comfy_port,
                "proxy_port": self.ff.proxy_port,
                "running": comfy_running,
                "url": urls["comfyui"],
                "proxy_url": f"http://127.0.0.1:{self.ff.proxy_port}",
            },
            "token_present": self.ff.token_present,
            "riverflash_bin": self.ff.riverflash_bin,
            "riverflash_bin_present": bool(self.ff.riverflash_bin and Path(self.ff.riverflash_bin).exists()),
            "riverflash_models": self.ff.riverflash_models,
            "stop_after_render": self.stop_after_render,
            "keep_warm": keep_warm,
            "keep_warm_active": bool(keep_warm["active"]),
            "keep_warm_until": keep_warm.get("until"),
            "keep_warm_remaining_s": keep_warm.get("remaining_s"),
            "workflow_id": self.workflow_id,
            "poll_interval_s": self.poll_interval,
            "job_timeout_s": self.job_timeout,
            "active": active,
            "jobs": history,
            "lease": lease,
            "apps": inventory["apps"],
            "apps_summary": {
                "total": inventory["total"],
                "ready": inventory["ready"],
                "sections": inventory["sections"],
                "bin_present": inventory["riverflash_bin_present"],
                "updated_at": inventory["updated_at"],
            },
            "models": inventory["models"],
        }

    def resume_jobs(self) -> None:
        """Reprend un job actif après redémarrage du daemon et nettoie l'inactif."""
        with self._lock:
            active = self._active
            if active is not None and active.get("status") in DONE_STATUSES:
                records = active
                self._active = None
                if records["id"] not in self._history:
                    self._history.append(records["id"])
                self._persist_jobs_locked()
                active = None
            if active is None:
                # Pas de job actif : libérer une éventuelle instance possédée et un bail orphelin.
                stale_lease = False
                if self.supervisor is not None:
                    try:
                        lease = self.supervisor.lease_snapshot().get("lease")
                        stale_lease = bool(lease and lease.get("owner") == LEASE_OWNER)
                    except Exception:
                        stale_lease = False
                cleanup_needed = stale_lease or bool(self._read_runtime())
            else:
                cleanup_needed = False
        if active is None:
            if cleanup_needed:
                try:
                    with self._control_lock:
                        self._stop_owned()
                except Exception:
                    LOG.exception("nettoyage Freefield possédé au démarrage")
                if self.supervisor is not None:
                    try:
                        lease = self.supervisor.lease_snapshot().get("lease")
                        if lease and lease.get("owner") == LEASE_OWNER:
                            self.supervisor.release_lease(LEASE_OWNER)
                    except Exception:
                        LOG.exception("libération du bail orphelin au démarrage")
            return
        # Job actif à reprendre.
        if not active.get("job_id"):
            with self._lock:
                active["status"] = "failed"
                active["phase"] = "failed"
                active["error"] = "daemon interrompu avant la soumission du job"
            self._finalize_job(active, stop_freefield=bool(self.stop_after_render and active.get("owned_freefield")))
            return
        # Si le bail n'est pas actif (état perdu), le reprendre pour protéger le rendu.
        if self.supervisor is not None:
            try:
                lease = self.supervisor.lease_snapshot().get("lease")
                if lease is None:
                    self.supervisor.acquire_lease(LEASE_OWNER, label=str(active.get("workflow_id") or DEFAULT_LABEL))
            except Exception as error:  # noqa: BLE001
                LOG.warning("reprise du bail GPU pour job RiverFlash impossible : %s", error)
        raw_deadline = active.get("deadline_epoch")
        if raw_deadline is not None:
            deadline: float | None = float(raw_deadline)
        elif self.job_timeout is not None:
            deadline = time.time() + self.job_timeout
        else:
            deadline = None
        LOG.info("reprise du suivi du job RiverFlash %s", active.get("job_id"))
        self._launch_job_thread(active, deadline=deadline, resumed_monitor=True)

    def close(self) -> bool:
        """Arrête proprement ; retourne True si un bail doit rester tenu (job actif)."""
        with self._lock:
            self._closing = True
            active = self._active is not None and self._active.get("status") not in DONE_STATUSES
        if active:
            LOG.info("arrêt du daemon demandé avec rendu actif : Freefield et bail GPU conservés")
            return True
        try:
            with self._control_lock:
                self._stop_owned()
        except Exception:
            LOG.exception("arrêt de Freefield possédé à la fermeture")
        if self.supervisor is not None:
            try:
                lease = self.supervisor.lease_snapshot().get("lease")
                if lease and lease.get("owner") == LEASE_OWNER:
                    self.supervisor.release_lease(LEASE_OWNER)
            except Exception:
                LOG.exception("libération du bail GPU à la fermeture")
        return False


class _ClosingDuringJob(RuntimeError):
    pass
