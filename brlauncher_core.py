"""BlackRiver Launcher — cœur autonome (hors BlackRiver Workspace).

Gère deux familles de moteurs avec des ports et des espaces d'état dédiés :

* Halogen Flash : conteneur podman `blackriver-launcher-halogen`, API 8741,
  volume de modèles Workspace monté en lecture seule (aucun téléchargement).
* DeepRiver Flash Server : profil `start.sh`/`stop.sh` avec un fichier de
  configuration dédié, RUN_DIR/LOG_DIR/CACHE_DISK isolés, API 8092.

Le launcher n'arrête, n'adopte et ne modifie jamais un processus ou un
conteneur qu'il n'a pas lui-même créé et enregistré (identité + starttime /
ID + labels). Toutes les vérifications mémoire/GTT et de coexistence sont en
lecture seule.
"""
from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import socket
import stat as stat_module
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable

GIB = 1024 ** 3
HALOGEN_DOWNLOAD_CHUNK = 1024 * 1024
HALOGEN_DOWNLOAD_ATTEMPTS = 3

WORKSPACE_CONTAINER = "blackriver-halogen-flash"
WORKSPACE_HALOGEN_PORT = 8731
WORKSPACE_DEEPRIVER_PORT = 8091

LAUNCHER_LABEL_KEY = "ai.blackriver.launcher"
LAUNCHER_LABEL_VALUE = "blackriver-launcher"
VARIANT_LABEL_KEY = "ai.blackriver.launcher.variant"
INSTANCE_LABEL_KEY = "ai.blackriver.launcher.instance"

HALOGEN_INTERNAL_API_PORT = 8731
HALOGEN_IMAGE_REPO = "ghcr.io/peonist-ai/halogen-flash-server"
HALOGEN_TAGS_API = "https://api.github.com/repos/peonist-ai/halogen-flash-server/tags?per_page=30"
HALOGEN_QWEN4_VISION_VERSION = "0.22.2"
HALOGEN_RUNTIME_STATE = "halogen-runtime.json"
HALOGEN_UPDATE_LOG = "halogen-update.log"
HALOGEN_CONTEXT_PROFILES: dict[str, dict[str, int]] = {
    "native": {"context": 262144, "max_tok": 32768, "yarn": 0},
    "1m": {"context": 1048576, "max_tok": 8192, "yarn": 4},
}

DSH_HALOGEN_PROVIDER = "blackriver-launcher-halogen"
DSH_DEEPRIVER_PROVIDER = "blackriver-launcher-deepriver"
DSH_GUFO_PROVIDER = "blackriver-launcher-gufo"
DSH_OMNI_PROVIDER = "blackriver-launcher-omni"
DSH_API_KEY_ENV = "BLACKRIVER_LOCAL_API_KEY"
DSH_MAX_TOKENS = 32768
DSH_CONTEXT_WINDOW = 1048576
# Plafond des timers JavaScript (setTimeout 32 bits). Utilisé pour les délais
# DSH (idle SSE, timeout de requête, appels d'outils MCP) afin qu'aucune
# inférence ou aucun rendu long ne soit interrompu par un timeout arbitraire.
DSH_MAX_TIMER_DELAY_MS = 2147483647
# Délais d'inactivité SSE : un prefill 1M ou une file d'attente sur un slot
# unique peut dépasser le défaut DSH de 300 000 ms (5 min), ce qui provoquait
# des « pi-ai stream idle timeout » pendant les longues requêtes.
DSH_HALOGEN_STREAM_IDLE_TIMEOUT_MS = DSH_MAX_TIMER_DELAY_MS
DSH_DEEPRIVER_STREAM_IDLE_TIMEOUT_MS = DSH_MAX_TIMER_DELAY_MS
DSH_REQUEST_TIMEOUT_MS = DSH_MAX_TIMER_DELAY_MS
DSH_REASONING_EFFORTS: dict[str, str | None] = {
    "off": None,
    "minimal": "minimal",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "max",
}


class LauncherError(RuntimeError):
    """Erreur fonctionnelle présentable à l'utilisateur."""


# ---------------------------------------------------------------------------
# Chemins et configuration
# ---------------------------------------------------------------------------

def launcher_dir() -> Path:
    override = os.environ.get("BRLAUNCHER_HOME", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return Path(__file__).resolve().parent


def state_dir() -> Path:
    return launcher_dir() / "state"


def config_path() -> Path:
    return launcher_dir() / "config" / "launcher.json"


def catalog_path() -> Path:
    return launcher_dir() / "catalog" / "halogen-variants.json"


def default_halogen_model_dir() -> Path:
    override = os.environ.get("BRLAUNCHER_HALOGEN_MODEL_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / "BlackRiver-Halogen" / "models"


def halogen_assets_dir() -> Path:
    """Dossier des assets locaux épinglés du catalogue Halogen."""
    override = os.environ.get("BRLAUNCHER_HALOGEN_ASSETS_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return launcher_dir() / "assets" / "halogen-assets"


def format_bytes(value: Any) -> str:
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return "?"
    for unit in ("o", "Kio", "Mio", "Gio", "Tio"):
        if abs(amount) < 1024.0 or unit == "Tio":
            return f"{amount:.1f} {unit}" if unit != "o" else f"{int(amount)} o"
        amount /= 1024.0
    return f"{amount:.1f} Tio"


def default_config() -> dict[str, Any]:
    return {
        "halogen": {
            "container_name": "blackriver-launcher-halogen",
            "api_port": 8741,
            "context_profile": "1m",
            "kv_slots": 1,
            "kv_pool_positions": None,
            "kv8": False,
            "vision": None,
            "prefill_max_tok": None,
            "prompt_cache_dir": "",
            "stop_timeout_s": 120,
        },
        "deepriver": {
            "server_dir": str(Path.home() / "BlackRiver-DeepRiver-Flash-Server"),
            "config_file": str(launcher_dir() / "config" / "deepriver.launcher.env"),
            "host": "127.0.0.1",
            "port": 8092,
            "stop_timeout_s": 120,
        },
        "gufo": {
            "container_name": "blackriver-launcher-gufo",
            "api_port": 8744,
            "image_repo": "ghcr.io/gufo-org/toolboxes/gufo-runtime",
            "image_tag": "0.46.0",
            "model_dir": str(Path.home() / "BlackRiver-Halogen" / "models" / "gufo"),
            "host": "127.0.0.1",
            "stop_timeout_s": 120,
            "context": 131072,
            "sessions": 1,
            "n_gpu_layers": 99,
            "cache_dir": "",
            "cache_ram_bytes": 0,
            "cache_disk_bytes": 0,
            "vision": True,
            "speculative": "auto",
            "omni_binary": "",
            "omni_image": "",
            "omni_port": 8745,
            "omni_context": 8192,
            "omni_ngl": 99,
        },
        "guards": {
            "ram_headroom_gib": 4.0,
            "gtt_headroom_gib": 2.0,
        },
        # 0 = aucune limite (les longues inférences et rendus ne doivent jamais
        # être interrompus par un délai arbitraire). Une valeur positive reste
        # un plafond explicite.
        "gateway": {
            "host": "127.0.0.1",
            "port": 8740,
            "idle_ttl_s": 600,
            "startup_timeout_s": 0,
            "request_timeout_s": 0,
            "queue_timeout_s": 0,
            "lease_drain_timeout_s": 0,
            "gpu_release_timeout_s": 0,
            "mcp_port": 8743,
            "autostart": True,
            "default_halogen_key": "",
            "default_deepriver_profile": "flash",
        },
        "npu": {
            "enabled": True,
            "container_name": "blackriver-launcher-npu-worker",
            "port": 8742,
            "model_dir": "",
            "image": "",
            "keep_warm": ["qwen3-asr-0.6b"],
            "keep_warm_ttl_s": 600,
            "choices": {},
            "startup_timeout_s": 0,
            "request_timeout_s": 0,
        },
        "riverflash": {
            "freefield_dir": str(Path.home() / "freefield"),
            "mcp_url": "",
            "workflow_id": "h3-ref2va-riverflash",
            "start_timeout_s": 0,
            "job_timeout_s": 0,
            "submit_timeout_s": 0,
            "poll_interval_s": 5.0,
            "stop_after_render": True,
            "keep_warm": False,
            "keep_warm_ttl_s": 600,
            "comfyui_root": "",
        },
        # Harness DSH (DeepSeek Harness) : serveur web autonome, sans bail GPU.
        # Le launcher le gère comme un service (démarrage/arrêt/détection/update)
        # et réserve son port pour éviter toute interférence avec les autres engines.
        "harness": {
            "dir": str(Path.home() / "deepseek-harness"),
            "port": 3080,
            "stop_timeout_s": 30,
            "start_timeout_s": 120,
        },
    }


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config() -> dict[str, Any]:
    cfg = default_config()
    path = config_path()
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except Exception as error:
            raise LauncherError(f"Configuration illisible ({path}) : {error}") from error
        if not isinstance(loaded, dict):
            raise LauncherError(f"Configuration invalide ({path}) : objet JSON attendu")
        cfg = _deep_merge(cfg, loaded)
    return cfg


def save_config(cfg: dict[str, Any]) -> None:
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(path, cfg)


def _atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(tmp, path)
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


def read_state(name: str) -> dict[str, Any] | None:
    path = state_dir() / name
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except FileNotFoundError:
        return None
    except Exception:
        return None


def write_state(name: str, value: dict[str, Any]) -> None:
    _atomic_write_json(state_dir() / name, value)


def remove_state(name: str) -> None:
    try:
        (state_dir() / name).unlink()
    except FileNotFoundError:
        pass


def active_gateway_lease() -> dict[str, Any] | None:
    """Bail GPU actif écrit par le daemon gateway (source partagée avec l'adoption)."""
    record = read_state("gateway-lease.json")
    if not isinstance(record, dict):
        return None
    lease = record.get("lease") if isinstance(record.get("lease"), dict) else record
    if str(lease.get("state") or "") != "active":
        return None
    if not str(lease.get("owner") or "").strip():
        return None
    return lease


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


# ---------------------------------------------------------------------------
# Utilitaires semver / fichiers / système
# ---------------------------------------------------------------------------

def semver_parts(value: str | None) -> tuple[int, int, int] | None:
    match = re.match(r"^v?(\d+)\.(\d+)\.(\d+)$", str(value or "").strip())
    if not match:
        return None
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def compare_semver(a: str | None, b: str | None) -> int:
    pa, pb = semver_parts(a), semver_parts(b)
    if pa is None or pb is None:
        sa, sb = str(a or ""), str(b or "")
        return (sa > sb) - (sa < sb)
    return (pa > pb) - (pa < pb)


def _max_version(*values: str | None) -> str:
    result = ""
    for value in values:
        if not value:
            continue
        if not result or compare_semver(value, result) > 0:
            result = value
    return result


def _file_bytes(path: Path) -> int:
    try:
        info = os.stat(path)
        return info.st_size if stat_module.S_ISREG(info.st_mode) else 0
    except OSError:
        return 0


def _verified_bundle_file(path: Path, file_entry: dict[str, Any] | None) -> bool:
    if not file_entry:
        return False
    try:
        info = os.stat(path)
    except OSError:
        return False
    if not stat_module.S_ISREG(info.st_mode) or info.st_size != file_entry.get("size"):
        return False
    try:
        receipt = json.loads(Path(str(path) + ".verified.json").read_text(encoding="utf-8"))
        identity = receipt.get("identity")
        if isinstance(identity, str):
            identity = json.loads(identity)
        if not isinstance(identity, dict):
            return False
        if identity.get("sha256") != file_entry.get("sha256"):
            return False
        if identity.get("size") != file_entry.get("size"):
            return False
        if receipt.get("size") != info.st_size:
            return False
        receipt_mtime = float(receipt.get("mtimeMs"))
        if abs(receipt_mtime - info.st_mtime * 1000.0) > 0.5:
            return False
        return True
    except Exception:
        return False


def timeout_or_none(value: Any) -> float | None:
    """Normalise un délai en secondes : None/0/négatif/non fini => illimité (None)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(seconds) or seconds <= 0:
        return None
    return seconds


def run_cmd(
    cmd: list[str],
    *,
    timeout: float | None = 30.0,
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Exécute une commande sans shell et renvoie un résultat structuré."""
    try:
        completed = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            timeout=timeout,
        )
        return {
            "code": completed.returncode,
            "stdout": completed.stdout or "",
            "stderr": completed.stderr or "",
            "timed_out": False,
        }
    except FileNotFoundError:
        return {"code": 127, "stdout": "", "stderr": f"commande introuvable : {cmd[0]}", "timed_out": False}
    except subprocess.TimeoutExpired as error:
        return {
            "code": 124,
            "stdout": (error.stdout or "") if isinstance(error.stdout, str) else "",
            "stderr": f"délai dépassé ({timeout}s) : {' '.join(shlex.quote(str(c)) for c in cmd[:4])}",
            "timed_out": True,
        }


def _tail(text: str, limit: int = 4000) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[-limit:]


# ---------------------------------------------------------------------------
# Catalogue Halogen et disponibilité (port Python de halogen-weights.mjs)
# ---------------------------------------------------------------------------

def load_catalog() -> dict[str, Any]:
    path = catalog_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as error:
        raise LauncherError(f"Catalogue Halogen illisible ({path}) : {error}") from error
    if not isinstance(data, dict) or not isinstance(data.get("variants"), dict):
        raise LauncherError(f"Catalogue Halogen invalide ({path})")
    return data


def halogen_checkpoint_name(variant: dict[str, Any]) -> str:
    return variant.get("localCheckpoint") or variant.get("checkpoint") or ""


def halogen_draft(variant: dict[str, Any]) -> dict[str, Any]:
    draft = variant.get("draft_default")
    if not isinstance(draft, dict) or "error" in draft:
        message = draft.get("error") if isinstance(draft, dict) else "draft absent"
        raise LauncherError(f"Draft par défaut indisponible pour {variant.get('id')} : {message}")
    return draft


def halogen_model_id(key: str) -> str:
    return f"halogen-{key}"


def halogen_variant_launchability(variant: dict[str, Any]) -> tuple[bool, str]:
    """Indique si une variante est lançable, avec le motif de refus sinon.

    Une entrée de catalogue peut documenter des poids sans programme Loom
    compatible (`launchable: false`, `unavailableReason`) : elle reste visible
    mais n'est jamais planifiée ni lancée.
    """
    if variant.get("launchable") is False:
        reason = str(
            variant.get("unavailableReason")
            or "variante marquée non lançable dans le catalogue"
        )
        return False, reason
    return True, ""


def halogen_download_support(variant: dict[str, Any]) -> tuple[bool, str]:
    """Indique si le téléchargeur peut planifier les fichiers de la variante."""
    launchable, reason = halogen_variant_launchability(variant)
    if not launchable:
        return False, reason
    bundle_files = variant.get("bundleFiles")
    if not variant.get("bundle") or not isinstance(bundle_files, list) or not bundle_files:
        return (
            False,
            "aucun bundleFiles épinglé dans le catalogue pour cette variante historique "
            "(téléchargement non supporté)",
        )
    return True, ""


def halogen_weight_status(key: str, catalog: dict[str, Any] | None = None, model_dir: Path | None = None) -> dict[str, Any]:
    catalog = catalog or load_catalog()
    variants = catalog["variants"]
    if key not in variants:
        raise LauncherError(f"Variante Halogen inconnue : {key}")
    variant = variants[key]
    launchable, unavailable_reason = halogen_variant_launchability(variant)
    plan = catalog["flash_plan"]
    model_dir = model_dir or default_halogen_model_dir()
    draft = variant.get("draft_default") if isinstance(variant.get("draft_default"), dict) else {}
    tokenizer = variant.get("tokenizer") or plan.get("tokenizer") or []

    required_bundle_files: list[dict[str, Any]] | None = None
    if variant.get("bundle"):
        bundle_files = variant.get("bundleFiles") or []
        hybrid = variant.get("loom") or variant.get("geometry") == "loom"
        required_bundle_files = [
            f for f in bundle_files
            if not f.get("optional")
            and (hybrid or variant.get("directory", "") + "/" + f.get("name", "") != variant.get("vision"))
        ]

    if required_bundle_files is not None:
        required = [variant.get("directory", "") + "/" + f.get("name", "") for f in required_bundle_files]
    elif variant.get("ngram"):
        required = [halogen_checkpoint_name(variant), variant["ngram"], *tokenizer]
    else:
        required = [plan.get("checkpoint", ""), *(plan.get("tokenizer") or [])]

    missing: list[str] = []
    problems: list[str] = []
    for name in required:
        if not _file_bytes(model_dir / name):
            missing.append(name)

    if not variant.get("checkpointBytes"):
        pass
    elif variant.get("checkpointBytes"):
        name = halogen_checkpoint_name(variant)
        size = _file_bytes(model_dir / name)
        if size and size != variant.get("checkpointBytes"):
            if name not in missing:
                missing.append(name)
            problems.append(
                f"{name} fait {size} octets ; ce build épinglé exige {variant.get('checkpointBytes')}. Le fichier existant est préservé."
            )

    if required_bundle_files:
        for file_entry in required_bundle_files:
            rel = variant.get("directory", "") + "/" + file_entry.get("name", "")
            if not _verified_bundle_file(model_dir / variant.get("directory", "") / file_entry.get("name", ""), file_entry):
                if rel not in missing:
                    missing.append(rel)
        if variant.get("loom") or variant.get("geometry") == "loom":
            for file_entry in required_bundle_files:
                path = model_dir / variant.get("directory", "") / file_entry.get("name", "")
                rel = variant.get("directory", "") + "/" + file_entry.get("name", "")
                try:
                    info = os.stat(path)
                except OSError:
                    continue
                if not stat_module.S_ISREG(info.st_mode) or not info.st_size:
                    continue
                if info.st_size != file_entry.get("size"):
                    problems.append(
                        f"{rel} fait {info.st_size} octets ; ce package épinglé exige {file_entry.get('size')}. Le fichier existant est préservé."
                    )
                    continue
                try:
                    receipt = json.loads(Path(str(path) + ".verified.json").read_text(encoding="utf-8"))
                    identity = receipt.get("identity")
                    if isinstance(identity, str):
                        identity = json.loads(identity)
                    if isinstance(identity, dict) and identity.get("sha256") and identity.get("sha256") != file_entry.get("sha256"):
                        problems.append(
                            f"{rel} appartient à une autre révision ; ce package exige sha256 {file_entry.get('sha256')}. Le fichier existant est préservé."
                        )
                except Exception:
                    pass

    preset_override: dict[str, Any] | None = None
    if variant.get("loom") or variant.get("geometry") == "loom":
        preset_override = loom_preset_status(variant, model_dir)
        if preset_override:
            problems.extend(preset_override.get("problems") or [])

    head = draft.get("head") if isinstance(draft, dict) else None
    draft_path = draft.get("path", "") if isinstance(draft, dict) else ""
    if head:
        if not _verified_bundle_file(model_dir / draft_path, head) and draft_path not in missing:
            missing.append(draft_path)

    vision = False
    if variant.get("bundle"):
        if variant.get("vision"):
            rel = variant.get("vision")
            file_entry = next((f for f in variant.get("bundleFiles") or [] if variant.get("directory", "") + "/" + f.get("name", "") == rel), None)
            vision = _verified_bundle_file(model_dir / rel, file_entry)
    elif plan.get("vision"):
        vision = bool(_file_bytes(model_dir / plan["vision"]))

    mtp = True if variant.get("bundle") else (bool(_file_bytes(model_dir / plan["mtp"])) if plan.get("mtp") else None)
    quality = bool(_file_bytes(model_dir / plan["quality"])) if plan.get("quality") else None

    status = {
        "ready": len(missing) == 0 and not problems,
        "missing": missing,
        "problems": problems,
        "vision": bool(vision),
        "mtp": mtp,
        "quality": quality,
        "launchable": launchable,
    }
    if preset_override is not None:
        status["preset_override"] = preset_override
    if not launchable:
        if unavailable_reason and unavailable_reason not in status["problems"]:
            status["problems"].append(unavailable_reason)
        status["ready"] = False
        status["unavailable_reason"] = unavailable_reason
    return status


# ---------------------------------------------------------------------------
# Halogen : téléchargement explicite des poids (reprise + vérification)
# ---------------------------------------------------------------------------

class _HalogenDownloadCancelled(RuntimeError):
    """Annulation coopérative d'un téléchargement Halogen."""


class _HalogenRetryableError(RuntimeError):
    """Échec réseau transitoire pouvant être repris via Range."""


def _safe_relative_path(value: Any, *, label: str) -> str:
    text = str(value or "")
    if not text or text.startswith("/") or "\\" in text or "\x00" in text:
        raise LauncherError(f"Chemin {label} invalide : {value!r}")
    if any(part in ("", ".", "..") for part in text.split("/")):
        raise LauncherError(f"Chemin {label} invalide : {value!r}")
    return text


def _valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _bundle_file_contract(file_entry: Any, variant: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(file_entry, dict):
        raise LauncherError("Entrée bundleFiles invalide (objet attendu)")
    name = _safe_relative_path(file_entry.get("name"), label="de fichier")
    raw_size = file_entry.get("size")
    if isinstance(raw_size, bool) or not isinstance(raw_size, int) or raw_size <= 0:
        raise LauncherError(f"Taille invalide pour {name}: {raw_size!r}")
    size = raw_size
    sha256 = file_entry.get("sha256")
    if not _valid_sha256(sha256):
        raise LauncherError(f"SHA-256 invalide pour {name}: {sha256!r}")
    directory = _safe_relative_path(variant.get("directory"), label="de dossier")
    return {"name": name, "size": size, "sha256": str(sha256), "directory": directory}


# ---------------------------------------------------------------------------
# Preset Loom dérivé (override de model.json sans modifier le bundle vérifié)
# ---------------------------------------------------------------------------

LOOM_PRESET_EXECUTION_BOUNDS: dict[str, tuple[int, int]] = {
    "rows": (1, 4),
    "max_sessions": (1, 1024),
    "admission_overtakes": (0, 1024),
    "context_capacity": (128, 1048576),
    "prefill_capacity": (1, 4096),
    "checkpoint_capacity": (0, 1024),
    "session_cache_capacity": (0, 1024),
    "prefix_cache_capacity": (0, 1024),
    "max_tokens": (1, 1048576),
    "draft_depth": (0, 5),
    "continuation_epochs": (0, 1024),
}


def _loom_preset_override(variant: dict[str, Any]) -> dict[str, Any] | None:
    """Valide et normalise le bloc `loomPresetOverride` du catalogue."""
    if "loomPresetOverride" not in variant or variant.get("loomPresetOverride") is None:
        return None
    if not _is_loom(variant):
        raise LauncherError(
            f"loomPresetOverride n'est valide que pour une variante Loom ({variant.get('id')})."
        )
    raw = variant.get("loomPresetOverride")
    if not isinstance(raw, dict):
        raise LauncherError("loomPresetOverride invalide : objet attendu.")
    unknown = sorted(set(raw) - {"preset", "execution"})
    if unknown:
        raise LauncherError(
            "loomPresetOverride contient des champs inconnus : " + ", ".join(unknown)
        )
    preset = raw.get("preset")
    if (
        not isinstance(preset, str)
        or len(preset) > 64
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", preset) is None
    ):
        raise LauncherError(f"Nom de preset Loom invalide dans loomPresetOverride : {preset!r}")
    execution = raw.get("execution")
    if not isinstance(execution, dict) or not execution:
        raise LauncherError("loomPresetOverride.execution doit être un objet non vide.")
    unknown = sorted(set(execution) - set(LOOM_PRESET_EXECUTION_BOUNDS))
    if unknown:
        raise LauncherError(
            "loomPresetOverride.execution contient des champs inconnus : " + ", ".join(unknown)
        )
    normalized_execution: dict[str, int] = {}
    for name in sorted(execution):
        value = execution[name]
        if isinstance(value, bool) or not isinstance(value, int):
            raise LauncherError(
                f"loomPresetOverride.execution.{name} doit être un entier (reçu {value!r})."
            )
        low, high = LOOM_PRESET_EXECUTION_BOUNDS[name]
        if value < low or value > high:
            raise LauncherError(
                f"loomPresetOverride.execution.{name}={value} hors bornes [{low}, {high}]."
            )
        normalized_execution[name] = value
    return {"preset": preset, "execution": normalized_execution}


def _loom_source_model_entry(variant: dict[str, Any]) -> dict[str, Any]:
    for entry in variant.get("bundleFiles") or []:
        if isinstance(entry, dict) and entry.get("name") == "model.json":
            return _bundle_file_contract(entry, variant)
    raise LauncherError(
        f"La variante Loom {variant.get('id')} n'a pas d'entrée bundleFiles model.json épinglée."
    )


def loom_preset_package_plan(variant: dict[str, Any]) -> dict[str, Any] | None:
    """Calcule le nom déterministe du paquet dérivé pour un override Loom.

    Le nom combine le répertoire source, le contexte cible et un digest SHA-256
    tronqué calculé sur l'override canonique et le SHA-256 épinglé du
    `model.json` source. Aucun fichier n'est créé ici.
    """
    override = _loom_preset_override(variant)
    if override is None:
        return None
    directory = _safe_relative_path(variant.get("directory"), label="de dossier")
    model_entry = _loom_source_model_entry(variant)
    canonical = json.dumps(
        {"override": override, "source_model_sha256": model_entry["sha256"]},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    context_capacity = override["execution"].get("context_capacity")
    suffix = (
        f"-preset-ctx{context_capacity}-{digest[:16]}"
        if context_capacity is not None
        else f"-preset-{digest[:16]}"
    )
    source_path = Path(directory)
    derived_name = source_path.name + suffix
    parent = source_path.parent
    derived_rel = (
        (parent / derived_name).as_posix()
        if str(parent) not in ("", ".")
        else derived_name
    )
    return {
        "enabled": True,
        "preset": override["preset"],
        "execution": override["execution"],
        "override": override,
        "source_checkpoint": directory,
        "derived_checkpoint": derived_rel,
        "derived_name": derived_name,
        "digest": digest,
        "source_model_sha256": model_entry["sha256"],
        "source_model_size": model_entry["size"],
    }


def _render_loom_preset_model(source_bytes: bytes, override: dict[str, Any]) -> bytes:
    try:
        doc = json.loads(source_bytes.decode("utf-8"))
    except Exception as error:
        raise LauncherError(f"model.json Loom source illisible : {error}") from error
    if not isinstance(doc, dict):
        raise LauncherError("model.json Loom source invalide (objet attendu).")
    presets = doc.get("presets")
    if not isinstance(presets, dict):
        raise LauncherError("model.json Loom source sans objet presets.")
    preset_name = str(override["preset"])
    preset = presets.get(preset_name)
    if not isinstance(preset, dict):
        raise LauncherError(
            f"Le preset Loom {preset_name!r} est absent de model.json."
        )
    execution = preset.get("execution")
    if not isinstance(execution, dict):
        raise LauncherError(
            f"Le preset Loom {preset_name!r} de model.json n'a pas d'objet execution."
        )
    for name, value in override["execution"].items():
        execution[name] = value
    return (json.dumps(doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _loom_source_top_level_names(source_dir: Path) -> list[str]:
    try:
        with os.scandir(source_dir) as entries:
            return sorted(entry.name for entry in entries)
    except OSError as error:
        raise LauncherError(
            f"Répertoire Loom source illisible ({source_dir}) : {error}"
        ) from error


def _loom_expected_links(
    source_dir: Path,
    derived_dir: Path,
    source_names: list[str],
) -> dict[str, str]:
    links: dict[str, str] = {}
    for name in source_names:
        if name == "model.json" or name.endswith(".verified.json"):
            continue
        target = os.path.relpath(source_dir / name, derived_dir)
        links[name] = target.replace(os.sep, "/")
    return links


def _validate_loom_derived_package(
    derived_dir: Path,
    expected_model: bytes,
    expected_links: dict[str, str],
) -> list[str]:
    try:
        info = os.lstat(derived_dir)
    except OSError as error:
        return [f"lstat impossible ({error})"]
    if stat_module.S_ISLNK(info.st_mode) or not stat_module.S_ISDIR(info.st_mode):
        return ["le chemin existe mais n'est pas un répertoire ordinaire"]
    try:
        actual_names = set(os.listdir(derived_dir))
    except OSError as error:
        return [f"lecture impossible ({error})"]
    expected_names = {"model.json", *expected_links}
    missing = sorted(expected_names - actual_names)
    extra = sorted(actual_names - expected_names)
    problems: list[str] = []
    if missing:
        problems.append("entrées manquantes : " + ", ".join(missing[:6]))
    if extra:
        problems.append("entrées inattendues : " + ", ".join(extra[:6]))
    model_path = derived_dir / "model.json"
    try:
        model_info = os.lstat(model_path)
    except OSError:
        if "model.json" not in missing:
            problems.append("model.json dérivé introuvable")
    else:
        if stat_module.S_ISLNK(model_info.st_mode) or not stat_module.S_ISREG(model_info.st_mode):
            problems.append("model.json dérivé n'est pas un fichier ordinaire")
        else:
            try:
                if model_path.read_bytes() != expected_model:
                    problems.append("model.json dérivé ne correspond pas au preset attendu")
            except OSError as error:
                problems.append(f"model.json dérivé illisible ({error})")
    for name, expected_target in sorted(expected_links.items()):
        path = derived_dir / name
        try:
            link_info = os.lstat(path)
        except OSError:
            continue
        if not stat_module.S_ISLNK(link_info.st_mode):
            problems.append(f"{name} dérivé n'est pas un lien symbolique")
            continue
        try:
            actual_target = os.readlink(path)
        except OSError as error:
            problems.append(f"lien {name} illisible ({error})")
            continue
        if actual_target != expected_target:
            problems.append(
                f"lien {name} inattendu ({actual_target!r}, attendu {expected_target!r})"
            )
    return problems


def loom_preset_status(
    variant: dict[str, Any],
    model_dir: Path,
) -> dict[str, Any] | None:
    """Valide en lecture seule le paquet Loom dérivé (sans jamais l'écrire)."""
    try:
        plan = loom_preset_package_plan(variant)
    except LauncherError as error:
        if "loomPresetOverride" in variant and variant.get("loomPresetOverride") is not None:
            return {
                "enabled": False,
                "state": "invalid",
                "problems": [str(error)],
            }
        raise
    if plan is None:
        return None
    info: dict[str, Any] = {
        "enabled": True,
        "state": "pending",
        "preset": plan["preset"],
        "execution": plan["execution"],
        "context_capacity": plan["execution"].get("context_capacity"),
        "prefill_capacity": plan["execution"].get("prefill_capacity"),
        "max_tokens": plan["execution"].get("max_tokens"),
        "source_checkpoint": plan["source_checkpoint"],
        "derived_checkpoint": plan["derived_checkpoint"],
        "digest": plan["digest"],
        "source_model_sha256": plan["source_model_sha256"],
        "problems": [],
    }
    source_dir = model_dir / plan["source_checkpoint"]
    derived_dir = model_dir / plan["derived_checkpoint"]
    source_model = source_dir / "model.json"
    try:
        source_info = os.lstat(source_model)
        if stat_module.S_ISLNK(source_info.st_mode) or not stat_module.S_ISREG(source_info.st_mode):
            raise OSError("model.json source non ordinaire")
        source_bytes = source_model.read_bytes()
    except OSError as error:
        if os.path.lexists(source_model):
            info["state"] = "source-invalid"
            info["problems"].append(
                f"model.json source non ordinaire ou illisible ({source_model}) : {error}"
            )
        else:
            info["state"] = "source-missing"
        return info
    if (
        len(source_bytes) != plan["source_model_size"]
        or hashlib.sha256(source_bytes).hexdigest() != plan["source_model_sha256"]
    ):
        info["state"] = "source-invalid"
        info["problems"].append(
            "model.json source ne correspond pas au SHA-256/taille épinglés."
        )
        return info
    try:
        expected_model = _render_loom_preset_model(source_bytes, plan["override"])
    except LauncherError as error:
        info["state"] = "invalid"
        info["problems"].append(str(error))
        return info
    info["derived_model_sha256"] = hashlib.sha256(expected_model).hexdigest()
    try:
        source_names = _loom_source_top_level_names(source_dir)
    except LauncherError as error:
        info["state"] = "source-invalid"
        info["problems"].append(str(error))
        return info
    expected_links = _loom_expected_links(source_dir, derived_dir, source_names)
    if not os.path.lexists(derived_dir):
        info["state"] = "pending"
        return info
    problems = _validate_loom_derived_package(derived_dir, expected_model, expected_links)
    if problems:
        info["state"] = "conflict"
        info["problems"].append(
            f"Paquet Loom dérivé {plan['derived_checkpoint']} non conforme ; "
            "il est préservé et aucun fichier n'est écrasé : "
            + "; ".join(problems[:4])
        )
    else:
        info["state"] = "ready"
    return info


def materialize_loom_preset_package(
    key: str,
    *,
    catalog: dict[str, Any] | None = None,
    model_dir: Path | None = None,
) -> dict[str, Any]:
    """Crée atomiquement le paquet Loom dérivé sous `model_dir`.

    Le bundle source et ses reçus ne sont jamais modifiés. Un répertoire dérivé
    existant non conforme est refusé et conservé tel quel.
    """
    catalog = catalog or load_catalog()
    variants = catalog.get("variants") or {}
    if key not in variants or not isinstance(variants[key], dict):
        raise LauncherError(f"Variante Halogen inconnue : {key}")
    variant = variants[key]
    plan = loom_preset_package_plan(variant)
    if plan is None:
        raise LauncherError(f"La variante {key} n'utilise pas de preset Loom dérivé.")
    model_dir = model_dir or default_halogen_model_dir()
    source_dir = model_dir / plan["source_checkpoint"]
    derived_dir = model_dir / plan["derived_checkpoint"]
    source_model = source_dir / "model.json"
    try:
        source_info = os.lstat(source_model)
        if stat_module.S_ISLNK(source_info.st_mode) or not stat_module.S_ISREG(source_info.st_mode):
            raise LauncherError(
                f"Le model.json source de {key} n'est pas un fichier ordinaire : {source_model}"
            )
        source_bytes = source_model.read_bytes()
    except OSError as error:
        raise LauncherError(
            f"Le model.json source de {key} est introuvable ou illisible ({source_model}) : {error}"
        ) from error
    if (
        len(source_bytes) != plan["source_model_size"]
        or hashlib.sha256(source_bytes).hexdigest() != plan["source_model_sha256"]
    ):
        raise LauncherError(
            f"Le model.json source de {key} ne correspond pas au SHA-256/taille épinglés ; "
            "le paquet dérivé n'est pas créé."
        )
    expected_model = _render_loom_preset_model(source_bytes, plan["override"])
    source_names = _loom_source_top_level_names(source_dir)
    expected_links = _loom_expected_links(source_dir, derived_dir, source_names)
    derived_model_sha256 = hashlib.sha256(expected_model).hexdigest()
    result = {
        "ok": True,
        "key": key,
        "preset": plan["preset"],
        "execution": plan["execution"],
        "digest": plan["digest"],
        "source_checkpoint": plan["source_checkpoint"],
        "derived_checkpoint": plan["derived_checkpoint"],
        "derived_directory": str(derived_dir),
        "derived_model_sha256": derived_model_sha256,
    }
    if os.path.lexists(derived_dir):
        problems = _validate_loom_derived_package(derived_dir, expected_model, expected_links)
        if problems:
            raise LauncherError(
                f"Le paquet Loom dérivé {plan['derived_checkpoint']} existe mais n'est pas "
                "conforme ; aucun fichier dérivé n'est écrasé : " + "; ".join(problems[:4])
            )
        return {**result, "materialized": False, "reused": True}
    try:
        derived_dir.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise LauncherError(
            f"Impossible de créer le dossier parent du paquet dérivé ({derived_dir.parent}) : {error}"
        ) from error
    tmp_dir: Path | None = Path(
        tempfile.mkdtemp(prefix=f".{derived_dir.name}.tmp-", dir=str(derived_dir.parent))
    )
    try:
        os.chmod(tmp_dir, 0o755)
        model_out = tmp_dir / "model.json"
        with model_out.open("wb") as handle:
            handle.write(expected_model)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(model_out, 0o644)
        for name, target in expected_links.items():
            os.symlink(target, tmp_dir / name)
        if os.path.lexists(derived_dir):
            problems = _validate_loom_derived_package(derived_dir, expected_model, expected_links)
            if problems:
                raise LauncherError(
                    f"Le paquet Loom dérivé {plan['derived_checkpoint']} existe mais n'est pas "
                    "conforme ; aucun fichier dérivé n'est écrasé : " + "; ".join(problems[:4])
                )
            return {**result, "materialized": False, "reused": True}
        try:
            os.rename(tmp_dir, derived_dir)
        except OSError as error:
            if os.path.lexists(derived_dir):
                problems = _validate_loom_derived_package(derived_dir, expected_model, expected_links)
                if not problems:
                    return {**result, "materialized": False, "reused": True}
                raise LauncherError(
                    f"Le paquet Loom dérivé {plan['derived_checkpoint']} existe mais n'est pas "
                    "conforme ; aucun fichier dérivé n'est écrasé : " + "; ".join(problems[:4])
                ) from error
            raise LauncherError(
                f"Publication atomique du paquet Loom dérivé impossible ({derived_dir}) : {error}"
            ) from error
        tmp_dir = None
        return {**result, "materialized": True, "reused": False}
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)


LOOM_OVERRIDE_STATE_LABELS: dict[str, str] = {
    "pending": "à matérialiser au démarrage",
    "ready": "prêt",
    "conflict": "conflit",
    "invalid": "invalide",
    "source-missing": "source absente",
    "source-invalid": "source invalide",
}


def loom_override_state_label(state: Any) -> str:
    text = str(state or "")
    return LOOM_OVERRIDE_STATE_LABELS.get(text, text or "inconnu")


def _quote_url_path(path: str) -> str:
    return "/".join(urllib.parse.quote(segment, safe="") for segment in path.split("/"))


def halogen_bundle_source(file_entry: dict[str, Any], variant: dict[str, Any]) -> dict[str, Any]:
    """Résout la source épinglée d'un fichier de bundle (url, asset ou HF).

    Les mêmes règles que Workspace s'appliquent : URL HTTPS sans identifiants,
    asset local au nom sûr, ou fallback Hugging Face sur une révision SHA
    complète de 40 caractères hexadécimaux (jamais une branche mobile).
    """
    name = str(file_entry.get("name") or "")
    if "url" in file_entry and "asset" in file_entry:
        raise LauncherError(f"Le fichier bundle déclare à la fois url et asset : {name}")
    if "url" in file_entry:
        url = file_entry.get("url")
        if not isinstance(url, str) or not url or any(ch.isspace() for ch in url):
            raise LauncherError(f"URL de fichier bundle invalide : {name}")
        try:
            parsed = urllib.parse.urlsplit(url)
        except ValueError as error:
            raise LauncherError(f"URL de fichier bundle invalide : {name}") from error
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
        ):
            raise LauncherError(
                f"L'URL du fichier bundle doit utiliser HTTPS sans identifiants : {name}"
            )
        if parsed.hostname.lower() == "raw.githubusercontent.com":
            segments = [part for part in parsed.path.split("/") if part]
            if len(segments) < 4 or not re.fullmatch(r"[0-9a-f]{40}", segments[2]):
                raise LauncherError(
                    "L'URL raw GitHub du fichier bundle doit être épinglée à un commit "
                    f"(SHA 40 hexadécimal) : {name}"
                )
        return {"source": "url", "url": url, "asset": None}
    if "asset" in file_entry:
        asset_name = file_entry.get("asset")
        if not isinstance(asset_name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", asset_name):
            raise LauncherError(f"Nom d'asset invalide pour le fichier bundle : {name}")
        return {
            "source": "asset",
            "url": f"asset:assets/halogen-assets/{asset_name}",
            "asset": halogen_assets_dir() / asset_name,
        }
    repository = str(file_entry.get("repository") or variant.get("repository") or "").strip()
    revision = str(file_entry.get("revision") or variant.get("revision") or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        raise LauncherError(f"Dépôt Hugging Face invalide ou absent pour le fichier bundle : {name}")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise LauncherError(
            f"Révision Hugging Face non épinglée (SHA 40 hex attendu) pour le fichier bundle : {name}"
        )
    url = (
        f"https://huggingface.co/{repository}/resolve/{revision}/"
        f"{_quote_url_path(name)}"
    )
    return {"source": "huggingface", "url": url, "asset": None}


def _halogen_download_identity(url: str, size: int, sha256: str) -> str:
    return json.dumps(
        {"url": url, "size": int(size), "sha256": sha256},
        separators=(",", ":"),
        ensure_ascii=False,
    )


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex[:8])
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def _write_bundle_receipt(path: Path, file_entry: dict[str, Any], url: str) -> None:
    info = path.stat()
    identity = _halogen_download_identity(
        url, int(file_entry["size"]), str(file_entry["sha256"])
    )
    receipt = {
        "identity": identity,
        "size": int(info.st_size),
        "mtimeMs": info.st_mtime * 1000.0,
    }
    _write_text_atomic(
        Path(str(path) + ".verified.json"),
        json.dumps(receipt, separators=(",", ":"), ensure_ascii=False),
    )


def _read_bundle_receipt(path: Path) -> tuple[str, dict[str, Any] | None, dict[str, Any] | None]:
    receipt_path = Path(str(path) + ".verified.json")
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except Exception:
        return "absent", None, None
    if not isinstance(receipt, dict):
        return "invalid", None, None
    identity = receipt.get("identity")
    if isinstance(identity, str):
        try:
            identity = json.loads(identity)
        except Exception:
            return "invalid", None, receipt
    if not isinstance(identity, dict):
        return "invalid", None, receipt
    return "ok", identity, receipt


def _local_bundle_file_matches(
    path: Path,
    file_entry: dict[str, Any],
    *,
    cancel: threading.Event | None = None,
    checked: dict[tuple[Any, ...], str] | None = None,
    on_check: Callable[[int, int], None] | None = None,
) -> bool:
    """Vérifie un candidat local (reçu rapide, sinon SHA-256 des octets)."""
    try:
        before = path.stat()
    except OSError:
        return False
    if not stat_module.S_ISREG(before.st_mode) or before.st_size != int(file_entry["size"]):
        return False
    state, identity, receipt = _read_bundle_receipt(path)
    if state == "ok" and identity is not None and receipt is not None:
        if (
            receipt.get("size") == before.st_size
            and isinstance(receipt.get("mtimeMs"), (int, float))
            and abs(float(receipt["mtimeMs"]) - before.st_mtime * 1000.0) <= 0.5
            and identity.get("size") == file_entry["size"]
            and _valid_sha256(identity.get("sha256"))
        ):
            return identity.get("sha256") == file_entry["sha256"]
    key = (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
        before.st_ctime_ns,
    )
    if checked is not None and key in checked:
        return checked[key] == file_entry["sha256"]
    digest = hashlib.sha256()
    processed = 0
    if on_check is not None:
        on_check(0, before.st_size)
    try:
        with path.open("rb") as handle:
            while True:
                if cancel is not None and cancel.is_set():
                    raise _HalogenDownloadCancelled()
                chunk = handle.read(HALOGEN_DOWNLOAD_CHUNK)
                if not chunk:
                    break
                digest.update(chunk)
                processed += len(chunk)
                if on_check is not None:
                    on_check(processed, before.st_size)
    except _HalogenDownloadCancelled:
        raise
    except OSError:
        return False
    if cancel is not None and cancel.is_set():
        raise _HalogenDownloadCancelled()
    try:
        after = path.stat()
    except OSError:
        return False
    if (
        before.st_dev != after.st_dev
        or before.st_ino != after.st_ino
        or before.st_size != after.st_size
        or before.st_mtime_ns != after.st_mtime_ns
        or before.st_ctime_ns != after.st_ctime_ns
    ):
        raise LauncherError(
            "Le fichier local a changé pendant sa vérification ; réessayez une fois "
            f"l'écriture terminée : {path}"
        )
    sha = digest.hexdigest()
    if checked is not None:
        checked[key] = sha
    return sha == file_entry["sha256"]


def _bundle_candidates(
    model_dir: Path,
    variant: dict[str, Any],
    file_entry: dict[str, Any],
    directory: str,
    catalog: dict[str, Any] | None,
) -> list[Path]:
    name = str(file_entry["name"])
    sha256 = str(file_entry["sha256"])
    size = int(file_entry["size"])
    target = model_dir / directory / name
    candidates: list[Path] = []

    def add(path: Path) -> None:
        if path == target or path in candidates:
            return
        try:
            info = path.stat()
        except OSError:
            return
        if stat_module.S_ISREG(info.st_mode) and info.st_size == size:
            candidates.append(path)

    add(model_dir / name)
    variants = (catalog or {}).get("variants") or {}
    for other in variants.values():
        if not isinstance(other, dict) or not other.get("bundle"):
            continue
        other_dir = str(other.get("directory") or "")
        if not other_dir or other_dir == directory:
            continue
        for other_file in other.get("bundleFiles") or []:
            if (
                isinstance(other_file, dict)
                and other_file.get("name") == name
                and other_file.get("sha256") == sha256
                and int(other_file.get("size") or 0) == size
            ):
                add(model_dir / other_dir / name)
                break
    presets_dir = model_dir / "presets"
    try:
        entries = sorted(presets_dir.iterdir(), key=lambda item: item.name)
    except OSError:
        entries = []
    for entry in entries:
        try:
            if entry.is_dir():
                add(entry / name)
        except OSError:
            continue
    return candidates


def halogen_download_plan(
    key: str,
    catalog: dict[str, Any] | None = None,
    model_dir: Path | None = None,
) -> dict[str, Any]:
    """Planifie le téléchargement des poids d'une variante (lecture seule).

    Ne contacte aucun serveur et n'écrit rien : inspecte le catalogue épinglé,
    les fichiers déjà présents/vérifiés et les candidats locaux réutilisables.
    """
    catalog = catalog or load_catalog()
    variants = catalog.get("variants") or {}
    if key not in variants or not isinstance(variants[key], dict):
        raise LauncherError(f"Variante Halogen inconnue : {key}")
    variant = variants[key]
    supported, support_reason = halogen_download_support(variant)
    if not supported:
        raise LauncherError(f"Téléchargement des poids indisponible pour {key} : {support_reason}")
    directory = _safe_relative_path(variant.get("directory"), label="de dossier")
    bundle_files = variant.get("bundleFiles")
    if not isinstance(bundle_files, list) or not bundle_files:
        raise LauncherError(f"Aucun bundleFiles épinglé pour la variante {key}")
    model_dir = model_dir or default_halogen_model_dir()
    entries: list[dict[str, Any]] = []
    problems: list[str] = []
    seen: set[str] = set()
    for raw in bundle_files:
        contract = _bundle_file_contract(raw, variant)
        name = contract["name"]
        size = contract["size"]
        sha256 = contract["sha256"]
        rel = f"{directory}/{name}"
        if rel in seen:
            raise LauncherError(f"Fichier bundle en double dans {key} : {rel}")
        seen.add(rel)
        source = halogen_bundle_source(raw, variant)
        url = source["url"]
        identity = _halogen_download_identity(url, size, sha256)
        target = model_dir / directory / name
        state = "missing"
        problem = ""
        candidate: str | None = None
        candidates: list[str] = []
        try:
            info = target.lstat()
        except OSError:
            info = None
        if info is not None:
            if not stat_module.S_ISREG(info.st_mode):
                state = "conflict"
                problem = f"{rel} existe mais n'est pas un fichier régulier ; il est préservé."
            elif info.st_size != size:
                state = "conflict"
                problem = (
                    f"{rel} fait {info.st_size} octets ; ce package épinglé exige {size}. "
                    "Le fichier existant est préservé."
                )
            else:
                receipt_state, receipt_identity, _receipt = _read_bundle_receipt(target)
                receipt_sha = (
                    receipt_identity.get("sha256")
                    if receipt_state == "ok" and isinstance(receipt_identity, dict)
                    else None
                )
                if receipt_sha and receipt_sha != sha256:
                    state = "conflict"
                    problem = (
                        f"{rel} appartient à une autre révision ; ce package exige sha256 "
                        f"{sha256}. Le fichier existant est préservé."
                    )
                elif _verified_bundle_file(target, raw):
                    state = "verified"
                else:
                    state = "present_unverified"
        else:
            candidate_paths = _bundle_candidates(model_dir, variant, raw, directory, catalog)
            verified_candidates = [
                path for path in candidate_paths if _verified_bundle_file(path, raw)
            ]
            if verified_candidates:
                state = "local_reuse"
                candidate = str(verified_candidates[0])
            elif candidate_paths:
                state = "local_check"
                candidates = [str(path) for path in candidate_paths]
        if problem:
            problems.append(problem)
        entries.append(
            {
                "name": name,
                "rel": rel,
                "target": str(target),
                "size": size,
                "sha256": sha256,
                "optional": bool(raw.get("optional")) if isinstance(raw, dict) else False,
                "source": source["source"],
                "url": url,
                "asset": str(source["asset"]) if source.get("asset") is not None else None,
                "identity": identity,
                "state": state,
                "candidate": candidate,
                "candidates": candidates,
                "problem": problem,
            }
        )
    ready_states = ("verified", "local_reuse")
    pending = [entry for entry in entries if entry["state"] not in ready_states]
    ready_entries = [entry for entry in entries if entry["state"] in ready_states]
    missing_required = [
        entry["rel"]
        for entry in entries
        if entry["state"] not in ready_states and not entry["optional"]
    ]
    return {
        "key": key,
        "label": variant.get("label") or key,
        "model_dir": str(model_dir),
        "directory": directory,
        "supported": True,
        "files_total": len(entries),
        "bytes_total": sum(int(entry["size"]) for entry in entries),
        "files_ready": len(ready_entries),
        "bytes_ready": sum(int(entry["size"]) for entry in ready_entries),
        "files_pending": len(pending),
        "bytes_pending": sum(int(entry["size"]) for entry in pending),
        "files_download": sum(
            1 for entry in entries if entry["state"] in ("missing", "local_check")
        ),
        "bytes_download": sum(
            int(entry["size"])
            for entry in entries
            if entry["state"] in ("missing", "local_check")
        ),
        "files_verify": sum(
            1 for entry in entries if entry["state"] == "present_unverified"
        ),
        "bytes_verify": sum(
            int(entry["size"])
            for entry in entries
            if entry["state"] == "present_unverified"
        ),
        "missing": [entry["rel"] for entry in pending],
        "missing_required": missing_required,
        "problems": problems,
        "ready": not missing_required,
        "complete": not pending and not problems,
        "entries": entries,
    }


def _default_open_url(url: str, headers: dict[str, str], timeout: float) -> Any:
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout)


def _response_status(response: Any) -> int:
    status = getattr(response, "status", None)
    if status is None:
        getcode = getattr(response, "getcode", None)
        status = getcode() if callable(getcode) else 200
    try:
        return int(status)
    except (TypeError, ValueError):
        return 200


def _header_value(headers: Any, name: str) -> str:
    if headers is None:
        return ""
    value: Any = None
    try:
        value = headers.get(name)
        if value is None:
            lower = name.lower()
            for key in headers.keys():
                if str(key).lower() == lower:
                    value = headers.get(key)
                    break
    except Exception:
        value = None
    return "" if value is None else str(value)


class HalogenDownloadTask:
    """Télécharge explicitement les poids Halogen manquants (jamais automatique).

    - Sources par fichier : URL HTTPS épinglée, asset local vérifié ou fallback
      Hugging Face sur une révision SHA complète.
    - Reprise via `<fichier>.partial` + `<fichier>.partial.json` (identité
      URL/taille/sha256) et en-tête HTTP Range.
    - Vérification taille + SHA-256 avant publication atomique et écriture du
      reçu `.verified.json` compatible avec `_verified_bundle_file`.
    - Réutilisation locale : fichier déjà vérifié, fichier existant de même
      taille revérifié par SHA-256, ou candidat identique lié par hardlink.
    - Un fichier en conflit n'est jamais écrasé ni supprimé.
    - Sans `allow_download=True`, `run()` refuse avant toute écriture ou requête.
    """

    def __init__(
        self,
        key: str,
        cfg: dict[str, Any] | None = None,
        catalog: dict[str, Any] | None = None,
        model_dir: Path | None = None,
        *,
        allow_download: bool = False,
        open_url: Callable[[str, dict[str, str], float], Any] | None = None,
        cancel_event: threading.Event | None = None,
        chunk_size: int = HALOGEN_DOWNLOAD_CHUNK,
        timeout: float = 60.0,
        max_attempts: int = HALOGEN_DOWNLOAD_ATTEMPTS,
    ) -> None:
        self.key = str(key)
        self.cfg = cfg or {}
        self.catalog = catalog or load_catalog()
        self.model_dir = model_dir or default_halogen_model_dir()
        self.allow_download = bool(allow_download)
        self._open_url = open_url or _default_open_url
        self._cancel = cancel_event or threading.Event()
        self.chunk_size = max(1, int(chunk_size))
        self.timeout = float(timeout)
        self.max_attempts = max(1, int(max_attempts))
        self._lock = threading.Lock()
        self._checked_content: dict[tuple[Any, ...], str] = {}
        self.plan: dict[str, Any] | None = None
        self._status: dict[str, Any] = {
            "running": True,
            "phase": "preparing",
            "detail": "Préparation du téléchargement des poids Halogen…",
            "key": self.key,
            "label": self.key,
            "files_total": 0,
            "files_done": 0,
            "files_downloaded": 0,
            "files_assets": 0,
            "files_reused": 0,
            "bytes_total": 0,
            "bytes_done": 0,
            "percent": 0.0,
            "current_file": "",
            "cancelled": False,
            "errors": [],
            "result": None,
        }

    # -- état ---------------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._status, ensure_ascii=False))

    def _set_status(self, **changes: Any) -> dict[str, Any]:
        with self._lock:
            self._status.update(changes)
            return json.loads(json.dumps(self._status, ensure_ascii=False))

    def _report(
        self,
        progress: Callable[[dict[str, Any]], None] | None,
        **changes: Any,
    ) -> dict[str, Any]:
        state = self._set_status(**changes)
        if progress is not None:
            try:
                progress(state)
            except Exception:
                pass
        return state

    def cancel(self) -> None:
        self._cancel.set()
        with self._lock:
            if self._status.get("running"):
                self._status["detail"] = "Annulation demandée — fichiers partiels conservés…"

    def _check_cancel(self) -> None:
        if self._cancel.is_set():
            raise _HalogenDownloadCancelled()

    # -- opérations fichier -------------------------------------------------
    def _sha256_file(self, path: Path, on_progress: Callable[[int, int], None] | None = None) -> str:
        digest = hashlib.sha256()
        total = _file_bytes(path)
        processed = 0
        try:
            with path.open("rb") as handle:
                while True:
                    self._check_cancel()
                    chunk = handle.read(self.chunk_size)
                    if not chunk:
                        break
                    digest.update(chunk)
                    processed += len(chunk)
                    if on_progress is not None:
                        on_progress(processed, total)
        except _HalogenDownloadCancelled:
            raise
        except OSError as error:
            raise LauncherError(f"Lecture impossible de {path} : {error}") from error
        return digest.hexdigest()

    def _verify_existing_target(
        self,
        target: Path,
        raw: dict[str, Any],
        entry: dict[str, Any],
        progress: Callable[[dict[str, Any]], None] | None,
        *,
        completed_base: int,
        total_bytes: int,
    ) -> None:
        try:
            info = target.stat()
        except OSError as error:
            raise LauncherError(f"Fichier existant illisible : {entry['rel']}") from error
        if not stat_module.S_ISREG(info.st_mode):
            raise LauncherError(f"{entry['rel']} n'est pas un fichier régulier ; il est préservé.")
        if info.st_size != int(entry["size"]):
            raise LauncherError(
                f"{entry['rel']} fait {info.st_size} octets ; ce package épinglé exige "
                f"{entry['size']}. Le fichier existant est préservé."
            )
        if _verified_bundle_file(target, raw):
            return
        self._report(
            progress,
            phase="verifying",
            current_file=entry["rel"],
            detail=f"Vérification SHA-256 de {entry['rel']}…",
        )
        last_report = [0.0]

        def on_check(checked: int, total: int) -> None:
            now = time.monotonic()
            if now - last_report[0] >= 0.5:
                last_report[0] = now
                self._report(
                    progress,
                    phase="verifying",
                    current_file=entry["rel"],
                    detail=(
                        f"Vérification SHA-256 de {entry['rel']} — "
                        f"{format_bytes(checked)} / {format_bytes(total)}"
                    ),
                )

        if self._sha256_file(target, on_check) != entry["sha256"]:
            raise LauncherError(
                f"{entry['rel']} ne correspond pas au SHA-256 épinglé ; le fichier existant est préservé."
            )
        _write_bundle_receipt(target, raw, str(entry["url"]))

    def _try_link_candidate(self, candidate: Path, target: Path) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(candidate, target)
        except FileExistsError:
            raise
        except OSError as error:
            if getattr(error, "errno", None) in (errno.EXDEV, errno.EPERM, errno.EACCES):
                raise LauncherError(
                    "Un fichier local correspondant existe mais ne peut pas être lié "
                    f"(hardlink) : {error}. Conservez la bibliothèque et le preset sur le "
                    "même système de fichiers ; aucun téléchargement en double n'a été lancé."
                ) from error
            raise LauncherError(
                f"Réutilisation locale impossible pour {target.name} : {error}"
            ) from error

    def _install_asset(
        self,
        entry: dict[str, Any],
        raw: dict[str, Any],
    ) -> str:
        asset_value = entry.get("asset")
        if not asset_value:
            raise LauncherError(f"Asset local introuvable pour {entry['rel']}")
        asset_path = Path(str(asset_value))
        try:
            data = asset_path.read_bytes()
        except OSError as error:
            raise LauncherError(
                f"Asset local indisponible pour {entry['rel']} ({asset_path}) : {error}"
            ) from error
        if len(data) != int(entry["size"]):
            raise LauncherError(
                f"Asset local {asset_path.name} : taille {len(data)} au lieu de "
                f"{entry['size']} ; fichier préservé."
            )
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise LauncherError(
                f"Asset local {asset_path.name} : SHA-256 incorrect ; fichier préservé."
            )
        target = Path(entry["target"])
        target.parent.mkdir(parents=True, exist_ok=True)
        created = False
        try:
            with target.open("xb") as handle:
                created = True
                handle.write(data)
                handle.flush()
                try:
                    os.fsync(handle.fileno())
                except OSError:
                    pass
        except FileExistsError:
            return "existing"
        except Exception:
            if created:
                try:
                    target.unlink()
                except OSError:
                    pass
            raise
        _write_bundle_receipt(target, raw, str(entry["url"]))
        return "asset"

    def _stream_to_partial(
        self,
        entry: dict[str, Any],
        partial: Path,
        progress: Callable[[dict[str, Any]], None] | None,
        *,
        completed_base: int,
        total_bytes: int,
    ) -> None:
        size = int(entry["size"])
        url = str(entry["url"])
        existing = partial.stat().st_size if partial.exists() else 0
        if existing > size:
            raise LauncherError(
                f"Le fichier partiel {entry['rel']} dépasse la taille attendue "
                f"({existing} > {size}) ; il est conservé."
            )
        if existing == size:
            return
        headers = {
            "User-Agent": "BlackRiver-Launcher/1.0",
            "Accept": "*/*",
            "Accept-Encoding": "identity",
        }
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
        self._report(
            progress,
            phase="downloading",
            current_file=entry["rel"],
            bytes_done=min(completed_base + existing, total_bytes),
            percent=(
                round(min(100.0, 100.0 * (completed_base + existing) / total_bytes), 1)
                if total_bytes > 0
                else 0.0
            ),
            detail=(
                f"{entry['rel']} — reprise à {format_bytes(existing)} / {format_bytes(size)}"
                if existing > 0
                else f"{entry['rel']} — téléchargement ({format_bytes(size)})…"
            ),
        )
        response: Any = None
        try:
            try:
                response = self._open_url(url, headers, self.timeout)
            except urllib.error.HTTPError:
                raise
            status = _response_status(response)
            if status not in (200, 206):
                raise LauncherError(f"Réponse HTTP {status} pour {entry['rel']}.")
            if existing > 0 and status == 200:
                raise LauncherError(
                    f"Le serveur n'a pas honoré la reprise pour {entry['rel']} ; le fichier "
                    "partiel existant est conservé. Réessayez plus tard."
                )
            if status == 206:
                content_range = _header_value(
                    getattr(response, "headers", None), "Content-Range"
                )
                match = re.match(r"^bytes (\d+)-(\d+)/(\d+)$", content_range.strip())
                if not match:
                    raise LauncherError(
                        f"Réponse de plage HTTP invalide pour {entry['rel']} ; le fichier partiel est conservé."
                    )
                start, end, total = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
                if start != existing or end < start or end >= size or total != size:
                    raise LauncherError(
                        f"Réponse de plage HTTP incohérente pour {entry['rel']} ; le fichier partiel est conservé."
                    )
                mode = "ab" if existing > 0 else "wb"
                received = existing
            else:
                mode = "wb"
                received = 0
            partial.parent.mkdir(parents=True, exist_ok=True)
            with partial.open(mode) as output:
                while True:
                    self._check_cancel()
                    chunk = response.read(self.chunk_size)
                    if not chunk:
                        break
                    self._check_cancel()
                    output.write(chunk)
                    received += len(chunk)
                    if received > size:
                        output.flush()
                        raise LauncherError(
                            f"Le serveur a envoyé plus d'octets que prévu pour {entry['rel']} ; "
                            "le fichier partiel est conservé."
                        )
                    output.flush()
                    done = min(completed_base + received, total_bytes)
                    percent = (100.0 * done / total_bytes) if total_bytes > 0 else 0.0
                    self._report(
                        progress,
                        phase="downloading",
                        current_file=entry["rel"],
                        bytes_done=done,
                        percent=round(max(0.0, min(100.0, percent)), 1),
                        detail=(
                            f"{entry['rel']} — {format_bytes(received)} / {format_bytes(size)}"
                        ),
                    )
            if received != size:
                raise _HalogenRetryableError(
                    f"Téléchargement incomplet pour {entry['rel']} "
                    f"({received} / {size} octets) ; reprise possible."
                )
        finally:
            if response is not None:
                close = getattr(response, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass

    def _download_network(
        self,
        entry: dict[str, Any],
        raw: dict[str, Any],
        progress: Callable[[dict[str, Any]], None] | None,
        *,
        completed_base: int,
        total_bytes: int,
    ) -> None:
        target = Path(entry["target"])
        size = int(entry["size"])
        sha256 = str(entry["sha256"])
        identity = str(entry["identity"])
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        meta = target.with_name(target.name + ".partial.json")
        if partial.exists():
            try:
                previous = meta.read_text(encoding="utf-8")
            except OSError:
                previous = ""
            if previous != identity:
                raise LauncherError(
                    f"Le fichier partiel {entry['rel']} appartient à une autre révision ; "
                    "il est conservé."
                )
        else:
            _write_text_atomic(meta, identity)
        last_error: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            self._check_cancel()
            try:
                self._stream_to_partial(
                    entry,
                    partial,
                    progress,
                    completed_base=completed_base,
                    total_bytes=total_bytes,
                )
                last_error = None
                break
            except _HalogenDownloadCancelled:
                raise
            except urllib.error.HTTPError as error:
                try:
                    error.close()
                except Exception:
                    pass
                code = int(getattr(error, "code", 0) or 0)
                last_error = LauncherError(
                    f"Réponse HTTP {code} pour {entry['rel']}."
                )
                if code in (400, 401, 403, 404, 410, 416):
                    break
            except LauncherError:
                raise
            except _HalogenRetryableError as error:
                last_error = error
            except Exception as error:
                last_error = error
            if attempt < self.max_attempts:
                self._report(
                    progress,
                    phase="reconnecting",
                    current_file=entry["rel"],
                    detail=(
                        f"Reprise de {entry['rel']} après erreur "
                        f"({getattr(last_error, 'message', None) or last_error})…"
                    ),
                )
                if self._cancel.wait(min(0.2 * attempt, 0.5)):
                    raise _HalogenDownloadCancelled()
        if last_error is not None:
            if isinstance(last_error, LauncherError):
                raise last_error
            raise LauncherError(
                f"Téléchargement de {entry['rel']} impossible après "
                f"{self.max_attempts} tentative(s) : {last_error}"
            )
        actual_size = partial.stat().st_size if partial.exists() else -1
        if actual_size != size:
            raise LauncherError(
                f"Téléchargement incomplet pour {entry['rel']} "
                f"({actual_size} / {size} octets) ; le fichier partiel est conservé."
            )
        self._report(
            progress,
            phase="verifying",
            current_file=entry["rel"],
            detail=f"Vérification SHA-256 de {entry['rel']}…",
        )
        last_report = [0.0]

        def on_check(checked: int, total: int) -> None:
            now = time.monotonic()
            if now - last_report[0] >= 0.5:
                last_report[0] = now
                self._report(
                    progress,
                    phase="verifying",
                    current_file=entry["rel"],
                    detail=(
                        f"Vérification SHA-256 de {entry['rel']} — "
                        f"{format_bytes(checked)} / {format_bytes(total)}"
                    ),
                )

        if self._sha256_file(partial, on_check) != sha256:
            raise LauncherError(
                f"SHA-256 incorrect pour {entry['rel']} ; le fichier partiel est conservé "
                "pour inspection."
            )
        if target.exists():
            raise LauncherError(
                f"Le fichier {entry['rel']} est apparu pendant le téléchargement ; "
                "le fichier existant et le partiel sont conservés."
            )
        os.replace(partial, target)
        _write_bundle_receipt(target, raw, str(entry["url"]))
        try:
            meta.unlink()
        except OSError:
            pass

    # -- exécution ----------------------------------------------------------
    def run(self, progress: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
        if not self.allow_download:
            raise LauncherError(
                "Téléchargement des poids Halogen refusé : accord explicite requis "
                "(dialogue de confirmation dans l'interface ou --yes en CLI)."
            )
        files_downloaded = 0
        files_assets = 0
        files_reused = 0
        files_done = 0
        bytes_done = 0
        errors: list[str] = []
        error_code = ""
        cancelled = False
        work_entries: list[dict[str, Any]] = []
        pending: list[dict[str, Any]] = []
        total_bytes = 0
        plan: dict[str, Any] | None = None
        try:
            plan = halogen_download_plan(self.key, self.catalog, self.model_dir)
            self.plan = plan
            label = str(plan.get("label") or self.key)
            if plan["problems"]:
                raise LauncherError(
                    "Téléchargement refusé, fichiers existants préservés :\n  - "
                    + "\n  - ".join(plan["problems"])
                )
            variant = self.catalog["variants"][self.key]
            raw_by_rel = {
                f"{variant.get('directory')}/{item.get('name')}": item
                for item in variant.get("bundleFiles") or []
                if isinstance(item, dict)
            }
            entries = list(plan.get("entries") or [])
            already = [entry for entry in entries if entry["state"] == "verified"]
            files_reused = len(already)
            work_entries = [entry for entry in entries if entry["state"] != "verified"]
            total_bytes = sum(int(entry["size"]) for entry in work_entries)
            self._report(
                progress,
                running=True,
                phase="preparing",
                key=self.key,
                label=label,
                files_total=len(work_entries),
                files_done=0,
                files_downloaded=0,
                files_assets=0,
                files_reused=files_reused,
                bytes_total=total_bytes,
                bytes_done=0,
                percent=0.0,
                current_file="",
                cancelled=False,
                errors=[],
                detail=(
                    f"{len(work_entries)} fichier(s) à télécharger/vérifier "
                    f"({format_bytes(total_bytes)}), {len(already)} déjà vérifié(s)."
                    if work_entries
                    else "Aucun fichier manquant : rien à télécharger (fichiers déjà vérifiés sur disque)."
                ),
            )

            def check_callback(entry: dict[str, Any]):
                last = [0.0]

                def on_check(checked: int, total: int) -> None:
                    now = time.monotonic()
                    if now - last[0] >= 0.5:
                        last[0] = now
                        self._report(
                            progress,
                            phase="checking",
                            current_file=entry["rel"],
                            detail=(
                                f"Vérification locale de {entry['rel']} — "
                                f"{format_bytes(checked)} / {format_bytes(total)}"
                            ),
                        )

                return on_check

            # Passe 1 : réutilisation locale et vérification des fichiers existants.
            for entry in work_entries:
                self._check_cancel()
                raw = raw_by_rel[entry["rel"]]
                target = Path(entry["target"])
                reused = False
                if target.exists():
                    self._verify_existing_target(
                        target,
                        raw,
                        entry,
                        progress,
                        completed_base=bytes_done,
                        total_bytes=total_bytes,
                    )
                    reused = True
                elif entry["state"] in ("local_reuse", "local_check"):
                    candidates: list[Path] = []
                    if entry.get("candidate"):
                        candidates.append(Path(entry["candidate"]))
                    for value in entry.get("candidates") or []:
                        candidate_path = Path(value)
                        if candidate_path not in candidates:
                            candidates.append(candidate_path)
                    for candidate in candidates:
                        self._check_cancel()
                        self._report(
                            progress,
                            phase="checking",
                            current_file=entry["rel"],
                            detail=f"Vérification locale de {entry['rel']} depuis {candidate}…",
                        )
                        if not candidate.exists():
                            continue
                        if not _local_bundle_file_matches(
                            candidate,
                            raw,
                            cancel=self._cancel,
                            checked=self._checked_content,
                            on_check=check_callback(entry),
                        ):
                            continue
                        try:
                            self._try_link_candidate(candidate, target)
                        except FileExistsError:
                            self._verify_existing_target(
                                target,
                                raw,
                                entry,
                                progress,
                                completed_base=bytes_done,
                                total_bytes=total_bytes,
                            )
                        else:
                            _write_bundle_receipt(target, raw, str(entry["url"]))
                        reused = True
                        break
                if reused:
                    files_done += 1
                    bytes_done += int(entry["size"])
                    files_reused += 1
                    self._report(
                        progress,
                        files_done=files_done,
                        files_reused=files_reused,
                        bytes_done=min(bytes_done, total_bytes),
                        percent=(
                            round(min(100.0, 100.0 * bytes_done / total_bytes), 1)
                            if total_bytes > 0
                            else 100.0
                        ),
                        detail=(
                            f"{files_done}/{len(work_entries)} fichier(s) traité(s) — "
                            f"{format_bytes(bytes_done)} / {format_bytes(total_bytes)}"
                        ),
                    )
                else:
                    pending.append(entry)

            # Passe 2 : téléchargement réseau ou copie d'asset local.
            for entry in pending:
                self._check_cancel()
                raw = raw_by_rel[entry["rel"]]
                target = Path(entry["target"])
                size = int(entry["size"])
                if target.exists():
                    self._verify_existing_target(
                        target,
                        raw,
                        entry,
                        progress,
                        completed_base=bytes_done,
                        total_bytes=total_bytes,
                    )
                    files_reused += 1
                elif entry["source"] == "asset":
                    outcome = self._install_asset(entry, raw)
                    if outcome == "existing":
                        self._verify_existing_target(
                            target,
                            raw,
                            entry,
                            progress,
                            completed_base=bytes_done,
                            total_bytes=total_bytes,
                        )
                        files_reused += 1
                    else:
                        files_assets += 1
                else:
                    self._download_network(
                        entry,
                        raw,
                        progress,
                        completed_base=bytes_done,
                        total_bytes=total_bytes,
                    )
                    files_downloaded += 1
                files_done += 1
                bytes_done += size
                self._report(
                    progress,
                    files_done=files_done,
                    files_downloaded=files_downloaded,
                    files_assets=files_assets,
                    files_reused=files_reused,
                    bytes_done=min(bytes_done, total_bytes),
                    percent=(
                        round(min(100.0, 100.0 * bytes_done / total_bytes), 1)
                        if total_bytes > 0
                        else 100.0
                    ),
                    detail=(
                        f"{files_done}/{len(work_entries)} fichier(s) traité(s) — "
                        f"{format_bytes(bytes_done)} / {format_bytes(total_bytes)}"
                    ),
                )
        except _HalogenDownloadCancelled:
            cancelled = True
        except LauncherError as error:
            error_code = "halogen_download_error"
            errors.append(str(error))
        except Exception as error:
            error_code = "halogen_download_failed"
            errors.append(str(error))
        if self._cancel.is_set() and not errors and not cancelled:
            cancelled = True
        ready = False
        missing: list[str] = []
        problems: list[str] = []
        try:
            status = halogen_weight_status(
                self.key, catalog=self.catalog, model_dir=self.model_dir
            )
            ready = bool(status.get("ready"))
            missing = list(status.get("missing") or [])
            problems = list(status.get("problems") or [])
        except Exception:
            pass
        ok = bool(not cancelled and not errors)
        result: dict[str, Any] = {
            "ok": ok,
            "cancelled": cancelled,
            "error_code": error_code,
            "errors": list(errors),
            "key": self.key,
            "label": str((plan or {}).get("label") or self.key),
            "model_dir": str(self.model_dir),
            "files_total": len(work_entries),
            "files_done": files_done,
            "files_downloaded": files_downloaded,
            "files_assets": files_assets,
            "files_reused": files_reused,
            "bundle_files_total": len((plan or {}).get("entries") or []),
            "bytes_total": total_bytes,
            "bytes_done": min(bytes_done, total_bytes) if total_bytes else bytes_done,
            "ready": ready,
            "missing": missing,
            "problems": problems,
        }
        if cancelled:
            phase = "cancelled"
            detail = "Téléchargement annulé — les fichiers partiels sont conservés pour reprise."
        elif errors:
            phase = "error"
            detail = errors[0]
        else:
            phase = "done"
            detail = (
                f"Téléchargement terminé : {files_downloaded} fichier(s) téléchargé(s), "
                f"{files_assets} copié(s) depuis les assets locaux, "
                f"{files_reused} déjà vérifié(s)."
            )
        self._report(
            progress,
            running=False,
            phase=phase,
            detail=detail,
            current_file="",
            cancelled=cancelled,
            errors=list(errors),
            files_done=files_done,
            files_downloaded=files_downloaded,
            files_assets=files_assets,
            files_reused=files_reused,
            bytes_done=result["bytes_done"],
            percent=(
                100.0
                if phase == "done"
                else (self.snapshot().get("percent", 0.0) or 0.0)
            ),
            result=result,
        )
        return result


def download_halogen_weights(
    key: str,
    cfg: dict[str, Any] | None = None,
    catalog: dict[str, Any] | None = None,
    *,
    model_dir: Path | None = None,
    allow_download: bool = False,
    open_url: Callable[[str, dict[str, str], float], Any] | None = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
    cancel: threading.Event | None = None,
    chunk_size: int = HALOGEN_DOWNLOAD_CHUNK,
    max_attempts: int = HALOGEN_DOWNLOAD_ATTEMPTS,
) -> dict[str, Any]:
    """Raccourci explicite : télécharge/vérifie les poids d'une variante Halogen."""
    task = HalogenDownloadTask(
        key,
        cfg=cfg,
        catalog=catalog,
        model_dir=model_dir,
        allow_download=allow_download,
        open_url=open_url,
        cancel_event=cancel,
        chunk_size=chunk_size,
        max_attempts=max_attempts,
    )
    return task.run(progress=progress)


def local_halogen_images() -> list[str]:
    result = run_cmd(["podman", "images", "--format", "{{.Repository}}:{{.Tag}}"], timeout=10)
    if result["code"] != 0:
        return []
    seen: list[str] = []
    for line in result["stdout"].splitlines():
        line = line.strip()
        if line and line not in seen:
            seen.append(line)
    return seen


def choose_halogen_image(
    catalog: dict[str, Any],
    variant: dict[str, Any],
    draft: dict[str, Any],
    local_images: list[str] | None = None,
) -> tuple[str | None, str]:
    """Choisit une image locale satisfaisant minimumVersion / imageTag / draft."""
    repo = catalog["image_repo"]
    if local_images is None:
        local_images = local_halogen_images()
    required_tag = variant.get("imageTag")
    if required_tag:
        full = f"{repo}:{required_tag}"
        if full not in local_images:
            return None, f"image requise absente localement : {full}"
        return full, ""
    minimum = _max_version(variant.get("minimumVersion"), draft.get("minimumVersion"))
    candidates: list[tuple[tuple[int, int, int], str]] = []
    prefix = repo + ":"
    for ref in local_images:
        if not ref.startswith(prefix):
            continue
        tag = ref[len(prefix):]
        parts = semver_parts(tag)
        if parts is None:
            continue
        if minimum and compare_semver(tag, minimum) < 0:
            continue
        candidates.append((parts, tag))
    if not candidates:
        if not local_images:
            return None, "podman indisponible ou aucune image Halogen locale"
        suffix = f" >= {minimum}" if minimum else ""
        return None, f"aucune image locale {repo}*{suffix}"
    best = max(candidates)[1]
    return f"{repo}:{best}", ""


def _image_tag(image: str | None) -> str:
    if not image or ":" not in image.rsplit("/", 1)[-1]:
        return ""
    return image.rsplit(":", 1)[-1]


def _variant_native_context(variant: dict[str, Any]) -> int:
    native = variant.get("nativeContext")
    if native:
        return int(native)
    return 1048576 if variant.get("geometry") == "inkling" else 262144


def _profile_yarn(profile_name: str, variant: dict[str, Any]) -> int:
    profile = HALOGEN_CONTEXT_PROFILES[profile_name]
    if _variant_native_context(variant) >= profile["context"]:
        return 0
    return profile["yarn"]


def _variant_allows_vision(variant: dict[str, Any], image_tag: str) -> bool:
    if variant.get("geometry") != "qwen4a3":
        return True
    if not variant.get("vision"):
        return False
    minimum = variant.get("visionMinimumVersion")
    if minimum and compare_semver(image_tag, minimum) < 0:
        return False
    return True


def _is_loom(variant: dict[str, Any]) -> bool:
    return bool(variant.get("loom")) or variant.get("geometry") == "loom"


def _dense27_kv8_blocked(variant: dict[str, Any]) -> bool:
    return variant.get("geometry") == "dense27"


def _hard_memlock_bytes() -> float | None:
    try:
        text = Path("/proc/self/limits").read_text(encoding="utf-8")
    except OSError:
        return None
    match = re.search(r"^Max locked memory\s+(\S+)\s+(\S+)\s+bytes\s*$", text, re.M)
    if not match:
        return None
    if match.group(2) == "unlimited":
        return math.inf
    try:
        return float(match.group(2))
    except ValueError:
        return None


def _weight_lock_ready(weights_gib: float) -> bool:
    hard = _hard_memlock_bytes()
    required = math.ceil((weights_gib + 2) * GIB)
    return hard == math.inf or (hard is not None and hard >= required)


def host_memory() -> dict[str, Any]:
    out: dict[str, Any] = {
        "mem_total_gib": 0.0,
        "mem_available_gib": 0.0,
        "gtt_total_gib": 0.0,
        "gtt_used_gib": 0.0,
        "gtt_free_gib": 0.0,
        "vram_total_gib": 0.0,
        "vram_used_gib": 0.0,
        "hard_memlock_bytes": None,
    }
    try:
        meminfo: dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if ":" in line:
                name, rest = line.split(":", 1)
                parts = rest.strip().split()
                if parts and parts[0].isdigit():
                    meminfo[name] = int(parts[0]) * 1024
        total = meminfo.get("MemTotal", 0)
        available = meminfo.get("MemAvailable", 0)
        cma_total = meminfo.get("CmaTotal", 0)
        cma_free = meminfo.get("CmaFree", 0)
        if cma_free:
            available = max(0, available - min(cma_free, cma_total if cma_total else cma_free))
        out["mem_total_gib"] = round(total / GIB, 2)
        out["mem_available_gib"] = round(available / GIB, 2)
    except OSError:
        pass
    for card in sorted(Path("/sys/class/drm").glob("card*/device")):
        gtt_total = card / "mem_info_gtt_total"
        if gtt_total.is_file():
            try:
                out["gtt_total_gib"] = round(int(gtt_total.read_text().strip()) / GIB, 2)
                out["gtt_used_gib"] = round(int((card / "mem_info_gtt_used").read_text().strip()) / GIB, 2)
                out["gtt_free_gib"] = round(out["gtt_total_gib"] - out["gtt_used_gib"], 2)
            except Exception:
                pass
            try:
                if (card / "mem_info_vram_total").is_file():
                    out["vram_total_gib"] = round(int((card / "mem_info_vram_total").read_text().strip()) / GIB, 2)
                    out["vram_used_gib"] = round(int((card / "mem_info_vram_used").read_text().strip()) / GIB, 2)
            except Exception:
                pass
            break
    hard = _hard_memlock_bytes()
    out["hard_memlock_bytes"] = None if hard is None else ("unlimited" if hard == math.inf else int(hard))
    return out


# ---------------------------------------------------------------------------
# Estimation mémoire Halogen
# ---------------------------------------------------------------------------

def _qwen4_arena_gib(prefill: int) -> float:
    return 6.0 + 3.1 * prefill / 32768.0


# Valeurs Workspace publiées pour les presets Loom historique (NemoChonk,
# KV Q8_0 1M). Les paquets DeepSeek-V4.1 publient leur propre budget dans le
# catalogue ; ne pas leur appliquer l'arène NemoChonk.
# Pour DeepSeek-V4.1 à 1 048 576 tokens (override chat rows=4, max_sessions=4,
# prefill=2048, max_tokens=8192, pins=2) : storage.loom donne une arène
# pool+récurrentiel de 1 716 575 744 o (1,5987 GiB, budget 1,60 GiB) et
# 134 972 416 o hors arène (0,1257 GiB). Le travail hôte ajoute les tampons
# prepare.loom : ~0,006 GiB pour SelfSynth (budget total 0,14 GiB) et
# ~1,2314 GiB pour VQ13, staging MoE compris (budget total 1,36 GiB). Ces
# budgets proviennent de formules et de sondes stub, pas d'une inférence 1M
# réelle ; le preset source épinglé reste à 65 536.
LOOM_ARENA_BASE_GIB = 21.4
LOOM_CARRY_BASE_GIB = 2.66


def _loom_budget_gib(variant: dict[str, Any], key: str, default: float, slots: int) -> float:
    try:
        base = float(variant.get(key, default))
    except (TypeError, ValueError):
        base = default
    return base * (slots / 4.0)


def _halogen_kv_gib(variant: dict[str, Any], pool: int, kv8: bool, slots: int) -> float:
    geometry = variant.get("geometry")
    if geometry == "dense27":
        return pool * (41360 if kv8 else 74816) / GIB
    if geometry == "inkling":
        return pool * 36864 / GIB
    if geometry == "qwen4a3":
        return pool * (14456 if kv8 else 25280) / GIB + 1 / 16
    if _is_loom(variant):
        return _loom_budget_gib(variant, "loomArenaGiB", LOOM_ARENA_BASE_GIB, slots)
    return pool / 262144.0 * (4.1 if kv8 else 7.2)


def _halogen_working_gib(variant: dict[str, Any], prefill: int, image_tag: str, slots: int) -> float:
    geometry = variant.get("geometry")
    if geometry == "dense27":
        return 10.0 + 6.0 * prefill / 32768.0
    if geometry == "inkling":
        return 10.0
    if _is_loom(variant):
        return _loom_budget_gib(variant, "loomCarryGiB", LOOM_CARRY_BASE_GIB, slots)
    if geometry == "qwen4a3":
        return _qwen4_arena_gib(prefill) + 3.8 + 7 / 16
    if variant.get("ngram"):
        return 3.8 + 8.8 * prefill / 32768.0 + 0.12 + 0.67
    if (variant.get("id") == "w4b" or variant.get("memoryFamily") == "w4b") and compare_semver(image_tag, "0.18.10") >= 0:
        return 9.5 + 3.1 * prefill / 32768.0 + 0.12 + 0.67
    return 4.6 + 16.7 * prefill / 32768.0


def _halogen_gpu_gib(variant: dict[str, Any], pool: int, prefill: int, kv8: bool, slots: int) -> float:
    geometry = variant.get("geometry")
    if geometry == "qwen4a3":
        return _halogen_kv_gib(variant, pool, kv8, slots) + _qwen4_arena_gib(prefill)
    if geometry:
        return _halogen_kv_gib(variant, pool, kv8, slots) + _halogen_working_gib(variant, prefill, "", slots)
    if variant.get("ngram"):
        return (
            pool * (16712 if kv8 else 29500) / GIB
            + 120586240 / GIB
            + 8.8 * prefill / 32768.0
        )
    return _halogen_kv_gib(variant, pool, kv8, slots) + _halogen_working_gib(variant, prefill, "", slots)


def _halogen_vision_gib(variant: dict[str, Any], vision_gib_in_bundle: float) -> float:
    return vision_gib_in_bundle


# ---------------------------------------------------------------------------
# Spécification de lancement Halogen (args validés + estimation)
# ---------------------------------------------------------------------------

def _normalise_halogen_options(cfg: dict[str, Any], overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    options = dict(cfg.get("halogen") or {})
    if overrides:
        options.update({k: v for k, v in overrides.items() if v is not None or k in ("kv_pool_positions", "vision", "prefill_max_tok")})
    return options


def halogen_launch_spec(
    key: str,
    cfg: dict[str, Any] | None = None,
    *,
    overrides: dict[str, Any] | None = None,
    catalog: dict[str, Any] | None = None,
    model_dir: Path | None = None,
    local_images: list[str] | None = None,
    require_ready: bool = False,
) -> dict[str, Any]:
    """Construit la commande podman complète et l'estimation mémoire GTT/RAM."""
    cfg = cfg or load_config()
    catalog = catalog or load_catalog()
    variants = catalog["variants"]
    if key not in variants:
        raise LauncherError(f"Variante Halogen inconnue : {key}")
    variant = variants[key]
    launchable, unavailable_reason = halogen_variant_launchability(variant)
    if not launchable:
        raise LauncherError(f"Variante Halogen {key} non lançable : {unavailable_reason}")
    draft = halogen_draft(variant)
    model_dir = model_dir or default_halogen_model_dir()
    options = _normalise_halogen_options(cfg, overrides)

    profile_name = str(options.get("context_profile") or "1m")
    if profile_name not in HALOGEN_CONTEXT_PROFILES:
        raise LauncherError(f"Profil de contexte Halogen inconnu : {profile_name} (native ou 1m)")
    profile = HALOGEN_CONTEXT_PROFILES[profile_name]
    geometry = variant.get("geometry")
    qwen4 = geometry == "qwen4a3"
    inkling = geometry == "inkling"
    loom = _is_loom(variant)

    status = halogen_weight_status(key, catalog=catalog, model_dir=model_dir)
    if require_ready and not status["ready"]:
        details: list[str] = []
        if status["missing"]:
            preview = ", ".join(status["missing"][:4])
            details.append(
                f"{len(status['missing'])} fichier(s) manquant(s) : {preview}"
            )
        if status["problems"]:
            details.append("; ".join(status["problems"][:3]))
        raise LauncherError(
            f"Variante {key} incomplète : "
            + (" ; ".join(details) if details else "état non prêt")
        )

    image, image_error = choose_halogen_image(catalog, variant, draft, local_images)
    if require_ready and not image:
        raise LauncherError(image_error or "image Halogen indisponible localement")
    image_tag = _image_tag(image) or "0.0.0"

    # Contexte, slots KV et pool KV : configurables séparément (sauf Loom/Inkling).
    context = profile["context"]
    prefill_capacity: int | None = None
    loom_plan = loom_preset_package_plan(variant) if loom else None
    if loom:
        # Le preset du paquet fixe le contexte et la capacité de prefill. Un
        # override catalogue est appliqué à un model.json dérivé, sans toucher
        # au bundle source vérifié.
        execution = (loom_plan or {}).get("execution") or {}
        context = int(
            execution.get("context_capacity")
            or variant.get("nativeContext")
            or 1048576
        )
        slots = int(variant.get("loomSlots") or execution.get("max_sessions") or 4)
        pool = context
        max_tok = int(execution.get("max_tokens") or 8192)
        prefill_capacity = int(
            execution.get("prefill_capacity")
            or variant.get("loomPrefillCapacity")
            or max_tok
        )
        cap = max(65536, max_tok)
    elif inkling:
        slots = 1
        pool = context
        max_tok = profile["max_tok"]
        cap = context
    else:
        slots = options.get("kv_slots")
        try:
            slots = int(slots) if slots is not None else 1
        except (TypeError, ValueError):
            raise LauncherError("HALOGEN_KV_SLOTS doit être un entier")
        if slots < 1 or slots > 16:
            raise LauncherError("HALOGEN_KV_SLOTS doit être compris entre 1 et 16")
        raw_pool = options.get("kv_pool_positions")
        if raw_pool in (None, "", 0, "0"):
            pool = context
        else:
            try:
                pool = int(raw_pool)
            except (TypeError, ValueError):
                raise LauncherError("HALOGEN_KV_POOL_POSITIONS doit être un entier")
            if pool < 512 or pool > 16 * 1024 * 1024:
                raise LauncherError("HALOGEN_KV_POOL_POSITIONS doit être compris entre 512 et 16777216")
        max_tok = profile["max_tok"]
        cap = context

    preset_name = (loom_plan or {}).get("preset") or "chat"
    checkpoint_rel = (loom_plan or {}).get("derived_checkpoint") or halogen_checkpoint_name(variant)
    prefill_override = options.get("prefill_max_tok")
    if loom:
        # Le preset fixe la capacité de prefill ; l'option de plafonnement
        # générique ne s'applique pas aux paquets Loom.
        prefill = int(prefill_capacity if prefill_capacity is not None else max_tok)
    elif prefill_override in (None, ""):
        prefill = max_tok
    else:
        try:
            prefill = max(1024, min(max_tok, int(prefill_override)))
        except (TypeError, ValueError):
            raise LauncherError("prefill_max_tok doit être un entier")

    kv8_requested = bool(options.get("kv8"))
    if kv8_requested and (loom or _dense27_kv8_blocked(variant)):
        if loom:
            raise LauncherError("Les presets Loom utilisent leur propre cache KV Q8_0 ; HALOGEN_KV8 ne s'applique pas.")
        raise LauncherError("Le preset Qwen3.8-27B HT4 utilise un cache KV 16 bits ; HALOGEN_KV8 est bloqué.")

    vision_option = options.get("vision")
    if loom:
        # La branche Loom ne transmet aucune tour vision au runtime : ne pas
        # annoncer une vision active même si la config globale la demande.
        use_vision = False
    else:
        requested_vision = status["vision"] if vision_option is None else bool(vision_option)
        use_vision = bool(requested_vision and _variant_allows_vision(variant, image_tag))

    vision_gib = 0.0
    if use_vision:
        if variant.get("bundle") and variant.get("vision"):
            rel = variant["vision"]
            entry = next((f for f in variant.get("bundleFiles") or [] if variant.get("directory", "") + "/" + f.get("name", "") == rel), None)
            vision_gib = (float(entry.get("size") or 0) / GIB) if entry else 0.84
        elif variant.get("ngram"):
            vision_gib = 0.84

    weights_gib = float(draft.get("weightsGiB", variant.get("weightsGiB", 0)) or 0)
    kv_gib = 0.0 if (loom or inkling) and False else _halogen_kv_gib(variant, pool, kv8_requested, slots)
    if inkling:
        kv_gib = _halogen_kv_gib(variant, pool, False, slots)
    working_gib = _halogen_working_gib(variant, prefill, image_tag, slots)
    total_gib = weights_gib + kv_gib + working_gib + vision_gib
    gpu_gib = _halogen_gpu_gib(variant, pool, prefill, kv8_requested, slots)
    estimate = {
        "weights_gib": round(weights_gib, 2),
        "kv_gib": round(kv_gib, 2),
        "working_gib": round(working_gib, 2),
        "vision_gib": round(vision_gib, 2),
        "total_gib": round(total_gib, 2),
        "gpu_gib": round(gpu_gib, 2),
        "context": context,
        "pool_positions": pool,
        "slots": slots,
        "prefill_max_tok": prefill,
        "prefill_capacity": prefill_capacity,
        "max_tok": max_tok,
    }

    loom_package = None
    if loom:
        loom_package = {
            "preset": preset_name,
            "checkpoint": checkpoint_rel,
            "source_checkpoint": variant.get("directory", ""),
            "derived_checkpoint": (loom_plan or {}).get("derived_checkpoint"),
            "prefill_capacity": prefill_capacity,
            "override": loom_plan is not None,
        }

    container_name = str(options.get("container_name") or "blackriver-launcher-halogen").strip()
    api_port = int(options.get("api_port") or 8741)
    if container_name == WORKSPACE_CONTAINER:
        raise LauncherError("Le nom de conteneur réservé à Workspace ne peut pas être réutilisé.")
    if api_port in (WORKSPACE_HALOGEN_PORT, WORKSPACE_DEEPRIVER_PORT) or api_port == int(cfg.get("deepriver", {}).get("port", 8092)):
        raise LauncherError(f"Le port {api_port} est réservé à Workspace/DeepRiver ; choisissez un port dédié (8741 par défaut).")
    if not image:
        # Aperçu possible sans image : arguments non construits.
        return {
            "key": key,
            "variant": variant,
            "label": variant.get("label") or key,
            "draft": draft,
            "image": None,
            "image_error": image_error,
            "image_tag": image_tag,
            "model_id": halogen_model_id(key),
            "context_profile": profile_name,
            "context": context,
            "slots": slots,
            "pool": pool,
            "kv8": kv8_requested,
            "vision": use_vision,
            "max_tok": max_tok,
            "prefill_max_tok": prefill,
            "prefill_capacity": prefill_capacity,
            "loom_package": loom_package,
            "derived_checkpoint": (loom_plan or {}).get("derived_checkpoint"),
            "weights_lock": False,
            "estimate": estimate,
            "args": [],
            "container_name": container_name,
            "api_port": api_port,
            "status": status,
            "ready": bool(status["ready"] and image),
        }

    model_id = halogen_model_id(key)
    args: list[str] = [
        "run", "-d", "--pull=never", "--name", container_name,
        "--label", f"{LAUNCHER_LABEL_KEY}={LAUNCHER_LABEL_VALUE}",
        "--label", f"{VARIANT_LABEL_KEY}={key}",
        "--label", f"{INSTANCE_LABEL_KEY}={model_id}",
        # L'entrypoint lit HALOGEN_API_PORT (défaut 8731 dans l'image) ; on le
        # fixe au port dédié du launcher et on publie le même port côté hôte.
        "-p", f"127.0.0.1:{api_port}:{api_port}",
        "--device", "/dev/kfd", "--device", "/dev/dri",
    ]
    if variant.get("embeddedDraft") and qwen4:
        args.append("--init")
    args += ["--group-add", "keep-groups"]
    args += ["--security-opt", "seccomp=unconfined", "--ipc=host", "--ulimit", "memlock=-1:-1"]
    if not loom:
        args += ["-e", f"HALOGEN_CTX={context}"]
    args += [
        "-e", f"HALOGEN_CHECKPOINT=/models/{checkpoint_rel}",
    ]
    if variant.get("ngram"):
        args += ["-e", f"HALOGEN_NGRAM_TABLE=/models/{variant['ngram']}"]
    if variant.get("ngram") or variant.get("tokenizerDirectory"):
        args += ["-e", f"HALOGEN_TOKENIZER=/models/{variant.get('tokenizerDirectory') or 'tokenizer'}"]
    args += ["-e", f"HALOGEN_MODEL_ID={model_id}", "-e", f"HALOGEN_API_PORT={api_port}"]
    environment: dict[str, Any] = {}
    environment.update(variant.get("environment") or {})
    environment.update(draft.get("environment") or {})
    for name, value in environment.items():
        args += ["-e", f"{name}={value}"]

    prompt_cache_dir = str(options.get("prompt_cache_dir") or "").strip()
    weights_lock = profile_name == "1m" and _weight_lock_ready(weights_gib)

    if inkling:
        args += [
            "-e", "HALOGEN_KV_SLOTS=1",
            "-e", f"HALOGEN_INK_KV_POOL_POSITIONS={context}",
            "-e", "HALOGEN_INK_MTP=1",
            "-e", f"HALOGEN_INK_VISION={'/models/' + variant['vision'] if use_vision else '0'}",
            "-e", f"HALOGEN_MAX_TOKENS_CAP={context}",
            "-e", f"HALOGEN_QUEUE_TIMEOUT={math.ceil(context / 10) + 1800}",
            "-e", "HALOGEN_KEEPALIVE_TIMEOUT=300",
            "-e", "HALOGEN_SSE_KEEPALIVE_S=10",
            "-v", f"{model_dir}:/models:ro",
            image,
        ]
    elif loom:
        args += ["--unsetenv", "HALOGEN_CTX", "--unsetenv", "HALOGEN_ROPE_YARN"]
        args += [
            "-e", f"HALOGEN_LOOM_PRESET={preset_name}",
            "-e", "HALOGEN_LOOM_MODE=native",
            "-e", f"HALOGEN_KV_SLOTS={slots}",
            "-e", f"HALOGEN_MAX_TOKENS_DEFAULT={max_tok}",
            "-e", f"HALOGEN_MAX_TOKENS_CAP={cap}",
        ]
        if prompt_cache_dir:
            args += ["-v", f"{prompt_cache_dir}:/cache:rw", "-e", "HALOGEN_CACHE_DIR=/cache", "-e", "HALOGEN_CACHE_DISK_GIB=64"]
        args += ["-v", f"{model_dir}:/models:ro", image]
    else:
        if kv8_requested:
            args += ["-e", "HALOGEN_KV8=1"]
        yarn = _profile_yarn(profile_name, variant)
        if yarn:
            args += ["-e", f"HALOGEN_ROPE_YARN={yarn}"]
        if weights_lock:
            args += ["-e", "HALOGEN_WEIGHTS_LOCK=1"]
        args += [
            "-e", f"HALOGEN_KV_SLOTS={slots}",
            "-e", f"HALOGEN_KV_POOL_POSITIONS={pool}",
            "-e", f"HALOGEN_MAX_TOK={max_tok}",
            "-e", "HALOGEN_DRAFTER_DEFAULT=1",
            "-e", "HALOGEN_PROMPT_CACHE=2",
            "-e", "HALOGEN_RETRY_GRACE_S=0",
        ]
        if use_vision:
            args += ["-e", "HALOGEN_VISION_TOWER=" + (f"/models/{variant['vision']}" if qwen4 else "1")]
        args += [
            "-e", f"HALOGEN_MAX_TOKENS_CAP={cap}",
            "-e", f"HALOGEN_QUEUE_TIMEOUT={math.ceil(context / 10) + 1800}",
            "-e", "HALOGEN_KEEPALIVE_TIMEOUT=300",
            "-e", "HALOGEN_SSE_KEEPALIVE_S=10",
        ]
        if prompt_cache_dir:
            args += ["-v", f"{prompt_cache_dir}:/cache", "-e", "HALOGEN_CACHE_DIR=/cache"]
        args += ["-v", f"{model_dir}:/models:ro", image]

    return {
        "key": key,
        "variant": variant,
        "label": variant.get("label") or key,
        "draft": draft,
        "image": image,
        "image_error": "",
        "image_tag": image_tag,
        "model_id": model_id,
        "context_profile": profile_name,
        "context": context,
        "slots": slots,
        "pool": pool,
        "kv8": kv8_requested,
        "vision": use_vision,
        "max_tok": max_tok,
        "prefill_max_tok": prefill,
        "prefill_capacity": prefill_capacity,
        "loom_package": loom_package,
        "derived_checkpoint": (loom_plan or {}).get("derived_checkpoint"),
        "weights_lock": weights_lock,
        "estimate": estimate,
        "args": args,
        "container_name": container_name,
        "api_port": api_port,
        "status": status,
        "ready": bool(status["ready"] and image),
    }


# ---------------------------------------------------------------------------
# Détection des processus, conteneurs, ports, GPU
# ---------------------------------------------------------------------------

def read_proc_cmdline(pid: int) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return ""
    return raw.replace(b"\0", b" ").decode("utf-8", "replace").strip()


def read_proc_starttime(pid: int | str) -> str:
    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    # Le champ comm peut contenir des espaces/parenthèses : on coupe après le dernier ')'.
    index = text.rfind(")")
    if index < 0:
        return ""
    rest = text[index + 2:].split()
    # rest[0] = champ 3 (state) ; starttime = champ 22 -> index 19.
    return rest[19] if len(rest) > 19 else ""


def proc_identity(pid: int, expected_binary: str, expected_starttime: str = "", require_serve: bool = True) -> tuple[bool, str, str]:
    if not pid or not Path(f"/proc/{int(pid)}").is_dir():
        return False, "", ""
    cmdline = read_proc_cmdline(pid)
    starttime = read_proc_starttime(pid)
    if not cmdline:
        return False, cmdline, starttime
    if expected_binary and expected_binary not in cmdline:
        return False, cmdline, starttime
    if require_serve and "serve" not in cmdline:
        return False, cmdline, starttime
    if expected_starttime and starttime != expected_starttime:
        return False, cmdline, starttime
    return True, cmdline, starttime


def port_in_use(port: int) -> bool:
    result = run_cmd(["ss", "-ltnH"], timeout=4)
    if result["code"] == 0:
        for line in result["stdout"].splitlines():
            parts = line.split()
            if len(parts) >= 4:
                local = parts[3]
                if ":" in local and local.rsplit(":", 1)[1] == str(port):
                    return True
        return False
    # Repli : tentative de connexion locale.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def kfd_workloads() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    root = Path("/sys/class/kfd/kfd/proc")
    try:
        pids = sorted(int(p.name) for p in root.iterdir() if p.name.isdigit())
    except OSError:
        return rows
    for pid in pids:
        cmdline = read_proc_cmdline(pid)
        if not cmdline:
            continue
        rows.append({"pid": pid, "cmdline": cmdline[:240]})
    return rows


def podman_ps_running() -> list[dict[str, str]]:
    result = run_cmd(["podman", "ps", "--format", "{{.Names}}\t{{.Image}}\t{{.Ports}}"], timeout=8)
    if result["code"] != 0:
        return []
    rows: list[dict[str, str]] = []
    for line in result["stdout"].splitlines():
        parts = line.split("\t")
        if not parts or not parts[0].strip():
            continue
        rows.append({
            "name": parts[0].strip(),
            "image": (parts[1] if len(parts) > 1 else "").strip(),
            "ports": (parts[2] if len(parts) > 2 else "").strip(),
        })
    return rows


def podman_inspect(name_or_id: str) -> dict[str, Any] | None:
    result = run_cmd(["podman", "inspect", name_or_id], timeout=8)
    if result["code"] != 0:
        lowered = (result["stderr"] + result["stdout"]).lower()
        if "no such" in lowered or "no container" in lowered or "does not exist" in lowered:
            return None
        raise LauncherError(f"podman inspect a échoué pour {name_or_id} : {_tail(result['stderr'] or result['stdout'], 500)}")
    try:
        data = json.loads(result["stdout"])
        if isinstance(data, list) and data:
            return data[0]
        if isinstance(data, dict):
            return data
    except Exception as error:
        raise LauncherError(f"réponse podman inspect illisible : {error}") from error
    return None


# ---------------------------------------------------------------------------
# Halogène : statut, démarrage, arrêt, journaux
# ---------------------------------------------------------------------------

def _http_json(url: str, timeout: float = 1.0) -> Any:
    try:
        request = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8", "replace"))
    except Exception:
        return None


def _http_ok(url: str, timeout: float = 1.0) -> bool:
    try:
        request = urllib.request.Request(url)
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return 200 <= response.status < 300
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Halogen : mise à jour de l'image runtime (jamais le conteneur ni les poids)
# ---------------------------------------------------------------------------

def _halogen_image_repo(catalog: dict[str, Any] | None = None) -> str:
    repo = ""
    if isinstance(catalog, dict):
        repo = str(catalog.get("image_repo") or "").strip()
    return (repo or HALOGEN_IMAGE_REPO).rstrip("/")


def _strip_v_prefix(value: Any) -> str:
    text = str(value or "").strip()
    if text[:1].lower() == "v":
        text = text[1:]
    return text


def halogen_image_for(version: str | None, catalog: dict[str, Any] | None = None) -> str:
    tag = _strip_v_prefix(version)
    if not tag:
        return ""
    return f"{_halogen_image_repo(catalog)}:{tag}"


def halogen_runtime_state() -> dict[str, Any]:
    state = read_state(HALOGEN_RUNTIME_STATE)
    return state if isinstance(state, dict) else {}


def halogen_current_version(
    catalog: dict[str, Any] | None = None,
    local_images: list[str] | None = None,
) -> str:
    """Version Halogen courante : état enregistré, sinon tag local semver le plus haut."""
    catalog = catalog or load_catalog()
    stored = _strip_v_prefix(halogen_runtime_state().get("imageVersion"))
    if semver_parts(stored):
        return stored
    if local_images is None:
        local_images = local_halogen_images()
    prefix = _halogen_image_repo(catalog) + ":"
    versions: list[str] = []
    for ref in local_images:
        if not str(ref).startswith(prefix):
            continue
        tag = str(ref)[len(prefix):]
        if semver_parts(tag):
            versions.append(tag)
    if not versions:
        return ""
    return max(versions, key=lambda value: semver_parts(value) or (0, 0, 0))


def halogen_latest_version(timeout: float = 15.0) -> str:
    tags = _http_json(HALOGEN_TAGS_API, timeout=max(1.0, float(timeout)))
    if not isinstance(tags, list):
        raise LauncherError("service de tags Halogen injoignable ou réponse invalide")
    versions: list[str] = []
    for item in tags:
        if not isinstance(item, dict):
            continue
        name = _strip_v_prefix(item.get("name"))
        if semver_parts(name):
            versions.append(name)
    if not versions:
        raise LauncherError("le service de tags Halogen n'a renvoyé aucun tag semver")
    return max(versions, key=lambda value: semver_parts(value) or (0, 0, 0))


def halogen_check_update(
    cfg: dict[str, Any] | None = None,
    catalog: dict[str, Any] | None = None,
    *,
    local_images: list[str] | None = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Compare la version Halogen locale/état à la dernière image publiée.

    Lecture seule : aucun pull, aucune écriture d'état. Le résultat suit la
    sémantique Workspace (`checkUpdate`), sans version embarquée dans le launcher.
    """
    _ = cfg
    catalog = catalog or load_catalog()
    local = list(local_images) if local_images is not None else local_halogen_images()
    current_version = halogen_current_version(catalog, local)
    current_image = halogen_image_for(current_version, catalog)
    image_installed = bool(current_image and current_image in local)
    latest_version = current_version
    warning = ""
    try:
        latest_version = halogen_latest_version(timeout=timeout)
    except LauncherError as error:
        warning = f"Update check failed: {error}"
    latest_image_installed: bool | None = None
    # Rattrapage Workspace : une image 0.22.2 locale reste retenue si le service
    # de tags est en retard ou indisponible.
    if compare_semver(latest_version, HALOGEN_QWEN4_VISION_VERSION) < 0:
        fallback_image = halogen_image_for(HALOGEN_QWEN4_VISION_VERSION, catalog)
        if fallback_image in local:
            latest_version = HALOGEN_QWEN4_VISION_VERSION
            latest_image_installed = True
    update_available = compare_semver(latest_version, current_version) > 0
    latest_image = halogen_image_for(latest_version, catalog)
    if latest_image_installed is None:
        latest_image_installed = (latest_image in local) if update_available else image_installed
    result: dict[str, Any] = {
        "currentVersion": current_version,
        "latestVersion": latest_version,
        "updateAvailable": bool(update_available),
        "currentImage": current_image,
        "latestImage": latest_image,
        "imageInstalled": bool(image_installed),
        "latestImageInstalled": bool(latest_image_installed),
        "modelDir": str(default_halogen_model_dir()),
        "modelPreserved": True,
        "statePath": str(state_dir() / HALOGEN_RUNTIME_STATE),
        "logPath": str(state_dir() / HALOGEN_UPDATE_LOG),
    }
    if warning:
        result["warning"] = warning
    return result


def halogen_update_plan(
    check: dict[str, Any],
    catalog: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Traduit un résultat de `halogen_check_update` en action concrète."""
    catalog = catalog or load_catalog()
    if check.get("warning") and not check.get("updateAvailable"):
        return {
            "status": "check-failed",
            "targetVersion": "",
            "targetImage": "",
            "needsPull": False,
            "message": str(check.get("warning") or ""),
        }
    if not check.get("updateAvailable") and check.get("imageInstalled"):
        return {
            "status": "current",
            "targetVersion": str(check.get("currentVersion") or ""),
            "targetImage": str(check.get("currentImage") or ""),
            "needsPull": False,
            "message": "",
        }
    target_version = (
        str(check.get("latestVersion") or "")
        if check.get("updateAvailable")
        else str(check.get("currentVersion") or "")
    )
    target_image = halogen_image_for(target_version, catalog) if target_version else ""
    return {
        "status": "update" if target_version and target_image else "check-failed",
        "targetVersion": target_version,
        "targetImage": target_image,
        "needsPull": not bool(check.get("latestImageInstalled")),
        "message": "" if target_version and target_image else str(check.get("warning") or "aucune version Halogen cible déterminée"),
    }


def _halogen_update_log(event: str, payload: dict[str, Any] | None = None) -> None:
    record: dict[str, Any] = {
        "at": _now_iso(),
        "ts": int(time.time() * 1000),
        "event": event,
    }
    if payload:
        record.update(payload)
    try:
        directory = state_dir()
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / HALOGEN_UPDATE_LOG).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    except Exception:
        pass


def halogen_perform_update(
    cfg: dict[str, Any] | None = None,
    catalog: dict[str, Any] | None = None,
    *,
    allow_pull: bool = False,
    local_images: list[str] | None = None,
    timeout: float = 15.0,
    pull_timeout: float | None = 1800.0,
) -> dict[str, Any]:
    """Télécharge (sur accord explicite) et enregistre l'image Halogen cible.

    Le conteneur actif n'est jamais arrêté ni redémarré et les poids ne sont
    jamais touchés. Sans `allow_pull=True`, un pull nécessaire est refusé.
    """
    catalog = catalog or load_catalog()
    check = halogen_check_update(
        cfg, catalog, local_images=local_images, timeout=timeout
    )
    log_path = str(state_dir() / HALOGEN_UPDATE_LOG)
    plan = halogen_update_plan(check, catalog)
    if plan["status"] == "check-failed":
        _halogen_update_log(
            "check-failed",
            {"warning": plan["message"], "currentVersion": check.get("currentVersion")},
        )
        return {**check, "status": "check-failed", "warning": plan["message"]}
    if plan["status"] == "current":
        _halogen_update_log("current", {"version": check.get("currentVersion")})
        return {
            **check,
            "status": "current",
            "pulled": False,
            "logPath": log_path,
        }

    target_version = plan["targetVersion"]
    target_image = plan["targetImage"]
    pulled = False
    if plan["needsPull"]:
        if not allow_pull:
            raise LauncherError(
                f"Téléchargement de l'image Halogen requis : {target_image}. "
                "Relancez avec --yes (CLI) ou confirmez dans l'interface ; "
                "aucun pull n'est effectué sans accord explicite."
            )
        _halogen_update_log(
            "pull-start",
            {
                "image": target_image,
                "fromVersion": check.get("currentVersion"),
                "toVersion": target_version,
            },
        )
        pull = run_cmd(["podman", "pull", target_image], timeout=pull_timeout)
        output = (pull.get("stdout") or "") + ("\n" if pull.get("stdout") and pull.get("stderr") else "") + (pull.get("stderr") or "")
        detail = _tail(output, 600)
        if pull.get("code") != 0:
            _halogen_update_log(
                "pull-failed",
                {
                    "image": target_image,
                    "code": pull.get("code"),
                    "timedOut": bool(pull.get("timed_out")),
                    "detail": detail,
                },
            )
            raise LauncherError(
                f"échec du téléchargement de l'image {target_image} : "
                f"{detail or 'podman pull a échoué'}"
            )
        pulled = True
        _halogen_update_log("pull-done", {"image": target_image})

    now_ms = int(time.time() * 1000)
    previous_state = halogen_runtime_state()
    state = {
        **previous_state,
        "imageVersion": target_version,
        "previousVersion": str(check.get("currentVersion") or ""),
        "lastUpdateAt": now_ms,
        "updatedAt": now_ms,
    }
    write_state(HALOGEN_RUNTIME_STATE, state)
    _halogen_update_log(
        "updated",
        {
            "image": target_image,
            "previousVersion": state["previousVersion"],
            "version": target_version,
            "pulled": pulled,
        },
    )
    return {
        "status": "updated",
        "previousVersion": state["previousVersion"],
        "currentVersion": target_version,
        "latestVersion": target_version,
        "updateAvailable": False,
        "currentImage": target_image,
        "latestImage": target_image,
        "imageInstalled": True,
        "latestImageInstalled": True,
        "modelDir": str(default_halogen_model_dir()),
        "modelPreserved": True,
        "statePath": str(state_dir() / HALOGEN_RUNTIME_STATE),
        "logPath": log_path,
        "pulled": pulled,
        "state": state,
    }


def _inspect_summary(info: dict[str, Any] | None) -> dict[str, Any]:
    if not info:
        return {}
    config = info.get("Config") or {}
    state = info.get("State") or {}
    labels = config.get("Labels") or {}
    return {
        "id": info.get("Id", ""),
        "name": str(info.get("Name", "")).lstrip("/"),
        "image": config.get("Image", ""),
        "labels": labels,
        "running": bool(state.get("Running")),
        "status": str(state.get("Status", "")),
        "exit_code": state.get("ExitCode"),
        "started_at": state.get("StartedAt", ""),
        "finished_at": state.get("FinishedAt", ""),
    }


def halogen_status(cfg: dict[str, Any] | None = None, *, query_health: bool = True) -> dict[str, Any]:
    cfg = cfg or load_config()
    options = cfg["halogen"]
    container_name = str(options.get("container_name") or "blackriver-launcher-halogen")
    api_port = int(options.get("api_port") or 8741)
    record = read_state("halogen.json")
    out: dict[str, Any] = {
        "engine": "halogen",
        "container_name": container_name,
        "api_port": api_port,
        "record": record,
        "container": None,
        "exists": False,
        "owned": False,
        "running": False,
        "ready": False,
        "stale_record": False,
        "foreign_container": False,
        "health": None,
        "model_present": None,
        "model_id": record.get("model_id") if record else None,
    }
    try:
        info = podman_inspect(container_name)
    except LauncherError as error:
        out["error"] = str(error)
        return out
    summary = _inspect_summary(info)
    if not summary:
        if record:
            out["stale_record"] = True
        if query_health and _http_json(f"http://127.0.0.1:{api_port}/health", 0.5) is not None:
            out["port_answered"] = True
        return out
    out["exists"] = True
    out["container"] = summary
    labels = summary.get("labels") or {}
    matches_record = bool(
        record
        and summary.get("id") == record.get("container_id")
        and labels.get(LAUNCHER_LABEL_KEY) == LAUNCHER_LABEL_VALUE
        and labels.get(VARIANT_LABEL_KEY) == record.get("variant")
    )
    if matches_record:
        out["owned"] = True
        out["running"] = bool(summary.get("running"))
        out["model_id"] = record.get("model_id")
        out["variant"] = record.get("variant")
        if out["running"] and query_health:
            # La sonde moteur de Halogen peut prendre ~1 s même au repos : un
            # délai trop court ferait croire à tort que le moteur n'est pas prêt.
            health = _http_json(f"http://127.0.0.1:{api_port}/health", 5.0)
            if isinstance(health, dict):
                out["health"] = {
                    "model": health.get("model"),
                    "context": health.get("context"),
                    "slots": health.get("slots"),
                    "kv_pool_positions": health.get("kv_pool_positions"),
                    "in_flight": health.get("in_flight"),
                    "queued": health.get("queued"),
                    "busy": health.get("busy"),
                    "checkpoint_format": health.get("checkpoint_format"),
                    "version": health.get("version"),
                    "engine": health.get("engine"),
                }
                engine = health.get("engine") or {}
                out["ready"] = bool(health) and engine.get("responds") is not False
            models = _http_json(f"http://127.0.0.1:{api_port}/v1/models", 2.0)
            if isinstance(models, dict) and isinstance(models.get("data"), list):
                ids = [entry.get("id") for entry in models["data"] if isinstance(entry, dict)]
                out["models"] = ids
                out["model_present"] = record.get("model_id") in ids if record else None
    elif record:
        out["foreign_container"] = True
    else:
        out["foreign_container"] = True
    return out


def start_halogen(
    key: str,
    cfg: dict[str, Any] | None = None,
    *,
    overrides: dict[str, Any] | None = None,
    catalog: dict[str, Any] | None = None,
    model_dir: Path | None = None,
    local_images: list[str] | None = None,
    require_ready: bool = True,
) -> dict[str, Any]:
    cfg = cfg or load_config()
    catalog = catalog or load_catalog()
    port = int(cfg["halogen"].get("api_port") or 8741)
    if port_in_use(port):
        raise LauncherError(f"Le port {port} est déjà utilisé ; rien n'a été lancé.")

    hal = halogen_status(cfg, query_health=False)
    if hal["owned"] and hal["running"]:
        raise LauncherError(f"Halogen launcher est déjà actif ({hal['record'].get('variant')}).")
    if hal["exists"]:
        if hal["owned"]:
            raise LauncherError("Un conteneur Halogen launcher arrêté existe déjà ; utilisez 'halogen stop' pour le retirer.")
        raise LauncherError(
            f"Le nom de conteneur {hal['container_name']} est déjà occupé par un conteneur non possédé ; inspection manuelle requise."
        )

    spec = halogen_launch_spec(key, cfg, overrides=overrides, catalog=catalog, model_dir=model_dir, local_images=local_images, require_ready=require_ready)
    blockers = guard_blockers(cfg, engine="halogen", estimate=spec["estimate"], catalog=catalog, hal_status=hal)
    if blockers:
        raise LauncherError("Démarrage refusé :\n  - " + "\n  - ".join(blockers))

    variant = (catalog.get("variants") or {}).get(key) or {}
    if _loom_preset_override(variant) is not None:
        # Matérialisation après les gardes et avant podman : le bundle source
        # vérifié reste intact, le preset 1M vit dans un paquet dérivé.
        resolved_model_dir = model_dir or default_halogen_model_dir()
        materialize_loom_preset_package(key, catalog=catalog, model_dir=resolved_model_dir)

    # Création du conteneur sans plafond arbitraire : le chargement du modèle
    # peut être long et un timeout ici laisserait un conteneur à moitié créé.
    result = run_cmd(["podman", *spec["args"]], timeout=None)
    if result["code"] != 0:
        message = _tail((result["stderr"] or "") + "\n" + (result["stdout"] or ""), 2500)
        raise LauncherError(f"podman run a échoué : {message}")

    container_id = result["stdout"].strip().splitlines()[-1].strip() if result["stdout"].strip() else ""
    info = podman_inspect(container_id or spec["container_name"])
    summary = _inspect_summary(info)
    if not summary or not summary.get("id"):
        raise LauncherError("Le conteneur a été créé mais son identité n'a pas pu être vérifiée.")
    labels = summary.get("labels") or {}
    if summary.get("id") != container_id and container_id:
        # podman run -d peut renvoyer l'ID complet ; sinon on compare le préfixe.
        if not summary.get("id", "").startswith(container_id[:12]) and not container_id.startswith(summary.get("id", "")[:12]):
            raise LauncherError("L'identité du conteneur créé ne correspond pas à l'ID retourné.")
    if labels.get(LAUNCHER_LABEL_KEY) != LAUNCHER_LABEL_VALUE or labels.get(VARIANT_LABEL_KEY) != key:
        raise LauncherError("Le conteneur créé ne porte pas les labels de possession attendus ; ne sera pas adopté.")

    record = {
        "container_name": spec["container_name"],
        "container_id": summary["id"],
        "variant": key,
        "label": spec["label"],
        "model_id": spec["model_id"],
        "image": spec["image"],
        "api_port": spec["api_port"],
        "context_profile": spec["context_profile"],
        "context": spec["context"],
        "slots": spec["slots"],
        "pool": spec["pool"],
        "kv8": spec["kv8"],
        "vision": spec["vision"],
        "max_tok": spec.get("max_tok"),
        "prefill_max_tok": spec["prefill_max_tok"],
        "prefill_capacity": spec.get("prefill_capacity"),
        "derived_checkpoint": spec.get("derived_checkpoint"),
        "weights_lock": spec["weights_lock"],
        "estimate": spec["estimate"],
        "args": spec["args"],
        "started_at": _now_iso(),
    }
    write_state("halogen.json", record)
    return {
        "ok": True,
        "record": record,
        "status": halogen_status(cfg, query_health=True),
    }


def stop_halogen(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    record = read_state("halogen.json")
    if not record:
        raise LauncherError(
            "Aucun conteneur Halogen possédé par le launcher n'est enregistré ; refus d'arrêter un conteneur non possédé (Workspace n'est jamais ciblé)."
        )
    info = podman_inspect(str(record.get("container_id") or record.get("container_name") or ""))
    if info is None:
        remove_state("halogen.json")
        return {"ok": True, "already_stopped": True, "message": "Conteneur déjà absent ; état launcher nettoyé."}
    summary = _inspect_summary(info)
    labels = summary.get("labels") or {}
    if (
        summary.get("id") != record.get("container_id")
        or labels.get(LAUNCHER_LABEL_KEY) != LAUNCHER_LABEL_VALUE
        or labels.get(VARIANT_LABEL_KEY) != record.get("variant")
    ):
        raise LauncherError(
            "REFUS : le conteneur enregistré ne correspond plus (ID/labels) ; aucun signal envoyé."
        )
    container_id = summary["id"]
    output: list[str] = []
    timeout = int(cfg["halogen"].get("stop_timeout_s") or 120)
    if summary.get("running"):
        result = run_cmd(["podman", "stop", "--time", str(timeout), container_id], timeout=timeout + 30)
        output.append((result["stdout"] + result["stderr"]).strip())
        if result["code"] != 0:
            raise LauncherError(f"podman stop a échoué : {_tail(result['stderr'] or result['stdout'], 1500)}")
    result = run_cmd(["podman", "rm", container_id], timeout=60)
    output.append((result["stdout"] + result["stderr"]).strip())
    if result["code"] != 0:
        raise LauncherError(f"podman rm a échoué : {_tail(result['stderr'] or result['stdout'], 1500)}")
    remove_state("halogen.json")
    return {"ok": True, "already_stopped": False, "container_id": container_id, "output": "\n".join(x for x in output if x)}


def halogen_logs(cfg: dict[str, Any] | None = None, lines: int = 200) -> str:
    cfg = cfg or load_config()
    record = read_state("halogen.json")
    if not record:
        raise LauncherError("Aucun conteneur Halogen possédé par le launcher : journaux indisponibles (Workspace n'est pas lu ici).")
    info = podman_inspect(str(record.get("container_id") or ""))
    if info is None:
        return "(conteneur absent)"
    summary = _inspect_summary(info)
    labels = summary.get("labels") or {}
    if summary.get("id") != record.get("container_id") or labels.get(LAUNCHER_LABEL_KEY) != LAUNCHER_LABEL_VALUE:
        raise LauncherError("REFUS : identité du conteneur modifiée ; journaux non lus.")
    result = run_cmd(["podman", "logs", "--tail", str(max(1, min(lines, 5000))), summary["id"]], timeout=12)
    return ((result["stdout"] or "") + (result["stderr"] or "")).rstrip()


# ---------------------------------------------------------------------------
# DeepRiver : config dédiée, profils, statut, démarrage, arrêt, journaux
# ---------------------------------------------------------------------------

def deepriver_paths(cfg: dict[str, Any]) -> dict[str, Path]:
    dr = cfg["deepriver"]
    server_dir = Path(str(dr.get("server_dir") or (Path.home() / "BlackRiver-DeepRiver-Flash-Server")))
    config_file = Path(str(dr.get("config_file") or (launcher_dir() / "config" / "deepriver.launcher.env")))
    base = launcher_dir() / "state" / "deepriver"
    return {
        "server_dir": server_dir,
        "config_file": config_file,
        "run_dir": base / "run",
        "log_dir": base / "logs",
        "cache_dir": base / "cache",
        "start_output": base / "start.log",
    }


def deepriver_read_profiles(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    paths = deepriver_paths(cfg)
    profiles_file = paths["server_dir"] / "config" / "model-profiles.json"
    try:
        doc = json.loads(profiles_file.read_text(encoding="utf-8"))
    except Exception as error:
        raise LauncherError(f"Profils DeepRiver illisibles ({profiles_file}) : {error}") from error
    profiles = doc.get("profiles")
    if not isinstance(profiles, list):
        raise LauncherError(f"Profils DeepRiver invalides ({profiles_file})")
    return profiles


def _deepriver_profile_availability(cfg: dict[str, Any]) -> tuple[dict[str, bool], dict[str, list[str]]]:
    """Interroge start.sh --list-profiles (lecture seule) puis repli Python."""
    paths = deepriver_paths(cfg)
    start_sh = paths["server_dir"] / "start.sh"
    config_file = paths["config_file"]
    available: dict[str, bool] = {}
    reasons: dict[str, list[str]] = {}
    if start_sh.is_file() and config_file.is_file():
        result = run_cmd(
            [str(start_sh), "--config", str(config_file), "--list-profiles"],
            timeout=20,
            cwd=paths["server_dir"],
        )
        if result["code"] == 0:
            current: str | None = None
            for line in result["stdout"].splitlines():
                if not line.strip() or line.lstrip().startswith("id "):
                    continue
                if line.startswith(" ") and current:
                    reasons.setdefault(current, []).append(line.strip())
                    continue
                match = re.match(r"^(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(yes|NO)\s+(.*)$", line)
                if match:
                    pid, _backbone, _engram, _adapter, flag, _name = match.groups()
                    available[pid] = flag == "yes"
                    reasons.setdefault(pid, [])
                    current = pid
    if available:
        return available, reasons

    # Repli : même logique de disponibilité que start.sh --list-profiles.
    profiles = deepriver_read_profiles(cfg)
    try:
        local_text = (paths["server_dir"] / "config" / "deepriver.local.env").read_text(encoding="utf-8", errors="replace")
    except OSError:
        local_text = ""

    def env_value(name: str) -> str:
        match = re.search(rf'^\s*{re.escape(name)}=(["\']?)(.*?)\1\s*$', local_text, re.M)
        return match.group(2) if match else ""

    model_home = env_value("MODEL_HOME") or "/opt/models/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF"
    model_root = env_value("MODEL_ROOT") or "/opt/models/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/IQ2_XXS"
    parent = Path(model_home).parent
    native_root = Path(env_value("NATIVE_MODEL_ROOT") or (parent / "DeepSeek-V4.1-Flash-1214-Native-Lossless"))
    turbo_root = Path(env_value("TURBO_MODEL_ROOT") or (parent / "DeepSeek-V4.1-Flash-1214-Turbo"))
    engram_path = Path(env_value("ENGRAM_MXFP8_PATH") or (parent / "DeepSeek-V4.1-Flash-1214-engram-MXFP8" / "DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file"))
    adapter_path = Path(env_value("ADAPTER_UNCENSORED_PATH") or (Path(model_home) / "lora" / "DeepSeek-V4.1-Flash-1214-Uncensored-LoRA.gguf"))
    try:
        caps = json.loads((paths["server_dir"] / "config" / "native-capabilities.json").read_text(encoding="utf-8"))
    except Exception:
        caps = {}
    need = {"native-decode": "decode", "native-prefill": "prefill", "native-adapter": "adapter"}

    def has_first_shard(root: Path) -> bool:
        try:
            return any(root.glob("*-00001-of-*.gguf"))
        except OSError:
            return False

    for profile in profiles:
        pid = profile.get("id")
        if not pid:
            continue
        reasons_list: list[str] = []
        if profile.get("backbone", "mixed") == "native":
            if not has_first_shard(native_root):
                reasons_list.append(f"needs the native backbone in {native_root}")
            if not (native_root / "native-manifest.json").is_file():
                reasons_list.append("needs native-manifest.json")
        if profile.get("backbone", "mixed") == "turbo":
            if not has_first_shard(turbo_root):
                reasons_list.append(f"needs the Turbo candidate in {turbo_root}")
            if not (turbo_root / "turbo-manifest.json").is_file():
                reasons_list.append("needs turbo-manifest.json")
        if profile.get("engram") == "external" and not os.access(engram_path, os.R_OK):
            reasons_list.append(f"needs {engram_path}")
        if profile.get("adapter", "none") != "none" and not os.access(adapter_path, os.R_OK):
            reasons_list.append(f"needs {adapter_path}")
        for cap in profile.get("capabilities") or []:
            if caps.get(need.get(cap, cap)) is not True:
                reasons_list.append(f"needs runtime capability {cap}")
        available[pid] = not reasons_list
        reasons[pid] = reasons_list
    return available, reasons


def deepriver_profiles(cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    cfg = cfg or load_config()
    profiles = deepriver_read_profiles(cfg)
    available, reasons = _deepriver_profile_availability(cfg)
    out: list[dict[str, Any]] = []
    for profile in profiles:
        pid = profile.get("id")
        if not pid:
            continue
        context = int(profile.get("context") or 0) or 1048576
        label = profile.get("label") or profile.get("name") or pid
        out.append({
            **profile,
            "id": pid,
            "name": profile.get("name") or pid,
            "label": label,
            "context_window": context,
            "available": bool(available.get(pid, False)),
            "reasons": reasons.get(pid, []),
            "dsh_id": profile.get("name") or pid,
            "dsh_name": f"DeepRiver · {label}",
        })
    return out


def deepriver_model_id(profile: dict[str, Any]) -> str:
    return str(profile.get("name") or profile.get("id"))


def _deepriver_probe_url(cfg: dict[str, Any], path: str) -> str:
    host = str(cfg["deepriver"].get("host") or "127.0.0.1")
    port = int(cfg["deepriver"].get("port") or 8092)
    if host in ("0.0.0.0", ""):
        host = "127.0.0.1"
    if host == "::":
        host = "[::1]"
    return f"http://{host}:{port}{path}"


def deepriver_status(cfg: dict[str, Any] | None = None, *, query_health: bool = True) -> dict[str, Any]:
    cfg = cfg or load_config()
    paths = deepriver_paths(cfg)
    run_dir = paths["run_dir"]
    record = read_state("deepriver.json")
    out: dict[str, Any] = {
        "engine": "deepriver",
        "record": record,
        "owned": False,
        "running": False,
        "ready": False,
        "stale_record": False,
        "identity_conflict": False,
        "untracked_pid": None,
        "pid": None,
        "profile": record.get("profile") if record else None,
        "model_id": record.get("model_id") if record else None,
        "health": None,
        "run_dir": str(run_dir),
        "log_dir": str(paths["log_dir"]),
    }
    if record:
        pid = int(record.get("pid") or 0)
        ok, cmdline, starttime = proc_identity(
            pid,
            str(record.get("binary") or ""),
            str(record.get("starttime") or ""),
            require_serve=True,
        )
        if ok:
            out["owned"] = True
            out["running"] = True
            out["pid"] = pid
            if query_health:
                health = _http_json(_deepriver_probe_url(cfg, "/health"), 0.7)
                if isinstance(health, dict):
                    out["health"] = health
                    out["ready"] = _http_ok(_deepriver_probe_url(cfg, "/ready"), 0.7)
                elif _http_ok(_deepriver_probe_url(cfg, "/ready"), 0.7):
                    out["ready"] = True
        else:
            alive = pid > 0 and Path(f"/proc/{pid}").is_dir()
            if alive:
                out["identity_conflict"] = True
                out["conflict_cmdline"] = cmdline
            else:
                out["stale_record"] = True
    if not out["owned"]:
        pid_file = run_dir / "deepriver.pid"
        if pid_file.is_file():
            try:
                pid = int(re.sub(r"\D", "", pid_file.read_text(encoding="utf-8").splitlines()[0]))
            except Exception:
                pid = 0
            if pid and Path(f"/proc/{pid}").is_dir():
                cmdline = read_proc_cmdline(pid)
                if "gufo" in cmdline and "serve" in cmdline:
                    out["untracked_pid"] = {"pid": pid, "cmdline": cmdline[:240]}
    return out


def deepriver_start(
    profile_id: str,
    cfg: dict[str, Any] | None = None,
    *,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    cfg = cfg or load_config()
    paths = deepriver_paths(cfg)
    profiles = {p["id"]: p for p in deepriver_profiles(cfg)}
    if profile_id not in profiles:
        raise LauncherError(f"Profil DeepRiver inconnu : {profile_id}")
    profile = profiles[profile_id]
    if not profile["available"]:
        detail = " ; ".join(profile["reasons"]) or "prérequis manquants"
        raise LauncherError(f"Profil DeepRiver {profile_id} indisponible : {detail}")
    port = int(cfg["deepriver"].get("port") or 8092)
    if port_in_use(port):
        raise LauncherError(f"Le port {port} est déjà utilisé ; rien n'a été lancé.")
    dr = deepriver_status(cfg, query_health=False)
    if dr["owned"] and dr["running"]:
        raise LauncherError(f"DeepRiver launcher est déjà actif (profil {dr.get('profile')}).")
    if dr["identity_conflict"]:
        raise LauncherError("Un processus enregistré existe encore mais son identité a changé ; inspection manuelle requise.")
    if dr["untracked_pid"]:
        raise LauncherError(
            f"Un processus DeepRiver non possédé (pid {dr['untracked_pid']['pid']}) utilise déjà le RUN_DIR du launcher ; il ne sera ni adopté ni arrêté."
        )
    blockers = guard_blockers(cfg, engine="deepriver")
    if blockers:
        raise LauncherError("Démarrage refusé :\n  - " + "\n  - ".join(blockers))

    start_sh = paths["server_dir"] / "start.sh"
    config_file = paths["config_file"]
    if not start_sh.is_file():
        raise LauncherError(f"start.sh introuvable : {start_sh}")
    if not config_file.is_file():
        raise LauncherError(f"Configuration DeepRiver dédiée introuvable : {config_file}")

    paths["start_output"].parent.mkdir(parents=True, exist_ok=True)
    profile_name = profile["name"]
    write_state("deepriver.start.json", {
        "phase": "starting",
        "profile": profile_id,
        "model_id": profile_name,
        "started_at": _now_iso(),
        "config_file": str(config_file),
    })
    cmd = [str(start_sh), "--config", str(config_file), "--profile", profile_id, "--yes", "--wait"]
    lines: list[str] = []
    start_time = time.monotonic()
    try:
        with open(paths["start_output"], "w", encoding="utf-8") as log_handle:
            process = subprocess.Popen(
                cmd,
                cwd=str(paths["server_dir"]),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                bufsize=1,
            )
            try:
                assert process.stdout is not None
                for line in process.stdout:
                    line = line.rstrip("\n")
                    lines.append(line)
                    log_handle.write(line + "\n")
                    log_handle.flush()
                    if progress:
                        try:
                            progress(line)
                        except Exception:
                            pass
                code = process.wait()
            except subprocess.TimeoutExpired:
                process.terminate()
                code = 124
    except OSError as error:
        remove_state("deepriver.start.json")
        raise LauncherError(f"Impossible de lancer start.sh : {error}") from error
    output_text = "\n".join(lines)
    if code != 0:
        remove_state("deepriver.start.json")
        raise LauncherError(
            f"start.sh a échoué (code {code}) après {time.monotonic() - start_time:.1f}s :\n{_tail(output_text, 3000)}"
        )

    proc_file = paths["run_dir"] / "deepriver.process.json"
    deadline = time.monotonic() + 8
    process_info: dict[str, Any] = {}
    while time.monotonic() < deadline:
        if proc_file.is_file():
            try:
                process_info = json.loads(proc_file.read_text(encoding="utf-8"))
                break
            except Exception:
                pass
        time.sleep(0.1)
    pid = int(process_info.get("pid") or 0)
    if not pid:
        # Repli : lire le PID file du RUN_DIR isolé.
        try:
            pid = int((paths["run_dir"] / "deepriver.pid").read_text(encoding="utf-8").splitlines()[0].strip())
        except Exception:
            pid = 0
    ok, cmdline, starttime = proc_identity(
        pid,
        str(process_info.get("binary") or (paths["server_dir"] / "bin" / "gufo")),
        str(process_info.get("starttime") or ""),
        require_serve=True,
    )
    if not ok:
        remove_state("deepriver.start.json")
        raise LauncherError(
            "start.sh a terminé mais le processus enregistré n'a pas une identité vérifiable ; aucun processus ne sera adopté.\n"
            + _tail(output_text, 2000)
        )
    record = {
        "pid": pid,
        "starttime": starttime,
        "binary": str(process_info.get("binary") or ""),
        "host": str(process_info.get("host") or cfg["deepriver"].get("host") or "127.0.0.1"),
        "port": int(process_info.get("port") or port),
        "profile": profile_id,
        "model_id": profile_name,
        "served_alias": profile.get("alias") or "",
        "log_file": str(process_info.get("log") or ""),
        "config_file": str(config_file),
        "run_dir": str(paths["run_dir"]),
        "started_at": _now_iso(),
    }
    write_state("deepriver.json", record)
    remove_state("deepriver.start.json")
    status = deepriver_status(cfg, query_health=True)
    return {"ok": True, "record": record, "status": status, "output": output_text}


def deepriver_stop(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    paths = deepriver_paths(cfg)
    record = read_state("deepriver.json")
    if not record:
        # Ne jamais appeler stop.sh sans enregistrement de possession.
        raise LauncherError(
            "Aucune instance DeepRiver possédée par le launcher n'est enregistrée ; refus d'appeler stop.sh (Workspace et les processus non possédés ne sont jamais ciblés)."
        )
    pid = int(record.get("pid") or 0)
    ok, cmdline, _starttime = proc_identity(pid, str(record.get("binary") or ""), str(record.get("starttime") or ""), require_serve=True)
    if not ok:
        alive = pid > 0 and Path(f"/proc/{pid}").is_dir()
        if alive:
            raise LauncherError("REFUS : le PID enregistré existe mais son identité ne correspond plus ; aucun signal envoyé.")
        remove_state("deepriver.json")
        return {"ok": True, "already_stopped": True, "message": "Processus déjà absent ; état launcher nettoyé."}
    stop_sh = paths["server_dir"] / "stop.sh"
    config_file = paths["config_file"]
    if not stop_sh.is_file():
        raise LauncherError(f"stop.sh introuvable : {stop_sh}")
    cmd = [str(stop_sh), "--config", str(config_file), "--timeout", str(int(cfg["deepriver"].get("stop_timeout_s") or 120))]
    # stop.sh gère lui-même la grâce d'arrêt (--timeout) ; aucun plafond client
    # arbitraire ne doit l'interrompre avant qu'il ait terminé le nettoyage GPU.
    result = run_cmd(cmd, timeout=None, cwd=paths["server_dir"])
    output = ((result["stdout"] or "") + (result["stderr"] or "")).strip()
    if result["code"] != 0:
        raise LauncherError(f"stop.sh a échoué (code {result['code']}) : {_tail(output, 2000)}")
    if Path(f"/proc/{pid}").is_dir():
        ok_after, _, _ = proc_identity(pid, str(record.get("binary") or ""), str(record.get("starttime") or ""), require_serve=True)
        if ok_after:
            raise LauncherError("stop.sh a terminé mais le processus possédé est toujours vivant ; état conservé.")
    remove_state("deepriver.json")
    return {"ok": True, "already_stopped": False, "pid": pid, "output": output}


def deepriver_logs(cfg: dict[str, Any] | None = None, lines: int = 200) -> str:
    cfg = cfg or load_config()
    paths = deepriver_paths(cfg)
    record = read_state("deepriver.json")
    candidates: list[Path] = []
    if record and record.get("log_file"):
        log_file = Path(str(record["log_file"]))
        # N'accepter que les journaux sous le LOG_DIR isolé du launcher.
        try:
            log_file.resolve().relative_to(paths["log_dir"].resolve())
            candidates.append(log_file)
        except Exception:
            pass
    default_log = paths["log_dir"] / "deepriver.log"
    if default_log not in candidates:
        candidates.append(default_log)
    for candidate in candidates:
        if candidate.is_file():
            text = candidate.read_text(encoding="utf-8", errors="replace")
            tail = text.splitlines()[-max(1, min(lines, 5000)):]
            return "\n".join(tail)
    return "(aucun journal DeepRiver dans le LOG_DIR du launcher)"


# ---------------------------------------------------------------------------
# Garde-fous (un seul gros moteur, RAM/GTT)
# ---------------------------------------------------------------------------

def guard_blockers(
    cfg: dict[str, Any] | None = None,
    *,
    engine: str | None = None,
    estimate: dict[str, Any] | None = None,
    catalog: dict[str, Any] | None = None,
    hal_status: dict[str, Any] | None = None,
) -> list[str]:
    cfg = cfg or load_config()
    blockers: list[str] = []
    hal = hal_status if hal_status is not None else halogen_status(cfg, query_health=False)
    dr = deepriver_status(cfg, query_health=False)

    if engine == "halogen":
        if hal.get("owned") and hal.get("running"):
            blockers.append("Halogen launcher est déjà actif.")
    elif engine == "deepriver":
        if dr.get("owned") and dr.get("running"):
            blockers.append("DeepRiver launcher est déjà actif.")
    if engine != "halogen" and hal.get("owned") and hal.get("running"):
        blockers.append("Halogen launcher est actif (un seul gros moteur à la fois).")
    if engine != "deepriver" and dr.get("owned") and dr.get("running"):
        blockers.append("DeepRiver launcher est actif (un seul gros moteur à la fois).")
    if engine in ("halogen", "deepriver"):
        lease = active_gateway_lease()
        if lease is not None:
            owner = str(lease.get("owner") or "inconnu")
            label = str(lease.get("label") or "").strip()
            detail = f"{owner} / {label}" if label else owner
            blockers.append(
                f"GPU réservé par le gateway (bail actif : {detail}) ; arrêtez Riverfield "
                "ou libérez le bail GPU avant de démarrer un moteur LLM."
            )
    if dr.get("identity_conflict"):
        blockers.append("Un processus enregistré DeepRiver a une identité modifiée ; inspection manuelle requise.")
    if dr.get("untracked_pid"):
        blockers.append(f"Processus DeepRiver non possédé dans le RUN_DIR du launcher (pid {dr['untracked_pid']['pid']}).")
    if hal.get("foreign_container"):
        blockers.append(
            f"Le nom de conteneur {hal.get('container_name')} est occupé par un conteneur non possédé."
        )
    if hal.get("exists") and hal.get("owned") and not hal.get("running"):
        blockers.append("Un conteneur Halogen launcher arrêté existe déjà ; utilisez 'halogen stop' pour le retirer.")

    for container in podman_ps_running():
        name = container.get("name", "")
        if name == str(cfg["halogen"].get("container_name") or "blackriver-launcher-halogen"):
            continue  # déjà traité via l'état possédé
        lowered = name.lower()
        if name == WORKSPACE_CONTAINER:
            blockers.append(f"Workspace Halogen est actif (conteneur {name}) ; il n'est jamais arrêté par le launcher.")
        elif any(token in lowered for token in ("halogen", "deepriver", "gufo")):
            blockers.append(f"Un autre conteneur moteur est actif : {name}.")

    workloads = kfd_workloads()
    for row in workloads:
        blockers.append(f"Processus GPU actif (pid {row['pid']}) : {row['cmdline']}")

    reserved = {
        WORKSPACE_HALOGEN_PORT: "Workspace Halogen",
        8741: "Halogen launcher",
        WORKSPACE_DEEPRIVER_PORT: "Workspace DeepRiver",
        int(cfg["deepriver"].get("port") or 8092): "DeepRiver launcher",
        int((cfg.get("gufo") or {}).get("api_port") or 8744): "Gufo launcher",
        int((cfg.get("gufo") or {}).get("omni_port") or 8745): "Gufo omni launcher",
    }
    target_port = None
    if engine == "halogen":
        target_port = int(cfg["halogen"].get("api_port") or 8741)
    elif engine == "deepriver":
        target_port = int(cfg["deepriver"].get("port") or 8092)
    elif engine == "gufo":
        target_port = int((cfg.get("gufo") or {}).get("api_port") or 8744)
    elif engine == "omni":
        target_port = int((cfg.get("gufo") or {}).get("omni_port") or 8745)
    for port, label in reserved.items():
        if not port_in_use(port):
            continue
        if port == target_port:
            blockers.append(f"Le port {port} est déjà utilisé.")
        else:
            blockers.append(f"Le port {port} ({label}) est déjà utilisé par un autre service.")

    if estimate:
        mem = host_memory()
        guards = cfg.get("guards") or {}
        ram_headroom = float(guards.get("ram_headroom_gib", 4.0))
        gtt_headroom = float(guards.get("gtt_headroom_gib", 2.0))
        total = float(estimate.get("total_gib") or 0)
        gpu = float(estimate.get("gpu_gib") or 0)
        if mem["mem_available_gib"] and total + ram_headroom > mem["mem_available_gib"]:
            blockers.append(
                f"RAM insuffisante : estimation {total:.1f} GiB + marge {ram_headroom:.1f} GiB > {mem['mem_available_gib']:.1f} GiB disponibles."
            )
        if mem["gtt_total_gib"] and gpu + gtt_headroom > mem["gtt_free_gib"]:
            blockers.append(
                f"GTT insuffisante : estimation {gpu:.1f} GiB + marge {gtt_headroom:.1f} GiB > {mem['gtt_free_gib']:.1f} GiB libres."
            )
    return blockers


def status_report(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    mem = host_memory()
    workloads = kfd_workloads()
    containers = podman_ps_running()
    hal = halogen_status(cfg, query_health=True)
    dr = deepriver_status(cfg, query_health=True)
    blockers = guard_blockers(cfg, hal_status=hal)
    return {
        "launcher_dir": str(launcher_dir()),
        "resources": mem,
        "gpu_workloads": workloads,
        "containers": containers,
        "guard_blockers": blockers,
        "halogen": hal,
        "deepriver": dr,
    }


# ---------------------------------------------------------------------------
# Listes et mapping DSH
# ---------------------------------------------------------------------------

def list_halogen(cfg: dict[str, Any] | None = None, *, catalog: dict[str, Any] | None = None, model_dir: Path | None = None, local_images: list[str] | None = None) -> list[dict[str, Any]]:
    cfg = cfg or load_config()
    catalog = catalog or load_catalog()
    model_dir = model_dir or default_halogen_model_dir()
    local_images = local_images if local_images is not None else local_halogen_images()
    rows: list[dict[str, Any]] = []
    for key, variant in catalog["variants"].items():
        draft = variant.get("draft_default") if isinstance(variant.get("draft_default"), dict) else {}
        launchable, unavailable_reason = halogen_variant_launchability(variant)
        downloadable, download_reason = halogen_download_support(variant)
        status = halogen_weight_status(key, catalog=catalog, model_dir=model_dir)
        image, image_error = choose_halogen_image(catalog, variant, draft if "error" not in draft else {}, local_images)
        available = bool(status["ready"] and image and launchable)
        rows.append({
            "key": key,
            "id": variant.get("id") or key,
            "label": variant.get("label") or key,
            "option_label": variant.get("optionLabel") or variant.get("label") or key,
            "geometry": variant.get("geometry"),
            "group": variant.get("group") or ("Loom" if _is_loom(variant) else "qwen4a3" if variant.get("geometry") == "qwen4a3" else "standard"),
            "experimental": bool(variant.get("experimental")),
            "legacy": bool(variant.get("legacy")),
            "weights_gib": draft.get("weightsGiB", variant.get("weightsGiB")),
            "minimum_version": variant.get("minimumVersion"),
            "draft_label": draft.get("label"),
            "image": image,
            "image_error": image_error,
            "weight_status": status,
            "ready": bool(status["ready"] and launchable),
            "available": available,
            "launchable": launchable,
            "unavailable_reason": unavailable_reason,
            "downloadable": downloadable,
            "download_reason": download_reason,
            "supports_vision": bool(status["vision"]) or bool(variant.get("vision")),
            "dsh_id": halogen_model_id(key),
            "dsh_name": f"Halogen · {variant.get('label') or key}",
            "note": variant.get("note") or "",
        })
    return rows


def list_deepriver(cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    return deepriver_profiles(cfg or load_config())


def gateway_base_url(cfg: dict[str, Any] | None = None) -> str:
    """URL stable du routeur résident (un seul point d'entrée pour le harness)."""
    cfg = cfg or load_config()
    gw = cfg.get("gateway") or {}
    host = str(gw.get("host") or "127.0.0.1")
    if host in ("0.0.0.0", ""):
        host = "127.0.0.1"
    if host == "::":
        host = "[::1]"
    return f"http://{host}:{int(gw.get('port') or 8740)}"


def dsh_model_entries(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    gateway_v1 = gateway_base_url(cfg) + "/v1"
    reasons = dict(DSH_REASONING_EFFORTS)
    halogen_models: list[dict[str, Any]] = []
    for row in list_halogen(cfg):
        if not row.get("launchable", True):
            continue
        halogen_models.append({
            "id": row["dsh_id"],
            "name": row["dsh_name"],
            "contextWindow": DSH_CONTEXT_WINDOW,
            "maxTokens": DSH_MAX_TOKENS,
            "input": ["text", "image"] if row["supports_vision"] else ["text"],
            "reasoningEfforts": dict(reasons),
        })
    deepriver_models: list[dict[str, Any]] = []
    for profile in list_deepriver(cfg):
        deepriver_models.append({
            "id": profile["dsh_id"],
            "name": profile["dsh_name"],
            "contextWindow": int(profile.get("context_window") or 1048576),
            "maxTokens": DSH_MAX_TOKENS,
            "input": ["text", "image"],
            "reasoningEfforts": dict(reasons),
        })
    gufo_models: list[dict[str, Any]] = []
    omni_models: list[dict[str, Any]] = []
    try:
        import brlauncher_gufo as gufo_mod
        gufo_models, omni_models = gufo_mod.dsh_models(cfg)
    except Exception:
        gufo_models, omni_models = [], []
    return {
        "providers": {
            DSH_HALOGEN_PROVIDER: {
                "displayName": "BlackRiver Launcher — Halogen",
                "api": "openai-completions",
                "baseURL": gateway_v1,
                "apiKeyEnv": DSH_API_KEY_ENV,
                "apiKey": "blackriver",
                "streamIdleTimeoutMs": DSH_HALOGEN_STREAM_IDLE_TIMEOUT_MS,
                "timeoutMs": DSH_REQUEST_TIMEOUT_MS,
                "compat": {
                    "maxTokensField": "max_tokens",
                    "supportsDeveloperRole": False,
                },
                "models": halogen_models,
            },
            DSH_DEEPRIVER_PROVIDER: {
                "displayName": "BlackRiver Launcher — DeepRiver",
                "api": "openai-completions",
                "baseURL": gateway_v1,
                "apiKeyEnv": DSH_API_KEY_ENV,
                "apiKey": "blackriver",
                "streamIdleTimeoutMs": DSH_DEEPRIVER_STREAM_IDLE_TIMEOUT_MS,
                "timeoutMs": DSH_REQUEST_TIMEOUT_MS,
                "compat": {
                    "maxTokensField": "max_tokens",
                    "thinkingFormat": "deepseek",
                    "supportsDeveloperRole": False,
                },
                "models": deepriver_models,
            },
            DSH_GUFO_PROVIDER: {
                "displayName": "BlackRiver Launcher — Gufo",
                "api": "openai-completions",
                "baseURL": gateway_v1,
                "apiKeyEnv": DSH_API_KEY_ENV,
                "apiKey": "blackriver",
                "streamIdleTimeoutMs": DSH_MAX_TIMER_DELAY_MS,
                "timeoutMs": DSH_REQUEST_TIMEOUT_MS,
                "compat": {
                    "maxTokensField": "max_tokens",
                    "supportsDeveloperRole": False,
                },
                "models": gufo_models,
            },
            DSH_OMNI_PROVIDER: {
                "displayName": "BlackRiver Launcher — Gufo Omni",
                "api": "openai-completions",
                "baseURL": gateway_v1,
                "apiKeyEnv": DSH_API_KEY_ENV,
                "apiKey": "blackriver",
                "streamIdleTimeoutMs": DSH_MAX_TIMER_DELAY_MS,
                "timeoutMs": DSH_REQUEST_TIMEOUT_MS,
                "compat": {
                    "maxTokensField": "max_tokens",
                    "supportsDeveloperRole": False,
                },
                "models": omni_models,
            },
        }
    }


def dsh_provider_configs(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Bloc `providers` complet à fusionner dans llm-pi-ai (entrées existantes incluses)."""
    cfg = cfg or load_config()
    existing = {
        "blackriver-local": {
            "api": "openai-completions",
            "baseURL": "http://127.0.0.1:8731/v1",
            "apiKeyEnv": DSH_API_KEY_ENV,
            "models": [
                {
                    "id": "qwen4-35b-a3b-abliterated",
                    "name": "qwen4-35b-a3b-abliterated",
                    "contextWindow": 1048576,
                    "maxTokens": 1048576,
                    "input": ["text", "image"],
                    "reasoningEfforts": {"off": None, "medium": "medium", "max": "max"},
                }
            ],
        }
    }
    providers = dsh_model_entries(cfg)["providers"]
    return {**existing, **providers}
