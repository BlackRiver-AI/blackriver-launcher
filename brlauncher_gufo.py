#!/usr/bin/python3
"""Provider Gufo pour BlackRiver Launcher.

Le provider utilise l'image officielle ``ghcr.io/gufo-org/toolboxes/gufo-runtime``
et le catalogue épinglé ``catalog/gufo-variants.json`` (Gufo v0.46.0).
Il réutilise le téléchargeur de bundles du cœur (reprise, SHA-256, reçus
``.verified.json``, conflits préservés) et ne lance jamais un conteneur sans
accord explicite. Le preset MiniCPM-o 5.5 Uncensored est un preset **omni**
séparé : il exige ``llama-omni-server`` (llama.cpp-omni) car Gufo 0.46.0 ne
supporte pas nativement l'architecture ``qwen35moe``.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

import brlauncher_core as core  # noqa: E402

GUFO_CATALOG_NAME = "gufo-variants.json"
GUFO_RUNTIME_STATE = "gufo-runtime.json"
GUFO_STATE = "gufo.json"
GUFO_OMNI_STATE = "gufo-omni.json"
GUFO_UPDATE_LOG = "gufo-update.log"
GUFO_IMAGE_REPO = "ghcr.io/gufo-org/toolboxes/gufo-runtime"
GUFO_IMAGE_TAG = "0.46.0"
GUFO_RELEASES_API = "https://api.github.com/repos/gufo-org/gufo/releases/latest"
GUFO_CONTAINER_PORT = 8080
GUFO_DEFAULT_PORT = 8744
GUFO_OMNI_DEFAULT_PORT = 8745
GUFO_DEFAULT_CONTEXT = 131072
GUFO_OMNI_DEFAULT_CONTEXT = 8192


class GufoError(core.LauncherError):
    """Erreur fonctionnelle du provider Gufo."""


def catalog_path() -> Path:
    override = os.environ.get("BRLAUNCHER_GUFO_CATALOG", "").strip()
    if override:
        return Path(override).expanduser()
    return core.launcher_dir() / "catalog" / GUFO_CATALOG_NAME


def load_catalog() -> dict[str, Any]:
    path = catalog_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as error:
        raise GufoError(f"Catalogue Gufo illisible ({path}) : {error}") from error
    if not isinstance(data, dict) or not isinstance(data.get("variants"), dict):
        raise GufoError(f"Catalogue Gufo invalide ({path})")
    return data


def gufo_config(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or core.load_config()
    return dict(cfg.get("gufo") or {})


def default_model_dir(cfg: dict[str, Any] | None = None) -> Path:
    conf = gufo_config(cfg)
    raw = str(conf.get("model_dir") or "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path.home() / "BlackRiver-Halogen" / "models" / "gufo"


def _wrapper_catalog(catalog: dict[str, Any]) -> dict[str, Any]:
    """Adapte le catalogue Gufo au contrat du téléchargeur du cœur."""
    return {
        "variants": catalog.get("variants") or {},
        "flash_plan": {},
        "image_repo": catalog.get("image_repo") or GUFO_IMAGE_REPO,
    }


def local_image_refs() -> list[str]:
    result = core.run_cmd(
        ["podman", "images", "--format", "{{.Repository}}:{{.Tag}}"], timeout=10
    )
    if result["code"] != 0:
        return []
    seen: list[str] = []
    for line in result["stdout"].splitlines():
        line = line.strip()
        if line and line not in seen:
            seen.append(line)
    return seen


def image_for(version: str | None, catalog: dict[str, Any] | None = None) -> str:
    catalog = catalog or load_catalog()
    repo = str(catalog.get("image_repo") or GUFO_IMAGE_REPO).rstrip("/")
    tag = core._strip_v_prefix(version or catalog.get("image_tag") or GUFO_IMAGE_TAG)
    return f"{repo}:{tag}"


def current_version(cfg: dict[str, Any] | None = None, catalog: dict[str, Any] | None = None) -> str:
    catalog = catalog or load_catalog()
    conf = gufo_config(cfg)
    stored = core._strip_v_prefix(conf.get("image_tag") or catalog.get("image_tag") or "")
    if stored:
        return stored
    state = core.read_state(GUFO_RUNTIME_STATE)
    if isinstance(state, dict):
        stored = core._strip_v_prefix(state.get("imageVersion") or "")
        if stored:
            return stored
    return core._strip_v_prefix(catalog.get("image_tag") or GUFO_IMAGE_TAG)


def latest_version(timeout: float = 15.0) -> str:
    try:
        with urllib.request.urlopen(
            urllib.request.Request(
                GUFO_RELEASES_API,
                headers={"User-Agent": "BlackRiver-Launcher/1.0"},
            ),
            timeout=max(1.0, float(timeout)),
        ) as response:
            data = json.load(response)
    except Exception as error:
        raise GufoError(f"service de releases Gufo injoignable : {error}") from error
    if not isinstance(data, dict):
        raise GufoError("réponse du service de releases Gufo invalide")
    tag = core._strip_v_prefix(data.get("tag_name") or "")
    if not tag:
        raise GufoError("le service de releases Gufo n'a renvoyé aucun tag")
    return tag


def check_update(
    cfg: dict[str, Any] | None = None,
    catalog: dict[str, Any] | None = None,
    *,
    timeout: float = 15.0,
) -> dict[str, Any]:
    catalog = catalog or load_catalog()
    conf = gufo_config(cfg)
    current = current_version(cfg, catalog)
    latest = current
    warning = ""
    try:
        latest = latest_version(timeout=timeout)
    except GufoError as error:
        warning = str(error)
    images = local_image_refs()
    current_image = image_for(current, catalog)
    latest_image = image_for(latest, catalog)
    update_available = core.compare_semver(latest, current) > 0
    result: dict[str, Any] = {
        "currentVersion": current,
        "latestVersion": latest,
        "updateAvailable": bool(update_available),
        "currentImage": current_image,
        "latestImage": latest_image,
        "imageInstalled": current_image in images,
        "latestImageInstalled": latest_image in images,
        "modelDir": str(default_model_dir(cfg)),
        "modelPreserved": True,
        "statePath": str(core.state_dir() / GUFO_RUNTIME_STATE),
        "logPath": str(core.state_dir() / GUFO_UPDATE_LOG),
        "containerName": str(conf.get("container_name") or "blackriver-launcher-gufo"),
        "apiPort": int(conf.get("api_port") or GUFO_DEFAULT_PORT),
    }
    if warning:
        result["warning"] = warning
    return result


def update_plan(check: dict[str, Any], catalog: dict[str, Any] | None = None) -> dict[str, Any]:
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
    target_image = image_for(target_version, catalog) if target_version else ""
    return {
        "status": "update" if target_version and target_image else "check-failed",
        "targetVersion": target_version,
        "targetImage": target_image,
        "needsPull": not bool(check.get("latestImageInstalled")),
        "message": "" if target_version and target_image else str(check.get("warning") or "aucune version Gufo cible déterminée"),
    }


def _update_log(event: str, payload: dict[str, Any] | None = None) -> None:
    record: dict[str, Any] = {"at": core._now_iso(), "ts": int(time.time() * 1000), "event": event}
    if payload:
        record.update(payload)
    try:
        directory = core.state_dir()
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / GUFO_UPDATE_LOG).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    except Exception:
        pass


def perform_update(
    cfg: dict[str, Any] | None = None,
    catalog: dict[str, Any] | None = None,
    *,
    allow_pull: bool = False,
    timeout: float = 15.0,
    pull_timeout: float | None = 1800.0,
) -> dict[str, Any]:
    catalog = catalog or load_catalog()
    check = check_update(cfg, catalog, timeout=timeout)
    plan = update_plan(check, catalog)
    if plan["status"] == "check-failed":
        _update_log("check-failed", {"warning": plan["message"]})
        return {**check, "status": "check-failed", "warning": plan["message"]}
    if plan["status"] == "current":
        _update_log("current", {"version": check.get("currentVersion")})
        return {**check, "status": "current", "pulled": False}
    target_version = str(plan["targetVersion"])
    target_image = str(plan["targetImage"])
    pulled = False
    if plan["needsPull"]:
        if not allow_pull:
            raise GufoError(
                f"Téléchargement de l'image Gufo requis : {target_image}. "
                "Relancez avec --yes (CLI) ou confirmez dans l'interface ; "
                "aucun pull n'est effectué sans accord explicite."
            )
        _update_log("pull-start", {"image": target_image, "toVersion": target_version})
        pull = core.run_cmd(["podman", "pull", target_image], timeout=pull_timeout)
        output = (pull.get("stdout") or "") + (pull.get("stderr") or "")
        detail = core._tail(output, 600)
        if pull.get("code") != 0:
            _update_log("pull-failed", {"image": target_image, "code": pull.get("code"), "detail": detail})
            raise GufoError(
                f"échec du téléchargement de l'image {target_image} : "
                f"{detail or 'podman pull a échoué'}"
            )
        pulled = True
        _update_log("pull-done", {"image": target_image})
        # Met à jour aussi le tag local `latest` sans re-télécharger.
        repo = str(catalog.get("image_repo") or GUFO_IMAGE_REPO).rstrip("/")
        core.run_cmd(["podman", "tag", target_image, f"{repo}:latest"], timeout=60)
    previous = current_version(cfg, catalog)
    state = {
        "imageVersion": target_version,
        "previousVersion": previous,
        "image": target_image,
        "updatedAt": core._now_iso(),
        "modelPreserved": True,
    }
    core.write_state(GUFO_RUNTIME_STATE, state)
    _update_log("update-done", {"version": target_version, "pulled": pulled})
    return {
        **check,
        "status": "updated",
        "pulled": pulled,
        "currentVersion": target_version,
        "latestVersion": target_version,
        "currentImage": target_image,
        "latestImage": target_image,
        "imageInstalled": True,
        "latestImageInstalled": True,
        "updateAvailable": False,
    }


def variant_launchability(variant: dict[str, Any], cfg: dict[str, Any] | None = None) -> tuple[bool, str]:
    if variant.get("launchable") is False:
        return False, str(variant.get("unavailableReason") or "variante non lançable")
    if variant.get("modality") == "omni":
        binary = omni_binary(cfg)
        if not binary:
            return False, (
                "llama-omni-server introuvable. Installez/compilez llama.cpp-omni "
                "(commit de250a94fbeb31711891e702b12963002bf676a7) ou configurez "
                "gufo.omni_binary / gufo.omni_image."
            )
    return True, ""


def download_support(variant: dict[str, Any]) -> tuple[bool, str]:
    if not variant.get("bundle") or not isinstance(variant.get("bundleFiles"), list) or not variant.get("bundleFiles"):
        return False, "aucun bundleFiles épinglé pour cette variante Gufo"
    return True, ""


def weight_status(
    key: str,
    catalog: dict[str, Any] | None = None,
    model_dir: Path | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    catalog = catalog or load_catalog()
    variants = catalog.get("variants") or {}
    if key not in variants:
        raise GufoError(f"Variante Gufo inconnue : {key}")
    variant = variants[key]
    model_dir = model_dir or default_model_dir(cfg)
    directory = str(variant.get("directory") or key)
    missing: list[str] = []
    problems: list[str] = []
    vision = False
    for entry in variant.get("bundleFiles") or []:
        if not isinstance(entry, dict):
            continue
        if entry.get("optional"):
            continue
        name = str(entry.get("name") or "")
        path = model_dir / directory / name
        if not core._verified_bundle_file(path, entry):
            missing.append(f"{directory}/{name}")
        if entry.get("role") == "vision" or entry.get("component") == "vision":
            vision = core._verified_bundle_file(path, entry)
    launchable, reason = variant_launchability(variant, cfg)
    ready = not missing and launchable
    status: dict[str, Any] = {
        "ready": ready,
        "missing": missing,
        "problems": problems,
        "vision": bool(vision),
        "launchable": launchable,
        "downloadable": download_support(variant)[0],
    }
    if not launchable:
        status["unavailable_reason"] = reason
        status["problems"].append(reason)
    return status


def download_plan(
    key: str,
    catalog: dict[str, Any] | None = None,
    model_dir: Path | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    catalog = catalog or load_catalog()
    model_dir = model_dir or default_model_dir(cfg)
    return core.halogen_download_plan(key, _wrapper_catalog(catalog), model_dir)


def download(
    key: str,
    cfg: dict[str, Any] | None = None,
    *,
    allow_download: bool = False,
    progress: Callable[[dict[str, Any]], None] | None = None,
    cancel: Any = None,
) -> dict[str, Any]:
    catalog = load_catalog()
    task = core.HalogenDownloadTask(
        key,
        cfg=cfg or core.load_config(),
        catalog=_wrapper_catalog(catalog),
        model_dir=default_model_dir(cfg),
        allow_download=allow_download,
        cancel_event=cancel,
    )
    return task.run(progress=progress)


def list_variants(
    cfg: dict[str, Any] | None = None,
    catalog: dict[str, Any] | None = None,
    model_dir: Path | None = None,
) -> list[dict[str, Any]]:
    catalog = catalog or load_catalog()
    model_dir = model_dir or default_model_dir(cfg)
    conf = gufo_config(cfg)
    images = local_image_refs()
    current = current_version(cfg, catalog)
    image = image_for(current, catalog)
    rows: list[dict[str, Any]] = []
    for key, variant in catalog.get("variants", {}).items():
        status = weight_status(key, catalog, model_dir, cfg)
        launchable, reason = variant_launchability(variant, cfg)
        rows.append({
            "key": key,
            "id": variant.get("id") or key,
            "label": variant.get("label") or key,
            "option_label": variant.get("optionLabel") or variant.get("label") or key,
            "modality": variant.get("modality") or "llm",
            "provider": variant.get("provider") or "",
            "license": variant.get("license") or "",
            "weights_gib": variant.get("weightsGiB"),
            "context": variant.get("context") or GUFO_DEFAULT_CONTEXT,
            "minimum_version": variant.get("minimumVersion") or current,
            "image": image if image in images else None,
            "image_error": "" if image in images else f"image requise absente localement : {image}",
            "weight_status": status,
            "ready": bool(status["ready"]),
            "available": bool(status["ready"] and launchable and image in images),
            "launchable": launchable,
            "unavailable_reason": reason,
            "downloadable": download_support(variant)[0],
            "note": variant.get("note") or "",
            "dsh_id": key,
            "dsh_name": f"Gufo · {variant.get('label') or key}",
        })
    return rows


def _component_path(model_dir: Path, directory: str, entry: str) -> str:
    if not entry or entry == ".":
        return f"/models/{directory}"
    return f"/models/{directory}/{entry}"


def _container_args(
    key: str,
    variant: dict[str, Any],
    cfg: dict[str, Any],
    model_dir: Path,
    image: str,
    *,
    overrides: dict[str, Any] | None = None,
) -> list[str]:
    conf = gufo_config(cfg)
    overrides = overrides or {}
    container_name = str(overrides.get("container_name") or conf.get("container_name") or "blackriver-launcher-gufo")
    api_port = int(overrides.get("api_port") or conf.get("api_port") or GUFO_DEFAULT_PORT)
    directory = str(variant.get("directory") or key)
    components = variant.get("components") or {}
    weights = components.get("weights") or {}
    entry = str(weights.get("entry") or ".")
    model_path = _component_path(model_dir, directory, entry)
    modality = str(variant.get("modality") or "llm")
    context = int(overrides.get("context") or variant.get("context") or conf.get("context") or GUFO_DEFAULT_CONTEXT)
    sessions = int(overrides.get("sessions") or variant.get("sessions") or conf.get("sessions") or 1)
    cache_dir = str(overrides.get("cache_dir") or conf.get("cache_dir") or "")
    cache_ram = int(overrides.get("cache_ram_bytes") or conf.get("cache_ram_bytes") or 0)
    cache_disk = int(overrides.get("cache_disk_bytes") or conf.get("cache_disk_bytes") or 0)
    args: list[str] = [
        "run", "-d", "--pull=never", "--name", container_name,
        "--label", f"{core.LAUNCHER_LABEL_KEY}={core.LAUNCHER_LABEL_VALUE}",
        "--label", f"{core.VARIANT_LABEL_KEY}={key}",
        "--label", f"{core.INSTANCE_LABEL_KEY}={key}",
        "-p", f"127.0.0.1:{api_port}:{GUFO_CONTAINER_PORT}",
        "--device", "/dev/kfd", "--device", "/dev/dri",
    ]
    if Path("/dev/accel/accel0").exists():
        args += ["--device", "/dev/accel/accel0"]
    args += [
        "--group-add", "keep-groups",
        "--security-opt", "seccomp=unconfined",
        "--ipc", "host",
        "--ulimit", "memlock=-1",
        "--userns", f"keep-id:uid={os.getuid()},gid={os.getgid()}",
        "-v", f"{model_dir}:/models:ro",
        "-e", "GUFO_MODELS_DIR=/models",
    ]
    if cache_dir:
        args += ["-v", f"{cache_dir}:/cache:rw", "-e", "GUFO_CACHE_DIR=/cache"]
    command: list[str] = [
        "gufo", "serve", modality,
        "--model", model_path,
        "--host", "0.0.0.0",
        "--port", str(GUFO_CONTAINER_PORT),
        "--no-download",
        "--served-model-name", key,
        "--log-level", "info",
    ]
    if modality in ("llm", "asr", "tts", "embedding", "rerank", "decision"):
        command += ["--context", str(context), "--sessions", str(sessions)]
    if cache_ram:
        command += ["--cache-ram-bytes", str(cache_ram)]
    if cache_disk:
        command += ["--cache-disk", "/cache", "--cache-disk-bytes", str(cache_disk)]
    # Composants Gufo : mmproj, dflash, mtp, dspark, vae.
    for role in ("mmproj", "dflash", "mtp", "dspark", "vae"):
        comp = components.get(role) or {}
        option = str(comp.get("option") or "")
        if not option or comp.get("install") == "optional":
            continue
        comp_entry = str(comp.get("entry") or ".")
        command += [option, _component_path(model_dir, directory, comp_entry)]
    args += [image] + command
    return args


def launch_spec(
    key: str,
    cfg: dict[str, Any] | None = None,
    *,
    overrides: dict[str, Any] | None = None,
    catalog: dict[str, Any] | None = None,
    model_dir: Path | None = None,
    images: list[str] | None = None,
) -> dict[str, Any]:
    catalog = catalog or load_catalog()
    variants = catalog.get("variants") or {}
    if key not in variants:
        raise GufoError(f"Variante Gufo inconnue : {key}")
    variant = variants[key]
    cfg = cfg or core.load_config()
    model_dir = model_dir or default_model_dir(cfg)
    status = weight_status(key, catalog, model_dir, cfg)
    launchable, reason = variant_launchability(variant, cfg)
    if not launchable:
        raise GufoError(f"Variante Gufo {key} non lançable : {reason}")
    if variant.get("modality") == "omni":
        return omni_launch_spec(key, cfg, overrides=overrides, catalog=catalog, model_dir=model_dir)
    current = current_version(cfg, catalog)
    image = image_for(current, catalog)
    images = local_image_refs() if images is None else images
    image_error = ""
    if image not in images:
        image_error = f"image requise absente localement : {image}"
    args = _container_args(key, variant, cfg, model_dir, image, overrides=overrides)
    conf = gufo_config(cfg)
    api_port = int((overrides or {}).get("api_port") or conf.get("api_port") or GUFO_DEFAULT_PORT)
    return {
        "key": key,
        "variant": variant,
        "label": variant.get("label") or key,
        "modality": variant.get("modality") or "llm",
        "image": image,
        "image_error": image_error,
        "image_tag": current,
        "model_id": key,
        "context": int(variant.get("context") or GUFO_DEFAULT_CONTEXT),
        "sessions": int(variant.get("sessions") or 1),
        "api_port": api_port,
        "container_name": str(conf.get("container_name") or "blackriver-launcher-gufo"),
        "args": args,
        "status": status,
        "ready": bool(status["ready"] and not image_error),
    }


def status(cfg: dict[str, Any] | None = None, *, query_health: bool = True) -> dict[str, Any]:
    cfg = cfg or core.load_config()
    conf = gufo_config(cfg)
    container_name = str(conf.get("container_name") or "blackriver-launcher-gufo")
    api_port = int(conf.get("api_port") or GUFO_DEFAULT_PORT)
    record = core.read_state(GUFO_STATE)
    out: dict[str, Any] = {
        "engine": "gufo",
        "record": record,
        "owned": False,
        "running": False,
        "ready": False,
        "container_name": container_name,
        "api_port": api_port,
        "image": None,
        "variant": None,
        "model_id": None,
        "health": None,
        "models": None,
        "log_dir": str(core.state_dir() / "gufo-logs"),
    }
    for container in core.podman_ps_running():
        if container.get("name") != container_name:
            continue
        out["owned"] = True
        out["running"] = True
        out["image"] = container.get("image")
        out["pid"] = container.get("pid")
        break
    if record:
        out["variant"] = record.get("variant")
        out["model_id"] = record.get("model_id")
        out["image"] = out["image"] or record.get("image")
    if query_health and out["running"]:
        base = f"http://127.0.0.1:{api_port}"
        health = core._http_json(base + "/health", 1.0)
        if isinstance(health, dict):
            out["health"] = health
        models = core._http_json(base + "/v1/models", 1.5)
        if isinstance(models, dict):
            out["models"] = models
        out["ready"] = bool(out["health"] or out["models"])
    return out


def start(
    key: str,
    cfg: dict[str, Any] | None = None,
    *,
    overrides: dict[str, Any] | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    cfg = cfg or core.load_config()
    spec = launch_spec(key, cfg, overrides=overrides)
    if spec.get("image_error"):
        raise GufoError(spec["image_error"])
    conf = gufo_config(cfg)
    api_port = int(spec.get("api_port") or conf.get("api_port") or GUFO_DEFAULT_PORT)
    if core.port_in_use(api_port):
        raise GufoError(f"Le port {api_port} est déjà utilisé ; rien n'a été lancé.")
    current = status(cfg, query_health=False)
    if current.get("owned") and current.get("running"):
        raise GufoError(f"Gufo launcher est déjà actif (variante {current.get('variant')}).")
    blockers = core.guard_blockers(cfg, engine="gufo")
    if blockers:
        raise GufoError("Démarrage refusé :\n  - " + "\n  - ".join(blockers))
    result = core.run_cmd(["podman"] + spec["args"], timeout=120)
    output = (result.get("stdout") or "") + (result.get("stderr") or "")
    if result.get("code") != 0:
        raise GufoError(f"podman run a échoué (code {result.get('code')}) : {core._tail(output, 1200)}")
    container_id = (result.get("stdout") or "").strip().splitlines()[-1] if (result.get("stdout") or "").strip() else ""
    record = {
        "container_id": container_id,
        "container_name": spec["container_name"],
        "image": spec["image"],
        "variant": key,
        "model_id": key,
        "api_port": api_port,
        "started_at": core._now_iso(),
        "model_dir": str(default_model_dir(cfg)),
    }
    core.write_state(GUFO_STATE, record)
    if progress:
        progress(f"Gufo démarré : {key} sur http://127.0.0.1:{api_port}/v1")
    return {"ok": True, "record": record, "spec": spec}


def stop(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or core.load_config()
    conf = gufo_config(cfg)
    container_name = str(conf.get("container_name") or "blackriver-launcher-gufo")
    current = status(cfg, query_health=False)
    if not current.get("owned"):
        core.remove_state(GUFO_STATE)
        return {"stopped": False, "message": "aucun conteneur Gufo possédé"}
    core.run_cmd(["podman", "stop", "--time", str(int(conf.get("stop_timeout_s") or 120)), container_name], timeout=180)
    core.run_cmd(["podman", "rm", container_name], timeout=60)
    core.remove_state(GUFO_STATE)
    return {"stopped": True, "container_name": container_name}


def logs(cfg: dict[str, Any] | None = None, lines: int = 200) -> str:
    cfg = cfg or core.load_config()
    conf = gufo_config(cfg)
    container_name = str(conf.get("container_name") or "blackriver-launcher-gufo")
    result = core.run_cmd(["podman", "logs", "--tail", str(max(1, int(lines))), container_name], timeout=30)
    return (result.get("stdout") or "") + (result.get("stderr") or "")


def dsh_models(cfg: dict[str, Any] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cfg = cfg or core.load_config()
    catalog = load_catalog()
    reasons = dict(core.DSH_REASONING_EFFORTS)
    gufo_models: list[dict[str, Any]] = []
    omni_models: list[dict[str, Any]] = []
    for key, variant in catalog.get("variants", {}).items():
        modality = str(variant.get("modality") or "llm")
        components = variant.get("components") or {}
        has_vision = bool(components.get("mmproj") or components.get("vision"))
        if modality == "omni":
            omni_models.append({
                "id": key,
                "name": f"Gufo Omni · {variant.get('label') or key}",
                "contextWindow": int(variant.get("context") or GUFO_OMNI_DEFAULT_CONTEXT),
                "maxTokens": int(variant.get("context") or GUFO_OMNI_DEFAULT_CONTEXT),
                "input": ["text", "audio", "image"],
                "reasoningEfforts": reasons,
            })
            continue
        input_types = ["text"]
        if has_vision and modality in ("llm", "decision"):
            input_types.append("image")
        if modality == "asr":
            input_types = ["audio"]
        gufo_models.append({
            "id": key,
            "name": f"Gufo · {variant.get('label') or key}",
            "contextWindow": int(variant.get("context") or GUFO_DEFAULT_CONTEXT),
            "maxTokens": 32768,
            "input": input_types,
            "reasoningEfforts": reasons,
        })
    return gufo_models, omni_models


def omni_binary(cfg: dict[str, Any] | None = None) -> str:
    conf = gufo_config(cfg)
    configured = str(conf.get("omni_binary") or "").strip()
    if configured:
        path = Path(configured).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    candidates = [
        Path.home() / "llama.cpp-omni" / "build" / "bin" / "llama-omni-server",
        Path.home() / "BlackRiver-llama.cpp-omni" / "build" / "bin" / "llama-omni-server",
        Path("/usr/local/bin/llama-omni-server"),
        Path("/usr/bin/llama-omni-server"),
    ]
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    result = core.run_cmd(["sh", "-c", "command -v llama-omni-server"], timeout=5)
    if result.get("code") == 0:
        found = (result.get("stdout") or "").strip()
        if found:
            return found
    return ""


def omni_launch_spec(
    key: str,
    cfg: dict[str, Any] | None = None,
    *,
    overrides: dict[str, Any] | None = None,
    catalog: dict[str, Any] | None = None,
    model_dir: Path | None = None,
) -> dict[str, Any]:
    catalog = catalog or load_catalog()
    variants = catalog.get("variants") or {}
    if key not in variants:
        raise GufoError(f"Variante Gufo inconnue : {key}")
    variant = variants[key]
    if variant.get("modality") != "omni":
        raise GufoError(f"La variante {key} n'est pas un preset omni")
    cfg = cfg or core.load_config()
    model_dir = model_dir or default_model_dir(cfg)
    conf = gufo_config(cfg)
    overrides = overrides or {}
    binary = str(overrides.get("omni_binary") or conf.get("omni_binary") or "").strip() or omni_binary(cfg)
    image = str(overrides.get("omni_image") or conf.get("omni_image") or "").strip()
    port = int(overrides.get("omni_port") or conf.get("omni_port") or GUFO_OMNI_DEFAULT_PORT)
    context = int(overrides.get("omni_context") or conf.get("omni_context") or GUFO_OMNI_DEFAULT_CONTEXT)
    ngl = int(overrides.get("omni_ngl") or conf.get("omni_ngl") or 99)
    directory = str(variant.get("directory") or key)
    weights = (variant.get("components") or {}).get("weights") or {}
    entry = str(weights.get("entry") or "MiniCPM-o-5_5-Uncensored-Q4_K_M.gguf")
    model_path = str(model_dir / directory / entry)
    status = weight_status(key, catalog, model_dir, cfg)
    image_error = ""
    args: list[str] = []
    if image:
        args = [
            "run", "-d", "--pull=never", "--name", "blackriver-launcher-gufo-omni",
            "--label", f"{core.LAUNCHER_LABEL_KEY}={core.LAUNCHER_LABEL_VALUE}",
            "--label", f"{core.VARIANT_LABEL_KEY}={key}",
            "--label", f"{core.INSTANCE_LABEL_KEY}={key}",
            "-p", f"127.0.0.1:{port}:8080",
            "--device", "/dev/kfd", "--device", "/dev/dri",
            "--group-add", "keep-groups",
            "--security-opt", "seccomp=unconfined",
            "--ipc", "host",
            "--ulimit", "memlock=-1",
            "--userns", f"keep-id:uid={os.getuid()},gid={os.getgid()}",
            "-v", f"{model_dir / directory}:/models:ro",
            image,
            "-m", f"/models/{entry}",
            "--host", "0.0.0.0",
            "--port", "8080",
            "-c", str(context),
            "-ngl", str(ngl),
        ]
    elif binary:
        args = [
            binary,
            "-m", model_path,
            "--host", "0.0.0.0",
            "--port", str(port),
            "-c", str(context),
            "-ngl", str(ngl),
        ]
    else:
        image_error = (
            "llama-omni-server introuvable. Installez/compilez llama.cpp-omni "
            "(commit de250a94fbeb31711891e702b12963002bf676a7) ou configurez "
            "gufo.omni_binary / gufo.omni_image."
        )
    return {
        "key": key,
        "variant": variant,
        "label": variant.get("label") or key,
        "modality": "omni",
        "image": image,
        "binary": binary,
        "image_error": image_error,
        "model_id": key,
        "context": context,
        "ngl": ngl,
        "api_port": port,
        "container_name": "blackriver-launcher-gufo-omni",
        "args": args,
        "status": status,
        "ready": bool(status["ready"] and not image_error),
    }


def omni_status(cfg: dict[str, Any] | None = None, *, query_health: bool = True) -> dict[str, Any]:
    cfg = cfg or core.load_config()
    conf = gufo_config(cfg)
    port = int(conf.get("omni_port") or GUFO_OMNI_DEFAULT_PORT)
    record = core.read_state(GUFO_OMNI_STATE)
    out: dict[str, Any] = {
        "engine": "omni",
        "record": record,
        "owned": False,
        "running": False,
        "ready": False,
        "api_port": port,
        "binary": omni_binary(cfg),
        "image": None,
        "variant": None,
        "model_id": None,
        "health": None,
        "models": None,
    }
    if record:
        out["variant"] = record.get("variant")
        out["model_id"] = record.get("model_id")
        out["image"] = record.get("image")
        out["binary"] = record.get("binary") or out["binary"]
        pid = int(record.get("pid") or 0)
        if pid and Path(f"/proc/{pid}").is_dir():
            out["owned"] = True
            out["running"] = True
            out["pid"] = pid
    if query_health and out["running"]:
        base = f"http://127.0.0.1:{port}"
        health = core._http_json(base + "/health", 1.0)
        if isinstance(health, dict):
            out["health"] = health
        models = core._http_json(base + "/v1/models", 1.5)
        if isinstance(models, dict):
            out["models"] = models
        out["ready"] = bool(out["health"] or out["models"])
    return out


def omni_start(
    key: str,
    cfg: dict[str, Any] | None = None,
    *,
    overrides: dict[str, Any] | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    cfg = cfg or core.load_config()
    spec = omni_launch_spec(key, cfg, overrides=overrides)
    if spec.get("image_error"):
        raise GufoError(spec["image_error"])
    conf = gufo_config(cfg)
    port = int(spec.get("api_port") or conf.get("omni_port") or GUFO_OMNI_DEFAULT_PORT)
    if core.port_in_use(port):
        raise GufoError(f"Le port {port} est déjà utilisé ; rien n'a été lancé.")
    current = omni_status(cfg, query_health=False)
    if current.get("owned") and current.get("running"):
        raise GufoError(f"Le preset omni est déjà actif (variante {current.get('variant')}).")
    blockers = core.guard_blockers(cfg, engine="omni")
    if blockers:
        raise GufoError("Démarrage refusé :\n  - " + "\n  - ".join(blockers))
    if spec.get("image"):
        result = core.run_cmd(["podman"] + spec["args"], timeout=120)
        output = (result.get("stdout") or "") + (result.get("stderr") or "")
        if result.get("code") != 0:
            raise GufoError(f"podman run a échoué (code {result.get('code')}) : {core._tail(output, 1200)}")
        record = {
            "container_name": "blackriver-launcher-gufo-omni",
            "image": spec["image"],
            "variant": key,
            "model_id": key,
            "api_port": port,
            "started_at": core._now_iso(),
        }
    else:
        log_dir = core.state_dir() / "gufo-logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "gufo-omni.log"
        handle = log_path.open("a", encoding="utf-8")
        process = subprocess.Popen(
            spec["args"],
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=False,
        )
        record = {
            "pid": process.pid,
            "binary": spec["binary"],
            "variant": key,
            "model_id": key,
            "api_port": port,
            "started_at": core._now_iso(),
            "log_file": str(log_path),
        }
    core.write_state(GUFO_OMNI_STATE, record)
    if progress:
        progress(f"Preset omni démarré : {key} sur http://127.0.0.1:{port}/v1")
    return {"ok": True, "record": record, "spec": spec}


def omni_stop(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or core.load_config()
    conf = gufo_config(cfg)
    record = core.read_state(GUFO_OMNI_STATE)
    if not record:
        return {"stopped": False, "message": "aucun preset omni possédé"}
    if record.get("image"):
        core.run_cmd(["podman", "stop", "--time", str(int(conf.get("stop_timeout_s") or 120)), "blackriver-launcher-gufo-omni"], timeout=180)
        core.run_cmd(["podman", "rm", "blackriver-launcher-gufo-omni"], timeout=60)
    else:
        pid = int(record.get("pid") or 0)
        if pid and Path(f"/proc/{pid}").is_dir():
            try:
                os.kill(pid, 15)
            except OSError:
                pass
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline and Path(f"/proc/{pid}").is_dir():
                time.sleep(0.2)
            if Path(f"/proc/{pid}").is_dir():
                try:
                    os.kill(pid, 9)
                except OSError:
                    pass
    core.remove_state(GUFO_OMNI_STATE)
    return {"stopped": True, "record": record}


def omni_logs(cfg: dict[str, Any] | None = None, lines: int = 200) -> str:
    cfg = cfg or core.load_config()
    record = core.read_state(GUFO_OMNI_STATE)
    if not record:
        return ""
    if record.get("image"):
        result = core.run_cmd(["podman", "logs", "--tail", str(max(1, int(lines))), "blackriver-launcher-gufo-omni"], timeout=30)
        return (result.get("stdout") or "") + (result.get("stderr") or "")
    log_file = str(record.get("log_file") or "")
    if not log_file:
        return ""
    try:
        text = Path(log_file).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-max(1, int(lines)):])
