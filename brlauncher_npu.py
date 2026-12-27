"""Pool NPU résident du BlackRiver Launcher.

Le service NPU est disponible en permanence sur `127.0.0.1:8742` : un petit
proxy OpenAI-compatible qui démarre à la demande un conteneur worker Halogen
éphémère (`_hg_npu_alone=1`) sur `/dev/accel/accel0`, achemine la requête au
modèle demandé puis arrête le worker (sauf ASR ou TTS maintenu chaud selon le
TTL keep-warm).

Aucun téléchargement implicite : un modèle n'est lançable que si tous les
fichiers de son plan sont déjà présents dans le répertoire de modèles (révision
préparée ou dossier de base complet), s'il est coché dans `npu.models` et si le
service est activé. Les fichiers manquants ne sont téléchargés que sur demande
explicite (bouton GUI avec confirmation ou commande CLI `npu download`). Le nom
du conteneur worker appartient au launcher ; un conteneur étranger n'est jamais
adopté ni arrêté.
"""
from __future__ import annotations

import copy
import glob
import hashlib
import http.client
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from base64 import b64decode
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import brlauncher_core as core

LOOPBACK = "127.0.0.1"
LOG = logging.getLogger("blackriver.npu")

NPU_ENDPOINTS = (
    "/v1/moderations",
    "/v1/systemone",
    "/v1/chat/completions",
    "/classify",
    "/v1/embeddings",
    "/v1/rerank",
    "/v1/images/generations",
    "/v1/images/edits",
    "/v1/images/variations",
    "/v1/audio/transcriptions",
    "/v1/audio/speech",
)
IMAGE_SIZES = (
    "256x256", "512x512", "768x768", "1024x1024", "768x512", "512x768",
    "1024x768", "768x1024", "1024x576", "576x1024", "640x512", "512x640",
    "896x512", "512x896", "1024x448", "448x1024", "1024x512", "512x1024",
    "1024x640", "640x1024",
)
TTS_VOICES = ("aiden", "dylan", "eric", "ono_anna", "ryan", "serena", "sohee", "uncle_fu", "vivian")
TTS_LANGUAGES = (
    "auto", "chinese", "english", "french", "german", "italian", "japanese", "korean",
    "portuguese", "russian", "spanish", "beijing_dialect", "sichuan_dialect",
)
LFM_TTS_LANGUAGES = (
    "auto", "ar", "da", "de", "el", "en", "en-US", "en-GB", "fi", "fr", "he", "it", "ja",
    "ko", "nl", "pl", "pt", "es", "sv", "tr", "zh", "arabic", "danish", "german", "greek",
    "english", "finnish", "french", "hebrew", "italian", "japanese", "korean", "dutch",
    "polish", "portuguese", "spanish", "swedish", "turkish", "chinese",
)
EMBEDDING_DIMS = {
    "qwen3-embedding-0.6b": 1024,
    "qwen3-embedding-4b": 2560,
    "embeddinggemma-2": 768,
    "wemm-embedding-4b": 2560,
}
EMBEDDING_MRL = {
    "embeddinggemma-2": [32, 64, 128, 256, 512, 768],
    "wemm-embedding-4b": [64, 128, 256, 512, 1024, 2560],
    "qwen3-embedding-0.6b": [32, 64, 128, 256, 512, 1024],
    "qwen3-embedding-4b": [32, 64, 128, 256, 512, 1024, 2560],
}
OWNER_LABEL = "ai.blackriver.npu.owner"
MODEL_LABEL = "ai.blackriver.npu.model"
_IMAGE_CACHE: dict[tuple[str, str], dict[str, Any]] = {}

# Choix par tâche exposés dans le launcher (GUI, CLI et défauts MCP).
NPU_TASK_CHOICES = (
    {
        "task": "asr",
        "label": "Reconnaissance vocale (ASR)",
        "hint": "npu_transcribe · peut rester chaud selon keep_warm",
        "default": "qwen3-asr-0.6b",
    },
    {
        "task": "tts",
        "label": "Synthèse vocale (TTS)",
        "hint": "npu_speech · Qwen3-TTS (9 voix) ou LFM3 audio (female/male) · peut rester chaud selon keep_warm",
        "default": "qwen3-tts-0.6b-customvoice",
    },
    {
        "task": "chat",
        "label": "Texte / conversation NPU",
        "hint": "npu_chat · texte court, vision, OCR et résumés",
        "default": "qwen3.5-2b",
    },
    {
        "task": "score",
        "label": "Reranker de recherche",
        "hint": "npu_rerank",
        "default": "qwen3-reranker-4b",
    },
    {
        "task": "embedding",
        "label": "Embeddings",
        "hint": "npu_embed",
        "default": "qwen3-embedding-0.6b",
    },
    {
        "task": "image",
        "label": "Génération / édition d'image",
        "hint": "npu_generate_image · npu_edit_image",
        "default": "flux2-klein-4b",
    },
    {
        "task": "decision",
        "label": "Décisions rapides",
        "hint": "décisions texte/image",
        "default": "decider-0.8b",
    },
    {
        "task": "systemone",
        "label": "d1 · décisions multimodales",
        "hint": "npu_systemone",
        "default": "d1-2b",
    },
    {
        "task": "moderation",
        "label": "Modération",
        "hint": "npu_moderate",
        "default": "qwen3guard-gen-0.6b",
    },
    {
        "task": "classify",
        "label": "Inspection d'outil",
        "hint": "npu_classify · avis consultatif",
        "default": "halogen-spotter-0.6b",
    },
)
NPU_CATEGORY_LABELS = {
    "chat": "LFM3 · conversation, vision and audio",
    "systemone": "d1 · multimodal decisions",
    "tts": "Qwen · speech synthesis",
    "asr": "Qwen · speech recognition",
    "decision": "Fast decisions",
    "embedding": "Search embeddings",
    "score": "Search reranking",
    "text": "Short text",
    "image": "Image generation",
    "moderation": "Optional inspection models",
    "classify": "Optional inspection models",
    "guard": "Optional inspection models",
}
NPU_CATEGORY_ORDER = (
    "Document pages · OCR",
    "LFM3 · conversation, vision and audio",
    "d1 · multimodal decisions",
    "Qwen · speech synthesis",
    "Qwen · speech recognition",
    "Fast decisions",
    "Search embeddings",
    "Search reranking",
    "Short text",
    "Image generation",
    "Optional inspection models",
    "Autres modèles",
)


class NpuError(RuntimeError):
    """Erreur présentable du proxy NPU."""

    def __init__(self, message: str, *, status: int = 503, code: str = "npu_error") -> None:
        super().__init__(message)
        self.message = message
        self.status = int(status)
        self.code = code

    def body(self) -> dict[str, Any]:
        return {"error": {"message": self.message, "type": "npu_error", "code": self.code}}


class NpuResponse:
    __slots__ = ("status", "content_type", "body")

    def __init__(self, status: int, content_type: str, body: bytes) -> None:
        self.status = status
        self.content_type = content_type
        self.body = body

    def json(self) -> Any:
        return json.loads(self.body.decode("utf-8", "replace"))


# ---------------------------------------------------------------------------
# Catalogue et plan de fichiers
# ---------------------------------------------------------------------------

def npu_catalog_path() -> Path:
    return Path(__file__).resolve().parent / "catalog" / "npu-models.json"


def npu_catalog() -> dict[str, Any]:
    path = npu_catalog_path()
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as error:
        raise NpuError(f"catalogue NPU illisible ({path}) : {error}", code="npu_catalog_error") from error


def npu_presets(catalog: dict[str, Any]) -> list[dict[str, Any]]:
    return list(catalog.get("presets") or [])


def npu_preset(model: str, catalog: dict[str, Any]) -> dict[str, Any] | None:
    for preset in npu_presets(catalog):
        if preset.get("id") == model:
            return preset
    return None


def npu_model_dir(cfg: dict[str, Any]) -> Path:
    value = str((cfg.get("npu") or {}).get("model_dir") or "").strip()
    return Path(value).expanduser() if value else core.default_halogen_model_dir()


def npu_model_category(preset: dict[str, Any]) -> str:
    if preset.get("id") == "ovisocr3":
        return "Document pages · OCR"
    return NPU_CATEGORY_LABELS.get(str(preset.get("task") or ""), "Autres modèles")


def npu_model_groups(catalog: dict[str, Any] | None = None) -> list[tuple[str, list[dict[str, Any]]]]:
    """Groupes d'affichage des presets NPU (même ordre que Workspace)."""
    catalog = catalog or npu_catalog()
    buckets: dict[str, list[dict[str, Any]]] = {}
    for preset in npu_presets(catalog):
        buckets.setdefault(npu_model_category(preset), []).append(preset)
    order = {label: index for index, label in enumerate(NPU_CATEGORY_ORDER)}
    return sorted(buckets.items(), key=lambda item: order.get(item[0], len(order)))


def npu_choice_task(task: str) -> dict[str, Any] | None:
    for entry in NPU_TASK_CHOICES:
        if entry["task"] == task:
            return entry
    return None


def npu_preset_matches_task(preset: dict[str, Any], task: str) -> bool:
    """Compatibilité d'un preset avec une tâche de choix du launcher."""
    if not preset:
        return False
    preset_task = str(preset.get("task") or "")
    if task == "tts":
        return preset_task == "tts" or bool(preset.get("audio"))
    if task == "chat":
        return preset_task in ("chat", "text")
    return preset_task == task


def npu_keep_warm_compatible(preset: dict[str, Any] | None) -> bool:
    """Modèles pouvant rester chauds : ASR et TTS (Qwen3-TTS ou LFM3 audio)."""
    if not preset:
        return False
    return str(preset.get("task") or "") == "asr" or npu_preset_matches_task(preset, "tts")


def npu_task_candidates(
    task: str,
    catalog: dict[str, Any] | None = None,
    selected: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    catalog = catalog or npu_catalog()
    chosen = set(selected) if selected is not None else None
    return [
        str(preset["id"])
        for preset in npu_presets(catalog)
        if npu_preset_matches_task(preset, task) and (chosen is None or preset["id"] in chosen)
    ]


def _resolve_npu_choices(
    raw_choices: dict[str, Any],
    models: list[str],
    catalog: dict[str, Any],
) -> dict[str, str]:
    """Choix effectifs par tâche : explicite valide, sinon défaut sélectionné, sinon premier compatible."""
    presets = {str(p["id"]): p for p in npu_presets(catalog)}
    selected = set(models)
    out: dict[str, str] = {}
    for entry in NPU_TASK_CHOICES:
        task = str(entry["task"])
        configured = raw_choices.get(task)
        chosen = ""
        if (
            isinstance(configured, str)
            and configured in selected
            and npu_preset_matches_task(presets.get(configured, {}), task)
        ):
            chosen = configured
        else:
            default = str(entry.get("default") or "")
            if default in selected and npu_preset_matches_task(presets.get(default, {}), task):
                chosen = default
            else:
                for preset in npu_presets(catalog):
                    if preset["id"] in selected and npu_preset_matches_task(preset, task):
                        chosen = str(preset["id"])
                        break
        out[task] = chosen
    return out


def _limit_exclusive_task_models(
    models: list[str],
    presets: dict[str, dict[str, Any]],
) -> list[str]:
    """Au plus un ASR et un TTS ; en cas de doublon, garde le défaut de la tâche si présent."""
    out = list(models)
    for task in ("asr", "tts"):
        matching = [m for m in out if presets.get(m, {}).get("task") == task]
        if len(matching) <= 1:
            continue
        entry = npu_choice_task(task) or {}
        default = str(entry.get("default") or "")
        keep = default if default in matching else matching[0]
        out = [m for m in out if presets.get(m, {}).get("task") != task or m == keep]
    return out


def npu_selection(cfg: dict[str, Any], catalog: dict[str, Any] | None = None) -> dict[str, Any]:
    """Sélection NPU effective.

    `npu.models` absent = compatibilité : tous les modèles dont les fichiers sont
    déjà complets localement sont sélectionnés (aucun téléchargement implicite),
    avec au plus un ASR et un TTS (défaut de la tâche s'il est prêt).
    `npu.models` explicite (même vide) fait foi. Au plus un ASR et un TTS.
    """
    catalog = catalog or npu_catalog()
    npu_cfg = cfg.get("npu") or {}
    presets = {str(p["id"]): p for p in npu_presets(catalog)}
    enabled = bool(npu_cfg.get("enabled", True))
    raw_models = npu_cfg.get("models")
    errors: list[str] = []
    explicit = isinstance(raw_models, list)
    models: list[str] = []
    if explicit:
        for value in raw_models:
            if not isinstance(value, str) or value not in presets:
                errors.append(f"Modèle NPU inconnu dans la sélection : {value!r}.")
                continue
            if value not in models:
                models.append(value)
        for task, message in (
            ("asr", "Un seul modèle ASR peut être sélectionné à la fois."),
            ("tts", "Un seul modèle TTS Qwen3 peut être sélectionné à la fois."),
        ):
            matching = [m for m in models if presets[m].get("task") == task]
            if len(matching) > 1:
                errors.append(message)
                keep = matching[0]
                models = [m for m in models if presets[m].get("task") != task or m == keep]
    else:
        model_dir = npu_model_dir(cfg)
        ready_models: list[str] = []
        for preset in npu_presets(catalog):
            try:
                if inspect_model(str(preset["id"]), catalog, model_dir).get("ready"):
                    ready_models.append(str(preset["id"]))
            except Exception:
                continue
        models = _limit_exclusive_task_models(ready_models, presets)
    selected = set(models)
    raw_keep = npu_cfg.get("keep_warm")
    if raw_keep is None:
        keep_list = ["qwen3-asr-0.6b"]
    elif isinstance(raw_keep, list):
        keep_list = [str(m) for m in raw_keep if isinstance(m, str)]
    else:
        keep_list = []
    keep_warm = sorted(
        {
            m
            for m in keep_list
            if m in selected and npu_keep_warm_compatible(presets.get(m))
        }
    )
    keep_asr = any(
        str((presets.get(m) or {}).get("task") or "") == "asr" for m in keep_warm
    )
    keep_tts = any(
        npu_preset_matches_task(presets.get(m) or {}, "tts") for m in keep_warm
    )
    raw_choices = npu_cfg.get("choices") if isinstance(npu_cfg.get("choices"), dict) else {}
    return {
        "enabled": enabled,
        "explicit": explicit,
        "models": models,
        "keep_warm": keep_warm,
        "keep_asr": keep_asr,
        "keep_tts": keep_tts,
        "choices": _resolve_npu_choices(raw_choices, models, catalog),
        "errors": errors,
    }


def update_npu_config(
    cfg: dict[str, Any],
    patch: dict[str, Any],
    catalog: dict[str, Any] | None = None,
    *,
    save: bool = False,
) -> dict[str, Any]:
    """Valide et applique un patch de configuration NPU ; retourne une copie.

    Aucune écriture disque sauf `save=True` (atomique via core.save_config).
    Lève NpuError (code npu_selection_invalid) si le patch viole les règles :
    au plus un ASR et un TTS, choix par tâche cohérent avec les modèles cochés.
    """
    if not isinstance(patch, dict):
        raise NpuError("Configuration NPU invalide : objet JSON attendu.", status=400, code="npu_invalid_request")
    allowed = {"enabled", "models", "choices", "keep_warm", "keep_asr", "keep_tts"}
    unknown = sorted(set(patch) - allowed)
    if unknown:
        raise NpuError(
            "Clés de configuration NPU non prises en charge : " + ", ".join(unknown) + ".",
            status=400,
            code="npu_invalid_request",
        )
    catalog = catalog or npu_catalog()
    out = copy.deepcopy(cfg)
    npu_cfg = out.setdefault("npu", {})
    presets = {str(p["id"]): p for p in npu_presets(catalog)}
    if "enabled" in patch:
        if not isinstance(patch["enabled"], bool):
            raise NpuError("'enabled' doit être un booléen.", status=400, code="npu_selection_invalid")
        npu_cfg["enabled"] = patch["enabled"]
    raw_models = npu_cfg.get("models")
    if isinstance(raw_models, list):
        current_models = [m for m in raw_models if isinstance(m, str) and m in presets]
    elif "models" not in patch:
        current_models = npu_selection(out, catalog)["models"]
        current_models = [m for m in current_models if m in presets]
    else:
        current_models = []
    if "models" in patch:
        models_in = patch["models"]
        if not isinstance(models_in, list) or any(not isinstance(m, str) for m in models_in):
            raise NpuError(
                "'models' doit être une liste d'identifiants de modèles NPU.",
                status=400,
                code="npu_selection_invalid",
            )
        models: list[str] = []
        for model in models_in:
            if model not in presets:
                raise NpuError(
                    f"Modèle NPU inconnu : {model!r}.",
                    status=400,
                    code="npu_selection_invalid",
                )
            if model not in models:
                models.append(model)
        asr = [m for m in models if presets[m].get("task") == "asr"]
        tts = [m for m in models if presets[m].get("task") == "tts"]
        if len(asr) > 1:
            raise NpuError(
                "Un seul modèle ASR Halogen peut être sélectionné (qwen3-asr-0.6b ou qwen3-asr-1.7b).",
                status=400,
                code="npu_selection_invalid",
            )
        if len(tts) > 1:
            raise NpuError(
                "Un seul modèle TTS Qwen3 Halogen peut être sélectionné (0.6B ou 1.7B).",
                status=400,
                code="npu_selection_invalid",
            )
        current_models = models
        npu_cfg["models"] = models
    selected = set(current_models)
    raw_existing_choices = npu_cfg.get("choices") if isinstance(npu_cfg.get("choices"), dict) else {}
    choices_cfg = dict(raw_existing_choices)
    if "choices" in patch:
        choices_in = patch["choices"]
        if not isinstance(choices_in, dict):
            raise NpuError(
                "'choices' doit être un objet tâche → modèle NPU.",
                status=400,
                code="npu_selection_invalid",
            )
        for task, model in choices_in.items():
            if npu_choice_task(task) is None:
                raise NpuError(f"Tâche NPU inconnue : {task!r}.", status=400, code="npu_selection_invalid")
            if model in (None, ""):
                choices_cfg.pop(task, None)
                continue
            if not isinstance(model, str) or model not in presets:
                raise NpuError(
                    f"Modèle NPU inconnu pour la tâche {task} : {model!r}.",
                    status=400,
                    code="npu_selection_invalid",
                )
            if model not in selected:
                raise NpuError(
                    f"Le modèle {model} doit d'abord être coché dans la sélection NPU.",
                    status=400,
                    code="npu_selection_invalid",
                )
            if not npu_preset_matches_task(presets[model], task):
                raise NpuError(
                    f"Le modèle {model} ne convient pas à la tâche {task}.",
                    status=400,
                    code="npu_selection_invalid",
                )
            choices_cfg[task] = model
    sanitized: dict[str, str] = {}
    for task, model in choices_cfg.items():
        if npu_choice_task(task) is None:
            continue
        if (
            isinstance(model, str)
            and model in selected
            and model in presets
            and npu_preset_matches_task(presets[model], task)
        ):
            sanitized[task] = model
    if sanitized or "choices" in patch or "choices" in npu_cfg:
        npu_cfg["choices"] = sanitized

    raw_keep = npu_cfg.get("keep_warm")
    keep_touched = any(key in patch for key in ("keep_warm", "keep_asr", "keep_tts"))
    if isinstance(raw_keep, list):
        keep_list = [m for m in raw_keep if isinstance(m, str)]
        keep_touched = True
    elif raw_keep is None and keep_touched:
        # Compatibilité : sans clé keep_warm, l'ASR par défaut reste chaud.
        keep_list = ["qwen3-asr-0.6b"]
    else:
        keep_list = []
    had_tts_keep = any(
        m in selected
        and npu_keep_warm_compatible(presets.get(m))
        and npu_preset_matches_task(presets.get(m) or {}, "tts")
        for m in keep_list
    )
    if "keep_warm" in patch:
        keep_in = patch["keep_warm"]
        if not isinstance(keep_in, list) or any(not isinstance(m, str) for m in keep_in):
            raise NpuError(
                "'keep_warm' doit être une liste d'identifiants ASR ou TTS.",
                status=400,
                code="npu_selection_invalid",
            )
        for model in keep_in:
            if model not in selected or not npu_keep_warm_compatible(presets.get(model)):
                raise NpuError(
                    f"Le modèle keep-warm {model!r} doit être un modèle ASR ou TTS sélectionné.",
                    status=400,
                    code="npu_selection_invalid",
                )
        keep_list = [m for m in current_models if m in set(keep_in)]
    if "keep_asr" in patch:
        if not isinstance(patch["keep_asr"], bool):
            raise NpuError("'keep_asr' doit être un booléen.", status=400, code="npu_selection_invalid")
        keep_list = [m for m in keep_list if presets.get(m, {}).get("task") != "asr"]
        if patch["keep_asr"]:
            asr_models = [m for m in current_models if presets.get(m, {}).get("task") == "asr"]
            if not asr_models:
                raise NpuError(
                    "Cochez d'abord un modèle ASR (qwen3-asr-0.6b ou qwen3-asr-1.7b) pour le maintenir chaud.",
                    status=400,
                    code="npu_selection_invalid",
                )
            keep_list.append(asr_models[0])
    follow_tts_choice = (
        had_tts_keep
        and "choices" in patch
        and "keep_warm" not in patch
        and "keep_tts" not in patch
    )
    if "keep_tts" in patch:
        if not isinstance(patch["keep_tts"], bool):
            raise NpuError("'keep_tts' doit être un booléen.", status=400, code="npu_selection_invalid")
        follow_tts_choice = bool(patch["keep_tts"])
    if "keep_tts" in patch or follow_tts_choice:
        keep_list = [m for m in keep_list if not npu_preset_matches_task(presets.get(m) or {}, "tts")]
        if "keep_tts" in patch and not patch["keep_tts"]:
            pass
        else:
            effective_tts = _resolve_npu_choices(choices_cfg, current_models, catalog).get("tts") or ""
            if not effective_tts and "keep_tts" in patch:
                raise NpuError(
                    "Cochez d'abord un modèle TTS (qwen3-tts-0.6b-customvoice, qwen3-tts-1.7b-customvoice "
                    "ou un modèle audio LFM3) pour le maintenir chaud.",
                    status=400,
                    code="npu_selection_invalid",
                )
            if effective_tts:
                keep_list.append(effective_tts)
    if keep_touched or follow_tts_choice:
        deduped: list[str] = []
        for model in keep_list:
            if (
                model in selected
                and npu_keep_warm_compatible(presets.get(model))
                and model not in deduped
            ):
                deduped.append(model)
        npu_cfg["keep_warm"] = deduped
    if save:
        core.save_config(out)
    return out


def npu_image(cfg: dict[str, Any], catalog: dict[str, Any] | None = None) -> str:
    value = str((cfg.get("npu") or {}).get("image") or "").strip()
    if value:
        return value
    catalog = catalog or npu_catalog()
    return str(catalog.get("image") or "ghcr.io/peonist-ai/halogen-flash-server:0.23.12")


def _semver(value: str) -> tuple[int, int, int] | None:
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", value or "")
    if not match:
        return None
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def image_has_xrt(image: str) -> bool:
    parts = _semver(image)
    return bool(parts and (parts[0] > 0 or parts[1] > 19 or (parts[1] == 19 and parts[2] >= 1)))


def _source_ok(repo: Any, revision: Any) -> bool:
    return bool(
        isinstance(repo, str)
        and re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", repo)
        and isinstance(revision, str)
        and re.fullmatch(r"[a-f0-9]{40}", revision)
    )


def npu_file_plan(catalog: dict[str, Any], ids: list[str]) -> list[dict[str, Any]]:
    """Port de `npuFilePlan` : tous les fichiers requis, dépendances incluses."""
    entries = catalog.get("manifest_entries") or {}
    added = {p["id"]: p for p in npu_presets(catalog)}
    plan: dict[str, dict[str, Any]] = {}
    visited: set[str] = set()

    def add(owner: str, prefix: str = "") -> None:
        key = f"{owner}:{prefix}"
        if key in visited:
            return
        visited.add(key)
        row = entries.get(owner)
        if not isinstance(row, dict):
            raise NpuError(f"entrée de manifeste NPU absente pour {owner}", status=503, code="npu_manifest_missing")
        files = [f for f in (row.get("files") or []) if isinstance(f, dict) and (not prefix or str(f.get("name", "")).startswith(prefix))]
        if files and not _source_ok(row.get("repo"), row.get("revision")):
            raise NpuError(f"source du manifeste NPU non épinglée pour {owner}", status=503, code="npu_manifest_unpinned")
        for file in files:
            repo = file.get("repo") or row.get("repo")
            revision = file.get("revision") or row.get("revision")
            if not _source_ok(repo, revision):
                raise NpuError(f"source de fichier NPU non épinglée pour {owner}/{file.get('name')}", status=503, code="npu_manifest_unpinned")
            name = str(file.get("name") or "")
            if not name or name.startswith("/") or "\\" in name or any(p in ("", "..") for p in name.split("/")):
                raise NpuError(f"nom de fichier NPU invalide : {owner}/{name}", status=503, code="npu_manifest_invalid")
            plan[f"{owner}/{name}"] = {
                "id": owner,
                "name": name,
                "size": int(file.get("size") or 0),
                "sha256": str(file.get("sha256") or ""),
                "repo": repo,
                "revision": revision,
            }
        if not prefix:
            for kind in ("devices", "vis", "aud"):
                dependency = row.get(kind)
                if dependency and dependency != owner:
                    add(str(dependency), f"{kind}/")
            checkpoint = row.get("checkpoint")
            if checkpoint:
                add(str(checkpoint))
            for dependency in (added.get(owner) or {}).get("requires") or []:
                add(str(dependency))
            if not files and not any(row.get(k) for k in ("devices", "vis", "aud", "checkpoint")):
                raise NpuError(f"aucun fichier au manifeste NPU pour {owner}", status=503, code="npu_manifest_empty")

    for model in ids:
        add(model)
    return list(plan.values())


def _owner_candidates(model_dir: Path, owner: str, row: dict[str, Any]) -> list[Path]:
    revision = str(row.get("revision") or "")
    candidates: list[Path] = []
    storage = str(row.get("storageRevision") or "")
    rev = storage or revision
    if re.fullmatch(r"[a-f0-9]{40}", rev):
        candidates.append(model_dir / "npu" / ".revisions" / owner / rev)
    base = model_dir / "npu" / owner
    if base not in candidates:
        candidates.append(base)
    return candidates


def _dir_has_files(directory: Path, files: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    missing: list[str] = []
    for file in files:
        path = directory / file["name"]
        try:
            stat = path.stat()
        except OSError:
            missing.append(file["name"])
            continue
        if not path.is_file() or stat.st_size != int(file["size"]):
            missing.append(file["name"])
    return (not missing, missing)


def _inspect_plan(catalog: dict[str, Any], plan: list[dict[str, Any]], model_dir: Path) -> tuple[bool, list[str], dict[str, Path]]:
    entries = catalog.get("manifest_entries") or {}
    by_owner: dict[str, list[dict[str, Any]]] = {}
    for file in plan:
        by_owner.setdefault(file["id"], []).append(file)
    owners: dict[str, Path] = {}
    missing: list[str] = []
    for owner, files in by_owner.items():
        row = entries.get(owner) or {}
        chosen: Path | None = None
        best_missing: list[str] | None = None
        for candidate in _owner_candidates(model_dir, owner, row):
            ok, missing_files = _dir_has_files(candidate, files)
            if ok:
                chosen = candidate
                break
            if best_missing is None or len(missing_files) < len(best_missing):
                best_missing = missing_files
        if chosen is None:
            for name in (best_missing if best_missing is not None else [f["name"] for f in files]):
                missing.append(f"{owner}/{name}")
        else:
            owners[owner] = chosen
    return (not missing, missing, owners)


def _missing_for_model(catalog: dict[str, Any], model: str, model_dir: Path) -> list[str]:
    preset = npu_preset(model, catalog)
    if preset is None:
        return [f"modèle NPU inconnu : {model}"]
    try:
        plan = npu_file_plan(catalog, [model])
    except NpuError as error:
        return [error.message]
    ready, missing, _owners = _inspect_plan(catalog, plan, model_dir)
    return [] if ready else missing


def inspect_model(model: str, catalog: dict[str, Any], model_dir: Path) -> dict[str, Any]:
    preset = npu_preset(model, catalog)
    if preset is None:
        return {
            "id": model,
            "label": model,
            "task": "",
            "category": "Autres modèles",
            "ready": False,
            "missing": [f"modèle NPU inconnu : {model}"],
            "missing_count": 1,
            "missing_bytes": 0,
            "bytes": 0,
            "ready_bytes": 0,
            "owners": {},
        }
    try:
        plan = npu_file_plan(catalog, [model])
    except NpuError as error:
        return {
            "id": model,
            "label": preset.get("label", model),
            "task": preset.get("task", ""),
            "category": npu_model_category(preset),
            "ready": False,
            "missing": [error.message],
            "missing_count": 1,
            "missing_bytes": 0,
            "bytes": 0,
            "ready_bytes": 0,
            "owners": {},
        }
    ready, missing, owners = _inspect_plan(catalog, plan, model_dir)
    total_bytes = sum(int(f["size"]) for f in plan)
    size_by_key = {f"{f['id']}/{f['name']}": int(f.get("size") or 0) for f in plan}
    missing_bytes = sum(size_by_key.get(name, 0) for name in missing)
    return {
        "id": model,
        "label": preset.get("label", model),
        "task": preset.get("task", ""),
        "category": npu_model_category(preset),
        "ready": ready,
        "missing": missing[:64],
        "missing_count": len(missing),
        "missing_bytes": missing_bytes,
        "bytes": total_bytes,
        "ready_bytes": max(0, total_bytes - missing_bytes),
        "owners": {owner: str(path) for owner, path in owners.items()},
    }


def list_npu_models(
    cfg: dict[str, Any],
    catalog: dict[str, Any] | None = None,
    selection: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    catalog = catalog or npu_catalog()
    model_dir = npu_model_dir(cfg)
    selection = selection if selection is not None else npu_selection(cfg, catalog)
    selected = set(selection.get("models") or [])
    rows = []
    for preset in npu_presets(catalog):
        model_id = str(preset["id"])
        row = inspect_model(model_id, catalog, model_dir)
        row["preset"] = preset
        row["selected"] = model_id in selected
        row["category"] = npu_model_category(preset)
        row["full_server_only"] = bool(preset.get("fullServerOnly"))
        rows.append(row)
    return rows


def available_models(cfg: dict[str, Any], catalog: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Tous les modèles dont les fichiers sont complets localement (inventaire)."""
    catalog = catalog or npu_catalog()
    model_dir = npu_model_dir(cfg)
    rows = []
    for preset in npu_presets(catalog):
        row = inspect_model(str(preset["id"]), catalog, model_dir)
        row["preset"] = preset
        if row.get("ready"):
            rows.append(row)
    return rows


def served_models(cfg: dict[str, Any], catalog: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Modèles réellement lançables : NPU activé, cochés, prêts, hors full-server."""
    catalog = catalog or npu_catalog()
    selection = npu_selection(cfg, catalog)
    if not selection["enabled"]:
        return []
    return [
        row
        for row in list_npu_models(cfg, catalog, selection=selection)
        if row.get("ready") and row.get("selected") and not row.get("full_server_only")
    ]


# ---------------------------------------------------------------------------
# Téléchargement explicite des fichiers NPU manquants (reprise + SHA-256)
# ---------------------------------------------------------------------------

_DOWNLOAD_CHUNK = 1024 * 1024
_DOWNLOAD_PERMANENT_HTTP = {400, 401, 403, 404, 410}


def _format_bytes(value: Any) -> str:
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return "?"
    for unit in ("o", "Kio", "Mio", "Gio", "Tio"):
        if abs(amount) < 1024.0 or unit == "Tio":
            return f"{amount:.1f} {unit}" if unit != "o" else f"{int(amount)} o"
        amount /= 1024.0
    return f"{amount:.1f} Tio"


def _sha256_file(path: Path, cancel: threading.Event | None = None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            if cancel is not None and cancel.is_set():
                raise NpuError("Téléchargement annulé.", status=499, code="npu_download_cancelled")
            chunk = handle.read(_DOWNLOAD_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return value if isinstance(value, dict) else None


def _write_json_dict(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex[:8])
    tmp.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)


def _receipt_path(target: Path) -> Path:
    return target.with_name(target.name + ".verified.json")


def _receipt_valid(target: Path, identity: str, size: int) -> bool:
    try:
        stat = target.stat()
    except OSError:
        return False
    if not target.is_file() or int(stat.st_size) != int(size):
        return False
    receipt = _read_json_dict(_receipt_path(target))
    if not isinstance(receipt, dict):
        return False
    if receipt.get("identity") != identity or int(receipt.get("size") or -1) != int(stat.st_size):
        return False
    try:
        mtime_ms = float(receipt.get("mtimeMs"))
    except (TypeError, ValueError):
        return False
    return abs(mtime_ms - stat.st_mtime * 1000.0) < 1.0


def _write_receipt(target: Path, identity: str) -> None:
    stat = target.stat()
    _write_json_dict(
        _receipt_path(target),
        {"identity": identity, "size": int(stat.st_size), "mtimeMs": stat.st_mtime * 1000.0},
    )


def _default_open_url(url: str, headers: dict[str, str], timeout: float) -> Any:
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout)


def _download_identity(url: str, size: int, sha256: str) -> str:
    return json.dumps({"url": url, "size": int(size), "sha256": sha256}, separators=(",", ":"), ensure_ascii=False)


class NpuDownloadTask:
    """Télécharge explicitement les fichiers NPU manquants (jamais automatique).

    - URL HuggingFace épinglée par révision : `https://huggingface.co/<repo>/resolve/<rev>/<name>`.
    - Cible : `model_dir/npu/.revisions/<owner>/<revision>/<name>` + reçu `.verified.json` ;
      dossiers de base `model_dir/npu/<owner>` et `blackriver-checkpoints/<name>` créés.
    - Reprise via `<name>.partial` + métadonnée `.partial.json` (identité URL/taille/sha256) ;
      vérification taille + SHA-256 avant publication atomique.
    - Annulation coopérative (`cancel_event`) : les octets partiels sont conservés pour reprise.
    """

    def __init__(
        self,
        cfg: dict[str, Any],
        catalog: dict[str, Any] | None = None,
        model_ids: list[str] | None = None,
        *,
        open_url: Callable[[str, dict[str, str], float], Any] | None = None,
        cancel_event: threading.Event | None = None,
        chunk_size: int = _DOWNLOAD_CHUNK,
        timeout: float = 60.0,
        max_attempts: int = 3,
    ) -> None:
        self.cfg = cfg
        self.catalog = catalog or npu_catalog()
        self.model_dir = npu_model_dir(cfg)
        self._open_url = open_url or _default_open_url
        self._cancel = cancel_event or threading.Event()
        self.chunk_size = max(1, int(chunk_size))
        self.timeout = float(timeout)
        self.max_attempts = max(1, int(max_attempts))
        presets = {str(p["id"]): p for p in npu_presets(self.catalog)}
        if model_ids is None:
            # Cible par défaut : modèles cochés dont les fichiers ne sont pas déjà complets.
            model_ids = [
                model
                for model in npu_selection(cfg, self.catalog)["models"]
                if not inspect_model(model, self.catalog, self.model_dir).get("ready")
            ]
        deduped: list[str] = []
        for value in model_ids:
            if not isinstance(value, str) or value not in presets:
                raise NpuError(f"Modèle NPU inconnu : {value!r}.", status=400, code="npu_unknown_model")
            if value not in deduped:
                deduped.append(value)
        self.model_ids = deduped
        self.plan = npu_file_plan(self.catalog, deduped) if deduped else []
        self._lock = threading.Lock()
        self._status: dict[str, Any] = {
            "running": True,
            "phase": "preparing",
            "detail": "Préparation du plan de téléchargement NPU…",
            "models": list(deduped),
            "files_total": 0,
            "files_done": 0,
            "bytes_total": 0,
            "bytes_done": 0,
            "percent": 0.0,
            "current_file": "",
            "current_model": "",
            "cancelled": False,
            "errors": [],
            "result": None,
        }

    # -- état ---------------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._status)

    def _set_status(self, **changes: Any) -> dict[str, Any]:
        with self._lock:
            self._status.update(changes)
            return copy.deepcopy(self._status)

    def cancel(self) -> None:
        self._cancel.set()
        with self._lock:
            if self._status.get("running"):
                self._status["detail"] = "Annulation demandée — fichiers partiels conservés…"

    # -- cibles -------------------------------------------------------------
    def _owner_target_dir(self, owner: str) -> Path:
        rows = self.catalog.get("manifest_entries") or {}
        row = rows.get(owner) or {}
        revision = str(row.get("storageRevision") or row.get("revision") or "")
        if not re.fullmatch(r"[a-f0-9]{40}", revision):
            raise NpuError(f"Révision NPU non épinglée pour {owner}.", code="npu_manifest_unpinned")
        return self.model_dir / "npu" / ".revisions" / owner / revision

    def _prepare_dirs(self) -> None:
        self.model_dir.mkdir(parents=True, exist_ok=True)
        for owner in sorted({str(f["id"]) for f in self.plan}):
            self._owner_target_dir(owner).mkdir(parents=True, exist_ok=True)
            (self.model_dir / "npu" / owner).mkdir(parents=True, exist_ok=True)
        added = self.catalog.get("added_checkpoint") or {}
        for model in self.model_ids:
            entry = added.get(model)
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name") or "")
            if re.fullmatch(r"[A-Za-z0-9._-]+", name):
                (self.model_dir / "blackriver-checkpoints" / name).mkdir(parents=True, exist_ok=True)

    def _build_jobs(self) -> list[dict[str, Any]]:
        jobs: list[dict[str, Any]] = []
        for file in self.plan:
            owner = str(file["id"])
            name = str(file["name"])
            size = int(file.get("size") or 0)
            sha256 = str(file.get("sha256") or "")
            target = self._owner_target_dir(owner) / name
            url = (
                f"https://huggingface.co/{urllib.parse.quote(str(file['repo']), safe='/')}"
                f"/resolve/{file['revision']}/{urllib.parse.quote(name, safe='/')}"
            )
            identity = _download_identity(url, size, sha256)
            jobs.append(
                {
                    "owner": owner,
                    "name": name,
                    "size": size,
                    "sha256": sha256,
                    "repo": file["repo"],
                    "revision": file["revision"],
                    "target": target,
                    "url": url,
                    "identity": identity,
                    "quick_skip": _receipt_valid(target, identity, size),
                }
            )
        return jobs

    def _report(self, progress: Callable[[dict[str, Any]], None] | None, **changes: Any) -> dict[str, Any]:
        state = self._set_status(**changes)
        if progress is not None:
            try:
                progress(copy.deepcopy(state))
            except Exception:
                LOG.exception("callback de progression NPU en échec")
        return state

    # -- transfert ----------------------------------------------------------
    def _stream(
        self,
        job: dict[str, Any],
        partial: Path,
        completed: int,
        total: int,
        progress: Callable[[dict[str, Any]], None] | None,
    ) -> None:
        owner = job["owner"]
        name = job["name"]
        size = job["size"]
        existing = partial.stat().st_size if partial.exists() else 0
        if size and existing > size:
            raise NpuError(
                f"Fichier partiel {owner}/{name} plus grand que prévu ({existing} > {size}) ; fichier conservé.",
                status=409,
                code="npu_partial_conflict",
            )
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
            current_model=owner,
            current_file=name,
            detail=(
                f"{owner}/{name} — reprise à {_format_bytes(existing)}"
                if existing > 0
                else f"{owner}/{name} — téléchargement…"
            ),
        )
        response = self._open_url(job["url"], headers, self.timeout)
        try:
            status = getattr(response, "status", None)
            if status is None:
                getcode = getattr(response, "getcode", None)
                status = getcode() if callable(getcode) else 200
            if status == 416 and size and existing == size:
                return
            if status == 416:
                raise NpuError(
                    f"Plage HTTP invalide (416) pour {owner}/{name} ; fichier partiel conservé.",
                    status=409,
                    code="npu_download_http_error",
                )
            if status not in (200, 206):
                error = NpuError(
                    f"Réponse HTTP {status} pour {owner}/{name}.",
                    status=502,
                    code="npu_download_http_error",
                )
                error.http_status = int(status)  # type: ignore[attr-defined]
                raise error
            if status == 206:
                offset = existing
                mode = "ab"
            else:
                offset = 0
                mode = "wb"
                existing = 0
            received = offset
            partial.parent.mkdir(parents=True, exist_ok=True)
            with partial.open(mode) as output:
                while True:
                    if self._cancel.is_set():
                        output.flush()
                        raise NpuError("Téléchargement annulé.", status=499, code="npu_download_cancelled")
                    chunk = response.read(self.chunk_size)
                    if not chunk:
                        break
                    output.write(chunk)
                    output.flush()
                    received += len(chunk)
                    if received > size and size > 0:
                        raise NpuError(
                            f"Le serveur a envoyé plus d'octets que prévu pour {owner}/{name}.",
                            status=502,
                            code="npu_download_incomplete",
                        )
                    done = completed + received
                    percent = (100.0 * done / total) if total > 0 else 0.0
                    self._report(
                        progress,
                        phase="downloading",
                        current_model=owner,
                        current_file=name,
                        bytes_done=min(done, total) if total > 0 else done,
                        percent=round(min(100.0, max(0.0, percent)), 1),
                        detail=f"{owner}/{name} — {_format_bytes(received)} / {_format_bytes(size)}",
                    )
        finally:
            close = getattr(response, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    def _download_job(
        self,
        job: dict[str, Any],
        completed: int,
        total: int,
        progress: Callable[[dict[str, Any]], None] | None,
    ) -> None:
        owner = job["owner"]
        name = job["name"]
        target: Path = job["target"]
        partial = target.with_name(target.name + ".partial")
        meta = target.with_name(target.name + ".partial.json")
        if partial.exists():
            try:
                previous_meta = meta.read_text(encoding="utf-8").strip()
            except OSError:
                previous_meta = ""
            if previous_meta != job["identity"]:
                raise NpuError(
                    f"Le fichier partiel {owner}/{name} appartient à une autre révision ; il est conservé.",
                    status=409,
                    code="npu_partial_conflict",
                )
        else:
            meta.parent.mkdir(parents=True, exist_ok=True)
            meta.write_text(job["identity"], encoding="utf-8")
        last_error: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            if self._cancel.is_set():
                raise NpuError("Téléchargement annulé.", status=499, code="npu_download_cancelled")
            try:
                self._stream(job, partial, completed, total, progress)
                last_error = None
                break
            except urllib.error.HTTPError as error:
                try:
                    error.close()
                except Exception:
                    pass
                http_error = NpuError(
                    f"Réponse HTTP {error.code} pour {owner}/{name}.",
                    status=502,
                    code="npu_download_http_error",
                )
                http_error.http_status = int(error.code)  # type: ignore[attr-defined]
                last_error = http_error
                if int(error.code) in _DOWNLOAD_PERMANENT_HTTP:
                    break
            except NpuError as error:
                if error.code == "npu_download_cancelled":
                    raise
                last_error = error
                if getattr(error, "http_status", 0) in _DOWNLOAD_PERMANENT_HTTP:
                    break
            except Exception as error:
                last_error = error
            if attempt < self.max_attempts:
                time.sleep(min(0.2 * attempt, 0.5))
        if last_error is not None:
            if isinstance(last_error, NpuError) and last_error.code not in ("npu_download_http_error", "npu_download_failed"):
                raise last_error
            raise NpuError(
                f"Téléchargement de {owner}/{name} impossible après {self.max_attempts} tentative(s) : "
                f"{getattr(last_error, 'message', str(last_error))}",
                status=502,
                code="npu_download_failed",
            )
        actual_size = partial.stat().st_size if partial.exists() else -1
        if job["size"] and actual_size != job["size"]:
            raise NpuError(
                f"Téléchargement incomplet pour {owner}/{name} ({actual_size} / {job['size']} octets) ; partiel conservé.",
                status=502,
                code="npu_download_incomplete",
            )
        self._report(
            progress,
            phase="verifying",
            current_model=owner,
            current_file=name,
            detail=f"Vérification SHA-256 de {owner}/{name}…",
        )
        if job["sha256"] and _sha256_file(partial, self._cancel) != job["sha256"]:
            raise NpuError(
                f"SHA-256 incorrect pour {owner}/{name} ; le fichier partiel est conservé pour inspection.",
                status=502,
                code="npu_checksum_mismatch",
            )
        os.replace(partial, target)
        _write_receipt(target, job["identity"])
        try:
            meta.unlink()
        except OSError:
            pass

    def _verify_existing(
        self,
        job: dict[str, Any],
        progress: Callable[[dict[str, Any]], None] | None,
    ) -> None:
        owner = job["owner"]
        name = job["name"]
        target: Path = job["target"]
        stat = target.stat()
        if job["size"] and int(stat.st_size) != job["size"]:
            raise NpuError(
                f"Taille inattendue pour {owner}/{name} ({stat.st_size} au lieu de {job['size']}) ; fichier conservé.",
                status=409,
                code="npu_file_conflict",
            )
        self._report(
            progress,
            phase="verifying",
            current_model=owner,
            current_file=name,
            detail=f"Vérification de {owner}/{name}…",
        )
        if job["sha256"] and _sha256_file(target, self._cancel) != job["sha256"]:
            raise NpuError(
                f"SHA-256 incorrect pour le fichier existant {owner}/{name} ; fichier conservé.",
                status=409,
                code="npu_checksum_mismatch",
            )
        _write_receipt(target, job["identity"])

    # -- exécution ----------------------------------------------------------
    def run(self, progress: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
        completed = 0
        downloaded_files = 0
        files_done = 0
        errors: list[str] = []
        error_code = ""
        cancelled = False
        total = 0
        work_jobs: list[dict[str, Any]] = []
        quick_reused = 0
        try:
            self._prepare_dirs()
            jobs = self._build_jobs()
            work_jobs = [job for job in jobs if not job["quick_skip"]]
            quick_reused = len(jobs) - len(work_jobs)
            total = sum(int(job["size"]) for job in work_jobs)
            self._report(
                progress,
                phase="preparing",
                files_total=len(work_jobs),
                files_done=0,
                bytes_total=total,
                bytes_done=0,
                percent=0.0,
                detail=(
                    f"{len(work_jobs)} fichier(s) à télécharger/vérifier"
                    f" ({_format_bytes(total)}), {quick_reused} déjà vérifié(s)."
                    if work_jobs
                    else "Aucun fichier manquant : rien à télécharger (fichiers déjà vérifiés sur disque)."
                ),
            )
            for job in work_jobs:
                if self._cancel.is_set():
                    cancelled = True
                    break
                target: Path = job["target"]
                if target.exists():
                    self._verify_existing(job, progress)
                    files_done += 1
                    completed += int(job["size"])
                else:
                    self._download_job(job, completed, total, progress)
                    downloaded_files += 1
                    files_done += 1
                    completed += int(job["size"])
                self._report(
                    progress,
                    files_done=files_done,
                    bytes_done=min(completed, total) if total > 0 else completed,
                    percent=round(min(100.0, 100.0 * completed / total), 1) if total > 0 else 100.0,
                    detail=(
                        f"{files_done}/{len(work_jobs)} fichier(s) vérifié(s)"
                        f" — {_format_bytes(completed)} / {_format_bytes(total)}"
                    ),
                )
        except NpuError as error:
            if error.code == "npu_download_cancelled":
                cancelled = True
            else:
                error_code = error.code
                errors.append(error.message)
        except Exception as error:
            error_code = "npu_download_failed"
            errors.append(str(error))
        if self._cancel.is_set() and not errors and files_done < len(work_jobs):
            cancelled = True
        ready_ids: list[str] = []
        try:
            for model in self.model_ids:
                if inspect_model(model, self.catalog, self.model_dir).get("ready"):
                    ready_ids.append(model)
        except Exception:
            pass
        result: dict[str, Any] = {
            "ok": bool(not cancelled and not errors),
            "cancelled": cancelled,
            "error_code": error_code,
            "errors": list(errors),
            "models": list(self.model_ids),
            "models_ready": ready_ids,
            "files_total": len(work_jobs),
            "files_done": files_done,
            "files_downloaded": downloaded_files,
            "files_reused": quick_reused + max(0, files_done - downloaded_files),
            "bytes_total": total,
            "bytes_done": completed,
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
                f"Téléchargement terminé : {downloaded_files} fichier(s) téléchargé(s), "
                f"{result['files_reused']} déjà présent(s) — {len(ready_ids)}/{len(self.model_ids)} modèle(s) prêt(s)."
                if self.model_ids
                else "Aucun modèle sélectionné : rien à télécharger."
            )
        self._report(
            progress,
            running=False,
            phase=phase,
            detail=detail,
            cancelled=cancelled,
            errors=list(errors),
            files_total=len(work_jobs),
            files_done=files_done,
            bytes_total=total,
            bytes_done=min(completed, total) if total > 0 else completed,
            percent=100.0 if phase == "done" else self.snapshot().get("percent", 0.0),
            current_file="",
            current_model="",
            result=result,
        )
        return result


def download_npu_models(
    cfg: dict[str, Any],
    catalog: dict[str, Any] | None = None,
    model_ids: list[str] | None = None,
    *,
    open_url: Callable[[str, dict[str, str], float], Any] | None = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
    cancel: threading.Event | None = None,
    chunk_size: int = _DOWNLOAD_CHUNK,
    max_attempts: int = 3,
) -> dict[str, Any]:
    """Raccourci explicite : télécharge/vérifie les fichiers des modèles donnés."""
    task = NpuDownloadTask(
        cfg,
        catalog,
        model_ids,
        open_url=open_url,
        cancel_event=cancel,
        chunk_size=chunk_size,
        max_attempts=max_attempts,
    )
    return task.run(progress=progress)


# ---------------------------------------------------------------------------
# Contrat TTS (port de halogen-tts-contract.mjs)
# ---------------------------------------------------------------------------

def is_tts_model(model: str, catalog: dict[str, Any]) -> bool:
    preset = npu_preset(model, catalog)
    if not preset:
        return False
    return preset.get("task") == "tts" or bool(preset.get("audio"))


def is_lfm_speech(model: str, catalog: dict[str, Any]) -> bool:
    preset = npu_preset(model, catalog) or {}
    # Les presets ajoutés LFM3 audio/omni portent `audio: true` sans être task=tts.
    return bool(preset.get("audio")) and preset.get("task") != "tts"


def tts_voices(model: str, catalog: dict[str, Any]) -> tuple[str, ...]:
    return ("female", "male") if is_lfm_speech(model, catalog) else TTS_VOICES


def halogen_tts_body(payload: dict[str, Any], catalog: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise NpuError("Objet JSON attendu pour la synthèse vocale.", status=400, code="npu_invalid_request")
    model = payload.get("model")
    if not isinstance(model, str) or not is_tts_model(model, catalog):
        raise NpuError("Choisissez un modèle de parole NPU Halogen pris en charge.", status=400, code="npu_invalid_model")
    text = payload.get("input")
    if not isinstance(text, str) or not text.strip() or len(text) > 4096:
        raise NpuError("La synthèse NPU attend 1 à 4096 caractères ; découpez les textes plus longs.", status=400, code="npu_invalid_request")
    voices = tts_voices(model, catalog)
    if payload.get("voice") not in voices:
        raise NpuError(
            "Choisissez une voix Halogen prédéfinie prise en charge (" + ", ".join(voices) + ").",
            status=400,
            code="npu_invalid_voice",
        )
    if payload.get("reference_audio") or payload.get("reference_text") or payload.get("voice_clone_mode"):
        raise NpuError("Le NPU Halogen prend actuellement en charge les voix prédéfinies uniquement.", status=400, code="npu_invalid_request")
    if payload.get("speed") is not None and payload.get("speed") != 1:
        raise NpuError("La vitesse de génération NPU est fixée à 1.", status=400, code="npu_invalid_request")
    response_format = payload.get("response_format") or "wav"
    if response_format not in ("pcm", "wav"):
        raise NpuError("La synthèse NPU accepte PCM ou WAV uniquement.", status=400, code="npu_invalid_request")
    if payload.get("stream") and response_format != "pcm":
        raise NpuError("Le streaming de synthèse NPU exige le format PCM.", status=400, code="npu_invalid_request")
    if payload.get("stream") is not None and not isinstance(payload.get("stream"), bool):
        raise NpuError("stream doit être un booléen.", status=400, code="npu_invalid_request")
    language = payload.get("language")
    if is_lfm_speech(model, catalog):
        if language is not None and language not in LFM_TTS_LANGUAGES:
            raise NpuError("Langue de synthèse LFM non prise en charge.", status=400, code="npu_invalid_request")
        if language == "auto":
            language = None
    elif language is not None and language not in TTS_LANGUAGES:
        raise NpuError("Langue de synthèse NPU non prise en charge.", status=400, code="npu_invalid_request")
    seed = payload.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or abs(seed) > 9007199254740991):
        raise NpuError("La graine de synthèse doit être un entier.", status=400, code="npu_invalid_request")
    instructions = payload.get("instructions")
    if instructions is not None and (not isinstance(instructions, str) or len(instructions) > 2000):
        raise NpuError("Le style de parole doit être un texte de 2000 caractères maximum.", status=400, code="npu_invalid_request")
    if instructions and model != "qwen3-tts-1.7b-customvoice":
        raise NpuError("Les instructions de style exigent Qwen3-TTS 1.7B.", status=400, code="npu_invalid_request")
    normalized: dict[str, Any] = {
        "model": model,
        "input": text,
        "voice": payload["voice"],
        "language": language,
        "response_format": response_format,
        "stream": payload.get("stream"),
        "instructions": instructions,
        "seed": seed,
    }
    return {key: value for key, value in normalized.items() if value is not None}


# ---------------------------------------------------------------------------
# Multipart minimal (lecture/remplacement du champ model)
# ---------------------------------------------------------------------------

def _boundary(content_type: str) -> bytes:
    match = re.search(r'boundary=(?:"([^"]+)"|([^;]+))', content_type or "")
    if not match:
        raise NpuError("Content-Type multipart sans boundary.", status=400, code="npu_invalid_multipart")
    return (match.group(1) or match.group(2)).strip().encode("latin-1")


def multipart_model(body: bytes, content_type: str) -> str | None:
    boundary = b"--" + _boundary(content_type)
    for part in body.split(boundary):
        if not part or part.startswith(b"--"):
            continue
        if b"\r\n\r\n" in part:
            head, rest = part.split(b"\r\n\r\n", 1)
        elif b"\n\n" in part:
            head, rest = part.split(b"\n\n", 1)
        else:
            continue
        if re.search(rb'name="model"|name=model', head):
            value = rest.rstrip(b"\r\n").decode("utf-8", "replace")
            return value
    return None


def multipart_rewrite_model(body: bytes, content_type: str, new_model: str) -> bytes:
    boundary_token = _boundary(content_type)
    marker = b"--" + boundary_token
    parts = body.split(marker)
    replaced = False
    out: list[bytes] = []
    for part in parts:
        if not part or part.startswith(b"--"):
            out.append(part)
            continue
        if b"\r\n\r\n" in part:
            head, rest = part.split(b"\r\n\r\n", 1)
            sep = b"\r\n\r\n"
        elif b"\n\n" in part:
            head, rest = part.split(b"\n\n", 1)
            sep = b"\n\n"
        else:
            out.append(part)
            continue
        if not replaced and re.search(rb'name="model"|name=model', head):
            trailing = b"\r\n" if rest.endswith(b"\r\n") else b""
            out.append(head + sep + new_model.encode("utf-8") + trailing)
            replaced = True
        else:
            out.append(part)
    if not replaced:
        # Insérer un champ model avant le marqueur de clôture.
        payload = (
            b"\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n"
            + new_model.encode("utf-8")
            + b"\r\n"
            + marker
            + b"--"
        )
        if out and out[-1] == b"--":
            out[-1] = payload
        else:
            out.append(payload)
    return marker.join(out)


# ---------------------------------------------------------------------------
# Hôte, image et validation du worker
# ---------------------------------------------------------------------------

def _find_xrt_mounts() -> tuple[list[str], list[str]]:
    mounts: list[str] = []
    missing: list[str] = []
    for name in ("libxrt_coreutil.so.2", "libxrt_core.so.2", "libxrt_driver_xdna.so.2"):
        found = False
        for folder in ("/opt/xilinx/xrt/lib", "/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib"):
            candidate = Path(folder) / name
            if candidate.exists():
                real = candidate.resolve()
                mounts.append(f"{real}:/opt/xilinx/xrt/lib/{name}:ro")
                if folder != "/opt/xilinx/xrt/lib":
                    mounts.append(f"{real}:{folder}/{name}:ro")
                found = True
                break
        if not found:
            missing.append(name)
    return mounts, missing


def verify_image(image: str) -> dict[str, Any]:
    inspect = core.run_cmd(["podman", "image", "inspect", image, "--format", "{{.Id}}"], timeout=12)
    if inspect["code"] != 0:
        return {
            "image": image,
            "available": False,
            "image_id": "",
            "adapter": False,
            "error": core._tail(inspect.get("stderr") or inspect.get("stdout") or "image absente", 400),
        }
    image_id = (inspect.get("stdout") or "").strip()
    cache_key = (image, image_id)
    cached = _IMAGE_CACHE.get(cache_key)
    if cached is not None:
        return dict(cached)
    probe = core.run_cmd(
        [
            "podman", "run", "--rm", "--pull=never", "--network", "none",
            "--entrypoint", "/bin/sh", image, "-c",
            "grep -qF 'start_npu_alone' /usr/local/bin/entrypoint.sh && "
            "grep -qF '[ \"${_hg_npu_alone:-0}\" = 1 ]' /usr/local/bin/entrypoint.sh",
        ],
        timeout=35,
    )
    out = {
        "image": image,
        "available": True,
        "image_id": image_id,
        "adapter": probe["code"] == 0,
        "error": "" if probe["code"] == 0 else core._tail(probe.get("stderr") or probe.get("stdout") or "adaptateur NPU absent", 500),
    }
    _IMAGE_CACHE[cache_key] = dict(out)
    return out


def host_status(cfg: dict[str, Any], catalog: dict[str, Any] | None = None) -> dict[str, Any]:
    catalog = catalog or npu_catalog()
    image = npu_image(cfg, catalog)
    device_path = "/dev/accel/accel0"
    device_exists = Path(device_path).exists()
    device_ready = device_exists and os.access(device_path, os.R_OK | os.W_OK)
    image_info = verify_image(image)
    image_ready = bool(image_info.get("available"))
    adapter_ready = bool(image_info.get("adapter"))
    xrt_source = "image" if image_has_xrt(image) else "host"
    xrt_mounts: list[str] = []
    missing_xrt: list[str] = []
    if xrt_source == "host":
        xrt_mounts, missing_xrt = _find_xrt_mounts()
    mem = core.host_memory()
    hard_memlock = mem.get("hard_memlock_bytes")
    memlock_ready = True if hard_memlock in (None, "unlimited") else False
    issues: list[str] = []
    if not device_ready:
        issues.append(f"Périphérique NPU {device_path} absent ou inaccessible en lecture/écriture.")
    if not image_ready:
        issues.append(f"Image Halogen locale absente ({image}) : {image_info.get('error') or 'podman image inspect a échoué'}")
    elif not adapter_ready:
        issues.append("Cette image Halogen ne prend pas en charge l'adaptateur NPU-only vérifié (start_npu_alone).")
    if missing_xrt:
        issues.append("Bibliothèques XRT hôte manquantes : " + ", ".join(missing_xrt))
    if not memlock_ready:
        issues.append(f"Limite memlock dure insuffisante ({hard_memlock}) : déblocage NPU impossible.")
    return {
        "device_path": device_path,
        "device_exists": device_exists,
        "device_ready": device_ready,
        "image": image,
        "image_id": image_info.get("image_id", ""),
        "image_available": image_ready,
        "adapter_ready": adapter_ready,
        "image_error": image_info.get("error") or "",
        "xrt_source": xrt_source,
        "xrt_mounts": xrt_mounts,
        "memlock_raw": hard_memlock,
        "memlock_ready": memlock_ready,
        "issues": issues,
        "ready": bool(device_ready and image_ready and adapter_ready and not missing_xrt and memlock_ready),
    }


def _launch_spec(catalog: dict[str, Any], model: str) -> dict[str, Any]:
    added = (catalog.get("added_checkpoint") or {}).get(model)
    if added:
        entries = catalog.get("manifest_entries") or {}
        checkpoint_owner = (entries.get(model) or {}).get("checkpoint")
        if not isinstance(checkpoint_owner, str) or not checkpoint_owner:
            raise NpuError(f"checkpoint source absent pour {model}", status=503, code="npu_manifest_missing")
        return {
            "checkpoint": True,
            "checkpoint_owner": checkpoint_owner,
            "checkpoint_name": str(added["name"]),
            "served_model": str(added["servedModel"]),
            "launch_model": str(added["launchModel"]),
        }
    return {
        "checkpoint": False,
        "checkpoint_owner": None,
        "checkpoint_name": None,
        "served_model": model,
        "launch_model": model,
    }


def npu_worker_args(
    *,
    container_name: str,
    image: str,
    model_dir: Path,
    model: str,
    mounts: list[tuple[str, Path]],
    xrt_mounts: list[str],
    launch: dict[str, Any],
    token: str,
) -> list[str]:
    args = [
        "run", "-d", "--name", container_name, "--pull=never",
        "-p", "127.0.0.1::8731",
        "--device", "/dev/accel/accel0",
        "--ipc=host", "--ulimit", "memlock=-1:-1",
        "--security-opt", "seccomp=unconfined",
        "--group-add", "keep-groups",
        "--label", f"{core.LAUNCHER_LABEL_KEY}={core.LAUNCHER_LABEL_VALUE}",
        "--label", f"{OWNER_LABEL}={token}",
        "--label", f"{MODEL_LABEL}={model}",
    ]
    for mount in xrt_mounts:
        args.extend(["-v", mount])
    args.extend(["-v", f"{model_dir}:/models:ro"])
    for owner, directory in mounts:
        args.extend(["-v", f"{directory}:/models/npu/{owner}:ro"])
    if launch.get("checkpoint"):
        name = launch["checkpoint_name"]
        checkpoint_owner = launch["checkpoint_owner"]
        checkpoint_dir = next((d for o, d in mounts if o == checkpoint_owner), None)
        if checkpoint_dir is None:
            raise NpuError(f"dossier checkpoint introuvable pour {model}", status=503, code="npu_model_not_prepared")
        args.extend(["-v", f"{checkpoint_dir}:/models/blackriver-checkpoints/{name}:rw"])
    args.extend([
        "-e", "_hg_npu_alone=1",
        "-e", f"HALOGEN_NPU_MODELS={launch['launch_model']}",
        image,
    ])
    return args


# ---------------------------------------------------------------------------
# Gestionnaire / pool
# ---------------------------------------------------------------------------

class NpuManager:
    """Pool NPU à conteneur éphémère, un seul modèle actif à la fois."""

    def __init__(
        self,
        cfg: dict[str, Any] | None = None,
        *,
        catalog: dict[str, Any] | None = None,
        host_status_fn: Callable[..., dict[str, Any]] | None = None,
        http_get_json: Callable[..., Any] | None = None,
        reload_config: bool = False,
    ) -> None:
        self.cfg = cfg if cfg is not None else core.load_config()
        self.catalog = catalog or npu_catalog()
        self._host_status = host_status_fn or host_status
        self._http_get_json = http_get_json or core._http_json
        self._reload_config = bool(reload_config)
        self.model_dir = npu_model_dir(self.cfg)
        npu_cfg = self.cfg.get("npu") or {}
        self.container_name = str(npu_cfg.get("container_name") or "blackriver-launcher-npu-worker")
        self.image = npu_image(self.cfg, self.catalog)
        self.enabled = bool(npu_cfg.get("enabled", True))
        # 0/None/négatif/non fini => illimité (un démarrage ou une requête NPU
        # longue ne doit jamais être coupé par un délai arbitraire).
        self.startup_timeout = core.timeout_or_none(npu_cfg.get("startup_timeout_s"))
        self.request_timeout = core.timeout_or_none(npu_cfg.get("request_timeout_s"))
        self.keep_warm_ttl = float(npu_cfg.get("keep_warm_ttl_s") or 0)
        self.keep_warm: set[str] = set()
        self._sync_selection()
        self._lock = threading.Lock()
        self._closing = False
        self.phase = "idle"
        self.error = ""
        self.active: dict[str, Any] | None = None
        self._worker_record: dict[str, Any] | None = None
        self.last_used = 0.0
        self.stats = {"requests_total": 0, "worker_starts": 0, "worker_stops": 0, "errors": 0}
        self._conflict = ""

    # -- état ---------------------------------------------------------------
    def _npu_cfg(self) -> dict[str, Any]:
        return self.cfg.get("npu") or {}

    def _reload_from_disk(self) -> None:
        if not self._reload_config:
            return
        try:
            fresh = core.load_config()
        except Exception:
            LOG.exception("rechargement de la configuration NPU impossible")
            return
        fresh_npu = fresh.get("npu")
        if not isinstance(fresh_npu, dict):
            return
        current = self.cfg.setdefault("npu", {})
        for key in (
            "enabled", "models", "choices", "keep_warm",
            "startup_timeout_s", "request_timeout_s",
        ):
            if key in fresh_npu:
                current[key] = copy.deepcopy(fresh_npu[key])
            elif key in ("enabled", "models", "choices", "keep_warm"):
                current.pop(key, None)
        self.startup_timeout = core.timeout_or_none(current.get("startup_timeout_s"))
        self.request_timeout = core.timeout_or_none(current.get("request_timeout_s"))

    def _sync_selection(self) -> dict[str, Any]:
        self._reload_from_disk()
        selection = npu_selection(self.cfg, self.catalog)
        self.enabled = bool(selection.get("enabled"))
        self.keep_warm = {
            str(model)
            for model in selection.get("keep_warm") or []
            if model in selection.get("models", [])
        }
        return selection

    def selection(self) -> dict[str, Any]:
        return self._sync_selection()

    def snapshot(self) -> dict[str, Any]:
        self._sync_selection()
        active = dict(self.active) if self.active else None
        if active:
            active.pop("container_id", None)
        return {
            "ok": self.phase not in ("error",),
            "mode": "on-demand",
            "enabled": self.enabled,
            "phase": self.phase,
            "error": self.error,
            "active_model": active.get("model") if active else None,
            "active": active,
            "keep_warm": sorted(self.keep_warm),
            "keep_warm_ttl_s": self.keep_warm_ttl,
            "idle_for_s": round(time.monotonic() - self.last_used, 1) if self.active and self.last_used else None,
            "stats": dict(self.stats),
        }

    def _write_record(self, record: dict[str, Any] | None) -> None:
        try:
            if record is None:
                core.remove_state("npu-worker.json")
            else:
                core.write_state("npu-worker.json", record)
        except Exception:
            LOG.exception("écriture de l'état worker NPU impossible")

    def _set_phase(self, phase: str, error: str = "") -> None:
        self.phase = phase
        self.error = error

    # -- possession ---------------------------------------------------------
    def _verified_container(self, info: dict[str, Any] | None, record: dict[str, Any]) -> bool:
        if not info:
            return False
        config = info.get("Config") or {}
        labels = config.get("Labels") or {}
        state = info.get("State") or {}
        if not (info.get("Id") or state.get("Running") is not None):
            pass
        container_id = str(info.get("Id") or "")
        name = str(info.get("Name") or "").lstrip("/")
        return bool(
            container_id
            and container_id == record.get("container_id")
            and name == self.container_name
            and labels.get(core.LAUNCHER_LABEL_KEY) == core.LAUNCHER_LABEL_VALUE
            and labels.get(OWNER_LABEL) == record.get("token")
            and labels.get(MODEL_LABEL) == record.get("model")
        )

    def _inspect(self, target: str) -> dict[str, Any] | None:
        try:
            return core.podman_inspect(target)
        except core.LauncherError:
            return None

    def _stop_record_locked(self, *, raise_on_conflict: bool = True) -> bool:
        record = self._worker_record
        if record is None:
            record = core.read_state("npu-worker.json")
        stopped_ok = True
        if record:
            info = self._inspect(str(record.get("container_id") or ""))
            if info is not None:
                if not self._verified_container(info, record):
                    message = "Le conteneur worker NPU enregistré ne correspond plus (ID/labels) ; aucun signal envoyé."
                    if raise_on_conflict:
                        raise NpuError(message, status=409, code="npu_identity_conflict")
                    LOG.error(message)
                    stopped_ok = False
                else:
                    container_id = str(record["container_id"])
                    state = info.get("State") or {}
                    if state.get("Running"):
                        result = core.run_cmd(["podman", "stop", "--time", "10", container_id], timeout=30)
                        if result["code"] != 0:
                            LOG.warning("arrêt worker NPU : %s", core._tail(result.get("stderr") or result.get("stdout") or "", 400))
                    result = core.run_cmd(["podman", "rm", "-f", container_id], timeout=30)
                    if result["code"] != 0:
                        LOG.warning("suppression worker NPU : %s", core._tail(result.get("stderr") or result.get("stdout") or "", 400))
                        stopped_ok = False
                    else:
                        self.stats["worker_stops"] += 1
        if stopped_ok:
            self._worker_record = None
            self.active = None
            self._write_record(None)
            if self.phase not in ("error",):
                self._set_phase("idle")
        else:
            self._set_phase("error", "arrêt du worker NPU impossible à confirmer")
        return stopped_ok

    def reconcile_startup(self) -> None:
        """Nettoie un éventuel worker possédé laissé par un daemon interrompu."""
        with self._lock:
            record = core.read_state("npu-worker.json")
            if record:
                info = self._inspect(str(record.get("container_id") or ""))
                if info is not None and not self._verified_container(info, record):
                    self._conflict = (
                        "Un conteneur non possédé ou modifié occupe l'identité du worker NPU enregistré ; "
                        "il est laissé intact."
                    )
                    self._set_phase("error", self._conflict)
                else:
                    self._worker_record = record
                    self._stop_record_locked(raise_on_conflict=False)
            self._worker_record = None
            self.active = None
            self.last_used = 0.0
            if self.phase != "error":
                self._set_phase("idle")

    def interrupt_active(self) -> dict[str, Any]:
        """Arrête uniquement le worker possédé (outil/CLI de libération)."""
        with self._lock:
            was_active = bool(self.active)
            model = self.active.get("model") if self.active else None
            self._stop_record_locked()
            return {"stopped": was_active, "model": model, "phase": self.phase}

    def close(self) -> None:
        with self._lock:
            self._closing = True
            try:
                self._stop_record_locked(raise_on_conflict=False)
            except Exception:
                LOG.exception("arrêt du worker NPU")
            finally:
                self._worker_record = None
                self.active = None
                self._set_phase("idle")

    # -- démarrage worker ---------------------------------------------------
    def _check_name_available_locked(self) -> None:
        existing = self._inspect(self.container_name)
        if existing is not None:
            raise NpuError(
                f"Le nom de conteneur {self.container_name} est déjà occupé par un conteneur non possédé ; "
                "inspection manuelle requise (aucune action entreprise).",
                status=409,
                code="npu_worker_conflict",
            )

    def _start_worker_locked(self, model: str) -> dict[str, Any]:
        if not self.enabled:
            raise NpuError("Le service NPU est désactivé dans la configuration.", status=503, code="npu_disabled")
        preset = npu_preset(model, self.catalog)
        if preset is None:
            raise NpuError(f"Modèle NPU inconnu : {model}", status=404, code="npu_model_not_found")
        self._set_phase("loading")
        info = inspect_model(model, self.catalog, self.model_dir)
        if not info.get("ready"):
            missing = info.get("missing") or []
            detail = ", ".join(missing[:6]) + (" …" if len(missing) > 6 else "")
            raise NpuError(
                f"Fichiers NPU manquants ou incomplets pour {model} : {detail}. "
                "Aucun téléchargement automatique ; préparez explicitement les fichiers.",
                status=503,
                code="npu_model_not_prepared",
            )
        host = self._host_status(self.cfg, self.catalog)
        if not host.get("ready"):
            raise NpuError(
                "Hôte NPU non prêt : " + " ; ".join(host.get("issues") or ["raison inconnue"]),
                status=503,
                code="npu_host_unavailable",
            )
        launch = _launch_spec(self.catalog, model)
        mounts = [(owner, Path(path)) for owner, path in (info.get("owners") or {}).items()]
        mounts.sort(key=lambda item: item[0])
        if launch.get("checkpoint"):
            try:
                (self.model_dir / "blackriver-checkpoints" / str(launch["checkpoint_name"])).mkdir(parents=True, exist_ok=True)
            except OSError as error:
                raise NpuError(f"Impossible de préparer le point de montage checkpoint : {error}", status=503, code="npu_mount_error") from error
        token = uuid.uuid4().hex
        args = npu_worker_args(
            container_name=self.container_name,
            image=self.image,
            model_dir=self.model_dir,
            model=model,
            mounts=mounts,
            xrt_mounts=list(host.get("xrt_mounts") or []),
            launch=launch,
            token=token,
        )
        self._check_name_available_locked()
        result = core.run_cmd(["podman", *args], timeout=None)
        if result["code"] != 0:
            message = core._tail((result.get("stderr") or "") + "\n" + (result.get("stdout") or ""), 1200)
            raise NpuError(f"podman run du worker NPU a échoué : {message}", status=503, code="npu_worker_start_failed")
        container_id = (result.get("stdout") or "").strip().splitlines()[-1].strip() if (result.get("stdout") or "").strip() else ""
        if not container_id:
            raise NpuError("podman n'a pas renvoyé l'identifiant du worker NPU.", status=503, code="npu_worker_start_failed")
        inspected = self._inspect(container_id)
        if not inspected:
            raise NpuError("Identité du worker NPU introuvable après création.", status=503, code="npu_worker_start_failed")
        full_id = str(inspected.get("Id") or "")
        summary = core._inspect_summary(inspected)
        labels = summary.get("labels") or {}
        if (
            not full_id
            or not (full_id.startswith(container_id[:12]) or container_id.startswith(full_id[:12]))
            or labels.get(core.LAUNCHER_LABEL_KEY) != core.LAUNCHER_LABEL_VALUE
            or labels.get(OWNER_LABEL) != token
            or labels.get(MODEL_LABEL) != model
        ):
            self._set_phase("error", "labels de possession du worker NPU absents ou modifiés")
            raise NpuError("Le worker NPU créé ne porte pas les labels de possession attendus ; il ne sera pas adopté.", status=503, code="npu_worker_identity")
        record = {
            "engine": "podman",
            "container_name": self.container_name,
            "container_id": full_id,
            "token": token,
            "model": model,
            "label": preset.get("label", model),
            "image": self.image,
            "launch_model": launch["launch_model"],
            "served_model": launch["served_model"],
            "model_dir": str(self.model_dir),
            "mounts": [f"{path}:/models/npu/{owner}:ro" for owner, path in mounts],
            "xrt_source": host.get("xrt_source"),
            "started_at": core._now_iso(),
            "daemon_pid": os.getpid(),
            "phase": "starting",
        }
        self._worker_record = record
        self._write_record(record)
        self.active = {
            "model": model,
            "served_model": launch["served_model"],
            "launch_model": launch["launch_model"],
            "container_id": full_id,
            "url": "",
            "port": 0,
            "bytes": info.get("bytes", 0),
        }
        self.stats["worker_starts"] += 1
        try:
            port_result = core.run_cmd(["podman", "port", full_id, "8731/tcp"], timeout=15)
            if port_result["code"] != 0:
                raise NpuError("Le worker NPU n'expose aucun port local vérifiable.", status=503, code="npu_worker_port")
            port_match = None
            for line in (port_result.get("stdout") or "").splitlines():
                match = re.fullmatch(r"127\.0\.0\.1:(\d+)", line.strip())
                if match:
                    port_match = match
                    break
            if not port_match:
                raise NpuError(
                    "Port local du worker NPU invalide : " + core._tail(port_result.get("stdout") or "", 200),
                    status=503,
                    code="npu_worker_port",
                )
            port = int(port_match.group(1))
            url = f"http://127.0.0.1:{port}"
            self.active["port"] = port
            self.active["url"] = url
            record["port"] = port
            record["url"] = url
            self._write_record(record)
            expected_models = {model, launch["served_model"]}
            start_limit = self.startup_timeout
            deadline = None if start_limit is None else time.monotonic() + start_limit
            last_inspect = 0.0
            while True:
                if self._closing:
                    raise NpuError("arrêt du daemon pendant le démarrage NPU", status=503, code="npu_closing")
                try:
                    payload = self._http_get_json(url + "/v1/models", 1.5)
                except Exception:
                    payload = None
                if isinstance(payload, dict):
                    ids = {
                        str(row.get("id"))
                        for row in (payload.get("data") or [])
                        if isinstance(row, dict) and row.get("id") is not None
                    }
                    if ids & expected_models:
                        record["phase"] = "ready"
                        self._write_record(record)
                        self._set_phase("ready")
                        self.last_used = time.monotonic()
                        return self.active
                if time.monotonic() - last_inspect >= 1.5:
                    last_inspect = time.monotonic()
                    running = core.run_cmd(
                        ["podman", "inspect", "--format", "{{.State.Running}}", full_id], timeout=8
                    )
                    if running["code"] == 0 and (running.get("stdout") or "").strip() == "false":
                        raise NpuError(
                            "Le worker NPU s'est arrêté avant d'être prêt : " + self._logs_locked(full_id),
                            status=503,
                            code="npu_worker_exited",
                        )
                if deadline is not None and time.monotonic() >= deadline:
                    raise NpuError(
                        f"Le modèle NPU {model} n'est pas prêt après {start_limit or 0:.0f}s : " + self._logs_locked(full_id),
                        status=504,
                        code="npu_start_timeout",
                    )
                time.sleep(0.2)
        except Exception as error:
            self.error = getattr(error, "message", None) or str(error)
            try:
                self._stop_record_locked(raise_on_conflict=False)
            except Exception:
                LOG.exception("nettoyage du worker NPU après échec")
            if self.phase != "error":
                self._set_phase("error", self.error)
            if isinstance(error, NpuError):
                raise
            raise NpuError(self.error or str(error), status=503, code="npu_start_failed") from error

    def _logs_locked(self, container_id: str) -> str:
        result = core.run_cmd(["podman", "logs", "--tail", "80", container_id], timeout=10)
        return core._tail(((result.get("stdout") or "") + "\n" + (result.get("stderr") or "")).strip(), 1600)

    # -- requêtes -----------------------------------------------------------
    def _run_locked(self, model: str, operation: Callable[[dict[str, Any]], Any]) -> Any:
        if self._closing:
            raise NpuError("Le service NPU est en cours d'arrêt.", status=503, code="npu_closing")
        if self._conflict:
            raise NpuError(self._conflict, status=409, code="npu_identity_conflict")
        selection = self._sync_selection()
        preset = npu_preset(model, self.catalog)
        if preset is None:
            raise NpuError(f"Modèle NPU inconnu : {model}", status=404, code="npu_model_not_found")
        if not selection.get("enabled"):
            raise NpuError(
                "Le service NPU est désactivé dans le launcher (npu.enabled=false).",
                status=403,
                code="npu_disabled",
            )
        if model not in selection.get("models", []):
            raise NpuError(
                f"Le modèle NPU {model} n'est pas coché dans la sélection du launcher (onglet Modèles NPU).",
                status=403,
                code="npu_model_disabled",
            )
        if preset.get("fullServerOnly"):
            raise NpuError(
                f"{model} est réservé au serveur Halogen complet (streaming) : téléchargement uniquement, pas de tâche NPU à la demande.",
                status=400,
                code="npu_full_server_only",
            )
        if not inspect_model(model, self.catalog, self.model_dir).get("ready"):
            raise NpuError(
                f"Fichiers NPU manquants pour {model} : téléchargez-les explicitement depuis l'onglet Modèles NPU.",
                status=409,
                code="npu_model_not_prepared",
            )
        keep = model in self.keep_warm and self.keep_warm_ttl > 0
        reused = bool(self.active and self.active.get("model") == model and self.phase == "ready")
        try:
            if not reused:
                if self.active is not None:
                    self._stop_record_locked()
                self._start_worker_locked(model)
            else:
                self.last_used = time.monotonic()
            self._set_phase("ready")
            active = dict(self.active or {})
            self.stats["requests_total"] += 1
            failed = False
            try:
                response = operation(active)
                if isinstance(response, NpuResponse) and response.status >= 500:
                    failed = True
                return response
            except Exception:
                failed = True
                raise
            finally:
                if failed or not keep:
                    try:
                        self._stop_record_locked()
                    except Exception as error:
                        LOG.exception("arrêt worker NPU après requête")
                        self._set_phase("error", str(error))
                else:
                    self.last_used = time.monotonic()
        except NpuError:
            self.stats["errors"] += 1
            raise

    def request(
        self,
        model: str,
        method: str,
        path: str,
        body: bytes,
        content_type: str = "application/json",
        *,
        timeout: float | None = None,
    ) -> NpuResponse:
        if path not in NPU_ENDPOINTS:
            raise NpuError(f"Point de terminaison NPU non pris en charge : {path}", status=404, code="npu_endpoint_not_found")
        if not isinstance(body, (bytes, bytearray)):
            raise NpuError("Corps de requête NPU invalide.", status=400, code="npu_invalid_request")
        with self._lock:
            def _forward(active: dict[str, Any]) -> NpuResponse:
                api_model = str(active.get("served_model") or model)
                forward_body = bytes(body)
                forward_type = content_type or "application/json"
                if api_model != model:
                    if forward_type.lower().startswith("multipart/form-data"):
                        forward_body = multipart_rewrite_model(forward_body, forward_type, api_model)
                    else:
                        try:
                            payload = json.loads(forward_body.decode("utf-8"))
                        except Exception as error:
                            raise NpuError(f"Corps JSON invalide : {error}", status=400, code="npu_invalid_json") from error
                        if not isinstance(payload, dict):
                            raise NpuError("Objet JSON attendu.", status=400, code="npu_invalid_json")
                        payload["model"] = api_model
                        forward_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                        forward_type = "application/json"
                conn: http.client.HTTPConnection | None = None
                try:
                    port = int(active.get("port") or 0)
                    if port <= 0:
                        raise NpuError("Port du worker NPU inconnu.", status=503, code="npu_worker_unavailable")
                    req_limit = self.request_timeout if timeout is None else core.timeout_or_none(timeout)
                    conn = http.client.HTTPConnection(LOOPBACK, port, timeout=req_limit)
                    headers = {
                        "Content-Type": forward_type,
                        "Content-Length": str(len(forward_body)),
                        "Accept": "application/json, audio/*, */*",
                        "Connection": "close",
                    }
                    conn.request(method, path, body=forward_body, headers=headers)
                    response = conn.getresponse()
                    data = response.read()
                    return NpuResponse(response.status, response.getheader("Content-Type") or "application/json", data)
                except NpuError:
                    raise
                except Exception as error:
                    raise NpuError(f"Worker NPU injoignable : {error}", status=502, code="npu_upstream_unreachable") from error
                finally:
                    if conn is not None:
                        try:
                            conn.close()
                        except Exception:
                            pass

            return self._run_locked(model, _forward)

    def json_request(self, model: str, path: str, payload: dict[str, Any], *, timeout: float | None = None) -> NpuResponse:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        return self.request(model, "POST", path, body, "application/json", timeout=timeout)

    def multipart_request(
        self,
        model: str,
        path: str,
        fields: dict[str, str],
        files: list[tuple[str, str, bytes, str]],
        *,
        timeout: float | None = None,
    ) -> NpuResponse:
        boundary = "----blackriver" + uuid.uuid4().hex
        chunks: list[bytes] = []
        all_fields = {"model": model, **fields}
        for name, value in all_fields.items():
            chunks.append(
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode("utf-8")
            )
        for field, filename, data, mime in files:
            chunks.append(
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"; filename=\"{filename}\"\r\n"
                f"Content-Type: {mime}\r\n\r\n".encode("utf-8")
            )
            chunks.append(data)
            chunks.append(b"\r\n")
        chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
        body = b"".join(chunks)
        return self.request(model, "POST", path, body, f"multipart/form-data; boundary={boundary}", timeout=timeout)

    # -- TTL keep-warm ------------------------------------------------------
    def ttl_tick(self) -> None:
        self._sync_selection()
        if self.keep_warm_ttl <= 0:
            return
        if not self._lock.acquire(blocking=False):
            return
        try:
            if not self.active or self.phase != "ready":
                return
            if time.monotonic() - self.last_used < self.keep_warm_ttl:
                return
            LOG.info("TTL keep-warm NPU expiré pour %s", self.active.get("model"))
            self._stop_record_locked()
        except Exception:
            LOG.exception("tick TTL NPU")
        finally:
            self._lock.release()

    def models_payload(self) -> dict[str, Any]:
        selection = self._sync_selection()
        if not selection.get("enabled"):
            return {"object": "list", "data": []}
        rows = list_npu_models(self.cfg, self.catalog, selection=selection)
        return {
            "object": "list",
            "data": [
                {
                    "id": row["id"],
                    "object": "model",
                    "created": 0,
                    "owned_by": "blackriver-launcher-npu",
                    "label": row.get("label", row["id"]),
                    "task": row.get("task", ""),
                    "category": row.get("category", ""),
                    "ready_on_demand": True,
                    "loaded": bool(self.active and self.active.get("model") == row["id"]),
                }
                for row in rows
                if row.get("ready") and row.get("selected") and not row.get("full_server_only")
            ],
        }


# ---------------------------------------------------------------------------
# Serveur HTTP proxy NPU
# ---------------------------------------------------------------------------

class NpuHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], manager: NpuManager) -> None:
        self.manager = manager
        super().__init__(server_address, NpuHandler)


class NpuHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "BlackRiverLauncherNPU/1.0"

    @property
    def manager(self) -> NpuManager:
        return self.server.manager  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send(self, status: int, body: bytes, content_type: str = "application/json; charset=utf-8") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_json(self, status: int, payload: Any) -> None:
        self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    def _error(self, error: NpuError) -> None:
        self._send_json(error.status, error.body())

    def _read_body(self, limit: int = 32 * 1024 * 1024) -> bytes:
        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError as error:
            raise NpuError("Content-Length invalide.", status=400, code="npu_invalid_request") from error
        if length < 0 or length > limit:
            raise NpuError("Requête NPU trop volumineuse (32 MiB maximum).", status=413, code="npu_request_too_large")
        chunks: list[bytes] = []
        remaining = length
        while remaining > 0:
            chunk = self.rfile.read(min(remaining, 1024 * 1024))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        if remaining:
            raise NpuError("Corps de requête NPU incomplet.", status=400, code="npu_incomplete_body")
        return b"".join(chunks)

    def _host_payload(self) -> dict[str, Any]:
        try:
            host = self.manager._host_status(self.manager.cfg, self.manager.catalog)
        except Exception as error:
            host = {"ready": False, "issues": [f"sonde hôte NPU en erreur : {error}"]}
        return host

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/health", "/ready"):
            snap = self.manager.snapshot()
            host = self._host_payload()
            selection = self.manager.selection()
            models = list_npu_models(self.manager.cfg, self.manager.catalog, selection=selection)
            prepared = [row["id"] for row in models if row.get("ready")]
            served = (
                [
                    row["id"]
                    for row in models
                    if row.get("ready") and row.get("selected") and not row.get("full_server_only")
                ]
                if selection.get("enabled")
                else []
            )
            payload = {
                **snap,
                "host": host,
                "selection": selection,
                "prepared_models": prepared,
                "served_models": served,
                "ready": bool(self.manager.enabled and selection.get("enabled") and host.get("ready") and served),
                "port": int((self.manager.cfg.get("npu") or {}).get("port") or 8742),
            }
            if path == "/ready" and not payload["ready"]:
                self._send_json(503, payload)
            else:
                self._send_json(200, payload)
            return
        if path == "/v1/models":
            try:
                self._send_json(200, self.manager.models_payload())
            except NpuError as error:
                self._error(error)
            except Exception as error:
                self._send_json(500, NpuError(str(error), status=500).body())
            return
        self._send_json(404, NpuError("Route NPU inconnue.", status=404, code="not_found").body())

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if self.headers.get("Origin"):
            self._send_json(403, NpuError("Requêtes NPU acceptées uniquement depuis l'application native.", status=403, code="npu_origin_forbidden").body())
            return
        if path not in NPU_ENDPOINTS:
            self._send_json(404, NpuError(f"Point de terminaison NPU non pris en charge : {path}", status=404, code="npu_endpoint_not_found").body())
            return
        try:
            body = self._read_body()
            content_type = self.headers.get("Content-Type") or "application/json"
            if content_type.lower().startswith("multipart/form-data"):
                model = multipart_model(body, content_type)
                if not isinstance(model, str) or not model:
                    raise NpuError("Champ model multipart manquant.", status=400, code="npu_invalid_request")
            else:
                try:
                    payload = json.loads(body.decode("utf-8"))
                except Exception as error:
                    raise NpuError(f"Corps JSON invalide : {error}", status=400, code="npu_invalid_json") from error
                if not isinstance(payload, dict):
                    raise NpuError("Objet JSON attendu.", status=400, code="npu_invalid_json")
                if path == "/v1/audio/speech":
                    normalized = halogen_tts_body(payload, self.manager.catalog)
                    model = str(normalized["model"])
                    body = json.dumps(normalized, ensure_ascii=False).encode("utf-8")
                    content_type = "application/json"
                else:
                    model = payload.get("model")
                    if not isinstance(model, str) or not model:
                        raise NpuError("Le champ 'model' est requis.", status=400, code="npu_invalid_request")
            if not path.endswith("/audio/speech") and path != "/v1/audio/speech" and str(model).startswith("qwen3-tts-"):
                raise NpuError("Le modèle de parole sert uniquement /v1/audio/speech.", status=400, code="npu_speech_only")
            if path == "/v1/audio/speech" and not is_tts_model(str(model), self.manager.catalog):
                raise NpuError("Ce modèle n'est pas un modèle de synthèse vocale NPU.", status=400, code="npu_invalid_model")
            response = self.manager.request(model, "POST", path, body, content_type)
            self._send(response.status, response.body, response.content_type)
        except NpuError as error:
            self._error(error)
        except Exception as error:  # noqa: BLE001
            LOG.exception("erreur proxy NPU")
            self._send_json(500, NpuError(str(error), status=500, code="npu_internal_error").body())


def run_npu_server(manager: NpuManager, host: str | None = None, port: int | None = None) -> NpuHTTPServer:
    bind_host = host or LOOPBACK
    bind_port = int(port if port is not None else ((manager.cfg.get("npu") or {}).get("port") or 8742))
    return NpuHTTPServer((bind_host, bind_port), manager)
