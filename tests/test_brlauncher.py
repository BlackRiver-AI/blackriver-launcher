#!/usr/bin/python3
"""Tests unitaires du cœur et de la CLI BlackRiver Launcher (aucun moteur lourd lancé)."""
from __future__ import annotations

import base64
import contextlib
import copy
import errno
import hashlib
import importlib.machinery
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
from pathlib import Path
from typing import Any
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import brlauncher_core as core  # noqa: E402
import brlauncher_harness as harness_mod  # noqa: E402


class _FakeLeaseSupervisor:
    """Superviseur de bail minimal pour tester le manager Riverfield sans GPU."""

    def __init__(self) -> None:
        self.lease: dict[str, Any] | None = None
        self.acquire_calls = 0
        self.release_calls = 0

    def acquire_lease(
        self,
        owner: str,
        label: str = "riverflash",
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("client_disconnected")
        self.acquire_calls += 1
        if self.lease is not None and self.lease.get("owner") != owner:
            raise RuntimeError("lease_busy")
        self.lease = {
            "owner": owner,
            "label": label,
            "state": "active",
            "started_at": core._now_iso(),
        }
        return dict(self.lease)

    def release_lease(self, owner: str | None = None, *, force: bool = False) -> dict[str, Any]:
        if self.lease is None:
            return {"released": False}
        if not force and owner and self.lease.get("owner") != owner:
            raise RuntimeError("lease_not_owner")
        previous = self.lease
        self.lease = None
        self.release_calls += 1
        return {"released": True, "previous": previous}

    def lease_snapshot(self) -> dict[str, Any]:
        return {
            "lease": dict(self.lease) if self.lease else None,
            "lease_requested": False,
            "phase": "leased" if self.lease else "idle",
        }


class CatalogAndSpecTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = copy.deepcopy(core.default_config())
        self.catalog = core.load_catalog()

    def test_catalog_has_33_variants_plan_and_drafts(self) -> None:
        self.assertIn("variants", self.catalog)
        self.assertIn("flash_plan", self.catalog)
        self.assertIn("image_repo", self.catalog)
        self.assertEqual(len(self.catalog["variants"]), 33)
        self.assertTrue(any(v.get("draft_default") for v in self.catalog["variants"].values()))
        rows = core.list_halogen(self.cfg, catalog=self.catalog)
        self.assertEqual(len(rows), 33)
        ids = [r["dsh_id"] for r in rows]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(i.startswith("halogen-") for i in ids))
        self.assertGreaterEqual(sum(1 for r in rows if r["available"]), 1)
        for row in rows:
            if not row["available"]:
                ws = row["weight_status"]
                self.assertTrue(
                    ws.get("missing") or ws.get("problems") or not row.get("image"),
                    f"raison d'indisponibilité absente pour {row['key']}",
                )

    def test_selfsynth_catalog_entry_is_launchable_bundle_contract(self) -> None:
        key = "selfsynth-halogen-loom"
        variant = self.catalog["variants"][key]
        self.assertNotIn("launchable", variant)
        self.assertNotIn("programMissing", variant)
        self.assertNotIn("unavailableReason", variant)
        self.assertTrue(core.halogen_variant_launchability(variant)[0])
        self.assertTrue(variant["bundle"])
        self.assertTrue(variant["loom"])
        self.assertEqual(variant["geometry"], "loom")
        self.assertEqual(variant["loomSlots"], 4)
        self.assertEqual(
            variant["repository"],
            "Quat3rnion/DeepSeek-V4.1-Flash-1214-SelfSynth-Halogen-Loom",
        )
        self.assertEqual(
            variant["revision"], "a5dd142ff2147f9f6be6c46712a6d1ba30030b89"
        )
        self.assertEqual(
            variant["directory"], "presets/selfsynth-halogen-loom-a5dd142ff214"
        )
        self.assertEqual(variant["localCheckpoint"], variant["directory"])
        self.assertEqual(variant["tokenizerDirectory"], "")
        self.assertEqual(variant["modelId"], "Quat3rnion/deepseek-v41-flash")
        self.assertEqual(variant["nativeContext"], 1048576)
        self.assertEqual(variant["minimumVersion"], "0.26.0")
        self.assertEqual(variant["weightsGiB"], 98.8)
        self.assertEqual(variant["loomArenaGiB"], 1.6)
        self.assertEqual(variant["loomCarryGiB"], 0.14)
        override = variant["loomPresetOverride"]
        self.assertEqual(override["preset"], "chat")
        self.assertEqual(
            override["execution"],
            {
                "rows": 4,
                "max_sessions": 4,
                "context_capacity": 1048576,
                "prefill_capacity": 2048,
                "max_tokens": 8192,
                "prefix_cache_capacity": 2,
                "session_cache_capacity": 0,
                "draft_depth": 5,
            },
        )
        self.assertEqual(variant["draft_default"]["minimumVersion"], "0.26.0")
        self.assertEqual(variant["draft_default"]["weightsGiB"], 98.8)
        self.assertFalse(variant["draft_default"]["supported"])
        self.assertIn("DSpark", variant["draft_default"]["label"])
        self.assertIn("branche", variant["note"].lower())
        self.assertEqual(variant["files"], variant["bundleFiles"])

        files = variant["bundleFiles"]
        self.assertEqual(len(files), 25)
        program = [f for f in files if "url" in f]
        weights = [f for f in files if "url" not in f and "asset" not in f]
        assets = [f for f in files if "asset" in f]
        self.assertEqual((len(program), len(weights), len(assets)), (16, 9, 0))
        self.assertEqual(sum(f["size"] for f in program), 16300808)
        self.assertEqual(sum(f["size"] for f in weights), 308841999048)
        self.assertEqual(sum(f["size"] for f in files), 308858299856)
        program_commit = "d24fd8735f5f7b64f29ab73728f6b1b3b77d05c2"
        program_prefix = (
            f"https://raw.githubusercontent.com/peonist-ai/textiles/{program_commit}"
            "/programs/Quat3rnion/deepseek-v41-flash/"
        )
        self.assertTrue(all(f["url"].startswith(program_prefix) for f in program))
        program_by_name = {f["name"]: f for f in program}
        self.assertEqual(len(program_by_name), 16)
        self.assertEqual(
            program_by_name["model.json"]["sha256"],
            "6935dd6fa5bcdfc5dd8c8d16b3983bf432e3bb76a3bf52f0dbf6138e0d1ab0a1",
        )
        self.assertEqual(
            program_by_name["program/llm.loom"]["sha256"],
            "f53b92f5eab652c4ee70cbd22a7360756754eb2de0feb5f82d4a1ed530ced988",
        )
        self.assertEqual(
            program_by_name["tokenizer.json"]["sha256"],
            "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",
        )
        weight_names = {f["name"] for f in weights}
        self.assertEqual(
            weight_names,
            {
                "parameter/dense.safetensors",
                "parameter/engram_1.safetensors",
                "parameter/engram_14.safetensors",
                "parameter/io.safetensors",
                "parameter/mtp_dspark_merged.safetensors",
                "parameter/routed_selfsynth_00_09.safetensors",
                "parameter/routed_selfsynth_10_19.safetensors",
                "parameter/routed_selfsynth_20_29.safetensors",
                "parameter/routed_selfsynth_30_39.safetensors",
            },
        )
        self.assertNotIn("parameter/mtp.safetensors", weight_names)
        for entry in files:
            self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")
            self.assertGreater(entry["size"], 0)

        downloadable, reason = core.halogen_download_support(variant)
        self.assertTrue(downloadable, reason)
        repo = self.catalog["image_repo"]
        with tempfile.TemporaryDirectory(prefix="brlauncher-selfsynth-") as tmp:
            model_dir = Path(tmp)
            plan = core.halogen_download_plan(key, self.catalog, model_dir)
            self.assertEqual(plan["files_total"], 25)
            self.assertEqual(plan["files_pending"], 25)
            self.assertEqual(plan["bytes_total"], 308858299856)
            self.assertEqual(plan["bytes_pending"], 308858299856)
            by_source: dict[str, int] = {}
            for entry in plan["entries"]:
                by_source[entry["source"]] = by_source.get(entry["source"], 0) + 1
                if entry["source"] == "huggingface":
                    self.assertTrue(
                        entry["url"].startswith(
                            "https://huggingface.co/Quat3rnion/"
                            "DeepSeek-V4.1-Flash-1214-SelfSynth-Halogen-Loom/"
                            "resolve/a5dd142ff2147f9f6be6c46712a6d1ba30030b89/"
                        )
                    )
            self.assertEqual(by_source, {"url": 16, "huggingface": 9})
            self.assertFalse(model_dir.exists() and any(model_dir.iterdir()))

            status = core.halogen_weight_status(key, self.catalog, model_dir)
            self.assertTrue(status["launchable"])
            self.assertFalse(status["ready"])
            self.assertEqual(status["problems"], [])
            self.assertEqual(len(status["missing"]), 25)

            spec = core.halogen_launch_spec(
                key,
                self.cfg,
                catalog=self.catalog,
                model_dir=model_dir,
                local_images=[f"{repo}:0.24.2", f"{repo}:0.26.0"],
            )
            self.assertEqual(spec["image"], f"{repo}:0.26.0")
            self.assertTrue(spec["args"], spec["image_error"])
            plan = core.loom_preset_package_plan(variant)
            self.assertEqual(
                spec["derived_checkpoint"], plan["derived_checkpoint"]
            )
            self.assertIn(
                f"HALOGEN_CHECKPOINT=/models/{plan['derived_checkpoint']}",
                spec["args"],
            )
            self.assertIn("HALOGEN_LOOM_PRESET=chat", spec["args"])
            self.assertIn("HALOGEN_LOOM_MODE=native", spec["args"])
            self.assertIn("HALOGEN_KV_SLOTS=4", spec["args"])
            self.assertIn("HALOGEN_MAX_TOKENS_DEFAULT=8192", spec["args"])
            self.assertIn("HALOGEN_MAX_TOKENS_CAP=65536", spec["args"])
            self.assertFalse(any(str(a).startswith("HALOGEN_TOKENIZER=") for a in spec["args"]))
            self.assertFalse(any(str(a).startswith("HALOGEN_CTX=") for a in spec["args"]))
            self.assertEqual(spec["context"], 1048576)
            self.assertEqual(spec["pool"], 1048576)
            self.assertEqual(spec["max_tok"], 8192)
            self.assertEqual(spec["prefill_capacity"], 2048)
            self.assertEqual(spec["prefill_max_tok"], 2048)
            self.assertEqual(spec["estimate"]["weights_gib"], 98.8)
            self.assertEqual(spec["estimate"]["slots"], 4)
            self.assertEqual(spec["estimate"]["context"], 1048576)
            self.assertEqual(spec["estimate"]["pool_positions"], 1048576)
            self.assertEqual(spec["estimate"]["kv_gib"], 1.6)
            self.assertEqual(spec["estimate"]["working_gib"], 0.14)
            self.assertEqual(spec["estimate"]["prefill_capacity"], 2048)
            self.assertEqual(spec["estimate"]["prefill_max_tok"], 2048)
            self.assertEqual(spec["estimate"]["max_tok"], 8192)
            self.assertAlmostEqual(spec["estimate"]["total_gib"], 100.54, delta=0.05)
            self.assertAlmostEqual(spec["estimate"]["gpu_gib"], 1.74, delta=0.05)
            self.assertFalse(spec["vision"])
            self.assertEqual(spec["status"]["preset_override"]["state"], "source-missing")

            too_old = core.halogen_launch_spec(
                key,
                self.cfg,
                catalog=self.catalog,
                model_dir=model_dir,
                local_images=[f"{repo}:0.24.2"],
            )
            self.assertIsNone(too_old["image"])
            self.assertEqual(too_old["args"], [])
            self.assertIn("0.26.0", too_old["image_error"])

            rows = {
                row["key"]: row
                for row in core.list_halogen(
                    self.cfg,
                    catalog=self.catalog,
                    model_dir=model_dir,
                    local_images=[f"{repo}:0.26.0"],
                )
            }
            row = rows[key]
            self.assertTrue(row["launchable"])
            self.assertTrue(row["downloadable"])
            self.assertFalse(row["available"])
            self.assertFalse(row["ready"])
            self.assertEqual(row["group"], "Loom")
            self.assertEqual(row["minimum_version"], "0.26.0")
            self.assertEqual(row["weights_gib"], 98.8)

    def test_legacy_non_bundle_variants_report_download_unsupported(self) -> None:
        keys = (
            "w4b",
            "v2",
            "ht43",
            "v2-abliterated",
            "v2-swift15-abliterated",
            "ht43-swift15",
            "ht43-abliterated",
        )
        rows = {
            row["key"]: row
            for row in core.list_halogen(
                self.cfg,
                catalog=self.catalog,
                local_images=[f"{self.catalog['image_repo']}:0.24.2"],
            )
        }
        with tempfile.TemporaryDirectory(prefix="brlauncher-legacy-plan-") as tmp:
            model_dir = Path(tmp)
            for key in keys:
                variant = self.catalog["variants"][key]
                self.assertNotIn("bundleFiles", variant)
                self.assertTrue(core.halogen_variant_launchability(variant)[0])
                downloadable, reason = core.halogen_download_support(variant)
                self.assertFalse(downloadable, key)
                self.assertIn("bundleFiles", reason)
                self.assertIn("non supporté", reason)
                with self.assertRaises(core.LauncherError) as ctx:
                    core.halogen_download_plan(key, self.catalog, model_dir)
                self.assertIn("indisponible", str(ctx.exception))
                self.assertIn("non supporté", str(ctx.exception))
                row = rows[key]
                self.assertTrue(row["launchable"])
                self.assertFalse(row["downloadable"])
                self.assertIn("non supporté", row["download_reason"])
                self.assertFalse(row["available"])
        self.assertEqual(
            sorted(
                key
                for key, variant in self.catalog["variants"].items()
                if not core.halogen_download_support(variant)[0]
            ),
            sorted(keys),
        )

    def test_qwen4_fp8g_spec_args_and_estimate(self) -> None:
        key = "qwen4-35b-a3b-ht4-abliterated-fp8g"
        # Image fixée pour que le test ne dépende pas des tags réellement installés.
        spec = core.halogen_launch_spec(
            key,
            self.cfg,
            catalog=self.catalog,
            local_images=[f"{self.catalog['image_repo']}:0.23.12"],
        )
        self.assertTrue(spec["args"], spec["image_error"])
        args = spec["args"]
        self.assertEqual(spec["model_id"], f"halogen-{key}")
        self.assertEqual(spec["container_name"], "blackriver-launcher-halogen")
        self.assertEqual(spec["image_tag"], "0.23.12")
        self.assertIn("run", args)
        self.assertIn("--pull=never", args)
        self.assertIn("--init", args)
        self.assertIn("--name", args)
        self.assertIn("blackriver-launcher-halogen", args)
        self.assertIn("-p", args)
        self.assertIn("127.0.0.1:8741:8741", args)
        self.assertIn("ai.blackriver.launcher=blackriver-launcher", args)
        self.assertIn(f"ai.blackriver.launcher.variant={key}", args)
        self.assertIn(f"HALOGEN_MODEL_ID=halogen-{key}", args)
        self.assertIn("HALOGEN_API_PORT=8741", args)
        self.assertIn("HALOGEN_CTX=1048576", args)
        self.assertIn("HALOGEN_KV_SLOTS=1", args)
        self.assertIn("HALOGEN_KV_POOL_POSITIONS=1048576", args)
        self.assertIn("HALOGEN_MAX_TOKENS_CAP=1048576", args)
        self.assertIn(f"{core.default_halogen_model_dir()}:/models:ro", args)
        self.assertTrue(any(str(a).startswith("HALOGEN_VISION_TOWER=/models/") for a in args))
        self.assertAlmostEqual(spec["estimate"]["total_gib"], 55.59, delta=0.05)
        self.assertAlmostEqual(spec["estimate"]["gpu_gib"], 31.52, delta=0.05)
        self.assertTrue(spec["ready"])

    def test_qwen4_ht4_init_absent_and_separate_options(self) -> None:
        key = "qwen4-35b-a3b-ht4"
        base = core.halogen_launch_spec(key, self.cfg, catalog=self.catalog)
        self.assertTrue(base["args"], base["image_error"])
        self.assertNotIn("--init", base["args"])
        overrides = {
            "context_profile": "native",
            "kv_slots": 4,
            "kv_pool_positions": 524288,
            "kv8": True,
            "vision": False,
            "prefill_max_tok": 4096,
        }
        spec = core.halogen_launch_spec(key, self.cfg, overrides=overrides, catalog=self.catalog)
        args = spec["args"]
        self.assertIn("HALOGEN_CTX=262144", args)
        self.assertIn("HALOGEN_KV_SLOTS=4", args)
        self.assertIn("HALOGEN_KV_POOL_POSITIONS=524288", args)
        self.assertIn("HALOGEN_KV8=1", args)
        self.assertFalse(any(str(a).startswith("HALOGEN_VISION_TOWER") for a in args))
        self.assertEqual(spec["estimate"]["context"], 262144)
        self.assertEqual(spec["estimate"]["slots"], 4)
        self.assertEqual(spec["estimate"]["pool_positions"], 524288)
        self.assertEqual(spec["estimate"]["prefill_max_tok"], 4096)
        # Vision explicite activée : la tour est transmise pour Qwen4.
        spec_v = core.halogen_launch_spec(
            key, self.cfg, overrides={"vision": True}, catalog=self.catalog
        )
        self.assertTrue(any(str(a).startswith("HALOGEN_VISION_TOWER=/models/") for a in spec_v["args"]))

    def test_loom_and_inkling_branches(self) -> None:
        repo = self.catalog["image_repo"]
        local_images = [f"{repo}:0.23.12", f"{repo}:0.24.2"]
        loom = core.halogen_launch_spec(
            "nemochonk-loom-1slot", self.cfg, catalog=self.catalog, local_images=local_images
        )
        self.assertTrue(loom["args"], loom["image_error"])
        self.assertEqual(loom["image"], f"{repo}:0.24.2")
        largs = loom["args"]
        self.assertIn("--unsetenv", largs)
        self.assertEqual(largs.count("--unsetenv"), 2)
        self.assertIn("HALOGEN_CTX", largs)
        self.assertFalse(any(str(a).startswith("HALOGEN_CTX=") for a in largs))
        self.assertIn("HALOGEN_LOOM_PRESET=chat", largs)
        self.assertIn("HALOGEN_KV_SLOTS=1", largs)
        self.assertIn("HALOGEN_MAX_TOKENS_CAP=65536", largs)
        with self.assertRaises(core.LauncherError) as ctx:
            core.halogen_launch_spec(
                "nemochonk-loom-1slot", self.cfg, overrides={"kv8": True}, catalog=self.catalog,
                local_images=local_images,
            )
        self.assertIn("Loom", str(ctx.exception))
        # 0.23.12 ne satisfait plus le minimum 0.24.2 exigé par les presets Loom mis à jour.
        old_only = core.halogen_launch_spec(
            "nemochonk-loom-1slot", self.cfg, catalog=self.catalog,
            local_images=[f"{repo}:0.23.12"],
        )
        self.assertIsNone(old_only["image"])
        self.assertIn("0.24.2", old_only["image_error"])

        inkling = core.halogen_launch_spec(
            "inkling-2-mini-preview", self.cfg, catalog=self.catalog
        )
        self.assertTrue(inkling["args"], inkling["image_error"])
        iargs = inkling["args"]
        self.assertEqual(inkling["image_tag"], "0.20.7-inkling-preview")
        self.assertIn("HALOGEN_INK_KV_POOL_POSITIONS=1048576", iargs)
        self.assertIn("HALOGEN_INK_MTP=1", iargs)
        self.assertIn("HALOGEN_KV_SLOTS=1", iargs)
        self.assertIn("HALOGEN_MAX_TOKENS_CAP=1048576", iargs)

    def test_new_loom_variants_bundle_contract(self) -> None:
        variants = self.catalog["variants"]
        self.assertEqual(len(variants), 33)
        # --- DeepSeek-V4.1-Flash-1214 VQ13-VQ12 (nouvelle variante) ---
        vq = variants["deepseek-v41-flash-loom"]
        self.assertEqual(vq["directory"], "presets/deepseek-v41-flash-loom-f05585386e9e")
        self.assertEqual(vq["repository"], "Quat3rnion/DeepSeek-V4.1-Flash-1214-VQ13-VQ12-Halogen-Loom")
        self.assertEqual(vq["revision"], "f05585386e9e04238b2984bcbb069a4b34890739")
        self.assertEqual(vq["modelId"], "Quat3rnion/deepseek-v41-flash")
        self.assertEqual(vq["minimumVersion"], "0.24.2")
        self.assertEqual(vq["loomSlots"], 4)
        self.assertEqual(vq["nativeContext"], 1048576)
        self.assertEqual(vq["weightsGiB"], 100.56)
        self.assertEqual(vq["loomArenaGiB"], 1.6)
        self.assertEqual(vq["loomCarryGiB"], 1.36)
        self.assertEqual(vq["loomPresetOverride"]["preset"], "chat")
        self.assertEqual(
            vq["loomPresetOverride"]["execution"],
            {
                "rows": 4,
                "max_sessions": 4,
                "context_capacity": 1048576,
                "prefill_capacity": 2048,
                "max_tokens": 8192,
                "prefix_cache_capacity": 2,
                "session_cache_capacity": 0,
                "draft_depth": 5,
            },
        )
        self.assertTrue(vq["loom"] and vq["bundle"])
        self.assertEqual(vq["localCheckpoint"], vq["directory"])
        self.assertEqual(vq["tokenizerDirectory"], "")
        self.assertNotIn("vision", vq)
        self.assertEqual(vq["draft_default"]["minimumVersion"], "0.24.2")
        self.assertEqual(vq["draft_default"]["weightsGiB"], 100.56)
        self.assertEqual(vq["files"], vq["bundleFiles"])
        self.assertEqual(len(vq["bundleFiles"]), 25)
        urls = [f for f in vq["bundleFiles"] if "url" in f]
        hf = [f for f in vq["bundleFiles"] if "url" not in f and "asset" not in f]
        self.assertEqual((len(urls), len(hf)), (16, 9))
        self.assertFalse([f for f in vq["bundleFiles"] if "asset" in f])
        vq_commit = "3d2d8d0fc26e7473fca7746fdbd5e692481bc023"
        vq_prefix = (
            f"https://raw.githubusercontent.com/peonist-ai/textiles/{vq_commit}"
            "/programs/Quat3rnion/deepseek-v41-flash/"
        )
        self.assertTrue(all(f["url"].startswith(vq_prefix) for f in urls))
        self.assertTrue(any(f["name"] == "model.json" and "url" in f for f in urls))
        self.assertTrue(any(f["name"] == "program/llm.loom" and "url" in f for f in urls))
        self.assertEqual(sum(f["size"] for f in hf), 315845848784)
        self.assertEqual(
            {f["name"] for f in hf},
            {
                "parameter/dense.safetensors",
                "parameter/engram_1.safetensors",
                "parameter/engram_14.safetensors",
                "parameter/io.safetensors",
                "parameter/mtp.safetensors",
                "parameter/routed_1mad13_00_06.safetensors",
                "parameter/routed_1mad13_07_13.safetensors",
                "parameter/routed_vq12_14_26.safetensors",
                "parameter/routed_vq12_27_39.safetensors",
            },
        )
        for entry in vq["bundleFiles"]:
            self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")
            self.assertGreater(entry["size"], 0)

        # --- NemoChonk mise à jour (b46a5dc6 + programme PR #63) ---
        nemo_variants = []
        for slot in (4, 1):
            v = variants[f"nemochonk-loom-{slot}slot"]
            self.assertEqual(v["loomSlots"], slot)
            self.assertEqual(
                v["repository"],
                "Quat3rnion/NemoChonk-Nano-95B-A7B-Preview-abliterated-Halogen-Loom",
            )
            self.assertEqual(v["revision"], "b46a5dc6b534fd152fa47fa77ea18521a2448460")
            self.assertEqual(v["directory"], "presets/nemochonk-loom-b46a5dc6b534")
            self.assertEqual(v["minimumVersion"], "0.24.2")
            self.assertEqual(v["weightsGiB"], 61.01)
            self.assertEqual(v["draft_default"]["minimumVersion"], "0.24.2")
            self.assertEqual(v["draft_default"]["weightsGiB"], 61.01)
            self.assertEqual(
                v["vision"],
                "presets/nemochonk-loom-b46a5dc6b534/parameter/vision.safetensors",
            )
            self.assertTrue(v["loom"] and v["bundle"])
            self.assertEqual(v["localCheckpoint"], v["directory"])
            self.assertEqual(v["files"], v["bundleFiles"])
            self.assertEqual(len(v["bundleFiles"]), 72)
            urls = [f for f in v["bundleFiles"] if "url" in f]
            assets = [f for f in v["bundleFiles"] if "asset" in f]
            hf = [
                f for f in v["bundleFiles"]
                if "url" not in f and "asset" not in f
            ]
            self.assertEqual((len(urls), len(assets), len(hf)), (52, 1, 19))
            nemo_commit = "15cab78af51b40c09f8ea83d69d24c9db6053f4d"
            nemo_prefix = (
                f"https://raw.githubusercontent.com/peonist-ai/textiles/{nemo_commit}"
                "/programs/Quat3rnion/nemochonk/"
            )
            self.assertTrue(all(f["url"].startswith(nemo_prefix) for f in urls))
            self.assertFalse(any(f["name"] == "model.json" for f in urls))
            self.assertTrue(any(f["name"] == "program/llm.loom" for f in urls))
            self.assertTrue(any(f["name"] == "weights.loom" for f in urls))
            asset = assets[0]
            self.assertEqual(asset["name"], "model.json")
            self.assertEqual(asset["asset"], "nemochonk-loom-b46a5dc6-model.json")
            asset_path = ROOT / "assets" / "halogen-assets" / asset["asset"]
            self.assertTrue(asset_path.is_file(), asset_path)
            asset_bytes = asset_path.read_bytes()
            self.assertEqual(asset["size"], len(asset_bytes))
            self.assertEqual(asset["sha256"], hashlib.sha256(asset_bytes).hexdigest())
            model = json.loads(asset_bytes)
            self.assertEqual(model["model"]["name"], "NemoChonk Nano 95B-A7B Preview (abliterated)")
            self.assertEqual(model["origins"]["prepared"]["repository"], v["repository"])
            self.assertEqual(model["origins"]["prepared"]["revision"], v["revision"])
            self.assertEqual(
                model["origins"]["checkpoint"]["repository"],
                "Quat3rnion/NemoChonk-Nano-95B-A7B-Preview-abliterated",
            )
            self.assertEqual(
                model["origins"]["checkpoint"]["revision"],
                "945f590642a107e70afecc58303282876cf4a112",
            )
            self.assertEqual(
                model["origins"]["prepared_abliterated"]["revision"], v["revision"]
            )
            self.assertEqual(
                model["variants"]["native"]["services"]["chat"]["parameters"]["model"]["origin"],
                "@prepared/",
            )
            self.assertEqual(model["presets"]["chat"]["execution"]["rows"], 8)
            hf_names = {f["name"] for f in hf}
            self.assertEqual(len(hf_names), 19)
            self.assertIn("parameter/q4_tiny.safetensors", hf_names)
            self.assertIn("parameter/vision.safetensors", hf_names)
            self.assertFalse(
                any(
                    name.endswith("draftq.safetensors") or name.startswith("parameter/q4_layers_")
                    for name in hf_names
                )
            )
            self.assertEqual(sum(f["size"] for f in hf), 65511073470)
            vision = next(f for f in hf if f["name"] == "parameter/vision.safetensors")
            self.assertTrue(vision["sha256"].startswith("34e86f28"))
            for entry in v["bundleFiles"]:
                self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")
                self.assertGreater(entry["size"], 0)
            nemo_variants.append(v)
        self.assertEqual(nemo_variants[0]["directory"], nemo_variants[1]["directory"])
        self.assertEqual(nemo_variants[0]["bundleFiles"], nemo_variants[1]["bundleFiles"])

    def test_new_loom_launch_specs_and_text_only_vq13(self) -> None:
        repo = self.catalog["image_repo"]
        local_images = [f"{repo}:0.24.2"]
        with tempfile.TemporaryDirectory(prefix="brlauncher-loom-spec-") as tmp:
            model_dir = Path(tmp)
            vq = core.halogen_launch_spec(
                "deepseek-v41-flash-loom",
                self.cfg,
                catalog=self.catalog,
                model_dir=model_dir,
                local_images=local_images,
            )
            self.assertEqual(vq["image"], f"{repo}:0.24.2")
            self.assertTrue(vq["args"], vq["image_error"])
            self.assertIn("HALOGEN_LOOM_PRESET=chat", vq["args"])
            self.assertIn("HALOGEN_LOOM_MODE=native", vq["args"])
            self.assertIn("HALOGEN_KV_SLOTS=4", vq["args"])
            self.assertIn("HALOGEN_MAX_TOKENS_DEFAULT=8192", vq["args"])
            self.assertIn("HALOGEN_MAX_TOKENS_CAP=65536", vq["args"])
            vq_plan = core.loom_preset_package_plan(self.catalog["variants"]["deepseek-v41-flash-loom"])
            self.assertIn(
                f"HALOGEN_CHECKPOINT=/models/{vq_plan['derived_checkpoint']}",
                vq["args"],
            )
            self.assertFalse(any(str(a).startswith("HALOGEN_TOKENIZER=") for a in vq["args"]))
            self.assertEqual(vq["estimate"]["weights_gib"], 100.56)
            self.assertEqual(vq["estimate"]["slots"], 4)
            self.assertEqual(vq["estimate"]["context"], 1048576)
            self.assertEqual(vq["estimate"]["pool_positions"], 1048576)
            self.assertEqual(vq["max_tok"], 8192)
            self.assertEqual(vq["prefill_capacity"], 2048)
            self.assertEqual(vq["prefill_max_tok"], 2048)
            self.assertEqual(vq["estimate"]["kv_gib"], 1.6)
            self.assertEqual(vq["estimate"]["working_gib"], 1.36)
            self.assertAlmostEqual(vq["estimate"]["total_gib"], 103.52, delta=0.05)
            self.assertFalse(vq["vision"])
            self.assertFalse(vq["status"]["vision"])

            nemo = core.halogen_launch_spec(
                "nemochonk-loom-4slot",
                self.cfg,
                catalog=self.catalog,
                model_dir=model_dir,
                local_images=local_images,
            )
            self.assertEqual(nemo["image"], f"{repo}:0.24.2")
            self.assertIn("HALOGEN_KV_SLOTS=4", nemo["args"])
            self.assertEqual(nemo["estimate"]["weights_gib"], 61.01)
            self.assertFalse(nemo["status"]["vision"])
            one = core.halogen_launch_spec(
                "nemochonk-loom-1slot",
                self.cfg,
                catalog=self.catalog,
                model_dir=model_dir,
                local_images=local_images,
            )
            self.assertIn("HALOGEN_KV_SLOTS=1", one["args"])

    def test_johnlocke_v2_estimate(self) -> None:
        spec = core.halogen_launch_spec(
            "johnlocke-huihui-qwen3.8-flash-next-abliterated-v2", self.cfg, catalog=self.catalog
        )
        self.assertAlmostEqual(spec["estimate"]["total_gib"], 98.63, delta=0.05)


class GufoTests(unittest.TestCase):
    def setUp(self) -> None:
        import brlauncher_gufo as gufo_mod

        self.gufo = gufo_mod
        self.cfg = copy.deepcopy(core.default_config())
        self.catalog = gufo_mod.load_catalog()

    def test_catalog_has_all_official_presets(self) -> None:
        variants = self.catalog["variants"]
        self.assertEqual(len(variants), 23)
        expected = {
            "clef-2-q4", "clef-2-q8", "deepseek41", "deepseek41-q2", "deepseek41-q4",
            "deepseek41-1017", "embeddinggemma-2", "inkling-2-mini", "minimax-h3",
            "nemochonk-nano-95b-a7b-q4", "qwen27-q4", "qwen27-q8", "qwen3-asr",
            "qwen3-reranker-0.6b", "qwen3-tts", "flash-next-q4", "qwen4-35b-a3b-q4",
            "qwen4-35b-a3b-q8", "qwen-image-2.1", "qwen-image-2.1-turbo", "yue2-3b",
            "yue2-3b-legacy", "minicpm-o-5_5-uncensored-q4_k_m",
        }
        self.assertEqual(set(variants), expected)
        self.assertEqual(self.catalog["image_repo"], "ghcr.io/gufo-org/toolboxes/gufo-runtime")
        self.assertEqual(self.catalog["image_tag"], "0.46.0")
        self.assertEqual(self.catalog["source_commit"], "bfb658d4fc406042e2bac270613df935a41678f9")
        for key, variant in variants.items():
            self.assertEqual(variant["files"], variant["bundleFiles"])
            self.assertEqual(variant["minimumVersion"], "0.46.0")
            self.assertTrue(variant["bundle"])
            self.assertGreater(len(variant["bundleFiles"]), 0)
            for entry in variant["bundleFiles"]:
                self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")
                self.assertGreater(entry["size"], 0)
                self.assertTrue(entry.get("repository"))
                self.assertRegex(entry.get("revision") or "", r"^[0-9a-f]{40}$")
        # yue2 has two HF repositories with overlapping file names: the catalog
        # must prefix them by component to avoid duplicate bundleFiles names.
        yue = variants["yue2-3b"]
        self.assertEqual(yue["components"]["weights"]["entry"], "weights")
        self.assertEqual(yue["components"]["vae"]["entry"], "vae")
        names = [entry["name"] for entry in yue["bundleFiles"]]
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue(any(name.startswith("weights/") for name in names))
        self.assertTrue(any(name.startswith("vae/") for name in names))

    def test_download_plan_and_status(self) -> None:
        plan = self.gufo.download_plan("qwen3-reranker-0.6b", self.catalog, cfg=self.cfg)
        self.assertEqual(plan["files_total"], 8)
        self.assertEqual(plan["files_pending"], 8)
        self.assertEqual(plan["bytes_total"], 1207471008)
        self.assertFalse(plan["ready"])
        status = self.gufo.weight_status("qwen3-reranker-0.6b", self.catalog, cfg=self.cfg)
        self.assertFalse(status["ready"])
        self.assertEqual(len(status["missing"]), 8)
        self.assertTrue(status["downloadable"])
        self.assertTrue(status["launchable"])

    def test_launch_spec_text_model(self) -> None:
        with mock.patch.object(self.gufo, "local_image_refs", return_value=[]):
            spec = self.gufo.launch_spec("qwen3-reranker-0.6b", self.cfg)
        self.assertEqual(spec["image"], "ghcr.io/gufo-org/toolboxes/gufo-runtime:0.46.0")
        self.assertIn("absente", spec["image_error"])
        args = spec["args"]
        self.assertIn("gufo", args)
        self.assertIn("serve", args)
        self.assertIn("rerank", args)
        self.assertIn("--model", args)
        self.assertIn("/models/qwen3-reranker-0.6b", args)
        self.assertIn("--no-download", args)
        self.assertIn("--served-model-name", args)
        self.assertIn("qwen3-reranker-0.6b", args)
        self.assertIn("--host", args)
        self.assertIn("0.0.0.0", args)
        self.assertIn("--port", args)
        self.assertIn("8080", args)

    def test_launch_spec_components(self) -> None:
        with mock.patch.object(self.gufo, "local_image_refs", return_value=[]):
            deep = self.gufo.launch_spec("deepseek41", self.cfg)
            args = deep["args"]
            self.assertIn("--dspark-model", args)
            self.assertIn("--mmproj", args)
            self.assertTrue(any(str(a).startswith("/models/deepseek41/") for a in args))
            yue = self.gufo.launch_spec("yue2-3b", self.cfg)
            yargs = yue["args"]
            self.assertIn("audio-generation", yargs)
            self.assertIn("--vae-model", yargs)
            self.assertIn("/models/yue2-3b/vae", yargs)
            self.assertIn("/models/yue2-3b/weights", yargs)
            minimax = self.gufo.launch_spec("minimax-h3", self.cfg)
            self.assertIn("video", minimax["args"])
            self.assertIn("/models/minimax-h3", minimax["args"])

    def test_omni_spec_requires_binary(self) -> None:
        with mock.patch.object(self.gufo, "omni_binary", return_value=""):
            spec = self.gufo.omni_launch_spec("minicpm-o-5_5-uncensored-q4_k_m", self.cfg)
        self.assertIn("llama-omni-server introuvable", spec["image_error"])
        self.assertEqual(spec["args"], [])
        self.assertFalse(spec["status"]["launchable"])

    def test_start_prefixes_podman(self) -> None:
        spec = {
            "key": "deepseek41",
            "label": "DeepSeek",
            "image": "ghcr.io/gufo-org/toolboxes/gufo-runtime:0.46.0",
            "image_error": "",
            "api_port": 8744,
            "container_name": "blackriver-launcher-gufo",
            "args": ["run", "-d", "--name", "blackriver-launcher-gufo"],
        }
        with mock.patch.object(self.gufo, "launch_spec", return_value=spec), \
                mock.patch.object(self.gufo, "status", return_value={"owned": False, "running": False}), \
                mock.patch.object(core, "port_in_use", return_value=False), \
                mock.patch.object(core, "guard_blockers", return_value=[]), \
                mock.patch.object(core, "run_cmd", return_value={"code": 0, "stdout": "abc123\n", "stderr": ""}) as run_cmd, \
                mock.patch.object(core, "write_state"):
            result = self.gufo.start("deepseek41", self.cfg)
        self.assertTrue(result["ok"])
        args = run_cmd.call_args[0][0]
        self.assertEqual(args[0], "podman")
        self.assertEqual(args[1], "run")

    def test_dsh_models(self) -> None:
        gufo_models, omni_models = self.gufo.dsh_models(self.cfg)
        self.assertEqual(len(gufo_models), 22)
        self.assertEqual(len(omni_models), 1)
        self.assertEqual(omni_models[0]["id"], "minicpm-o-5_5-uncensored-q4_k_m")
        self.assertIn("audio", omni_models[0]["input"])
        self.assertIn("image", omni_models[0]["input"])

    def test_gateway_routes_include_gufo_and_omni(self) -> None:
        import brlauncher_gateway as gateway

        routes = gateway.build_routes(self.cfg)
        self.assertIn("deepseek41", routes)
        self.assertEqual(routes["deepseek41"].engine, "gufo")
        self.assertIn("minicpm-o-5_5-uncensored-q4_k_m", routes)
        self.assertEqual(routes["minicpm-o-5_5-uncensored-q4_k_m"].engine, "omni")
        supervisor = gateway.GatewaySupervisor(self.cfg, adopt=False, adopt_lease=False)
        models = supervisor.list_models(refresh=False)
        ids = {model["id"] for model in models["data"]}
        self.assertIn("deepseek41", ids)
        self.assertIn("minicpm-o-5_5-uncensored-q4_k_m", ids)

    def test_cli_list_and_download_dry_run(self) -> None:
        listed = subprocess.run(
            [sys.executable, str(ROOT / "brlauncher"), "gufo", "list", "--json"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(listed.returncode, 0, listed.stderr)
        payload = json.loads(listed.stdout)
        self.assertEqual(len(payload), 23)
        dry = subprocess.run(
            [
                sys.executable, str(ROOT / "brlauncher"), "gufo", "download",
                "qwen3-reranker-0.6b", "--dry-run",
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertIn("Plan de téléchargement", dry.stdout)
        self.assertIn("qwen3-reranker-0.6b", dry.stdout)

    def test_update_check_mocked(self) -> None:
        image = "ghcr.io/gufo-org/toolboxes/gufo-runtime:0.46.0"
        with mock.patch.object(self.gufo, "latest_version", return_value="0.46.0"), \
                mock.patch.object(self.gufo, "local_image_refs", return_value=[image]):
            check = self.gufo.check_update(self.cfg, self.catalog)
        self.assertFalse(check["updateAvailable"])
        self.assertTrue(check["imageInstalled"])
        self.assertTrue(check["latestImageInstalled"])
        plan = self.gufo.update_plan(check, self.catalog)
        self.assertEqual(plan["status"], "current")


class LoomDerivedPresetTests(unittest.TestCase):
    repo = "ghcr.io/peonist-ai/halogen-flash-server"

    def setUp(self) -> None:
        self.cfg = copy.deepcopy(core.default_config())
        self.cfg["halogen"]["vision"] = True

    def _entry(self, name: str, data: bytes, *, url: str | None = None) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "name": name,
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        if url:
            entry["url"] = url
        return entry

    def _build_fixture(self, tmp: Path) -> tuple[Path, dict[str, Any], dict[str, Any]]:
        model_dir = tmp / "models"
        directory = "presets/demo-loom"
        base_doc = {
            "schema_version": 1,
            "model": {"id": "demo/loom", "name": "Demo Loom"},
            "origins": {
                "prepared": {
                    "kind": "hf",
                    "repository": "owner/demo-loom",
                    "revision": "a" * 40,
                }
            },
            "services": {"chat": {"kind": "text", "version": 1}},
            "programs": {"source": {"inputs": ["program/prepare.loom", "weights.loom", "llm_config.json"]}},
            "variants": {"native": {"services": {"chat": {"programs": ["source"]}}}},
            "presets": {
                "chat": {
                    "service": "chat",
                    "variant": "native",
                    "programs": "source",
                    "execution": {
                        "rows": 4,
                        "max_sessions": 4,
                        "context_capacity": 65536,
                        "prefill_capacity": 2048,
                        "max_tokens": 8192,
                        "prefix_cache_capacity": 2,
                        "session_cache_capacity": 0,
                        "draft_depth": 5,
                    },
                }
            },
        }
        source_model = (json.dumps(base_doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        files = {
            "model.json": source_model,
            "program/llm.loom": b"demo loom program",
            "program/prepare.loom": b"demo prepare",
            "llm_config.json": b'{"llm":{"logits":false}}\n',
            "weights.loom": b"demo weights manifest",
            "tokenizer.json": b'{"version":1}\n',
            "README.md": b"demo readme\n",
            "packing/pack.json": b"{}\n",
        }
        entries = []
        for name, data in files.items():
            path = model_dir / directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            entry = self._entry(name, data, url=f"https://example.test/{name}")
            entries.append(entry)
            core._write_bundle_receipt(path, entry, entry["url"])
        # Entrée de premier niveau hors bundle : elle doit aussi être liée.
        (model_dir / directory / "NOTICE.txt").write_text("notice\n", encoding="utf-8")
        variant = {
            "id": "demo-loom",
            "label": "Demo Loom",
            "directory": directory,
            "geometry": "loom",
            "loom": True,
            "bundle": True,
            "repository": "owner/demo-loom",
            "revision": "a" * 40,
            "localCheckpoint": directory,
            "tokenizerDirectory": "",
            "nativeContext": 1048576,
            "loomSlots": 4,
            "minimumVersion": "0.26.0",
            "weightsGiB": 1.0,
            "loomArenaGiB": 1.6,
            "loomCarryGiB": 0.14,
            "loomPresetOverride": {
                "preset": "chat",
                "execution": {
                    "rows": 4,
                    "max_sessions": 4,
                    "context_capacity": 1048576,
                    "prefill_capacity": 2048,
                    "max_tokens": 8192,
                    "prefix_cache_capacity": 2,
                    "session_cache_capacity": 0,
                    "draft_depth": 5,
                },
            },
            "draft_default": {
                "choice": "default",
                "choices": ["default"],
                "supported": False,
                "label": "Package-managed",
                "minimumVersion": "0.26.0",
                "weightsGiB": 1.0,
                "head": None,
                "path": "",
                "overlay": "",
                "environment": {},
                "bundle": None,
            },
            "bundleFiles": entries,
        }
        catalog = {
            "image_repo": self.repo,
            "flash_plan": {},
            "variants": {"demo-loom": variant},
        }
        return model_dir, catalog, base_doc

    def test_derived_package_materialization_and_conflicts(self) -> None:
        cfg = copy.deepcopy(core.default_config())
        cfg["halogen"]["vision"] = True
        with tempfile.TemporaryDirectory(prefix="brlauncher-derived-") as tmp:
            model_dir, catalog, _base_doc = self._build_fixture(Path(tmp))
            variant = catalog["variants"]["demo-loom"]
            plan = core.loom_preset_package_plan(variant)
            self.assertIsNotNone(plan)
            assert plan is not None
            self.assertIn(plan["digest"][:16], plan["derived_checkpoint"])
            self.assertIn("ctx1048576", plan["derived_checkpoint"])
            source_model = model_dir / variant["directory"] / "model.json"
            source_before = source_model.read_bytes()
            source_receipt = Path(str(source_model) + ".verified.json")
            source_receipt_before = source_receipt.read_bytes()

            status = core.halogen_weight_status("demo-loom", catalog, model_dir)
            self.assertTrue(status["ready"], status)
            self.assertEqual(status["problems"], [])
            self.assertEqual(status["preset_override"]["state"], "pending")
            derived = model_dir / plan["derived_checkpoint"]
            self.assertFalse(derived.exists())

            spec = core.halogen_launch_spec(
                "demo-loom",
                cfg,
                overrides={"vision": True},
                catalog=catalog,
                model_dir=model_dir,
                local_images=[f"{self.repo}:0.26.0"],
            )
            self.assertEqual(spec["context"], 1048576)
            self.assertEqual(spec["pool"], 1048576)
            self.assertEqual(spec["slots"], 4)
            self.assertEqual(spec["max_tok"], 8192)
            self.assertEqual(spec["prefill_capacity"], 2048)
            self.assertEqual(spec["prefill_max_tok"], 2048)
            self.assertFalse(spec["vision"])
            self.assertIn(
                f"HALOGEN_CHECKPOINT=/models/{plan['derived_checkpoint']}",
                spec["args"],
            )
            self.assertIn("HALOGEN_LOOM_PRESET=chat", spec["args"])
            self.assertIn("HALOGEN_MAX_TOKENS_DEFAULT=8192", spec["args"])
            self.assertIn("HALOGEN_MAX_TOKENS_CAP=65536", spec["args"])
            self.assertEqual(spec["estimate"]["kv_gib"], 1.6)
            self.assertEqual(spec["estimate"]["working_gib"], 0.14)
            self.assertEqual(spec["estimate"]["context"], 1048576)
            self.assertEqual(spec["estimate"]["prefill_capacity"], 2048)
            self.assertFalse(derived.exists())

            result = core.materialize_loom_preset_package(
                "demo-loom", catalog=catalog, model_dir=model_dir
            )
            self.assertTrue(result["ok"])
            self.assertTrue(result["materialized"])
            self.assertFalse(result["reused"])
            self.assertEqual(derived, model_dir / plan["derived_checkpoint"])
            self.assertEqual(source_model.read_bytes(), source_before)
            # Le reçu source reste intact et n'est pas recopié dans le dérivé.
            self.assertEqual(source_receipt.read_bytes(), source_receipt_before)
            derived_doc = json.loads((derived / "model.json").read_text(encoding="utf-8"))
            execution = derived_doc["presets"]["chat"]["execution"]
            self.assertEqual(execution["context_capacity"], 1048576)
            self.assertEqual(execution["prefill_capacity"], 2048)
            self.assertEqual(execution["max_tokens"], 8192)
            self.assertEqual(execution["rows"], 4)
            self.assertEqual(execution["max_sessions"], 4)
            self.assertEqual(execution["draft_depth"], 5)
            self.assertEqual(derived_doc["model"]["name"], "Demo Loom")
            self.assertEqual(derived_doc["presets"]["chat"]["programs"], "source")
            expected_links = {
                "program",
                "llm_config.json",
                "weights.loom",
                "tokenizer.json",
                "README.md",
                "packing",
                "NOTICE.txt",
            }
            self.assertEqual(set(os.listdir(derived)), expected_links | {"model.json"})
            self.assertFalse((derived / "model.json").is_symlink())
            self.assertFalse((derived / "tokenizer_config.json").exists())
            self.assertFalse(
                any(name.endswith(".verified.json") for name in os.listdir(derived))
            )
            for name in expected_links:
                link = derived / name
                self.assertTrue(link.is_symlink(), name)
                self.assertEqual(os.readlink(link), f"../demo-loom/{name}")
            self.assertEqual((derived / "program" / "llm.loom").read_bytes(), b"demo loom program")

            status = core.halogen_weight_status("demo-loom", catalog, model_dir)
            self.assertTrue(status["ready"])
            self.assertEqual(status["preset_override"]["state"], "ready")
            again = core.materialize_loom_preset_package(
                "demo-loom", catalog=catalog, model_dir=model_dir
            )
            self.assertFalse(again["materialized"])
            self.assertTrue(again["reused"])

            # Un model.json dérivé altéré est signalé et jamais écrasé.
            tampered = b'{"tampered": true}\n'
            (derived / "model.json").write_bytes(tampered)
            status = core.halogen_weight_status("demo-loom", catalog, model_dir)
            self.assertFalse(status["ready"])
            self.assertEqual(status["preset_override"]["state"], "conflict")
            self.assertTrue(any("préservé" in item for item in status["problems"]))
            with self.assertRaises(core.LauncherError):
                core.materialize_loom_preset_package(
                    "demo-loom", catalog=catalog, model_dir=model_dir
                )
            self.assertEqual((derived / "model.json").read_bytes(), tampered)

            # Une entrée inattendue (ex. tokenizer_config.json) bloque aussi.
            for child in derived.iterdir():
                child.unlink()
            derived.rmdir()
            core.materialize_loom_preset_package(
                "demo-loom", catalog=catalog, model_dir=model_dir
            )
            (derived / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            status = core.halogen_weight_status("demo-loom", catalog, model_dir)
            self.assertFalse(status["ready"])
            self.assertEqual(status["preset_override"]["state"], "conflict")
            with self.assertRaises(core.LauncherError):
                core.materialize_loom_preset_package(
                    "demo-loom", catalog=catalog, model_dir=model_dir
                )
            self.assertTrue((derived / "tokenizer_config.json").exists())

            # Un lien remplacé par un répertoire ordinaire est refusé.
            for child in derived.iterdir():
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child)
                else:
                    child.unlink()
            derived.rmdir()
            core.materialize_loom_preset_package(
                "demo-loom", catalog=catalog, model_dir=model_dir
            )
            (derived / "program").unlink()
            (derived / "program").mkdir()
            status = core.halogen_weight_status("demo-loom", catalog, model_dir)
            self.assertFalse(status["ready"])
            with self.assertRaises(core.LauncherError):
                core.materialize_loom_preset_package(
                    "demo-loom", catalog=catalog, model_dir=model_dir
                )
            self.assertTrue((derived / "program").is_dir())

    def test_invalid_override_is_reported_without_breaking_status(self) -> None:
        with tempfile.TemporaryDirectory(prefix="brlauncher-derived-bad-") as tmp:
            model_dir, catalog, _base_doc = self._build_fixture(Path(tmp))
            variant = catalog["variants"]["demo-loom"]
            variant["loomPresetOverride"]["execution"]["prefill_capacity"] = 8192
            status = core.halogen_weight_status("demo-loom", catalog, model_dir)
            self.assertFalse(status["ready"])
            self.assertEqual(status["preset_override"]["state"], "invalid")
            self.assertTrue(
                any("hors bornes" in item for item in status["problems"]),
                status["problems"],
            )
            with self.assertRaises(core.LauncherError):
                core.halogen_launch_spec(
                    "demo-loom",
                    self.cfg,
                    catalog=catalog,
                    model_dir=model_dir,
                    local_images=[f"{self.repo}:0.26.0"],
                )

    def test_cli_plan_prints_loom_capacity_output_and_derived_package(self) -> None:
        loader = importlib.machinery.SourceFileLoader(
            "brlauncher_cli_loom_plan_test", str(ROOT / "brlauncher")
        )
        spec_module = importlib.util.spec_from_loader(loader.name, loader)
        assert spec_module is not None
        cli = importlib.util.module_from_spec(spec_module)
        loader.exec_module(cli)
        with tempfile.TemporaryDirectory(prefix="brlauncher-derived-cli-") as tmp:
            model_dir, catalog, _base_doc = self._build_fixture(Path(tmp))
            variant = catalog["variants"]["demo-loom"]
            plan = core.loom_preset_package_plan(variant)
            assert plan is not None
            spec = core.halogen_launch_spec(
                "demo-loom",
                self.cfg,
                overrides={"vision": True},
                catalog=catalog,
                model_dir=model_dir,
                local_images=[f"{self.repo}:0.26.0"],
            )
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                cli._print_halogen_plan(spec, [])
            text = out.getvalue()
            self.assertIn(
                "Contexte      : 1048576 (1m) | slots KV : 4 | pool KV : 1048576",
                text,
            )
            self.assertIn("vision : non", text)
            self.assertIn(
                "Prefill Loom  : capacité 2048 | sortie max : 8192",
                text,
            )
            self.assertIn(
                f"Paquet Loom   : {plan['derived_checkpoint']} "
                "(preset chat, override dérivé : à matérialiser au démarrage)",
                text,
            )
            core.materialize_loom_preset_package(
                "demo-loom", catalog=catalog, model_dir=model_dir
            )
            spec = core.halogen_launch_spec(
                "demo-loom",
                self.cfg,
                catalog=catalog,
                model_dir=model_dir,
                local_images=[f"{self.repo}:0.26.0"],
            )
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                cli._print_halogen_plan(spec, [])
            self.assertIn("override dérivé : prêt)", out.getvalue())

    def test_start_halogen_materializes_derived_package_before_podman(self) -> None:
        with tempfile.TemporaryDirectory(prefix="brlauncher-derived-start-") as tmp:
            tmp_path = Path(tmp)
            model_dir, catalog, _base_doc = self._build_fixture(tmp_path)
            plan = core.loom_preset_package_plan(catalog["variants"]["demo-loom"])
            assert plan is not None
            derived = model_dir / plan["derived_checkpoint"]
            calls: list[list[str]] = []
            existed_at_run: list[bool] = []

            def fake_run(cmd: list[str], **kwargs: Any) -> dict[str, Any]:
                calls.append(cmd)
                existed_at_run.append((derived / "model.json").is_file())
                return {"code": 0, "stdout": "cid1234567890ab\n", "stderr": "", "timed_out": False}

            inspect_info = {
                "Id": "cid1234567890abcdef",
                "Name": "/blackriver-launcher-halogen",
                "Config": {
                    "Image": f"{self.repo}:0.26.0",
                    "Labels": {
                        core.LAUNCHER_LABEL_KEY: core.LAUNCHER_LABEL_VALUE,
                        core.VARIANT_LABEL_KEY: "demo-loom",
                    },
                },
                "State": {"Running": True, "Status": "running"},
            }
            with mock.patch.object(core, "port_in_use", return_value=False), \
                    mock.patch.object(
                        core,
                        "halogen_status",
                        return_value={
                            "owned": False,
                            "running": False,
                            "exists": False,
                            "container_name": "blackriver-launcher-halogen",
                            "record": None,
                        },
                    ), \
                    mock.patch.object(core, "guard_blockers", return_value=[]), \
                    mock.patch.object(core, "write_state") as write_state, \
                    mock.patch.object(core, "run_cmd", side_effect=fake_run), \
                    mock.patch.object(core, "podman_inspect", return_value=inspect_info):
                result = core.start_halogen(
                    "demo-loom",
                    self.cfg,
                    catalog=catalog,
                    model_dir=model_dir,
                    local_images=[f"{self.repo}:0.26.0"],
                    require_ready=True,
                )
            self.assertEqual(len(calls), 1)
            self.assertTrue(existed_at_run[0])
            self.assertIn(
                f"HALOGEN_CHECKPOINT=/models/{plan['derived_checkpoint']}",
                calls[0],
            )
            record = result["record"]
            self.assertEqual(record["context"], 1048576)
            self.assertEqual(record["prefill_capacity"], 2048)
            self.assertEqual(record["max_tok"], 8192)
            self.assertEqual(record["derived_checkpoint"], plan["derived_checkpoint"])
            write_state.assert_called_once()


class HalogenDownloaderTests(unittest.TestCase):
    REV = "a" * 40

    class FakeResponse:
        def __init__(
            self,
            status: int,
            body: bytes,
            headers: dict[str, str] | None = None,
            *,
            error_after_reads: int | None = None,
            on_read: Any = None,
        ) -> None:
            self.status = status
            self._body = body
            self._pos = 0
            self.headers = headers or {}
            self._error_after_reads = error_after_reads
            self._on_read = on_read
            self._reads = 0
            self.closed = False

        def read(self, size: int = -1) -> bytes:
            if self._error_after_reads is not None and self._reads >= self._error_after_reads:
                raise OSError("connexion coupée")
            if self._on_read is not None:
                self._on_read(self._reads)
            self._reads += 1
            if self._pos >= len(self._body):
                return b""
            if size is None or size < 0:
                size = len(self._body) - self._pos
            chunk = self._body[self._pos:self._pos + size]
            self._pos += len(chunk)
            return chunk

        def close(self) -> None:
            self.closed = True

    @staticmethod
    def _sha(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def _entry(self, name: str, data: bytes, **extra: Any) -> dict[str, Any]:
        return {"name": name, "size": len(data), "sha256": self._sha(data), **extra}

    def _variant(
        self,
        key: str,
        directory: str,
        files: list[dict[str, Any]],
        **extra: Any,
    ) -> dict[str, Any]:
        variant = {
            "id": key,
            "label": f"Variante {key}",
            "directory": directory,
            "bundle": True,
            "repository": "owner/repo",
            "revision": self.REV,
            "bundleFiles": files,
        }
        variant.update(extra)
        return variant

    @staticmethod
    def _catalog(*variants: dict[str, Any]) -> dict[str, Any]:
        return {
            "flash_plan": {},
            "variants": {variant["id"]: variant for variant in variants},
        }

    def _assert_requires_no_network(self, opener_calls: list[Any]) -> None:
        self.assertEqual(opener_calls, [])

    def test_bundle_sources_contract_and_rejections(self) -> None:
        variant = self._variant(
            "alpha", "presets/alpha", [], repository="owner/repo", revision="b" * 40
        )
        entry = {"name": "sub/file.bin", "size": 1, "sha256": "0" * 64}

        src = core.halogen_bundle_source(entry, variant)
        self.assertEqual(src["source"], "huggingface")
        self.assertEqual(
            src["url"],
            f"https://huggingface.co/owner/repo/resolve/{'b' * 40}/sub/file.bin",
        )
        self.assertIsNone(src["asset"])

        unicode_src = core.halogen_bundle_source(
            {**entry, "name": "parameter/é space.bin"}, variant
        )
        self.assertEqual(
            unicode_src["url"],
            f"https://huggingface.co/owner/repo/resolve/{'b' * 40}/parameter/%C3%A9%20space.bin",
        )

        url_src = core.halogen_bundle_source(
            {**entry, "url": "https://example.test/files/file.bin"}, variant
        )
        self.assertEqual(url_src["source"], "url")
        self.assertEqual(url_src["url"], "https://example.test/files/file.bin")
        raw_ok = core.halogen_bundle_source(
            {
                **entry,
                "url": (
                    "https://raw.githubusercontent.com/peonist-ai/textiles/"
                    f"{self.REV}/programs/model.json"
                ),
            },
            variant,
        )
        self.assertEqual(raw_ok["source"], "url")

        asset_src = core.halogen_bundle_source(
            {**entry, "asset": "nemochonk-loom-b46a5dc6-model.json"}, variant
        )
        self.assertEqual(asset_src["source"], "asset")
        self.assertEqual(
            asset_src["url"],
            "asset:assets/halogen-assets/nemochonk-loom-b46a5dc6-model.json",
        )
        self.assertEqual(
            asset_src["asset"],
            core.halogen_assets_dir() / "nemochonk-loom-b46a5dc6-model.json",
        )

        rejected = [
            (
                {**entry, "url": "https://example.test/x", "asset": "model.json"},
                "à la fois url et asset",
            ),
            ({**entry, "url": "http://example.test/x"}, "HTTPS"),
            ({**entry, "url": "https://user:pass@example.test/x"}, "HTTPS"),
            (
                {
                    **entry,
                    "url": "https://raw.githubusercontent.com/owner/repo/main/file.bin",
                },
                "épinglée",
            ),
            ({**entry, "asset": "../evil"}, "Nom d'asset invalide"),
            ({**entry, "asset": ".hidden"}, "Nom d'asset invalide"),
            ({**entry, "asset": "sub/model.json"}, "Nom d'asset invalide"),
        ]
        for bad_entry, expected in rejected:
            with self.assertRaises(core.LauncherError) as ctx:
                core.halogen_bundle_source(bad_entry, variant)
            self.assertIn(expected, str(ctx.exception), bad_entry)

        with self.assertRaises(core.LauncherError) as ctx:
            core.halogen_bundle_source(
                entry,
                {**variant, "repository": ""},
            )
        self.assertIn("Dépôt Hugging Face invalide", str(ctx.exception))
        with self.assertRaises(core.LauncherError) as ctx:
            core.halogen_bundle_source(entry, {**variant, "revision": "main"})
        self.assertIn("Révision Hugging Face non épinglée", str(ctx.exception))

        contract = core._bundle_file_contract(entry, variant)
        self.assertEqual(contract["name"], "sub/file.bin")
        for bad_contract in (
            {**entry, "name": "../escape"},
            {**entry, "name": "/absolute"},
            {**entry, "name": "a//b"},
            {**entry, "size": True},
            {**entry, "size": "26"},
            {**entry, "size": 26.5},
            {**entry, "size": 0},
            {**entry, "size": -1},
            {**entry, "sha256": "0" * 63},
            {**entry, "sha256": "A" * 64},
        ):
            with self.assertRaises(core.LauncherError):
                core._bundle_file_contract(bad_contract, variant)

    def test_real_packaged_asset_install_and_bad_asset_preserved(self) -> None:
        source = ROOT / "assets" / "halogen-assets" / "nemochonk-loom-b46a5dc6-model.json"
        asset_bytes = source.read_bytes()
        self.assertEqual(
            self._sha(asset_bytes),
            "48aa967aaf91a6ad1892e895b3d4c07776c7b4110c1031959090fcaf0fc73eaf",
        )
        entry = {
            "name": "model.json",
            "size": len(asset_bytes),
            "sha256": self._sha(asset_bytes),
            "asset": "nemochonk-loom-b46a5dc6-model.json",
        }
        variant = self._variant("asset-demo", "presets/asset-demo", [entry])
        catalog = self._catalog(variant)

        with tempfile.TemporaryDirectory(prefix="brlauncher-asset-") as tmp:
            tmp_path = Path(tmp)
            home = tmp_path / "home"
            assets = home / "assets" / "halogen-assets"
            assets.mkdir(parents=True)
            (assets / entry["asset"]).write_bytes(asset_bytes)
            model_dir = tmp_path / "models"
            with mock.patch.dict(os.environ, {"BRLAUNCHER_HOME": str(home)}):
                plan = core.halogen_download_plan("asset-demo", catalog, model_dir)
                planned = plan["entries"][0]
                self.assertEqual(planned["source"], "asset")
                self.assertEqual(
                    planned["url"],
                    "asset:assets/halogen-assets/nemochonk-loom-b46a5dc6-model.json",
                )
                self.assertEqual(planned["state"], "missing")

                def forbidden_opener(*_args: Any) -> Any:
                    raise AssertionError("aucun accès réseau attendu pour un asset local")

                result = core.HalogenDownloadTask(
                    "asset-demo",
                    catalog=catalog,
                    model_dir=model_dir,
                    allow_download=True,
                    open_url=forbidden_opener,
                ).run()
            self.assertTrue(result["ok"], result["errors"])
            self.assertTrue(result["ready"])
            self.assertEqual(result["files_assets"], 1)
            self.assertEqual(result["files_downloaded"], 0)
            target = model_dir / "presets" / "asset-demo" / "model.json"
            self.assertEqual(target.read_bytes(), asset_bytes)
            self.assertTrue(core._verified_bundle_file(target, entry))
            receipt = json.loads(
                Path(str(target) + ".verified.json").read_text(encoding="utf-8")
            )
            identity = json.loads(receipt["identity"])
            self.assertEqual(
                identity["url"],
                "asset:assets/halogen-assets/nemochonk-loom-b46a5dc6-model.json",
            )
            self.assertEqual(identity["size"], len(asset_bytes))
            self.assertEqual(identity["sha256"], entry["sha256"])

            # Un asset local corrompu est refusé sans créer de fichier cible.
            bad_assets = tmp_path / "bad-home" / "assets" / "halogen-assets"
            bad_assets.mkdir(parents=True)
            (bad_assets / "bad.bin").write_bytes(b"corrompu")
            bad_entry = {**entry, "asset": "bad.bin"}
            bad_variant = self._variant("asset-bad", "presets/asset-bad", [bad_entry])
            bad_catalog = self._catalog(bad_variant)
            bad_model_dir = tmp_path / "bad-models"
            with mock.patch.dict(os.environ, {"BRLAUNCHER_HOME": str(tmp_path / "bad-home")}):
                bad_result = core.HalogenDownloadTask(
                    "asset-bad",
                    catalog=bad_catalog,
                    model_dir=bad_model_dir,
                    allow_download=True,
                    open_url=forbidden_opener,
                ).run()
            self.assertFalse(bad_result["ok"])
            self.assertTrue(any("taille" in error for error in bad_result["errors"]))
            self.assertFalse(
                (bad_model_dir / "presets" / "asset-bad" / "model.json").exists()
            )

    def test_plan_states_existing_verification_and_conflicts_preserved(self) -> None:
        data = b"pinned-weights-payload-0123456789"
        entry = self._entry("weights.bin", data)
        variant = self._variant("alpha", "presets/alpha", [entry])
        catalog = self._catalog(variant)
        rel = "presets/alpha/weights.bin"

        with tempfile.TemporaryDirectory(prefix="brlauncher-plan-") as tmp:
            model_dir = Path(tmp)
            target = model_dir / rel
            opener_calls: list[Any] = []

            def forbidden_opener(*args: Any) -> Any:
                opener_calls.append(args)
                raise AssertionError("aucun téléchargement réseau attendu")

            plan = core.halogen_download_plan("alpha", catalog, model_dir)
            self.assertEqual(plan["entries"][0]["state"], "missing")
            self.assertFalse(plan["ready"])
            self.assertFalse(plan["complete"])
            self.assertEqual(plan["files_download"], 1)
            self.assertEqual(plan["files_verify"], 0)
            self.assertEqual(plan["bytes_download"], len(data))
            self.assertIn(rel, plan["missing"])
            self.assertEqual(plan["problems"], [])
            self.assertEqual(list(model_dir.iterdir()), [])

            # Fichier exact mais sans reçu : à vérifier, puis reçu écrit sans réseau.
            target.parent.mkdir(parents=True)
            target.write_bytes(data)
            plan = core.halogen_download_plan("alpha", catalog, model_dir)
            self.assertEqual(plan["entries"][0]["state"], "present_unverified")
            self.assertEqual(plan["files_verify"], 1)
            self.assertEqual(plan["files_download"], 0)
            self.assertIn(rel, plan["missing"])
            result = core.HalogenDownloadTask(
                "alpha",
                catalog=catalog,
                model_dir=model_dir,
                allow_download=True,
                open_url=forbidden_opener,
            ).run()
            self._assert_requires_no_network(opener_calls)
            self.assertTrue(result["ok"], result["errors"])
            self.assertTrue(result["ready"])
            self.assertEqual(result["files_reused"], 1)
            self.assertEqual(result["files_downloaded"], 0)
            self.assertEqual(target.read_bytes(), data)
            self.assertTrue(core._verified_bundle_file(target, entry))
            plan = core.halogen_download_plan("alpha", catalog, model_dir)
            self.assertEqual(plan["entries"][0]["state"], "verified")
            self.assertTrue(plan["complete"])
            self.assertTrue(plan["ready"])

            # Taille différente : conflit, fichier existant jamais écrasé.
            target.write_bytes(b"short")
            Path(str(target) + ".verified.json").unlink()
            plan = core.halogen_download_plan("alpha", catalog, model_dir)
            self.assertEqual(plan["entries"][0]["state"], "conflict")
            self.assertTrue(plan["problems"])
            self.assertFalse(plan["complete"])
            self.assertIn("préservé", plan["problems"][0])
            result = core.HalogenDownloadTask(
                "alpha",
                catalog=catalog,
                model_dir=model_dir,
                allow_download=True,
                open_url=forbidden_opener,
            ).run()
            self._assert_requires_no_network(opener_calls)
            self.assertFalse(result["ok"])
            self.assertTrue(any("préservé" in error for error in result["errors"]))
            self.assertEqual(target.read_bytes(), b"short")

            # Reçu d'une autre révision : conflit même si la taille correspond.
            target.write_bytes(data)
            receipt = {
                "identity": core._halogen_download_identity(
                    "https://example.test/other", len(data), "f" * 64
                ),
                "size": len(data),
                "mtimeMs": target.stat().st_mtime * 1000.0,
            }
            Path(str(target) + ".verified.json").write_text(
                json.dumps(receipt), encoding="utf-8"
            )
            plan = core.halogen_download_plan("alpha", catalog, model_dir)
            self.assertEqual(plan["entries"][0]["state"], "conflict")
            self.assertIn("autre révision", plan["problems"][0])

            # Même taille mais contenu altéré sans reçu : vérification SHA échoue,
            # le fichier est conservé et aucune requête réseau n'est lancée.
            Path(str(target) + ".verified.json").unlink()
            tampered = bytes([data[0] ^ 0xFF]) + data[1:]
            target.write_bytes(tampered)
            plan = core.halogen_download_plan("alpha", catalog, model_dir)
            self.assertEqual(plan["entries"][0]["state"], "present_unverified")
            result = core.HalogenDownloadTask(
                "alpha",
                catalog=catalog,
                model_dir=model_dir,
                allow_download=True,
                open_url=forbidden_opener,
            ).run()
            self._assert_requires_no_network(opener_calls)
            self.assertFalse(result["ok"])
            self.assertTrue(any("SHA-256" in error for error in result["errors"]))
            self.assertEqual(target.read_bytes(), tampered)

    def test_network_download_resumes_after_drop_and_writes_receipt(self) -> None:
        payload = bytes(range(48))
        entry = self._entry("sub/weights.bin", payload)
        variant = self._variant("alpha", "presets/alpha", [entry])
        catalog = self._catalog(variant)
        requests: list[tuple[str, dict[str, str]]] = []

        def opener(url: str, headers: dict[str, str], timeout: float) -> Any:
            self.assertIsInstance(timeout, float)
            requests.append((url, dict(headers)))
            range_header = headers.get("Range")
            if range_header:
                start = int(range_header.split("=")[1].split("-")[0])
                return self.FakeResponse(
                    206,
                    payload[start:],
                    {
                        "Content-Range": (
                            f"bytes {start}-{len(payload) - 1}/{len(payload)}"
                        )
                    },
                )
            return self.FakeResponse(200, payload, error_after_reads=1)

        with tempfile.TemporaryDirectory(prefix="brlauncher-resume-") as tmp:
            model_dir = Path(tmp)
            plan = core.halogen_download_plan("alpha", catalog, model_dir)
            progress: list[dict[str, Any]] = []
            result = core.HalogenDownloadTask(
                "alpha",
                catalog=catalog,
                model_dir=model_dir,
                allow_download=True,
                open_url=opener,
                chunk_size=8,
                max_attempts=2,
            ).run(progress=progress.append)
            self.assertTrue(result["ok"], result["errors"])
            self.assertTrue(result["ready"])
            self.assertEqual(result["files_downloaded"], 1)
            self.assertEqual(result["files_assets"], 0)
            self.assertEqual(result["files_reused"], 0)
            self.assertEqual(result["bytes_total"], len(payload))
            self.assertEqual(result["bytes_done"], len(payload))
            self.assertEqual(len(requests), 2)
            self.assertNotIn("Range", requests[0][1])
            self.assertEqual(requests[1][1]["Range"], "bytes=8-")
            self.assertTrue(
                requests[0][0].startswith(
                    "https://huggingface.co/owner/repo/resolve/"
                )
            )
            target = model_dir / "presets" / "alpha" / "sub" / "weights.bin"
            self.assertEqual(target.read_bytes(), payload)
            self.assertTrue(core._verified_bundle_file(target, entry))
            self.assertFalse(target.with_name(target.name + ".partial").exists())
            self.assertFalse(target.with_name(target.name + ".partial.json").exists())
            receipt = json.loads(
                Path(str(target) + ".verified.json").read_text(encoding="utf-8")
            )
            self.assertEqual(receipt["identity"], plan["entries"][0]["identity"])
            identity = json.loads(receipt["identity"])
            self.assertEqual(identity["url"], requests[0][0])
            self.assertEqual(identity["size"], len(payload))
            self.assertEqual(identity["sha256"], entry["sha256"])
            self.assertFalse(progress[-1]["running"])
            self.assertEqual(progress[-1]["phase"], "done")
            self.assertTrue(any(item["phase"] == "downloading" for item in progress))
            # Une seconde exécution ne relance aucune requête réseau.
            second = core.HalogenDownloadTask(
                "alpha",
                catalog=catalog,
                model_dir=model_dir,
                allow_download=True,
                open_url=lambda *args: (_ for _ in ()).throw(
                    AssertionError("aucune requête attendue")
                ),
            ).run()
            self.assertTrue(second["ok"])
            self.assertTrue(second["ready"])
            self.assertEqual(second["files_reused"], 1)

    def test_local_candidate_hardlink_and_exdev_refusal(self) -> None:
        data = b"same-content-reused-locally"
        entry = self._entry("weights.bin", data)
        alpha = self._variant("alpha", "presets/alpha", [entry])
        beta = self._variant("beta", "presets/beta", [entry])
        delta = self._variant("delta", "presets/delta", [entry])
        catalog = self._catalog(alpha, beta, delta)

        with tempfile.TemporaryDirectory(prefix="brlauncher-local-reuse-") as tmp:
            model_dir = Path(tmp)
            candidate = model_dir / "presets" / "beta" / "weights.bin"
            candidate.parent.mkdir(parents=True)
            candidate.write_bytes(data)
            # Sans reçu, le candidat est vérifié par SHA-256 puis lié (hardlink).
            plan = core.halogen_download_plan("alpha", catalog, model_dir)
            self.assertEqual(plan["entries"][0]["state"], "local_check")
            self.assertEqual(plan["files_download"], 1)
            result = core.HalogenDownloadTask(
                "alpha",
                catalog=catalog,
                model_dir=model_dir,
                allow_download=True,
                open_url=lambda *args: (_ for _ in ()).throw(
                    AssertionError("aucune requête attendue")
                ),
            ).run()
            self.assertTrue(result["ok"], result["errors"])
            self.assertTrue(result["ready"])
            self.assertEqual(result["files_reused"], 1)
            self.assertEqual(result["files_downloaded"], 0)
            target = model_dir / "presets" / "alpha" / "weights.bin"
            self.assertEqual(target.read_bytes(), data)
            self.assertEqual(target.stat().st_ino, candidate.stat().st_ino)
            self.assertTrue(core._verified_bundle_file(target, entry))
            self.assertEqual(candidate.read_bytes(), data)

        with tempfile.TemporaryDirectory(prefix="brlauncher-exdev-") as tmp:
            model_dir = Path(tmp)
            candidate = model_dir / "presets" / "beta" / "weights.bin"
            candidate.parent.mkdir(parents=True)
            candidate.write_bytes(data)
            core._write_bundle_receipt(candidate, entry, "https://example.test/beta")
            plan = core.halogen_download_plan("delta", catalog, model_dir)
            self.assertEqual(plan["entries"][0]["state"], "local_reuse")
            self.assertEqual(plan["entries"][0]["candidate"], str(candidate))
            opener_calls: list[Any] = []
            with mock.patch.object(
                core.os,
                "link",
                side_effect=OSError(errno.EXDEV, "Invalid cross-device link"),
            ):
                result = core.HalogenDownloadTask(
                    "delta",
                    catalog=catalog,
                    model_dir=model_dir,
                    allow_download=True,
                    open_url=lambda *args: opener_calls.append(args),
                ).run()
            self._assert_requires_no_network(opener_calls)
            self.assertFalse(result["ok"])
            self.assertTrue(
                any("hardlink" in error for error in result["errors"]),
                result["errors"],
            )
            self.assertTrue(
                any("même système de fichiers" in error for error in result["errors"])
            )
            target = model_dir / "presets" / "delta" / "weights.bin"
            self.assertFalse(target.exists())
            self.assertEqual(candidate.read_bytes(), data)

    def test_download_errors_sha_mismatch_404_partial_conflicts_and_permission(self) -> None:
        payload = b"download-error-payload-0123456789"
        entry = self._entry("weights.bin", payload)
        variant = self._variant("alpha", "presets/alpha", [entry])
        catalog = self._catalog(variant)

        with tempfile.TemporaryDirectory(prefix="brlauncher-perm-") as tmp:
            model_dir = Path(tmp)
            calls: list[Any] = []
            with self.assertRaises(core.LauncherError) as ctx:
                core.HalogenDownloadTask(
                    "alpha",
                    catalog=catalog,
                    model_dir=model_dir,
                    open_url=lambda *args: calls.append(args),
                ).run()
            self.assertIn("accord explicite requis", str(ctx.exception))
            with self.assertRaises(core.LauncherError):
                core.download_halogen_weights(
                    "alpha",
                    catalog=catalog,
                    model_dir=model_dir,
                    open_url=lambda *args: calls.append(args),
                )
            self._assert_requires_no_network(calls)
            self.assertEqual(list(model_dir.iterdir()), [])

        # SHA-256 incorrect après téléchargement : partiel conservé, pas de cible.
        with tempfile.TemporaryDirectory(prefix="brlauncher-sha-") as tmp:
            model_dir = Path(tmp)
            wrong = b"X" * len(payload)
            result = core.HalogenDownloadTask(
                "alpha",
                catalog=catalog,
                model_dir=model_dir,
                allow_download=True,
                open_url=lambda *args: self.FakeResponse(200, wrong),
                chunk_size=8,
                max_attempts=1,
            ).run()
            self.assertFalse(result["ok"])
            self.assertTrue(any("SHA-256 incorrect" in error for error in result["errors"]))
            target = model_dir / "presets" / "alpha" / "weights.bin"
            self.assertFalse(target.exists())
            self.assertFalse(Path(str(target) + ".verified.json").exists())
            partial = target.with_name(target.name + ".partial")
            self.assertEqual(partial.read_bytes(), wrong)

        # Erreur HTTP 404 permanente : pas de nouvelle tentative inutile.
        with tempfile.TemporaryDirectory(prefix="brlauncher-404-") as tmp:
            model_dir = Path(tmp)
            attempts: list[str] = []

            def opener_404(url: str, headers: dict[str, str], timeout: float) -> Any:
                attempts.append(url)
                raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

            result = core.HalogenDownloadTask(
                "alpha",
                catalog=catalog,
                model_dir=model_dir,
                allow_download=True,
                open_url=opener_404,
                max_attempts=3,
            ).run()
            self.assertFalse(result["ok"])
            self.assertTrue(any("HTTP 404" in error for error in result["errors"]))
            self.assertEqual(len(attempts), 1)

        # Partiel d'une autre identité : refus avant toute requête, tout est conservé.
        with tempfile.TemporaryDirectory(prefix="brlauncher-partial-meta-") as tmp:
            model_dir = Path(tmp)
            target = model_dir / "presets" / "alpha" / "weights.bin"
            target.parent.mkdir(parents=True)
            partial = target.with_name(target.name + ".partial")
            meta = target.with_name(target.name + ".partial.json")
            partial.write_bytes(b"part")
            meta.write_text("old-identity", encoding="utf-8")
            calls: list[Any] = []
            result = core.HalogenDownloadTask(
                "alpha",
                catalog=catalog,
                model_dir=model_dir,
                allow_download=True,
                open_url=lambda *args: calls.append(args),
            ).run()
            self._assert_requires_no_network(calls)
            self.assertFalse(result["ok"])
            self.assertTrue(any("autre révision" in error for error in result["errors"]))
            self.assertEqual(partial.read_bytes(), b"part")
            self.assertEqual(meta.read_text(encoding="utf-8"), "old-identity")
            self.assertFalse(target.exists())

        # Le serveur ignore Range et renvoie 200 : le partiel reste intact.
        with tempfile.TemporaryDirectory(prefix="brlauncher-resume-200-") as tmp:
            model_dir = Path(tmp)
            plan = core.halogen_download_plan("alpha", catalog, model_dir)
            target = model_dir / "presets" / "alpha" / "weights.bin"
            target.parent.mkdir(parents=True)
            partial = target.with_name(target.name + ".partial")
            meta = target.with_name(target.name + ".partial.json")
            prefix = payload[:8]
            partial.write_bytes(prefix)
            meta.write_text(plan["entries"][0]["identity"], encoding="utf-8")
            range_calls: list[dict[str, str]] = []

            def opener_ignores_range(
                url: str, headers: dict[str, str], timeout: float
            ) -> Any:
                range_calls.append(dict(headers))
                return self.FakeResponse(200, payload)

            result = core.HalogenDownloadTask(
                "alpha",
                catalog=catalog,
                model_dir=model_dir,
                allow_download=True,
                open_url=opener_ignores_range,
                chunk_size=8,
                max_attempts=1,
            ).run()
            self.assertEqual(range_calls[0].get("Range"), "bytes=8-")
            self.assertFalse(result["ok"])
            self.assertTrue(
                any("n'a pas honoré la reprise" in error for error in result["errors"])
            )
            self.assertEqual(partial.read_bytes(), prefix)
            self.assertFalse(target.exists())

    def test_cancel_mid_download_preserves_partial_for_resume(self) -> None:
        payload = b"cancel-payload-0123456789"
        entry = self._entry("weights.bin", payload)
        variant = self._variant("alpha", "presets/alpha", [entry])
        catalog = self._catalog(variant)
        cancel_event = threading.Event()

        def on_read(read_index: int) -> None:
            if read_index == 0:
                cancel_event.set()

        with tempfile.TemporaryDirectory(prefix="brlauncher-cancel-") as tmp:
            model_dir = Path(tmp)
            response = self.FakeResponse(200, payload, on_read=on_read)
            result = core.HalogenDownloadTask(
                "alpha",
                catalog=catalog,
                model_dir=model_dir,
                allow_download=True,
                open_url=lambda *args: response,
                cancel_event=cancel_event,
                chunk_size=8,
            ).run()
            self.assertFalse(result["ok"])
            self.assertTrue(result["cancelled"])
            self.assertEqual(result["errors"], [])
            self.assertFalse(result["ready"])
            target = model_dir / "presets" / "alpha" / "weights.bin"
            self.assertFalse(target.exists())
            partial = target.with_name(target.name + ".partial")
            meta = target.with_name(target.name + ".partial.json")
            self.assertTrue(partial.exists())
            self.assertTrue(meta.exists())
            self.assertTrue(response.closed)

    def test_cli_halogen_download_dry_run_confirm_refuse_conflict_and_yes(self) -> None:
        loader = importlib.machinery.SourceFileLoader(
            "brlauncher_cli_download_test", str(ROOT / "brlauncher")
        )
        spec = importlib.util.spec_from_loader(loader.name, loader)
        cli = importlib.util.module_from_spec(spec)
        loader.exec_module(cli)

        with tempfile.TemporaryDirectory(prefix="brlauncher-cli-hal-") as tmp:
            tmp_path = Path(tmp)
            home = tmp_path / "home"
            home.mkdir()
            (home / "catalog").symlink_to(ROOT / "catalog", target_is_directory=True)
            model_dir = tmp_path / "models"
            env = dict(os.environ)
            env["BRLAUNCHER_HOME"] = str(home)
            env["BRLAUNCHER_HALOGEN_MODEL_DIR"] = str(model_dir)
            env.pop("BRLAUNCHER_GUI_SMOKE_MS", None)

            def run(*args: str) -> subprocess.CompletedProcess[str]:
                return subprocess.run(
                    [sys.executable, str(ROOT / "brlauncher"), *args],
                    cwd=str(ROOT),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=40,
                )

            listed = run("halogen", "list")
            self.assertEqual(listed.returncode, 0, listed.stderr)
            self.assertNotIn("NON LANÇABLE selfsynth-halogen-loom", listed.stdout)
            self.assertIn("selfsynth-halogen-loom | DSH id=halogen-selfsynth-halogen-loom", listed.stdout)
            self.assertIn("poids 98.8 GiB", listed.stdout)
            self.assertIn("téléchargement indisponible", listed.stdout)

            dry = run(
                "halogen", "download", "deepseek-v41-flash-loom", "--dry-run", "--json"
            )
            self.assertEqual(dry.returncode, 0, dry.stderr)
            plan = json.loads(dry.stdout)
            self.assertTrue(plan["dryRun"])
            self.assertEqual(plan["files_total"], 25)
            self.assertEqual(plan["files_pending"], 25)
            self.assertFalse(model_dir.exists())

            selfsynth = run(
                "halogen", "download", "selfsynth-halogen-loom", "--dry-run", "--json"
            )
            self.assertEqual(selfsynth.returncode, 0, selfsynth.stderr)
            selfsynth_payload = json.loads(selfsynth.stdout)
            self.assertTrue(selfsynth_payload["dryRun"])
            self.assertEqual(selfsynth_payload["key"], "selfsynth-halogen-loom")
            self.assertEqual(selfsynth_payload["files_total"], 25)
            self.assertEqual(selfsynth_payload["files_pending"], 25)
            self.assertFalse(model_dir.exists())

            unsupported = run("halogen", "download", "w4b", "--dry-run", "--json")
            self.assertNotEqual(unsupported.returncode, 0)
            unsupported_payload = json.loads(unsupported.stdout)
            self.assertIn(
                "bundleFiles", unsupported_payload["errors"][0]
            )
            self.assertFalse(model_dir.exists())

            # Sans --yes et hors terminal : refus avant toute requête/écriture.
            refused = run("halogen", "download", "deepseek-v41-flash-loom")
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("confirmation requise", refused.stderr)
            self.assertFalse(model_dir.exists())

            # --yes avec downloader mocké : la confirmation est franchie et la
            # progression est transmise, sans aucun accès réseau réel.
            captured: dict[str, Any] = {}

            def fake_download(
                key: str,
                cfg: dict[str, Any] | None = None,
                catalog: dict[str, Any] | None = None,
                *,
                allow_download: bool = False,
                progress: Any = None,
                **kwargs: Any,
            ) -> dict[str, Any]:
                captured.update(key=key, allow_download=allow_download)
                if progress is not None:
                    progress(
                        {
                            "phase": "downloading",
                            "percent": 50.0,
                            "detail": "mi-parcours",
                        }
                    )
                return {
                    "ok": True,
                    "cancelled": False,
                    "key": key,
                    "files_downloaded": 25,
                    "files_assets": 1,
                    "files_reused": 0,
                    "files_total": 25,
                    "files_done": 25,
                    "bytes_total": 100,
                    "bytes_done": 100,
                    "ready": True,
                    "missing": [],
                    "errors": [],
                    "problems": [],
                }

            out = io.StringIO()
            with mock.patch.dict(os.environ, env), mock.patch.object(
                core, "download_halogen_weights", side_effect=fake_download
            ), contextlib.redirect_stdout(out):
                rc = cli.main(
                    ["halogen", "download", "deepseek-v41-flash-loom", "--yes"]
                )
            self.assertEqual(rc, 0, out.getvalue())
            self.assertEqual(captured, {"key": "deepseek-v41-flash-loom", "allow_download": True})
            self.assertIn("Téléchargement Halogen terminé", out.getvalue())
            self.assertIn("25 fichier(s) téléchargé(s)", out.getvalue())

            # Conflit : refus avant confirmation et avant tout téléchargement.
            target = (
                model_dir
                / plan["directory"]
                / plan["entries"][0]["name"]
            )
            target.parent.mkdir(parents=True)
            target.write_bytes(b"conflit-preserve")
            out = io.StringIO()
            with mock.patch.dict(os.environ, env), mock.patch.object(
                core,
                "download_halogen_weights",
                side_effect=AssertionError("aucun téléchargement attendu"),
            ), contextlib.redirect_stdout(out):
                rc = cli.main(
                    [
                        "halogen",
                        "download",
                        "deepseek-v41-flash-loom",
                        "--yes",
                        "--json",
                    ]
                )
            self.assertEqual(rc, 1)
            conflict = json.loads(out.getvalue())
            self.assertEqual(conflict["error_code"], "halogen_download_conflict")
            self.assertTrue(conflict["problems"])
            self.assertEqual(target.read_bytes(), b"conflit-preserve")


class HalogenUpdateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = copy.deepcopy(core.default_config())
        self.catalog = core.load_catalog()
        self.repo = self.catalog["image_repo"]
        self._tmp = tempfile.TemporaryDirectory(prefix="brlauncher-halogen-update-")
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.state_patch = mock.patch.object(core, "state_dir", return_value=self.tmp)
        self.state_patch.start()
        self.addCleanup(self.state_patch.stop)
        self.tags = [
            {"name": "v0.27.0"},
            {"name": "v0.26.0"},
            {"name": "v0.24.2"},
            {"name": "v0.23.12"},
            {"name": "not-a-version"},
        ]

    @staticmethod
    def _pull_ok(calls: list[Any]):
        def fake_run(cmd: list[str], **kwargs: Any) -> dict[str, Any]:
            calls.append((cmd, kwargs))
            return {"code": 0, "stdout": "Pulled", "stderr": "", "timed_out": False}

        return fake_run

    def test_check_update_version_state_network_failure_and_fallback(self) -> None:
        local = [f"{self.repo}:0.23.12", f"{self.repo}:0.24.2"]
        with mock.patch.object(core, "_http_json", return_value=self.tags) as http:
            check = core.halogen_check_update(self.cfg, self.catalog, local_images=local)
            http.assert_called_once_with(core.HALOGEN_TAGS_API, timeout=15.0)
        self.assertEqual(check["currentVersion"], "0.24.2")
        self.assertEqual(check["latestVersion"], "0.27.0")
        self.assertTrue(check["updateAvailable"])
        self.assertEqual(check["currentImage"], f"{self.repo}:0.24.2")
        self.assertEqual(check["latestImage"], f"{self.repo}:0.27.0")
        self.assertTrue(check["imageInstalled"])
        self.assertFalse(check["latestImageInstalled"])
        self.assertTrue(check["modelPreserved"])
        self.assertEqual(check["modelDir"], str(core.default_halogen_model_dir()))
        self.assertEqual(check["statePath"], str(self.tmp / "halogen-runtime.json"))
        self.assertNotIn("warning", check)

        # L'état enregistré (imageVersion) est prioritaire sur le tag local le plus haut.
        core.write_state("halogen-runtime.json", {"imageVersion": "v0.26.0"})
        with mock.patch.object(core, "_http_json", return_value=self.tags):
            from_state = core.halogen_check_update(self.cfg, self.catalog, local_images=local)
        self.assertEqual(from_state["currentVersion"], "0.26.0")
        self.assertEqual(from_state["currentImage"], f"{self.repo}:0.26.0")
        self.assertTrue(from_state["updateAvailable"])
        self.assertFalse(from_state["imageInstalled"])

        # Échec réseau : avertissement, aucune mise à jour inventée.
        with mock.patch.object(core, "_http_json", return_value=None):
            failed = core.halogen_check_update(self.cfg, self.catalog, local_images=local)
        self.assertEqual(failed["currentVersion"], "0.26.0")
        self.assertEqual(failed["latestVersion"], "0.26.0")
        self.assertFalse(failed["updateAvailable"])
        self.assertIn("Update check failed", failed["warning"])

        # Rattrapage Workspace : 0.22.2 locale prioritaire si le service annonce moins.
        core.write_state("halogen-runtime.json", {"imageVersion": "0.20.4"})
        with mock.patch.object(core, "_http_json", return_value=[{"name": "v0.22.0"}]):
            fallback = core.halogen_check_update(
                self.cfg, self.catalog, local_images=[f"{self.repo}:0.22.2"]
            )
        self.assertEqual(fallback["currentVersion"], "0.20.4")
        self.assertEqual(fallback["latestVersion"], "0.22.2")
        self.assertTrue(fallback["updateAvailable"])
        self.assertTrue(fallback["latestImageInstalled"])

    def test_perform_update_requires_explicit_pull_and_preserves_container(self) -> None:
        local = [f"{self.repo}:0.23.12"]
        calls: list[Any] = []
        with mock.patch.object(core, "_http_json", return_value=self.tags):
            with mock.patch.object(core, "run_cmd", side_effect=self._pull_ok(calls)):
                with self.assertRaises(core.LauncherError) as ctx:
                    core.halogen_perform_update(
                        self.cfg, self.catalog, allow_pull=False, local_images=local
                    )
                self.assertIn("pull", str(ctx.exception))
                self.assertEqual(calls, [])
                self.assertFalse((self.tmp / "halogen-runtime.json").exists())
                with mock.patch.object(
                    core, "stop_halogen", side_effect=AssertionError("stop interdit")
                ), mock.patch.object(
                    core, "start_halogen", side_effect=AssertionError("start interdit")
                ):
                    result = core.halogen_perform_update(
                        self.cfg, self.catalog, allow_pull=True, local_images=local
                    )
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], ["podman", "pull", f"{self.repo}:0.27.0"])
        self.assertEqual(result["status"], "updated")
        self.assertEqual(result["previousVersion"], "0.23.12")
        self.assertEqual(result["currentVersion"], "0.27.0")
        self.assertEqual(result["currentImage"], f"{self.repo}:0.27.0")
        self.assertTrue(result["pulled"])
        self.assertTrue(result["modelPreserved"])
        state = json.loads((self.tmp / "halogen-runtime.json").read_text(encoding="utf-8"))
        self.assertEqual(state["imageVersion"], "0.27.0")
        self.assertEqual(state["previousVersion"], "0.23.12")
        self.assertIsInstance(state["lastUpdateAt"], int)
        self.assertEqual(state["updatedAt"], state["lastUpdateAt"])
        events = [
            json.loads(line)["event"]
            for line in (self.tmp / "halogen-update.log").read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(events, ["pull-start", "pull-done", "updated"])

        # Image cible déjà locale avec état ancien : simple enregistrement, aucun pull.
        core.write_state("halogen-runtime.json", {"imageVersion": "0.24.2"})
        calls2: list[Any] = []
        local_with_target = [f"{self.repo}:0.24.2", f"{self.repo}:0.27.0"]
        with mock.patch.object(core, "_http_json", return_value=self.tags), mock.patch.object(
            core, "run_cmd", side_effect=self._pull_ok(calls2)
        ):
            result2 = core.halogen_perform_update(
                self.cfg, self.catalog, allow_pull=False, local_images=local_with_target
            )
        self.assertEqual(result2["status"], "updated")
        self.assertFalse(result2["pulled"])
        self.assertEqual(calls2, [])
        self.assertEqual(result2["previousVersion"], "0.24.2")
        self.assertEqual(result2["currentVersion"], "0.27.0")

        # Déjà à jour avec image locale : statut current, aucun pull.
        with mock.patch.object(core, "_http_json", return_value=self.tags), mock.patch.object(
            core, "run_cmd", side_effect=AssertionError("aucun pull attendu")
        ):
            current = core.halogen_perform_update(
                self.cfg, self.catalog, allow_pull=False,
                local_images=[f"{self.repo}:0.27.0"],
            )
        self.assertEqual(current["status"], "current")
        self.assertFalse(current["pulled"])

    def test_perform_update_reinstalls_missing_image_and_handles_failures(self) -> None:
        core.write_state("halogen-runtime.json", {"imageVersion": "0.27.0"})
        calls: list[Any] = []
        with mock.patch.object(core, "_http_json", return_value=self.tags), mock.patch.object(
            core, "run_cmd", side_effect=self._pull_ok(calls)
        ):
            result = core.halogen_perform_update(
                self.cfg, self.catalog, allow_pull=True, local_images=[]
            )
        self.assertEqual(result["status"], "updated")
        self.assertTrue(result["pulled"])
        self.assertEqual(calls[0][0], ["podman", "pull", f"{self.repo}:0.27.0"])
        self.assertEqual(result["previousVersion"], "0.27.0")
        self.assertEqual(result["currentVersion"], "0.27.0")

        # Échec de pull : état précédent intact et journal pull-failed.
        core.write_state("halogen-runtime.json", {"imageVersion": "0.23.12"})

        def fail_run(cmd: list[str], **kwargs: Any) -> dict[str, Any]:
            return {"code": 125, "stdout": "", "stderr": "manifest unknown", "timed_out": False}

        with mock.patch.object(core, "_http_json", return_value=self.tags), mock.patch.object(
            core, "run_cmd", side_effect=fail_run
        ):
            with self.assertRaises(core.LauncherError) as ctx:
                core.halogen_perform_update(
                    self.cfg, self.catalog, allow_pull=True,
                    local_images=[f"{self.repo}:0.23.12"],
                )
        self.assertIn("manifest unknown", str(ctx.exception))
        state = json.loads((self.tmp / "halogen-runtime.json").read_text(encoding="utf-8"))
        self.assertEqual(state["imageVersion"], "0.23.12")
        events = [
            json.loads(line)["event"]
            for line in (self.tmp / "halogen-update.log").read_text(encoding="utf-8").splitlines()
        ]
        self.assertIn("pull-failed", events)

        # Échec de vérification : statut check-failed, aucun pull.
        with mock.patch.object(core, "_http_json", return_value=None), mock.patch.object(
            core, "run_cmd", side_effect=AssertionError("aucun pull attendu")
        ):
            failed = core.halogen_perform_update(
                self.cfg, self.catalog, allow_pull=True,
                local_images=[f"{self.repo}:0.23.12"],
            )
        self.assertEqual(failed["status"], "check-failed")
        self.assertIn("Update check failed", failed["warning"])

    def test_cli_check_update_dry_run_confirmation_and_yes(self) -> None:
        loader = importlib.machinery.SourceFileLoader(
            "brlauncher_cli_update_test", str(ROOT / "brlauncher")
        )
        spec = importlib.util.spec_from_loader(loader.name, loader)
        cli = importlib.util.module_from_spec(spec)
        loader.exec_module(cli)
        check = {
            "currentVersion": "0.23.12",
            "latestVersion": "0.27.0",
            "updateAvailable": True,
            "currentImage": f"{self.repo}:0.23.12",
            "latestImage": f"{self.repo}:0.27.0",
            "imageInstalled": True,
            "latestImageInstalled": False,
            "modelDir": "/tmp/models",
            "modelPreserved": True,
            "statePath": str(self.tmp / "halogen-runtime.json"),
        }
        out = io.StringIO()
        with mock.patch.object(
            core, "halogen_check_update", return_value=check
        ), contextlib.redirect_stdout(out):
            rc = cli.main(["halogen", "check-update", "--json"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out.getvalue()), check)

        out = io.StringIO()
        with mock.patch.object(
            core, "halogen_check_update", return_value=check
        ), mock.patch.object(
            core, "halogen_perform_update", side_effect=AssertionError("dry-run ne doit rien exécuter")
        ), contextlib.redirect_stdout(out):
            rc = cli.main(["halogen", "update", "--dry-run", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(out.getvalue())
        self.assertTrue(payload["dryRun"])
        self.assertEqual(payload["plan"]["status"], "update")
        self.assertTrue(payload["plan"]["needsPull"])

        err = io.StringIO()
        with mock.patch.object(
            core, "halogen_check_update", return_value=check
        ), mock.patch.object(
            core, "halogen_perform_update", side_effect=AssertionError("ne doit pas être appelé")
        ), mock.patch("sys.stdin.isatty", return_value=False), contextlib.redirect_stderr(err):
            rc = cli.main(["halogen", "update"])
        self.assertEqual(rc, 1)
        self.assertIn("confirmation requise", err.getvalue())

        performed = {
            "status": "updated",
            "currentVersion": "0.27.0",
            "currentImage": f"{self.repo}:0.27.0",
            "previousVersion": "0.23.12",
            "pulled": True,
            "modelDir": "/tmp/models",
            "statePath": check["statePath"],
            "logPath": str(self.tmp / "halogen-update.log"),
        }
        out = io.StringIO()
        with mock.patch.object(
            core, "halogen_check_update", return_value=check
        ), mock.patch.object(
            core, "halogen_perform_update", return_value=performed
        ) as perform, contextlib.redirect_stdout(out):
            rc = cli.main(["halogen", "update", "--yes", "--json"])
        self.assertEqual(rc, 0)
        perform.assert_called_once()
        self.assertTrue(perform.call_args.kwargs.get("allow_pull"))
        self.assertEqual(json.loads(out.getvalue())["status"], "updated")


class GuardAndOwnershipTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = copy.deepcopy(core.default_config())

    def _patch_clean_env(self):
        return (
            mock.patch.object(core, "podman_ps_running", return_value=[]),
            mock.patch.object(core, "kfd_workloads", return_value=[]),
            mock.patch.object(core, "port_in_use", return_value=False),
            mock.patch.object(
                core,
                "deepriver_status",
                return_value={
                    "owned": False,
                    "running": False,
                    "identity_conflict": False,
                    "untracked_pid": None,
                },
            ),
            mock.patch.object(
                core,
                "halogen_status",
                return_value={"owned": False, "running": False, "exists": False},
            ),
        )

    def test_guard_workspace_and_kfd_and_reserved_ports_block(self) -> None:
        p1, p2, p3, p4, p5 = self._patch_clean_env()
        with p1, p2 as kfd, p3 as port, p4, p5:
            kfd.return_value = [{"pid": 999, "cmdline": "flash_serve --fake"}]
            port.return_value = True
            blockers = core.guard_blockers(self.cfg, engine="halogen")
        self.assertTrue(any("Processus GPU actif" in b for b in blockers))
        self.assertTrue(any("8731" in b for b in blockers))

        p1, p2, p3, p4, p5 = self._patch_clean_env()
        with p1 as ps, p2, p3, p4, p5:
            ps.return_value = [{"name": core.WORKSPACE_CONTAINER}]
            blockers = core.guard_blockers(self.cfg, engine="halogen")
        self.assertTrue(any("Workspace Halogen est actif" in b for b in blockers))

    def test_guard_one_big_engine_at_a_time_and_memory(self) -> None:
        p1, p2, p3, p4, p5 = self._patch_clean_env()
        with p1, p2, p3, p4, p5 as hal:
            hal.return_value = {
                "owned": True,
                "running": True,
                "exists": True,
                "container_name": "blackriver-launcher-halogen",
            }
            blockers = core.guard_blockers(self.cfg, engine="deepriver")
        self.assertTrue(any("un seul gros moteur" in b for b in blockers))

        p1, p2, p3, p4, p5 = self._patch_clean_env()
        fake_mem = {
            "mem_total_gib": 122.0,
            "mem_available_gib": 12.0,
            "gtt_total_gib": 112.0,
            "gtt_used_gib": 102.0,
            "gtt_free_gib": 10.0,
            "vram_total_gib": 0.5,
            "vram_used_gib": 0.0,
            "hard_memlock_bytes": "unlimited",
        }
        with p1, p2, p3, p4, p5, mock.patch.object(core, "host_memory", return_value=fake_mem):
            blockers = core.guard_blockers(
                self.cfg,
                engine="halogen",
                estimate={"total_gib": 20.0, "gpu_gib": 10.0},
            )
        self.assertTrue(any("RAM insuffisante" in b for b in blockers))
        self.assertTrue(any("GTT insuffisante" in b for b in blockers))

    def test_guard_selfsynth_fits_128_gib_host_with_native_package_budget(self) -> None:
        p1, p2, p3, p4, p5 = self._patch_clean_env()
        catalog = core.load_catalog()
        fake_mem = {
            "mem_total_gib": 122.8,
            "mem_available_gib": 109.6,
            "gtt_total_gib": 112.0,
            "gtt_used_gib": 2.0,
            "gtt_free_gib": 110.0,
            "vram_total_gib": 0.5,
            "vram_used_gib": 0.4,
            "hard_memlock_bytes": "unlimited",
        }
        with tempfile.TemporaryDirectory(prefix="brlauncher-selfsynth-guard-") as tmp, \
                p1, p2, p3, p4, p5, \
                mock.patch.object(core, "host_memory", return_value=fake_mem):
            spec = core.halogen_launch_spec(
                "selfsynth-halogen-loom",
                self.cfg,
                catalog=catalog,
                model_dir=Path(tmp),
                local_images=[f"{catalog['image_repo']}:0.27.0"],
            )
            blockers = core.guard_blockers(
                self.cfg,
                engine="halogen",
                estimate=spec["estimate"],
                catalog=catalog,
                hal_status={"owned": False, "running": False, "exists": False},
            )
        self.assertAlmostEqual(spec["estimate"]["total_gib"], 100.54, delta=0.05)
        self.assertEqual(spec["context"], 1048576)
        self.assertEqual(spec["prefill_capacity"], 2048)
        self.assertFalse(any("RAM insuffisante" in b for b in blockers), blockers)
        self.assertFalse(any("GTT insuffisante" in b for b in blockers), blockers)

    def test_guard_blocks_manual_engine_while_gateway_lease_active(self) -> None:
        p1, p2, p3, p4, p5 = self._patch_clean_env()
        with tempfile.TemporaryDirectory() as tmp, p1, p2, p3, p4, p5:
            with mock.patch.object(core, "state_dir", return_value=Path(tmp)):
                for engine in ("halogen", "deepriver"):
                    self.assertFalse(
                        any("bail" in b for b in core.guard_blockers(self.cfg, engine=engine))
                    )
                core.write_state(
                    "gateway-lease.json",
                    {"owner": "riverfield", "label": "riverfield:gui", "state": "active"},
                )
                for engine in ("halogen", "deepriver"):
                    blockers = core.guard_blockers(self.cfg, engine=engine)
                    self.assertTrue(
                        any("bail actif" in b and "riverfield" in b for b in blockers),
                        blockers,
                    )
                # Le bail Riverfield ne doit pas bloquer son propre démarrage/statut.
                self.assertFalse(
                    any("bail" in b for b in core.guard_blockers(self.cfg, engine=None))
                )
                # Un état non actif (ex. drain obsolète) n'est pas un bail bloquant.
                core.write_state(
                    "gateway-lease.json",
                    {"owner": "riverfield", "label": "riverfield:gui", "state": "draining"},
                )
                self.assertFalse(
                    any("bail" in b for b in core.guard_blockers(self.cfg, engine="halogen"))
                )

    def test_start_halogen_refuses_before_podman_when_lease_active(self) -> None:
        p1, p2, p3, p4, p5 = self._patch_clean_env()
        with tempfile.TemporaryDirectory() as tmp, p1, p2, p3, p4, p5:
            with mock.patch.object(core, "state_dir", return_value=Path(tmp)):
                core.write_state(
                    "gateway-lease.json",
                    {"owner": "riverfield", "label": "riverfield:gui", "state": "active"},
                )
                with mock.patch.object(
                    core, "halogen_launch_spec", return_value={"estimate": {}, "args": []}
                ), mock.patch.object(core, "run_cmd") as run_cmd:
                    with self.assertRaises(core.LauncherError) as ctx:
                        core.start_halogen("qwen4-35b-a3b-ht4-abliterated-fp8g", self.cfg)
                    run_cmd.assert_not_called()
                self.assertIn("bail actif", str(ctx.exception))

    def test_deepriver_start_refuses_before_spawn_when_lease_active(self) -> None:
        p1, p2, p3, p4, p5 = self._patch_clean_env()
        with tempfile.TemporaryDirectory() as tmp, p1, p2, p3, p4, p5:
            tmp_path = Path(tmp)
            profile = {
                "id": "flash",
                "name": "DeepRiver-V4.1-Flash",
                "available": True,
                "reasons": [],
            }
            paths = {
                "server_dir": tmp_path,
                "config_file": tmp_path / "deepriver.env",
                "start_output": tmp_path / "start.log",
            }
            with mock.patch.object(core, "state_dir", return_value=tmp_path), mock.patch.object(
                core, "deepriver_profiles", return_value=[profile]
            ), mock.patch.object(core, "deepriver_paths", return_value=paths):
                core.write_state(
                    "gateway-lease.json",
                    {"owner": "riverfield", "label": "riverfield:gui", "state": "active"},
                )
                with mock.patch.object(core.subprocess, "Popen") as popen:
                    with self.assertRaises(core.LauncherError) as ctx:
                        core.deepriver_start("flash", self.cfg)
                    popen.assert_not_called()
                message = str(ctx.exception)
                self.assertIn("bail actif", message)
                self.assertIn("riverfield", message)
                self.assertFalse((tmp_path / "deepriver.start.json").exists())

    def test_stop_halogen_refuses_without_owned_record(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(core, "state_dir", return_value=Path(tmp)):
                with self.assertRaises(core.LauncherError) as ctx:
                    core.stop_halogen(self.cfg)
        self.assertIn("non possédé", str(ctx.exception))

    def test_stop_deepriver_refuses_missing_identity_conflict_and_stale(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with mock.patch.object(core, "launcher_dir", return_value=tmp_path):
                with self.assertRaises(core.LauncherError) as ctx:
                    core.deepriver_stop(self.cfg)
                self.assertIn("refus", str(ctx.exception).lower())

                # PID vivant mais identité différente : refus sans signal, état conservé.
                bad_record = {
                    "pid": __import__("os").getpid(),
                    "binary": "/nonexistent/blackriver-binary",
                    "starttime": "0",
                    "profile": "flash",
                    "model_id": "DeepRiver-V4.1-Flash",
                }
                core.write_state("deepriver.json", bad_record)
                with self.assertRaises(core.LauncherError) as ctx:
                    core.deepriver_stop(self.cfg)
                self.assertIn("REFUS", str(ctx.exception))
                self.assertIsNotNone(core.read_state("deepriver.json"))

                # PID absent : nettoyage de l'état obsolète sans appel à stop.sh.
                core.write_state(
                    "deepriver.json",
                    {"pid": 999999999, "binary": "/nonexistent", "starttime": "0", "profile": "flash"},
                )
                result = core.deepriver_stop(self.cfg)
                self.assertTrue(result.get("already_stopped"))
                self.assertIsNone(core.read_state("deepriver.json"))


class DeepRiverAndDshTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = copy.deepcopy(core.default_config())

    def test_deepriver_config_is_isolated_from_workspace(self) -> None:
        paths = core.deepriver_paths(self.cfg)
        self.assertEqual(
            paths["config_file"], ROOT / "config" / "deepriver.launcher.env"
        )
        text = paths["config_file"].read_text(encoding="utf-8")
        env: dict[str, str] = {}
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            env[key.strip()] = value.strip()
        self.assertEqual(env["DEEPRIVER_BASE_CONFIG"], "/home/zardoz/BlackRiver-DeepRiver-Flash-Server/config/deepriver.env")
        self.assertEqual(env["HOST"], "127.0.0.1")
        self.assertEqual(env["PORT"], "8092")
        self.assertEqual(env["RUN_DIR"], str(ROOT / "state" / "deepriver" / "run"))
        self.assertEqual(env["LOG_DIR"], str(ROOT / "state" / "deepriver" / "logs"))
        self.assertEqual(env["CACHE_DISK"], str(ROOT / "state" / "deepriver" / "cache"))
        self.assertEqual(env["CACHE_DISK_BYTES"], "34359738368")
        self.assertEqual(env["SERVER_BINARY"], "/home/zardoz/BlackRiver-DeepRiver-Flash-Server/bin/gufo")
        self.assertEqual(env["ALLOW_COEXIST"], "0")
        self.assertEqual(env["COEXIST_GTT_LIMIT_GIB"], "4")
        self.assertEqual(paths["run_dir"], ROOT / "state" / "deepriver" / "run")
        self.assertEqual(paths["log_dir"], ROOT / "state" / "deepriver" / "logs")
        self.assertEqual(paths["cache_dir"], ROOT / "state" / "deepriver" / "cache")

    def test_deepriver_profiles_exact_served_names(self) -> None:
        profiles = core.deepriver_profiles(self.cfg)
        self.assertEqual(len(profiles), 11)
        by_id = {p["id"]: p for p in profiles}
        self.assertEqual(len(by_id), 11)
        names = [p["dsh_id"] for p in profiles]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(by_id["flash"]["dsh_id"], "DeepRiver-V4.1-Flash")
        self.assertEqual(by_id["flash"]["dsh_id"], by_id["flash"]["name"])
        self.assertEqual(by_id["native-256k"]["dsh_id"], "DeepRiver-V4.1-Flash-Native — 256K")
        self.assertEqual(by_id["native-1m"]["dsh_id"], "DeepRiver-V4.1-Flash-Native — 1M")
        self.assertEqual(
            by_id["native-uncensored-256k"]["dsh_id"],
            "DeepRiver-V4.1-Flash-Native-Uncensored — 256K",
        )
        self.assertEqual(by_id["turbo"]["dsh_id"], "DeepRiver-V4.1-Flash-Turbo")
        for p in profiles:
            self.assertIn(p["context_window"], (262144, 1048576))
            self.assertIsInstance(p["available"], bool)
            self.assertIn("dsh_name", p)

    def test_dsh_entries_and_existing_provider_preservation(self) -> None:
        generated = core.dsh_model_entries(self.cfg)["providers"]
        self.assertEqual(
            set(generated),
            {
                "blackriver-launcher-halogen",
                "blackriver-launcher-deepriver",
                "blackriver-launcher-gufo",
                "blackriver-launcher-omni",
            },
        )
        hal = generated["blackriver-launcher-halogen"]
        dr = generated["blackriver-launcher-deepriver"]
        gufo = generated["blackriver-launcher-gufo"]
        omni = generated["blackriver-launcher-omni"]
        self.assertEqual(len(hal["models"]), 33)
        self.assertEqual(len(dr["models"]), 11)
        self.assertEqual(len(gufo["models"]), 22)
        self.assertEqual(len(omni["models"]), 1)
        self.assertEqual(gufo["baseURL"], "http://127.0.0.1:8740/v1")
        self.assertEqual(omni["baseURL"], "http://127.0.0.1:8740/v1")
        self.assertEqual(gufo["apiKey"], "blackriver")
        self.assertEqual(omni["apiKey"], "blackriver")
        hal_model_ids = [model["id"] for model in hal["models"]]
        self.assertIn("halogen-selfsynth-halogen-loom", hal_model_ids)
        self.assertIn("halogen-deepseek-v41-flash-loom", hal_model_ids)
        self.assertEqual(hal["api"], "openai-completions")
        self.assertEqual(hal["baseURL"], "http://127.0.0.1:8740/v1")
        self.assertEqual(dr["baseURL"], "http://127.0.0.1:8740/v1")
        self.assertEqual(hal["compat"]["maxTokensField"], "max_tokens")
        self.assertEqual(dr["compat"]["maxTokensField"], "max_tokens")
        self.assertEqual(dr["compat"]["thinkingFormat"], "deepseek")
        # Délais DSH au maximum du timer 32 bits : aucune coupure d'inférence longue.
        self.assertEqual(hal["streamIdleTimeoutMs"], core.DSH_MAX_TIMER_DELAY_MS)
        self.assertEqual(dr["streamIdleTimeoutMs"], core.DSH_MAX_TIMER_DELAY_MS)
        self.assertEqual(hal["timeoutMs"], core.DSH_MAX_TIMER_DELAY_MS)
        self.assertEqual(dr["timeoutMs"], core.DSH_MAX_TIMER_DELAY_MS)
        all_ids = [m["id"] for p in (hal, dr, gufo, omni) for m in p["models"]]
        self.assertEqual(len(all_ids), len(set(all_ids)))
        for provider in (hal, dr):
            self.assertEqual(provider["apiKeyEnv"], "BLACKRIVER_LOCAL_API_KEY")
            for model in provider["models"]:
                self.assertEqual(
                    list(model["reasoningEfforts"].keys()),
                    ["off", "minimal", "low", "medium", "high", "xhigh", "max"],
                )
                self.assertIsNone(model["reasoningEfforts"]["off"])
                self.assertEqual(model["reasoningEfforts"]["max"], "max")
                self.assertEqual(model["maxTokens"], 32768)
                self.assertIn(model["contextWindow"], (262144, 1048576))
        # Les profils DeepRiver 256K conservent leur fenêtre réelle.
        vq_model = next(m for m in hal["models"] if m["id"] == "halogen-deepseek-v41-flash-loom")
        self.assertEqual(vq_model["input"], ["text"])
        by_id = {m["id"]: m for m in dr["models"]}
        self.assertEqual(by_id["DeepRiver-V4.1-Flash"]["contextWindow"], 1048576)
        self.assertEqual(by_id["DeepRiver-V4.1-Flash-Native — 256K"]["contextWindow"], 262144)
        # Le bloc complet fourni à DSH conserve strictement l'entrée existante.
        merged = core.dsh_provider_configs(self.cfg)
        legacy = merged["blackriver-local"]
        self.assertEqual(legacy["baseURL"], "http://127.0.0.1:8731/v1")
        self.assertEqual(legacy["apiKeyEnv"], "BLACKRIVER_LOCAL_API_KEY")
        self.assertEqual(legacy["models"][0]["id"], "qwen4-35b-a3b-abliterated")
        self.assertEqual(legacy["models"][0]["maxTokens"], 1048576)
        self.assertEqual(legacy["models"][0]["input"], ["text", "image"])
        self.assertEqual(
            legacy["models"][0]["reasoningEfforts"],
            {"off": None, "medium": "medium", "max": "max"},
        )
        self.assertIn("blackriver-launcher-halogen", merged)
        self.assertIn("blackriver-launcher-deepriver", merged)

    def test_config_roundtrip_and_invalid_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with mock.patch.object(core, "launcher_dir", return_value=tmp_path):
                cfg = core.load_config()
                self.assertEqual(cfg["halogen"]["api_port"], 8741)
                self.assertEqual(cfg["gateway"]["port"], 8740)
                self.assertEqual(cfg["gateway"]["idle_ttl_s"], 600)
                self.assertEqual(cfg["gateway"]["mcp_port"], 8743)
                # 0 = aucun timeout pour les attentes/rendus longs.
                for key in ("startup_timeout_s", "request_timeout_s", "queue_timeout_s", "lease_drain_timeout_s", "gpu_release_timeout_s"):
                    self.assertEqual(cfg["gateway"][key], 0, key)
                self.assertEqual(cfg["npu"]["port"], 8742)
                self.assertEqual(cfg["npu"]["startup_timeout_s"], 0)
                self.assertEqual(cfg["npu"]["request_timeout_s"], 0)
                self.assertEqual(cfg["riverflash"]["start_timeout_s"], 0)
                self.assertEqual(cfg["riverflash"]["job_timeout_s"], 0)
                self.assertEqual(cfg["riverflash"]["submit_timeout_s"], 0)
                self.assertEqual(cfg["npu"]["keep_warm"], ["qwen3-asr-0.6b"])
                self.assertEqual(
                    cfg["riverflash"]["workflow_id"], "h3-ref2va-riverflash"
                )
                cfg["halogen"]["kv_slots"] = 3
                cfg["halogen"]["vision"] = False
                cfg["riverflash"]["stop_after_render"] = False
                core.save_config(cfg)
                loaded = core.load_config()
                self.assertEqual(loaded["halogen"]["kv_slots"], 3)
                self.assertIs(loaded["halogen"]["vision"], False)
                self.assertEqual(loaded["deepriver"]["port"], 8092)
                self.assertIs(loaded["riverflash"]["stop_after_render"], False)
                (tmp_path / "config" / "launcher.json").write_text("{invalide", encoding="utf-8")
                with self.assertRaises(core.LauncherError):
                    core.load_config()


class CliTests(unittest.TestCase):
    def _run(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(ROOT / "brlauncher"), *args],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=40,
        )

    def test_status_json_and_dry_runs_do_not_start_engines(self) -> None:
        proc = self._run("status", "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertIn("resources", payload)
        self.assertIn("halogen", payload)
        self.assertIn("deepriver", payload)
        self.assertIn("guard_blockers", payload)
        halogen_owned = payload["halogen"]["owned"]
        deepriver_owned = payload["deepriver"]["owned"]

        dry = self._run(
            "halogen", "start", "qwen4-35b-a3b-ht4-abliterated-fp8g", "--dry-run"
        )
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertIn("HALOGEN_MODEL_ID=halogen-qwen4-35b-a3b-ht4-abliterated-fp8g", dry.stdout)
        self.assertIn("127.0.0.1:8741:8741", dry.stdout)

        dry_dr = self._run("deepriver", "start", "flash", "--dry-run")
        self.assertEqual(dry_dr.returncode, 0, dry_dr.stderr)
        self.assertIn("DeepRiver-V4.1-Flash", dry_dr.stdout)
        self.assertIn("--config", dry_dr.stdout)
        self.assertIn("--profile flash", dry_dr.stdout)

        # Les commandes dry-run et status ne doivent démarrer/arrêter aucun moteur :
        # l'état de possession live (souvent faux, parfois vrai selon la session) reste identique.
        payload2 = json.loads(self._run("status", "--json").stdout)
        self.assertEqual(payload2["halogen"]["owned"], halogen_owned)
        self.assertEqual(payload2["deepriver"]["owned"], deepriver_owned)

    def test_gateway_npu_riverflash_status_commands_are_read_only(self) -> None:
        gw = self._run("gateway", "status", "--json")
        self.assertEqual(gw.returncode, 0, gw.stderr)
        gw_payload = json.loads(gw.stdout)
        self.assertIn("daemon_running", gw_payload)
        self.assertIn("gateway_base_url", gw_payload)
        self.assertTrue(gw_payload["gateway_base_url"].endswith(":8740"))

        models = self._run("npu", "models", "--json")
        self.assertEqual(models.returncode, 0, models.stderr)
        models_payload = json.loads(models.stdout)
        self.assertIn("models", models_payload)
        self.assertEqual(len(models_payload["models"]), 30)
        self.assertTrue(all("ready" in row and "missing_count" in row for row in models_payload["models"]))

        rf = self._run("riverflash", "status", "--json")
        self.assertEqual(rf.returncode, 0, rf.stderr)
        rf_payload = json.loads(rf.stdout)
        self.assertTrue(rf_payload["ok"])
        self.assertIn("freefield", rf_payload)
        self.assertIn("active", rf_payload)
        self.assertIn("workflow_id", rf_payload)

    def test_npu_cli_selection_configure_and_download_confirmation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="brlauncher-cli-npu-") as tmp:
            tmp_path = Path(tmp)
            home = tmp_path / "home"
            home.mkdir()
            (home / "catalog").symlink_to(ROOT / "catalog", target_is_directory=True)
            model_dir = tmp_path / "models"
            cfg_dir = home / "config"
            cfg_dir.mkdir()
            (cfg_dir / "launcher.json").write_text(
                json.dumps({"npu": {"model_dir": str(model_dir)}}), encoding="utf-8"
            )
            env = dict(os.environ)
            env["BRLAUNCHER_HOME"] = str(home)

            def run(*args: str) -> subprocess.CompletedProcess[str]:
                return subprocess.run(
                    [sys.executable, str(ROOT / "brlauncher"), *args],
                    cwd=str(ROOT),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=40,
                )

            # Catalogue réel (lecture seule), répertoire modèles vide et isolé.
            listed = run("npu", "models", "--json")
            self.assertEqual(listed.returncode, 0, listed.stderr)
            payload = json.loads(listed.stdout)
            self.assertEqual(payload["model_dir"], str(model_dir))
            self.assertEqual(len(payload["models"]), 30)
            self.assertFalse(payload["selection"]["explicit"])
            self.assertEqual(payload["selection"]["models"], [])
            self.assertTrue(all(row["category"] for row in payload["models"]))
            self.assertTrue(all(not row["ready"] for row in payload["models"]))

            configured = run(
                "npu", "configure",
                "--models", "qwen3-asr-0.6b,qwen3-tts-0.6b-customvoice,qwen3.5-2b",
                "--choice", "tts=qwen3-tts-0.6b-customvoice",
                "--choice", "chat=qwen3.5-2b",
                "--keep-asr", "on",
                "--keep-tts", "on",
                "--json",
            )
            self.assertEqual(configured.returncode, 0, configured.stderr)
            conf_payload = json.loads(configured.stdout)
            self.assertTrue(conf_payload["saved"])
            selection = conf_payload["selection"]
            self.assertTrue(selection["explicit"])
            self.assertEqual(
                selection["models"],
                ["qwen3-asr-0.6b", "qwen3-tts-0.6b-customvoice", "qwen3.5-2b"],
            )
            self.assertEqual(
                selection["keep_warm"],
                ["qwen3-asr-0.6b", "qwen3-tts-0.6b-customvoice"],
            )
            self.assertTrue(selection["keep_asr"])
            self.assertTrue(selection["keep_tts"])
            self.assertEqual(selection["choices"]["tts"], "qwen3-tts-0.6b-customvoice")
            self.assertEqual(selection["choices"]["chat"], "qwen3.5-2b")
            saved = json.loads((cfg_dir / "launcher.json").read_text(encoding="utf-8"))
            self.assertEqual(
                saved["npu"]["models"],
                ["qwen3-asr-0.6b", "qwen3-tts-0.6b-customvoice", "qwen3.5-2b"],
            )
            self.assertEqual(
                saved["npu"]["keep_warm"],
                ["qwen3-asr-0.6b", "qwen3-tts-0.6b-customvoice"],
            )
            self.assertNotIn("keep_tts", saved["npu"])
            self.assertEqual(saved["npu"]["choices"]["tts"], "qwen3-tts-0.6b-customvoice")

            # Deux ASR ou choix incompatible : refusé, config disque inchangée.
            before = (cfg_dir / "launcher.json").read_text(encoding="utf-8")
            bad_asr = run("npu", "configure", "--models", "qwen3-asr-0.6b,qwen3-asr-1.7b", "--json")
            self.assertNotEqual(bad_asr.returncode, 0)
            self.assertIn("Un seul modèle ASR", bad_asr.stderr)
            bad_choice = run("npu", "configure", "--choice", "chat=qwen3-asr-0.6b", "--json")
            self.assertNotEqual(bad_choice.returncode, 0)
            self.assertIn("convient pas", bad_choice.stderr)
            self.assertEqual((cfg_dir / "launcher.json").read_text(encoding="utf-8"), before)

            # Relecture : modèles cochés signalés dans la liste.
            relisted = json.loads(run("npu", "models", "--json").stdout)
            selected = {row["id"] for row in relisted["models"] if row["selected"]}
            self.assertEqual(
                selected,
                {"qwen3-asr-0.6b", "qwen3-tts-0.6b-customvoice", "qwen3.5-2b"},
            )
            self.assertEqual(relisted["selection"]["choices"]["chat"], "qwen3.5-2b")
            self.assertFalse(model_dir.exists())

            # Sans --yes et hors terminal : refus explicite, aucun téléchargement.
            refused = run("npu", "download", "qwen3.5-2b", "--json")
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("--yes", refused.stderr)
            self.assertFalse(model_dir.exists())

            cleared = json.loads(run("npu", "configure", "--models", "", "--json").stdout)
            self.assertEqual(cleared["selection"]["models"], [])
            self.assertEqual(cleared["selection"]["choices"]["tts"], "")
            nothing = run("npu", "download", "--json")
            self.assertNotEqual(nothing.returncode, 0)
            self.assertIn("aucun modèle NPU sélectionné", nothing.stderr)
            self.assertFalse(model_dir.exists())

            # Configuration sans patch : simple lecture, fichier inchangé.
            before_readonly = (cfg_dir / "launcher.json").read_text(encoding="utf-8")
            readonly = run("npu", "configure", "--json")
            self.assertEqual(readonly.returncode, 0, readonly.stderr)
            self.assertFalse(json.loads(readonly.stdout)["saved"])
            self.assertEqual(
                (cfg_dir / "launcher.json").read_text(encoding="utf-8"),
                before_readonly,
            )



    def test_riverfield_cli_status_configure_and_daemon_requirements(self) -> None:
        with tempfile.TemporaryDirectory(prefix="brlauncher-cli-rf-") as tmp:
            tmp_path = Path(tmp)
            home = tmp_path / "home"
            home.mkdir()
            (home / "catalog").symlink_to(ROOT / "catalog", target_is_directory=True)
            ff_dir = tmp_path / "freefield"
            apps_dir = ff_dir / "apps" / "rf-app"
            apps_dir.mkdir(parents=True)
            (apps_dir / "app.json").write_text(json.dumps({
                "id": "rf-app",
                "name": "RF App",
                "section": "video",
                "riverflash": True,
                "models": [{"dir": "diffusion_models", "file": "m.safetensors"}],
            }), encoding="utf-8")
            models_dir = tmp_path / "models"
            (models_dir / "diffusion_models").mkdir(parents=True)
            (models_dir / "diffusion_models" / "m.safetensors").write_bytes(b"w")
            comfy_root = tmp_path / "ComfyUI"
            (comfy_root / "models").mkdir(parents=True)
            bin_path = tmp_path / "rf_cli"
            bin_path.write_text("#!/bin/sh\n", encoding="utf-8")
            log_dir = tmp_path / "logs"
            log_dir.mkdir()
            (log_dir / "ports.env").write_text(
                "GATEWAY_PORT=32994\nCOMFY_PORT=32995\nPROXY_PORT=32996\n", encoding="utf-8"
            )
            (ff_dir / ".env").write_text(
                "PORT=32991\nRIVERFIELD_MCP_PORT=32992\nRIVERFIELD_CONSOLE_PORT=32993\n"
                "COMFY_BASE_URL=http://127.0.0.1:32994\n"
                f"RIVERFLASH_BIN={bin_path}\nRIVERFLASH_MODELS={models_dir}\nCOMFYUI_ROOT={comfy_root}\n",
                encoding="utf-8",
            )
            (home / "config").mkdir()
            (home / "config" / "launcher.json").write_text(json.dumps({
                "riverflash": {
                    "freefield_dir": str(ff_dir),
                    "mcp_url": "",
                    "comfyui_root": str(comfy_root),
                }
            }), encoding="utf-8")
            env = dict(os.environ)
            env["BRLAUNCHER_HOME"] = str(home)
            env["RIVERFIELD_LOG"] = str(log_dir)
            env.pop("BRLAUNCHER_GUI_SMOKE_MS", None)

            def run(*args: str) -> subprocess.CompletedProcess[str]:
                return subprocess.run(
                    [sys.executable, str(ROOT / "brlauncher"), *args],
                    cwd=str(ROOT),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )

            status = run("riverfield", "status", "--apps", "--json")
            self.assertEqual(status.returncode, 0, status.stderr)
            payload = json.loads(status.stdout)
            self.assertTrue(payload["ok"])
            self.assertIn("keep_warm", payload)
            self.assertIn("urls", payload)
            self.assertEqual(payload["urls"]["studio"], "http://127.0.0.1:32991")
            self.assertEqual(payload["apps_summary"]["total"], 1)
            self.assertEqual(payload["apps_summary"]["ready"], 1)
            self.assertEqual([app["id"] for app in payload["apps"]], ["rf-app"])
            self.assertEqual(payload["models"]["riverflash"]["missing_required"], [])

            text = run("riverfield", "status", "--apps")
            self.assertEqual(text.returncode, 0, text.stderr)
            self.assertIn("keep-warm", text.stdout)
            self.assertIn("rf-app", text.stdout)
            self.assertIn("PRÊTE", text.stdout)

            # Configuration locale sans daemon (écriture dans le home temporaire).
            configured = run(
                "riverfield", "configure",
                "--keep-warm", "on",
                "--keep-warm-ttl", "42",
                "--workflow-id", " h3-fl2va-riverflash ",
                "--json",
            )
            self.assertEqual(configured.returncode, 0, configured.stderr)
            conf_payload = json.loads(configured.stdout)
            self.assertTrue(conf_payload["keep_warm"])
            self.assertEqual(conf_payload["keep_warm_ttl_s"], 42)
            saved = json.loads((home / "config" / "launcher.json").read_text(encoding="utf-8"))
            self.assertTrue(saved["riverflash"]["keep_warm"])
            self.assertEqual(saved["riverflash"]["keep_warm_ttl_s"], 42)
            self.assertEqual(saved["riverflash"]["workflow_id"], "h3-fl2va-riverflash")
            self.assertEqual(saved["riverflash"]["freefield_dir"], str(ff_dir))

            before = (home / "config" / "launcher.json").read_text(encoding="utf-8")
            bad = run("riverfield", "configure", "--keep-warm-ttl", "1", "--json")
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("compris entre", bad.stderr)
            self.assertEqual((home / "config" / "launcher.json").read_text(encoding="utf-8"), before)
            nothing = run("riverfield", "configure", "--json")
            self.assertNotEqual(nothing.returncode, 0)
            self.assertIn("Aucune option", nothing.stderr)

            # Actions nécessitant le daemon : refus clair, aucun démarrage.
            for argv in (
                ("riverfield", "start", "--json"),
                ("riverfield", "media-search", "--json", "--query", "test"),
                ("riverfield", "media-inspect", "--json", "--asset-id", "a1"),
                ("riverfield", "assemble", "--json", "--asset-id", "a1"),
                ("riverfield", "workflows", "--json"),
                ("riverfield", "render", "--json", "--prompt", "x"),
            ):
                proc = run(*argv)
                self.assertNotEqual(proc.returncode, 0, argv)
                self.assertIn("daemon gateway", proc.stderr)

            # Stop local sans instance possédée : ne touche à aucun processus.
            stop = run("riverfield", "stop", "--yes", "--json")
            self.assertEqual(stop.returncode, 0, stop.stderr)
            stop_payload = json.loads(stop.stdout)
            self.assertTrue(stop_payload["ok"])
            self.assertFalse(stop_payload["stopped"])
            self.assertFalse(stop_payload["external"])

            # Alias historique riverflash accepté pour status.
            alias = run("riverflash", "status", "--json")
            self.assertEqual(alias.returncode, 0, alias.stderr)
            self.assertTrue(json.loads(alias.stdout)["ok"])



    def test_gui_smoke_with_riverfield_inventory(self) -> None:
        try:
            import gi
            gi.require_version("Gtk", "4.0")
            gi.require_version("Adw", "1")
            from gi.repository import Adw, Gtk  # noqa: F401
        except Exception as error:
            self.skipTest(f"GTK4/libadwaita indisponible : {error}")
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            self.skipTest("aucun affichage graphique disponible")

        with tempfile.TemporaryDirectory(prefix="brlauncher-gui-smoke-") as tmp:
            tmp_path = Path(tmp)
            home = tmp_path / "home"
            home.mkdir()
            (home / "catalog").symlink_to(ROOT / "catalog", target_is_directory=True)
            ff_dir = tmp_path / "freefield"
            apps_dir = ff_dir / "apps"
            for app_id, section, riverflash, models in (
                ("rf-ready", "video", True, [{"dir": "diffusion_models", "file": "m.safetensors"}]),
                ("comfy-missing", "image", False, [{"dir": "checkpoints", "file": "absent.safetensors"}]),
            ):
                folder = apps_dir / app_id
                folder.mkdir(parents=True)
                (folder / "app.json").write_text(json.dumps({
                    "id": app_id,
                    "name": app_id,
                    "section": section,
                    "riverflash": riverflash,
                    "models": models,
                }), encoding="utf-8")
            models_dir = tmp_path / "rf-models"
            (models_dir / "diffusion_models").mkdir(parents=True)
            (models_dir / "diffusion_models" / "m.safetensors").write_bytes(b"w")
            comfy_root = tmp_path / "ComfyUI"
            (comfy_root / "models").mkdir(parents=True)
            bin_path = tmp_path / "rf_cli"
            bin_path.write_text("#!/bin/sh\n", encoding="utf-8")
            log_dir = tmp_path / "logs"
            log_dir.mkdir()
            (log_dir / "ports.env").write_text(
                "GATEWAY_PORT=33994\nCOMFY_PORT=33995\nPROXY_PORT=33996\n", encoding="utf-8"
            )
            (ff_dir / ".env").write_text(
                "PORT=33991\nRIVERFIELD_MCP_PORT=33992\nRIVERFIELD_CONSOLE_PORT=33993\n"
                "COMFY_BASE_URL=http://127.0.0.1:33994\n"
                f"RIVERFLASH_BIN={bin_path}\nRIVERFLASH_MODELS={models_dir}\nCOMFYUI_ROOT={comfy_root}\n",
                encoding="utf-8",
            )
            (home / "config").mkdir()
            (home / "config" / "launcher.json").write_text(json.dumps({
                "npu": {"model_dir": str(tmp_path / "npu-models")},
                "riverflash": {
                    "freefield_dir": str(ff_dir),
                    "mcp_url": "",
                    "comfyui_root": str(comfy_root),
                },
            }), encoding="utf-8")
            env = dict(os.environ)
            env["BRLAUNCHER_HOME"] = str(home)
            env["RIVERFIELD_LOG"] = str(log_dir)
            env["BRLAUNCHER_GUI_SMOKE_MS"] = "1500"
            env.pop("BRLAUNCHER_GUI_NON_UNIQUE", None)
            proc = subprocess.run(
                [sys.executable, str(ROOT / "brlauncher"), "gui"],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=45,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            lines = [line for line in proc.stdout.splitlines() if line.startswith("GUI_SMOKE")]
            self.assertTrue(lines, proc.stdout + proc.stderr)
            self.assertNotIn("GUI_SMOKE_REFRESH_ERROR", proc.stdout)
            smoke = lines[0]
            self.assertTrue(smoke.startswith("GUI_SMOKE_OK"), smoke)
            self.assertIn("hal_rows=33", smoke)
            self.assertIn("hal_update_btns=2", smoke)
            self.assertIn("hal_download_btns=2", smoke)
            self.assertIn("npu_rows=30", smoke)
            self.assertIn("rf_apps=2", smoke)
            self.assertIn("rf_ready=1", smoke)
            self.assertIn("rf_freefield=0", smoke)


class HarnessEnvTests(unittest.TestCase):
    def _manager(self, root: Path) -> harness_mod.HarnessManager:
        cfg = copy.deepcopy(core.default_config())
        cfg["harness"]["dir"] = str(root / "dsh")
        with mock.patch.object(core, "launcher_dir", return_value=root):
            return harness_mod.HarnessManager(cfg)

    def test_child_env_prefixes_resolved_directories_and_preserves_path(self) -> None:
        with tempfile.TemporaryDirectory(prefix="brlauncher-harness-env-") as tmp:
            root = Path(tmp)
            node_bin = root / "nvm" / "node" / "bin"
            pnpm_bin = root / "pnpm" / "bin"
            node_bin.mkdir(parents=True)
            pnpm_bin.mkdir(parents=True)
            node = node_bin / "node"
            pnpm = pnpm_bin / "pnpm"
            node.write_text("#!/bin/sh\n", encoding="utf-8")
            pnpm.write_text("#!/bin/sh\n", encoding="utf-8")
            manager = self._manager(root)
            with mock.patch.dict(
                os.environ, {"PATH": "/usr/bin:/bin", "CUSTOM": "keep"}, clear=False
            ), mock.patch.object(manager, "_resolve_executable", return_value=str(pnpm)):
                env = manager._child_env([str(node)])
            self.assertEqual(
                env["PATH"],
                f"{node_bin.resolve()}{os.pathsep}{pnpm_bin.resolve()}{os.pathsep}/usr/bin:/bin",
            )
            self.assertEqual(env["CUSTOM"], "keep")

            # pnpm dans le même répertoire que node : pas de doublon dans le PATH.
            node_and_pnpm = node_bin / "pnpm"
            node_and_pnpm.write_text("#!/bin/sh\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"PATH": "/usr/bin"}, clear=False), mock.patch.object(
                manager, "_resolve_executable", return_value=str(node_and_pnpm)
            ):
                env = manager._child_env([str(node)])
            self.assertEqual(env["PATH"], f"{node_bin.resolve()}{os.pathsep}/usr/bin")

    def test_child_env_tolerates_missing_pnpm(self) -> None:
        with tempfile.TemporaryDirectory(prefix="brlauncher-harness-env-") as tmp:
            root = Path(tmp)
            node_bin = root / "bin"
            node_bin.mkdir()
            node = node_bin / "node"
            node.write_text("#!/bin/sh\n", encoding="utf-8")
            manager = self._manager(root)
            with mock.patch.dict(os.environ, {"PATH": "/usr/bin"}, clear=False), mock.patch.object(
                manager,
                "_resolve_executable",
                side_effect=harness_mod.HarnessError("absent"),
            ):
                env = manager._child_env([str(node)])
            self.assertEqual(
                env["PATH"], f"{node_bin.resolve()}{os.pathsep}/usr/bin"
            )


class GatewayTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="brlauncher-gw-test-")
        self.tmp = Path(self._tmp.name)
        self.env = mock.patch.dict(os.environ, {"BRLAUNCHER_HOME": str(self.tmp)})
        self.env.start()
        self.cfg = copy.deepcopy(core.default_config())
        # Le catalogue réel est nécessaire pour construire les routes (lecture seule).
        (self.tmp / "catalog").symlink_to(ROOT / "catalog", target_is_directory=True)

    def tearDown(self) -> None:
        self.env.stop()
        self._tmp.cleanup()

    def test_gateway_state_is_empty_and_offline_without_daemon(self) -> None:
        import brlauncher_gateway as gw

        state = gw.gateway_state(self.cfg)
        self.assertFalse(state["daemon_running"])
        self.assertFalse(state["stale_state"])
        self.assertEqual(state["port"], 8740)
        self.assertEqual(state["npu_port"], 8742)
        self.assertEqual(state["mcp_port"], 8743)
        with mock.patch.object(gw, "_http_json_local") as http_mock:
            status = gw.gateway_status(self.cfg)
        http_mock.assert_not_called()
        self.assertFalse(status["running"])
        self.assertIsNone(status["llm"])

    def test_build_routes_covers_halogen_deepriver_and_alias(self) -> None:
        import brlauncher_gateway as gw

        routes = gw.build_routes(self.cfg)
        halogen_ids = [route for route in routes.values() if route.engine == "halogen"]
        deepriver_ids = [route for route in routes.values() if route.engine == "deepriver"]
        self.assertTrue(halogen_ids)
        self.assertTrue(deepriver_ids)
        alias = routes.get("blackriver-deepriver-flash-1214")
        self.assertIsNotNone(alias)
        assert alias is not None
        self.assertEqual(alias.engine, "deepriver")
        self.assertEqual(alias.key, "flash")
        self.assertIn("halogen-qwen4-35b-a3b-ht4-abliterated-fp8g", routes)
        # SelfSynth dispose désormais d'un programme épinglé et d'une route dédiée.
        self.assertIn("halogen-selfsynth-halogen-loom", routes)
        self.assertEqual(routes["halogen-selfsynth-halogen-loom"].key, "selfsynth-halogen-loom")
        self.assertEqual(routes["halogen-selfsynth-halogen-loom"].engine, "halogen")

    def test_supervisor_lease_stops_engine_blocks_llm_then_releases(self) -> None:
        import brlauncher_gateway as gw

        engines = {"halogen": None, "deepriver": None}
        calls: list[str] = []

        def halogen_status(_cfg: Any, query_health: bool = False) -> dict[str, Any]:
            running = engines["halogen"] is not None
            return {
                "owned": running, "running": running, "ready": running,
                "model_id": engines["halogen"], "model_present": True,
            }

        def deepriver_status(_cfg: Any, query_health: bool = False) -> dict[str, Any]:
            running = engines["deepriver"] is not None
            return {
                "owned": running, "running": running, "ready": running,
                "profile": engines["deepriver"],
            }

        def start_halogen(key: str, _cfg: Any, **_kwargs: Any) -> dict[str, Any]:
            calls.append(f"start_halogen:{key}")
            engines["halogen"] = "halogen-m1"
            return {"record": {"model_id": "halogen-m1"}}

        def start_deepriver(key: str, _cfg: Any, **_kwargs: Any) -> dict[str, Any]:
            calls.append(f"start_deepriver:{key}")
            engines["deepriver"] = key
            return {"record": {"profile": key}}

        def stop_halogen(_cfg: Any) -> dict[str, Any]:
            calls.append("stop_halogen")
            engines["halogen"] = None
            return {"stopped": True}

        def stop_deepriver(_cfg: Any) -> dict[str, Any]:
            calls.append("stop_deepriver")
            engines["deepriver"] = None
            return {"stopped": True}

        routes = {
            "halogen-m1": gw.ModelRoute("halogen-m1", "halogen", "k1", "Halogen M1"),
            "deepriver-m2": gw.ModelRoute("deepriver-m2", "deepriver", "flash", "DeepRiver Flash"),
        }
        sup = gw.GatewaySupervisor(
            self.cfg,
            routes=routes,
            adopt=False,
            adopt_lease=False,
            start_halogen_fn=start_halogen,
            start_deepriver_fn=start_deepriver,
            stop_halogen_fn=stop_halogen,
            stop_deepriver_fn=stop_deepriver,
            halogen_status_fn=halogen_status,
            deepriver_status_fn=deepriver_status,
            memory_fn=lambda: {"gtt_total_gib": 64.0, "gtt_free_gib": 60.0},
            workloads_fn=lambda: [],
        )

        route, url = sup.acquire("halogen-m1")
        self.assertEqual(route.engine, "halogen")
        self.assertTrue(url.endswith(":8741/v1"))
        self.assertEqual(engines["halogen"], "halogen-m1")
        sup.release(route)
        self.assertEqual(sup.snapshot()["in_flight"], 0)

        lease = sup.acquire_lease("riverfield", label="test-render")
        self.assertEqual(lease["owner"], "riverfield")
        self.assertEqual(lease["state"], "active")
        self.assertIn("stop_halogen", calls)
        self.assertIsNone(engines["halogen"])
        self.assertEqual(sup.snapshot()["phase"], "leased")
        self.assertTrue((self.tmp / "state" / "gateway-lease.json").is_file())

        with self.assertRaises(gw.GatewayError) as ctx:
            sup.acquire("halogen-m1", timeout=0.05)
        self.assertEqual(ctx.exception.code, "gpu_leased")
        with self.assertRaises(gw.GatewayError) as ctx2:
            sup.acquire_lease("another-owner", timeout=0.05)
        self.assertEqual(ctx2.exception.code, "lease_busy")
        with self.assertRaises(gw.GatewayError) as ctx3:
            sup.release_lease("another-owner")
        self.assertEqual(ctx3.exception.code, "lease_not_owner")

        released = sup.release_lease("riverfield")
        self.assertTrue(released["released"])
        self.assertIsNone(sup.lease_snapshot()["lease"])
        self.assertEqual(sup.snapshot()["phase"], "idle")

        route2, _url2 = sup.acquire("deepriver-m2")
        self.assertEqual(route2.engine, "deepriver")
        self.assertEqual(engines["deepriver"], "flash")
        self.assertIn("start_deepriver:flash", calls)
        sup.release(route2)
        self.assertEqual(sup.snapshot()["phase"], "ready")

    def test_supervisor_switches_between_engines_and_evicts_after_ttl(self) -> None:
        import brlauncher_gateway as gw

        now = [1000.0]
        engines = {"halogen": None, "deepriver": None}
        calls: list[str] = []

        def halogen_status(_cfg: Any, query_health: bool = False) -> dict[str, Any]:
            running = engines["halogen"] is not None
            return {"owned": running, "running": running, "ready": running, "model_id": engines["halogen"], "model_present": True}

        def deepriver_status(_cfg: Any, query_health: bool = False) -> dict[str, Any]:
            running = engines["deepriver"] is not None
            return {"owned": running, "running": running, "ready": running, "profile": engines["deepriver"]}

        def start_halogen(_key: str, _cfg: Any, **_kw: Any) -> dict[str, Any]:
            calls.append("start_halogen")
            engines["halogen"] = "halogen-m1"
            return {"record": {"model_id": "halogen-m1"}}

        def start_deepriver(key: str, _cfg: Any, **_kw: Any) -> dict[str, Any]:
            calls.append("start_deepriver")
            engines["deepriver"] = key
            return {"record": {"profile": key}}

        def stop_halogen(_cfg: Any) -> dict[str, Any]:
            calls.append("stop_halogen")
            engines["halogen"] = None
            return {"stopped": True}

        def stop_deepriver(_cfg: Any) -> dict[str, Any]:
            calls.append("stop_deepriver")
            engines["deepriver"] = None
            return {"stopped": True}

        routes = {
            "halogen-m1": gw.ModelRoute("halogen-m1", "halogen", "k1", "Halogen M1"),
            "deepriver-m2": gw.ModelRoute("deepriver-m2", "deepriver", "flash", "DeepRiver Flash"),
        }
        sup = gw.GatewaySupervisor(
            self.cfg,
            routes=routes,
            adopt=False,
            adopt_lease=False,
            start_halogen_fn=start_halogen,
            start_deepriver_fn=start_deepriver,
            stop_halogen_fn=stop_halogen,
            stop_deepriver_fn=stop_deepriver,
            halogen_status_fn=halogen_status,
            deepriver_status_fn=deepriver_status,
            memory_fn=lambda: {"gtt_total_gib": 64.0, "gtt_free_gib": 60.0},
            workloads_fn=lambda: [],
            clock_fn=lambda: now[0],
            wait_fn=lambda seconds: now.__setitem__(0, now[0] + seconds),
        )
        r1, _ = sup.acquire("halogen-m1")
        sup.release(r1)
        r2, _ = sup.acquire("deepriver-m2")
        self.assertIsNone(engines["halogen"])
        self.assertEqual(engines["deepriver"], "flash")
        self.assertIn("stop_halogen", calls)
        self.assertEqual(sup.snapshot()["stats"]["switches"], 2)
        sup.release(r2)

        now[0] += 601.0
        self.assertTrue(sup.evict_idle_once())
        self.assertIsNone(engines["deepriver"])
        snap = sup.snapshot()
        self.assertEqual(snap["phase"], "idle")
        self.assertIsNone(snap["active_model"])
        self.assertEqual(snap["stats"]["evictions"], 1)



    def test_supervisor_preempts_riverfield_without_blocking_tick(self) -> None:
        import brlauncher_gateway as gw

        started = threading.Event()
        release = threading.Event()
        calls: list[str] = []
        cond_free: list[bool] = []
        sup_holder: dict[str, Any] = {}

        def preempt(reason: str) -> dict[str, Any]:
            calls.append(reason)
            sup = sup_holder["sup"]
            acquired = sup.cond.acquire(timeout=1.0)
            if acquired:
                sup.cond.release()
            cond_free.append(bool(acquired))
            started.set()
            release.wait(5.0)
            return {"preempted": True, "busy": False, "reason": reason}

        sup = gw.GatewaySupervisor(
            self.cfg,
            routes={},
            adopt=False,
            adopt_lease=False,
            halogen_status_fn=lambda _cfg, query_health=False: {"owned": False, "running": False},
            deepriver_status_fn=lambda _cfg, query_health=False: {"owned": False, "running": False},
            memory_fn=lambda: {"gtt_total_gib": 64.0, "gtt_free_gib": 60.0},
            workloads_fn=lambda: [],
            preempt_fn=preempt,
        )
        sup_holder["sup"] = sup
        lease = sup.acquire_lease("riverfield", label="keep-warm")
        self.assertEqual(lease["state"], "active")

        # Sans attente LLM/bail, le tick ne déclenche rien.
        self.assertFalse(sup._maybe_preempt_riverfield())

        with sup.cond:
            sup._llm_waiters = 1
        t0 = time.monotonic()
        sup.ttl_tick()
        self.assertLess(time.monotonic() - t0, 1.0)
        self.assertTrue(started.wait(3.0))
        self.assertEqual(calls, ["llm_waiting"])
        self.assertEqual(cond_free, [True])

        # Pendant la préemption en cours, aucun second lancement.
        self.assertFalse(sup._maybe_preempt_riverfield())
        release.set()
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            with sup.cond:
                if not sup._preempting:
                    break
            time.sleep(0.01)
        with sup.cond:
            self.assertFalse(sup._preempting)
            self.assertEqual(sup._llm_waiters, 1)
            sup._llm_waiters = 0
            sup._lease_waiters = 1

        # Un bail en attente déclenche aussi la préemption (thread immédiat ici).
        self.assertTrue(sup._maybe_preempt_riverfield())
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            with sup.cond:
                if not sup._preempting and len(calls) >= 2:
                    break
            time.sleep(0.01)
        with sup.cond:
            sup._lease_waiters = 0
        self.assertEqual(calls, ["llm_waiting", "lease_waiting"])

        # Un bail détenu par un autre propriétaire n'est jamais préempté.
        sup.release_lease("riverfield")
        sup.acquire_lease("manual-other", label="autre")
        with sup.cond:
            sup._llm_waiters = 1
        self.assertFalse(sup._maybe_preempt_riverfield())
        with sup.cond:
            sup._llm_waiters = 0


    def test_supervisor_unlimited_acquire_waits_for_lease_and_honors_cancel(self) -> None:
        import brlauncher_gateway as gw

        engines = {"halogen": None}
        calls: list[str] = []

        def halogen_status(_cfg: Any, query_health: bool = False) -> dict[str, Any]:
            running = engines["halogen"] is not None
            return {"owned": running, "running": running, "ready": running, "model_id": engines["halogen"], "model_present": True}

        def start_halogen(_key: str, _cfg: Any, **_kw: Any) -> dict[str, Any]:
            calls.append("start_halogen")
            engines["halogen"] = "halogen-m1"
            return {"record": {"model_id": "halogen-m1"}}

        def stop_halogen(_cfg: Any) -> dict[str, Any]:
            calls.append("stop_halogen")
            engines["halogen"] = None
            return {"stopped": True}

        routes = {"halogen-m1": gw.ModelRoute("halogen-m1", "halogen", "k1", "Halogen M1")}
        sup = gw.GatewaySupervisor(
            self.cfg,
            routes=routes,
            adopt=False,
            adopt_lease=False,
            start_halogen_fn=start_halogen,
            stop_halogen_fn=stop_halogen,
            halogen_status_fn=halogen_status,
            deepriver_status_fn=lambda _cfg, query_health=False: {"owned": False, "running": False},
            memory_fn=lambda: {"gtt_total_gib": 64.0, "gtt_free_gib": 60.0},
            workloads_fn=lambda: [],
        )
        # queue_timeout_s = 0 (défaut) : pas de plafond d'attente.
        self.assertEqual(self.cfg["gateway"]["queue_timeout_s"], 0)
        sup.acquire_lease("riverfield", label="long-render")

        box: dict[str, Any] = {}

        def waiter() -> None:
            try:
                route, url = sup.acquire("halogen-m1")
                box["result"] = (route.model_id, url)
            except BaseException as error:  # noqa: BLE001
                box["error"] = error

        thread = threading.Thread(target=waiter)
        thread.start()
        time.sleep(0.15)
        self.assertTrue(thread.is_alive(), "l'acquéreur ne doit pas expirer pendant le bail")
        self.assertEqual(sup.snapshot()["in_flight"], 0)
        sup.release_lease("riverfield")
        thread.join(timeout=3.0)
        self.assertFalse(thread.is_alive())
        self.assertIn("result", box, box.get("error"))
        self.assertTrue(str(box["result"][1]).endswith(":8741/v1"))
        self.assertEqual(sup.snapshot()["in_flight"], 1)
        sup.release(sup.validate_model("halogen-m1"))
        self.assertEqual(sup.snapshot()["in_flight"], 0)

        # Annulation pendant l'attente de bail : erreur 499 propre, aucun bail volé.
        sup.acquire_lease("riverfield", label="long-render-2")
        cancel = threading.Event()
        box2: dict[str, Any] = {}

        def waiter_cancel() -> None:
            try:
                sup.acquire("halogen-m1", cancel_event=cancel)
            except BaseException as error:  # noqa: BLE001
                box2["error"] = error

        thread2 = threading.Thread(target=waiter_cancel)
        thread2.start()
        time.sleep(0.1)
        cancel.set()
        thread2.join(timeout=3.0)
        self.assertFalse(thread2.is_alive())
        err = box2.get("error")
        self.assertIsInstance(err, gw.GatewayError)
        self.assertEqual(err.code, "client_disconnected")
        self.assertEqual(err.status, 499)
        self.assertEqual(sup.lease_snapshot()["lease"]["owner"], "riverfield")
        self.assertEqual(sup.snapshot()["in_flight"], 0)
        sup.release_lease("riverfield")

    def test_gateway_sse_early_headers_keepalive_error_and_cancel(self) -> None:
        import http.client
        import http.server
        import json as json_mod
        import time as time_mod

        import brlauncher_gateway as gw

        upstream_state: dict[str, Any] = {"requests": 0}

        class Upstream(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args: Any) -> None:
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length)
                upstream_state["requests"] += 1
                upstream_state["body"] = json_mod.loads(raw.decode("utf-8"))
                first = b'data: {"id":"chatcmpl-1","choices":[{"delta":{"content":"ok"}}]}\n\n'
                done = b"data: [DONE]\n\n"
                body = first + done
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                # Envoi volontairement coupé au milieu d'un événement SSE.
                cut = len(first) // 2
                self.wfile.write(first[:cut])
                self.wfile.flush()
                time_mod.sleep(0.02)
                self.wfile.write(first[cut:] + done)
                self.wfile.flush()

        upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        upstream_port = upstream.server_address[1]
        upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        upstream_thread.start()

        state: dict[str, Any] = {
            "gate": threading.Event(),
            "mode": "ok",
            "acquires": [],
            "releases": 0,
            "cancelled": False,
        }

        class FakeSupervisor:
            cfg = {"gateway": {"request_timeout_s": 0}}

            def validate_model(self, model_id: str) -> Any:
                if model_id != "m1":
                    raise gw.GatewayError(404, "model_not_found", f"Modèle inconnu : {model_id}")
                return gw.ModelRoute("m1", "halogen", "k1", "M1")

            def acquire(self, model_id: str, *, timeout: float | None = None, cancel_event: threading.Event | None = None) -> Any:
                state["acquires"].append({"model_id": model_id, "timeout": timeout})
                while not state["gate"].is_set():
                    if cancel_event is not None and cancel_event.is_set():
                        state["cancelled"] = True
                        raise gw.GatewayError(499, "client_disconnected", "Client parti.")
                    time_mod.sleep(0.01)
                if state["mode"] == "lease_error":
                    raise gw.GatewayError(503, "gpu_leased", "GPU réservé.", retry_after=30)
                route = gw.ModelRoute("m1", "halogen", "k1", "M1")
                return route, f"http://127.0.0.1:{upstream_port}/v1"

            def release(self, route: Any = None) -> None:
                state["releases"] += 1

            def snapshot(self) -> dict[str, Any]:
                return {}

            def lease_snapshot(self) -> dict[str, Any]:
                return {"lease": None}

        sup = FakeSupervisor()
        server = gw.GatewayHTTPServer(("127.0.0.1", 0), sup)
        port = server.server_address[1]
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()

        def request(payload: Any, *, raw_body: bytes | None = None) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            body = raw_body if raw_body is not None else json_mod.dumps(payload).encode("utf-8")
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=body,
                headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            )
            return conn, conn.getresponse()

        try:
            with mock.patch.object(gw, "GATEWAY_SSE_KEEPALIVE_S", 0.05):
                # 1) En-têtes SSE précoces + keepalives pendant l'attente, puis relais upstream.
                t0 = time_mod.monotonic()
                conn, resp = request({"model": "m1", "stream": True, "messages": [{"role": "user", "content": "salut"}]})
                self.assertEqual(resp.status, 200)
                self.assertIn("text/event-stream", str(resp.getheader("Content-Type") or ""))
                first_line = resp.readline()
                self.assertEqual(first_line, b": keepalive\n")
                self.assertEqual(resp.readline(), b"\n")
                headers_elapsed = time_mod.monotonic() - t0
                self.assertLess(headers_elapsed, 1.5, "les en-têtes doivent arriver avant l'attente du bail")
                # Un second keepalive arrive sans que le bail soit accordé.
                got_second = False
                deadline = time_mod.monotonic() + 2.0
                while time_mod.monotonic() < deadline:
                    line = resp.readline()
                    if line == b": keepalive\n":
                        got_second = True
                        self.assertEqual(resp.readline(), b"\n")
                        break
                    self.fail(f"ligne inattendue avant le second keepalive : {line!r}")
                self.assertTrue(got_second)
                self.assertFalse(state["gate"].is_set())
                state["gate"].set()
                rest = resp.read()
                conn.close()
                self.assertIn(b'"content":"ok"', rest)
                self.assertIn(b"data: [DONE]", rest)
                self.assertEqual(upstream_state["requests"], 1)
                self.assertEqual(upstream_state["body"]["model"], "m1")
                self.assertTrue(state["acquires"] and state["acquires"][0]["timeout"] is None)
                # release() est appelé par le worker SSE après la fin du flux.
                deadline = time_mod.monotonic() + 2.0
                while time_mod.monotonic() < deadline and state["releases"] < 1:
                    time_mod.sleep(0.01)
                self.assertEqual(state["releases"], 1)

                # 2) Erreur d'acquisition après en-têtes : événement SSE error, pas de coupure brute.
                state["mode"] = "lease_error"
                conn, resp = request({"model": "m1", "stream": True, "messages": []})
                self.assertEqual(resp.status, 200)
                self.assertIn("text/event-stream", str(resp.getheader("Content-Type") or ""))
                payload = resp.read()
                conn.close()
                self.assertIn(b"event: error\n", payload)
                self.assertIn(b'"code": "gpu_leased"', payload)
                self.assertNotIn(b"[DONE]", payload)
                self.assertEqual(upstream_state["requests"], 1)
                self.assertEqual(state["releases"], 1)

                # 3) Modèle inconnu ou JSON invalide : erreur JSON AVANT les en-têtes SSE.
                conn, resp = request({"model": "inconnu", "stream": True, "messages": []})
                self.assertEqual(resp.status, 404)
                self.assertIn("application/json", str(resp.getheader("Content-Type") or ""))
                body = json_mod.loads(resp.read())
                self.assertEqual(body["error"]["code"], "model_not_found")
                conn.close()
                conn, resp = request(None, raw_body=b"{invalide")
                self.assertEqual(resp.status, 400)
                self.assertIn("application/json", str(resp.getheader("Content-Type") or ""))
                conn.close()
                self.assertEqual(state["releases"], 1)

                # 4) Déconnexion client pendant l'attente : annulation propre sans release.
                state["mode"] = "ok"
                state["gate"] = threading.Event()
                state["cancelled"] = False
                releases_before = state["releases"]
                conn, resp = request({"model": "m1", "stream": True, "messages": []})
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.readline(), b": keepalive\n")
                conn.close()
                deadline = time_mod.monotonic() + 3.0
                while time_mod.monotonic() < deadline and not state["cancelled"]:
                    time_mod.sleep(0.02)
                self.assertTrue(state["cancelled"], "la déconnexion doit annuler l'attente du bail")
                self.assertEqual(state["releases"], releases_before)
        finally:
            server.shutdown()
            server.server_close()
            server_thread.join(timeout=5)
            upstream.shutdown()
            upstream.server_close()
            upstream_thread.join(timeout=5)


class NpuUnitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import brlauncher_npu as npu

        cls.npu = npu
        cls.catalog = npu.npu_catalog()

    def test_catalog_shape_and_plan_for_prepared_preset(self) -> None:
        npu = self.npu
        cat = self.catalog
        self.assertEqual(len(npu.npu_presets(cat)), 30)
        self.assertEqual(len(cat["manifest_entries"]), 37)
        self.assertEqual(len(cat["sources"]), 8)
        self.assertEqual(len(cat["added_checkpoint"]), 11)
        self.assertTrue(cat["image_xrt"])
        self.assertTrue(npu.image_has_xrt("ghcr.io/peonist-ai/halogen-flash-server:0.23.12"))
        self.assertTrue(npu.image_has_xrt("0.19.1"))
        self.assertFalse(npu.image_has_xrt("0.19.0"))
        plan = npu.npu_file_plan(cat, ["qwen3-asr-0.6b"])
        self.assertTrue(plan)
        self.assertTrue(all(row["id"] and row["name"] and row["size"] > 0 for row in plan))
        self.assertTrue(any(row["id"] == "qwen3-asr-0.6b" for row in plan))
        for row in plan:
            self.assertRegex(row["repo"], r"^[\w-]+/[\w.-]+$")
            self.assertRegex(row["revision"], r"^[a-f0-9]{40}$")

    def test_readiness_requires_all_files_in_one_owner_directory(self) -> None:
        npu = self.npu
        repo = "peonist-ai/fake-npu"
        rev = "a" * 40
        fake_catalog = {
            "presets": [{"id": "fake-model", "label": "Fake", "task": "chat"}],
            "manifest_entries": {
                "fake-model": {
                    "repo": repo,
                    "revision": rev,
                    "files": [
                        {"name": "one.bin", "size": 3, "sha256": "0" * 64},
                        {"name": "sub/two.bin", "size": 4, "sha256": "1" * 64},
                    ],
                }
            },
            "sources": {},
            "added_checkpoint": {},
        }
        with tempfile.TemporaryDirectory(prefix="brlauncher-npu-test-") as tmp:
            model_dir = Path(tmp)
            self.assertFalse(npu.inspect_model("fake-model", fake_catalog, model_dir)["ready"])
            base = model_dir / "npu" / "fake-model"
            (base / "sub").mkdir(parents=True)
            (base / "one.bin").write_bytes(b"abc")
            info = npu.inspect_model("fake-model", fake_catalog, model_dir)
            self.assertFalse(info["ready"])
            self.assertEqual(info["missing"], ["fake-model/sub/two.bin"])

            # Dossier révision partiel + base partiel : le split n'est pas lançable.
            rev_dir = model_dir / "npu" / ".revisions" / "fake-model" / rev
            (rev_dir / "sub").mkdir(parents=True)
            (rev_dir / "sub" / "two.bin").write_bytes(b"1234")
            info = npu.inspect_model("fake-model", fake_catalog, model_dir)
            self.assertFalse(info["ready"])
            self.assertTrue(info["missing"])
            self.assertTrue(all(m.startswith("fake-model/") for m in info["missing"]))

            # Dossier de base complet : prêt.
            (base / "sub" / "two.bin").write_bytes(b"1234")
            info = npu.inspect_model("fake-model", fake_catalog, model_dir)
            self.assertTrue(info["ready"])
            self.assertEqual(info["owners"]["fake-model"], str(base))
            self.assertEqual(len(npu.available_models({"npu": {"model_dir": str(model_dir)}}, fake_catalog)), 1)

            # Dossier révision complet seul : prêt, pointé sur la révision.
            (base / "one.bin").unlink()
            (base / "sub" / "two.bin").unlink()
            (rev_dir / "one.bin").write_bytes(b"abc")
            info = npu.inspect_model("fake-model", fake_catalog, model_dir)
            self.assertTrue(info["ready"])
            self.assertEqual(info["owners"]["fake-model"], str(rev_dir))

            # Taille incorrecte : non prêt.
            (rev_dir / "one.bin").write_bytes(b"abcd")
            self.assertFalse(npu.inspect_model("fake-model", fake_catalog, model_dir)["ready"])

    def test_worker_args_and_checkpoint_launch_contract(self) -> None:
        npu = self.npu
        repo = "peonist-ai/fake-npu"
        rev = "b" * 40
        fake_catalog = {
            "presets": [{"id": "fake-model", "label": "Fake", "task": "chat"}],
            "manifest_entries": {
                "fake-model": {"repo": repo, "revision": rev, "files": [{"name": "m.bin", "size": 1}], "checkpoint": "ckpt-owner"},
                "ckpt-owner": {"repo": repo, "revision": rev, "files": [{"name": "ckpt.bin", "size": 2}]},
            },
            "sources": {},
            "added_checkpoint": {
                "added-model": {
                    "name": "blackriver-added",
                    "servedModel": "blackriver-added",
                    "launchModel": "/models/blackriver-checkpoints/blackriver-added:qad",
                }
            },
        }
        # Modèle standard (sans checkpoint).
        fake_catalog["manifest_entries"]["added-model"] = {
            "repo": repo, "revision": rev, "files": [{"name": "a.bin", "size": 1}], "checkpoint": "ckpt-owner",
        }
        launch = npu._launch_spec(fake_catalog, "fake-model")
        self.assertFalse(launch["checkpoint"])
        self.assertEqual(launch["launch_model"], "fake-model")
        args = npu.npu_worker_args(
            container_name="blackriver-launcher-npu-worker",
            image="ghcr.io/peonist-ai/halogen-flash-server:0.23.12",
            model_dir=Path("/models"),
            model="fake-model",
            mounts=[("fake-model", Path("/host/fake-model")), ("ckpt-owner", Path("/host/ckpt"))],
            xrt_mounts=[],
            launch=launch,
            token="owner-token",
        )
        self.assertEqual(args[0], "run")
        self.assertIn("--pull=never", args)
        self.assertIn("127.0.0.1::8731", args)
        idx = args.index("--device")
        self.assertEqual(args[idx + 1], "/dev/accel/accel0")
        self.assertIn("--name", args)
        self.assertIn("blackriver-launcher-npu-worker", args)
        self.assertIn("/models:/models:ro", args)
        self.assertIn("/host/fake-model:/models/npu/fake-model:ro", args)
        self.assertIn(f"{core.LAUNCHER_LABEL_KEY}={core.LAUNCHER_LABEL_VALUE}", args)
        self.assertIn(f"{npu.OWNER_LABEL}=owner-token", args)
        self.assertIn(f"{npu.MODEL_LABEL}=fake-model", args)
        idx = args.index("-e")
        self.assertEqual(args[idx + 1], "_hg_npu_alone=1")
        self.assertIn("HALOGEN_NPU_MODELS=fake-model", args)
        self.assertEqual(args[-1], "ghcr.io/peonist-ai/halogen-flash-server:0.23.12")

        # Checkpoint ajouté : montage rw + launchModel converti.
        launch2 = npu._launch_spec(fake_catalog, "added-model")
        self.assertTrue(launch2["checkpoint"])
        self.assertEqual(launch2["checkpoint_name"], "blackriver-added")
        self.assertEqual(launch2["launch_model"], "/models/blackriver-checkpoints/blackriver-added:qad")
        args2 = npu.npu_worker_args(
            container_name="blackriver-launcher-npu-worker",
            image="img",
            model_dir=Path("/models"),
            model="added-model",
            mounts=[("added-model", Path("/host/added")), ("ckpt-owner", Path("/host/ckpt"))],
            xrt_mounts=[],
            launch=launch2,
            token="tok2",
        )
        self.assertIn("/host/ckpt:/models/blackriver-checkpoints/blackriver-added:rw", args2)
        self.assertIn("HALOGEN_NPU_MODELS=/models/blackriver-checkpoints/blackriver-added:qad", args2)
        self.assertTrue(any(arg.endswith(":/models/npu/added-model:ro") for arg in args2))

    def test_selection_defaults_choices_validation_and_config_save(self) -> None:
        npu = self.npu
        default_cfg = copy.deepcopy(core.default_config())
        self.assertNotIn("models", default_cfg["npu"])
        self.assertEqual(default_cfg["npu"]["choices"], {})
        payload = b"abcd"
        rev = "c" * 40
        presets = [
            {"id": "ovisocr3", "label": "OCR", "task": "chat"},
            {"id": "fake-chat", "label": "Chat", "task": "chat"},
            {"id": "fake-chat-alt", "label": "Text", "task": "text"},
            {"id": "fake-audio", "label": "Audio", "task": "chat", "audio": True},
            {"id": "qwen3-asr-0.6b", "label": "ASR light", "task": "asr"},
            {"id": "qwen3-asr-1.7b", "label": "ASR accurate", "task": "asr"},
            {"id": "qwen3-tts-0.6b-customvoice", "label": "TTS 0.6B", "task": "tts"},
            {"id": "fake-tts-2", "label": "TTS alt", "task": "tts"},
            {"id": "fake-score", "label": "Reranker", "task": "score"},
            {"id": "fake-embed", "label": "Embed", "task": "embedding"},
            {"id": "fake-guard", "label": "Guard", "task": "guard", "fullServerOnly": True},
        ]
        fake_catalog = {
            "presets": presets,
            "manifest_entries": {
                preset["id"]: {
                    "repo": "peonist-ai/fake-npu",
                    "revision": rev,
                    "files": [{"name": "m.bin", "size": len(payload), "sha256": "0" * 64}],
                }
                for preset in presets
            },
            "sources": {},
            "added_checkpoint": {},
        }
        with tempfile.TemporaryDirectory(prefix="brlauncher-npu-select-") as tmp:
            tmp_path = Path(tmp)
            model_dir = tmp_path / "models"
            for ready_id in ("fake-chat", "qwen3-asr-0.6b", "qwen3-tts-0.6b-customvoice", "fake-guard"):
                directory = model_dir / "npu" / ready_id
                directory.mkdir(parents=True)
                (directory / "m.bin").write_bytes(payload)
            cfg = copy.deepcopy(default_cfg)
            cfg["npu"]["model_dir"] = str(model_dir)

            selection = npu.npu_selection(cfg, fake_catalog)
            self.assertFalse(selection["explicit"])
            self.assertEqual(selection["enabled"], True)
            self.assertEqual(
                set(selection["models"]),
                {"fake-chat", "qwen3-asr-0.6b", "qwen3-tts-0.6b-customvoice", "fake-guard"},
            )
            self.assertEqual(selection["keep_warm"], ["qwen3-asr-0.6b"])
            self.assertTrue(selection["keep_asr"])
            self.assertEqual(selection["choices"]["chat"], "fake-chat")
            self.assertEqual(selection["choices"]["asr"], "qwen3-asr-0.6b")
            self.assertEqual(selection["choices"]["tts"], "qwen3-tts-0.6b-customvoice")
            self.assertEqual(selection["choices"]["score"], "")
            self.assertEqual(selection["errors"], [])

            # models=[] explicite : aucun modèle, aucun choix, keep-warm vidé.
            cfg_empty = copy.deepcopy(cfg)
            cfg_empty["npu"]["models"] = []
            empty = npu.npu_selection(cfg_empty, fake_catalog)
            self.assertTrue(empty["explicit"])
            self.assertEqual(empty["models"], [])
            self.assertEqual(empty["keep_warm"], [])
            self.assertFalse(empty["keep_asr"])
            self.assertTrue(all(value == "" for value in empty["choices"].values()))
            self.assertEqual(npu.served_models(cfg_empty, fake_catalog), [])

            # Cohérence des groupes d'affichage (OCR en premier, full-server signalé).
            groups = npu.npu_model_groups(fake_catalog)
            labels = [label for label, _rows in groups]
            self.assertEqual(labels[:2], ["Document pages · OCR", "LFM3 · conversation, vision and audio"])
            self.assertIn("Qwen · speech synthesis", labels)
            self.assertIn("Optional inspection models", labels)
            self.assertEqual(sum(len(rows) for _label, rows in groups), len(presets))
            self.assertTrue(npu.npu_preset_matches_task({"task": "chat", "audio": True}, "tts"))
            self.assertTrue(npu.npu_preset_matches_task({"task": "text"}, "chat"))
            self.assertFalse(npu.npu_preset_matches_task({"task": "chat"}, "asr"))

            # Deux ASR / deux TTS : la sélection retombe sur le premier et signale l'erreur.
            cfg_dup = copy.deepcopy(cfg)
            cfg_dup["npu"]["models"] = ["qwen3-asr-1.7b", "qwen3-asr-0.6b"]
            dup = npu.npu_selection(cfg_dup, fake_catalog)
            self.assertEqual(dup["models"], ["qwen3-asr-1.7b"])
            self.assertEqual(len(dup["errors"]), 1)
            self.assertIn("Un seul modèle ASR", dup["errors"][0])
            cfg_dup2 = copy.deepcopy(cfg)
            cfg_dup2["npu"]["models"] = ["qwen3-tts-0.6b-customvoice", "fake-tts-2"]
            self.assertEqual(npu.npu_selection(cfg_dup2, fake_catalog)["models"], ["qwen3-tts-0.6b-customvoice"])

            # Validation + sauvegarde atomique.
            with mock.patch.dict(os.environ, {"BRLAUNCHER_HOME": str(tmp_path / "home")}):
                home = tmp_path / "home"
                out_no_save = npu.update_npu_config(
                    cfg, {"models": ["fake-chat"]}, fake_catalog, save=False
                )
                self.assertEqual(out_no_save["npu"]["models"], ["fake-chat"])
                self.assertFalse((home / "config" / "launcher.json").exists())
                cfg_save = copy.deepcopy(cfg)
                cfg_save["npu"]["model_dir"] = str(model_dir)
                # Un choix vers un modèle non coché est refusé avant toute sauvegarde.
                with self.assertRaises(npu.NpuError) as ctx:
                    npu.update_npu_config(
                        cfg_save,
                        {
                            "models": ["fake-audio", "qwen3-asr-1.7b", "fake-chat-alt", "fake-score"],
                            "keep_asr": True,
                            "choices": {"embedding": "fake-embed"},
                        },
                        fake_catalog,
                        save=True,
                    )
                self.assertEqual(ctx.exception.code, "npu_selection_invalid")
                self.assertFalse((home / "config" / "launcher.json").exists())

                saved = npu.update_npu_config(
                    cfg_save,
                    {
                        "models": ["fake-audio", "qwen3-asr-1.7b", "fake-chat-alt", "fake-score"],
                        "keep_asr": True,
                        "choices": {
                            "tts": "fake-audio",
                            "chat": "fake-chat-alt",
                            "score": "fake-score",
                        },
                    },
                    fake_catalog,
                    save=True,
                )
                self.assertTrue((home / "config" / "launcher.json").is_file())
                self.assertEqual(saved["npu"]["keep_warm"], ["qwen3-asr-1.7b"])
                disk = core.load_config()
                self.assertEqual(
                    disk["npu"]["models"],
                    ["fake-audio", "qwen3-asr-1.7b", "fake-chat-alt", "fake-score"],
                )
                self.assertEqual(disk["npu"]["choices"]["tts"], "fake-audio")
                self.assertEqual(disk["npu"]["choices"]["chat"], "fake-chat-alt")
                self.assertEqual(disk["npu"]["choices"]["score"], "fake-score")
                resolved = npu.npu_selection(disk, fake_catalog)
                self.assertEqual(resolved["choices"]["embedding"], "")
                self.assertEqual(resolved["choices"]["asr"], "qwen3-asr-1.7b")
                self.assertTrue(resolved["keep_asr"])

    def test_default_selection_never_selects_two_asr_or_two_tts(self) -> None:
        npu = self.npu
        payload = b"abcd"
        rev = "b" * 40
        presets = [
            {"id": "fake-chat", "label": "Chat", "task": "chat"},
            {"id": "qwen3-asr-0.6b", "label": "ASR light", "task": "asr"},
            {"id": "qwen3-asr-1.7b", "label": "ASR accurate", "task": "asr"},
            {"id": "qwen3-tts-0.6b-customvoice", "label": "TTS 0.6B", "task": "tts"},
            {"id": "qwen3-tts-1.7b-customvoice", "label": "TTS 1.7B", "task": "tts"},
        ]
        fake_catalog = {
            "presets": presets,
            "manifest_entries": {
                preset["id"]: {
                    "repo": "peonist-ai/fake-npu",
                    "revision": rev,
                    "files": [{"name": "m.bin", "size": len(payload), "sha256": "0" * 64}],
                }
                for preset in presets
            },
            "sources": {},
            "added_checkpoint": {},
        }
        with tempfile.TemporaryDirectory(prefix="brlauncher-npu-default-") as tmp:
            model_dir = Path(tmp) / "models"
            for model_id in (
                "fake-chat", "qwen3-asr-0.6b", "qwen3-asr-1.7b",
                "qwen3-tts-0.6b-customvoice", "qwen3-tts-1.7b-customvoice",
            ):
                directory = model_dir / "npu" / model_id
                directory.mkdir(parents=True)
                (directory / "m.bin").write_bytes(payload)
            cfg = copy.deepcopy(core.default_config())
            cfg["npu"]["model_dir"] = str(model_dir)
            selection = npu.npu_selection(cfg, fake_catalog)
            self.assertFalse(selection["explicit"])
            self.assertEqual(selection["errors"], [])
            self.assertEqual(
                set(selection["models"]),
                {"fake-chat", "qwen3-asr-0.6b", "qwen3-tts-0.6b-customvoice"},
            )
            self.assertEqual(selection["choices"]["asr"], "qwen3-asr-0.6b")
            self.assertEqual(selection["choices"]["tts"], "qwen3-tts-0.6b-customvoice")
            self.assertEqual(selection["keep_warm"], ["qwen3-asr-0.6b"])
            # Le choix par tâche peut être enregistré sans erreur de doublon.
            saved = npu.update_npu_config(
                cfg,
                {"models": list(selection["models"]), "choices": {"asr": "qwen3-asr-0.6b"}},
                fake_catalog,
            )
            self.assertEqual(saved["npu"]["models"], selection["models"])

            # Seuls les 1.7B restent prêts : ils sont sélectionnés à la place.
            for old_id in ("qwen3-asr-0.6b", "qwen3-tts-0.6b-customvoice"):
                (model_dir / "npu" / old_id / "m.bin").unlink()
            fallback = npu.npu_selection(cfg, fake_catalog)
            self.assertEqual(
                set(fallback["models"]),
                {"fake-chat", "qwen3-asr-1.7b", "qwen3-tts-1.7b-customvoice"},
            )
            self.assertEqual(fallback["choices"]["asr"], "qwen3-asr-1.7b")
            self.assertEqual(fallback["choices"]["tts"], "qwen3-tts-1.7b-customvoice")

    def test_keep_warm_tts_toggle_choices_and_validation(self) -> None:
        npu = self.npu
        rev = "a" * 40
        presets = [
            {"id": "qwen3-asr-0.6b", "label": "ASR", "task": "asr"},
            {"id": "qwen3-tts-0.6b-customvoice", "label": "TTS", "task": "tts"},
            {"id": "lfm3-omni-2b-fast", "label": "Audio", "task": "chat", "audio": True},
            {"id": "fake-chat", "label": "Chat", "task": "chat"},
            {"id": "fake-image", "label": "Image", "task": "image"},
        ]
        fake_catalog = {
            "presets": presets,
            "manifest_entries": {
                preset["id"]: {
                    "repo": "peonist-ai/fake-npu",
                    "revision": rev,
                    "files": [{"name": "m.bin", "size": 1, "sha256": "0" * 64}],
                }
                for preset in presets
            },
            "sources": {},
            "added_checkpoint": {},
        }
        base = copy.deepcopy(core.default_config())
        models = [preset["id"] for preset in presets]
        cfg = npu.update_npu_config(
            base,
            {
                "models": models,
                "keep_warm": ["qwen3-asr-0.6b", "qwen3-tts-0.6b-customvoice"],
            },
            fake_catalog,
        )
        selection = npu.npu_selection(cfg, fake_catalog)
        self.assertEqual(
            selection["keep_warm"],
            ["qwen3-asr-0.6b", "qwen3-tts-0.6b-customvoice"],
        )
        self.assertTrue(selection["keep_asr"])
        self.assertTrue(selection["keep_tts"])
        self.assertNotIn("keep_tts", cfg["npu"])

        # keep_asr ne doit pas être vrai si seul le TTS est maintenu chaud.
        tts_only = copy.deepcopy(cfg)
        tts_only["npu"]["keep_warm"] = ["qwen3-tts-0.6b-customvoice"]
        tts_sel = npu.npu_selection(tts_only, fake_catalog)
        self.assertFalse(tts_sel["keep_asr"])
        self.assertTrue(tts_sel["keep_tts"])

        # Un modèle audio LFM3 choisi comme TTS peut rester chaud aussi.
        audio_only = copy.deepcopy(cfg)
        audio_only["npu"]["keep_warm"] = ["lfm3-omni-2b-fast"]
        self.assertTrue(npu.npu_selection(audio_only, fake_catalog)["keep_tts"])

        # Les deux options sont indépendantes et ne s'écrasent pas.
        cfg = npu.update_npu_config(cfg, {"keep_asr": False}, fake_catalog)
        self.assertEqual(cfg["npu"]["keep_warm"], ["qwen3-tts-0.6b-customvoice"])
        cfg = npu.update_npu_config(cfg, {"keep_asr": True, "keep_tts": True}, fake_catalog)
        self.assertEqual(
            set(cfg["npu"]["keep_warm"]),
            {"qwen3-asr-0.6b", "qwen3-tts-0.6b-customvoice"},
        )

        # Changer le choix TTS alors que keep_tts est actif suit le nouveau choix.
        cfg = npu.update_npu_config(cfg, {"choices": {"tts": "lfm3-omni-2b-fast"}}, fake_catalog)
        self.assertEqual(
            set(cfg["npu"]["keep_warm"]),
            {"qwen3-asr-0.6b", "lfm3-omni-2b-fast"},
        )
        self.assertTrue(npu.npu_selection(cfg, fake_catalog)["keep_tts"])

        # Désactiver keep_tts conserve l'ASR chaud ; changer le choix sans
        # keep_tts actif ne le réactive pas.
        cfg = npu.update_npu_config(cfg, {"keep_tts": False}, fake_catalog)
        self.assertEqual(cfg["npu"]["keep_warm"], ["qwen3-asr-0.6b"])
        self.assertFalse(npu.npu_selection(cfg, fake_catalog)["keep_tts"])
        cfg = npu.update_npu_config(cfg, {"choices": {"tts": ""}}, fake_catalog)
        self.assertEqual(cfg["npu"]["keep_warm"], ["qwen3-asr-0.6b"])

        # keep_tts sans modèle TTS sélectionné : refus clair.
        no_tts = npu.update_npu_config(
            base, {"models": ["qwen3-asr-0.6b", "fake-image"]}, fake_catalog
        )
        with self.assertRaises(npu.NpuError) as ctx:
            npu.update_npu_config(no_tts, {"keep_tts": True}, fake_catalog)
        self.assertEqual(ctx.exception.code, "npu_selection_invalid")
        self.assertIn("modèle TTS", ctx.exception.message)
        with self.assertRaises(npu.NpuError) as ctx2:
            npu.update_npu_config(cfg, {"keep_tts": "oui"}, fake_catalog)
        self.assertIn("'keep_tts'", ctx2.exception.message)
        with self.assertRaises(npu.NpuError) as ctx3:
            npu.update_npu_config(cfg, {"keep_warm": ["fake-chat"]}, fake_catalog)
        self.assertIn("keep-warm", ctx3.exception.message)
        with self.assertRaises(npu.NpuError) as ctx4:
            npu.update_npu_config(cfg, {"keep_warm": ["fake-image"]}, fake_catalog)
        self.assertIn("ASR ou TTS", ctx4.exception.message)

        # Retirer le modèle TTS coché assainit keep_warm.
        cfg = npu.update_npu_config(cfg, {"keep_tts": True}, fake_catalog)
        cfg = npu.update_npu_config(
            cfg, {"models": ["qwen3-asr-0.6b", "fake-image"]}, fake_catalog
        )
        self.assertEqual(cfg["npu"]["keep_warm"], ["qwen3-asr-0.6b"])
        self.assertFalse(npu.npu_selection(cfg, fake_catalog)["keep_tts"])

    def test_validation_errors_and_config_roundtrip(self) -> None:
        npu = self.npu
        payload = b"abcd"
        rev = "d" * 40
        presets = [
            {"id": "fake-audio", "label": "Audio", "task": "chat", "audio": True},
            {"id": "qwen3-asr-0.6b", "label": "ASR light", "task": "asr"},
            {"id": "qwen3-asr-1.7b", "label": "ASR", "task": "asr"},
            {"id": "fake-chat-alt", "label": "Text", "task": "text"},
            {"id": "fake-score", "label": "Score", "task": "score"},
            {"id": "fake-embed", "label": "Embed", "task": "embedding"},
            {"id": "fake-image", "label": "Image", "task": "image"},
        ]
        fake_catalog = {
            "presets": presets,
            "manifest_entries": {
                preset["id"]: {
                    "repo": "peonist-ai/fake-npu",
                    "revision": rev,
                    "files": [{"name": "m.bin", "size": len(payload), "sha256": "0" * 64}],
                }
                for preset in presets
            },
            "sources": {},
            "added_checkpoint": {},
        }
        base = copy.deepcopy(core.default_config())
        models = ["fake-audio", "qwen3-asr-1.7b", "fake-chat-alt", "fake-score", "fake-embed", "fake-image"]
        out = npu.update_npu_config(
            base,
            {
                "models": models,
                "keep_asr": True,
                "choices": {
                    "tts": "fake-audio",
                    "chat": "fake-chat-alt",
                    "score": "fake-score",
                    "embedding": "fake-embed",
                },
            },
            fake_catalog,
        )
        self.assertEqual(out["npu"]["keep_warm"], ["qwen3-asr-1.7b"])
        self.assertEqual(out["npu"]["choices"]["tts"], "fake-audio")
        self.assertEqual(out["npu"]["choices"]["chat"], "fake-chat-alt")
        self.assertEqual(out["npu"]["choices"]["score"], "fake-score")
        self.assertEqual(out["npu"]["choices"]["embedding"], "fake-embed")
        resolved = npu.npu_selection(out, fake_catalog)
        self.assertEqual(resolved["choices"]["asr"], "qwen3-asr-1.7b")
        self.assertEqual(resolved["choices"]["image"], "fake-image")
        self.assertEqual(resolved["choices"]["tts"], "fake-audio")
        self.assertTrue(resolved["keep_asr"])

        # Retirer les modèles associés assainit keep_warm et choices.
        out2 = npu.update_npu_config(out, {"models": ["fake-image"]}, fake_catalog)
        self.assertEqual(out2["npu"]["keep_warm"], [])
        self.assertEqual(out2["npu"]["choices"], {})
        resolved2 = npu.npu_selection(out2, fake_catalog)
        self.assertFalse(resolved2["keep_asr"])
        self.assertEqual(resolved2["choices"]["image"], "fake-image")
        self.assertEqual(resolved2["choices"]["tts"], "")

        error_cases = [
            ({"models": ["qwen3-asr-0.6b", "qwen3-asr-1.7b"]}, "npu_selection_invalid", "Un seul modèle ASR"),
            ({"models": ["inconnu"]}, "npu_selection_invalid", "inconnu"),
            ({"models": "fake-image"}, "npu_selection_invalid", "'models'"),
            ({"enabled": "yes"}, "npu_selection_invalid", "'enabled'"),
            ({"keep_asr": "oui"}, "npu_selection_invalid", "'keep_asr'"),
            ({"keep_asr": True}, "npu_selection_invalid", "modèle ASR"),
            ({"keep_warm": ["fake-image"]}, "npu_selection_invalid", "keep-warm"),
            ({"choices": {"inconnue": "fake-image"}}, "npu_selection_invalid", "Tâche NPU inconnue"),
            ({"choices": {"image": "inconnu"}}, "npu_selection_invalid", "inconnu"),
            ({"choices": {"tts": "fake-score"}}, "npu_selection_invalid", "d'abord être coché"),
            ({"choices": {"score": "fake-score"}}, "npu_selection_invalid", "d'abord être coché"),
            ({"inconnue": 1}, "npu_invalid_request", "inconnue"),
            ("pas-un-objet", "npu_invalid_request", "objet JSON"),
        ]
        current = copy.deepcopy(out2)
        for patch, code, expected in error_cases:
            with self.assertRaises(npu.NpuError, msg=repr(patch)) as ctx:
                npu.update_npu_config(current, patch, fake_catalog)
            self.assertEqual(ctx.exception.code, code, patch)
            self.assertIn(expected, ctx.exception.message, patch)

        # Sauvegarde + relecture disque.
        with tempfile.TemporaryDirectory(prefix="brlauncher-npu-cfg-") as tmp:
            home = Path(tmp)
            with mock.patch.dict(os.environ, {"BRLAUNCHER_HOME": str(home)}):
                saved = npu.update_npu_config(out, {"choices": {"chat": "fake-chat-alt"}}, fake_catalog, save=True)
                self.assertEqual(saved["npu"]["choices"]["chat"], "fake-chat-alt")
                disk = core.load_config()
                self.assertEqual(disk["npu"]["models"], models)
                self.assertEqual(disk["npu"]["choices"]["chat"], "fake-chat-alt")
                self.assertEqual(disk["npu"]["keep_warm"], ["qwen3-asr-1.7b"])
                # save=False ne touche pas le fichier.
                before = (home / "config" / "launcher.json").read_text(encoding="utf-8")
                npu.update_npu_config(disk, {"models": ["fake-image"]}, fake_catalog, save=False)
                self.assertEqual((home / "config" / "launcher.json").read_text(encoding="utf-8"), before)

    def test_download_task_resume_cancel_verify_and_receipts(self) -> None:
        npu = self.npu
        payload = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        extra_file = b"{}"
        sha_main = hashlib.sha256(payload).hexdigest()
        sha_extra = hashlib.sha256(extra_file).hexdigest()
        rev = "e" * 40
        fake_catalog = {
            "presets": [
                {"id": "fake-model", "label": "Fake", "task": "chat"},
                {"id": "fake-other", "label": "Other", "task": "chat"},
            ],
            "manifest_entries": {
                "fake-model": {
                    "repo": "peonist-ai/fake-npu",
                    "revision": rev,
                    "files": [
                        {"name": "weights.bin", "size": len(payload), "sha256": sha_main},
                        {"name": "sub/config.json", "size": len(extra_file), "sha256": sha_extra},
                    ],
                },
                "fake-other": {
                    "repo": "peonist-ai/fake-npu",
                    "revision": rev,
                    "files": [{"name": "other.bin", "size": len(payload), "sha256": sha_main}],
                },
            },
            "sources": {},
            "added_checkpoint": {
                "fake-model": {"name": "blackriver-fake", "servedModel": "blackriver-fake", "launchModel": "/models/blackriver-checkpoints/blackriver-fake:qad"}
            },
        }

        class FakeResponse:
            def __init__(self, status: int, body: bytes) -> None:
                self.status = status
                self._body = body
                self._pos = 0
                self.closed = False

            def read(self, size: int = -1) -> bytes:
                if self._pos >= len(self._body):
                    return b""
                if size is None or size < 0:
                    size = len(self._body)
                chunk = self._body[self._pos:self._pos + size]
                self._pos += len(chunk)
                return chunk

            def close(self) -> None:
                self.closed = True

        with tempfile.TemporaryDirectory(prefix="brlauncher-npu-dl-") as tmp:
            tmp_path = Path(tmp)
            model_dir = tmp_path / "models"
            cfg = copy.deepcopy(core.default_config())
            cfg["npu"]["model_dir"] = str(model_dir)
            cfg["npu"]["models"] = ["fake-model"]

            calls: list[tuple[str, dict[str, str], float]] = []

            def opener(url: str, headers: dict[str, str], timeout: float) -> FakeResponse:
                calls.append((url, dict(headers), timeout))
                if url.endswith("/weights.bin"):
                    body = payload
                else:
                    body = extra_file
                rng = headers.get("Range")
                if rng:
                    start = int(rng.split("=", 1)[1].split("-", 1)[0])
                    return FakeResponse(206, body[start:])
                return FakeResponse(200, body)

            # Téléchargement complet simulé (2 fichiers), reçus + dossiers.
            events: list[dict[str, Any]] = []
            task = npu.NpuDownloadTask(cfg, fake_catalog, ["fake-model"], open_url=opener, chunk_size=4)
            result = task.run(progress=lambda snapshot: events.append(copy.deepcopy(snapshot)))
            self.assertTrue(result["ok"], result)
            self.assertFalse(result["cancelled"])
            self.assertEqual(result["files_downloaded"], 2)
            self.assertEqual(result["files_reused"], 0)
            self.assertEqual(result["models_ready"], ["fake-model"])
            rev_dir = model_dir / "npu" / ".revisions" / "fake-model" / rev
            self.assertEqual((rev_dir / "weights.bin").read_bytes(), payload)
            self.assertEqual((rev_dir / "sub" / "config.json").read_bytes(), extra_file)
            for path in (rev_dir / "weights.bin", rev_dir / "sub" / "config.json"):
                self.assertFalse(path.with_name(path.name + ".partial").exists())
                self.assertFalse(path.with_name(path.name + ".partial.json").exists())
                receipt = json.loads(path.with_name(path.name + ".verified.json").read_text(encoding="utf-8"))
                self.assertEqual(receipt["size"], path.stat().st_size)
                self.assertIn("identity", receipt)
                self.assertIn("mtimeMs", receipt)
                identity = json.loads(receipt["identity"])
                self.assertEqual(set(identity), {"url", "size", "sha256"})
                rel = path.relative_to(rev_dir).as_posix()
                self.assertEqual(
                    identity["url"],
                    f"https://huggingface.co/peonist-ai/fake-npu/resolve/{rev}/" + rel,
                )
            self.assertTrue((model_dir / "npu" / "fake-model").is_dir())
            self.assertTrue((model_dir / "blackriver-checkpoints" / "blackriver-fake").is_dir())
            self.assertTrue(npu.inspect_model("fake-model", fake_catalog, model_dir)["ready"])
            self.assertEqual(len(calls), 2)
            self.assertIn("preparing", {e.get("phase") for e in events})
            self.assertIn("downloading", {e.get("phase") for e in events})
            self.assertIn("verifying", {e.get("phase") for e in events})
            self.assertEqual(events[-1]["phase"], "done")
            self.assertFalse(events[-1]["running"])
            self.assertEqual(events[-1]["percent"], 100.0)

            # Reçu valide : second passage sans aucun accès réseau.
            def no_network(*_args: Any, **_kwargs: Any) -> Any:
                raise AssertionError("aucun réseau attendu avec des reçus valides")

            again = npu.NpuDownloadTask(
                cfg, fake_catalog, ["fake-model"], open_url=no_network
            ).run()
            self.assertTrue(again["ok"])
            self.assertEqual(again["files_downloaded"], 0)
            self.assertEqual(again["files_reused"], 2)
            self.assertEqual(again["files_total"], 0)
            self.assertEqual(again["bytes_total"], 0)
            self.assertEqual(again["bytes_done"], 0)

            # Par défaut, seuls les modèles cochés non prêts sont ciblés.
            ready_other = model_dir / "npu" / "fake-other"
            ready_other.mkdir(parents=True)
            (ready_other / "other.bin").write_bytes(payload)
            cfg2 = copy.deepcopy(cfg)
            cfg2["npu"]["models"] = ["fake-model", "fake-other"]
            cfg2["npu"]["model_dir"] = str(model_dir)
            default_task = npu.NpuDownloadTask(cfg2, fake_catalog, open_url=no_network)
            self.assertEqual(default_task.model_ids, [])

            # Annulation coopérative au milieu du flux : partiel + méta conservés.
            cancel = threading.Event()

            class CancelResponse(FakeResponse):
                def read(self, size: int = -1) -> bytes:
                    chunk = super().read(size)
                    if chunk:
                        cancel.set()
                    return chunk

            target = model_dir / "npu" / ".revisions" / "fake-other" / rev / "other.bin"
            partial = target.with_name("other.bin.partial")
            meta = target.with_name("other.bin.partial.json")
            (ready_other / "other.bin").unlink()  # force le téléchargement ciblé sur la révision
            cancel_task = npu.NpuDownloadTask(
                cfg2,
                fake_catalog,
                ["fake-other"],
                open_url=lambda url, headers, timeout: CancelResponse(200, payload),
                cancel_event=cancel,
                chunk_size=4,
            )
            cancelled_result = cancel_task.run()
            self.assertFalse(cancelled_result["ok"])
            self.assertTrue(cancelled_result["cancelled"])
            self.assertFalse(target.exists())
            self.assertTrue(partial.exists())
            self.assertEqual(partial.read_bytes(), payload[:4])
            self.assertTrue(meta.exists())
            expected_identity = npu._download_identity(
                f"https://huggingface.co/peonist-ai/fake-npu/resolve/{rev}/other.bin",
                len(payload),
                sha_main,
            )
            self.assertEqual(meta.read_text(encoding="utf-8"), expected_identity)

            # Reprise : requête Range bytes=4- et publication après vérification.
            resume_calls: list[dict[str, str]] = []

            def resume_opener(url: str, headers: dict[str, str], timeout: float) -> FakeResponse:
                resume_calls.append(dict(headers))
                if headers.get("Range") == "bytes=4-":
                    return FakeResponse(206, payload[4:])
                return FakeResponse(200, payload)

            resumed = npu.NpuDownloadTask(
                cfg2, fake_catalog, ["fake-other"], open_url=resume_opener, chunk_size=4
            ).run()
            self.assertTrue(resumed["ok"], resumed)
            self.assertEqual(resumed["files_downloaded"], 1)
            self.assertEqual(resume_calls[0].get("Range"), "bytes=4-")
            self.assertEqual(target.read_bytes(), payload)
            self.assertFalse(partial.exists())
            self.assertFalse(meta.exists())
            self.assertTrue(target.with_name("other.bin.verified.json").exists())

            # Checksum incorrect : échec, cible absente, partiel conservé pour inspection.
            bad_target = model_dir / "npu" / ".revisions" / "fake-model" / rev / "sub" / "config.json"
            bad_partial = bad_target.with_name("config.json.partial")
            bad_meta = bad_target.with_name("config.json.partial.json")
            bad_target.unlink()
            bad_target.with_name("config.json.verified.json").unlink()
            wrong = b"[]"
            bad = npu.NpuDownloadTask(
                cfg,
                fake_catalog,
                ["fake-model"],
                open_url=lambda url, headers, timeout: FakeResponse(
                    200, wrong if url.endswith("config.json") else payload
                ),
                chunk_size=4,
            ).run()
            self.assertFalse(bad["ok"])
            self.assertEqual(bad["error_code"], "npu_checksum_mismatch")
            self.assertIn("SHA-256", bad["errors"][0])
            self.assertFalse(bad_target.exists())
            self.assertEqual(bad_partial.read_bytes(), wrong)
            self.assertTrue(bad_meta.exists())

            # Partiel d'une autre identité : jamais écrasé, aucune requête réseau.
            other_target = model_dir / "npu" / ".revisions" / "fake-other" / rev / "other.bin"
            other_target.unlink()
            other_partial = other_target.with_name("other.bin.partial")
            other_meta = other_target.with_name("other.bin.partial.json")
            other_partial.write_bytes(b"keep")
            other_meta.write_text("autre-identite", encoding="utf-8")
            conflict = npu.NpuDownloadTask(
                cfg2,
                fake_catalog,
                ["fake-other"],
                open_url=no_network,
            ).run()
            self.assertFalse(conflict["ok"])
            self.assertTrue(conflict["errors"])
            self.assertEqual(other_partial.read_bytes(), b"keep")
            self.assertEqual(other_meta.read_text(encoding="utf-8"), "autre-identite")

            # HTTP 404 permanent : une seule tentative, erreur remontée.
            http_target = model_dir / "npu" / ".revisions" / "fake-model" / rev / "weights.bin"
            http_target.unlink()
            http_target.with_name("weights.bin.verified.json").unlink()
            attempts = [0]

            def not_found(url: str, headers: dict[str, str], timeout: float) -> Any:
                attempts[0] += 1
                raise urllib.error.HTTPError(url, 404, "Not Found", hdrs={}, fp=None)  # type: ignore[arg-type]

            missing = npu.NpuDownloadTask(
                cfg, fake_catalog, ["fake-model"], open_url=not_found, max_attempts=3
            ).run()
            self.assertFalse(missing["ok"])
            self.assertEqual(missing["error_code"], "npu_download_failed")
            self.assertEqual(attempts[0], 1)

    def test_npu_manager_selection_gating_payloads_and_reload(self) -> None:
        npu = self.npu
        payload = b"xyz"
        rev = "f" * 40
        presets = [
            {"id": "ready-chat", "label": "Ready", "task": "chat"},
            {"id": "missing-chat", "label": "Missing", "task": "chat"},
            {"id": "server-only", "label": "Server", "task": "guard", "fullServerOnly": True},
            {"id": "qwen3-asr-fake", "label": "ASR", "task": "asr"},
        ]
        fake_catalog = {
            "presets": presets,
            "manifest_entries": {
                preset["id"]: {
                    "repo": "peonist-ai/fake-npu",
                    "revision": rev,
                    "files": [{"name": "m.bin", "size": len(payload), "sha256": "0" * 64}],
                }
                for preset in presets
            },
            "sources": {},
            "added_checkpoint": {},
        }
        with tempfile.TemporaryDirectory(prefix="brlauncher-npu-mgr-") as tmp:
            tmp_path = Path(tmp)
            model_dir = tmp_path / "models"
            for ready_id in ("ready-chat", "server-only", "qwen3-asr-fake"):
                directory = model_dir / "npu" / ready_id
                directory.mkdir(parents=True)
                (directory / "m.bin").write_bytes(payload)
            cfg = copy.deepcopy(core.default_config())
            cfg["npu"]["model_dir"] = str(model_dir)
            cfg["npu"]["models"] = ["ready-chat", "missing-chat", "server-only", "qwen3-asr-fake"]
            cfg["npu"]["keep_warm"] = ["qwen3-asr-fake"]
            manager = npu.NpuManager(
                cfg,
                catalog=fake_catalog,
                host_status_fn=lambda *_a, **_k: {"ready": True, "issues": []},
            )
            manager.keep_warm_ttl = 600.0
            self.assertEqual(manager.keep_warm, {"qwen3-asr-fake"})

            payload_models = manager.models_payload()
            self.assertEqual([row["id"] for row in payload_models["data"]], ["ready-chat", "qwen3-asr-fake"])
            self.assertTrue(all(row["owned_by"] == "blackriver-launcher-npu" for row in payload_models["data"]))
            self.assertTrue(all(row["category"] for row in payload_models["data"]))
            self.assertEqual(manager.selection()["choices"]["chat"], "ready-chat")
            self.assertEqual(manager.selection()["choices"]["asr"], "qwen3-asr-fake")

            started: list[str] = []
            stopped: list[int] = []

            def fake_start(model: str) -> None:
                started.append(model)
                manager.active = {"model": model, "served_model": model, "port": 12345}
                manager._set_phase("ready")

            def fake_stop(*, raise_on_conflict: bool = True) -> bool:
                stopped.append(1)
                manager.active = None
                manager._set_phase("idle")
                return True

            manager._start_worker_locked = fake_start  # type: ignore[method-assign]
            manager._stop_record_locked = fake_stop  # type: ignore[method-assign]

            # Désactivé globalement.
            manager.cfg["npu"]["enabled"] = False
            self.assertEqual(manager.models_payload()["data"], [])
            with self.assertRaises(npu.NpuError) as ctx:
                manager._run_locked("ready-chat", lambda active: None)
            self.assertEqual(ctx.exception.code, "npu_disabled")
            manager.cfg["npu"]["enabled"] = True

            # Modèle non coché.
            manager.cfg["npu"]["models"] = ["qwen3-asr-fake"]
            with self.assertRaises(npu.NpuError) as ctx:
                manager._run_locked("ready-chat", lambda active: None)
            self.assertEqual(ctx.exception.code, "npu_model_disabled")
            with self.assertRaises(npu.NpuError) as ctx:
                manager.request("ready-chat", "POST", "/v1/chat/completions", b"{}")
            self.assertEqual(ctx.exception.code, "npu_model_disabled")

            # Inconnu, full-server, non préparé.
            with self.assertRaises(npu.NpuError) as ctx:
                manager._run_locked("inconnu", lambda active: None)
            self.assertEqual(ctx.exception.code, "npu_model_not_found")
            manager.cfg["npu"]["models"] = ["server-only", "missing-chat", "ready-chat"]
            with self.assertRaises(npu.NpuError) as ctx:
                manager._run_locked("server-only", lambda active: None)
            self.assertEqual(ctx.exception.code, "npu_full_server_only")
            with self.assertRaises(npu.NpuError) as ctx:
                manager._run_locked("missing-chat", lambda active: None)
            self.assertEqual(ctx.exception.code, "npu_model_not_prepared")

            # Modèle prêt : worker démarré puis arrêté (pas de keep-warm).
            response = manager._run_locked(
                "ready-chat",
                lambda active: npu.NpuResponse(200, "application/json", b'{"ok":true}'),
            )
            self.assertEqual(response.status, 200)
            self.assertEqual(started, ["ready-chat"])
            self.assertEqual(len(stopped), 1)
            self.assertIsNone(manager.active)

            # ASR keep-warm : worker conservé après requête, puis TTL l'arrête.
            manager.cfg["npu"]["models"] = ["qwen3-asr-fake"]
            manager.cfg["npu"]["keep_warm"] = ["qwen3-asr-fake"]
            manager._run_locked(
                "qwen3-asr-fake",
                lambda active: npu.NpuResponse(200, "application/json", b"{}"),
            )
            self.assertEqual(started, ["ready-chat", "qwen3-asr-fake"])
            self.assertEqual(len(stopped), 1)
            self.assertIsNotNone(manager.active)
            manager.ttl_tick()
            self.assertEqual(len(stopped), 1)  # TTL pas encore expiré
            manager.last_used -= 601.0
            manager.ttl_tick()
            self.assertEqual(len(stopped), 2)
            self.assertIsNone(manager.active)

            # Rechargement disque en mode daemon (reload_config=True).
            with mock.patch.dict(os.environ, {"BRLAUNCHER_HOME": str(tmp_path / "home")}):
                disk_cfg = copy.deepcopy(cfg)
                disk_cfg["npu"]["model_dir"] = str(model_dir)
                disk_cfg["npu"]["models"] = ["ready-chat"]
                disk_cfg["npu"]["enabled"] = True
                core.save_config(disk_cfg)
                daemon_mgr = npu.NpuManager(
                    copy.deepcopy(disk_cfg),
                    catalog=fake_catalog,
                    host_status_fn=lambda *_a, **_k: {"ready": True, "issues": []},
                    reload_config=True,
                )
                self.assertEqual(daemon_mgr.selection()["models"], ["ready-chat"])
                disk_cfg["npu"]["models"] = ["qwen3-asr-fake"]
                disk_cfg["npu"]["enabled"] = False
                core.save_config(disk_cfg)
                selection = daemon_mgr.selection()
                self.assertEqual(selection["models"], ["qwen3-asr-fake"])
                self.assertFalse(selection["enabled"])
                self.assertFalse(daemon_mgr.enabled)
                self.assertEqual(daemon_mgr.models_payload()["data"], [])

    def test_npu_manager_tts_keep_warm_reuses_worker_and_ttl(self) -> None:
        npu = self.npu
        payload = b"xyz"
        rev = "9" * 40
        presets = [
            {"id": "qwen3-asr-0.6b", "label": "ASR", "task": "asr"},
            {"id": "qwen3-tts-0.6b-customvoice", "label": "TTS", "task": "tts"},
        ]
        fake_catalog = {
            "presets": presets,
            "manifest_entries": {
                preset["id"]: {
                    "repo": "peonist-ai/fake-npu",
                    "revision": rev,
                    "files": [{"name": "m.bin", "size": len(payload), "sha256": "0" * 64}],
                }
                for preset in presets
            },
            "sources": {},
            "added_checkpoint": {},
        }
        with tempfile.TemporaryDirectory(prefix="brlauncher-npu-tts-warm-") as tmp:
            model_dir = Path(tmp) / "models"
            for model_id in ("qwen3-asr-0.6b", "qwen3-tts-0.6b-customvoice"):
                directory = model_dir / "npu" / model_id
                directory.mkdir(parents=True)
                (directory / "m.bin").write_bytes(payload)
            cfg = copy.deepcopy(core.default_config())
            cfg["npu"]["model_dir"] = str(model_dir)
            cfg = npu.update_npu_config(
                cfg,
                {
                    "models": ["qwen3-asr-0.6b", "qwen3-tts-0.6b-customvoice"],
                    "keep_asr": True,
                    "keep_tts": True,
                },
                fake_catalog,
            )
            manager = npu.NpuManager(
                cfg,
                catalog=fake_catalog,
                host_status_fn=lambda *_a, **_k: {"ready": True, "issues": []},
            )
            manager.keep_warm_ttl = 600.0
            self.assertEqual(
                manager.keep_warm,
                {"qwen3-asr-0.6b", "qwen3-tts-0.6b-customvoice"},
            )
            started: list[str] = []
            stopped: list[int] = []

            def fake_start(model: str) -> None:
                started.append(model)
                manager.active = {"model": model, "served_model": model, "port": 12345}
                manager._set_phase("ready")

            def fake_stop(*, raise_on_conflict: bool = True) -> bool:
                stopped.append(1)
                manager.active = None
                manager._set_phase("idle")
                return True

            manager._start_worker_locked = fake_start  # type: ignore[method-assign]
            manager._stop_record_locked = fake_stop  # type: ignore[method-assign]

            # Deux synthèses TTS consécutives partagent le même worker chaud.
            for _ in range(2):
                response = manager._run_locked(
                    "qwen3-tts-0.6b-customvoice",
                    lambda active: npu.NpuResponse(200, "audio/wav", b"RIFF"),
                )
                self.assertEqual(response.status, 200)
            self.assertEqual(started, ["qwen3-tts-0.6b-customvoice"])
            self.assertEqual(stopped, [])
            self.assertEqual(manager.active["model"], "qwen3-tts-0.6b-customvoice")
            self.assertEqual(manager.stats["requests_total"], 2)

            # Un seul worker actif : passer à l'ASR libère le TTS puis garde l'ASR.
            manager._run_locked(
                "qwen3-asr-0.6b",
                lambda active: npu.NpuResponse(200, "application/json", b"{}"),
            )
            self.assertEqual(
                started,
                ["qwen3-tts-0.6b-customvoice", "qwen3-asr-0.6b"],
            )
            self.assertEqual(len(stopped), 1)
            self.assertEqual(manager.active["model"], "qwen3-asr-0.6b")

            # Retour au TTS : l'ASR est libéré, le TTS redémarre puis reste chaud.
            manager._run_locked(
                "qwen3-tts-0.6b-customvoice",
                lambda active: npu.NpuResponse(200, "audio/wav", b"RIFF"),
            )
            self.assertEqual(
                started,
                [
                    "qwen3-tts-0.6b-customvoice",
                    "qwen3-asr-0.6b",
                    "qwen3-tts-0.6b-customvoice",
                ],
            )
            self.assertEqual(len(stopped), 2)
            self.assertEqual(manager.active["model"], "qwen3-tts-0.6b-customvoice")

            # TTL : worker conservé avant expiration, arrêté après.
            manager.ttl_tick()
            self.assertEqual(len(stopped), 2)
            manager.last_used -= 601.0
            manager.ttl_tick()
            self.assertEqual(len(stopped), 3)
            self.assertIsNone(manager.active)

    def test_npu_http_health_and_models_reflect_selection(self) -> None:
        import urllib.request

        import brlauncher_npu as npu

        payload = b"xyz"
        rev = "3" * 40
        presets = [
            {"id": "ready-chat", "label": "Ready", "task": "chat"},
            {"id": "missing-chat", "label": "Missing", "task": "chat"},
            {"id": "server-only", "label": "Server", "task": "guard", "fullServerOnly": True},
            {"id": "qwen3-asr-fake", "label": "ASR", "task": "asr"},
        ]
        fake_catalog = {
            "presets": presets,
            "manifest_entries": {
                preset["id"]: {
                    "repo": "peonist-ai/fake-npu",
                    "revision": rev,
                    "files": [{"name": "m.bin", "size": len(payload), "sha256": "0" * 64}],
                }
                for preset in presets
            },
            "sources": {},
            "added_checkpoint": {},
        }
        with tempfile.TemporaryDirectory(prefix="brlauncher-npu-http-") as tmp:
            tmp_path = Path(tmp)
            model_dir = tmp_path / "models"
            for ready_id in ("ready-chat", "server-only", "qwen3-asr-fake"):
                directory = model_dir / "npu" / ready_id
                directory.mkdir(parents=True)
                (directory / "m.bin").write_bytes(payload)
            cfg = copy.deepcopy(core.default_config())
            cfg["npu"]["model_dir"] = str(model_dir)
            cfg["npu"]["models"] = ["ready-chat", "missing-chat", "server-only"]
            manager = npu.NpuManager(
                cfg,
                catalog=fake_catalog,
                host_status_fn=lambda *_a, **_k: {"ready": True, "issues": []},
            )
            server = npu.run_npu_server(manager, host="127.0.0.1", port=0)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"

            def get_json(path: str) -> tuple[int, dict[str, Any]]:
                with urllib.request.urlopen(base + path, timeout=5) as response:
                    return response.status, json.loads(response.read())

            try:
                status, health = get_json("/health")
                self.assertEqual(status, 200)
                self.assertTrue(health["ready"])
                self.assertEqual(health["served_models"], ["ready-chat"])
                self.assertEqual(
                    set(health["prepared_models"]),
                    {"ready-chat", "server-only", "qwen3-asr-fake"},
                )
                self.assertEqual(
                    health["selection"]["models"],
                    ["ready-chat", "missing-chat", "server-only"],
                )
                self.assertEqual(health["selection"]["choices"]["chat"], "ready-chat")
                self.assertEqual(health["selection"]["choices"]["asr"], "")
                status, models = get_json("/v1/models")
                self.assertEqual(status, 200)
                self.assertEqual([row["id"] for row in models["data"]], ["ready-chat"])

                # Désactivé : /ready en 503 et plus aucun modèle exposé.
                manager.cfg["npu"]["enabled"] = False
                try:
                    urllib.request.urlopen(base + "/ready", timeout=5)
                    self.fail("503 attendu quand le service NPU est désactivé")
                except urllib.error.HTTPError as error:
                    self.assertEqual(error.code, 503)
                    ready_payload = json.loads(error.read())
                    error.close()
                self.assertFalse(ready_payload["ready"])
                self.assertEqual(ready_payload["served_models"], [])
                _status, models = get_json("/v1/models")
                self.assertEqual(models["data"], [])

                # Activé mais sélection vide : aucun modèle servi.
                manager.cfg["npu"]["enabled"] = True
                manager.cfg["npu"]["models"] = []
                try:
                    urllib.request.urlopen(base + "/ready", timeout=5)
                    self.fail("503 attendu quand aucun modèle n'est sélectionné")
                except urllib.error.HTTPError as error:
                    self.assertEqual(error.code, 503)
                    empty_payload = json.loads(error.read())
                    error.close()
                self.assertFalse(empty_payload["ready"])
                self.assertEqual(empty_payload["served_models"], [])
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_tts_contract_validation(self) -> None:
        npu = self.npu
        cat = self.catalog
        ok = npu.halogen_tts_body(
            {"model": "qwen3-tts-0.6b-customvoice", "input": "Bonjour", "voice": "serena", "response_format": "wav"},
            cat,
        )
        self.assertEqual(ok["model"], "qwen3-tts-0.6b-customvoice")
        self.assertEqual(ok["voice"], "serena")
        self.assertEqual(ok["response_format"], "wav")
        self.assertNotIn("language", ok)

        with self.assertRaises(npu.NpuError) as ctx:
            npu.halogen_tts_body(
                {"model": "qwen3-tts-0.6b-customvoice", "input": "x", "voice": "inconnue"}, cat
            )
        self.assertEqual(ctx.exception.code, "npu_invalid_voice")
        with self.assertRaises(npu.NpuError) as ctx2:
            npu.halogen_tts_body(
                {"model": "qwen3-tts-0.6b-customvoice", "input": "x", "voice": "serena", "reference_audio": "a.wav"},
                cat,
            )
        self.assertEqual(ctx2.exception.code, "npu_invalid_request")
        with self.assertRaises(npu.NpuError) as ctx3:
            npu.halogen_tts_body(
                {"model": "qwen3-tts-0.6b-customvoice", "input": "x", "voice": "serena", "instructions": "calme"},
                cat,
            )
        self.assertEqual(ctx3.exception.code, "npu_invalid_request")
        with_instr = npu.halogen_tts_body(
            {"model": "qwen3-tts-1.7b-customvoice", "input": "x", "voice": "aiden", "instructions": "calme"},
            cat,
        )
        self.assertEqual(with_instr["instructions"], "calme")
        with self.assertRaises(npu.NpuError) as ctx4:
            npu.halogen_tts_body({"model": "qwen3.5-2b", "input": "x", "voice": "serena"}, cat)
        self.assertEqual(ctx4.exception.code, "npu_invalid_model")
        with self.assertRaises(npu.NpuError) as ctx5:
            npu.halogen_tts_body(
                {"model": "qwen3-tts-0.6b-customvoice", "input": "a" * 4097, "voice": "serena"}, cat
            )
        self.assertEqual(ctx5.exception.code, "npu_invalid_request")
        # LFM3 audio : voix female/male et langues LFM.
        self.assertTrue(npu.is_lfm_speech("lfm3-omni-2b-fast", cat))
        self.assertEqual(npu.tts_voices("lfm3-omni-2b-fast", cat), ("female", "male"))
        lfm = npu.halogen_tts_body(
            {"model": "lfm3-omni-2b-fast", "input": "hello", "voice": "female", "language": "en"}, cat
        )
        self.assertEqual(lfm["voice"], "female")
        self.assertEqual(lfm["language"], "en")
        with self.assertRaises(npu.NpuError) as ctx6:
            npu.halogen_tts_body(
                {"model": "lfm3-omni-2b-fast", "input": "hello", "voice": "serena"}, cat
            )
        self.assertEqual(ctx6.exception.code, "npu_invalid_voice")

    def test_multipart_model_field_read_and_rewrite(self) -> None:
        npu = self.npu
        ct = "multipart/form-data; boundary=BOUND"
        body = (
            b"--BOUND\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nm1\r\n"
            b"--BOUND\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
            b"Content-Type: audio/wav\r\n\r\nDATA\r\n--BOUND--\r\n"
        )
        self.assertEqual(npu.multipart_model(body, ct), "m1")
        rewritten = npu.multipart_rewrite_model(body, ct, "m2")
        self.assertEqual(npu.multipart_model(rewritten, ct), "m2")
        self.assertIn(b"DATA", rewritten)
        no_model = (
            b"--BOUND\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\nDATA\r\n"
            b"--BOUND--\r\n"
        )
        self.assertIsNone(npu.multipart_model(no_model, ct))
        inserted = npu.multipart_rewrite_model(no_model, ct, "m3")
        self.assertEqual(npu.multipart_model(inserted, ct), "m3")
        self.assertIn(b"DATA", inserted)



    def test_npu_manager_unlimited_timeouts_and_config_reload(self) -> None:
        npu = self.npu
        self.assertIsNone(core.timeout_or_none(0))
        self.assertIsNone(core.timeout_or_none(None))
        self.assertIsNone(core.timeout_or_none(-5))
        self.assertIsNone(core.timeout_or_none(float("inf")))
        self.assertEqual(core.timeout_or_none(2.5), 2.5)
        with tempfile.TemporaryDirectory(prefix="brlauncher-npu-timeouts-") as tmp:
            cfg = copy.deepcopy(core.default_config())
            cfg["npu"]["model_dir"] = tmp
            manager = npu.NpuManager(
                cfg,
                catalog=self.catalog,
                host_status_fn=lambda *_a, **_k: {"ready": True, "issues": []},
            )
            # startup_timeout_s=0 et request_timeout_s=0 => aucun timeout.
            self.assertIsNone(manager.startup_timeout)
            self.assertIsNone(manager.request_timeout)
            fresh = copy.deepcopy(cfg)
            fresh["npu"]["startup_timeout_s"] = 7.5
            fresh["npu"]["request_timeout_s"] = 12
            manager._reload_config = True
            with mock.patch.object(core, "load_config", return_value=fresh):
                manager._reload_from_disk()
            self.assertEqual(manager.startup_timeout, 7.5)
            self.assertEqual(manager.request_timeout, 12.0)
            fresh["npu"]["startup_timeout_s"] = 0
            fresh["npu"]["request_timeout_s"] = 0
            with mock.patch.object(core, "load_config", return_value=fresh):
                manager._reload_from_disk()
            self.assertIsNone(manager.startup_timeout)
            self.assertIsNone(manager.request_timeout)


class McpServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="brlauncher-mcp-test-")
        self.tmp = Path(self._tmp.name)
        self.env = mock.patch.dict(os.environ, {"BRLAUNCHER_HOME": str(self.tmp)})
        self.env.start()

    def tearDown(self) -> None:
        self.env.stop()
        self._tmp.cleanup()

    def test_mcp_http_initialize_list_call_and_errors(self) -> None:
        import urllib.error
        import urllib.request

        import brlauncher_gateway as gw
        import brlauncher_mcp as mcp
        import brlauncher_npu as npu

        cfg = copy.deepcopy(core.default_config())
        cfg["npu"]["model_dir"] = str(self.tmp / "models")
        supervisor = gw.GatewaySupervisor(
            cfg,
            routes={},
            adopt=False,
            adopt_lease=False,
            memory_fn=lambda: {"gtt_total_gib": 0.0, "gtt_free_gib": 64.0},
            workloads_fn=lambda: [],
        )

        class _FakeNpu:
            def __init__(self) -> None:
                self.cfg = cfg
                self.catalog = npu.npu_catalog()
                self.keep_warm = {"qwen3-asr-0.6b"}
                self.model_dir = Path(cfg["npu"]["model_dir"])
                self.image = "img"

            def snapshot(self) -> dict[str, Any]:
                return {"ok": True, "phase": "idle", "active_model": None}

        tools = mcp.McpTools(supervisor, _FakeNpu(), object())
        self.assertEqual(len(tools.definitions), 35)
        names = {d["name"] for d in tools.definitions}
        self.assertTrue(
            {
                "npu_status", "npu_speech", "gpu_lease_acquire", "riverflash_render",
                "riverfield_status", "riverfield_start", "riverfield_media_inspect",
                "riverflash_media_inspect", "riverfield_assemble",
            }
            <= names
        )
        self.assertTrue(all(d["inputSchema"]["type"] == "object" for d in tools.definitions))

        server = mcp.McpHTTPServer(("127.0.0.1", 0), tools)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"

        def post(payload: dict[str, Any]) -> tuple[int, bytes]:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                base + "/mcp",
                data=data,
                headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as response:
                return response.status, response.read()

        try:
            with urllib.request.urlopen(base + "/health", timeout=5) as response:
                health = json.loads(response.read())
            self.assertTrue(health["ok"])
            self.assertEqual(health["tools"], 35)

            status, raw = post({
                "jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "test"}},
            })
            self.assertEqual(status, 200)
            init = json.loads(raw)
            self.assertEqual(init["result"]["protocolVersion"], "2025-11-25")
            self.assertIn("tools", init["result"]["capabilities"])

            status, raw = post({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
            self.assertEqual(status, 202)
            self.assertEqual(raw, b"")

            status, raw = post({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
            listed = json.loads(raw)["result"]["tools"]
            self.assertEqual(len(listed), 35)

            status, raw = post({
                "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": {"name": "gpu_lease_acquire", "arguments": {"owner": "unit-test", "label": "test"}},
            })
            acquired = json.loads(raw)["result"]
            self.assertFalse(acquired["isError"])
            self.assertTrue(acquired["structuredContent"]["admitted"])
            self.assertEqual(acquired["structuredContent"]["lease"]["owner"], "unit-test")
            self.assertEqual(acquired["structuredContent"]["lease"]["state"], "active")

            status, raw = post({
                "jsonrpc": "2.0", "id": 4, "method": "tools/call",
                "params": {"name": "gpu_lease_status", "arguments": {}},
            })
            lease_state = json.loads(raw)["result"]
            self.assertFalse(lease_state["isError"])
            self.assertEqual(lease_state["structuredContent"]["lease"]["lease"]["owner"], "unit-test")

            status, raw = post({
                "jsonrpc": "2.0", "id": 5, "method": "tools/call",
                "params": {"name": "gpu_lease_release", "arguments": {"owner": "unit-test"}},
            })
            released = json.loads(raw)["result"]
            self.assertFalse(released["isError"])
            self.assertTrue(released["structuredContent"]["released"])

            status, raw = post({
                "jsonrpc": "2.0", "id": 6, "method": "tools/call",
                "params": {"name": "inconnu", "arguments": {}},
            })
            unknown = json.loads(raw)
            self.assertIn("error", unknown)
            self.assertEqual(unknown["error"]["code"], -32602)

            status, raw = post({
                "jsonrpc": "2.0", "id": 7, "method": "tools/call",
                "params": {"name": "riverflash_job", "arguments": {}},
            })
            failed = json.loads(raw)["result"]
            self.assertTrue(failed["isError"])
            self.assertEqual(failed["structuredContent"]["code"], "invalid_arguments")
            self.assertTrue(failed["structuredContent"]["error"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_mcp_sse_keepalive_for_long_call_and_render_wait_cap(self) -> None:
        import http.client
        import time as time_mod
        import urllib.request

        import brlauncher_gateway as gw
        import brlauncher_mcp as mcp

        cfg = copy.deepcopy(core.default_config())
        supervisor = gw.GatewaySupervisor(
            cfg,
            routes={},
            adopt=False,
            adopt_lease=False,
            memory_fn=lambda: {"gtt_total_gib": 0.0, "gtt_free_gib": 64.0},
            workloads_fn=lambda: [],
        )

        class _FakeNpu:
            def snapshot(self) -> dict[str, Any]:
                return {"ok": True}

        class _FakeRiverFlash:
            def __init__(self) -> None:
                self.calls: list[dict[str, Any]] = []
                self.gate: threading.Event | None = None
                self.render_result: dict[str, Any] = {"id": "local-1", "status": "queued"}

            def render(self, params: dict[str, Any], *, wait: bool = False, timeout: float | None = None) -> dict[str, Any]:
                self.calls.append({"params": dict(params), "wait": wait, "timeout": timeout})
                if self.gate is not None:
                    self.gate.wait(5.0)
                return dict(self.render_result)

        fake_rf = _FakeRiverFlash()
        tools = mcp.McpTools(supervisor, _FakeNpu(), fake_rf)

        # Plafond d'attente MCP : 20 s au plus, timeout_s=0 = job illimité.
        res = tools.tool_riverflash_render({"prompt": "long", "wait": True, "timeout_s": 7200})
        self.assertEqual(fake_rf.calls[-1], {"params": {"prompt": "long"}, "wait": True, "timeout": 20.0})
        self.assertEqual(res["tracking"], "background")
        self.assertIn("message", res)
        self.assertEqual(res["next"], {"tool": "riverfield_job", "arguments": {"job_id": "local-1"}})
        res0 = tools.tool_riverflash_render({"prompt": "long", "wait": True, "timeout_s": 0})
        self.assertEqual(fake_rf.calls[-1]["timeout"], 20.0)
        self.assertEqual(res0["tracking"], "background")
        res_min = tools.tool_riverflash_render({"prompt": "long", "wait": True, "timeout_s": 7.5})
        self.assertEqual(fake_rf.calls[-1]["timeout"], 7.5)
        no_wait = tools.tool_riverflash_render({"prompt": "long", "wait": False, "timeout_s": 99})
        self.assertIsNone(fake_rf.calls[-1]["timeout"])
        self.assertNotIn("tracking", no_wait)
        tools.tool_riverflash_render({"prompt": "long", "wait": True})
        fake_rf.render_result = {"id": "local-2", "job_id": "up-2", "status": "succeeded", "outputs": [{"file": "out.mp4"}]}
        finished = tools.tool_riverflash_render({"prompt": "long", "wait": True})
        self.assertEqual(finished["status"], "succeeded")
        self.assertNotIn("tracking", finished)
        for bad in (-1, True, float("inf"), "10"):
            with self.assertRaises(mcp.ToolError) as ctx:
                tools.tool_riverflash_render({"prompt": "x", "wait": True, "timeout_s": bad})
            self.assertEqual(ctx.exception.code, "invalid_arguments")

        # Bail : sans timeout explicite, la config superviseur (0 = illimité) s'applique.
        lease_calls: list[dict[str, Any]] = []
        with mock.patch.object(supervisor, "acquire_lease", side_effect=lambda owner, label, *, timeout=None: (lease_calls.append({"owner": owner, "label": label, "timeout": timeout}) or {"owner": owner, "state": "active"})):
            tools.tool_gpu_lease_acquire({"owner": "o", "label": "l"})
            tools.tool_gpu_lease_acquire({"owner": "o", "label": "l", "timeout": 0})
            tools.tool_gpu_lease_acquire({"owner": "o", "label": "l", "timeout": 5})
        self.assertEqual([c["timeout"] for c in lease_calls], [None, None, 5.0])

        # SSE MCP : appel long -> en-têtes précoces + keepalives + événement final.
        fake_rf.gate = threading.Event()
        fake_rf.render_result = {"id": "local-sse", "status": "rendering", "phase": "rendering", "progress": {"value": 0.25}}
        server = mcp.McpHTTPServer(("127.0.0.1", 0), tools)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            with mock.patch.object(mcp, "MCP_SSE_GRACE_S", 0.05), mock.patch.object(mcp, "MCP_SSE_KEEPALIVE_S", 0.05):
                # Appel rapide : réponse JSON classique (pas de SSE).
                req = urllib.request.Request(
                    base + "/mcp",
                    data=json.dumps({
                        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                        "params": {"name": "riverfield_status", "arguments": {}},
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as response:
                    self.assertIn("application/json", response.headers.get("Content-Type", ""))
                    self.assertEqual(json.loads(response.read())["id"], 1)

                # Appel long : getresponse() revient avec les en-têtes avant la fin de l'outil.
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                t0 = time_mod.monotonic()
                conn.request(
                    "POST",
                    "/mcp",
                    body=json.dumps({
                        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                        "params": {"name": "riverfield_render", "arguments": {"prompt": "long", "wait": True}},
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream"},
                )
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertIn("text/event-stream", str(resp.getheader("Content-Type") or ""))
                self.assertLess(time_mod.monotonic() - t0, 1.0)
                lines: list[bytes] = [resp.readline(), resp.readline()]
                self.assertEqual(lines[0], b": keepalive\n")
                self.assertEqual(lines[1], b"\n")
                # Un deuxième keepalive arrive pendant que l'outil bloque encore.
                deadline = time_mod.monotonic() + 2.0
                while time_mod.monotonic() < deadline:
                    line = resp.readline()
                    if line == b": keepalive\n":
                        break
                else:
                    self.fail("aucun keepalive SSE pendant l'appel long")
                fake_rf.gate.set()
                rest = resp.read()
                conn.close()
                self.assertIn(b"event: message\n", rest)
                data_lines = [ln for ln in rest.splitlines() if ln.startswith(b"data: ")]
                self.assertTrue(data_lines)
                rpc = json.loads(data_lines[-1][len(b"data: "):].decode("utf-8"))
                self.assertEqual(rpc["id"], 2)
                structured = rpc["result"]["structuredContent"]
                self.assertEqual(structured["id"], "local-sse")
                self.assertEqual(structured["tracking"], "background")
                self.assertEqual(structured["phase"], "rendering")
                self.assertEqual(structured["next"]["tool"], "riverfield_job")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_mcp_npu_task_defaults_status_and_models(self) -> None:
        import brlauncher_gateway as gw
        import brlauncher_mcp as mcp
        import brlauncher_npu as npu

        payload = b"data"
        rev = "2" * 40
        presets = [
            {"id": "qwen3.5-2b", "label": "Short text", "task": "text"},
            {"id": "fake-chat-alt", "label": "Alt", "task": "chat"},
            {"id": "qwen3-asr-0.6b", "label": "ASR", "task": "asr"},
            {"id": "qwen3-tts-0.6b-customvoice", "label": "TTS", "task": "tts"},
            {"id": "lfm-audio", "label": "Audio", "task": "chat", "audio": True},
            {"id": "decider-0.8b", "label": "Decider", "task": "decision"},
            {"id": "d1-2b", "label": "d1", "task": "systemone"},
            {"id": "qwen3-embedding-0.6b", "label": "Embed", "task": "embedding"},
            {"id": "qwen3-reranker-4b", "label": "Rerank", "task": "score"},
            {"id": "flux2-klein-4b", "label": "Image", "task": "image"},
            {"id": "qwen3guard-gen-0.6b", "label": "Guard", "task": "moderation"},
            {"id": "halogen-spotter-0.6b", "label": "Spotter", "task": "classify"},
            {"id": "guard-stream", "label": "Stream", "task": "guard", "fullServerOnly": True},
        ]
        fake_catalog = {
            "presets": presets,
            "manifest_entries": {
                preset["id"]: {
                    "repo": "peonist-ai/fake-npu",
                    "revision": rev,
                    "files": [{"name": "m.bin", "size": len(payload), "sha256": "0" * 64}],
                }
                for preset in presets
            },
            "sources": {},
            "added_checkpoint": {},
        }
        selected = [
            "qwen3.5-2b", "fake-chat-alt", "qwen3-asr-0.6b",
            "qwen3-tts-0.6b-customvoice", "lfm-audio", "decider-0.8b", "d1-2b",
            "qwen3-embedding-0.6b", "qwen3-reranker-4b", "flux2-klein-4b",
            "qwen3guard-gen-0.6b", "halogen-spotter-0.6b", "guard-stream",
        ]
        ready_ids = {
            "qwen3.5-2b", "qwen3-asr-0.6b", "qwen3-tts-0.6b-customvoice", "guard-stream"
        }
        model_dir = self.tmp / "models"
        for model_id in ready_ids:
            directory = model_dir / "npu" / model_id
            directory.mkdir(parents=True)
            (directory / "m.bin").write_bytes(payload)

        cfg = copy.deepcopy(core.default_config())
        cfg["npu"]["model_dir"] = str(model_dir)
        cfg = npu.update_npu_config(
            cfg,
            {"models": selected, "choices": {"chat": "fake-chat-alt", "tts": "lfm-audio"}},
            fake_catalog,
        )
        supervisor = gw.GatewaySupervisor(
            cfg,
            routes={},
            adopt=False,
            adopt_lease=False,
            memory_fn=lambda: {"gtt_total_gib": 0.0, "gtt_free_gib": 64.0},
            workloads_fn=lambda: [],
        )

        class _FakeNpu:
            def __init__(self, cfg_in: dict[str, Any], catalog: dict[str, Any]) -> None:
                self.cfg = cfg_in
                self.catalog = catalog
                self.model_dir = Path(cfg_in["npu"]["model_dir"])
                self.keep_warm = {"qwen3-asr-0.6b"}
                self.image = "img"
                self.requests: list[tuple[str, str, dict[str, Any]]] = []

            def snapshot(self) -> dict[str, Any]:
                return {"ok": True, "phase": "idle", "active_model": None}

            def json_request(self, model: str, path: str, body: dict[str, Any], timeout: float = 0.0) -> Any:
                self.requests.append((model, path, dict(body)))
                return npu.NpuResponse(
                    200,
                    "application/json",
                    json.dumps({
                        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]
                    }).encode("utf-8"),
                )

        fake = _FakeNpu(cfg, fake_catalog)
        tools = mcp.McpTools(supervisor, fake, object())
        self.assertEqual(len(tools.definitions), 35)

        with mock.patch.object(npu, "host_status", return_value={"ready": True, "issues": []}):
            status = tools.tool_npu_status({})
        self.assertEqual(set(status["prepared_models"]), ready_ids)
        self.assertEqual(
            set(status["served_models"]),
            {"qwen3.5-2b", "qwen3-asr-0.6b", "qwen3-tts-0.6b-customvoice"},
        )
        self.assertEqual(status["selection"]["models"], selected)
        self.assertEqual(status["selection"]["choices"]["chat"], "fake-chat-alt")
        self.assertEqual(status["selection"]["choices"]["image"], "flux2-klein-4b")
        self.assertEqual(status["selection"]["keep_warm"], ["qwen3-asr-0.6b"])
        self.assertTrue(status["selection"]["keep_asr"])
        self.assertFalse(status["selection"]["keep_tts"])

        # Les défauts MCP filtrent keep_warm par tâche (ASR vs TTS).
        fake.keep_warm = {"qwen3-asr-0.6b", "qwen3-tts-0.6b-customvoice"}
        self.assertEqual(tools._default_asr_model(), "qwen3-asr-0.6b")
        self.assertEqual(tools._default_tts_model(), "qwen3-tts-0.6b-customvoice")
        fake.keep_warm = {"qwen3-tts-0.6b-customvoice"}
        self.assertEqual(tools._default_asr_model(), "qwen3-asr-0.6b")
        self.assertEqual(tools._default_tts_model(), "qwen3-tts-0.6b-customvoice")
        fake.keep_warm = {"qwen3-asr-0.6b"}

        # NPU désactivé : rien de servi.
        fake.cfg["npu"]["enabled"] = False
        with mock.patch.object(npu, "host_status", return_value={"ready": True, "issues": []}):
            disabled = tools.tool_npu_status({})
        self.assertEqual(disabled["served_models"], [])
        self.assertFalse(disabled["selection"]["enabled"])
        fake.cfg["npu"]["enabled"] = True

        models = tools.tool_npu_models({})
        self.assertEqual(len(models["models"]), len(presets))
        self.assertEqual(set(models["selected"]), set(selected))
        self.assertEqual(models["selection"]["choices"]["tts"], "lfm-audio")
        self.assertFalse(models["selection"]["keep_tts"])
        by_id = {row["id"]: row for row in models["models"]}
        self.assertTrue(by_id["qwen3.5-2b"]["selected"])
        self.assertTrue(by_id["qwen3.5-2b"]["ready"])
        self.assertEqual(by_id["qwen3.5-2b"]["bytes"], len(payload))
        self.assertEqual(by_id["qwen3.5-2b"]["missing_bytes"], 0)
        self.assertFalse(by_id["flux2-klein-4b"]["ready"])
        self.assertEqual(by_id["flux2-klein-4b"]["missing_count"], 1)
        self.assertEqual(by_id["flux2-klein-4b"]["missing_bytes"], len(payload))
        self.assertTrue(by_id["guard-stream"]["ready"])
        self.assertNotIn("missing", by_id["flux2-klein-4b"])
        detailed = tools.tool_npu_models({"include_missing": True})
        flux = {row["id"]: row for row in detailed["models"]}["flux2-klein-4b"]
        self.assertEqual(flux["missing"], ["flux2-klein-4b/m.bin"])

        # Défauts par tâche dans les outils : choix explicite, défaut catalogue, fallback.
        expected = {
            "asr": "qwen3-asr-0.6b",
            "tts": "lfm-audio",
            "chat": "fake-chat-alt",
            "score": "qwen3-reranker-4b",
            "embedding": "qwen3-embedding-0.6b",
            "image": "flux2-klein-4b",
            "decision": "decider-0.8b",
            "systemone": "d1-2b",
            "moderation": "qwen3guard-gen-0.6b",
            "classify": "halogen-spotter-0.6b",
        }
        for task, model in expected.items():
            self.assertEqual(tools._default_model(task, "fallback"), model, task)

        # Les outils utilisent bien le défaut résolu.
        chat_out = tools.tool_npu_chat({"prompt": "bonjour"})
        self.assertEqual(chat_out["model"], "fake-chat-alt")
        self.assertEqual(fake.requests[-1][0], "fake-chat-alt")
        self.assertEqual(fake.requests[-1][1], "/v1/chat/completions")

        # Sélection réduite à l'ASR : les autres tâches retombent sur le fallback.
        cfg_small = copy.deepcopy(cfg)
        cfg_small["npu"]["models"] = ["qwen3-asr-0.6b"]
        cfg_small["npu"]["choices"] = {}
        small = _FakeNpu(cfg_small, fake_catalog)
        small_tools = mcp.McpTools(supervisor, small, object())
        self.assertEqual(small_tools._default_model("asr", "fallback"), "qwen3-asr-0.6b")
        self.assertEqual(small_tools._default_model("image", "fallback"), "fallback")
        self.assertEqual(small_tools._default_model("chat", "fallback"), "fallback")
        chat_default = small_tools.tool_npu_chat({"prompt": "bonjour"})
        self.assertEqual(chat_default["model"], "qwen3.5-2b")
        self.assertEqual(small.requests[-1][0], "qwen3.5-2b")



    def test_mcp_riverfield_facade_alias_content_blocks_and_errors(self) -> None:
        import brlauncher_mcp as mcp

        class FakeRiverFlash:
            def __init__(self) -> None:
                self.calls: list[tuple[str, Any]] = []

            def status(self) -> dict[str, Any]:
                return {"ok": True, "freefield": {"owned": False}, "marker": "status"}

            def start(self, *, reason: str = "manual") -> dict[str, Any]:
                self.calls.append(("start", reason))
                return {"ok": True, "started": True, "owned": True}

            def stop(self, *, reason: str = "manual") -> dict[str, Any]:
                self.calls.append(("stop", reason))
                return {"ok": True, "stopped": False, "external": False}

            def apply_config(self, patch: dict[str, Any]) -> dict[str, Any]:
                self.calls.append(("configure", dict(patch)))
                return {"ok": True, **patch}

            def media_search(self, params: dict[str, Any]) -> dict[str, Any]:
                self.calls.append(("media_search", dict(params)))
                if params.get("query") == "boom":
                    raise mcp.rf_mod.RiverFlashError(
                        "refus test", code="riverfield_denied", status=409
                    )
                return {"items": [{"assetId": "a1"}], "total": 1}

            def media_inspect(self, params: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
                self.calls.append(("media_inspect", dict(params)))
                payload = {"assetId": params.get("asset_id"), "kind": params.get("kind") or "image"}
                image = {"type": "image", "data": "RkFLRQ==", "mimeType": "image/png"}
                if params.get("asset_id") == "image-only":
                    return payload, [image]
                return payload, [image, {"type": "text", "text": json.dumps(payload)}]

            def assemble(self, params: dict[str, Any]) -> dict[str, Any]:
                self.calls.append(("assemble", dict(params)))
                return {"job_id": "asm-1", "status": "queued"}

            def workflows(self, query: dict[str, Any] | None = None) -> dict[str, Any]:
                return {"workflows": []}

            def render(self, params: dict[str, Any], *, wait: bool = False, timeout: float | None = None) -> dict[str, Any]:
                return {"id": "job-local", "status": "queued"}

            def job(self, job_id: str, *, cancel: bool = False) -> dict[str, Any]:
                return {"job": {"job_id": job_id}}

        fake = FakeRiverFlash()
        supervisor = mock.Mock()
        supervisor.snapshot.return_value = {}
        supervisor.lease_snapshot.return_value = {"lease": None}
        tools = mcp.McpTools(supervisor, object(), fake)
        handler = object.__new__(mcp.McpHandler)
        handler.server = mock.Mock(tools=tools)

        # Façade riverfield_* et alias historique riverflash_* partagent le même handler.
        self.assertEqual(tools.call("riverfield_status", {})["marker"], "status")
        self.assertEqual(tools.call("riverflash_status", {})["marker"], "status")
        self.assertTrue(tools.call("riverfield_start", {"reason": "test"})["started"])
        self.assertTrue(tools.call("riverflash_start", {"reason": "alias"})["started"])
        self.assertEqual(fake.calls[:2], [("start", "test"), ("start", "alias")])
        self.assertFalse(tools.call("riverfield_stop", {})["stopped"])
        configured = tools.call("riverflash_configure", {"keep_warm": True, "keep_warm_ttl_s": 30})
        self.assertEqual(configured, {"ok": True, "keep_warm": True, "keep_warm_ttl_s": 30})
        self.assertEqual(fake.calls[-2:], [("stop", "mcp"), ("configure", {"keep_warm": True, "keep_warm_ttl_s": 30})])
        self.assertEqual(tools.call("riverflash_media_search", {"query": "x"})["total"], 1)
        self.assertEqual(tools.call("riverfield_assemble", {"asset_ids": ["a1"]})["job_id"], "asm-1")

        # media_inspect : blocs image + texte conservés tels quels.
        res = handler._tool_call({"name": "riverfield_media_inspect", "arguments": {"asset_id": "a1"}})
        self.assertFalse(res["isError"])
        self.assertEqual([block["type"] for block in res["content"]], ["image", "text"])
        self.assertEqual(res["content"][0]["data"], "RkFLRQ==")
        self.assertEqual(res["content"][0]["mimeType"], "image/png")
        self.assertEqual(res["structuredContent"], {"assetId": "a1", "kind": "image"})

        # Bloc image seul : un bloc texte JSON est ajouté sans écraser l'image.
        res2 = handler._tool_call({
            "name": "riverflash_media_inspect",
            "arguments": {"asset_id": "image-only", "kind": "frame"},
        })
        self.assertFalse(res2["isError"])
        self.assertEqual([block["type"] for block in res2["content"]], ["image", "text"])
        self.assertEqual(res2["content"][0]["data"], "RkFLRQ==")
        self.assertEqual(json.loads(res2["content"][1]["text"])["assetId"], "image-only")
        self.assertEqual(res2["structuredContent"]["kind"], "frame")

        # Erreur RiverFlashError : isError + code + status conservés.
        err = handler._tool_call({"name": "riverfield_media_search", "arguments": {"query": "boom"}})
        self.assertTrue(err["isError"])
        self.assertEqual(
            err["structuredContent"],
            {"error": "refus test", "code": "riverfield_denied", "status": 409},
        )

        # Argument invalide côté façade start.
        bad_reason = handler._tool_call({"name": "riverfield_start", "arguments": {"reason": "x" * 81}})
        self.assertTrue(bad_reason["isError"])
        self.assertEqual(bad_reason["structuredContent"]["code"], "invalid_arguments")


class RiverFlashUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="brlauncher-rf-test-")
        self.tmp = Path(self._tmp.name)
        self.ff_dir = self.tmp / "freefield"
        self.ff_dir.mkdir()
        (self.ff_dir / ".env").write_text(
            "# commentaire\n"
            "export PORT=3100\n"
            'RIVERFIELD_MCP_PORT="3000"\n'
            "RIVERFIELD_CONSOLE_PORT='8790'\n"
            "COMFY_BASE_URL=http://127.0.0.1:8123\n"
            "RIVERFIELD_TOKEN=secret-token\n"
            "RIVERFLASH_BIN=/opt/riverflash/bin\n"
            "RIVERFLASH_MODELS=/opt/riverflash/models\n",
            encoding="utf-8",
        )
        self.log_dir = self.tmp / "logs"
        self.log_dir.mkdir()
        (self.log_dir / "ports.env").write_text(
            "GATEWAY_PORT=8123\nCOMFY_PORT=8189\nPROXY_PORT=8190\n", encoding="utf-8"
        )
        self.cfg = copy.deepcopy(core.default_config())
        self.cfg["riverflash"]["freefield_dir"] = str(self.ff_dir)
        self.cfg["riverflash"]["mcp_url"] = ""
        self.env = mock.patch.dict(
            os.environ,
            {"BRLAUNCHER_HOME": str(self.tmp), "RIVERFIELD_LOG": str(self.log_dir)},
        )
        self.env.start()

    def tearDown(self) -> None:
        self.env.stop()
        self._tmp.cleanup()

    def test_env_parsing_and_freefield_config(self) -> None:
        import brlauncher_riverflash as rf

        values = rf._parse_env_file(self.ff_dir / ".env")
        self.assertEqual(values["PORT"], "3100")
        self.assertEqual(values["RIVERFIELD_MCP_PORT"], "3000")
        self.assertEqual(rf._parse_env_file(self.tmp / "absent.env"), {})
        ff = rf.FreefieldConfig(self.cfg)
        self.assertEqual(ff.web_port, 3100)
        self.assertEqual(ff.mcp_port, 3000)
        self.assertEqual(ff.console_port, 8790)
        self.assertEqual(ff.backend_port, 8123)
        self.assertEqual(ff.comfy_port, 8189)
        self.assertEqual(ff.proxy_port, 8190)
        self.assertEqual(ff.mcp_url, "http://127.0.0.1:3000/mcp")
        self.assertEqual(ff.mcp_health_url, "http://127.0.0.1:3000/health")
        self.assertTrue(ff.token_present)
        self.assertEqual(ff.riverflash_bin, "/opt/riverflash/bin")
        self.assertEqual(ff.pid_file("mcp"), self.log_dir / "mcp.pid")
        self.assertEqual(ff.service_ports(), {"backend": 8123, "web": 3100, "console": 8790, "mcp": 3000})

    def test_workflow_args_validation_and_summary(self) -> None:
        import brlauncher_riverflash as rf

        manager = rf.RiverFlashManager(self.cfg, None)
        base = manager._build_workflow_args({})
        self.assertEqual(base, {"workflow_id": "h3-ref2va-riverflash"})
        refs = [{"asset_id": "b"}, {"asset_id": "a"}]
        args = manager._build_workflow_args({
            "workflow_id": "h3-fl2va-riverflash",
            "prompt": "Une rivière",
            "reference_assets": refs,
            "duration_policy": "strict",
            "workflow_parameters": {"superprompt": False},
            "production": {"production_id": "prod1"},
            "request_id": "req-1",
        })
        self.assertEqual(args["workflow_id"], "h3-fl2va-riverflash")
        self.assertEqual(args["reference_assets"], refs)
        self.assertEqual([r["asset_id"] for r in args["reference_assets"]], ["b", "a"])
        self.assertEqual(args["duration_policy"], "strict")
        summary = manager._request_summary(args)
        self.assertEqual(summary["prompt_chars"], len("Une rivière"))
        self.assertEqual(summary["reference_assets"], 2)
        self.assertEqual(summary["production_id"], "prod1")
        self.assertEqual(summary["superprompt"], False)
        for bad in (
            {"duration_policy": "long"},
            {"workflow_parameters": "pas-un-objet"},
            {"reference_assets": "pas-une-liste"},
            {"prompt": 42},
            {"workflow_id": "x" * 161},
        ):
            with self.assertRaises(rf.RiverFlashError) as ctx:
                manager._build_workflow_args(bad)
            self.assertEqual(ctx.exception.code, "invalid_arguments")

    def test_mcp_client_json_sse_and_errors_against_local_server(self) -> None:
        import http.server

        import brlauncher_riverflash as rf

        seen: list[dict[str, Any]] = []

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args: Any) -> None:
                return

            def _send(self, status: int, body: bytes, content_type: str) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or "0")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                seen.append({
                    "method": payload.get("method"),
                    "name": (payload.get("params") or {}).get("name"),
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                })
                method = payload.get("method")
                if method == "initialize":
                    self._send(200, json.dumps({
                        "jsonrpc": "2.0", "id": payload["id"],
                        "result": {"protocolVersion": "2025-11-25", "capabilities": {}, "serverInfo": {"name": "fake"}},
                    }).encode(), "application/json")
                    return
                if method == "notifications/initialized":
                    self._send(202, b"", "application/json")
                    return
                params = payload.get("params") or {}
                name = params.get("name")
                req_id = payload.get("id")
                if name == "workflows":
                    text = json.dumps({"workflows": [{"id": "h3-ref2va-riverflash"}]})
                    self._send(200, json.dumps({
                        "jsonrpc": "2.0", "id": req_id,
                        "result": {"content": [{"type": "text", "text": text}]},
                    }).encode(), "application/json")
                    return
                if name == "job":
                    sse = (
                        b"event: message\n"
                        b'data: {"jsonrpc":"2.0","method":"notifications/progress","params":{}}\n\n'
                        b"data: " + json.dumps({
                            "jsonrpc": "2.0", "id": req_id,
                            "result": {"structuredContent": {"job_id": "sse1", "status": "processing"}},
                        }).encode() + b"\n\n"
                    )
                    self._send(200, sse, "text/event-stream")
                    return
                if name == "boom":
                    self._send(200, json.dumps({
                        "jsonrpc": "2.0", "id": req_id,
                        "error": {"code": -32000, "message": "boom"},
                    }).encode(), "application/json")
                    return
                if name == "iserr":
                    self._send(200, json.dumps({
                        "jsonrpc": "2.0", "id": req_id,
                        "result": {
                            "isError": True,
                            "content": [{"type": "text", "text": json.dumps({"error": "bad job", "code": "job_failed"})}],
                        },
                    }).encode(), "application/json")
                    return
                self._send(200, json.dumps({
                    "jsonrpc": "2.0", "id": req_id, "result": {"structuredContent": {"ok": True}},
                }).encode(), "application/json")

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = rf.FreefieldMcpClient(f"http://127.0.0.1:{port}/mcp", timeout=5)
            init = client.initialize(timeout=5)
            self.assertEqual(init["protocolVersion"], "2025-11-25")
            self.assertTrue(client.initialized)
            self.assertEqual(client.negotiated_version, "2025-11-25")

            workflows = client.call_tool("workflows", {}, timeout=5)
            self.assertEqual(workflows["workflows"][0]["id"], "h3-ref2va-riverflash")

            job = client.call_tool("job", {"job_id": "sse1"}, timeout=5)
            self.assertEqual(job["job_id"], "sse1")
            self.assertEqual(job["status"], "processing")

            with self.assertRaises(rf.RiverFlashError) as ctx:
                client.call_tool("boom", {}, timeout=5)
            self.assertIn("boom", str(ctx.exception))
            self.assertEqual(ctx.exception.code, "riverflash_mcp_error")

            with self.assertRaises(rf.RiverFlashError) as ctx2:
                client.call_tool("iserr", {}, timeout=5)
            self.assertEqual(ctx2.exception.code, "job_failed")
            self.assertEqual(ctx2.exception.message, "bad job")

            workflows_call = next(c for c in seen if c["name"] == "workflows")
            self.assertIn("application/json", workflows_call["headers"]["accept"])
            self.assertIn("text/event-stream", workflows_call["headers"]["accept"])
            self.assertEqual(workflows_call["headers"].get("mcp-protocol-version"), "2025-11-25")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_status_is_hermetic_and_close_without_active_job(self) -> None:
        import brlauncher_riverflash as rf

        with mock.patch.object(rf, "_port_open", return_value=False), \
             mock.patch.object(rf, "_listener_pids", return_value=[]), \
             mock.patch.object(rf, "_http_get_json", return_value=None):
            manager = rf.RiverFlashManager(self.cfg, None)
            st = manager.status()
            self.assertTrue(st["ok"])
            self.assertFalse(st["freefield"]["running"])
            self.assertFalse(st["freefield"]["owned"])
            self.assertFalse(st["freefield"]["external"])
            self.assertIsNone(st["active"])
            self.assertIsNone(st["lease"])
            self.assertEqual(st["workflow_id"], "h3-ref2va-riverflash")
            self.assertEqual(st["mcp_url"], "http://127.0.0.1:3000/mcp")
            self.assertFalse(manager.close())

            busy = rf.RiverFlashManager(self.cfg, None)
            busy._active = {
                "id": "local-busy", "job_id": "up-1", "status": "processing",
                "workflow_id": "h3-ref2va-riverflash",
            }
            with self.assertRaises(rf.RiverFlashError) as ctx:
                busy.render({"prompt": "x"}, wait=False)
            self.assertEqual(ctx.exception.code, "riverflash_busy")
            with self.assertRaises(rf.RiverFlashError) as ctx2:
                busy.job("")
            self.assertEqual(ctx2.exception.code, "invalid_arguments")
            self.assertTrue(busy.close())

    def test_resume_jobs_marks_interrupted_unsent_job_failed(self) -> None:
        import brlauncher_riverflash as rf

        core.write_state(
            rf.JOBS_FILE,
            {
                "active": {
                    "id": "interrupted-1",
                    "job_id": None,
                    "workflow_id": "h3-ref2va-riverflash",
                    "status": "queued",
                    "phase": "queued",
                    "owned_freefield": False,
                },
                "history": [],
            },
        )
        with mock.patch.object(rf, "_port_open", return_value=False), \
             mock.patch.object(rf, "_listener_pids", return_value=[]), \
             mock.patch.object(rf, "_http_get_json", return_value=None):
            manager = rf.RiverFlashManager(self.cfg, None)
            manager.resume_jobs()
            st = manager.status()
            self.assertIsNone(st["active"])
            self.assertEqual(len(st["jobs"]), 1)
            self.assertEqual(st["jobs"][0]["id"], "interrupted-1")
            self.assertEqual(st["jobs"][0]["status"], "failed")
            self.assertIn("interrompu", st["jobs"][0]["error"])



    def test_media_tools_fake_freefield_roundtrip_and_validation(self) -> None:
        import http.server

        import brlauncher_riverflash as rf

        calls: list[tuple[str, dict[str, Any]]] = []

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args: Any) -> None:
                return

            def _send(self, status: int, body: bytes, content_type: str) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or "0")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                method = payload.get("method")
                if method == "initialize":
                    self._send(200, json.dumps({
                        "jsonrpc": "2.0", "id": payload["id"],
                        "result": {"protocolVersion": "2025-11-25", "capabilities": {}, "serverInfo": {"name": "fake"}},
                    }).encode(), "application/json")
                    return
                if method == "notifications/initialized":
                    self._send(202, b"", "application/json")
                    return
                params = payload.get("params") or {}
                name = params.get("name")
                args = params.get("arguments") or {}
                req_id = payload.get("id")
                calls.append((str(name), dict(args)))
                if name == "media_search":
                    result = {"structuredContent": {
                        "items": [{"assetId": "a1", "kind": "image", "url": "http://127.0.0.1/a1"}],
                        "total": 1,
                    }}
                elif name == "media_inspect":
                    if args.get("asset_id") == "bad":
                        result = {"isError": True, "structuredContent": {
                            "error": "média introuvable", "code": "media_not_found",
                        }}
                    else:
                        text = json.dumps({"assetId": args.get("asset_id"), "kind": args.get("kind") or "image"})
                        result = {
                            "structuredContent": json.loads(text),
                            "content": [
                                {
                                    "type": "image",
                                    "data": base64.b64encode(b"FAKEPNG").decode("ascii"),
                                    "mimeType": "image/png",
                                },
                                {"type": "text", "text": text},
                            ],
                        }
                elif name == "assemble":
                    result = {"structuredContent": {"job_id": "asm-1", "status": "queued", "outputs": []}}
                else:
                    result = {"isError": True, "structuredContent": {"error": "outil inconnu", "code": "unknown_tool"}}
                self._send(200, json.dumps({
                    "jsonrpc": "2.0", "id": req_id, "result": result,
                }).encode(), "application/json")

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            cfg = copy.deepcopy(self.cfg)
            cfg["riverflash"]["mcp_url"] = f"http://127.0.0.1:{port}/mcp"
            manager = rf.RiverFlashManager(cfg, None)
            manager._service_status = lambda: {
                "services": {}, "any_listening": True, "mcp_ok": True,
                "owned": False, "external": True, "owned_entries": {},
            }

            payload, blocks = manager.media_inspect({"asset_id": "a1", "kind": "image"})
            self.assertEqual(payload, {"assetId": "a1", "kind": "image"})
            self.assertEqual(len(blocks), 2)
            self.assertEqual(blocks[0]["type"], "image")
            self.assertEqual(blocks[0]["mimeType"], "image/png")
            self.assertEqual(base64.b64decode(blocks[0]["data"]), b"FAKEPNG")
            self.assertEqual(blocks[1]["type"], "text")
            self.assertEqual(json.loads(blocks[1]["text"]), payload)
            self.assertEqual(calls[-1], ("media_inspect", {"asset_id": "a1", "kind": "image"}))

            search = manager.media_search({"query": "rivière", "type": "image", "limit": 5})
            self.assertEqual(search["total"], 1)
            self.assertEqual(search["items"][0]["assetId"], "a1")
            self.assertEqual(calls[-1], ("media_search", {"query": "rivière", "type": "image", "limit": 5}))

            assembled = manager.assemble({
                "segments": [{"history_id": "h1", "file": "plan.mp4"}],
                "production_id": "prod-1",
                "episode_id": "ep-02",
                "title": "Final",
                "audio_tracks": [{
                    "asset_id": "mus-1", "volume": 0.5, "loop": True, "fade_out_seconds": 1.5,
                }],
                "duration_policy": "strict",
            })
            self.assertEqual(assembled["job_id"], "asm-1")
            self.assertEqual(calls[-1], ("assemble", {
                "segments": [{"history_id": "h1", "file": "plan.mp4"}],
                "production_id": "prod-1",
                "episode_id": "ep-02",
                "title": "Final",
                "audio_tracks": [{
                    "asset_id": "mus-1", "volume": 0.5, "loop": True, "fade_out_seconds": 1.5,
                }],
                "duration_policy": "strict",
            }))

            before_calls = len(calls)
            for bad in (
                {"inconnu": 1},
                {"limit": 0},
                {"limit": True},
                {"limit": 1.5},
                {"offset": -1},
                {"type": "pdf"},
                {"query": 42},
                {"query": "x" * 301},
            ):
                with self.assertRaises(rf.RiverFlashError) as ctx:
                    manager.media_search(bad)
                self.assertEqual(ctx.exception.code, "invalid_arguments", bad)
            with self.assertRaises(rf.RiverFlashError) as ctx_search:
                manager.media_search("pas-un-objet")  # type: ignore[arg-type]
            self.assertEqual(ctx_search.exception.code, "invalid_arguments")
            for bad in (
                {"index": 99},
                {"frames": 1},
                {"kind": "pdf"},
                {"asset_id": 5},
                {"inconnu": True},
            ):
                with self.assertRaises(rf.RiverFlashError) as ctx:
                    manager.media_inspect(bad)
                self.assertEqual(ctx.exception.code, "invalid_arguments", bad)
            for bad in (
                {},
                {"asset_ids": ["a1"], "segments": [{"history_id": "h1", "file": "f.mp4"}]},
                {"asset_ids": "a1"},
                {"asset_ids": ["a1", 2]},
                {"segments": [{"history_id": "h1"}]},
                {"segments": [{"history_id": "h1", "file": "f.mp4", "extra": 1}]},
                {"segments": [{"history_id": "h1", "file": "f.mp4"}], "production_id": "Prod_1"},
                {"segments": [{"history_id": "h1", "file": "f.mp4"}], "category": "autre"},
                {"segments": [{"history_id": "h1", "file": "f.mp4"}], "audio_tracks": [{"volume": 0.5}]},
                {"segments": [{"history_id": "h1", "file": "f.mp4"}], "audio_tracks": [{"asset_id": "a", "extra": 1}]},
                {"segments": [{"history_id": "h1", "file": "f.mp4"}], "audio_tracks": [{"asset_id": "a", "volume": 3}]},
                {"segments": [{"history_id": "h1", "file": "f.mp4"}], "audio_tracks": [{"asset_id": "a", "duration_seconds": 0}]},
                {"segments": [{"history_id": "h1", "file": "f.mp4"}], "original_audio_volume": -1},
            ):
                with self.assertRaises(rf.RiverFlashError) as ctx:
                    manager.assemble(bad)
                self.assertEqual(ctx.exception.code, "invalid_arguments", bad)
            # Les validations locales n'atteignent jamais le serveur MCP.
            self.assertEqual(len(calls), before_calls)

            with self.assertRaises(rf.RiverFlashError) as ctx_bad:
                manager.media_inspect({"asset_id": "bad"})
            self.assertEqual(ctx_bad.exception.code, "media_not_found")
            self.assertIn("introuvable", ctx_bad.exception.message)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_inventory_h3_hidden_and_comfyui_roots(self) -> None:
        import brlauncher_riverflash as rf

        rf.clear_inventory_cache()
        self.addCleanup(rf.clear_inventory_cache)
        root = self.tmp / "inv"
        ff_dir = root / "freefield"
        apps = ff_dir / "apps"
        apps.mkdir(parents=True)
        rf_models = root / "rf-models"
        comfy_root = root / "ComfyUI"
        comfy_models = comfy_root / "models"
        bin_path = root / "bin" / "rf_cli"
        bin_path.parent.mkdir(parents=True)
        bin_path.write_text("#!/bin/sh\n", encoding="utf-8")
        (ff_dir / ".env").write_text(
            "PORT=31991\nRIVERFIELD_MCP_PORT=31992\nRIVERFIELD_CONSOLE_PORT=31993\n"
            "COMFY_BASE_URL=http://127.0.0.1:31994\n"
            f"RIVERFLASH_BIN={bin_path}\nRIVERFLASH_MODELS={rf_models}\nCOMFYUI_ROOT={comfy_root}\n",
            encoding="utf-8",
        )

        def write_app(app_id: str, data: dict[str, Any], manifest_dir: str) -> None:
            folder = apps / manifest_dir
            folder.mkdir(parents=True, exist_ok=True)
            payload = {"id": app_id, "name": app_id.title(), "section": "video"}
            payload.update(data)
            (folder / "app.json").write_text(json.dumps(payload), encoding="utf-8")

        # App RiverFlash prête : fichier trouvé par basename (file contient un sous-dossier).
        (rf_models / "diffusion_models").mkdir(parents=True)
        (rf_models / "diffusion_models" / "m.safetensors").write_bytes(b"w")
        write_app("rf-ready", {
            "riverflash": True,
            "section": "video",
            "models": [{"dir": "diffusion_models", "file": "sub/m.safetensors", "gb": 2}],
        }, "a-rf-ready")
        # App H3 : les fichiers H3 requis sont ajoutés au manifeste (profil H3).
        for dir_name, file_name in rf.H3_MODEL_FILES:
            target = rf_models / dir_name / file_name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"w")
        write_app("rf-h3", {
            "riverflash": {"profile": rf.H3_PROFILES[0]},
            "section": "video",
            "models": [{
                "dir": "diffusion_models",
                "file": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
            }],
        }, "b-rf-h3")
        # App ComfyUI : requis présent, requis vide (0 octet), optionnel manquant.
        (comfy_models / "loras").mkdir(parents=True)
        (comfy_models / "loras" / "present.safetensors").write_bytes(b"w")
        (comfy_models / "checkpoints").mkdir()
        (comfy_models / "checkpoints" / "empty.safetensors").write_bytes(b"")
        write_app("comfy-mixed", {
            "section": "image",
            "models": [
                {"dir": "loras", "file": "present.safetensors"},
                {"dir": "checkpoints", "file": "empty.safetensors"},
                {"dir": "vae", "file": "optional.bin", "optional": True, "gb": 0.25},
            ],
        }, "c-comfy")
        write_app("draft-app", {"draft": True, "section": "video", "models": []}, "e-draft")
        write_app("hidden-app", {"hidden": True, "section": "video", "models": []}, "d-hidden")

        cfg = copy.deepcopy(self.cfg)
        cfg["riverflash"]["freefield_dir"] = str(ff_dir)
        cfg["riverflash"]["mcp_url"] = ""
        cfg["riverflash"]["comfyui_root"] = str(comfy_root)
        manager = rf.RiverFlashManager(cfg, None)
        with mock.patch.object(rf, "_port_open", return_value=False), \
             mock.patch.object(rf, "_listener_pids", return_value=[]), \
             mock.patch.object(rf, "_http_get_json", return_value=None):
            st = manager.status()

        self.assertTrue(st["ok"])
        self.assertEqual(st["apps_summary"]["total"], 4)
        self.assertEqual(st["apps_summary"]["ready"], 3)
        self.assertEqual(st["apps_summary"]["sections"], {"video": 3, "image": 1})
        by_id = {app["id"]: app for app in st["apps"]}
        self.assertNotIn("hidden-app", by_id)
        self.assertTrue(by_id["rf-ready"]["ready"])
        self.assertEqual(by_id["rf-ready"]["models_available"], 1)
        self.assertTrue(by_id["rf-h3"]["ready"])
        self.assertEqual(by_id["rf-h3"]["models_total"], len(rf.H3_MODEL_FILES))
        self.assertFalse(by_id["comfy-mixed"]["ready"])
        self.assertEqual(by_id["comfy-mixed"]["missing_required"], ["checkpoints/empty.safetensors"])
        self.assertEqual(by_id["comfy-mixed"]["missing_optional"], ["vae/optional.bin"])
        self.assertTrue(by_id["draft-app"]["draft"])
        self.assertTrue(by_id["draft-app"]["ready"])
        self.assertEqual(st["models"]["riverflash"]["missing_required"], [])
        self.assertEqual(st["models"]["riverflash"]["required_total"], len(rf.H3_MODEL_FILES) + 1)
        self.assertEqual(st["models"]["riverflash"]["required_present"], len(rf.H3_MODEL_FILES) + 1)
        self.assertEqual(st["models"]["comfyui"]["missing_required"], ["checkpoints/empty.safetensors"])
        self.assertEqual(st["models"]["comfyui"]["required_total"], 2)
        self.assertEqual(st["models"]["comfyui"]["required_present"], 1)
        self.assertEqual(st["models"]["comfyui"]["optional_total"], 1)
        self.assertEqual(st["models"]["comfyui"]["missing_optional"], ["vae/optional.bin"])
        self.assertEqual(st["urls"]["studio"], "http://127.0.0.1:31991")
        self.assertEqual(st["urls"]["console"], "http://127.0.0.1:31993")
        self.assertEqual(st["urls"]["mcp"], "http://127.0.0.1:31992/mcp")
        self.assertEqual(st["urls"]["comfyui"], "http://127.0.0.1:8189")
        self.assertEqual(st["comfyui"]["root"], str(comfy_root))
        self.assertEqual(st["comfyui"]["models_root"], str(comfy_models))

    def test_keep_warm_holds_lease_renews_and_expires(self) -> None:
        import brlauncher_riverflash as rf

        cfg = copy.deepcopy(self.cfg)
        cfg["riverflash"]["keep_warm"] = True
        cfg["riverflash"]["keep_warm_ttl_s"] = 30
        cfg["riverflash"]["poll_interval_s"] = 0.2
        cfg["riverflash"]["stop_after_render"] = True
        sup = _FakeLeaseSupervisor()
        manager = rf.RiverFlashManager(cfg, sup)
        stopped: list[str] = []
        manager._ensure_running = lambda: {
            "owned": True, "started": True, "external": False, "mcp_ok": True,
        }
        manager._service_status = lambda: {
            "services": {}, "any_listening": True, "mcp_ok": True,
            "owned": True, "external": False, "owned_entries": {},
        }
        manager._stop_owned = lambda: (stopped.append("stop"), {"stopped": True, "method": "test"})[1]

        def mcp_call(name: str, arguments: dict[str, Any], *, timeout: float = 60.0, init_timeout: float = 20.0) -> dict[str, Any]:
            if name == "run_workflow":
                return {"job_id": "up-42"}
            if name == "job":
                return {
                    "job_id": "up-42", "status": "succeeded", "progress": 1.0,
                    "outputs": [{"type": "video", "file": "out.mp4"}],
                }
            if name == "media_search":
                return {"items": [], "total": 0}
            raise AssertionError(f"appel MCP inattendu : {name}")

        manager._mcp_call = mcp_call
        result = manager.render({"prompt": "rivière"}, wait=True, timeout=5)
        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(result["job_id"], "up-42")
        self.assertEqual(sup.acquire_calls, 1)
        self.assertEqual(stopped, [])
        self.assertIsNotNone(sup.lease)
        self.assertEqual(sup.lease["owner"], "riverfield")
        kw = manager._keep_warm_snapshot()
        self.assertTrue(kw["armed"])
        self.assertGreater(kw["remaining_s"], 0)
        self.assertEqual(sup.release_calls, 0)

        with mock.patch.object(rf, "_port_open", return_value=False):
            st = manager.status()
        self.assertTrue(st["keep_warm"]["active"])
        self.assertTrue(st["keep_warm"]["holding_gpu"])
        self.assertEqual(st["urls"]["mcp"], "http://127.0.0.1:3000/mcp")

        # Un appel média réussi pendant la fenêtre chaude renouvelle le TTL sans libérer le bail.
        old_deadline = time.time() + 1.0
        manager._keep_warm_until = old_deadline
        payload = manager.media_search({"query": "test"})
        self.assertEqual(payload["total"], 0)
        self.assertGreater(manager._keep_warm_until, old_deadline + 5)
        self.assertEqual(sup.release_calls, 0)
        self.assertEqual(stopped, [])

        # TTL expiré : la stack possédée est arrêtée et le bail libéré.
        manager._keep_warm_until = time.time() - 1
        self.assertTrue(manager.keep_warm_tick())
        self.assertEqual(stopped, ["stop"])
        self.assertIsNone(sup.lease)
        self.assertFalse(manager._keep_warm_snapshot()["armed"])
        self.assertEqual(manager._last_keep_warm_stop["stop"]["stopped"], True)

        # Échec d'arrêt : le bail et le TTL sont conservés pour une nouvelle tentative.
        sup2 = _FakeLeaseSupervisor()
        manager2 = rf.RiverFlashManager(cfg, sup2)
        sup2.acquire_lease("riverfield", "keep-warm")
        manager2._service_status = lambda: {
            "services": {}, "any_listening": True, "mcp_ok": True,
            "owned": True, "external": False, "owned_entries": {},
        }
        manager2._stop_owned = lambda: {"stopped": False, "reason": "échec test"}
        manager2._keep_warm_until = time.time() - 1
        self.assertFalse(manager2.keep_warm_tick())
        self.assertIsNotNone(sup2.lease)
        self.assertGreater(manager2._keep_warm_until, time.time() + 20)

    def test_keep_warm_tick_does_not_release_lease_during_startup(self) -> None:
        import brlauncher_riverflash as rf

        cfg = copy.deepcopy(self.cfg)
        cfg["riverflash"]["keep_warm"] = False
        sup = _FakeLeaseSupervisor()
        manager = rf.RiverFlashManager(cfg, sup)
        entered = threading.Event()
        allow_finish = threading.Event()
        errors: list[BaseException] = []
        result: dict[str, Any] = {}

        def ensure_running() -> dict[str, Any]:
            # Reproduit l'ordre réel de _start_owned : enregistrement "starting" sans PID
            # pendant que start.sh tourne, puis PID définitifs au retour.
            manager._write_runtime({
                "owned": True,
                "starting": True,
                "freefield_dir": str(self.ff_dir),
                "mcp_url": "",
                "started_at": core._now_iso(),
                "daemon_pid": os.getpid(),
                "pids": {},
                "ports": {},
                "external_comfy_at_start": False,
                "run_method": "start.sh --on-demand",
            })
            entered.set()
            if not allow_finish.wait(3.0):
                raise RuntimeError("fin de démarrage non autorisée")
            manager._write_runtime({
                "owned": True,
                "freefield_dir": str(self.ff_dir),
                "mcp_url": "",
                "started_at": core._now_iso(),
                "daemon_pid": os.getpid(),
                "pids": {"backend": {"pid": 4242, "starttime": "1"}},
                "ports": {},
                "external_comfy_at_start": False,
                "run_method": "start.sh --on-demand",
            })
            return {"owned": True, "started": True, "external": False, "mcp_ok": True}

        manager._service_status = lambda: {
            "services": {}, "any_listening": False, "mcp_ok": False,
            "owned": False, "external": False, "owned_entries": {},
        }
        manager._ensure_running = ensure_running

        def run_start() -> None:
            try:
                result.update(manager.start(reason="gui"))
            except BaseException as error:  # noqa: BLE001
                errors.append(error)

        thread = threading.Thread(target=run_start)
        thread.start()
        self.assertTrue(entered.wait(2.0))
        # Démarrage en cours (verrou de contrôle tenu, aucun PID enregistré) :
        # le tick ne doit pas libérer le bail GPU.
        self.assertIsNotNone(sup.lease)
        self.assertFalse(manager.keep_warm_tick())
        self.assertIsNotNone(sup.lease)
        self.assertEqual(sup.release_calls, 0)

        allow_finish.set()
        thread.join(timeout=3.0)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertTrue(result.get("started"))
        self.assertEqual(sup.lease["owner"], "riverfield")

        # Une fois la stack possédée vivante, le bail reste conservé.
        manager._entry_alive = lambda _entry: True
        self.assertFalse(manager.keep_warm_tick())
        self.assertIsNotNone(sup.lease)
        self.assertEqual(sup.release_calls, 0)

        # Stack possédée disparue hors démarrage : le bail orphelin est bien libéré.
        manager._owned_entries = lambda: {}
        self.assertFalse(manager.keep_warm_tick())
        self.assertIsNone(sup.lease)
        self.assertEqual(sup.release_calls, 1)

    def test_render_wait_timeout_reports_real_phase_and_job_continues(self) -> None:
        import brlauncher_riverflash as rf

        cfg = copy.deepcopy(self.cfg)
        cfg["riverflash"].update({
            "poll_interval_s": 0.2, "job_timeout_s": 0, "submit_timeout_s": 0,
            "stop_after_render": True, "keep_warm": False,
        })
        lease_gate = threading.Event()
        lease_entered = threading.Event()
        start_gate = threading.Event()
        submit_gate = threading.Event()
        second_poll = threading.Event()
        sup = _FakeLeaseSupervisor()
        original_acquire = sup.acquire_lease
        acquire_timeouts: list[Any] = []

        def gated_acquire(
            owner: str,
            label: str = "riverflash",
            *,
            timeout: float | None = None,
            cancel_event: threading.Event | None = None,
        ) -> dict[str, Any]:
            acquire_timeouts.append(timeout)
            lease_entered.set()
            lease_gate.wait(5.0)
            return original_acquire(owner, label, timeout=timeout, cancel_event=cancel_event)

        sup.acquire_lease = gated_acquire  # type: ignore[method-assign]
        manager = rf.RiverFlashManager(cfg, sup)
        stopped: list[bool] = []
        mcp_calls: list[tuple[str, dict[str, Any], Any]] = []
        poll_count = {"n": 0}

        def ensure_running() -> dict[str, Any]:
            start_gate.wait(5.0)
            return {"owned": True, "started": True, "external": False, "mcp_ok": True}

        def stop_owned() -> dict[str, Any]:
            stopped.append(True)
            return {"stopped": True, "method": "test"}

        def mcp_call(name: str, arguments: dict[str, Any], *, timeout: float | None = 60.0, init_timeout: float | None = None) -> dict[str, Any]:
            mcp_calls.append((name, dict(arguments), timeout))
            if name == "run_workflow":
                submit_gate.wait(5.0)
                return {"job_id": "up-77", "status": "queued", "progress": 0.0}
            if name == "job":
                poll_count["n"] += 1
                if poll_count["n"] == 1:
                    return {
                        "job_id": "up-77", "status": "processing",
                        "progress": {"value": 0.4, "step": "sample", "steps": ["sample"], "node": "h3"},
                    }
                if poll_count["n"] == 2:
                    second_poll.wait(5.0)
                    return {
                        "job_id": "up-77", "status": "succeeded", "progress": 1.0,
                        "outputs": [{"type": "video", "file": "out-01.mp4"}],
                    }
                raise AssertionError("poll inattendu")
            raise AssertionError(f"appel MCP inattendu : {name}")

        manager._ensure_running = ensure_running  # type: ignore[method-assign]
        manager._stop_owned = stop_owned  # type: ignore[method-assign]
        manager._mcp_call = mcp_call  # type: ignore[method-assign]

        def active_record() -> dict[str, Any] | None:
            with manager._lock:
                return manager._public_job(manager._active) if manager._active else None

        def wait_for(predicate: Any, description: str, timeout: float = 5.0) -> dict[str, Any]:
            deadline = time.monotonic() + timeout
            last = None
            while time.monotonic() < deadline:
                last = active_record()
                if predicate(last):
                    return last  # type: ignore[return-value]
                time.sleep(0.01)
            self.fail(f"{description} non atteint (dernier état : {last})")

        # 1) Attente bornée pendant acquiring_lease : retour job suivi + phase réelle.
        res = manager.render({"prompt": "rivière"}, wait=True, timeout=0.2)
        self.assertEqual(res["phase"], "acquiring_lease")
        self.assertEqual(res["status"], "queued")
        self.assertIs(res["wait"], False)
        self.assertIs(res["wait_timed_out"], True)
        self.assertEqual(res["tracking"], "background")
        self.assertIn("riverfield_job", res["message"])
        self.assertIsNone(res["job_id"])
        self.assertTrue(lease_entered.wait(2.0))
        self.assertEqual(acquire_timeouts, [None])
        self.assertTrue((self.tmp / "state" / "riverflash-jobs.json").is_file())

        # Job local pas encore soumis : job() répond localement sans appeler l'upstream.
        local = manager.job(res["id"])
        self.assertEqual(local["source"], "local")
        self.assertEqual(local["job"]["id"], res["id"])
        self.assertIsNone(local["job"]["job_id"])
        self.assertIn("pas encore soumis", local["message"])
        self.assertEqual(mcp_calls, [])

        # 2) Bail accordé -> starting_freefield (bloqué sur _ensure_running).
        lease_gate.set()
        wait_for(lambda rec: rec and rec.get("phase") == "starting_freefield", "starting_freefield")
        self.assertEqual(sup.acquire_calls, 1)
        self.assertEqual(sup.lease["owner"], "riverfield")
        self.assertEqual(mcp_calls, [])

        # 3) Freefield prêt -> submitting (bloqué sur run_workflow).
        start_gate.set()
        wait_for(lambda rec: rec and rec.get("phase") == "submitting", "submitting")
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not mcp_calls:
            time.sleep(0.01)
        self.assertEqual(mcp_calls[-1][0], "run_workflow")
        self.assertIsNone(mcp_calls[-1][2])
        self.assertEqual(mcp_calls[-1][1]["prompt"], "rivière")
        # Toujours pas de job_id upstream : job() reste local, aucun appel supplémentaire.
        before = len(mcp_calls)
        local2 = manager.job(res["id"])
        self.assertEqual(local2["source"], "local")
        self.assertEqual(len(mcp_calls), before)

        # 4) Soumission acceptée -> rendering avec progression fidèle du premier poll.
        submit_gate.set()
        rendered = wait_for(
            lambda rec: rec and rec.get("job_id") == "up-77" and rec.get("phase") == "rendering" and isinstance(rec.get("progress"), dict),
            "rendering avec progression",
        )
        self.assertEqual(rendered["status"], "processing")
        self.assertEqual(rendered["progress"]["value"], 0.4)
        self.assertEqual(rendered["progress"]["node"], "h3")

        # 5) Fin réelle : le job poursuit en arrière-plan jusqu'au succès, sans plafond.
        second_poll.set()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and active_record() is not None:
            time.sleep(0.01)
        self.assertIsNone(active_record())
        final = manager.job(res["id"])
        self.assertEqual(final["source"], "local")
        self.assertEqual(final["job"]["status"], "succeeded")
        self.assertEqual(final["job"]["phase"], "succeeded")
        self.assertEqual(final["job"]["progress"], 1.0)
        self.assertEqual(final["job"]["outputs"], [{"type": "video", "file": "out-01.mp4"}])
        self.assertEqual([c[0] for c in mcp_calls], ["run_workflow", "job", "job"])
        self.assertEqual([c[2] for c in mcp_calls], [None, 25.0, 25.0])
        self.assertEqual(stopped, [True])
        self.assertEqual(sup.release_calls, 1)
        self.assertIsNone(sup.lease)

    def test_render_timeout_zero_unlimited_and_invalid_timeouts(self) -> None:
        import brlauncher_riverflash as rf

        cfg = copy.deepcopy(self.cfg)
        cfg["riverflash"].update({
            "poll_interval_s": 0.2, "job_timeout_s": 0, "submit_timeout_s": 0,
            "stop_after_render": False, "keep_warm": False,
        })
        sup = _FakeLeaseSupervisor()
        manager = rf.RiverFlashManager(cfg, sup)
        self.assertIsNone(manager.start_timeout)
        self.assertIsNone(manager.job_timeout)
        self.assertIsNone(manager.submit_timeout)
        manager._ensure_running = lambda: {"owned": False, "started": False, "external": True, "mcp_ok": True}  # type: ignore[method-assign]
        calls: list[tuple[str, dict[str, Any], Any]] = []

        def mcp_call(name: str, arguments: dict[str, Any], *, timeout: float | None = 60.0, init_timeout: float | None = None) -> dict[str, Any]:
            calls.append((name, dict(arguments), timeout))
            if name == "run_workflow":
                return {"job_id": "up-1", "status": "queued", "progress": 0.0}
            if name == "job":
                return {"job_id": "up-1", "status": "succeeded", "progress": 1.0, "outputs": [{"file": "out.mp4"}]}
            raise AssertionError(name)

        manager._mcp_call = mcp_call  # type: ignore[method-assign]
        result = manager.render({"prompt": "long"}, wait=True, timeout=0)
        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(result["phase"], "succeeded")
        self.assertEqual([c[0] for c in calls], ["run_workflow", "job"])
        self.assertIsNone(calls[0][2])
        self.assertEqual(calls[1][2], 25.0)
        record = manager._jobs[result["id"]]
        self.assertIsNone(record["wait_timeout_s"])
        self.assertIsNone(record["deadline_epoch"])
        self.assertIsNone(sup.lease)
        self.assertEqual(sup.release_calls, 1)
        for bad in (-1, True, float("nan"), float("inf"), "10"):
            with self.assertRaises(rf.RiverFlashError) as ctx:
                manager.render({"prompt": "x"}, wait=True, timeout=bad)  # type: ignore[arg-type]
            self.assertEqual(ctx.exception.code, "invalid_arguments")

    def test_poll_transient_errors_retried_until_success(self) -> None:
        import brlauncher_riverflash as rf

        cfg = copy.deepcopy(self.cfg)
        cfg["riverflash"].update({
            "poll_interval_s": 0.2, "job_timeout_s": 0, "stop_after_render": False, "keep_warm": False,
        })
        sup = _FakeLeaseSupervisor()
        manager = rf.RiverFlashManager(cfg, sup)
        manager._ensure_running = lambda: {"owned": False, "started": False, "external": True, "mcp_ok": True}  # type: ignore[method-assign]
        mcp_calls: list[tuple[str, Any]] = []
        poll = {"n": 0}

        def mcp_call(name: str, arguments: dict[str, Any], *, timeout: float | None = 60.0, init_timeout: float | None = None) -> dict[str, Any]:
            mcp_calls.append((name, timeout))
            if name == "run_workflow":
                return {"job_id": "up-tr", "status": "queued"}
            if name == "job":
                poll["n"] += 1
                if poll["n"] <= 2:
                    raise rf.RiverFlashError("Freefield temporairement indisponible", code="riverflash_mcp_unreachable", status=503)
                if poll["n"] == 3:
                    return {"job_id": "up-tr", "status": "processing", "progress": 0.5}
                return {"job_id": "up-tr", "status": "succeeded", "progress": 1.0, "outputs": [{"type": "video", "file": "out.mp4"}]}
            raise AssertionError(name)

        manager._mcp_call = mcp_call  # type: ignore[method-assign]
        result = manager.render({"prompt": "x"}, wait=True, timeout=0)
        self.assertEqual(result["status"], "succeeded")
        self.assertIsNone(result["error"])
        self.assertEqual(poll["n"], 4)
        self.assertEqual(len([c for c in mcp_calls if c[0] == "job"]), 4)
        self.assertEqual(mcp_calls[-1], ("job", 25.0))
        self.assertIsNone(sup.lease)
        self.assertEqual(sup.release_calls, 1)

    def test_job_local_unsent_no_upstream_and_local_cancel(self) -> None:
        import brlauncher_riverflash as rf

        cfg = copy.deepcopy(self.cfg)
        cfg["riverflash"].update({
            "poll_interval_s": 0.2, "job_timeout_s": 0, "stop_after_render": False, "keep_warm": False,
        })
        gate = threading.Event()
        entered = threading.Event()
        sup = _FakeLeaseSupervisor()
        original_acquire = sup.acquire_lease

        def gated_acquire(
            owner: str,
            label: str = "riverflash",
            *,
            timeout: float | None = None,
            cancel_event: threading.Event | None = None,
        ) -> dict[str, Any]:
            entered.set()
            gate.wait(5.0)
            return original_acquire(owner, label, timeout=timeout, cancel_event=cancel_event)

        sup.acquire_lease = gated_acquire  # type: ignore[method-assign]
        manager = rf.RiverFlashManager(cfg, sup)
        upstream: list[str] = []

        def mcp_call(name: str, arguments: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
            upstream.append(name)
            raise AssertionError("aucun appel upstream ne doit partir pour un job local non soumis")

        manager._mcp_call = mcp_call  # type: ignore[method-assign]
        res = manager.render({"prompt": "x"}, wait=False)
        self.assertTrue(entered.wait(2.0))
        with manager._lock:
            self.assertEqual(manager._active["phase"], "acquiring_lease")
        job = manager.job(res["id"])
        self.assertEqual(job["source"], "local")
        self.assertIsNone(job["job"]["job_id"])
        self.assertIn("pas encore soumis", job["message"])
        cancelled = manager.job(res["id"], cancel=True)
        self.assertEqual(cancelled["source"], "local")
        self.assertTrue(cancelled["job"]["cancel_requested"])
        self.assertIn("annulation demandée localement", cancelled["message"])
        gate.set()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with manager._lock:
                if manager._active is None:
                    break
            time.sleep(0.01)
        with manager._lock:
            self.assertIsNone(manager._active)
        final = manager.job(res["id"])
        self.assertEqual(final["source"], "local")
        self.assertEqual(final["job"]["status"], "canceled")
        self.assertEqual(final["job"]["phase"], "canceled")
        self.assertEqual(final["job"]["error_code"], "riverflash_canceled")
        self.assertIsNone(final["job"]["error"])
        self.assertEqual(upstream, [])
        # L'annulation a interrompu l'attente du bail avant son obtention :
        # aucun bail n'a été pris, donc rien à libérer.
        self.assertIsNone(sup.lease)
        self.assertEqual(sup.release_calls, 0)

    def test_local_cancel_interrupts_acquiring_lease_wait(self) -> None:
        import brlauncher_gateway as gw
        import brlauncher_riverflash as rf

        cfg = copy.deepcopy(self.cfg)
        cfg["riverflash"].update({
            "poll_interval_s": 0.2, "job_timeout_s": 0, "stop_after_render": True, "keep_warm": False,
        })
        sup = _FakeLeaseSupervisor()
        entered = threading.Event()
        release_gate = threading.Event()
        seen_cancel: list[bool] = []

        def blocking_acquire(
            owner: str,
            label: str = "riverflash",
            *,
            timeout: float | None = None,
            cancel_event: threading.Event | None = None,
        ) -> dict[str, Any]:
            entered.set()
            while not release_gate.is_set():
                if cancel_event is not None and cancel_event.is_set():
                    seen_cancel.append(True)
                    raise gw.GatewayError(499, "client_disconnected", "Client parti.")
                time.sleep(0.01)
            return sup.acquire_lease(owner, label, timeout=timeout)

        sup.acquire_lease = blocking_acquire  # type: ignore[method-assign]
        manager = rf.RiverFlashManager(cfg, sup)
        manager._mcp_call = lambda *a, **k: (_ for _ in ()).throw(AssertionError("aucun appel upstream"))  # type: ignore[method-assign]
        res = manager.render({"prompt": "x"}, wait=False)
        self.assertTrue(entered.wait(2.0))
        self.assertEqual(manager.job(res["id"])["job"]["phase"], "acquiring_lease")
        cancelled = manager.job(res["id"], cancel=True)
        self.assertEqual(cancelled["source"], "local")
        self.assertTrue(cancelled["job"]["cancel_requested"])
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            with manager._lock:
                if manager._active is None:
                    break
            time.sleep(0.01)
        final = manager.job(res["id"])
        self.assertEqual(final["job"]["status"], "canceled")
        self.assertEqual(final["job"]["phase"], "canceled")
        self.assertEqual(final["job"]["error_code"], "riverflash_canceled")
        self.assertIsNone(final["job"]["error"])
        self.assertEqual(seen_cancel, [True])
        self.assertEqual(sup.acquire_calls, 0)
        self.assertIsNone(sup.lease)
        self.assertEqual(sup.release_calls, 0)
        release_gate.set()

    def test_resume_jobs_follows_active_job_without_deadline(self) -> None:
        import brlauncher_riverflash as rf

        cfg = copy.deepcopy(self.cfg)
        cfg["riverflash"].update({
            "poll_interval_s": 0.2, "job_timeout_s": 0, "stop_after_render": True, "keep_warm": False,
        })
        core.write_state(
            rf.JOBS_FILE,
            {
                "active": {
                    "id": "resume-1",
                    "job_id": "up-resume",
                    "workflow_id": "h3-ref2va-riverflash",
                    "status": "processing",
                    "phase": "rendering",
                    "owned_freefield": False,
                    "progress": 0.5,
                },
                "history": [],
            },
        )
        sup = _FakeLeaseSupervisor()
        manager = rf.RiverFlashManager(cfg, sup)
        manager._stop_owned = lambda: {"stopped": True}  # type: ignore[method-assign]
        mcp_calls: list[tuple[str, dict[str, Any], Any]] = []

        def mcp_call(name: str, arguments: dict[str, Any], *, timeout: float | None = 60.0, init_timeout: float | None = None) -> dict[str, Any]:
            mcp_calls.append((name, dict(arguments), timeout))
            if name == "job":
                return {
                    "job_id": "up-resume", "status": "succeeded", "progress": 1.0,
                    "outputs": [{"type": "video", "file": "out.mp4"}],
                }
            raise AssertionError(name)

        manager._mcp_call = mcp_call  # type: ignore[method-assign]
        manager.resume_jobs()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with manager._lock:
                if manager._active is None and manager._jobs["resume-1"]["status"] == "succeeded":
                    break
            time.sleep(0.01)
        self.assertEqual(manager._jobs["resume-1"]["status"], "succeeded")
        self.assertIsNone(manager._jobs["resume-1"].get("deadline_epoch"))
        self.assertIn("resume-1", manager._history)
        self.assertEqual([c[0] for c in mcp_calls], ["job"])
        self.assertEqual(mcp_calls[0][2], 25.0)
        # Bail orphelin/perdu repris pour protéger le rendu, puis libéré en fin de job.
        self.assertEqual(sup.acquire_calls, 1)
        self.assertEqual(sup.release_calls, 1)
        self.assertIsNone(sup.lease)

    def test_mcp_call_initialization_uses_call_timeout_without_fixed_cap(self) -> None:
        import brlauncher_riverflash as rf

        cfg = copy.deepcopy(self.cfg)
        manager = rf.RiverFlashManager(cfg, None)
        seen: list[tuple[str, Any]] = []

        class FakeClient:
            def __init__(self, timeout: float | None) -> None:
                self.timeout = timeout

            def initialize(self, *, timeout: float | None = 20.0) -> dict[str, Any]:
                seen.append(("init", timeout))
                return {"protocolVersion": "2025-11-25"}

            def call_tool(self, name: str, arguments: dict[str, Any], *, timeout: float | None = 60.0) -> dict[str, Any]:
                seen.append(("call", (name, timeout)))
                return {"ok": True}

        manager._new_client = lambda timeout=30.0: FakeClient(timeout)  # type: ignore[method-assign]
        manager._mcp_call("job", {"job_id": "x"}, timeout=None)
        manager._mcp_call("job", {"job_id": "x"}, timeout=123.0)
        self.assertEqual(
            seen,
            [("init", None), ("call", ("job", None)), ("init", 123.0), ("call", ("job", 123.0))],
        )
        assembled: list[tuple[str, Any]] = []

        def mcp_call(name: str, arguments: dict[str, Any], *, timeout: float | None = 60.0, init_timeout: float | None = None) -> dict[str, Any]:
            assembled.append((name, timeout))
            return {"job_id": "asm-9", "status": "queued"}

        manager._mcp_call = mcp_call  # type: ignore[method-assign]
        manager._run_while_running = lambda _label, func: func()  # type: ignore[method-assign]
        out = manager.assemble({"segments": [{"history_id": "h1", "file": "f.mp4"}]})
        self.assertEqual(out["job_id"], "asm-9")
        self.assertEqual(assembled, [("assemble", None)])

    def test_preempt_for_gpu_parks_owned_gpu_and_never_blocks(self) -> None:
        import brlauncher_riverflash as rf

        cfg = copy.deepcopy(self.cfg)
        cfg["riverflash"]["keep_warm"] = True
        sup = _FakeLeaseSupervisor()
        sup.acquire_lease("riverfield", "keep-warm")
        manager = rf.RiverFlashManager(cfg, sup)
        manager._keep_warm_until = time.time() + 60
        manager._service_status = lambda: {
            "services": {}, "any_listening": True, "mcp_ok": True,
            "owned": True, "external": False, "owned_entries": {},
        }
        parked: list[dict[str, Any]] = []

        def park(owned: dict[str, Any]) -> dict[str, Any]:
            parked.append(owned)
            return {"parked": True, "busy": False, "details": {"comfyui": {"status": 200}}}

        manager._park_riverfield_gpu = park

        def fail_stop() -> dict[str, Any]:
            raise AssertionError("la préemption partielle ne doit pas arrêter la stack")

        manager._stop_owned = fail_stop

        result = manager.preempt_for_gpu("llm_waiting")
        self.assertTrue(result["preempted"])
        self.assertTrue(result["parked"])
        self.assertFalse(result["busy"])
        self.assertEqual(parked, [{}])
        self.assertIsNone(sup.lease)
        self.assertFalse(manager._keep_warm_snapshot()["armed"])

        # Verrou de contrôle déjà tenu : retour immédiat sans bloquer.
        self.assertTrue(manager._control_lock.acquire(blocking=False))
        try:
            busy = manager.preempt_for_gpu("llm_waiting")
        finally:
            manager._control_lock.release()
        self.assertTrue(busy["busy"])
        self.assertFalse(busy["preempted"])

        # Rendu actif : jamais parqué.
        manager._active = {"id": "job-1", "status": "processing"}
        active_res = manager.preempt_for_gpu("llm_waiting")
        self.assertTrue(active_res["busy"])
        self.assertFalse(active_res["preempted"])
        manager._active = None

        # Parcage différé (GPU réellement occupé) : bail et keep-warm conservés.
        sup.acquire_lease("riverfield", "keep-warm")
        manager._keep_warm_until = time.time() + 60
        manager._park_riverfield_gpu = lambda _owned: {
            "parked": False, "busy": True, "reason": "worker ComfyUI occupé",
        }
        defer = manager.preempt_for_gpu("llm_waiting")
        self.assertTrue(defer["busy"])
        self.assertFalse(defer["preempted"])
        self.assertIsNotNone(sup.lease)
        self.assertTrue(manager._keep_warm_snapshot()["armed"])
        sup.release_lease("riverfield")

        # Instance externe : jamais arrêtée, keep-warm ignoré, bail Riverfield libéré.
        sup2 = _FakeLeaseSupervisor()
        sup2.acquire_lease("riverfield", "keep-warm")
        manager2 = rf.RiverFlashManager(cfg, sup2)
        manager2._keep_warm_until = time.time() + 60

        def fail_stop2() -> dict[str, Any]:
            raise AssertionError("une instance externe ne doit jamais être arrêtée")

        manager2._stop_owned = fail_stop2
        manager2._service_status = lambda: {
            "services": {}, "any_listening": True, "mcp_ok": True,
            "owned": False, "external": True, "owned_entries": {},
        }
        ext = manager2.preempt_for_gpu("llm_waiting")
        self.assertFalse(ext["preempted"])
        self.assertTrue(ext["external"])
        self.assertIsNone(sup2.lease)
        self.assertFalse(manager2._keep_warm_snapshot()["armed"])

        # Keep-warm expiré sur instance externe : rien n'est arrêté.
        sup2.acquire_lease("riverfield", "keep-warm")
        manager2._keep_warm_until = time.time() - 1
        self.assertTrue(manager2.keep_warm_tick())
        self.assertIsNone(sup2.lease)
        self.assertFalse(manager2._keep_warm_snapshot()["armed"])

    def test_park_riverfield_gpu_calls_local_components_and_reports_busy(self) -> None:
        import brlauncher_riverflash as rf

        manager = rf.RiverFlashManager(copy.deepcopy(self.cfg), None)
        manager._native_render_active = lambda _owned: False
        calls: list[tuple[str, str]] = []

        def fake_post(
            url: str,
            payload: dict[str, Any] | None = None,
            *,
            token: str = "",
            timeout: float = 30.0,
        ) -> dict[str, Any]:
            calls.append((url, token))
            if url.endswith("/riverfield/workspace-comfy"):
                return {"ok": True, "status": 200, "body": {"managed": True, "state": "parked"}}
            if url.endswith("/api/agent/runtime/unload"):
                return {"ok": True, "status": 200, "body": {"phase": "unloaded"}}
            if url.endswith("/api/halogen/stop"):
                return {"ok": True, "status": 200, "body": {"stopped": True, "external": False, "verifiedGone": True}}
            raise AssertionError(url)

        def fake_get(url: str, timeout: float = 2.5) -> Any:
            if url.endswith("/api/gpu"):
                return {"running": 0, "scheduler_busy": False, "inference_active": False}
            if url.endswith("/api/halogen"):
                return {"configured": True, "running": True, "ready": True}
            raise AssertionError(url)

        with mock.patch.object(rf, "_port_open", lambda _port: True), \
             mock.patch.object(rf, "_http_get_json", side_effect=fake_get), \
             mock.patch.object(rf, "_http_post_json", side_effect=fake_post):
            out = manager._park_riverfield_gpu({"web": {"pid": 1, "starttime": ""}})
        self.assertTrue(out["parked"])
        self.assertFalse(out["busy"])
        self.assertEqual(
            [url for url, _ in calls],
            [
                "http://127.0.0.1:8123/riverfield/workspace-comfy",
                "http://127.0.0.1:3100/api/agent/runtime/unload",
                "http://127.0.0.1:3100/api/halogen/stop",
            ],
        )
        self.assertEqual(calls[0][1], "secret-token")

        # Halogen Riverfield non configuré (ex. preset Launcher hors intégration) :
        # aucun POST stop (qui répondrait 500), le parcage reste valide.
        calls.clear()

        def unconfigured_post(
            url: str,
            payload: dict[str, Any] | None = None,
            *,
            token: str = "",
            timeout: float = 30.0,
        ) -> dict[str, Any]:
            calls.append((url, token))
            if url.endswith("/riverfield/workspace-comfy"):
                return {"ok": True, "status": 200, "body": {"managed": True, "state": "parked"}}
            if url.endswith("/api/agent/runtime/unload"):
                return {"ok": True, "status": 200, "body": {"phase": "unloaded"}}
            raise AssertionError(f"POST inattendu : {url}")

        def unconfigured_get(url: str, timeout: float = 2.5) -> Any:
            if url.endswith("/api/gpu"):
                return {"running": 0, "scheduler_busy": False, "inference_active": False}
            if url.endswith("/api/halogen"):
                return {"configured": False, "running": False, "ready": False}
            raise AssertionError(url)

        with mock.patch.object(rf, "_port_open", lambda _port: True), \
             mock.patch.object(rf, "_http_get_json", side_effect=unconfigured_get), \
             mock.patch.object(rf, "_http_post_json", side_effect=unconfigured_post):
            skipped = manager._park_riverfield_gpu({"web": {"pid": 1, "starttime": ""}})
        self.assertTrue(skipped["parked"])
        self.assertFalse(skipped["busy"])
        self.assertTrue(skipped["details"]["halogen"]["skipped"])
        self.assertEqual(
            [url for url, _ in calls],
            [
                "http://127.0.0.1:8123/riverfield/workspace-comfy",
                "http://127.0.0.1:3100/api/agent/runtime/unload",
            ],
        )

        # Échec réel de l'arrêt Halogen : jamais prétendre le GPU libéré.
        def failed_stop_post(
            url: str,
            payload: dict[str, Any] | None = None,
            *,
            token: str = "",
            timeout: float = 30.0,
        ) -> dict[str, Any]:
            if url.endswith("/riverfield/workspace-comfy"):
                return {"ok": True, "status": 200, "body": {"managed": True, "state": "parked"}}
            if url.endswith("/api/agent/runtime/unload"):
                return {"ok": True, "status": 200, "body": {"phase": "unloaded"}}
            if url.endswith("/api/halogen/stop"):
                return {"ok": False, "status": 500, "body": {"error": "preset mismatch"}}
            raise AssertionError(url)

        with mock.patch.object(rf, "_port_open", lambda _port: True), \
             mock.patch.object(rf, "_http_get_json", side_effect=fake_get), \
             mock.patch.object(rf, "_http_post_json", side_effect=failed_stop_post):
            failed = manager._park_riverfield_gpu({"web": {"pid": 1, "starttime": ""}})
        self.assertFalse(failed["parked"])
        self.assertTrue(failed["busy"])
        self.assertIn("500", failed["reason"])

        # Travail GPU Riverfield actif (job accepté avant le démarrage de rf_cli) :
        # busy immédiat, aucun parcage ni libération.
        calls.clear()

        def active_work_get(url: str, timeout: float = 2.5) -> Any:
            if url.endswith("/api/gpu"):
                return {"running": 1, "scheduler_busy": True, "inference_active": False}
            raise AssertionError(url)

        with mock.patch.object(rf, "_port_open", lambda _port: True), \
             mock.patch.object(rf, "_http_get_json", side_effect=active_work_get), \
             mock.patch.object(rf, "_http_post_json", side_effect=AssertionError("aucun POST attendu")):
            active = manager._park_riverfield_gpu({"web": {"pid": 1, "starttime": ""}})
        self.assertFalse(active["parked"])
        self.assertTrue(active["busy"])
        self.assertEqual(active["details"]["web_gpu"]["running"], 1)

        # Worker ComfyUI occupé : busy immédiat, l'agent et Halogen ne sont pas touchés.
        calls.clear()

        def busy_post(
            url: str,
            payload: dict[str, Any] | None = None,
            *,
            token: str = "",
            timeout: float = 30.0,
        ) -> dict[str, Any]:
            calls.append((url, token))
            return {"ok": False, "status": 409, "body": {"error": "ComfyUI has an active submission or queued work"}}

        with mock.patch.object(rf, "_port_open", lambda _port: True), \
             mock.patch.object(rf, "_http_get_json",
                               lambda url, timeout=2.5: {"running": 0, "scheduler_busy": False,
                                                         "inference_active": False}), \
             mock.patch.object(rf, "_http_post_json", side_effect=busy_post):
            busy = manager._park_riverfield_gpu({"web": {"pid": 1, "starttime": ""}})
        self.assertTrue(busy["busy"])
        self.assertFalse(busy["parked"])
        self.assertEqual(len(calls), 1)

        # Rendu natif rf_cli actif : busy sans aucun appel d'arrêt.
        manager._native_render_active = lambda _owned: True
        with mock.patch.object(rf, "_http_post_json", side_effect=AssertionError("aucun appel attendu")):
            native = manager._park_riverfield_gpu({"web": {"pid": 1, "starttime": ""}})
        self.assertTrue(native["busy"])
        self.assertFalse(native["parked"])

    def test_start_owned_injects_blackriver_gateway_url(self) -> None:
        import brlauncher_riverflash as rf

        (self.ff_dir / "start.sh").write_text("#!/bin/sh\n", encoding="utf-8")
        manager = rf.RiverFlashManager(copy.deepcopy(self.cfg), None)
        captured: dict[str, Any] = {}

        class FakeProcess:
            pid = 12345

            def wait(self, timeout: float | None = None) -> int:
                return 0

        def fake_popen(*args: Any, **kwargs: Any) -> FakeProcess:
            captured["args"] = args
            captured["env"] = kwargs.get("env") or {}
            return FakeProcess()

        manager._mcp_health = lambda: True
        manager._collect_owned_pids = lambda: {"web": {"pid": 12345, "starttime": "1"}}
        with mock.patch.object(rf.subprocess, "Popen", side_effect=fake_popen):
            started = manager._start_owned()
        self.assertTrue(started["owned"])
        self.assertEqual(
            captured["env"].get("BLACKRIVER_GATEWAY_URL"),
            core.gateway_base_url(self.cfg),
        )

    def test_riverfield_config_update_and_manager_apply(self) -> None:
        import brlauncher_riverflash as rf

        cfg = copy.deepcopy(self.cfg)
        original = copy.deepcopy(cfg["riverflash"])
        updated = rf.update_riverfield_config(cfg, {
            "keep_warm": True,
            "keep_warm_ttl_s": 45,
            "stop_after_render": False,
            "workflow_id": " h3-fl2va-riverflash ",
        })
        self.assertEqual(cfg["riverflash"], original)  # copie sans mutation
        self.assertTrue(updated["riverflash"]["keep_warm"])
        self.assertEqual(updated["riverflash"]["keep_warm_ttl_s"], 45)
        self.assertFalse(updated["riverflash"]["stop_after_render"])
        self.assertEqual(updated["riverflash"]["workflow_id"], "h3-fl2va-riverflash")
        for bad in (
            {"inconnu": 1},
            {"keep_warm": "oui"},
            {"stop_after_render": 1},
            {"keep_warm_ttl_s": 1},
            {"keep_warm_ttl_s": 90000},
            {"keep_warm_ttl_s": float("nan")},
            {"workflow_id": "  "},
            {"workflow_id": "x" * 161},
        ):
            with self.assertRaises(rf.RiverFlashError) as ctx:
                rf.update_riverfield_config(cfg, bad)
            self.assertEqual(ctx.exception.code, "invalid_arguments", bad)

        rf.update_riverfield_config(cfg, {
            "keep_warm": True,
            "keep_warm_ttl_s": 30,
            "workflow_id": "wf-1",
        }, save=True)
        on_disk = json.loads((self.tmp / "config" / "launcher.json").read_text(encoding="utf-8"))
        self.assertTrue(on_disk["riverflash"]["keep_warm"])
        self.assertEqual(on_disk["riverflash"]["keep_warm_ttl_s"], 30)
        self.assertEqual(on_disk["riverflash"]["workflow_id"], "wf-1")
        self.assertEqual(on_disk["riverflash"]["freefield_dir"], str(self.ff_dir))

        manager = rf.RiverFlashManager(self.cfg, None)
        applied = manager.apply_config({
            "keep_warm": True,
            "keep_warm_ttl_s": 20,
            "stop_after_render": False,
            "workflow_id": "wf-2",
        })
        self.assertTrue(applied["keep_warm"])
        self.assertEqual(applied["keep_warm_ttl_s"], 20)
        self.assertFalse(applied["stop_after_render"])
        self.assertEqual(applied["workflow_id"], "wf-2")
        self.assertTrue(manager.keep_warm)
        self.assertEqual(manager.keep_warm_ttl_s, 20)
        self.assertFalse(manager.stop_after_render)
        self.assertEqual(manager.workflow_id, "wf-2")

        # TTL modifié pendant une fenêtre chaude : la durée restante est réarmée.
        manager._keep_warm_until = time.time() + 1
        manager.apply_config({"keep_warm_ttl_s": 50})
        self.assertGreater(manager._keep_warm_until, time.time() + 40)
        manager.apply_config({"keep_warm": False})
        self.assertIsNone(manager._keep_warm_until)
        self.assertFalse(manager.keep_warm)


if __name__ == "__main__":
    unittest.main(verbosity=2)
