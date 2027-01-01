<div align="center">

<img src="assets/blackriver-launcher.svg" width="112" alt="BlackRiver Launcher logo">

# BlackRiver Launcher

**One GTK4 control center for the local BlackRiver AI stack.**

Start, stop and supervise Halogen Flash, DeepRiver Flash, the on-demand NPU pool,
Riverfield / RiverFlash and DeepSeek Harness from a single window — behind one
OpenAI-compatible gateway, an MCP server and an exclusive GPU lease.

[![License: MIT](assets/badges/license.svg)](LICENSE)
[![Python 3.10+](assets/badges/python.svg)](https://www.python.org/)
[![GTK 4](assets/badges/gtk4.svg)](https://docs.gtk.org/gtk4/)
[![libadwaita 1](assets/badges/libadwaita.svg)](https://gnome.pages.gitlab.gnome.org/libadwaita/)
[![Platform: Linux](assets/badges/platform-linux.svg)](#requirements)

**English** · [Français](README.fr.md)

</div>

---

## Table of contents

1. [Overview](#overview)
2. [Features](#features)
3. [Architecture](#architecture)
4. [Ports](#ports)
5. [Requirements](#requirements)
6. [Quick start](#quick-start)
7. [Interface](#interface)
8. [Command line](#command-line)
9. [Configuration and state](#configuration-and-state)
10. [Safety and ownership model](#safety-and-ownership-model)
11. [Repository layout](#repository-layout)
12. [Testing](#testing)
13. [Related projects](#related-projects)
14. [License](#license)

## Overview

BlackRiver Launcher is an autonomous desktop and command-line operator for the
BlackRiver local AI stack. It lives outside BlackRiver Workspace and drives its
own engines on dedicated ports, so it can coexist with a Workspace installation
without sharing containers, state directories or ports.

It is deliberately conservative:

- it only stops, reloads or removes an engine it started itself and recorded
  (container labels and IDs, PID file plus process start time);
- it never doubles an engine that is already listening on a port, and never
  stops an unowned instance without explicit consent;
- it refuses to start a heavy engine when RAM / GTT headroom or another GPU
  process would make coexistence unsafe;
- it never downloads model weights, container images or binaries implicitly;
  downloads run only from an explicit confirmed action.

## Features

| Capability | What the launcher does |
| --- | --- |
| **Halogen Flash** | Starts, stops and inspects the launcher-owned Podman container (`blackriver-launcher-halogen`, API `8741`). The catalog ships 33 model variants; the context profile, KV slots, KV8 cache, vision tower and prefill cap are selectable from the GUI or CLI (Loom presets impose their own capacity). For SelfSynth and VQ13, a derived 1,048,576-token Loom preset is materialized at launch without modifying the pinned bundle. The page also has **Check for update** / **Update image** buttons (and `halogen check-update` / `halogen update` CLI commands) that compare runtime tags and pull a newer image only after explicit confirmation, without stopping the active container or touching model weights. An explicit **Download missing files** action (and `halogen download <variant> [--dry-run] [--yes]`) fetches pinned bundle files after confirmation with resume, size/SHA-256 verification, `.verified.json` receipts, progress and cancel; existing conflicts are never overwritten. All 26 pinned bundle variants, including SelfSynth, use this explicit download path; the 7 historical non-bundle variants report download as unsupported. |
| **DeepRiver Flash** | Drives the sibling server's `start.sh` / `stop.sh` with a dedicated configuration file and isolated `state/deepriver/{run,logs,cache}` directories on API `8092`. Exposes the 11 model profiles published by DeepRiver Flash Server. |
| **Gufo** | Starts, stops and inspects the launcher-owned Podman container (`blackriver-launcher-gufo`, API `8744`) using the official `ghcr.io/gufo-org/toolboxes/gufo-runtime:0.46.0` image. The catalog ships 22 official Gufo model presets (text, embedding, ASR, TTS, image, video, decision, rerank, audio-generation) plus a separate MiniCPM-o 5.5 Uncensored omni preset on API `8745` that requires `llama-omni-server` (llama.cpp-omni). Explicit downloads use the same resume/SHA-256/`.verified.json` path as Halogen; image updates require confirmation and never stop the active container or touch weights. |
| **NPU pool** | Always-on proxy on `8742` that starts an ephemeral worker container on `/dev/accel/accel0` per request, with optional keep-warm ASR / TTS, per-task model choices, 30 NPU presets and explicit, resumable, integrity-checked downloads. |
| **Unified gateway** | Resident daemon on `8740`: an OpenAI-compatible `/v1` front end for Halogen and DeepRiver with on-demand loading, one heavy engine at a time, a per-model request queue, idle TTL and SSE keep-alives. |
| **MCP server** | Streamable HTTP endpoint at `http://127.0.0.1:8743/mcp` exposing NPU tools, GPU lease tools and RiverFlash / Riverfield tools to agents. |
| **Exclusive GPU lease** | Riverfield / RiverFlash requests the GPU from the gateway; owned LLM engines are drained, unloaded and kept blocked for the duration of the lease, then reloaded on the next LLM request. |
| **Riverfield / RiverFlash** | Starts or stops the owned Freefield stack, discovers workflows, submits render jobs under the GPU lease, searches and inspects media, assembles sequences without a GPU, and opens the studio, console, ComfyUI or MCP URLs. |
| **DeepSeek Harness (DSH)** | Starts and stops the DSH web interface on `3080`, captures the generated URL and token, opens it in the browser, and updates the checkout (`git pull --ff-only` then `pnpm install`). |
| **Safety guards** | RAM / GTT headroom checks, KFD GPU process inspection, ownership verification, reserved-port detection, and clear confirmation prompts for destructive or long-running actions. |

### Catalog notes

- **New Loom variant** `deepseek-v41-flash-loom` (DeepSeek-V4.1-Flash-1214 VQ13-VQ12): 25 pinned files (16 program/tokenizer files from `peonist-ai/textiles@3d2d8d0` and 9 Hugging Face weights at revision `f0558538`), Loom 0.3.0, Halogen **0.24.2+**. Raw weights occupy 294.15 GiB on disk (two 94.4 GiB Engram tables stay disk-backed); upstream documents about 107.98 GB resident with MTP inside the stock 110 GB pool, converted to 100.56 GiB by the launcher. The pinned `model.json` declares the `chat` preset at 65,536 tokens; the catalog applies `loomPresetOverride` for a **1,048,576-token** context, 2,048 prefill capacity, 8,192 max output, 4 lanes, prefix cache 2 and draft depth 5 in a derived `model.json` (deterministic `...-preset-ctx1048576-…` directory under `presets/`, relative symlinks to the other entries, receipts excluded). All 25 source files and their `.verified.json` receipts stay untouched; the derived package is materialized only at launch after guards pass. The 1M budgets are 1.60 GiB KV arena + 1.36 GiB working/host storage, derived from `storage.loom`/`prepare.loom` and stub-package probes; total estimate is 103.52 GiB before the 4 GiB RAM guard. No real 1M inference was measured; upstream documents the 65,536 source preset and local speed/quality are not qualified.
- **Updated NemoChonk Loom variants** (`nemochonk-loom-4slot`, `nemochonk-loom-1slot`): pinned to the abliterated Hugging Face revision `b46a5dc6` and to the compatible `textiles` program from **open pull request #63** (commit `15cab78a`, not yet merged in `main`), 72 files, Loom 0.3.0, Halogen **0.24.2+**. Real weights total 61.01 GiB including 3.11 GiB Pixtral vision (18 text weights 57.90 GiB); upstream README size claims are inconsistent. Both presets share one directory; the 1-slot preset is kept for explicit compatibility/testing only because native Loom mode on 0.24.2+ requires at least 2 slots and refuses 1-slot chat requests with HTTP 400.
- **Asset provenance**: the patched `model.json` for NemoChonk is shipped in `assets/halogen-assets/nemochonk-loom-b46a5dc6-model.json` and matches the catalog size/SHA-256. The launcher downloads bundle files only through an explicit confirmed action (`halogen download` or the GUI button); a variant becomes runnable only when all `bundleFiles` are present in the model directory with matching `.verified.json` receipts. The 7 historical non-bundle variants have no pinned `bundleFiles` and report download as unsupported.
- **SelfSynth Loom variant now bundled** (`selfsynth-halogen-loom`): SelfSynth-V4 + W4-N16K16 v2 + merged DSpark MTP, pinned to Hugging Face revision `a5dd142ff2147f9f6be6c46712a6d1ba30030b89` (9 `parameter/*.safetensors`, 308,841,999,048 bytes / 287.63 GiB on disk, including two ~94.4 GiB disk-backed Engram tables; the previous `mtp.safetensors` is no longer referenced) and to 16 program/tokenizer/model files from `peonist-ai/textiles` commit `d24fd8735f5f7b64f29ab73728f6b1b3b77d05c2` on the **unmerged branch `feat/deepseek-v41-flash-selfsynth-w4n16k16`**. At verification time the upstream HF README still pointed to `textiles/main`, whose DeepSeek-V4.1-Flash package remains the incompatible VQ13-VQ12 program. The bundle has 25 pinned files, Loom 0.3.0, Halogen **0.26.0+** (upstream tested on stock 0.26.0), 4 Loom lanes, and the source `model.json` declares the `chat` preset at 65,536 tokens. The catalog applies `loomPresetOverride` (**1,048,576** context, 2,048 prefill capacity, 8,192 max output, 4 lanes, prefix cache 2, draft depth 5) in a derived `model.json` plus relative symlinks under `presets/`; the derived package is materialized only at launch after guards pass, without modifying the 25 pinned files or their `.verified.json` receipts. Upstream documents ~106.08 GB resident weights (98.83 GB MoE + 3.95 GB dense + 0.75 GB IO + 2.55 GB DSpark MTP) inside the default 110 GB pool. The launcher converts the resident figure to 98.80 GiB (106,083,958,456 bytes in its 7 resident weight files) and budgets the 1,048,576-token layout at 1.60 GiB KV arena + 0.14 GiB working/host storage, i.e. 100.54 GiB estimated total; on a 128 GiB host with ~109.6 GiB available the 4 GiB RAM guard no longer blocks launch. The 1M budgets come from `storage.loom`/`prepare.loom` and stub-package probes; no real 1M inference or local speed/quality is measured by this repository, and the entry depends on an unmerged upstream branch until it is merged or republished. **NPU**: official `docs/NPU.md` at tag `v0.27.0` lists the same 19 NPU models already covered by the local 30-preset catalog (no new official NPU model was added).
- **Gufo provider (v0.46.0)**: the official `gufo-org/gufo` release `v0.46.0` (commit `bfb658d4…`) is pinned in `catalog/gufo-variants.json` with 22 official model presets and exact Hugging Face file lists (size + SHA-256 + revision). The MiniCPM-o 5.5 Uncensored Q4_K_M preset is a separate omni preset: it downloads the language GGUF plus `audio/`, `tts/`, `token2wav-gguf/`, `vision/` and the projector, and requires `llama-omni-server` (llama.cpp-omni commit `de250a94…`) because Gufo 0.46.0 does not support `qwen35moe` natively. The omni server auto-detects the component files from the model directory. The Gufo image is pulled explicitly with `gufo update --yes`; the active container and weights are never stopped or modified by an image update.
- Local speed and quality of the new/updated community packages are not newly measured by this repository.

## Architecture

```text
                     ┌──────────────────────────────────────────────┐
   Desktop / CLI ───▶│ brlauncher_core                              │
   (brlauncher_gui,  │ config · catalog · guards · ownership ·      │
    brlauncher)      │ reserved ports · state files                 │
                     └───┬──────────────────┬───────────────────┬───┘
                         │                  │                   │
              ┌──────────▼───────┐  ┌───────▼────────┐  ┌───────▼─────────────────┐
              │ Halogen Flash    │  │ DeepRiver      │  │ Riverfield / RiverFlash │
              │ podman · :8741   │  │ start.sh :8092 │  │ Freefield stack · :3100 │
              └──────────┬───────┘  └───────┬────────┘  └───────────┬─────────────┘
                         │                  │                       │ GPU lease
                         ▼                  ▼                       ▼
              ┌──────────────────────────────────────────────────────────────┐
              │ Gateway daemon (brlauncher_gateway.py)                        │
              │   :8740  OpenAI-compatible /v1 · /health · GPU lease          │
              │   :8742  on-demand NPU proxy (brlauncher_npu.py)              │
              │   :8743  MCP server, Streamable HTTP (brlauncher_mcp.py)      │
              └──────────────────────────────────────────────────────────────┘

              DSH Harness · node :3080 — independent web service, no GPU lease
              (brlauncher_harness.py)
```

- `brlauncher_core.py` owns configuration, catalogs, guards, ownership records
  and the lifecycle of Halogen, DeepRiver and the helper commands.
- `brlauncher_gufo.py` owns the Gufo provider: catalog, downloads, launch,
  status, image update and DSH models.
- `brlauncher_gui.py` is a GTK 4 / libadwaita client. Operations run in worker
  threads and the window refreshes live state every 8 seconds.
- `brlauncher_gateway.py` is the resident daemon shared by all engines. It
  serialises access to the GPU, loads the requested model on demand and enforces
  the exclusive GPU lease.
- `brlauncher_npu.py`, `brlauncher_mcp.py`, `brlauncher_riverflash.py` and
  `brlauncher_harness.py` plug into the same core and state directory; no
  lifecycle logic is duplicated.

## Ports

| Port | Service | Scope |
| --- | --- | --- |
| `8740` | LLM gateway: `/v1`, `/health`, `/lease`, `/riverfield/admission` | Launcher daemon |
| `8742` | NPU pool proxy: `/v1` | Launcher daemon |
| `8743` | MCP server: `/mcp` | Launcher daemon |
| `8741` | Halogen Flash API | Launcher-owned Podman container |
| `8092` | DeepRiver Flash API | Launcher-owned server process |
| `8744` | Gufo API | Launcher-owned Podman container |
| `8745` | Gufo omni API (MiniCPM) | Launcher-owned local process or container |
| `3080` | DeepSeek Harness web interface | DSH (launcher-owned or detected external instance) |
| `3100`, `8000`, `8790`, `3000` | Riverfield studio, backend, console, MCP (reference setup) | Freefield stack; ports are read from its `.env` / `ports.env` |

Ports `8731` (Workspace Halogen) and `8091` (Workspace DeepRiver) are reserved
for BlackRiver Workspace and are never used by the launcher.

## Requirements

- **Linux** with **Python 3.10+** (tested with Python 3.14) and `git`.
- **GTK 4** and **libadwaita 1** through PyGObject (`python3-gi`) for the
  desktop window. The CLI works without a display.
- **Podman 5** for the Halogen Flash container and the NPU worker container.
- **Node.js 24+** and **pnpm** for DeepSeek Harness, including its update
  action. When launched from the desktop, the launcher resolves `node` and
  `pnpm` from its `PATH` or from `~/.bashrc` (nvm installations included).
- An **AMD Strix Halo (`gfx1151`)** host with ROCm for real inference, plus the
  sibling checkouts and model weights those engines require. No weights,
  container images or binaries are bundled with this repository or downloaded
  by the launcher without an explicit action.

Default locations expected by the default configuration:

| Sibling project | Default path | Used for |
| --- | --- | --- |
| DeepRiver Flash Server | `~/BlackRiver-DeepRiver-Flash-Server` | DeepRiver profiles, `start.sh` / `stop.sh` |
| BlackRiver Halogen models | `~/BlackRiver-Halogen/models` | Halogen Flash model volume (read-only mount) |
| Gufo models | `~/BlackRiver-Halogen/models/gufo` | Gufo model volume (read-only mount) |
| Riverfield / Freefield | `~/freefield` | Riverfield stack and MCP endpoint |
| DeepSeek Harness | `~/deepseek-harness` | DSH web interface and update |

All of these paths can be changed in `config/launcher.json`. The MiniCPM omni
preset additionally requires `llama-omni-server` (llama.cpp-omni) built from
commit `de250a94…`; it is not bundled and is not downloaded implicitly.

## Quick start

No build step and no packaging installation are required: the launcher runs
straight from its checkout.

```bash
git clone https://github.com/BlackRiver-AI/blackriver-launcher.git ~/BlackRiver-Launcher
cd ~/BlackRiver-Launcher

./brlauncher status      # host resources, engines, guards and active GPU processes
./brlauncher list        # Halogen variants and DeepRiver profiles
./brlauncher gui         # GTK 4 window
```

`config/launcher.json` is optional: defaults come from
`brlauncher_core.default_config()`, and the GUI writes the file on first change.
`config/deepriver.launcher.env` ships a dedicated DeepRiver profile whose
absolute paths target the `~/BlackRiver-Launcher` and
`~/BlackRiver-DeepRiver-Flash-Server` layout; adjust it if your checkouts live
elsewhere.

Optional desktop entry:

```bash
mkdir -p ~/.local/share/applications ~/.local/share/icons/hicolor/scalable/apps
sed "s|/home/zardoz/BlackRiver-Launcher|$HOME/BlackRiver-Launcher|g" \
  packaging/blackriver-launcher.desktop \
  > ~/.local/share/applications/blackriver-launcher.desktop
cp assets/blackriver-launcher.svg \
  ~/.local/share/icons/hicolor/scalable/apps/ai.blackriver.Launcher.svg
```

## Interface

The desktop window is a GTK 4 / libadwaita application
(`ai.blackriver.Launcher`) whose interface is currently in French:

| Tab | Contents |
| --- | --- |
| **Halogen Flash** | Variant list, launch options (context, slots, KV8, vision, prefill capacity/cap), resource estimate, start / stop, logs, runtime image update buttons (check / pull with confirmation) and an explicit confirmed weight download button with progress and cancel. SelfSynth uses the same explicit pinned download path; Loom variants display the preset prefill capacity and max output. |
| **DeepRiver Flash** | Profile list, availability, start / stop and logs. |
| **Modèles NPU** | NPU model catalog, local readiness, checked models, per-task choices, keep-warm settings and explicit downloads. |
| **Riverfield** | Owned stack state, studio / console links, keep-warm TTL, render job status and workflow inventory. |
| **Harness DSH** | DSH state and URL, start / stop / open buttons, update action and output log. |
| **Gateway / NPU** | Gateway daemon state (LLM, NPU, MCP, GPU lease), model inventory and lease controls. |

Destructive or long-running actions (stopping an engine, updating DSH, pulling a
new Halogen runtime image, downloading missing Halogen weights) ask for
confirmation first and show their progress or output in the page. A Halogen
image update never stops or restarts the active container and never modifies
model weights. Halogen weight downloads are explicit, resumable, verified by
size and SHA-256 before atomic publication, and refuse to overwrite conflicts.

## Command line

```text
./brlauncher gui                      open the GTK 4 window
./brlauncher status                   host resources, engines, guards and GPU processes
./brlauncher guard                    check start blockers
./brlauncher list                     list Halogen variants, DeepRiver profiles and Gufo presets
./brlauncher dsh-models               print the generated DSH provider block (JSON)

./brlauncher halogen   {list,status,start,stop,logs,check-update,update,download}
./brlauncher deepriver {list,status,start,stop,logs}
./brlauncher gufo      {list,status,start,stop,logs,download,check-update,update,omni-start,omni-stop,omni-logs}

./brlauncher gateway   {serve,start,stop,status,models,lease}
./brlauncher npu       {models,status,configure,download}
./brlauncher riverfield {status,start,stop,configure,open,workflows,render,job,media-search,media-inspect,assemble}
./brlauncher riverflash …             alias of riverfield
```

Common examples:

```bash
./brlauncher status --json
./brlauncher halogen start <variant> --dry-run        # plan, estimate and blockers only
./brlauncher halogen start <variant> --context 1m --kv8 --yes
./brlauncher halogen check-update                     # read-only tag comparison
./brlauncher halogen update --dry-run                 # show target image and whether a pull is needed
./brlauncher halogen update --yes                     # explicit confirmed podman pull of the runtime image
./brlauncher halogen download <variant> --dry-run     # show missing files, sources and conflicts (no network)
./brlauncher halogen download <variant> --yes         # explicit confirmed download with resume and SHA-256 check
./brlauncher deepriver start flash --yes
./brlauncher gufo list                                # official Gufo presets + MiniCPM omni
./brlauncher gufo download deepseek41 --dry-run       # show missing files, sources and conflicts
./brlauncher gufo start deepseek41 --yes              # explicit confirmed Gufo container start
./brlauncher gufo omni-start --yes                    # MiniCPM omni preset (requires llama-omni-server)
./brlauncher gateway start                            # resident daemon in the background
./brlauncher gateway status --json
./brlauncher gateway lease status
./brlauncher npu models
./brlauncher npu download <model> --yes               # explicit weight download
./brlauncher riverfield status --apps
./brlauncher riverfield start
./brlauncher riverflash render --workflow-id <id> --prompt "…" --wait
./brlauncher riverflash job <job_id> --json
./brlauncher riverfield stop --yes
```

Operations that stop or replace something require confirmation, or `--yes` in
non-interactive use. Most inspection commands accept `--json`.

## Configuration and state

`config/launcher.json` is deep-merged over the built-in defaults. Its sections:

| Section | Controls |
| --- | --- |
| `halogen` | Container name, API port (`8741`), context profile, KV slots, KV8, vision, prefill cap, prompt cache directory, stop timeout. |
| `deepriver` | Server checkout, dedicated config file, host, port (`8092`), stop timeout. |
| `gufo` | Container name, API port (`8744`), image repo/tag (`0.46.0`), model directory, context/sessions, cache, vision/speculative, omni binary/image/port (`8745`). |
| `guards` | Required RAM and GTT headroom (GiB) before starting a heavy engine. |
| `gateway` | Bind host, gateway port (`8740`), MCP port (`8743`), idle TTL, queue and lease timeouts, autostart, default providers. |
| `npu` | Enable flag, worker container name, proxy port (`8742`), model directory, image, checked models, keep-warm list and TTL. |
| `riverflash` | Freefield directory, MCP URL, default workflow, timeouts, keep-warm and stop-after-render. |
| `harness` | DSH checkout directory, port (`3080`), start and stop timeouts. |

Runtime files live under `state/` and are git-ignored: PID and URL files,
gateway and harness logs, RiverFlash job records, and the isolated DeepRiver
`run/`, `logs/` and `cache/` directories. Halogen runtime updates record the
selected `imageVersion` in `state/halogen-runtime.json` and append pull/update
events to `state/halogen-update.log`. Gufo runtime updates record the selected
`imageVersion` in `state/gufo-runtime.json` and append pull/update events to
`state/gufo-update.log`; the owned Gufo container and omni process are recorded
in `state/gufo.json` and `state/gufo-omni.json`.

Environment variables:

| Variable | Effect |
| --- | --- |
| `BRLAUNCHER_HOME` | Relocates the launcher root (where `config/`, `catalog/` and `state/` are read). |
| `BRLAUNCHER_HALOGEN_MODEL_DIR` | Overrides the Halogen model directory. |
| `BRLAUNCHER_GUI_SMOKE_MS` | Starts the GUI in non-unique smoke mode for the given duration, prints `GUI_SMOKE_OK …` and exits. |
| `BRLAUNCHER_GUI_NON_UNIQUE` | Allows a second GUI instance (for tests). |
| `BRLAUNCHER_LOG_STDERR` | Also sends gateway daemon logs to stderr (in addition to `state/gateway.log`). |

## Safety and ownership model

- **Ownership before action.** A process or container is considered owned only
  when its recorded identity matches: containers must carry the launcher
  labels, name and ID; processes must match both PID and kernel start time, and
  their command line is verified before a stop.
- **No hijacking.** An existing engine on a managed port — a DSH instance, a
  Riverfield stack, a container or a GPU process — is reported and left alone.
  Stopping an external instance requires explicit consent.
- **Gufo ownership.** The Gufo container and the omni process are owned only
  when their recorded identity matches; unowned containers or processes are
  never stopped.
- **One heavy engine at a time.** Before starting Halogen or DeepRiver, the
  launcher checks free RAM and GTT against the configured headroom, inspects
  KFD GPU processes and refuses unsafe coexistence.
- **Exclusive GPU lease.** Riverfield and RiverFlash acquire the lease through
  the gateway (`/riverfield/admission`). Owned LLM engines are drained and
  unloaded; the lease is held while the stack needs the GPU and released on
  stop, after which the next LLM request reloads the model on demand.
- **No implicit downloads.** NPU weights are only fetched through
  `npu download` or the corresponding confirmed GUI action. Halogen weights are
  only fetched through `halogen download` or the confirmed GUI button, with
  `--dry-run` available and resume/SHA-256 verification; non-launchable or
  non-bundle variants expose no download plan. The launcher never downloads LLM
  weights, container images or binaries on its own. Halogen runtime updates
  check tags read-only; a `podman pull` runs only after GUI confirmation or
  `--yes`, never stops/restarts the active container and never touches the
  weights directory.
- **DSH updates stay explicit.** The update action stops DSH first (with
  confirmation), runs `git pull --ff-only` then `pnpm install`, and leaves DSH
  stopped. User data in `~/.dsh` is outside the checkout and preserved.

## Repository layout

```text
brlauncher                  CLI entry point (argparse)
brlauncher_core.py          configuration, catalog, guards, ownership, engine lifecycle
brlauncher_gufo.py          Gufo provider: catalog, downloads, launch, status, update, DSH
brlauncher_gui.py           GTK 4 / libadwaita interface
brlauncher_gateway.py       resident daemon: OpenAI-compatible gateway, GPU lease
brlauncher_npu.py           on-demand NPU pool and proxy
brlauncher_mcp.py           MCP server (Streamable HTTP)
brlauncher_riverflash.py    Riverfield / RiverFlash integration
brlauncher_harness.py       DeepSeek Harness lifecycle and update
catalog/
  halogen-variants.json     Halogen Flash variant catalog (33 variants)
  gufo-variants.json        Gufo v0.46.0 official presets + MiniCPM omni preset
  npu-models.json           NPU model presets
config/
  deepriver.launcher.env    dedicated DeepRiver profile (isolated state and port)
assets/
  blackriver-launcher.svg   application icon
  badges/                   local README badges (no external image service)
  halogen-assets/           pinned patched model.json asset for NemoChonk Loom
packaging/
  blackriver-launcher.desktop
tests/
  test_brlauncher.py        unit suite; no GPU or heavy engine required
```

## Testing

```bash
python3 -m unittest discover -s tests -p 'test_*.py'
```

The unit suite covers the core, CLI, gateway, NPU, MCP, RiverFlash and Gufo
logic with fakes and mocks; it does not start containers or inference engines.
At the time of writing it contains 97 tests and completes in about 13 seconds.
The GUI smoke test reports `gufo_rows=23` alongside the existing Halogen and
DeepRiver counts.

GUI smoke test (requires a display; constructs every page, runs one refresh
cycle, prints `GUI_SMOKE_OK …` and exits):

```bash
BRLAUNCHER_GUI_SMOKE_MS=12000 python3 brlauncher_gui.py
```

Real engine operation additionally depends on the sibling checkouts, model
weights, container images and GPU drivers being present locally.

## Related projects

- [BlackRiver-AI/DeepRiver-Flash-Server](https://github.com/BlackRiver-AI/DeepRiver-Flash-Server) — local DeepSeek V4.1 Flash inference server for AMD Strix Halo.
- [BlackRiver-AI/RiverFlash](https://github.com/BlackRiver-AI/RiverFlash) — native C++20/HIP multimedia inference engine for `gfx1151`.
- [deepseek-ai/deepseek-harness](https://github.com/deepseek-ai/deepseek-harness) — DeepSeek Harness (DSH), the web harness managed by the Harness tab.
- [ai-joe-git/riverfield](https://github.com/ai-joe-git/riverfield) — Riverfield / Freefield stack used for RiverFlash rendering and media tooling.

## License

[MIT](LICENSE) © 2026 BlackRiver.
