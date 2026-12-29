# colab-L4-model-serve

![Release](https://img.shields.io/badge/Release-v1.0.0-brightgreen) ![License](https://img.shields.io/badge/License-MIT-blue) ![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![Runtime](https://img.shields.io/badge/Runtime-Colab_L4_24GB-green) ![API](https://img.shields.io/badge/API-OpenAI_Compatible-orange)

Reusable **Google Colab L4 `llama.cpp` (`llama-server`)** OpenAI-compatible model server toolkit tuned for coding agents (**OpenCode**, **LangGraph**, **Open WebUI**) and built-in **web chat UI**.

## Quick Start

### Option A — Use Directly in Google Colab (Recommended)
1. Download a **Colab-ready standalone notebook** from the [Releases](https://github.com/natblog/colab-L4-model-serve/releases) page (or open from `notebooks/colab/`):
   - **`colab_llama_serve.ipynb`** — Full 14-cell step-by-step workflow (setup, CUDA `llama.cpp` install, HF browser, server, verification, Cloudflare tunnel, and both UIs).
   - **`colab_llama_serve_ui.ipynb`** — Compact UI-only notebook (**2 self-contained UI cells**: Native Colab Forms & interactive `ipywidgets`; auto-installs `llama.cpp` on first run).
2. Upload to [Google Colab](https://colab.research.google.com/) and select **Runtime → Change runtime type → L4 GPU**.
3. Pick a preset (default: `gemma4-12b-fast`) and click **Run all**.
4. Open the printed **Chat UI** URL (root URL, no `/v1`) for browser chat, or point OpenAI-compatible clients at **Base URL (`/v1`)** with your generated `sk-mycolabai-...` API key.

### Option B — Clone Locally / Use Modular Notebooks
```bash
git clone https://github.com/natblog/colab-L4-model-serve.git
cd colab-L4-model-serve
pip install -r requirements.txt
```

## Four Notebook Versions (Built from One Source of Truth)

All four notebooks share the exact same presets, defaults, and control panels — generated from `colab_serve/` via `python scripts/build_notebooks.py`:

| Version | File | Best For | How Code Is Loaded |
| :--- | :--- | :--- | :--- |
| **Full Standalone (Colab Release)** | [notebooks/colab/colab_llama_serve.ipynb](notebooks/colab/colab_llama_serve.ipynb) | Drag-and-drop upload directly to Google Colab / Drive (no repo needed, 14 cells) | Bundles `colab_serve/` (collapsed via `cellView: "form"` in Colab) |
| **UI-Only Standalone (Colab Release)** | [notebooks/colab/colab_llama_serve_ui.ipynb](notebooks/colab/colab_llama_serve_ui.ipynb) | Direct Colab import: just **2 UI code cells** (+ 1 header); auto-installs `llama.cpp` | Each UI cell bundles `colab_serve/` behind a one-time load guard |
| **Full Modular (thin)** | [notebooks/modular/colab_llama_serve_modular.ipynb](notebooks/modular/colab_llama_serve_modular.ipynb) | GitHub previews, local VS Code / Jupyter & clean git diffs (14 cells) | Imports `colab_serve` (local clone or `REPO_URL`) |
| **UI-Only Modular (thin)** | [notebooks/modular/colab_llama_serve_ui_modular.ipynb](notebooks/modular/colab_llama_serve_ui_modular.ipynb) | GitHub / VS Code / repo users: just **2 UI code cells** (+ 1 header) | Imports `colab_serve` (local clone or `REPO_URL`) |

> **Open in Google Colab (replace `natblog` with your GitHub username/org):**
> - Full Standalone: `https://colab.research.google.com/github/natblog/colab-L4-model-serve/blob/main/notebooks/colab/colab_llama_serve.ipynb`
> - UI-Only Standalone: `https://colab.research.google.com/github/natblog/colab-L4-model-serve/blob/main/notebooks/colab/colab_llama_serve_ui.ipynb`
> - Full Modular: `https://colab.research.google.com/github/natblog/colab-L4-model-serve/blob/main/notebooks/modular/colab_llama_serve_modular.ipynb`
> - UI-Only Modular: `https://colab.research.google.com/github/natblog/colab-L4-model-serve/blob/main/notebooks/modular/colab_llama_serve_ui_modular.ipynb`

## Coding-Agent Presets & Verified Live L4 Benchmarks

All 3 model families run **128k full-stack** (quant + speculative drafter + `mmproj` on GPU) on **NVIDIA L4 (23,034 MiB VRAM)**.

| Preset / Shortname | Config | Context / KV | VRAM Used / Total | Free VRAM | Speed | Draft Accept | Capabilities / Reasoning |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: | :--- |
| **`gemma4-12b-fast`** *(Default)* | `UD-Q4_K_XL` + `mtp` (`n=4`, no `mmproj`, `--cache-reuse 256`) | **`128k` / `q8_0`** | ~9.7 GiB est. | ~13 GiB | **79.4 tok/s** *(b13792, 6.0s startup)* | **60/80** | `tools, parallel_tools` \| `yes (no effort levels)` |
| **`gemma4-12b`** *(Fastest multimodal)* | `UD-Q4_K_XL` + `mtp` (`n=4`) + `mmproj-BF16` | **`128k` / `q8_0`** | **9,870 / 23,034 MiB** | **12,694 MiB** | **64.49 tok/s** (TTFT 150.4 ms) | **56.4%** | `vision, video, audio, tools, parallel_tools` \| `yes (no effort levels)` |
| **`muse-1.5-30b`** *(Best Smart & Fast)* | `UD-Q4_K_XL` + `dflash` (`n=15`) + `mmproj-Q4_K_M` | **`128k` / `q4_0`** | **19,390 / 23,034 MiB** | **3,174 MiB** | **53.09 tok/s** (TTFT 383.4 ms) | **29.7%** | `vision, video, tools, parallel_tools` \| `yes (effort: low, medium, high, xhigh)` |
| **`qwen3.8-27b`** | `UD-Q4_K_XL` + `MTP` (`n=4`) + `mmproj-F16` | **`128k` / `q4_0`** | **22,088 / 23,034 MiB** | **476 MiB** *(tight)* | **30.91 tok/s** (TTFT 507.4 ms) | **47.7%** | `vision, video, tools, parallel_tools` \| `yes (effort: low, medium, xhigh)` |

> **Recommended "Smart & Fast" preset:** **`muse-1.5-30b`** at `128k q4_0` (full stack) — **53.09 tok/s**, **3.17 GiB free VRAM**, `vision` + `video` + `tools` + `low/medium/high/xhigh` reasoning effort.

## Key Defaults & Controls
- **Cloudflare Tunnel**: `ENABLE_CLOUDFLARE = True` by default everywhere (Cell 1 + both UIs); automatically opens a protected Quick Tunnel when launching/switching a model.
- **Chat UI & OpenAI URL**: Status, the Model Card, Client Snippets, and the UI v2 banner/Tab 4 show both the root **Chat UI** URL (no `/v1`) and the OpenAI-compatible `/v1` endpoint.
- **API Key**: Auto-generated `sk-mycolabai-` + `secrets.token_urlsafe(32)` (43 URL-safe chars).
- **Port**: `8099` (avoids Colab's internal `8080`).
- **Context Size Dropdown**: `8k`, `16k`, `32k`, `64k`, `128k`, `256k` (default `131072 (128k)`).
- **Google Drive**: OFF by default (`USE_GDRIVE=False`, `MODEL_SOURCE="hf_to_colab"`, `USE_DRIVE_LLAMA_CACHE=False`, `UPLOAD_LLAMA_TO_DRIVE=False`).
- **UI v1 (`Colab Forms`) — 17 Actions**: `start_model`, `start_model_and_tunnel`, `status` *(model card only)*, `full_status`, `verify`, `benchmark`, `switch_to_new_model`, `preview_config`, `list_hf`, `list_drive`, `start_tunnel`, `stop_tunnel`, `stop_llama`, `stop_llama_tunnel`, `print_clients`, `tail_logs`, `init_only`.
- **UI v2 (`ipywidgets`) — 12 Buttons**: `Status`, `Full Status`, `Verify`, `Benchmark`, `Switch Model`, `Preview Config`, `Start Tunnel`, `Stop Tunnel`, `Client Connect`, `Stop Llama`, `Stop All`, `Logs`.

## Testing Your Live Endpoint

Run the pure-stdlib verifier CLI from your local machine against the printed tunnel URL:

```bash
python clients/test_client.py \
  --base-url "https://<TUNNEL_URL>/v1" \
  --api-key "sk-mycolabai-..." \
  --test-tools \
  --test-vision \
  --test-reasoning
```

Ready-to-use client examples are included in [`clients/`](clients/):
- [`clients/opencode_config_example.json`](clients/opencode_config_example.json) — OpenCode provider config for all 4 presets
- [`clients/langgraph_example.py`](clients/langgraph_example.py) — Minimal LangGraph + `ChatOpenAI` tool-calling agent

## Project Layout
```text
colab-L4-model-serve/
├── .github/workflows/
│   ├── ci.yml                              # Notebook sync & syntax/hygiene CI
│   └── release.yml                         # CD: publishes Colab-ready .ipynb assets on v* tags
├── .gitattributes                          # LF endings & linguist-generated notebook markers
├── .gitignore                              # Ignores caches, .env, .gguf weights, local tests & .agents
├── .env.example                            # Placeholder env vars for external clients
├── LICENSE                                 # MIT License
├── pyproject.toml                          # Package metadata (colab-L4-model-serve v1.0.0)
├── requirements.txt                        # Core Python dependencies
├── colab_serve/
│   ├── __init__.py                         # Public API exports & __version__
│   ├── config.py                           # Presets, ServerConfig, VRAM & capability helpers
│   ├── assets.py                           # HF repo browser, Drive discovery & downloads
│   ├── installer.py                        # L4 CUDA llama.cpp installer & Drive binary cache
│   ├── tunnel.py                           # Cloudflare Quick & Named Tunnel manager
│   ├── server.py                           # Command builder, process manager & verification suite
│   └── ui.py                               # Interactive ipywidgets Control Panel
├── clients/
│   ├── test_client.py                      # Pure-stdlib OpenAI endpoint verifier CLI
│   ├── langgraph_example.py                # LangGraph tool-calling agent example
│   └── opencode_config_example.json        # OpenCode configuration template
├── notebooks/
│   ├── colab/                              # Standalone 1-file Colab-ready (published in Releases)
│   │   ├── colab_llama_serve.ipynb
│   │   └── colab_llama_serve_ui.ipynb
│   └── modular/                            # Thin notebooks importing colab_serve/
│       ├── colab_llama_serve_modular.ipynb
│       └── colab_llama_serve_ui_modular.ipynb
└── scripts/
    └── build_notebooks.py                  # Regenerates all four notebooks from colab_serve/
```

## Development & Publishing Releases

```bash
# Rebuild all four notebooks after editing colab_serve/ or scripts/build_notebooks.py
python scripts/build_notebooks.py

# Publish a new GitHub Release (attaches ONLY notebooks/colab/*.ipynb + auto Release Notes)
git tag v1.0.0
git push origin v1.0.0
```

## License
Released under the [MIT License](LICENSE).
