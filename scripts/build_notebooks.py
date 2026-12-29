#!/usr/bin/env python3
"""Generate all four polished colab-L4-model-serve notebooks inside notebooks/ from colab_serve/.

Outputs:
  1. notebooks/colab/colab_llama_serve.ipynb            (Full, Standalone single-file drag-and-drop for Colab, 14 cells)
  2. notebooks/colab/colab_llama_serve_ui.ipynb         (UI-Only, Standalone single-file for Colab import, 3 cells = 1 MD + 2 UI)
  3. notebooks/modular/colab_llama_serve_modular.ipynb  (Full, Modular thin notebook for GitHub, VS Code & Colab, 14 cells)
  4. notebooks/modular/colab_llama_serve_ui_modular.ipynb (UI-Only, Modular thin notebook for GitHub, 3 cells = 1 MD + 2 UI)

Usage:
    python scripts/build_notebooks.py
"""
from __future__ import annotations

import json
import pathlib
import re
import textwrap

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
PKG_DIR = REPO_ROOT / "colab_serve"
CORE_MODULES = ("config.py", "assets.py", "installer.py", "tunnel.py", "server.py")
STANDALONE_OUT = REPO_ROOT / "notebooks" / "colab" / "colab_llama_serve.ipynb"
UI_STANDALONE_OUT = REPO_ROOT / "notebooks" / "colab" / "colab_llama_serve_ui.ipynb"
MODULAR_OUT = REPO_ROOT / "notebooks" / "modular" / "colab_llama_serve_modular.ipynb"
UI_MODULAR_OUT = REPO_ROOT / "notebooks" / "modular" / "colab_llama_serve_ui_modular.ipynb"


def _lines(text: str) -> list[str]:
    return text.rstrip("\n").splitlines(keepends=True)


def _md_cell(cell_id: str, text: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": _lines(text),
    }


def _code_cell(cell_id: str, text: str, form_view: bool = True) -> dict:
    meta = {"cellView": "form"} if form_view else {}
    return {
        "cell_type": "code",
        "id": cell_id,
        "metadata": meta,
        "execution_count": None,
        "outputs": [],
        "source": _lines(text),
    }


def _strip_modular_imports(ui_src: str) -> str:
    return re.sub(
        r"# MODULAR_IMPORTS_START.*?# MODULAR_IMPORTS_END\s*",
        "",
        ui_src,
        flags=re.DOTALL,
    ).strip()


def _strip_future_import(src: str) -> str:
    return re.sub(r"^from __future__ import annotations\s*\n+", "", src, count=1, flags=re.MULTILINE)


def _strip_module_docstring(src: str) -> str:
    return re.sub(r'^\s*"""[^\n]*"""\s*\n+', "", src, count=1)


def _bundle_core_modules() -> str:
    """Bundle config, assets, installer, tunnel & server into a single standalone Python source string."""
    plain_imports: set[str] = set()
    from_imports: dict[str, set[str]] = {}
    body_parts: list[str] = []

    for mod_name in CORE_MODULES:
        raw = (PKG_DIR / mod_name).read_text(encoding="utf-8")
        cleaned = _strip_modular_imports(_strip_future_import(_strip_module_docstring(raw)))
        mod_body_lines: list[str] = []
        in_header_imports = True
        for line in cleaned.splitlines():
            stripped = line.strip()
            if in_header_imports:
                if not stripped:
                    continue
                if re.match(r"^import\s+[A-Za-z0-9_.,\s]+$", stripped):
                    for item in stripped[len("import "):].split(","):
                        plain_imports.add(item.strip())
                    continue
                m_from = re.match(r"^from\s+([A-Za-z0-9_.]+)\s+import\s+([A-Za-z0-9_,\s]+)$", stripped)
                if m_from:
                    mod, names = m_from.group(1), m_from.group(2)
                    from_imports.setdefault(mod, set()).update(n.strip() for n in names.split(",") if n.strip())
                    continue
                in_header_imports = False
            mod_body_lines.append(line)
        body_parts.append("\n".join(mod_body_lines).strip())

    # Ensure core stdlib imports used by notebook cells are always present
    plain_imports.update({"dataclasses", "json", "os"})

    header_lines = ["from __future__ import annotations", ""]
    header_lines.extend(f"import {name}" for name in sorted(plain_imports))
    for mod in sorted(from_imports):
        names = ", ".join(sorted(from_imports[mod]))
        header_lines.append(f"from {mod} import {names}")

    return "\n".join(header_lines) + "\n\n\n" + "\n\n\n".join(body_parts)


def _hero_markdown(variant: str) -> str:
    if variant == "standalone":
        badge = "![Version](https://img.shields.io/badge/Version-Standalone_1--File-blue)"
        subtitle = "Single-file, drag-and-drop **Google Colab L4** notebook — zero external repo required."
        quick_start = "**Quick Start:** 1. Select preset in **Cell 1** → 2. **Runtime → Run all** (or run cells 1–5) → 3. Open **Cell 7** for Cloudflare URL or use **Cell 8 / 9** Control Panels."
        note = "This is the **Standalone** version (core library & UI embedded, collapsed via Colab Form View)."
        overview_table = """| Step | Section | Purpose |
| :--- | :--- | :--- |
| **1–2** | ⚙️ Setup & Configuration | All-in-one settings, GPU check, load runtime library |
| **3–4** | 📦 Install & Prepare Model | Install CUDA `llama.cpp`, inspect HF repo & download/copy model |
| **5–6** | 🚀 Launch & Verify Server | Start `llama-server` on port `8099`, run concise verification suite |
| **7–9** | 🎛️ Tunnel & Control Panels | Cloudflare tunnel, Native Colab Forms UI, Interactive `ipywidgets` UI |"""
    elif variant == "ui_standalone":
        badge = "![Version](https://img.shields.io/badge/Version-UI_Only_Colab_1--File-teal)"
        subtitle = "Single-file **UI-only** Google Colab L4 notebook for direct Colab import — **2 self-contained UI cells** (run whichever UI style you prefer; auto-installs `llama.cpp` on first run and shares the active server)."
        quick_start = '**Quick Start:** Run **Cell 1 (UI Style 1: Colab Forms)** *or* **Cell 2 (UI Style 2: `ipywidgets`)** — no separate setup cell needed! Switching between cells keeps your running server & tunnel alive.'
        note = "This is the **UI-Only Standalone** version (2 code cells, zero external repo required; collapsed via Colab Form View)."
        overview_table = """| Cell | UI Style | Purpose |
| :--- | :--- | :--- |
| **Cell 1** | 🎛️ UI Style 1 — Native Colab Forms | Auto-setup + dropdown/checkbox form panel (17 actions & model card) |
| **Cell 2** | 🕹️ UI Style 2 — Interactive `ipywidgets` | Auto-setup + live tabbed dashboard, 1-click presets, HF browser & tunnel buttons |"""
    elif variant == "ui_modular":
        badge = "![Version](https://img.shields.io/badge/Version-UI_Only_GitHub_Thin-purple)"
        subtitle = "Thin, GitHub- & VS Code-friendly **UI-only** notebook that imports [`colab_serve/`](../../colab_serve) — **2 UI cells** (run whichever UI style you prefer)."
        quick_start = '**Quick Start:** Run **Cell 1 (UI Style 1: Colab Forms)** *or* **Cell 2 (UI Style 2: `ipywidgets`)** — auto-installs dependencies & `llama.cpp` on first run and shares the active server.'
        note = "This is the **UI-Only Modular** version (2 code cells, compact for **GitHub previews & clean git diffs**)."
        overview_table = """| Cell | UI Style | Purpose |
| :--- | :--- | :--- |
| **Cell 1** | 🎛️ UI Style 1 — Native Colab Forms | Auto-setup + dropdown/checkbox form panel (17 actions & model card) |
| **Cell 2** | 🕹️ UI Style 2 — Interactive `ipywidgets` | Auto-setup + live tabbed dashboard, 1-click presets, HF browser & tunnel buttons |"""
    else:
        badge = "![Version](https://img.shields.io/badge/Version-Modular_Thin-purple)"
        subtitle = "Thin, GitHub- & VS Code-friendly notebook that imports the reusable [`colab_serve/`](../../colab_serve) Python package."
        quick_start = "**Quick Start:** 1. Select preset in **Cell 1** → 2. **Runtime → Run all** (or run cells 1–5) → 3. Open **Cell 7** for Cloudflare URL or use **Cell 8 / 9** Control Panels."
        note = "This is the **Modular** version (~250 lines). Best for **GitHub previews, local VS Code/Jupyter, and clean git diffs**."
        overview_table = """| Step | Section | Purpose |
| :--- | :--- | :--- |
| **1–2** | ⚙️ Setup & Configuration | All-in-one settings, GPU check, load runtime library |
| **3–4** | 📦 Install & Prepare Model | Install CUDA `llama.cpp`, inspect HF repo & download/copy model |
| **5–6** | 🚀 Launch & Verify Server | Start `llama-server` on port `8099`, run concise verification suite |
| **7–9** | 🎛️ Tunnel & Control Panels | Cloudflare tunnel, Native Colab Forms UI, Interactive `ipywidgets` UI |"""

    return f"""# Colab L4 `llama.cpp` OpenAI-Compatible Model Server

![Runtime](https://img.shields.io/badge/Runtime-Colab_L4_24GB-green) ![API](https://img.shields.io/badge/API-OpenAI_Compatible-orange) {badge}

{subtitle}

> {quick_start}  
> {note}

<details>
<summary><b>📊 Verified Live L4 (24 GB VRAM) Presets & Benchmarks (click to expand)</b></summary>

| Preset / Shortname | HF Repo | Default 4-bit Quant | `mmproj` | Speculative Drafter | Context / KV | Verified Live L4 VRAM / Speed |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`gemma4-12b-fast`** *(Default)* | `unsloth/gemma-4-12b-it-GGUF` | `gemma-4-12b-it-UD-Q4_K_XL.gguf` | *(disabled)* | `mtp-gemma-4-12b-it.gguf` (`draft-mtp`, n=4) | `128k` / `q8_0` | ~9.7 GiB est., keeps `--cache-reuse 256` active |
| **`gemma4-12b`** | `unsloth/gemma-4-12b-it-GGUF` | `gemma-4-12b-it-UD-Q4_K_XL.gguf` | `mmproj-BF16.gguf` | `mtp-gemma-4-12b-it.gguf` (`draft-mtp`, n=4) | `128k` / `q8_0` | **9,870 MiB** (12,694 free) · **64.49 tok/s** (56.4% accept) |
| **`muse-1.5-30b`** *(Smart & Fast)* | `unsloth/Muse-Glimmer-1.5-30B-GGUF` | `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` | `mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`draft-dflash`, n=15) | `128k` / `q4_0` | **19,390 MiB** (3,174 free) · **53.09 tok/s** (29.7% accept) |
| **`qwen3.8-27b`** | `unsloth/Qwen3.8-27B-GGUF` | `Qwen3.8-27B-UD-Q4_K_XL.gguf` | `mmproj-F16.gguf` | `MTP/mtp-Qwen3.8-27B-Q4_0.gguf` (`draft-mtp`, n=4) | `128k` / `q4_0` | **22,088 MiB** (476 free, tight) · **30.91 tok/s** (47.7% accept) |

</details>

{overview_table}"""


CELL_1_SETTINGS = """# @title 1. Global Settings & Environment Setup (Google Drive OFF by Default)
import os
import shutil
import subprocess
import sys

# @markdown ### Model & Preset
MODEL_PRESET = "gemma4-12b-fast"  # @param ["gemma4-12b-fast", "gemma4-12b", "muse-1.5-30b", "qwen3.8-27b", "custom"]
CUSTOM_HF_REPO = ""  # @param {type:"string"}
MODEL_FILE_OVERRIDE = ""  # @param {type:"string"}
APPLY_PRESET_DEFAULTS = True  # @param {type:"boolean"}
SKIP_PROMPT = True  # @param {type:"boolean"}

# @markdown ---
# @markdown ### Companion Files (Vision mmproj & Speculative Decoding)
ENABLE_MMPROJ = False  # @param {type:"boolean"}
MMPROJ_FILE_OVERRIDE = ""  # @param {type:"string"}
MMPROJ_OFFLOAD_GPU = True  # @param {type:"boolean"}
ENABLE_SPECULATIVE = True  # @param {type:"boolean"}
SPECULATIVE_FILE_OVERRIDE = ""  # @param {type:"string"}
SPECULATIVE_TYPE = "auto"  # @param ["auto", "none", "draft-mtp", "draft-dflash", "draft-dspark", "draft"]
SPEC_DRAFT_N_MAX = 0  # @param {type:"integer"}

# @markdown ---
# @markdown ### Context Window, KV Cache & Server Tuning
CTX_SIZE = "131072 (128k)"  # @param ["8192 (8k)", "16384 (16k)", "32768 (32k)", "65536 (64k)", "131072 (128k)", "262144 (256k)"]
KV_CACHE_TYPE = "q8_0"  # @param ["f16", "q8_0", "q4_0"]
FLASH_ATTN = "on"  # @param ["on", "off", "auto"]
GPU_LAYERS = 999  # @param {type:"integer"}
PARALLEL_SLOTS = 1  # @param {type:"integer"}
CACHE_REUSE = 256  # @param {type:"integer"}
REASONING_EFFORT = "default"  # @param ["default", "minimal", "low", "medium", "high", "xhigh", "max"]
ENABLE_JINJA = True  # @param {type:"boolean"}
BATCH_SIZE = 2048  # @param {type:"integer"}
UBATCH_SIZE = 512  # @param {type:"integer"}
EXTRA_ARGS = ""  # @param {type:"string"}

# @markdown ---
# @markdown ### Storage & Google Drive (All OFF by Default)
MODEL_SOURCE = "hf_to_colab"  # @param ["hf_to_colab", "drive_copy_to_colab", "drive_direct", "hf_to_drive_then_colab"]
USE_GDRIVE = False  # @param {type:"boolean"}
DRIVE_ROOT = "/content/drive/MyDrive/AI-models/huggingface"  # @param {type:"string"}
LOCAL_ROOT = "/content/models"  # @param {type:"string"}

# @markdown ---
# @markdown ### llama.cpp Build Cache in Google Drive
USE_DRIVE_LLAMA_CACHE = False  # @param {type:"boolean"}
UPLOAD_LLAMA_TO_DRIVE = False  # @param {type:"boolean"}
DRIVE_BIN_DIR = "/content/drive/MyDrive/AI-models/_llama_cpp_bin"  # @param {type:"string"}
FORCE_REBUILD_LLAMA = False  # @param {type:"boolean"}

# @markdown ---
# @markdown ### Network, Security & Cloudflare Tunnel
SERVER_PORT = 8099  # @param {type:"integer"}
API_KEY = ""  # @param {type:"string"}
ENABLE_CLOUDFLARE = True  # @param {type:"boolean"}
CF_TUNNEL_TOKEN = ""  # @param {type:"string"}


def _run(cmd):
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return res.returncode, res.stdout.strip(), res.stderr.strip()


print("=== GPU / Driver ===")
_, out, err = _run("nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv")
print(out or err)
_, smi_head, _ = _run("nvidia-smi | head -n 4")
print(smi_head)

print("\\n=== CUDA Toolkit / OS / glibc ===")
_, nvcc_out, _ = _run("nvcc --version 2>/dev/null | tail -n 2 || echo 'nvcc not installed'")
print("nvcc:", nvcc_out)
_, os_out, _ = _run("lsb_release -ds 2>/dev/null || grep PRETTY_NAME /etc/os-release")
print("OS:", os_out)
_, ldd_out, _ = _run("ldd --version | head -n 1")
print("glibc:", ldd_out)

print("\\n=== Disk (/content) ===")
usage = shutil.disk_usage("/content")
print(f"Total: {usage.total/1024**3:.1f} GiB | Free: {usage.free/1024**3:.1f} GiB")

print("\\n=== Python Dependencies ===")
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q", "-U",
    "huggingface_hub", "requests", "ipywidgets"
])
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
print("Ready: huggingface_hub (Xet high-perf), requests, ipywidgets")

_needs_drive = (
    USE_GDRIVE
    or MODEL_SOURCE in ("drive_copy_to_colab", "drive_direct", "hf_to_drive_then_colab")
    or USE_DRIVE_LLAMA_CACHE
    or UPLOAD_LLAMA_TO_DRIVE
)
print("\\n=== Google Drive ===")
if _needs_drive:
    if not os.path.isdir("/content/drive/MyDrive"):
        from google.colab import drive
        print("Mounting Google Drive (click Allow in popup if prompted)...")
        drive.mount("/content/drive")
    else:
        print("Google Drive already mounted at /content/drive/MyDrive")
    print(f"DRIVE_ROOT exists: {os.path.isdir(DRIVE_ROOT)} ({DRIVE_ROOT})")
    print(f"DRIVE_BIN_DIR exists: {os.path.isdir(DRIVE_BIN_DIR)} ({DRIVE_BIN_DIR})")
else:
    print("Google Drive disabled (all Drive toggles are OFF; using local SSD / hf_to_colab).")"""

CELL_2_MODULAR = """# @title 2. Load colab_serve Runtime Module
import json
import os
import subprocess
import sys

# @markdown ### Source for `colab_serve` (leave `REPO_URL` empty when running inside a local clone)
REPO_URL = "https://github.com/natblog/colab-L4-model-serve.git"  # @param {type:"string"}
LOCAL_REPO_DIR = "/content/colab-L4-model-serve"  # @param {type:"string"}

for _cand in (os.getcwd(), os.path.dirname(os.getcwd()), LOCAL_REPO_DIR):
    if _cand and os.path.isdir(os.path.join(_cand, "colab_serve")) and _cand not in sys.path:
        sys.path.insert(0, _cand)

try:
    import colab_serve  # noqa: F401
except ImportError:
    if REPO_URL.strip():
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", f"git+{REPO_URL.strip()}"])
    else:
        raise RuntimeError(
            "Could not import colab_serve. Clone the repo locally, set REPO_URL above, "
            "or use the standalone single-file notebook (notebooks/colab/colab_llama_serve.ipynb)."
        )

from colab_serve import *  # noqa: F401, F403
from colab_serve.ui import launch_ui  # noqa: F401

print("colab_serve runtime library loaded.")"""

CELL_3_INSTALL = """# @title 3. Install / Verify llama.cpp for Colab L4 (Drive Cache & Upload Controlled from Cell 1)
llama_info = ensure_llama_cpp(
    use_drive_cache=USE_DRIVE_LLAMA_CACHE,
    upload_to_drive=UPLOAD_LLAMA_TO_DRIVE,
    drive_bin_dir=DRIVE_BIN_DIR,
    force_rebuild=FORCE_REBUILD_LLAMA,
)
print("\\n=== llama.cpp Compatibility Summary ===")
print("Method :", llama_info.get("install_method"))
print("Version:", llama_info.get("version"))
print("CUDA OK:", llama_info.get("has_cuda"))
print("Bin Dir:", llama_info.get("bin_dir"))
print("Flags  :", json.dumps(llama_info.get("flags", {}), indent=2))"""

CELL_4_PREPARE = """# @title 4. Inspect HF Repo & Prepare Model Assets (Download / Copy Only — Next Cell Starts Server)
_repo_id = CUSTOM_HF_REPO.strip() or (
    MODEL_PRESETS[MODEL_PRESET]["repo_id"] if MODEL_PRESET in MODEL_PRESETS else DEFAULT_MODEL_REPO
)

active_cfg = ServerConfig(
    repo_id=_repo_id,
    model_file=MODEL_FILE_OVERRIDE.strip(),
    model_source=MODEL_SOURCE,
    drive_root=DRIVE_ROOT,
    local_root=LOCAL_ROOT,
    use_gdrive=USE_GDRIVE,
    skip_prompt=SKIP_PROMPT,
    mmproj_file=MMPROJ_FILE_OVERRIDE.strip(),
    mmproj_offload_gpu=MMPROJ_OFFLOAD_GPU,
    speculative_file=SPECULATIVE_FILE_OVERRIDE.strip(),
    speculative_type=SPECULATIVE_TYPE,
    spec_draft_n_max=SPEC_DRAFT_N_MAX,
    port=SERVER_PORT,
    api_key=API_KEY.strip(),
    ctx_size=parse_ctx_size(CTX_SIZE),
    gpu_layers=GPU_LAYERS,
    flash_attn=FLASH_ATTN,
    kv_cache_k=KV_CACHE_TYPE,
    kv_cache_v=KV_CACHE_TYPE,
    parallel=PARALLEL_SLOTS,
    reasoning_effort=REASONING_EFFORT,
    enable_jinja=ENABLE_JINJA,
    batch_size=BATCH_SIZE,
    ubatch_size=UBATCH_SIZE,
    extra_args=EXTRA_ARGS,
    use_drive_llama_cache=USE_DRIVE_LLAMA_CACHE,
    upload_llama_to_drive=UPLOAD_LLAMA_TO_DRIVE,
    drive_bin_dir=DRIVE_BIN_DIR,
    enable_cloudflare=ENABLE_CLOUDFLARE,
    cf_tunnel_token=CF_TUNNEL_TOKEN,
)

if APPLY_PRESET_DEFAULTS and MODEL_PRESET in MODEL_PRESETS:
    active_cfg = apply_model_preset(
        active_cfg,
        MODEL_PRESET,
        enable_mmproj=ENABLE_MMPROJ,
        enable_speculative=ENABLE_SPECULATIVE,
    )
    if MODEL_FILE_OVERRIDE.strip():
        active_cfg.model_file = MODEL_FILE_OVERRIDE.strip()
    if MMPROJ_FILE_OVERRIDE.strip():
        active_cfg.mmproj_file = MMPROJ_FILE_OVERRIDE.strip()
    if SPECULATIVE_FILE_OVERRIDE.strip():
        active_cfg.speculative_file = SPECULATIVE_FILE_OVERRIDE.strip()
    if SPECULATIVE_TYPE != "auto":
        active_cfg.speculative_type = SPECULATIVE_TYPE
    if SPEC_DRAFT_N_MAX > 0:
        active_cfg.spec_draft_n_max = SPEC_DRAFT_N_MAX
    active_cfg.ctx_size = parse_ctx_size(CTX_SIZE)
    active_cfg.kv_cache_k = KV_CACHE_TYPE
    active_cfg.kv_cache_v = KV_CACHE_TYPE
    active_cfg.mmproj_offload_gpu = MMPROJ_OFFLOAD_GPU
    if REASONING_EFFORT != "default":
        active_cfg.reasoning_effort = REASONING_EFFORT
else:
    if not ENABLE_MMPROJ:
        active_cfg.mmproj_file = ""
    if not ENABLE_SPECULATIVE:
        active_cfg.speculative_file = ""
        active_cfg.speculative_type = "none"

# 1. Inspect HF repository recursively
hf_listing = inspect_hf_repo(active_cfg.repo_id)
print_hf_repo_listing(hf_listing, show_all_quants=True)

# 2. Optional interactive prompt (instant if SKIP_PROMPT=True)
active_cfg = select_config_interactive(active_cfg, hf_listing=hf_listing)

# 3. Estimate L4 VRAM budget BEFORE starting
_m_gib = _find_entry_size_gib(hf_listing, active_cfg.model_file or (hf_listing["default_quant"]["path"] if hf_listing["default_quant"] else ""))
_mm_gib = _find_entry_size_gib(hf_listing, active_cfg.mmproj_file)
_sp_gib = _find_entry_size_gib(hf_listing, active_cfg.speculative_file)
vram_est = estimate_total_vram_fit(
    main_gib=_m_gib,
    mmproj_gib=_mm_gib,
    spec_gib=_sp_gib,
    ctx_size=active_cfg.ctx_size,
    kv_type=active_cfg.kv_cache_k,
    mmproj_offload_gpu=active_cfg.mmproj_offload_gpu,
)
print(f"\\n=== Estimated L4 VRAM Budget ({active_cfg.ctx_size} ctx, {active_cfg.kv_cache_k}) ===")
print(json.dumps(vram_est, indent=2))

# 4. Prepare/download/copy assets only (server starts in Cell 5)
resolved_assets = resolve_model_files(active_cfg, hf_listing=hf_listing)
print("\\n=== Prepared Assets (Ready for Cell 5) ===")
for k, v in resolved_assets.items():
    print(f"  {k}: {v or '(disabled)'}")"""

CELL_5_START = """# @title 5. Start llama-server (Port 8099, API Key Protected)
kill_stray_llama_servers()

server = LlamaServerManager(llama_info)
if "tunnel" not in globals() or not isinstance(tunnel, CloudflareTunnelManager):
    tunnel = CloudflareTunnelManager()

launch_info = server.start(active_cfg, resolved=resolved_assets)
if active_cfg.enable_cloudflare and not tunnel.is_running:
    tunnel.start(port=server.config.port, token=active_cfg.cf_tunnel_token)
print()
server.print_connection_card(public_url=tunnel.public_url)"""

CELL_6_VERIFY = """# @title 6. Verification Suite (Auth, /props Caps, Chat, Optional Stream, Tools, Vision & Reasoning)
import json
import time
import requests

# @markdown ### Verification Target & Options
USE_PUBLIC_CF = False  # @param {type:"boolean"}
TEST_STREAMING = True  # @param {type:"boolean"}

base = server.local_base_url
target_label = "Local"
if USE_PUBLIC_CF and "tunnel" in globals() and tunnel.is_running and tunnel.public_url.startswith("https://"):
    _cf_url = tunnel.public_url.rstrip("/")
    _cf_ok = False
    for _ in range(3):
        try:
            if requests.get(f"{_cf_url}/health", timeout=5).status_code == 200:
                _cf_ok = True
                break
        except Exception:
            time.sleep(2)
    if _cf_ok:
        base = _cf_url
        target_label = "Public Cloudflare"
    else:
        print(f"[WARN] Public CF URL not reachable from Colab container DNS yet — testing local {server.local_base_url} instead (use the one-line CLI on your local PC to test CF).")

v1 = f"{base}/v1"
hdrs = {"Authorization": f"Bearer {server.config.api_key}", "Content-Type": "application/json"}
alias = server.config.alias

print(f"=== Testing {target_label} Server: {base} (alias={alias}) ===")

# 0. Inspect /props concise capabilities
props = server.get_props()
caps = summarize_model_caps(props)
_caps_txt, _reason_txt = format_model_caps(caps)
print(f"[0] Capabilities: {_caps_txt} | Reasoning: {_reason_txt}")

# 1. /health
r_h = requests.get(f"{base}/health", timeout=10)
print(f"[1] GET /health -> HTTP {r_h.status_code}")
assert r_h.status_code == 200

# 2. Unauthorized /v1/models must return 401
r_unauth = requests.get(f"{v1}/models", timeout=10)
print(f"[2] GET /v1/models (no key) -> HTTP {r_unauth.status_code}")
assert r_unauth.status_code == 401

# 3. Authorized /v1/models
r_m = requests.get(f"{v1}/models", headers=hdrs, timeout=10)
print(f"[3] GET /v1/models (with key) -> HTTP {r_m.status_code} | {[m['id'] for m in r_m.json().get('data', [])]}")
assert r_m.status_code == 200

# 4. Non-streaming chat (concise 1-line summary)
r_c = requests.post(f"{v1}/chat/completions", headers=hdrs, json={
    "model": alias, "messages": [{"role": "user", "content": "Reply with exactly: COLAB_LOCAL_OK"}],
    "max_tokens": 512, "temperature": 0.0, "stream": False,
}, timeout=120)
assert r_c.status_code == 200
c_data = r_c.json()
c_msg = c_data["choices"][0]["message"]
reply_txt = (c_msg.get("content") or c_msg.get("reasoning_content") or "").strip()
t_info = c_data.get("timings") or {}
gen_tps = float(t_info.get("predicted_per_second") or 0.0)
prompt_tps = float(t_info.get("prompt_per_second") or 0.0)
dn, da = t_info.get("draft_n"), t_info.get("draft_n_accepted")
draft_part = f", draft {da}/{dn}" if (dn and da is not None) else ""
print(f"[4] Chat (non-stream) -> HTTP {r_c.status_code} | {repr(reply_txt[:80])} | {gen_tps:.1f} tok/s (prompt {prompt_tps:.1f} tok/s{draft_part})")

# 5. Optional streaming SSE chat (concise 1-line summary)
if TEST_STREAMING:
    content_chunks, reasoning_chunks, saw_done = [], [], False
    with requests.post(f"{v1}/chat/completions", headers=hdrs, json={
        "model": alias, "messages": [{"role": "user", "content": "Count from 1 to 5 separated by spaces."}],
        "max_tokens": 512, "temperature": 0.0, "stream": True,
    }, stream=True, timeout=120) as sr:
        assert sr.status_code == 200
        for line in sr.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data: "):
                continue
            p = line[6:]
            if p == "[DONE]":
                saw_done = True
                break
            delta = json.loads(p)["choices"][0].get("delta", {})
            if delta.get("content"):
                content_chunks.append(delta["content"])
            if delta.get("reasoning_content"):
                reasoning_chunks.append(delta["reasoning_content"])
    assert saw_done and (content_chunks or reasoning_chunks)
    print(f"[5] Stream SSE -> OK (content={len(content_chunks)}, reasoning={len(reasoning_chunks)} chunks) | {repr(''.join(content_chunks)[:80])}")
else:
    print("[5] Stream SSE -> skipped (TEST_STREAMING=False)")

# 6. Tool calling
if caps.get("tools"):
    r_t = requests.post(f"{v1}/chat/completions", headers=hdrs, json={
        "model": alias,
        "messages": [{"role": "user", "content": "What is the weather in Tokyo right now? Use the get_weather tool."}],
        "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
        "tool_choice": "auto", "max_tokens": 512, "temperature": 0.0,
    }, timeout=120)
    assert r_t.status_code == 200
    t_calls = r_t.json()["choices"][0]["message"].get("tool_calls") or []
    assert t_calls
    fn = t_calls[0].get("function") or {}
    print(f"[6] Tools     : SUPPORTED & OK ({fn.get('name')}({fn.get('arguments')}))")
else:
    print("[6] Tools     : NOT SUPPORTED by model (/props)")

# 7. Vision test
if caps.get("vision"):
    png_b64 = make_test_png_base64(64, 64, (230, 30, 30))
    r_v = requests.post(f"{v1}/chat/completions", headers=hdrs, json={
        "model": alias,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "What solid color is this image? Reply with just the color name."},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
        ]}],
        "max_tokens": 512, "temperature": 0.0,
    }, timeout=120)
    assert r_v.status_code == 200
    v_msg = r_v.json()["choices"][0]["message"]
    v_reply = (v_msg.get("content") or "").strip()
    ok_red = "red" in (v_reply + " " + (v_msg.get("reasoning_content") or "")).lower()
    print(f"[7] Vision    : SUPPORTED & {'OK' if ok_red else 'FAILED'} (reply={repr(v_reply[:60])}, detected_red={ok_red})")
else:
    print("[7] Vision    : NOT SUPPORTED (mmproj disabled or vision=False)")

# 8. Reasoning / Effort test
levels = caps.get("reasoning_effort_levels") or []
if caps.get("reasoning_effort") and levels:
    pick = ["low", "high"] if ("low" in levels and "high" in levels) else (levels if len(levels) <= 2 else [levels[0], levels[-1]])
    print(f"[8] Reasoning : SUPPORTED (effort levels: {levels})")
    for eff in pick:
        r_e = requests.post(f"{v1}/chat/completions", headers=hdrs, json={
            "model": alias, "messages": [{"role": "user", "content": "What is 19 * 23? Show briefly."}],
            "max_tokens": 512, "temperature": 0.0, "reasoning_effort": eff,
        }, timeout=120)
        assert r_e.status_code == 200
        ej = r_e.json()
        toks = ej.get("usage", {}).get("completion_tokens")
        txt = (ej["choices"][0]["message"].get("content") or "").strip()
        print(f"    effort={eff:<6} -> OK ({toks} tok) | {repr(txt[:60])}")
elif caps.get("has_reasoning"):
    print("[8] Reasoning : SUPPORTED (thinking model, no selectable effort levels)")
else:
    print("[8] Reasoning : NOT SUPPORTED")"""

CELL_7_TUNNEL = """# @title 7. Public Cloudflare Tunnel (Port 8099, Protected by sk-mycolabai-... API Key)
# @markdown ### Tunnel Options
ENABLE_TUNNEL_NOW = True  # @param {type:"boolean"}
TUNNEL_TOKEN_OVERRIDE = ""  # @param {type:"string"}

if ENABLE_TUNNEL_NOW:
    if not server.is_running:
        raise RuntimeError("Start llama-server (Cell 5) before opening the Cloudflare tunnel!")
    tok = TUNNEL_TOKEN_OVERRIDE.strip() or CF_TUNNEL_TOKEN
    if tunnel.is_running and not TUNNEL_TOKEN_OVERRIDE.strip():
        public_url = tunnel.public_url
        print(f"Cloudflare tunnel already running: {public_url}")
    else:
        public_url = tunnel.start(port=server.config.port, token=tok)
    print()
    server.print_connection_card(public_url=public_url)
else:
    print("ENABLE_TUNNEL_NOW=False — server stays local at:", server.local_base_url + "/v1")"""

CELL_8_UI_V1 = """# @title 8. UI Version 1 — Native Colab Forms Control Panel (17 Actions & Model Card)
import dataclasses

# @markdown ### Action & Preset
ACTION = "status"  # @param ["start_model", "start_model_and_tunnel", "status", "full_status", "verify", "benchmark", "switch_to_new_model", "preview_config", "list_hf", "list_drive", "start_tunnel", "stop_tunnel", "stop_llama", "stop_llama_tunnel", "print_clients", "tail_logs", "init_only"]
APPLY_PRESET = "gemma4-12b-fast"  # @param ["gemma4-12b-fast", "gemma4-12b", "muse-1.5-30b", "qwen3.8-27b", "custom"]
CUSTOM_HF_REPO = ""  # @param {type:"string"}
MODEL_FILE_OVERRIDE = ""  # @param {type:"string"}
MODEL_SOURCE = "hf_to_colab"  # @param ["hf_to_colab", "drive_copy_to_colab", "drive_direct", "hf_to_drive_then_colab"]
SKIP_PROMPT = True  # @param {type:"boolean"}

# @markdown ---
# @markdown ### Companions (mmproj & Speculative Drafter)
ENABLE_MMPROJ = False  # @param {type:"boolean"}
MMPROJ_FILE = ""  # @param {type:"string"}
MMPROJ_OFFLOAD_GPU = True  # @param {type:"boolean"}
ENABLE_SPECULATIVE = True  # @param {type:"boolean"}
SPECULATIVE_TYPE = "auto"  # @param ["auto", "none", "draft-mtp", "draft-dflash", "draft-dspark", "draft"]
SPECULATIVE_FILE = ""  # @param {type:"string"}
SPEC_DRAFT_N_MAX = 0  # @param {type:"integer"}

# @markdown ---
# @markdown ### Context & Tuning
CTX_SIZE = "131072 (128k)"  # @param ["8192 (8k)", "16384 (16k)", "32768 (32k)", "65536 (64k)", "131072 (128k)", "262144 (256k)"]
KV_CACHE_TYPE = "q8_0"  # @param ["f16", "q8_0", "q4_0"]
FLASH_ATTN = "on"  # @param ["on", "off", "auto"]
GPU_LAYERS = 999  # @param {type:"integer"}
PARALLEL_SLOTS = 1  # @param {type:"integer"}
CACHE_REUSE = 256  # @param {type:"integer"}
REASONING_EFFORT = "default"  # @param ["default", "minimal", "low", "medium", "high", "xhigh", "max"]
ENABLE_JINJA = True  # @param {type:"boolean"}
ALIAS_OVERRIDE = ""  # @param {type:"string"}
SERVER_PORT = 8099  # @param {type:"integer"}
EXTRA_ARGS = ""  # @param {type:"string"}

# @markdown ---
# @markdown ### Google Drive (All OFF by Default)
USE_GDRIVE = False  # @param {type:"boolean"}
DRIVE_ROOT = "/content/drive/MyDrive/AI-models/huggingface"  # @param {type:"string"}

# @markdown ---
# @markdown ### Optional llama.cpp Binary Cache in Google Drive (OFF by Default)
USE_DRIVE_LLAMA_CACHE = False  # @param {type:"boolean"}
UPLOAD_LLAMA_TO_DRIVE = False  # @param {type:"boolean"}
DRIVE_BIN_DIR = "/content/drive/MyDrive/AI-models/_llama_cpp_bin"  # @param {type:"string"}
FORCE_REBUILD_LLAMA = False  # @param {type:"boolean"}

# @markdown ---
# @markdown ### Tunnel & Auth
ENABLE_CLOUDFLARE = True  # @param {type:"boolean"}
CF_TUNNEL_TOKEN = ""  # @param {type:"string"}
CUSTOM_API_KEY = ""  # @param {type:"string"}

_u_repo = CUSTOM_HF_REPO.strip() or (MODEL_PRESETS[APPLY_PRESET]["repo_id"] if APPLY_PRESET in MODEL_PRESETS else DEFAULT_MODEL_REPO)
_u_cfg = ServerConfig(
    repo_id=_u_repo, model_file=MODEL_FILE_OVERRIDE.strip(), model_source=MODEL_SOURCE,
    drive_root=DRIVE_ROOT.strip() or DEFAULT_DRIVE_ROOT, use_gdrive=USE_GDRIVE, skip_prompt=SKIP_PROMPT,
    mmproj_file=(MMPROJ_FILE.strip() if ENABLE_MMPROJ else ""), mmproj_offload_gpu=MMPROJ_OFFLOAD_GPU,
    speculative_file=(SPECULATIVE_FILE.strip() if ENABLE_SPECULATIVE else ""),
    speculative_type=SPECULATIVE_TYPE, spec_draft_n_max=SPEC_DRAFT_N_MAX,
    alias=ALIAS_OVERRIDE.strip(), port=SERVER_PORT,
    api_key=CUSTOM_API_KEY.strip() or (server.config.api_key if server.config else generate_api_key()),
    ctx_size=parse_ctx_size(CTX_SIZE), gpu_layers=GPU_LAYERS, flash_attn=FLASH_ATTN,
    kv_cache_k=KV_CACHE_TYPE, kv_cache_v=KV_CACHE_TYPE, parallel=PARALLEL_SLOTS,
    cache_reuse=CACHE_REUSE, reasoning_effort=REASONING_EFFORT, enable_jinja=ENABLE_JINJA,
    extra_args=EXTRA_ARGS, use_drive_llama_cache=USE_DRIVE_LLAMA_CACHE,
    upload_llama_to_drive=UPLOAD_LLAMA_TO_DRIVE, drive_bin_dir=DRIVE_BIN_DIR.strip() or DEFAULT_DRIVE_BIN_DIR,
    enable_cloudflare=ENABLE_CLOUDFLARE, cf_tunnel_token=CF_TUNNEL_TOKEN.strip(),
)
if APPLY_PRESET in MODEL_PRESETS:
    _u_cfg = apply_model_preset(_u_cfg, APPLY_PRESET, enable_mmproj=ENABLE_MMPROJ, enable_speculative=ENABLE_SPECULATIVE)
    if ALIAS_OVERRIDE.strip():
        _u_cfg.alias = ALIAS_OVERRIDE.strip()
    if MODEL_FILE_OVERRIDE.strip():
        _u_cfg.model_file = MODEL_FILE_OVERRIDE.strip()
    if MMPROJ_FILE.strip() and ENABLE_MMPROJ:
        _u_cfg.mmproj_file = MMPROJ_FILE.strip()
    if SPECULATIVE_FILE.strip() and ENABLE_SPECULATIVE:
        _u_cfg.speculative_file = SPECULATIVE_FILE.strip()
    _u_cfg.ctx_size = parse_ctx_size(CTX_SIZE)
    _u_cfg.kv_cache_k = _u_cfg.kv_cache_v = KV_CACHE_TYPE
    _u_cfg.mmproj_offload_gpu = MMPROJ_OFFLOAD_GPU
    _u_cfg.cache_reuse = CACHE_REUSE
    if REASONING_EFFORT != "default":
        _u_cfg.reasoning_effort = REASONING_EFFORT

if ACTION == "init_only":
    _li = globals().get("llama_info", {})
    print(f"Runtime ready! llama.cpp: {_li.get('version', 'ready')} ({_li.get('install_method', 'initialized')})")
    print("Run UI Style 2 (ipywidgets) or choose an ACTION above.")
elif ACTION == "status":
    server.print_connection_card(public_url=tunnel.public_url)
elif ACTION == "full_status":
    server.status(public_url=tunnel.public_url)
    print()
    server.print_connection_card(public_url=tunnel.public_url)
elif ACTION == "verify":
    verify_server(server, tunnel, use_public_cf=False, test_streaming=True)
elif ACTION == "benchmark":
    server.benchmark(max_tokens=128, runs=2)
elif ACTION in ("start_model", "switch_to_new_model"):
    if (_u_cfg.use_gdrive or _u_cfg.model_source != "hf_to_colab") and not os.path.isdir("/content/drive/MyDrive"):
        from google.colab import drive
        drive.mount("/content/drive")
    _u_cfg = select_config_interactive(_u_cfg)
    server.swap_model(_u_cfg) if server.is_running else server.start(_u_cfg)
    if _u_cfg.enable_cloudflare and not tunnel.is_running:
        tunnel.start(port=server.config.port, token=_u_cfg.cf_tunnel_token)
    print()
    server.print_connection_card(public_url=tunnel.public_url)
elif ACTION == "start_model_and_tunnel":
    if (_u_cfg.use_gdrive or _u_cfg.model_source != "hf_to_colab") and not os.path.isdir("/content/drive/MyDrive"):
        from google.colab import drive
        drive.mount("/content/drive")
    _u_cfg = select_config_interactive(_u_cfg)
    server.swap_model(_u_cfg) if server.is_running else server.start(_u_cfg)
    url = tunnel.start(port=server.config.port, token=_u_cfg.cf_tunnel_token)
    print()
    server.print_connection_card(public_url=url)
elif ACTION == "preview_config":
    print(json.dumps(dataclasses.asdict(_u_cfg), indent=2))
elif ACTION == "list_hf":
    print_hf_repo_listing(inspect_hf_repo(_u_repo), show_all_quants=True)
elif ACTION == "list_drive":
    dm = list_drive_models(_u_cfg.drive_root)
    print(f"Found {len(dm)} repos in Google Drive:")
    for item in dm:
        print(f"  - {item['repo_id']} ({item['dir']})")
        for m in item["categories"]["main"]:
            print(f"      model : {m['size_gib']:.2f} GiB | {m['path']}")
        for cat in ("mmproj", "mtp", "dflash", "dspark", "draft"):
            for c in item["categories"][cat]:
                print(f"      {cat:<6}: {c['size_gib']:.2f} GiB | {c['path']}")
elif ACTION == "start_tunnel":
    if not server.is_running:
        raise RuntimeError("Start llama-server first.")
    url = tunnel.start(port=server.config.port, token=_u_cfg.cf_tunnel_token)
    print()
    server.print_connection_card(public_url=url)
elif ACTION == "stop_tunnel":
    tunnel.stop()
    server.print_connection_card(public_url=tunnel.public_url)
elif ACTION == "stop_llama":
    server.stop(wait_vram=True)
    server.print_connection_card(public_url=tunnel.public_url)
elif ACTION == "stop_llama_tunnel":
    server.stop(wait_vram=True)
    tunnel.stop()
    server.print_connection_card(public_url=tunnel.public_url)
elif ACTION == "print_clients":
    active_url = tunnel.public_url or server.local_base_url
    print_client_configs(active_url, server.config.api_key if server.config else _u_cfg.api_key, server.config.alias if server.config else _u_cfg.alias)
elif ACTION == "tail_logs":
    server.tail_logs(60)"""


def _standalone_bootstrap(core_src: str) -> str:
    indented_core = textwrap.indent(_strip_future_import(core_src), "    ")
    return (
        'if "_COLAB_SERVE_CORE_LOADED" not in globals():\n'
        '    print("=== First-Run Setup: Installing Dependencies & Loading Engine ===")\n'
        '    subprocess.check_call([\n'
        '        sys.executable, "-m", "pip", "install", "-q", "-U",\n'
        '        "huggingface_hub", "requests", "ipywidgets",\n'
        '    ])\n'
        '    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"\n'
        '    os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)\n'
        '    # COLAB_SERVE_CORE_START\n'
        f'{indented_core}\n'
        '    # COLAB_SERVE_CORE_END\n'
        '    _COLAB_SERVE_CORE_LOADED = True\n\n'
        '_use_drive_cache = bool(globals().get("USE_DRIVE_LLAMA_CACHE", False))\n'
        '_upload_to_drive = bool(globals().get("UPLOAD_LLAMA_TO_DRIVE", False))\n'
        '_drive_bin_dir = str(globals().get("DRIVE_BIN_DIR", DEFAULT_DRIVE_BIN_DIR)).strip() or DEFAULT_DRIVE_BIN_DIR\n'
        '_force_rebuild = bool(globals().get("FORCE_REBUILD_LLAMA", False))\n'
        'if _force_rebuild or "server" not in globals() or not isinstance(server, LlamaServerManager):\n'
        '    if _force_rebuild and "server" in globals() and isinstance(server, LlamaServerManager) and server.is_running:\n'
        '        server.stop(wait_vram=True)\n'
        '    if (_use_drive_cache or _upload_to_drive) and not os.path.isdir("/content/drive/MyDrive"):\n'
        '        from google.colab import drive\n'
        '        print("Mounting Google Drive (click Allow in popup if prompted)...")\n'
        '        drive.mount("/content/drive")\n'
        '    llama_info = ensure_llama_cpp(\n'
        '        use_drive_cache=_use_drive_cache,\n'
        '        upload_to_drive=_upload_to_drive,\n'
        '        drive_bin_dir=_drive_bin_dir,\n'
        '        force_rebuild=_force_rebuild,\n'
        '    )\n'
        '    if _force_rebuild:\n'
        '        FORCE_REBUILD_LLAMA = False\n'
        '    kill_stray_llama_servers()\n'
        '    server = LlamaServerManager(llama_info)\n'
        'if "tunnel" not in globals() or not isinstance(tunnel, CloudflareTunnelManager):\n'
        '    tunnel = CloudflareTunnelManager()\n'
    )


_MODULAR_BOOTSTRAP = """if "_COLAB_SERVE_DEPS_READY" not in globals():
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q", "-U",
        "huggingface_hub", "requests", "ipywidgets",
    ])
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
    _COLAB_SERVE_DEPS_READY = True

for _cand in (os.getcwd(), os.path.dirname(os.getcwd()), LOCAL_REPO_DIR):
    if _cand and os.path.isdir(os.path.join(_cand, "colab_serve")) and _cand not in sys.path:
        sys.path.insert(0, _cand)
try:
    import colab_serve  # noqa: F401
except ImportError:
    if REPO_URL.strip():
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", f"git+{REPO_URL.strip()}"])
    else:
        raise RuntimeError(
            "Could not import colab_serve. Clone the repo locally, set REPO_URL above, "
            "or use the standalone Colab notebook (notebooks/colab/colab_llama_serve_ui.ipynb)."
        )
from colab_serve import *  # noqa: F401, F403

_use_drive_cache = bool(globals().get("USE_DRIVE_LLAMA_CACHE", False))
_upload_to_drive = bool(globals().get("UPLOAD_LLAMA_TO_DRIVE", False))
_drive_bin_dir = str(globals().get("DRIVE_BIN_DIR", DEFAULT_DRIVE_BIN_DIR)).strip() or DEFAULT_DRIVE_BIN_DIR
_force_rebuild = bool(globals().get("FORCE_REBUILD_LLAMA", False))
if _force_rebuild or "server" not in globals() or not isinstance(server, LlamaServerManager):
    if _force_rebuild and "server" in globals() and isinstance(server, LlamaServerManager) and server.is_running:
        server.stop(wait_vram=True)
    if (_use_drive_cache or _upload_to_drive) and not os.path.isdir("/content/drive/MyDrive"):
        from google.colab import drive
        print("Mounting Google Drive (click Allow in popup if prompted)...")
        drive.mount("/content/drive")
    llama_info = ensure_llama_cpp(
        use_drive_cache=_use_drive_cache,
        upload_to_drive=_upload_to_drive,
        drive_bin_dir=_drive_bin_dir,
        force_rebuild=_force_rebuild,
    )
    if _force_rebuild:
        FORCE_REBUILD_LLAMA = False
    kill_stray_llama_servers()
    server = LlamaServerManager(llama_info)
if "tunnel" not in globals() or not isinstance(tunnel, CloudflareTunnelManager):
    tunnel = CloudflareTunnelManager()
"""

_MODULAR_SOURCE_PARAMS = """
# @markdown ---
# @markdown ### Source for `colab_serve` (leave `REPO_URL` empty when running inside a local clone)
REPO_URL = "https://github.com/natblog/colab-L4-model-serve.git"  # @param {type:"string"}
LOCAL_REPO_DIR = "/content/colab-L4-model-serve"  # @param {type:"string"}
"""

_UI2_MODULAR_SOURCE_PARAMS = """# @markdown ### Source for `colab_serve` (leave `REPO_URL` empty when running inside a local clone)
REPO_URL = "https://github.com/natblog/colab-L4-model-serve.git"  # @param {type:"string"}
LOCAL_REPO_DIR = "/content/colab-L4-model-serve"  # @param {type:"string"}
"""


def build_notebook(variant: str) -> dict:
    core_src = _bundle_core_modules().strip()
    ui_src = (PKG_DIR / "ui.py").read_text(encoding="utf-8").strip()

    if variant in ("ui_standalone", "ui_modular"):
        is_standalone = variant == "ui_standalone"
        bootstrap = _standalone_bootstrap(core_src) if is_standalone else _MODULAR_BOOTSTRAP

        ui1_header = (
            "# @title UI Style 1 — Native Colab Forms Control Panel (Auto-Setup + 17 Actions)\n"
            "from __future__ import annotations\n\n"
            "import dataclasses\n"
            "import json\n"
            "import os\n"
            "import subprocess\n"
            "import sys\n"
        )
        ui1_params_and_body = CELL_8_UI_V1.split("\nimport dataclasses\n", 1)[1]
        ui1_params, ui1_body = ui1_params_and_body.split("\n_u_repo = ", 1)
        ui1_params = ui1_params.replace('ACTION = "status"', 'ACTION = "start_model"', 1)
        ui1_extra = "" if is_standalone else _MODULAR_SOURCE_PARAMS
        cell_ui1 = f"{ui1_header}{ui1_params}{ui1_extra}\n{bootstrap}\n_u_repo = {ui1_body}"

        ui2_header = (
            "# @title UI Style 2 — Interactive ipywidgets Control Panel (Auto-Setup + Live Dashboard)\n"
            "from __future__ import annotations\n\n"
            "import os\n"
            "import subprocess\n"
            "import sys\n\n"
            f"{'' if is_standalone else _UI2_MODULAR_SOURCE_PARAMS + chr(10)}"
            f"{bootstrap}\n"
        )
        if is_standalone:
            cell_ui2 = (
                ui2_header
                + _strip_future_import(_strip_modular_imports(ui_src))
                + "\n\nui_panel = launch_ui(server, tunnel)"
            )
        else:
            cell_ui2 = (
                ui2_header
                + "from colab_serve.ui import launch_ui\n\n"
                + "ui_panel = launch_ui(server, tunnel)"
            )

        cells = [
            _md_cell("ui_hero_md", _hero_markdown(variant)),
            _code_cell("pSHKDdRV8rAy", cell_ui1, form_view=True),
            _code_cell("-8SF1VCr8rHu", cell_ui2, form_view=True),
        ]
        return {
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {
                "colab": {"provenance": [], "gpuType": "L4"},
                "kernelspec": {"name": "python3", "display_name": "Python 3"},
                "language_info": {"name": "python"},
                "accelerator": "GPU",
            },
            "cells": cells,
        }

    if variant == "standalone":
        cell_core = (
            "# COLAB_SERVE_CORE_START\n"
            "# @title 2. Core Runtime Library (Presets, Shortnames, HF Browser, L4 Installer, Server, 2x Benchmark, Caps & Tunnel)\n"
            + core_src
            + '\n\nprint("colab_serve runtime library loaded successfully.")\n'
            "# COLAB_SERVE_CORE_END"
        )
        cell_ui = (
            "# @title 9. UI Version 2 — Interactive ipywidgets Control Panel (4 Presets, Caps Badge & One-Line CLI)\n"
            + _strip_modular_imports(ui_src)
            + "\n\nui_panel = launch_ui(server, tunnel)"
        )
    elif variant == "modular":
        cell_core = CELL_2_MODULAR
        cell_ui = (
            "# @title 9. UI Version 2 — Interactive ipywidgets Control Panel\n"
            "from colab_serve.ui import launch_ui\n\n"
            "ui_panel = launch_ui(server, tunnel)"
        )
    else:
        raise ValueError(f"Unknown variant: {variant}")

    cells = [
        _md_cell("bYEU1YFau_KU", _hero_markdown(variant)),
        _md_cell("ch1_setup_md", "## ⚙️ 1. Setup & Configuration\n\nConfigure your preset, context window, Google Drive toggles (all **OFF** by default), and load the runtime library."),
        _code_cell("lIYdn1woOS1n", CELL_1_SETTINGS),
        _code_cell("VVyb8buCvova", cell_core),
        _md_cell("ch2_prep_md", "## 📦 2. Install & Prepare Model\n\nInstall or verify CUDA `llama.cpp` for **NVIDIA L4**, inspect the HuggingFace repo, estimate VRAM fit, and download/copy assets."),
        _code_cell("7ENWgC8ZwBOV", CELL_3_INSTALL),
        _code_cell("5_sp6WVewGjy", CELL_4_PREPARE),
        _md_cell("ch3_run_md", "## 🚀 3. Launch & Verify Server\n\nStart `llama-server` on port `8099` with API key protection, then run the concise capability & endpoint checks."),
        _code_cell("j5yRRypiwug6", CELL_5_START),
        _code_cell("Obd3kJEfwwsS", CELL_6_VERIFY),
        _md_cell("ch4_ui_md", "## 🎛️ 4. Public Tunnel & Control Panels\n\nExpose the server securely via Cloudflare Tunnel and manage models, benchmarks, and client snippets with either UI."),
        _code_cell("ABB9cQycxPyk", CELL_7_TUNNEL),
        _code_cell("pSHKDdRV8rAy", CELL_8_UI_V1),
        _code_cell("-8SF1VCr8rHu", cell_ui),
    ]

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "L4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def main() -> None:
    STANDALONE_OUT.parent.mkdir(parents=True, exist_ok=True)
    MODULAR_OUT.parent.mkdir(parents=True, exist_ok=True)
    standalone = build_notebook("standalone")
    modular = build_notebook("modular")
    ui_standalone = build_notebook("ui_standalone")
    ui_modular = build_notebook("ui_modular")

    STANDALONE_OUT.write_text(json.dumps(standalone, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    MODULAR_OUT.write_text(json.dumps(modular, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    UI_STANDALONE_OUT.write_text(json.dumps(ui_standalone, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    UI_MODULAR_OUT.write_text(json.dumps(ui_modular, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    s_kb = STANDALONE_OUT.stat().st_size / 1024
    m_kb = MODULAR_OUT.stat().st_size / 1024
    us_kb = UI_STANDALONE_OUT.stat().st_size / 1024
    um_kb = UI_MODULAR_OUT.stat().st_size / 1024
    print(f"Built Standalone    : {STANDALONE_OUT} ({s_kb:.1f} KB, {len(standalone['cells'])} cells)")
    print(f"Built Modular       : {MODULAR_OUT} ({m_kb:.1f} KB, {len(modular['cells'])} cells)")
    print(f"Built UI-Standalone : {UI_STANDALONE_OUT} ({us_kb:.1f} KB, {len(ui_standalone['cells'])} cells)")
    print(f"Built UI-Modular    : {UI_MODULAR_OUT} ({um_kb:.1f} KB, {len(ui_modular['cells'])} cells)")


if __name__ == "__main__":
    main()
