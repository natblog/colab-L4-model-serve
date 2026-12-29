"""Configuration, model presets, VRAM estimators, capability summaries & CLI formatting for colab-L4-model-serve."""
from __future__ import annotations

import base64
import dataclasses
import re
import secrets
import struct
import zlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

CONTEXT_SIZE_OPTIONS: List[str] = [
    "8192 (8k)",
    "16384 (16k)",
    "32768 (32k)",
    "65536 (64k)",
    "131072 (128k)",
    "262144 (256k)",
]


MODEL_PRESETS: Dict[str, Dict[str, Any]] = {
    "gemma4-12b-fast": {
        "label": "gemma4-12b-fast — Fast Coding/Chat (UD-Q4_K_XL + MTP, no mmproj, 128k q8_0)",
        "alias": "gemma4-12b-fast",
        "repo_id": "unsloth/gemma-4-12b-it-GGUF",
        "model_file": "gemma-4-12b-it-UD-Q4_K_XL.gguf",
        "mmproj_file": "",
        "mmproj_offload_gpu": True,
        "speculative_file": "mtp-gemma-4-12b-it.gguf",
        "speculative_type": "draft-mtp",
        "spec_draft_n_max": 4,
        "ctx_size": 131072,
        "kv_cache_k": "q8_0",
        "kv_cache_v": "q8_0",
        "cache_reuse": 256,
        "reasoning_effort": "default",
        "temp": 1.0,
        "top_p": 0.95,
        "top_k": 64,
    },
    "gemma4-12b": {
        "label": "gemma4-12b — Coding Agent + Vision (UD-Q4_K_XL + MTP + MMProj, 128k q8_0)",
        "alias": "gemma4-12b",
        "repo_id": "unsloth/gemma-4-12b-it-GGUF",
        "model_file": "gemma-4-12b-it-UD-Q4_K_XL.gguf",
        "mmproj_file": "mmproj-BF16.gguf",
        "mmproj_offload_gpu": True,
        "speculative_file": "mtp-gemma-4-12b-it.gguf",
        "speculative_type": "draft-mtp",
        "spec_draft_n_max": 4,
        "ctx_size": 131072,
        "kv_cache_k": "q8_0",
        "kv_cache_v": "q8_0",
        "cache_reuse": 256,
        "reasoning_effort": "default",
        "temp": 1.0,
        "top_p": 0.95,
        "top_k": 64,
    },
    "muse-1.5-30b": {
        "label": "muse-1.5-30b — Smart & Fast + DFlash (n=15) + Vision (UD-Q4_K_XL, 128k q4_0)",
        "alias": "muse-1.5-30b",
        "repo_id": "unsloth/Muse-Glimmer-1.5-30B-GGUF",
        "model_file": "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",
        "mmproj_file": "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
        "mmproj_offload_gpu": True,
        "speculative_file": "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
        "speculative_type": "draft-dflash",
        "spec_draft_n_max": 15,
        "ctx_size": 131072,
        "kv_cache_k": "q4_0",
        "kv_cache_v": "q4_0",
        "cache_reuse": 256,
        "reasoning_effort": "medium",
        "temp": 1.0,
        "top_p": 0.95,
        "top_k": 64,
    },
    "qwen3.8-27b": {
        "label": "qwen3.8-27b — Coding Agent + MTP (n=4) + Vision (UD-Q4_K_XL, 128k q4_0 — tight)",
        "alias": "qwen3.8-27b",
        "repo_id": "unsloth/Qwen3.8-27B-GGUF",
        "model_file": "Qwen3.8-27B-UD-Q4_K_XL.gguf",
        "mmproj_file": "mmproj-F16.gguf",
        "mmproj_offload_gpu": True,
        "speculative_file": "MTP/mtp-Qwen3.8-27B-Q4_0.gguf",
        "speculative_type": "draft-mtp",
        "spec_draft_n_max": 4,
        "ctx_size": 131072,
        "kv_cache_k": "q4_0",
        "kv_cache_v": "q4_0",
        "cache_reuse": 256,
        "reasoning_effort": "medium",
        "temp": 1.0,
        "top_p": 0.95,
        "top_k": 20,
    },
}


PRESET_MODELS: List[str] = list(dict.fromkeys(v["repo_id"] for v in MODEL_PRESETS.values()))


DEFAULT_PRESET_KEY: str = "gemma4-12b-fast"


DEFAULT_MODEL_REPO: str = MODEL_PRESETS[DEFAULT_PRESET_KEY]["repo_id"]


DEFAULT_DRIVE_ROOT: str = "/content/drive/MyDrive/AI-models/huggingface"


DEFAULT_DRIVE_BIN_DIR: str = "/content/drive/MyDrive/AI-models/_llama_cpp_bin"


DEFAULT_LOCAL_ROOT: str = "/content/models"


DEFAULT_PORT: int = 8099  # Avoid Colab internal port 8080


L4_VRAM_GIB: float = 22.5  # Usable VRAM (~23034 MiB total on NVIDIA L4)


QUANT_4BIT_PRIORITY: List[str] = [
    "UD-Q4_K_XL", "Q4_K_XL", "UD-Q4_K_M", "Q4_K_M", "UD-IQ4_XS", "IQ4_XS",
    "UD-Q4_K_S", "Q4_K_S", "IQ4_NL", "Q4_0", "NVFP4", "Q4_1",
]


_SPLIT_RE = re.compile(r"^(?P<base>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)


_QUANT_RE = re.compile(
    r"(?:^|[-_/])((?:UD-)?(?:IQ[1-4]_[A-Z0-9]+|Q[1-8]_[A-Z0-9_]+|Q[1-8]_[01]|BF16|F16|F32|NVFP4|MXFP4))(?:\.gguf)?$",
    re.IGNORECASE,
)


def parse_ctx_size(value: Any, default: int = 16384) -> int:
    if isinstance(value, int):
        return value
    s = str(value or "").strip()
    m = re.match(r"^(\d+)", s)
    if m:
        return int(m.group(1))
    m_k = re.match(r"^(\d+)\s*[kK]$", s)
    if m_k:
        return int(m_k.group(1)) * 1024
    return default


def format_ctx_label(ctx: int) -> str:
    for opt in CONTEXT_SIZE_OPTIONS:
        if parse_ctx_size(opt) == ctx:
            return opt
    return f"{ctx} ({ctx // 1024}k)" if ctx % 1024 == 0 else str(ctx)


@dataclass
class ServerConfig:
    repo_id: str = DEFAULT_MODEL_REPO
    model_file: str = ""
    model_source: str = "hf_to_colab"  # hf_to_colab | drive_copy_to_colab | drive_direct | hf_to_drive_then_colab
    drive_root: str = DEFAULT_DRIVE_ROOT
    local_root: str = DEFAULT_LOCAL_ROOT
    use_gdrive: bool = False
    skip_prompt: bool = True

    # Companion files
    mmproj_file: str = ""
    mmproj_offload_gpu: bool = True
    speculative_file: str = ""
    speculative_type: str = "auto"  # auto | none | draft-mtp | draft-dflash | draft-dspark | draft
    spec_draft_n_max: int = 0

    # Server & OpenAI API
    alias: str = ""
    host: str = "127.0.0.1"
    port: int = DEFAULT_PORT
    api_key: str = ""

    # Performance & coding-agent tuning
    ctx_size: int = 32768
    gpu_layers: int = 999
    flash_attn: str = "on"
    kv_cache_k: str = "q8_0"
    kv_cache_v: str = "q8_0"
    parallel: int = 1
    cache_reuse: int = 256  # KV prefix reuse for coding-agent loops
    reasoning_effort: str = "default"
    enable_jinja: bool = True
    batch_size: int = 2048
    ubatch_size: int = 512
    extra_args: str = ""

    # llama.cpp Drive binary cache (both OFF by default)
    use_drive_llama_cache: bool = False
    upload_llama_to_drive: bool = False
    drive_bin_dir: str = DEFAULT_DRIVE_BIN_DIR

    # Public tunnel
    enable_cloudflare: bool = True
    cf_tunnel_token: str = ""


def apply_model_preset(
    config: ServerConfig,
    preset_key: str,
    enable_mmproj: bool = True,
    enable_speculative: bool = True,
) -> ServerConfig:
    if preset_key not in MODEL_PRESETS:
        return config
    p = MODEL_PRESETS[preset_key]
    config.repo_id = p["repo_id"]
    config.model_file = p["model_file"]
    config.alias = p.get("alias", preset_key)
    config.ctx_size = int(p["ctx_size"])
    config.kv_cache_k = p["kv_cache_k"]
    config.kv_cache_v = p["kv_cache_v"]
    config.cache_reuse = int(p.get("cache_reuse", 256))
    config.mmproj_offload_gpu = bool(p.get("mmproj_offload_gpu", True))
    config.reasoning_effort = p.get("reasoning_effort", "default")
    config.mmproj_file = p.get("mmproj_file", "") if enable_mmproj else ""
    if enable_speculative:
        config.speculative_file = p.get("speculative_file", "")
        config.speculative_type = p.get("speculative_type", "auto")
        config.spec_draft_n_max = int(p.get("spec_draft_n_max", 0))
    else:
        config.speculative_file = ""
        config.speculative_type = "none"
        config.spec_draft_n_max = 0
    return config


def repo_to_dirname(repo_id: str) -> str:
    return repo_id.strip().strip("/").replace("/", "__")


def generate_api_key(prefix: str = "sk-mycolabai-") -> str:
    return f"{prefix}{secrets.token_urlsafe(32)}"


def derive_alias(repo_id: str, model_file: str = "") -> str:
    if model_file:
        base = os.path.basename(model_file)
        m = _SPLIT_RE.match(base)
        base = m.group("base") if m else re.sub(r"\.gguf$", "", base, flags=re.IGNORECASE)
        return base
    return repo_id.split("/")[-1].replace("-GGUF", "").replace("-gguf", "")


def extract_quant_label(path: str) -> str:
    name = os.path.basename(path)
    m_split = _SPLIT_RE.match(name)
    if m_split:
        name = m_split.group("base")
    m = _QUANT_RE.search(name)
    return m.group(1).upper() if m else "UNKNOWN"


def estimate_vram_fit(size_bytes: int, vram_gib: float = L4_VRAM_GIB) -> Dict[str, Any]:
    size_gib = size_bytes / (1024 ** 3)
    headroom_gib = vram_gib - size_gib
    if headroom_gib >= 4.0:
        status = "OK"
    elif headroom_gib >= 1.2:
        status = "TIGHT"
    else:
        status = "TOO_LARGE"
    return {"size_gib": round(size_gib, 2), "headroom_gib": round(headroom_gib, 2), "fit": status}


def estimate_total_vram_fit(
    main_gib: float,
    mmproj_gib: float = 0.0,
    spec_gib: float = 0.0,
    ctx_size: int = 16384,
    kv_type: str = "q8_0",
    mmproj_offload_gpu: bool = True,
    vram_gib: float = L4_VRAM_GIB,
) -> Dict[str, Any]:
    # Calibrated from live Colab L4 measurements (Muse 1.5 ~0.12-0.25 GiB/32k, Qwen3.8 ~0.86 GiB/32k, Gemma 4 ~0.35 GiB/32k)
    kv_factor_per_16k = {"f16": 0.90, "q8_0": 0.45, "q4_0": 0.30}.get(kv_type.lower(), 0.45)
    if main_gib < 10.0:
        kv_factor_per_16k *= 0.65
    est_kv_gib = (ctx_size / 16384.0) * kv_factor_per_16k
    est_overhead_gib = 0.85
    gpu_mmproj = mmproj_gib if mmproj_offload_gpu else 0.0
    total_est = main_gib + gpu_mmproj + spec_gib + est_kv_gib + est_overhead_gib
    headroom = vram_gib - total_est
    badge = "OK" if headroom >= 2.0 else ("TIGHT" if headroom >= 0.0 else "LIKELY_OOM")
    return {
        "main_gib": round(main_gib, 2),
        "mmproj_gpu_gib": round(gpu_mmproj, 2),
        "spec_gib": round(spec_gib, 2),
        "est_kv_gib": round(est_kv_gib, 2),
        "overhead_gib": round(est_overhead_gib, 2),
        "total_est_gib": round(total_est, 2),
        "headroom_gib": round(headroom, 2),
        "fit": badge,
    }


def summarize_model_caps(props: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Extract enabled capabilities & reasoning info dynamically from /props."""
    if not isinstance(props, dict):
        return {}
    modalities = props.get("modalities") or {}
    caps = props.get("chat_template_caps") or {}
    chat_template = str(props.get("chat_template") or "")

    supported: List[str] = []
    if modalities.get("vision"):
        supported.append("vision")
    if modalities.get("video"):
        supported.append("video")
    if modalities.get("audio"):
        supported.append("audio")
    has_tools = bool(caps.get("supports_tools") or caps.get("supports_tool_calls"))
    if has_tools:
        supported.append("tools")
    if caps.get("supports_parallel_tool_calls"):
        supported.append("parallel_tools")

    levels = list(caps.get("reasoning_effort_levels") or [])
    has_effort = bool(caps.get("supports_reasoning_effort") or levels)
    has_reasoning = bool(
        caps.get("supports_preserve_reasoning")
        or has_effort
        or caps.get("supports_thinking")
        or any(m in chat_template for m in ("enable_thinking", "<|thought|>", "<think>"))
    )
    return {
        "supported": supported,
        "vision": bool(modalities.get("vision", False)),
        "tools": has_tools,
        "has_reasoning": has_reasoning,
        "reasoning_effort": has_effort,
        "reasoning_effort_levels": levels,
    }


def format_model_caps(caps: Optional[Dict[str, Any]]) -> Tuple[str, str]:
    """Return concise (capabilities_text, reasoning_text) listing only enabled capabilities."""
    if not isinstance(caps, dict) or not caps:
        return "n/a", "n/a"
    caps_text = ", ".join(caps.get("supported") or []) or "text only"
    levels = list(caps.get("reasoning_effort_levels") or [])
    has_reasoning = bool(caps.get("has_reasoning"))
    if has_reasoning and levels:
        reason_text = f"yes (effort: {', '.join(levels)})"
    elif has_reasoning:
        reason_text = "yes (no effort levels)"
    else:
        reason_text = "no"
    return caps_text, reason_text


def format_test_cli_oneline(
    base_url: str,
    api_key: str,
    test_tools: bool = True,
    test_vision: bool = True,
    test_reasoning: bool = True,
) -> str:
    v1 = base_url.rstrip("/")
    if not v1.endswith("/v1"):
        v1 += "/v1"
    parts = [f'python clients/test_client.py --base-url "{v1}" --api-key "{api_key}"']
    if test_tools:
        parts.append("--test-tools")
    if test_vision:
        parts.append("--test-vision")
    if test_reasoning:
        parts.append("--test-reasoning")
    return " ".join(parts)


def infer_spec_type(path: str) -> str:
    if not path:
        return "none"
    low = path.lower().replace("\\", "/")
    if "dspark" in low:
        return "draft-dspark"
    if "dflash" in low:
        return "draft-dflash"
    if "/mtp/" in f"/{low}" or os.path.basename(low).startswith("mtp") or "-mtp" in low or "_mtp" in low:
        return "draft-mtp"
    return "draft"


def default_spec_n_max(spec_type: str) -> int:
    return {"draft-mtp": 4, "draft-dflash": 15, "draft-dspark": 8}.get(spec_type, 4)


def make_test_png_base64(width: int = 64, height: int = 64, rgb: Tuple[int, int, int] = (230, 30, 30)) -> str:
    def _chunk(ctype: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF)
    raw_rows = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return base64.b64encode(b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw_rows)) + _chunk(b"IEND", b"")).decode("ascii")
