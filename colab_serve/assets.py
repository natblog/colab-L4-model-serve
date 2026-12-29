"""HuggingFace repository inspection, Google Drive discovery & model asset transfers for colab-L4-model-serve."""
from __future__ import annotations

import glob
import os
import shutil
import time
from typing import Any, Dict, List, Optional

# MODULAR_IMPORTS_START
from .config import (
    DEFAULT_DRIVE_ROOT,
    MODEL_PRESETS,
    QUANT_4BIT_PRIORITY,
    _QUANT_RE,
    _SPLIT_RE,
    ServerConfig,
    apply_model_preset,
    derive_alias,
    estimate_vram_fit,
    extract_quant_label,
    generate_api_key,
    repo_to_dirname,
)
# MODULAR_IMPORTS_END

def _classify_single_path(path: str) -> str:
    low = path.lower().replace("\\", "/")
    base = os.path.basename(low)
    if "imatrix" in base:
        return "imatrix"
    if "mmproj" in base or "/mmproj" in low:
        return "mmproj"
    if "dspark" in base or "/dspark/" in f"/{low}":
        return "dspark"
    if "dflash" in base or "/dflash/" in f"/{low}":
        return "dflash"
    if base.startswith("mtp-") or base.startswith("mtp_") or "/mtp/" in f"/{low}" or "-mtp-" in base or "-mtp." in base:
        return "mtp"
    if "draft" in base or "assistant" in base or "/draft/" in f"/{low}":
        return "draft"
    return "main"


def classify_gguf_entries(entries: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, Dict[str, Any]] = {}
    categories: Dict[str, List[Dict[str, Any]]] = {
        "main": [], "mmproj": [], "mtp": [], "dflash": [], "dspark": [], "draft": [], "imatrix": [],
    }
    for entry in entries:
        path = str(entry.get("path", "")).replace("\\", "/")
        size = int(entry.get("size") or 0)
        if not path.lower().endswith(".gguf"):
            continue
        cat = _classify_single_path(path)
        if cat == "imatrix":
            categories["imatrix"].append({"path": path, "files": [path], "size": size, "quant": "IMATRIX"})
            continue
        parent = os.path.dirname(path)
        base = os.path.basename(path)
        m_split = _SPLIT_RE.match(base)
        if m_split and cat == "main":
            key = f"{parent}/{m_split.group('base')}" if parent else m_split.group("base")
            if key not in grouped:
                grouped[key] = {
                    "path": path, "files": [], "size": 0,
                    "quant": extract_quant_label(base), "category": cat, "is_split": True,
                }
            grouped[key]["files"].append(path)
            grouped[key]["size"] += size
            grouped[key]["files"].sort()
            grouped[key]["path"] = grouped[key]["files"][0]
        else:
            fit = estimate_vram_fit(size)
            categories[cat].append({
                "path": path, "files": [path], "size": size,
                "size_gib": fit["size_gib"], "headroom_gib": fit["headroom_gib"], "fit": fit["fit"],
                "quant": extract_quant_label(path), "category": cat, "is_split": False,
            })
    for item in grouped.values():
        fit = estimate_vram_fit(item["size"])
        item["size_gib"], item["headroom_gib"], item["fit"] = fit["size_gib"], fit["headroom_gib"], fit["fit"]
        categories["main"].append(item)
    for cat in ("main", "mmproj", "mtp", "dflash", "dspark", "draft"):
        categories[cat].sort(key=lambda x: (x["size"], x["path"]))
    return categories


def pick_default_4bit_quant(main_entries: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not main_entries:
        return None
    for target in QUANT_4BIT_PRIORITY:
        for item in main_entries:
            if item.get("quant", "").upper() == target:
                return item
    for item in main_entries:
        q = item.get("quant", "").upper()
        if "Q4" in q or "4_" in q or "NVFP4" in q:
            return item
    fitting = [i for i in main_entries if i.get("fit") != "TOO_LARGE"]
    return fitting[-1] if fitting else main_entries[0]


def inspect_hf_repo(repo_id: str, token: Optional[str] = None) -> Dict[str, Any]:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    raw_entries: List[Dict[str, Any]] = []
    for item in api.list_repo_tree(repo_id=repo_id, recursive=True, repo_type="model"):
        path = getattr(item, "path", None)
        size = getattr(item, "size", None)
        if path and path.lower().endswith(".gguf"):
            raw_entries.append({"path": path, "size": int(size or 0)})
    cats = classify_gguf_entries(raw_entries)
    return {
        "repo_id": repo_id,
        "categories": cats,
        "default_quant": pick_default_4bit_quant(cats["main"]),
        "total_gguf_entries": len(raw_entries),
    }


def _find_entry_size_gib(hf_listing: Optional[Dict[str, Any]], rel_path: str) -> float:
    if not hf_listing or not rel_path:
        return 0.0
    base = os.path.basename(rel_path)
    for items in hf_listing.get("categories", {}).values():
        for it in items:
            if it.get("path") == rel_path or os.path.basename(it.get("path", "")) == base:
                return float(it.get("size_gib", 0.0))
    return 0.0


def print_hf_repo_listing(listing: Dict[str, Any], show_all_quants: bool = True) -> None:
    repo_id = listing["repo_id"]
    cats = listing["categories"]
    default_item = listing.get("default_quant")
    print(f"\n=== HuggingFace Repo: {repo_id} ===")
    print(f"Main Quantizations ({len(cats['main'])}):")
    for idx, item in enumerate(cats["main"]):
        mark = " [DEFAULT 4-bit]" if default_item and item["path"] == default_item["path"] else ""
        split_tag = f" ({len(item['files'])} shards)" if item.get("is_split") else ""
        print(f"  [{idx:2d}] {item['quant']:<12} | {item['size_gib']:6.2f} GiB | L4: {item['fit']:<9} | {item['path']}{split_tag}{mark}")
        if not show_all_quants and idx >= 9:
            print(f"  ... ({len(cats['main']) - 10} more quants)")
            break
    for cat, label in [
        ("mmproj", "Multimodal Projectors (mmproj)"),
        ("mtp", "MTP Drafters (draft-mtp)"),
        ("dflash", "DFlash Drafters (draft-dflash)"),
        ("dspark", "DSpark Drafters (draft-dspark)"),
        ("draft", "Other Draft Models"),
    ]:
        items = cats.get(cat, [])
        if items:
            print(f"{label} ({len(items)}):")
            for item in items:
                print(f"    - {item['size_gib']:5.2f} GiB | {item['path']}")


def _candidate_drive_repo_dirs(drive_root: str, repo_id: str) -> List[str]:
    dirname = repo_to_dirname(repo_id)
    roots = [drive_root]
    norm = drive_root.rstrip("/")
    roots.append(os.path.join(norm, "huggingface") if not norm.endswith("/huggingface") else os.path.dirname(norm))
    seen = []
    for r in roots:
        p = os.path.join(r, dirname)
        if p not in seen:
            seen.append(p)
    return seen


def find_drive_file(drive_root: str, repo_id: str, rel_path: str, category_fallback: str = "") -> Optional[str]:
    if not rel_path:
        return None
    if os.path.isabs(rel_path) and os.path.isfile(rel_path):
        return rel_path
    rel_clean = rel_path.lstrip("/").replace("\\", "/")
    base = os.path.basename(rel_clean)
    for repo_dir in _candidate_drive_repo_dirs(drive_root, repo_id):
        direct = os.path.join(repo_dir, rel_clean)
        if os.path.isfile(direct):
            return direct
        if os.path.isdir(repo_dir):
            for m in glob.glob(os.path.join(repo_dir, "**", base), recursive=True):
                if os.path.isfile(m):
                    return m
    if category_fallback:
        for repo_dir in _candidate_drive_repo_dirs(drive_root, repo_id):
            if not os.path.isdir(repo_dir):
                continue
            for dp, dns, fns in os.walk(repo_dir):
                dns[:] = [d for d in dns if d != ".cache"]
                for fn in sorted(fns):
                    if fn.lower().endswith(".gguf"):
                        rel = os.path.relpath(os.path.join(dp, fn), repo_dir).replace("\\", "/")
                        if _classify_single_path(rel) == category_fallback:
                            return os.path.join(dp, fn)
    return None


def list_drive_models(drive_root: str = DEFAULT_DRIVE_ROOT) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    roots = [drive_root]
    if os.path.isdir(os.path.join(drive_root.rstrip("/"), "huggingface")):
        roots.append(os.path.join(drive_root.rstrip("/"), "huggingface"))
    seen_paths = set()
    for root in roots:
        if not os.path.isdir(root):
            continue
        for entry in sorted(os.listdir(root)):
            if entry.startswith("_") or entry == "huggingface":
                continue
            repo_dir = os.path.join(root, entry)
            if not os.path.isdir(repo_dir):
                continue
            repo_id = entry.replace("__", "/", 1) if "__" in entry else entry
            ggufs = []
            for dp, dns, fns in os.walk(repo_dir):
                dns[:] = [d for d in dns if d != ".cache"]
                for fn in sorted(fns):
                    if fn.lower().endswith(".gguf"):
                        full = os.path.join(dp, fn)
                        if full in seen_paths:
                            continue
                        seen_paths.add(full)
                        ggufs.append({"path": os.path.relpath(full, repo_dir).replace("\\", "/"), "size": os.path.getsize(full), "full_path": full})
            if ggufs:
                results.append({"repo_id": repo_id, "dir": repo_dir, "categories": classify_gguf_entries(ggufs), "raw": ggufs})
    return results


def _copy_with_progress(src: str, dst: str, label: str = "") -> str:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    src_size = os.path.getsize(src)
    if os.path.isfile(dst) and os.path.getsize(dst) == src_size:
        print(f"  [SSD CACHE HIT] {dst} ({src_size/1024**3:.2f} GiB)")
        return dst
    free_bytes = shutil.disk_usage(os.path.dirname(dst)).free
    if free_bytes < src_size + int(1.0 * 1024**3):
        raise RuntimeError(f"Not enough free SSD space for {dst}: need {src_size/1024**3:.2f} GiB, have {free_bytes/1024**3:.2f} GiB free.")
    print(f"  [COPYING {label}] {src} -> {dst} ({src_size/1024**3:.2f} GiB)...")
    t0 = time.time()
    tmp_dst = dst + ".part"
    with open(src, "rb") as fsrc, open(tmp_dst, "wb") as fdst:
        shutil.copyfileobj(fsrc, fdst, length=16 * 1024 * 1024)
    os.replace(tmp_dst, dst)
    print(f"  [COPIED] {src_size/1024**2/max(time.time()-t0,1e-3):.1f} MB/s ({time.time()-t0:.1f}s)")
    return dst


def _download_hf_file(repo_id: str, filename: str, local_dir: str) -> str:
    from huggingface_hub import hf_hub_download

    os.makedirs(local_dir, exist_ok=True)
    expected = os.path.join(local_dir, filename)
    print(f"  [HF DOWNLOAD] {repo_id} :: {filename} -> {local_dir}")
    t0 = time.time()
    path = hf_hub_download(repo_id=repo_id, filename=filename, local_dir=local_dir)
    print(f"  [READY] {path} ({os.path.getsize(path)/1024**3:.2f} GiB in {time.time()-t0:.1f}s)")
    return path if os.path.isfile(path) else expected


def resolve_single_asset(
    repo_id: str, rel_file: str, config: ServerConfig, label: str = "model",
    split_files: Optional[List[str]] = None, category_fallback: str = "",
) -> str:
    if not rel_file:
        return ""
    files = split_files if split_files else [rel_file]
    dirname = repo_to_dirname(repo_id)
    local_repo_dir = os.path.join(config.local_root, dirname)
    drive_repo_dir = os.path.join(config.drive_root, dirname)
    source = config.model_source
    if os.path.isabs(rel_file) and os.path.isfile(rel_file):
        if source == "drive_copy_to_colab" and rel_file.startswith("/content/drive"):
            return _copy_with_progress(rel_file, os.path.join(local_repo_dir, os.path.basename(rel_file)), label=label)
        return rel_file
    resolved_primary = ""
    for fpath in files:
        fname_rel = fpath.lstrip("/").replace("\\", "/")
        if source == "drive_direct":
            found = find_drive_file(config.drive_root, repo_id, fname_rel, category_fallback=category_fallback)
            if not found:
                raise FileNotFoundError(f"Not found in Drive ({config.drive_root}): {repo_id} / {fname_rel}")
            res = found
        elif source == "drive_copy_to_colab":
            found = find_drive_file(config.drive_root, repo_id, fname_rel, category_fallback=category_fallback)
            if not found:
                raise FileNotFoundError(f"Not found in Drive ({config.drive_root}): {repo_id} / {fname_rel}.")
            res = _copy_with_progress(found, os.path.join(local_repo_dir, os.path.basename(found)), label=label)
        elif source == "hf_to_colab":
            res = _download_hf_file(repo_id, fname_rel, local_repo_dir)
        elif source == "hf_to_drive_then_colab":
            found = find_drive_file(config.drive_root, repo_id, fname_rel, category_fallback=category_fallback)
            if not found:
                found = _download_hf_file(repo_id, fname_rel, drive_repo_dir)
            res = _copy_with_progress(found, os.path.join(local_repo_dir, fname_rel), label=label)
        else:
            raise ValueError(f"Unknown model_source: {source}")
        if not resolved_primary:
            resolved_primary = res
    return resolved_primary


def resolve_model_files(config: ServerConfig, hf_listing: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
    model_file = config.model_file
    split_files: Optional[List[str]] = None
    if not model_file:
        if hf_listing is None:
            hf_listing = inspect_hf_repo(config.repo_id)
        dq = hf_listing.get("default_quant")
        if not dq:
            raise ValueError(f"No GGUF models found in {config.repo_id}")
        model_file = dq["path"]
        split_files = dq.get("files") if dq.get("is_split") else None
    elif hf_listing is not None:
        for item in hf_listing.get("categories", {}).get("main", []):
            if item["path"] == model_file and item.get("is_split"):
                split_files = item["files"]
                break
    spec_cat = _classify_single_path(config.speculative_file) if config.speculative_file else ""
    spec_cat = spec_cat if spec_cat in ("mtp", "dflash", "dspark", "draft") else ""
    print(f"\n=== Resolving Assets ({config.model_source}) ===")
    return {
        "model_path": resolve_single_asset(config.repo_id, model_file, config, label="model", split_files=split_files),
        "mmproj_path": resolve_single_asset(config.repo_id, config.mmproj_file, config, label="mmproj", category_fallback="mmproj") if config.mmproj_file else "",
        "speculative_path": resolve_single_asset(config.repo_id, config.speculative_file, config, label="speculative", category_fallback=spec_cat) if config.speculative_file else "",
        "model_file": model_file,
    }


def select_config_interactive(config: ServerConfig, hf_listing: Optional[Dict[str, Any]] = None) -> ServerConfig:
    if config.skip_prompt:
        if not config.api_key:
            config.api_key = generate_api_key()
        if not config.alias:
            config.alias = derive_alias(config.repo_id, config.model_file)
        return config
    print("\n=== Interactive Model Selection (Press Enter for default) ===")
    for idx, (pk, p) in enumerate(MODEL_PRESETS.items()):
        print(f"  [{idx}] {pk} -> {p['label']}")
    raw_repo = input(f"Select preset index or HF repo [{config.repo_id}]: ").strip()
    if raw_repo:
        keys = list(MODEL_PRESETS.keys())
        if raw_repo.isdigit() and 0 <= int(raw_repo) < len(keys):
            config = apply_model_preset(config, keys[int(raw_repo)])
        elif raw_repo in MODEL_PRESETS:
            config = apply_model_preset(config, raw_repo)
        else:
            config.repo_id = raw_repo
    listing = hf_listing if (hf_listing and hf_listing["repo_id"] == config.repo_id) else inspect_hf_repo(config.repo_id)
    print_hf_repo_listing(listing)
    raw_q = input(f"Quant index or filename [{config.model_file}]: ").strip()
    if raw_q:
        config.model_file = listing["categories"]["main"][int(raw_q)]["path"] if (raw_q.isdigit() and 0 <= int(raw_q) < len(listing["categories"]["main"])) else raw_q
    if not config.api_key:
        config.api_key = generate_api_key()
    if not config.alias:
        config.alias = derive_alias(config.repo_id, config.model_file)
    return config
