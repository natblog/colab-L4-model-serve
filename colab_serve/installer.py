"""GPU probing, llama.cpp L4 CUDA release installation & optional Drive binary cache for colab-L4-model-serve."""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
import tarfile
from typing import Any, Dict, List, Optional, Tuple

# MODULAR_IMPORTS_START
from .config import DEFAULT_DRIVE_BIN_DIR
# MODULAR_IMPORTS_END

def _run_cmd(cmd: List[str], env: Optional[Dict[str, str]] = None, check: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, env=env, capture_output=True, text=True, check=check)


def get_gpu_info() -> Dict[str, Any]:
    try:
        res = _run_cmd(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,driver_version", "--format=csv,noheader,nounits"])
        if res.returncode != 0 or not res.stdout.strip():
            return {"available": False, "error": res.stderr.strip()}
        parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
        m_cuda = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", _run_cmd(["nvidia-smi"]).stdout)
        cuda_ver = (int(m_cuda.group(1)), int(m_cuda.group(2))) if m_cuda else (0, 0)
        return {
            "available": True, "name": parts[0],
            "mem_total_mib": int(float(parts[1])), "mem_used_mib": int(float(parts[2])), "mem_free_mib": int(float(parts[3])),
            "util_pct": int(float(parts[4])) if parts[4].isdigit() else 0,
            "temp_c": int(float(parts[5])) if parts[5].isdigit() else 0,
            "driver_version": parts[6], "cuda_ceiling": cuda_ver,
            "cuda_ceiling_str": f"{cuda_ver[0]}.{cuda_ver[1]}" if cuda_ver != (0, 0) else "unknown",
        }
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def _build_env_for_bin(bin_dir: str) -> Dict[str, str]:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{bin_dir}:{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else bin_dir
    return env


def _probe_llama_bin(bin_dir: str) -> Dict[str, Any]:
    server_bin = os.path.join(bin_dir, "llama-server")
    cli_bin = os.path.join(bin_dir, "llama-cli")
    if not (os.path.isfile(server_bin) and os.access(server_bin, os.X_OK)):
        return {"ok": False, "reason": "llama-server binary missing"}
    env = _build_env_for_bin(bin_dir)
    ver = _run_cmd([server_bin, "--version"], env=env)
    if ver.returncode != 0:
        return {"ok": False, "reason": (ver.stderr or ver.stdout)[:400]}
    devices_text = ""
    has_cuda = False
    if os.path.isfile(cli_bin):
        dev = _run_cmd([cli_bin, "--list-devices"], env=env)
        devices_text = (dev.stdout + "\n" + dev.stderr).strip()
        has_cuda = "CUDA" in devices_text.upper()
    help_res = _run_cmd([server_bin, "--help"], env=env)
    ht = help_res.stdout + "\n" + help_res.stderr
    flags = {
        "api_key": "--api-key" in ht,
        "jinja": "--jinja" in ht,
        "spec_type": "--spec-type" in ht,
        "model_draft": ("--model-draft" in ht or "-md," in ht or " -md " in ht),
        "spec_draft_n_max": "--spec-draft-n-max" in ht,
        "mmproj": "--mmproj" in ht,
        "no_mmproj_offload": "--no-mmproj-offload" in ht,
        "reasoning_effort": "--reasoning-effort" in ht,
        "cache_reuse": "--cache-reuse" in ht,
        "fa_on_off": ("-fa," in ht or "--flash-attn" in ht) and ("on" in ht and "off" in ht),
        "ctk": "-ctk" in ht or "--cache-type-k" in ht,
        "ctv": "-ctv" in ht or "--cache-type-v" in ht,
        "slots": "--slots" in ht,
        "metrics": "--metrics" in ht,
    }
    vt = (ver.stdout + "\n" + ver.stderr).strip()
    return {"ok": True, "has_cuda": has_cuda, "version": vt.splitlines()[0] if vt else "unknown", "devices": devices_text, "flags": flags, "bin_dir": bin_dir}


def _extract_tar_preserve(tar_path: str, dest_dir: str) -> None:
    os.makedirs(dest_dir, exist_ok=True)
    tmp_dir = dest_dir + "_extract_tmp"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)
    with tarfile.open(tar_path, "r:*") as tf:
        try:
            tf.extractall(tmp_dir, filter="tar")
        except TypeError:
            tf.extractall(tmp_dir)
    for dp, _, fns in os.walk(tmp_dir):
        for fn in fns:
            src, dst = os.path.join(dp, fn), os.path.join(dest_dir, fn)
            if os.path.lexists(dst):
                os.remove(dst)
            if os.path.islink(src):
                os.symlink(os.path.basename(os.readlink(src)), dst)
            else:
                shutil.move(src, dst)
    shutil.rmtree(tmp_dir, ignore_errors=True)


def _fetch_latest_llama_release(cuda_ceiling: Tuple[int, int]) -> Optional[Dict[str, Any]]:
    import requests

    r = requests.get("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15", headers={"User-Agent": "colab-L4-model-serve"}, timeout=20)
    r.raise_for_status()
    for rel in r.json():
        tag = rel.get("tag_name", "")
        if not re.match(r"^b\d+$", tag):
            continue
        assets = rel.get("assets", [])
        candidates = []
        for a in assets:
            m = re.match(rf"^llama-{re.escape(tag)}-bin-ubuntu-cuda-(\d+)\.(\d+)-x64\.tar\.gz$", a.get("name", ""))
            if m:
                ver = (int(m.group(1)), int(m.group(2)))
                if cuda_ceiling == (0, 0) or ver <= cuda_ceiling:
                    rt_name = f"cudart-llama-{tag}-bin-ubuntu-cuda-{m.group(1)}.{m.group(2)}-x64.tar.gz"
                    rt_a = next((x for x in assets if x.get("name") == rt_name), None)
                    candidates.append((ver, a, rt_a))
        if candidates:
            candidates.sort(key=lambda x: x[0], reverse=True)
            best_ver, main_a, cudart_a = candidates[0]
            return {"tag": tag, "cuda_ver": f"{best_ver[0]}.{best_ver[1]}", "main_asset": main_a, "cudart_asset": cudart_a}
    return None


def _download_url(url: str, dst: str) -> None:
    import requests

    print(f"  [DOWNLOAD] {url}")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dst, "wb") as f:
            for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                if chunk:
                    f.write(chunk)


def _save_bin_to_drive(local_bin: str, drive_target: str) -> None:
    try:
        os.makedirs(drive_target, exist_ok=True)
        for fn in os.listdir(local_bin):
            src, dst = os.path.join(local_bin, fn), os.path.join(drive_target, fn)
            if os.path.isfile(src) and not os.path.islink(src):
                if not os.path.isfile(dst) or os.path.getsize(dst) != os.path.getsize(src):
                    shutil.copy2(src, dst)
        print(f"  [DRIVE CACHE SAVED] {drive_target}")
    except Exception as exc:
        print(f"  [WARN] Could not cache llama.cpp binaries to Drive: {exc}")


def _restore_bin_from_drive(drive_src: str, local_bin: str) -> bool:
    if not os.path.isdir(drive_src):
        return False
    candidate = drive_src
    if not os.path.isfile(os.path.join(candidate, "llama-server")):
        subdirs = sorted([os.path.join(drive_src, d) for d in os.listdir(drive_src) if os.path.isdir(os.path.join(drive_src, d))], reverse=True)
        candidate = next((d for d in subdirs if os.path.isfile(os.path.join(d, "llama-server"))), "")
        if not candidate:
            return False
    os.makedirs(local_bin, exist_ok=True)
    files = [f for f in os.listdir(candidate) if os.path.isfile(os.path.join(candidate, f))]
    for fn in files:
        src, dst = os.path.join(candidate, fn), os.path.join(local_bin, fn)
        if not os.path.isfile(dst) or os.path.getsize(dst) != os.path.getsize(src):
            shutil.copy2(src, dst)
        if fn.startswith("llama-"):
            os.chmod(dst, 0o755)
    for fn in files:
        m = re.match(r"^(lib[^.]+\.so)(?:\.(\d+))?(?:\.(\d+))?(?:\.(\d+))?$", fn)
        if m and m.group(2):
            sp = os.path.join(local_bin, f"{m.group(1)}.{m.group(2)}")
            if not os.path.lexists(sp):
                os.symlink(fn, sp)
    return True


def ensure_llama_cpp(
    use_drive_cache: bool = False,
    upload_to_drive: bool = False,
    drive_bin_dir: str = DEFAULT_DRIVE_BIN_DIR,
    local_bin_dir: str = "/content/llama-cpp-bin",
    force_rebuild: bool = False,
) -> Dict[str, Any]:
    gpu = get_gpu_info()
    print(f"GPU probe: {gpu}")
    if not gpu.get("available"):
        raise RuntimeError(f"No NVIDIA GPU available: {gpu.get('error')}")
    drive_mounted = os.path.isdir("/content/drive/MyDrive")
    if not force_rebuild and os.path.isdir(local_bin_dir):
        probe = _probe_llama_bin(local_bin_dir)
        if probe.get("ok") and probe.get("has_cuda"):
            probe["install_method"] = "existing_local"
            print(f"[OK] Using existing local llama.cpp: {probe['version']}")
            print(probe["devices"])
            return probe
    if use_drive_cache and drive_mounted and not force_rebuild and os.path.isdir(drive_bin_dir):
        if _restore_bin_from_drive(drive_bin_dir, local_bin_dir):
            probe = _probe_llama_bin(local_bin_dir)
            if probe.get("ok") and probe.get("has_cuda"):
                probe["install_method"] = "drive_cache"
                return probe
    rel = _fetch_latest_llama_release(gpu.get("cuda_ceiling", (12, 8)))
    if rel and not force_rebuild:
        tag, cuda_ver = rel["tag"], rel["cuda_ver"]
        tmp_dl = "/content/_llama_dl"
        os.makedirs(tmp_dl, exist_ok=True)
        shutil.rmtree(local_bin_dir, ignore_errors=True)
        os.makedirs(local_bin_dir, exist_ok=True)
        try:
            mt = os.path.join(tmp_dl, rel["main_asset"]["name"])
            _download_url(rel["main_asset"]["browser_download_url"], mt)
            _extract_tar_preserve(mt, local_bin_dir)
            if rel.get("cudart_asset"):
                rt = os.path.join(tmp_dl, rel["cudart_asset"]["name"])
                _download_url(rel["cudart_asset"]["browser_download_url"], rt)
                _extract_tar_preserve(rt, local_bin_dir)
            probe = _probe_llama_bin(local_bin_dir)
            if probe.get("ok") and probe.get("has_cuda"):
                probe["install_method"] = f"prebuilt:{tag}:cuda{cuda_ver}"
                if upload_to_drive and drive_mounted:
                    _save_bin_to_drive(local_bin_dir, os.path.join(drive_bin_dir, f"{tag}_ubuntu_cuda{cuda_ver}_sm89"))
                return probe
        finally:
            shutil.rmtree(tmp_dl, ignore_errors=True)
    src_dir = "/content/llama.cpp-src"
    if not os.path.isdir(src_dir):
        subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", src_dir])
    subprocess.check_call(["cmake", "-B", os.path.join(src_dir, "build"), "-S", src_dir, "-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=89", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DCMAKE_BUILD_TYPE=Release"])
    subprocess.check_call(["cmake", "--build", os.path.join(src_dir, "build"), "-j", "--target", "llama-server", "llama-cli", "llama-bench"])
    shutil.rmtree(local_bin_dir, ignore_errors=True)
    os.makedirs(local_bin_dir, exist_ok=True)
    bb = os.path.join(src_dir, "build", "bin")
    for fn in os.listdir(bb):
        src, dst = os.path.join(bb, fn), os.path.join(local_bin_dir, fn)
        os.symlink(os.path.basename(os.readlink(src)), dst) if os.path.islink(src) else (shutil.copy2(src, dst) if os.path.isfile(src) else None)
    probe = _probe_llama_bin(local_bin_dir)
    if not (probe.get("ok") and probe.get("has_cuda")):
        raise RuntimeError(f"Source build failed CUDA verification: {probe}")
    probe["install_method"] = "source_build:sm_89"
    if upload_to_drive and drive_mounted:
        _save_bin_to_drive(local_bin_dir, os.path.join(drive_bin_dir, "source_sm89_latest"))
    return probe
