"""llama-server command builder, process manager, client config snippets & verification suite for colab-L4-model-serve."""
from __future__ import annotations

import json
import os
import shlex
import signal
import socket
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

# MODULAR_IMPORTS_START
from .assets import resolve_model_files
from .config import (
    DEFAULT_PORT,
    ServerConfig,
    default_spec_n_max,
    derive_alias,
    format_model_caps,
    format_test_cli_oneline,
    generate_api_key,
    infer_spec_type,
    make_test_png_base64,
    summarize_model_caps,
)
from .installer import _build_env_for_bin, get_gpu_info
from .tunnel import CloudflareTunnelManager
# MODULAR_IMPORTS_END

def find_free_port(preferred: int = DEFAULT_PORT, host: str = "127.0.0.1") -> int:
    for candidate in [preferred, 8099, 8100, 8101, 8110, 8120]:
        if candidate == 8080:
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, candidate))
                return candidate
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host, 0))
        return s.getsockname()[1]


def build_llama_server_command(
    config: ServerConfig,
    resolved: Dict[str, str],
    llama_bin_dir: str = "/content/llama-cpp-bin",
    flags: Optional[Dict[str, bool]] = None,
) -> Tuple[List[str], Dict[str, str]]:
    if flags is None:
        flags = {
            "api_key": True, "jinja": True, "spec_type": True, "model_draft": True,
            "spec_draft_n_max": True, "mmproj": True, "no_mmproj_offload": True,
            "reasoning_effort": True, "cache_reuse": True, "fa_on_off": True,
            "ctk": True, "ctv": True, "slots": True, "metrics": True,
        }
    alias = config.alias or derive_alias(config.repo_id, resolved.get("model_file", config.model_file))
    cmd = [
        os.path.join(llama_bin_dir, "llama-server"),
        "-m", resolved["model_path"],
        "--alias", alias,
        "--host", config.host,
        "--port", str(config.port),
        "-ngl", str(config.gpu_layers),
        "-c", str(config.ctx_size),
        "-np", str(config.parallel),
        "-b", str(config.batch_size),
        "-ub", str(config.ubatch_size),
    ]
    if config.flash_attn and config.flash_attn != "auto":
        cmd += ["-fa", config.flash_attn] if flags.get("fa_on_off", True) else ["-fa"]
    if config.kv_cache_k and flags.get("ctk", True):
        cmd += ["-ctk", config.kv_cache_k]
    if config.kv_cache_v and flags.get("ctv", True):
        cmd += ["-ctv", config.kv_cache_v]
    if config.cache_reuse > 0 and flags.get("cache_reuse", True):
        cmd += ["--cache-reuse", str(config.cache_reuse)]
    if config.enable_jinja and flags.get("jinja", True):
        cmd += ["--jinja"]
    if flags.get("slots", True):
        cmd += ["--slots"]
    if flags.get("metrics", True):
        cmd += ["--metrics"]
    if config.api_key and flags.get("api_key", True):
        cmd += ["--api-key", config.api_key]
    if config.reasoning_effort and config.reasoning_effort != "default" and flags.get("reasoning_effort", True):
        cmd += ["--reasoning-effort", config.reasoning_effort]
    if resolved.get("mmproj_path") and flags.get("mmproj", True):
        cmd += ["--mmproj", resolved["mmproj_path"]]
        if not config.mmproj_offload_gpu and flags.get("no_mmproj_offload", True):
            cmd += ["--no-mmproj-offload"]
    spec_path = resolved.get("speculative_path", "")
    spec_type = config.speculative_type
    if spec_path and spec_type != "none":
        if spec_type == "auto":
            spec_type = infer_spec_type(spec_path)
        if flags.get("model_draft", True):
            cmd += ["--model-draft", spec_path]
        if flags.get("spec_type", True) and spec_type != "none":
            cmd += ["--spec-type", spec_type]
        n_max = config.spec_draft_n_max if config.spec_draft_n_max > 0 else default_spec_n_max(spec_type)
        if flags.get("spec_draft_n_max", True) and n_max > 0:
            cmd += ["--spec-draft-n-max", str(n_max)]
    if config.extra_args.strip():
        cmd += shlex.split(config.extra_args)
    return cmd, _build_env_for_bin(llama_bin_dir)


def kill_stray_llama_servers() -> None:
    subprocess.run(["pkill", "-f", "llama-server"], capture_output=True)
    time.sleep(1.5)


class LlamaServerManager:
    def __init__(self, llama_info: Dict[str, Any], log_path: str = "/content/logs/llama-server.log"):
        self.llama_info = llama_info
        self.bin_dir = llama_info["bin_dir"]
        self.flags = llama_info.get("flags", {})
        self.log_path = log_path
        self.proc: Optional[subprocess.Popen] = None
        self.config: Optional[ServerConfig] = None
        self.resolved: Optional[Dict[str, str]] = None
        self.started_at: Optional[float] = None
        self.last_cmd: List[str] = []
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)

    @property
    def is_running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    @property
    def local_base_url(self) -> str:
        return f"http://127.0.0.1:{self.config.port if self.config else DEFAULT_PORT}"

    def start(self, config: ServerConfig, resolved: Optional[Dict[str, str]] = None, timeout_s: int = 240) -> Dict[str, Any]:
        import requests

        if self.is_running:
            self.stop()
        if not config.api_key:
            config.api_key = generate_api_key()
        if resolved is None:
            resolved = resolve_model_files(config)
        if not config.alias:
            config.alias = derive_alias(config.repo_id, resolved.get("model_file", config.model_file))
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind((config.host, config.port))
        except OSError:
            old = config.port
            config.port = find_free_port(preferred=8099, host=config.host)
            print(f"[WARN] Port {old} busy — switched to free port {config.port}")

        cmd, env = build_llama_server_command(config, resolved, self.bin_dir, self.flags)
        self.last_cmd = cmd
        safe_cmd = ["***REDACTED***" if (i > 0 and cmd[i - 1] == "--api-key") else tok for i, tok in enumerate(cmd)]
        print("\n=== Starting llama-server ===")
        print("CMD:", " ".join(shlex.quote(x) for x in safe_cmd))
        log_f = open(self.log_path, "w")
        self.proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env, preexec_fn=os.setsid)
        self.config, self.resolved, self.started_at = config, resolved, time.time()

        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.proc.poll() is not None:
                print("\n[ERROR] llama-server exited early! Last 50 log lines:")
                self.tail_logs(50)
                raise RuntimeError(f"llama-server exited with code {self.proc.returncode}")
            try:
                if requests.get(f"{self.local_base_url}/health", timeout=3).status_code == 200:
                    elapsed = time.time() - self.started_at
                    print(f"[READY] llama-server healthy in {elapsed:.1f}s -> {self.local_base_url} (alias={config.alias})")
                    return {"ready": True, "elapsed_s": round(elapsed, 2), "base_url": self.local_base_url}
            except Exception:
                pass
            time.sleep(2)
        self.tail_logs(50)
        raise TimeoutError(f"llama-server did not become healthy within {timeout_s}s")

    def stop(self, wait_vram: bool = True) -> None:
        if self.proc is None or self.proc.poll() is not None:
            kill_stray_llama_servers()
            self.proc = None
            print("llama-server is not running.")
            return
        pid = self.proc.pid
        print(f"Stopping llama-server (PID {pid})...")
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except Exception:
            self.proc.terminate()
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except Exception:
                self.proc.kill()
            self.proc.wait(timeout=5)
        self.proc = None
        if wait_vram:
            time.sleep(2)
        gpu = get_gpu_info()
        print(f"Stopped. GPU VRAM used: {gpu.get('mem_used_mib', '?')} / {gpu.get('mem_total_mib', '?')} MiB")

    def swap_model(self, new_config: ServerConfig, resolved: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        old_port = self.config.port if self.config else new_config.port
        old_key = self.config.api_key if self.config else ""
        if self.is_running:
            self.stop(wait_vram=True)
        new_config.port = old_port
        if not new_config.api_key and old_key:
            new_config.api_key = old_key
        return self.start(new_config, resolved=resolved)

    def get_props(self) -> Dict[str, Any]:
        import requests

        if not self.is_running or not self.config:
            return {}
        hdrs = {"Authorization": f"Bearer {self.config.api_key}"} if self.config.api_key else {}
        try:
            r = requests.get(f"{self.local_base_url}/props", headers=hdrs, timeout=5)
            return r.json() if r.status_code == 200 else {}
        except Exception:
            return {}

    def status(self, public_url: str = "") -> Dict[str, Any]:
        import requests

        gpu = get_gpu_info()
        running = self.is_running
        uptime_s = round(time.time() - self.started_at, 1) if (running and self.started_at) else 0
        health_status = None
        slots_info = None
        caps: Dict[str, Any] = {}
        if running and self.config:
            try:
                health_status = requests.get(f"{self.local_base_url}/health", timeout=3).status_code
            except Exception as exc:
                health_status = str(exc)
            try:
                hdrs = {"Authorization": f"Bearer {self.config.api_key}"} if self.config.api_key else {}
                rs = requests.get(f"{self.local_base_url}/slots", headers=hdrs, timeout=3)
                if rs.status_code == 200:
                    slots_info = len(rs.json())
            except Exception:
                pass
            caps = summarize_model_caps(self.get_props())

        local_root = self.local_base_url if self.config else None
        local_v1 = f"{self.local_base_url}/v1" if self.config else None
        pub = public_url.rstrip("/") if public_url else ""
        pub_root = pub[:-3] if pub.endswith("/v1") else pub
        pub_v1 = (pub_root + "/v1") if pub_root.startswith("https://") else None
        chat_ui_url = pub_root if pub_root.startswith("https://") else local_root

        info = {
            "running": running,
            "pid": self.proc.pid if running and self.proc else None,
            "uptime_s": uptime_s,
            "health": health_status,
            "slots": slots_info,
            "alias": self.config.alias if self.config else None,
            "model_file": self.resolved.get("model_file") if self.resolved else None,
            "mmproj_file": os.path.basename(self.resolved["mmproj_path"]) if (self.resolved and self.resolved.get("mmproj_path")) else None,
            "mmproj_offload_gpu": self.config.mmproj_offload_gpu if self.config else None,
            "speculative_file": os.path.basename(self.resolved["speculative_path"]) if (self.resolved and self.resolved.get("speculative_path")) else None,
            "speculative_type": self.config.speculative_type if self.config else None,
            "ctx_size": self.config.ctx_size if self.config else None,
            "kv_cache": f"{self.config.kv_cache_k}/{self.config.kv_cache_v}" if self.config else None,
            "cache_reuse": self.config.cache_reuse if self.config else None,
            "reasoning_effort": self.config.reasoning_effort if self.config else None,
            "capabilities": format_model_caps(caps)[0] if caps else None,
            "reasoning": format_model_caps(caps)[1] if caps else None,
            "api_key": self.config.api_key if self.config else None,
            "chat_ui_url": chat_ui_url,
            "local_v1_url": local_v1,
            "public_url": pub_root or None,
            "public_v1_url": pub_v1,
            "gpu_name": gpu.get("name"),
            "vram_used_mib": gpu.get("mem_used_mib"),
            "vram_free_mib": gpu.get("mem_free_mib"),
            "vram_total_mib": gpu.get("mem_total_mib"),
            "gpu_temp_c": gpu.get("temp_c"),
        }
        print("=== Server Status & Capabilities ===")
        for k, v in info.items():
            print(f"  {k:<24}: {v}")
        return info

    def print_connection_card(self, public_url: str = "") -> None:
        cfg = self.config
        if not cfg:
            print("(server not configured yet)")
            return
        pub = public_url.rstrip("/") if public_url else ""
        base_root = pub[:-3] if pub.endswith("/v1") else pub
        chat_ui = base_root if base_root.startswith("https://") else self.local_base_url
        base_v1 = (base_root + "/v1") if base_root.startswith("https://") else f"{self.local_base_url}/v1"
        caps = summarize_model_caps(self.get_props()) if self.is_running else {}
        caps_txt, eff_txt = format_model_caps(caps) if caps else ("n/a (stopped)", "n/a (stopped)")
        print("+" + "-" * 74 + "+")
        print(f"| Model ID       : {cfg.alias:<55} |")
        print(f"| Chat UI        : {chat_ui:<55} |")
        print(f"| Base URL (/v1) : {base_v1:<55} |")
        print(f"| Local (/v1)    : {self.local_base_url + '/v1':<55} |")
        print(f"| API Key        : {cfg.api_key:<55} |")
        print(f"| mmproj         : {os.path.basename(self.resolved.get('mmproj_path','')) if self.resolved and self.resolved.get('mmproj_path') else 'disabled':<55} |")
        print(f"| Speculative    : {os.path.basename(self.resolved.get('speculative_path','')) if self.resolved and self.resolved.get('speculative_path') else 'disabled':<55} |")
        print(f"| Context / KV   : {f'{cfg.ctx_size} ({cfg.kv_cache_k}/{cfg.kv_cache_v}) reuse={cfg.cache_reuse}':<55} |")
        print(f"| Capabilities   : {caps_txt:<55} |")
        print(f"| Reasoning      : {eff_txt:<55} |")
        print("+" + "-" * 74 + "+")
        print(format_test_cli_oneline(base_v1, cfg.api_key, test_tools=True, test_vision=True, test_reasoning=True))

    def benchmark(self, max_tokens: int = 128, runs: int = 2, prompt: Optional[str] = None) -> Dict[str, Any]:
        import requests

        if not self.is_running or not self.config:
            raise RuntimeError("Server is not running — start a model before benchmarking.")
        if prompt is None:
            prompt = (
                "Write a concise technical explanation of how speculative decoding accelerates "
                "large language model inference on NVIDIA GPUs, including trade-offs in acceptance rate and KV cache."
            )
        headers = {"Authorization": f"Bearer {self.config.api_key}", "Content-Type": "application/json"}
        per_run: List[Dict[str, Any]] = []
        print(f"=== Benchmark ({runs} runs, max_tokens={max_tokens}, cache_prompt=False) ===")
        for idx in range(1, runs + 1):
            payload = {
                "model": self.config.alias,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": False,
                "cache_prompt": False,
            }
            t0 = time.time()
            r = requests.post(f"{self.local_base_url}/v1/chat/completions", headers=headers, json=payload, timeout=180)
            wall_s = time.time() - t0
            r.raise_for_status()
            data = r.json()
            timings = data.get("timings", {})
            usage = data.get("usage", {})

            stream_payload = dict(payload, stream=True, max_tokens=32)
            t_s0 = time.time()
            ttft_s = None
            with requests.post(f"{self.local_base_url}/v1/chat/completions", headers=headers, json=stream_payload, stream=True, timeout=120) as sr:
                sr.raise_for_status()
                for line in sr.iter_lines(decode_unicode=True):
                    if line and line.startswith("data: ") and line != "data: [DONE]":
                        ttft_s = time.time() - t_s0
                        break

            dn, da = timings.get("draft_n"), timings.get("draft_n_accepted")
            acc_pct = round(100.0 * da / dn, 1) if (dn and da is not None) else None
            row = {
                "run": idx,
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "wall_s": round(wall_s, 2),
                "ttft_ms": round(ttft_s * 1000, 1) if ttft_s is not None else None,
                "prompt_tok_per_s": round(timings.get("prompt_per_second", 0.0), 2),
                "gen_tok_per_s": round(timings.get("predicted_per_second", 0.0), 2),
                "draft_n": dn,
                "draft_n_accepted": da,
                "draft_accept_rate_pct": acc_pct,
            }
            per_run.append(row)
            print(
                f"  Run {idx}/{runs}: gen={row['gen_tok_per_s']:.2f} tok/s | prompt={row['prompt_tok_per_s']:.2f} tok/s "
                f"| ttft={row['ttft_ms']} ms | wall={row['wall_s']}s | draft={da}/{dn} ({acc_pct}%)"
            )

        def _avg(key: str) -> Optional[float]:
            vals = [r[key] for r in per_run if r.get(key) is not None]
            return round(sum(vals) / len(vals), 2) if vals else None

        summary = {
            "alias": self.config.alias,
            "runs": runs,
            "avg_wall_s": _avg("wall_s"),
            "avg_ttft_ms": _avg("ttft_ms"),
            "avg_prompt_tok_per_s": _avg("prompt_tok_per_s"),
            "avg_gen_tok_per_s": _avg("gen_tok_per_s"),
            "avg_draft_accept_rate_pct": _avg("draft_accept_rate_pct"),
            "per_run": per_run,
        }
        print(
            f"  --> AVG ({runs} runs): gen={summary['avg_gen_tok_per_s']} tok/s | "
            f"prompt={summary['avg_prompt_tok_per_s']} tok/s | ttft={summary['avg_ttft_ms']} ms | "
            f"wall={summary['avg_wall_s']}s | draft_accept={summary['avg_draft_accept_rate_pct']}%"
        )
        return summary

    def tail_logs(self, lines: int = 50) -> str:
        if not os.path.isfile(self.log_path):
            print("(no log file yet)")
            return ""
        with open(self.log_path, "r", errors="replace") as f:
            text = "".join(f.readlines()[-lines:])
        print(text)
        return text


def print_client_configs(base_url: str, api_key: str, model_alias: str) -> None:
    raw = base_url.rstrip("/")
    root_url = raw[:-3] if raw.endswith("/v1") else raw
    v1 = root_url + "/v1"
    print("\n=== Client Connection Info ===")
    print(f"Chat UI (Web)  : {root_url}")
    print(f"Base URL (/v1) : {v1}")
    print(f"API Key        : {api_key}")
    print(f"Model ID       : {model_alias}")
    print("\n--- Test CLI (one-line) ---")
    print(format_test_cli_oneline(v1, api_key, True, True, True))
    print("\n--- Open WebUI ---")
    print(f"OpenAI API URL: {v1} | Key: {api_key}")
    print("\n--- OpenCode (opencode.json) ---")
    print(json.dumps({
        "$schema": "https://opencode.ai/config.json",
        "provider": {
            "colab-llama": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Colab L4 llama.cpp",
                "options": {"baseURL": v1, "apiKey": api_key},
                "models": {model_alias: {"name": model_alias}},
            }
        },
    }, indent=2))
    print("\n--- Python (openai SDK) ---")
    print(f'from openai import OpenAI\nclient = OpenAI(base_url="{v1}", api_key="{api_key}")\nresp = client.chat.completions.create(model="{model_alias}", messages=[{{"role":"user","content":"Hello!"}}])\nprint(resp.choices[0].message.content)')
    print("\n--- LangGraph (langchain-openai) ---")
    print(f'from langchain_openai import ChatOpenAI\nllm = ChatOpenAI(base_url="{v1}", api_key="{api_key}", model="{model_alias}")\nprint(llm.invoke("Hello from LangGraph!").content)')


def verify_server(
    server: LlamaServerManager,
    tunnel: Optional[CloudflareTunnelManager] = None,
    use_public_cf: bool = False,
    test_streaming: bool = True,
) -> None:
    """Run concise capability, auth, chat, optional stream, tool, vision & reasoning checks."""
    import requests

    if not server.is_running or not server.config:
        raise RuntimeError("Server is not running — start a model before verifying.")

    base = server.local_base_url
    target_label = "Local"
    if use_public_cf and tunnel is not None and tunnel.is_running and tunnel.public_url.startswith("https://"):
        cf_url = tunnel.public_url.rstrip("/")
        cf_ok = False
        for _ in range(3):
            try:
                if requests.get(f"{cf_url}/health", timeout=5).status_code == 200:
                    cf_ok = True
                    break
            except Exception:
                time.sleep(2)
        if cf_ok:
            base = cf_url
            target_label = "Public Cloudflare"
        else:
            print(
                f"[WARN] Public CF URL not reachable from Colab container DNS yet — "
                f"testing local {server.local_base_url} instead (use the one-line CLI on your local PC to test CF)."
            )

    v1 = f"{base}/v1"
    hdrs = {"Authorization": f"Bearer {server.config.api_key}", "Content-Type": "application/json"}
    alias = server.config.alias

    print(f"=== Testing {target_label} Server: {base} (alias={alias}) ===")

    # 0. Inspect /props concise capabilities
    props = server.get_props()
    caps = summarize_model_caps(props)
    caps_txt, reason_txt = format_model_caps(caps)
    print(f"[0] Capabilities: {caps_txt} | Reasoning: {reason_txt}")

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
    r_c = requests.post(
        f"{v1}/chat/completions",
        headers=hdrs,
        json={
            "model": alias,
            "messages": [{"role": "user", "content": "Reply with exactly: COLAB_LOCAL_OK"}],
            "max_tokens": 512,
            "temperature": 0.0,
            "stream": False,
        },
        timeout=120,
    )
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
    if test_streaming:
        content_chunks, reasoning_chunks, saw_done = [], [], False
        with requests.post(
            f"{v1}/chat/completions",
            headers=hdrs,
            json={
                "model": alias,
                "messages": [{"role": "user", "content": "Count from 1 to 5 separated by spaces."}],
                "max_tokens": 512,
                "temperature": 0.0,
                "stream": True,
            },
            stream=True,
            timeout=120,
        ) as sr:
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
        print("[5] Stream SSE -> skipped (test_streaming=False)")

    # 6. Tool calling
    if caps.get("tools"):
        r_t = requests.post(
            f"{v1}/chat/completions",
            headers=hdrs,
            json={
                "model": alias,
                "messages": [{"role": "user", "content": "What is the weather in Tokyo right now? Use the get_weather tool."}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Get weather",
                            "parameters": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                                "required": ["city"],
                            },
                        },
                    }
                ],
                "tool_choice": "auto",
                "max_tokens": 512,
                "temperature": 0.0,
            },
            timeout=120,
        )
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
        r_v = requests.post(
            f"{v1}/chat/completions",
            headers=hdrs,
            json={
                "model": alias,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "What solid color is this image? Reply with just the color name."},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                        ],
                    }
                ],
                "max_tokens": 512,
                "temperature": 0.0,
            },
            timeout=120,
        )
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
            r_e = requests.post(
                f"{v1}/chat/completions",
                headers=hdrs,
                json={
                    "model": alias,
                    "messages": [{"role": "user", "content": "What is 19 * 23? Show briefly."}],
                    "max_tokens": 512,
                    "temperature": 0.0,
                    "reasoning_effort": eff,
                },
                timeout=120,
            )
            assert r_e.status_code == 200
            ej = r_e.json()
            toks = ej.get("usage", {}).get("completion_tokens")
            txt = (ej["choices"][0]["message"].get("content") or "").strip()
            print(f"    effort={eff:<6} -> OK ({toks} tok) | {repr(txt[:60])}")
    elif caps.get("has_reasoning"):
        print("[8] Reasoning : SUPPORTED (thinking model, no selectable effort levels)")
    else:
        print("[8] Reasoning : NOT SUPPORTED")
