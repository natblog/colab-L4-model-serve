"""Cloudflare Quick and Named Tunnel manager for colab-L4-model-serve."""
from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import time
from typing import Any, Dict, Optional

# MODULAR_IMPORTS_START
from .config import DEFAULT_PORT
from .installer import _download_url
# MODULAR_IMPORTS_END

class CloudflareTunnelManager:
    def __init__(self, log_path: str = "/content/logs/cloudflared.log", bin_path: str = "/usr/local/bin/cloudflared"):
        self.log_path, self.bin_path = log_path, bin_path
        self.proc: Optional[subprocess.Popen] = None
        self.public_url: str = ""
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)

    @property
    def is_running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def ensure_cloudflared(self) -> str:
        if shutil.which("cloudflared"):
            return shutil.which("cloudflared")  # type: ignore[return-value]
        if os.path.isfile(self.bin_path) and os.access(self.bin_path, os.X_OK):
            return self.bin_path
        _download_url("https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", self.bin_path)
        os.chmod(self.bin_path, 0o755)
        return self.bin_path

    def start(self, port: int = DEFAULT_PORT, token: str = "", timeout_s: int = 45) -> str:
        if self.is_running:
            self.stop()
        exe = self.ensure_cloudflared()
        cmd = [exe, "tunnel", "--no-autoupdate", "run", "--token", token.strip()] if token.strip() else [exe, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"]
        print(f"Starting Cloudflare {'Named' if token.strip() else 'Quick'} Tunnel -> http://127.0.0.1:{port} ...")
        self.proc = subprocess.Popen(cmd, stdout=open(self.log_path, "w"), stderr=subprocess.STDOUT, preexec_fn=os.setsid)
        if token.strip():
            time.sleep(3)
            self.public_url = "(named-tunnel: use your configured hostname)"
            return self.public_url
        deadline = time.time() + timeout_s
        url_re = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError("cloudflared exited early; inspect " + self.log_path)
            if os.path.isfile(self.log_path):
                m = url_re.search(open(self.log_path, "r", errors="replace").read())
                if m:
                    self.public_url = m.group(0)
                    print(f"[PUBLIC URL] {self.public_url}\n[OPENAI /v1] {self.public_url}/v1")
                    return self.public_url
            time.sleep(1)
        raise TimeoutError(f"Could not capture trycloudflare.com URL within {timeout_s}s")

    def stop(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            self.proc = None
            self.public_url = ""
            print("cloudflared is not running.")
            return
        try:
            os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
        except Exception:
            self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.proc = None
        self.public_url = ""
        print("Cloudflare tunnel stopped.")

    def status(self) -> Dict[str, Any]:
        return {"running": self.is_running, "public_url": self.public_url or None}
