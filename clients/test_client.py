#!/usr/bin/env python3
"""External OpenAI-compatible CLI verifier for Colab llama.cpp endpoints (pure stdlib).

Usage:
    python clients/test_client.py ^
      --base-url "https://<TUNNEL_URL>/v1" ^
      --api-key "sk-mycolabai-..." ^
      --test-tools ^
      --test-vision ^
      --test-reasoning

Features:
  - Inspects GET /props automatically to detect vision & reasoning_effort support.
  - Verifies HTTP 401 rejection without API key and HTTP 200 on /v1/models with key.
  - Verifies non-streaming chat and streaming SSE chat (handles reasoning_content models).
  - Optional --test-tools (OpenAI function calling for OpenCode & LangGraph).
  - Optional --test-vision (sends an inline stdlib-generated red 64x64 PNG via image_url).
  - Optional --test-reasoning (compares reasoning_effort='low' vs 'high' when supported).
"""
from __future__ import annotations

import argparse
import base64
import json
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib


def make_test_png_base64(width: int = 64, height: int = 64, rgb: tuple[int, int, int] = (230, 30, 30)) -> str:
    """Generate a solid-color RGB PNG purely with Python stdlib (no Pillow required)."""
    def _chunk(ctype: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF)

    raw_rows = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw_rows)) + _chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def _request(
    url: str,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    payload: dict | None = None,
    timeout: int = 120,
) -> tuple[int, str]:
    hdrs = dict(headers or {})
    hdrs.setdefault("User-Agent", "colab-L4-model-serve-verifier/1.0")
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as err:
        return err.code, err.read().decode("utf-8", errors="replace")


def _wait_for_health(root_url: str, retries: int = 8, delay_s: float = 2.0) -> None:
    health_url = f"{root_url}/health"
    for attempt in range(1, retries + 1):
        try:
            code, _ = _request(health_url, timeout=10)
            if code == 200:
                print(f"[0] GET /health -> HTTP {code} (attempt {attempt})")
                return
            print(f"[0] GET /health -> HTTP {code} (attempt {attempt}/{retries})")
        except Exception as exc:
            print(f"[0] Waiting for tunnel DNS/TLS ({attempt}/{retries}): {exc}")
        time.sleep(delay_s)


def format_model_caps(info: dict) -> tuple[str, str]:
    """Return concise human-readable (capabilities_text, reasoning_text) showing only enabled items."""
    caps_text = ", ".join(info.get("supported") or []) or "text only"
    levels = list(info.get("reasoning_effort_levels") or [])
    has_reasoning = bool(info.get("has_reasoning"))
    if has_reasoning and levels:
        reasoning_text = f"yes (effort: {', '.join(levels)})"
    elif has_reasoning:
        reasoning_text = "yes (no effort levels)"
    else:
        reasoning_text = "no"
    return caps_text, reasoning_text


def inspect_props(root_url: str, auth_headers: dict[str, str]) -> dict:
    code, body = _request(f"{root_url}/props", headers=auth_headers, timeout=20)
    if code != 200:
        print(f"[props] GET /props -> HTTP {code} (continuing without /props metadata)")
        return {
            "supported": [],
            "vision": None,
            "tools": None,
            "has_reasoning": None,
            "reasoning_effort": None,
            "reasoning_effort_levels": [],
        }
    data = json.loads(body)
    modalities = data.get("modalities", {}) if isinstance(data, dict) else {}
    caps = data.get("chat_template_caps", {}) if isinstance(data, dict) else {}
    chat_template = str(data.get("chat_template") or "") if isinstance(data, dict) else ""

    supported: list[str] = []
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
    info = {
        "supported": supported,
        "vision": bool(modalities.get("vision", False)),
        "tools": has_tools,
        "has_reasoning": has_reasoning,
        "reasoning_effort": has_effort,
        "reasoning_effort_levels": levels,
    }
    caps_text, reason_text = format_model_caps(info)
    print(f"[props] Capabilities: {caps_text} | Reasoning: {reason_text}")
    return info


def run_checks(
    base_url: str,
    api_key: str,
    model: str | None = None,
    max_tokens: int = 512,
    test_tools: bool = False,
    test_vision: bool = False,
    test_reasoning: bool = False,
) -> int:
    v1 = base_url.rstrip("/")
    if not v1.endswith("/v1"):
        v1 += "/v1"
    root_url = v1.removesuffix("/v1")
    auth_headers = {"Authorization": f"Bearer {api_key}"}

    _wait_for_health(root_url)
    props_info = inspect_props(root_url, auth_headers)

    # 1. Unauthorized must fail with 401
    code_unauth, _ = _request(f"{v1}/models", timeout=20)
    print(f"[1] GET /v1/models (no key) -> HTTP {code_unauth}")
    if code_unauth != 401:
        print(f"FAIL: Expected HTTP 401 without API key, got {code_unauth}")
        return 1

    # 2. Authorized /v1/models
    code_models, body_models = _request(f"{v1}/models", headers=auth_headers, timeout=20)
    print(f"[2] GET /v1/models (with key) -> HTTP {code_models}")
    if code_models != 200:
        print(f"FAIL: /v1/models returned {code_models}: {body_models[:300]}")
        return 1
    model_ids = [m["id"] for m in json.loads(body_models).get("data", [])]
    print(f"    Models: {model_ids}")
    target_model = model or (model_ids[0] if model_ids else "")
    if not target_model:
        print("FAIL: No models returned by /v1/models")
        return 1

    # 3. Non-streaming chat
    t0 = time.time()
    code_chat, body_chat = _request(
        f"{v1}/chat/completions",
        method="POST",
        headers=auth_headers,
        payload={
            "model": target_model,
            "messages": [{"role": "user", "content": "Reply with exactly: PUBLIC_CF_OK"}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": False,
        },
        timeout=180,
    )
    print(f"[3] POST /v1/chat/completions (non-stream) -> HTTP {code_chat} ({time.time() - t0:.2f}s)")
    if code_chat != 200:
        print(f"FAIL: chat returned {code_chat}: {body_chat[:300]}")
        return 1
    c_json = json.loads(body_chat)
    c_msg = c_json["choices"][0]["message"]
    content = c_msg.get("content") or ""
    reasoning = c_msg.get("reasoning_content") or ""
    print(f"    Content  : {content[:120]!r}")
    if reasoning:
        print(f"    Reasoning: {reasoning[:120]!r}")
    timings = c_json.get("timings", {})
    if timings:
        print(
            f"    Speed    : {timings.get('predicted_per_second', 0):.2f} tok/s "
            f"| draft={timings.get('draft_n_accepted')}/{timings.get('draft_n')}"
        )
    if not (content or reasoning):
        print("FAIL: Empty assistant response")
        return 1

    # 4. Streaming SSE chat
    stream_payload = {
        "model": target_model,
        "messages": [{"role": "user", "content": "Count from 1 to 5 separated by spaces."}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    req = urllib.request.Request(
        f"{v1}/chat/completions",
        data=json.dumps(stream_payload).encode("utf-8"),
        headers={
            **auth_headers,
            "Content-Type": "application/json",
            "User-Agent": "colab-L4-model-serve-verifier/1.0",
        },
        method="POST",
    )
    c_chunks, r_chunks, saw_done = [], [], False
    with urllib.request.urlopen(req, timeout=180) as resp:
        print(f"[4] POST /v1/chat/completions (stream) -> HTTP {resp.status}")
        if resp.status != 200:
            return 1
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            ds = line[6:]
            if ds == "[DONE]":
                saw_done = True
                break
            delta = json.loads(ds)["choices"][0].get("delta", {})
            if delta.get("content"):
                c_chunks.append(delta["content"])
            if delta.get("reasoning_content"):
                r_chunks.append(delta["reasoning_content"])
    print(
        f"    Content chunks={len(c_chunks)} | Reasoning chunks={len(r_chunks)} "
        f"| [DONE]={saw_done} | Text={''.join(c_chunks)[:120]!r}"
    )
    if not saw_done or not (c_chunks or r_chunks):
        print("FAIL: Streaming SSE check failed")
        return 1

    # 5. Optional tool calling
    if test_tools:
        code_tool, body_tool = _request(
            f"{v1}/chat/completions",
            method="POST",
            headers=auth_headers,
            payload={
                "model": target_model,
                "messages": [{"role": "user", "content": "What is the weather in Tokyo? Call the get_weather tool."}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Get current weather for a city.",
                            "parameters": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                                "required": ["city"],
                            },
                        },
                    }
                ],
                "tool_choice": "auto",
                "max_tokens": max_tokens,
                "temperature": 0.0,
            },
            timeout=180,
        )
        print(f"[5] POST /v1/chat/completions (tool calling) -> HTTP {code_tool}")
        if code_tool != 200:
            print(f"FAIL: tool call returned {code_tool}: {body_tool[:300]}")
            return 1
        tool_calls = json.loads(body_tool)["choices"][0]["message"].get("tool_calls")
        print(f"    tool_calls: {json.dumps(tool_calls)}")
        if not tool_calls:
            print("FAIL: Expected non-empty tool_calls")
            return 1

    # 6. Optional vision test
    if test_vision:
        if props_info.get("vision") is False:
            print("[6] Vision test SKIPPED (/props reports vision=False)")
        else:
            png_b64 = make_test_png_base64(64, 64, (230, 30, 30))
            code_vis, body_vis = _request(
                f"{v1}/chat/completions",
                method="POST",
                headers=auth_headers,
                payload={
                    "model": target_model,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "What solid color is this image? Reply with just the color name."},
                                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                            ],
                        }
                    ],
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                },
                timeout=180,
            )
            print(f"[6] POST /v1/chat/completions (vision) -> HTTP {code_vis}")
            if code_vis != 200:
                print(f"FAIL: vision returned {code_vis}: {body_vis[:400]}")
                return 1
            v_msg = json.loads(body_vis)["choices"][0]["message"]
            v_all = (v_msg.get("content") or "") + " " + (v_msg.get("reasoning_content") or "")
            print(f"    Vision reply: {(v_msg.get('content') or '')[:120]!r} | detected_red={'red' in v_all.lower()}")
            if "red" not in v_all.lower():
                print("FAIL: Vision response did not identify red image")
                return 1

    # 7. Optional reasoning_effort test (driven by /props chat_template_caps)
    if test_reasoning:
        levels = props_info.get("reasoning_effort_levels") or []
        if props_info.get("reasoning_effort") is False or not levels:
            if props_info.get("has_reasoning"):
                print("[7] reasoning_effort test SKIPPED (model supports reasoning, but exposes no selectable effort levels)")
            else:
                print("[7] reasoning_effort test SKIPPED (/props reports no reasoning_effort support)")
        else:
            pick = ["low", "high"] if ("low" in levels and "high" in levels) else (levels if len(levels) <= 2 else [levels[0], levels[-1]])
            print(f"[7] Testing reasoning_effort {pick} (supported={levels})...")
            for eff in pick:
                code_eff, body_eff = _request(
                    f"{v1}/chat/completions",
                    method="POST",
                    headers=auth_headers,
                    payload={
                        "model": target_model,
                        "messages": [{"role": "user", "content": "What is 19 * 23? Show briefly."}],
                        "max_tokens": max_tokens,
                        "temperature": 0.0,
                        "reasoning_effort": eff,
                    },
                    timeout=180,
                )
                if code_eff != 200:
                    print(f"FAIL: reasoning_effort={eff} returned {code_eff}: {body_eff[:300]}")
                    return 1
                ej = json.loads(body_eff)
                em = ej["choices"][0]["message"]
                eu = ej.get("usage", {})
                print(
                    f"    effort={eff:<6} -> HTTP 200 | completion_tokens={eu.get('completion_tokens')} "
                    f"| content={(em.get('content') or '')[:80]!r}"
                )

    print("\nALL REQUESTED CHECKS PASSED!")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify OpenAI-compatible Colab llama.cpp endpoint")
    parser.add_argument("--base-url", required=True, help="Base URL (with or without /v1)")
    parser.add_argument("--api-key", required=True, help="Bearer API key (e.g. sk-mycolabai-...)")
    parser.add_argument("--model", default=None, help="Optional model alias override")
    parser.add_argument("--max-tokens", type=int, default=512, help="Max tokens per chat request")
    parser.add_argument("--test-tools", action="store_true", help="Test OpenAI function/tool calling")
    parser.add_argument("--test-vision", action="store_true", help="Test multimodal image_url vision")
    parser.add_argument("--test-reasoning", action="store_true", help="Test reasoning_effort (low vs high)")
    args = parser.parse_args()
    return run_checks(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        max_tokens=args.max_tokens,
        test_tools=args.test_tools,
        test_vision=args.test_vision,
        test_reasoning=args.test_reasoning,
    )


if __name__ == "__main__":
    sys.exit(main())
