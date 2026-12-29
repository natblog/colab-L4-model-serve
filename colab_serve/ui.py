"""Interactive ipywidgets control panel for colab-L4-model-serve."""
from __future__ import annotations

import dataclasses
import json
import os

# MODULAR_IMPORTS_START
from .assets import inspect_hf_repo, list_drive_models, print_hf_repo_listing
from .config import (
    CONTEXT_SIZE_OPTIONS,
    DEFAULT_DRIVE_BIN_DIR,
    DEFAULT_DRIVE_ROOT,
    DEFAULT_PORT,
    DEFAULT_PRESET_KEY,
    MODEL_PRESETS,
    ServerConfig,
    format_ctx_label,
    format_model_caps,
    format_test_cli_oneline,
    generate_api_key,
    parse_ctx_size,
    summarize_model_caps,
)
from .installer import get_gpu_info
from .server import LlamaServerManager, print_client_configs, verify_server
from .tunnel import CloudflareTunnelManager
# MODULAR_IMPORTS_END

def launch_ui(server_mgr: LlamaServerManager, tunnel_mgr: CloudflareTunnelManager):
    import ipywidgets as widgets
    from IPython.display import display, clear_output

    state = {"hf_listing": None, "applying_preset": False}

    banner = widgets.HTML()
    w_cli_box = widgets.Text(value="", description="Test CLI:", layout=widgets.Layout(width="98%"))
    preset_btns_box = widgets.HBox(layout=widgets.Layout(flex_flow="row wrap", margin="0 0 6px 0"))

    def refresh_banner():
        gpu = get_gpu_info()
        vram_txt = f"{gpu.get('mem_used_mib', '?')} / {gpu.get('mem_total_mib', '?')} MiB" if gpu.get("available") else "N/A"
        status_dot = "🟢 RUNNING" if server_mgr.is_running else "🔴 STOPPED"
        alias_txt = server_mgr.config.alias if server_mgr.config else "none"
        key_txt = server_mgr.config.api_key if server_mgr.config else w_api_key.value
        local_root = server_mgr.local_base_url if server_mgr.config else "—"
        local_v1 = f"{local_root}/v1" if local_root.startswith("http") else "—"
        pub = tunnel_mgr.public_url.rstrip("/") if tunnel_mgr.public_url else ""
        pub_root = pub[:-3] if pub.endswith("/v1") else pub
        pub_v1 = (pub_root + "/v1") if pub_root.startswith("https://") else "— (local only)"
        chat_ui_html = (
            f"<a href='{pub_root}' target='_blank' rel='noopener'>{pub_root}</a>"
            if pub_root.startswith("https://")
            else f"<code>{local_root}</code>"
        )
        best_v1 = pub_v1 if pub_v1.startswith("https://") else local_v1
        caps = summarize_model_caps(server_mgr.get_props()) if server_mgr.is_running else {}
        if caps:
            _c_txt, _r_txt = format_model_caps(caps)
            caps_txt = f"{_c_txt} | reasoning: {_r_txt}"
        else:
            caps_txt = "n/a"
        banner.value = (
            f"<div style='padding:10px 14px;border:1px solid #555;border-radius:8px;margin-bottom:6px;font-family:monospace;line-height:1.55;'>"
            f"<b>Colab L4 llama.cpp Control Panel</b> &nbsp;|&nbsp; {status_dot} &nbsp;|&nbsp; "
            f"Model: <b>{alias_txt}</b> &nbsp;|&nbsp; VRAM: <b>{vram_txt}</b><br>"
            f"<b>Chat UI:</b> {chat_ui_html}<br>"
            f"<b>Public /v1:</b> <code>{pub_v1}</code> &nbsp;|&nbsp; <b>Local /v1:</b> <code>{local_v1}</code><br>"
            f"<b>API Key:</b> <code>{key_txt}</code><br>"
            f"<b>Caps:</b> <code>{caps_txt}</code>"
            f"</div>"
        )
        if best_v1.startswith("http"):
            w_cli_box.value = format_test_cli_oneline(best_v1, key_txt, True, True, True)

    # --- Tab 1: Model & Source ---
    w_preset = widgets.Dropdown(options=[(v["label"], k) for k, v in MODEL_PRESETS.items()], value=DEFAULT_PRESET_KEY, description="Preset:", layout=widgets.Layout(width="95%"))
    w_custom_repo = widgets.Text(value="", placeholder="Optional custom org/repo-GGUF", description="Custom Repo:", layout=widgets.Layout(width="95%"))
    w_fetch_hf = widgets.Button(description="Fetch HF Files", button_style="info", icon="cloud-download")
    w_quant = widgets.Dropdown(options=[("Auto 4-bit default", "")], value="", description="Quant:", layout=widgets.Layout(width="95%"))
    w_source = widgets.Dropdown(
        options=[
            ("Download HF -> Colab SSD (default)", "hf_to_colab"),
            ("Copy from Drive -> Colab SSD", "drive_copy_to_colab"),
            ("Load directly from Google Drive", "drive_direct"),
            ("Download HF -> Drive -> Colab SSD", "hf_to_drive_then_colab"),
        ],
        value="hf_to_colab", description="Source:", layout=widgets.Layout(width="95%"),
    )
    w_scan_drive = widgets.Button(description="Scan Drive Cache", icon="folder-open")
    w_drive_list = widgets.Dropdown(options=[("(click Scan Drive Cache)", "")], value="", description="Drive Repo:", layout=widgets.Layout(width="95%"))
    tab_model = widgets.VBox([w_preset, w_custom_repo, widgets.HBox([w_fetch_hf, w_scan_drive]), w_quant, w_source, w_drive_list])

    # --- Tab 2: Companions ---
    w_mmproj = widgets.Dropdown(options=[("None (disabled)", "")], value="", description="mmproj:", layout=widgets.Layout(width="95%"))
    w_mmproj_gpu = widgets.Checkbox(value=True, description="Offload mmproj to GPU (uncheck to save 1.5–3.6 GiB VRAM)")
    w_spec_file = widgets.Dropdown(options=[("None (disabled)", "")], value="", description="Drafter:", layout=widgets.Layout(width="95%"))
    w_spec_type = widgets.Dropdown(options=["auto", "none", "draft-mtp", "draft-dflash", "draft-dspark", "draft"], value="auto", description="Spec Type:", layout=widgets.Layout(width="60%"))
    w_spec_n_max = widgets.IntSlider(value=0, min=0, max=32, step=1, description="n_max (0=auto):", layout=widgets.Layout(width="80%"))
    tab_comp = widgets.VBox([w_mmproj, w_mmproj_gpu, w_spec_file, w_spec_type, w_spec_n_max])

    # --- Tab 3: Server & Cache ---
    w_alias = widgets.Text(value="", placeholder="Auto shortname from preset", description="Alias:", layout=widgets.Layout(width="90%"))
    w_port = widgets.IntText(value=(server_mgr.config.port if server_mgr.config else DEFAULT_PORT), description="Port:")
    w_ctx = widgets.Dropdown(options=CONTEXT_SIZE_OPTIONS, value="131072 (128k)", description="Context:")
    w_kv = widgets.Dropdown(options=["f16", "q8_0", "q4_0"], value="q8_0", description="KV Cache:")
    w_fa = widgets.Dropdown(options=["on", "off", "auto"], value="on", description="Flash Attn:")
    w_ngl = widgets.IntText(value=999, description="GPU Layers:")
    w_reuse = widgets.IntText(value=256, description="Cache Reuse:")
    w_par = widgets.IntSlider(value=1, min=1, max=8, description="Slots (-np):")
    w_effort = widgets.Dropdown(options=["default", "minimal", "low", "medium", "high", "xhigh", "max"], value="default", description="Effort:")
    w_batch = widgets.IntText(value=2048, description="Batch (-b):")
    w_ubatch = widgets.IntText(value=512, description="uBatch (-ub):")
    w_jinja = widgets.Checkbox(value=True, description="Enable --jinja")
    w_extra = widgets.Text(value="", placeholder="Extra raw llama-server args", description="Extra Args:", layout=widgets.Layout(width="95%"))
    w_use_gdrive = widgets.Checkbox(value=False, description="Use Google Drive")
    w_use_dcache = widgets.Checkbox(value=False, description="Use Drive llama.cpp cache")
    w_upload_dcache = widgets.Checkbox(value=False, description="Upload llama.cpp build to Drive")
    w_drive_root = widgets.Text(value=DEFAULT_DRIVE_ROOT, description="Drive Root:", layout=widgets.Layout(width="95%"))
    w_drive_bin = widgets.Text(value=DEFAULT_DRIVE_BIN_DIR, description="Bin Cache:", layout=widgets.Layout(width="95%"))
    tab_server = widgets.VBox([
        w_alias, widgets.HBox([w_port, w_ctx, w_kv]),
        widgets.HBox([w_fa, w_ngl, w_reuse, w_effort]),
        widgets.HBox([w_par, w_batch, w_ubatch, w_jinja]), w_extra,
        widgets.HTML("<hr style='margin:6px 0;'>"),
        widgets.HBox([w_use_gdrive, w_use_dcache, w_upload_dcache]),
        w_drive_root, w_drive_bin,
    ])

    # --- Tab 4: Public & Clients ---
    w_enable_cf = widgets.Checkbox(value=True, description="Enable Cloudflare Tunnel (auto-start with model)")
    w_api_key = widgets.Text(value=(server_mgr.config.api_key if server_mgr.config else generate_api_key()), description="API Key:", layout=widgets.Layout(width="82%"))
    w_regen_key = widgets.Button(description="Regenerate", icon="refresh")
    w_cf_token = widgets.Password(value="", placeholder="Optional Named Tunnel Token", description="CF Token:", layout=widgets.Layout(width="95%"))
    w_chat_ui = widgets.Text(value=(tunnel_mgr.public_url.rstrip("/")[:-3] if tunnel_mgr.public_url.rstrip("/").endswith("/v1") else tunnel_mgr.public_url.rstrip("/")) if tunnel_mgr.public_url.startswith("https://") else "", description="Chat UI:", disabled=True, layout=widgets.Layout(width="95%"))
    w_pub_url = widgets.Text(value=(tunnel_mgr.public_url + "/v1" if tunnel_mgr.public_url.startswith("https://") else ""), description="Public /v1:", disabled=True, layout=widgets.Layout(width="95%"))
    w_btn_clients = widgets.Button(description="Print Client Snippets", button_style="info", icon="code")
    tab_public = widgets.VBox([w_enable_cf, widgets.HBox([w_api_key, w_regen_key]), w_cf_token, w_chat_ui, w_pub_url, w_btn_clients])

    tabs = widgets.Tab(children=[tab_model, tab_comp, tab_server, tab_public])
    tabs.set_title(0, "1. Model & Source")
    tabs.set_title(1, "2. Companions")
    tabs.set_title(2, "3. Server & Cache")
    tabs.set_title(3, "4. Public & Clients")

    b_status = widgets.Button(description="Status", icon="id-card")
    b_full_status = widgets.Button(description="Full Status", icon="info-circle")
    b_verify = widgets.Button(description="Verify", icon="check")
    b_bench = widgets.Button(description="Benchmark", button_style="primary", icon="tachometer")
    b_switch = widgets.Button(description="Switch Model", button_style="success", icon="play", tooltip="Start server (if stopped) or hot-swap to selected model")
    b_preview = widgets.Button(description="Preview Config", icon="eye")
    b_start_tunnel = widgets.Button(description="Start Tunnel", button_style="warning", icon="globe")
    b_stop_tunnel = widgets.Button(description="Stop Tunnel", icon="times")
    b_client_connect = widgets.Button(description="Client Connect", button_style="info", icon="code")
    b_stop_srv = widgets.Button(description="Stop Llama", button_style="danger", icon="pause")
    b_stop_all = widgets.Button(description="Stop All", button_style="danger", icon="stop")
    b_logs = widgets.Button(description="Logs", icon="file-text")

    action_bar = widgets.HBox([
        b_status, b_full_status, b_verify, b_bench, b_switch, b_preview,
        b_start_tunnel, b_stop_tunnel, b_client_connect,
        b_stop_srv, b_stop_all, b_logs,
    ], layout=widgets.Layout(flex_flow="row wrap"))
    out = widgets.Output(layout=widgets.Layout(border="1px solid #444", padding="8px", max_height="380px", overflow_y="auto"))

    def apply_preset_to_widgets(preset_key: str, quiet: bool = False):
        if state["applying_preset"] or preset_key not in MODEL_PRESETS:
            return
        state["applying_preset"] = True
        try:
            p = MODEL_PRESETS[preset_key]
            w_preset.value = preset_key
            w_custom_repo.value = ""
            w_alias.value = p["alias"]
            w_quant.options = [(p["model_file"], p["model_file"]), ("Auto 4-bit default", "")]
            w_quant.value = p["model_file"]
            mm = p.get("mmproj_file", "")
            w_mmproj.options = ([(mm, mm)] if mm else []) + [("None (disabled)", "")]
            w_mmproj.value = mm
            w_mmproj_gpu.value = bool(p.get("mmproj_offload_gpu", True))
            sp = p.get("speculative_file", "")
            w_spec_file.options = ([(sp, sp)] if sp else []) + [("None (disabled)", "")]
            w_spec_file.value = sp
            w_spec_type.value = p["speculative_type"]
            w_spec_n_max.value = int(p["spec_draft_n_max"])
            w_ctx.value = format_ctx_label(int(p["ctx_size"]))
            w_kv.value = p["kv_cache_k"]
            w_reuse.value = int(p.get("cache_reuse", 256))
            w_effort.value = p.get("reasoning_effort", "default")
            if not quiet:
                with out:
                    clear_output(wait=True)
                    print(f"Applied preset: {preset_key} (alias={p['alias']}) -> ctx={p['ctx_size']} kv={p['kv_cache_k']} reuse={w_reuse.value}")
        finally:
            state["applying_preset"] = False

    w_preset.observe(lambda change: apply_preset_to_widgets(change["new"]) if change.get("new") else None, names="value")

    for key in MODEL_PRESETS:
        btn = widgets.Button(description=key, button_style="info", layout=widgets.Layout(width="auto"))
        btn.on_click(lambda _, k=key: apply_preset_to_widgets(k))
        preset_btns_box.children = tuple(list(preset_btns_box.children) + [btn])

    def build_cfg() -> ServerConfig:
        repo = w_custom_repo.value.strip() or MODEL_PRESETS[w_preset.value]["repo_id"]
        return ServerConfig(
            repo_id=repo, model_file=w_quant.value, model_source=w_source.value,
            drive_root=w_drive_root.value.strip() or DEFAULT_DRIVE_ROOT, use_gdrive=w_use_gdrive.value, skip_prompt=True,
            mmproj_file=w_mmproj.value, mmproj_offload_gpu=w_mmproj_gpu.value,
            speculative_file=w_spec_file.value, speculative_type=w_spec_type.value, spec_draft_n_max=w_spec_n_max.value,
            alias=w_alias.value.strip(), port=w_port.value, api_key=w_api_key.value.strip() or generate_api_key(),
            ctx_size=parse_ctx_size(w_ctx.value), gpu_layers=w_ngl.value, flash_attn=w_fa.value,
            kv_cache_k=w_kv.value, kv_cache_v=w_kv.value, parallel=w_par.value, cache_reuse=w_reuse.value,
            reasoning_effort=w_effort.value, enable_jinja=w_jinja.value, batch_size=w_batch.value, ubatch_size=w_ubatch.value,
            extra_args=w_extra.value, use_drive_llama_cache=w_use_dcache.value, upload_llama_to_drive=w_upload_dcache.value,
            drive_bin_dir=w_drive_bin.value.strip() or DEFAULT_DRIVE_BIN_DIR, enable_cloudflare=w_enable_cf.value, cf_tunnel_token=w_cf_token.value.strip(),
        )

    def _run(fn):
        with out:
            clear_output(wait=True)
            try:
                fn()
            except Exception as exc:
                print(f"[ERROR] {exc}")
            try:
                refresh_banner()
                _pub_r = tunnel_mgr.public_url.rstrip("/")
                _pub_r = _pub_r[:-3] if _pub_r.endswith("/v1") else _pub_r
                w_chat_ui.value = _pub_r if _pub_r.startswith("https://") else ""
                w_pub_url.value = (_pub_r + "/v1") if _pub_r.startswith("https://") else ""
            except Exception as exc:
                print(f"[WARN] Banner refresh error: {exc}")

    def on_fetch_hf(_):
        def _do():
            repo = w_custom_repo.value.strip() or MODEL_PRESETS[w_preset.value]["repo_id"]
            listing = inspect_hf_repo(repo)
            state["hf_listing"] = listing
            cats, dq = listing["categories"], listing["default_quant"]
            w_quant.options = [("Auto 4-bit default", "")] + [(f"{i['quant']} | {i['size_gib']:.2f} GiB | L4:{i['fit']} | {i['path']}", i["path"]) for i in cats["main"]]
            w_quant.value = dq["path"] if dq else ""
            w_mmproj.options = [("None (disabled)", "")] + [(f"{m['size_gib']:.2f} GiB | {m['path']}", m["path"]) for m in cats["mmproj"]]
            w_spec_file.options = [("None (disabled)", "")] + [(f"[{cat}] {s['size_gib']:.2f} GiB | {s['path']}", s["path"]) for cat in ("mtp", "dflash", "dspark", "draft") for s in cats[cat]]
            print_hf_repo_listing(listing, show_all_quants=True)
        _run(_do)

    def on_switch(_):
        def _do():
            cfg = build_cfg()
            if (cfg.use_gdrive or cfg.model_source != "hf_to_colab") and not os.path.isdir("/content/drive/MyDrive"):
                from google.colab import drive
                drive.mount("/content/drive")
            server_mgr.swap_model(cfg) if server_mgr.is_running else server_mgr.start(cfg)
            if cfg.enable_cloudflare and not tunnel_mgr.is_running:
                tunnel_mgr.start(port=server_mgr.config.port, token=cfg.cf_tunnel_token)
            print()
            server_mgr.print_connection_card(public_url=tunnel_mgr.public_url)
        _run(_do)

    def on_start_tunnel(_):
        def _do():
            if not server_mgr.is_running:
                raise RuntimeError("Start llama-server before opening the Cloudflare tunnel.")
            url = tunnel_mgr.start(port=(server_mgr.config.port if server_mgr.config else w_port.value), token=w_cf_token.value.strip())
            print()
            server_mgr.print_connection_card(public_url=url)
        _run(_do)

    def on_stop_tunnel(_):
        def _do():
            tunnel_mgr.stop()
            print()
            server_mgr.print_connection_card(public_url=tunnel_mgr.public_url)
        _run(_do)

    def on_print_clients(_):
        _run(lambda: print_client_configs(
            tunnel_mgr.public_url or server_mgr.local_base_url,
            w_api_key.value.strip(),
            server_mgr.config.alias if server_mgr.config else (w_alias.value.strip() or w_preset.value),
        ))

    w_fetch_hf.on_click(on_fetch_hf)
    w_scan_drive.on_click(lambda _: _run(lambda: print(f"Found {len(list_drive_models(w_drive_root.value.strip() or DEFAULT_DRIVE_ROOT))} repos in Google Drive.")))
    w_regen_key.on_click(lambda _: (setattr(w_api_key, "value", generate_api_key()), refresh_banner()))
    w_btn_clients.on_click(on_print_clients)
    b_status.on_click(lambda _: _run(lambda: server_mgr.print_connection_card(public_url=tunnel_mgr.public_url)))
    b_full_status.on_click(lambda _: _run(lambda: server_mgr.status(public_url=tunnel_mgr.public_url)))
    b_verify.on_click(lambda _: _run(lambda: verify_server(server_mgr, tunnel_mgr, use_public_cf=False, test_streaming=True)))
    b_bench.on_click(lambda _: _run(lambda: server_mgr.benchmark(max_tokens=128, runs=2)))
    b_switch.on_click(on_switch)
    b_preview.on_click(lambda _: _run(lambda: print(json.dumps(dataclasses.asdict(build_cfg()), indent=2))))
    b_start_tunnel.on_click(on_start_tunnel)
    b_stop_tunnel.on_click(on_stop_tunnel)
    b_client_connect.on_click(on_print_clients)
    b_stop_srv.on_click(lambda _: _run(lambda: (server_mgr.stop(wait_vram=True), server_mgr.print_connection_card(public_url=tunnel_mgr.public_url))))
    b_stop_all.on_click(lambda _: _run(lambda: (server_mgr.stop(wait_vram=True), tunnel_mgr.stop(), server_mgr.print_connection_card(public_url=tunnel_mgr.public_url))))
    b_logs.on_click(lambda _: _run(lambda: server_mgr.tail_logs(60)))

    initial_preset = (
        server_mgr.config.alias
        if (server_mgr.config and server_mgr.config.alias in MODEL_PRESETS)
        else DEFAULT_PRESET_KEY
    )
    apply_preset_to_widgets(initial_preset, quiet=True)
    refresh_banner()
    root = widgets.VBox([banner, w_cli_box, preset_btns_box, tabs, action_bar, out])
    display(root)
    return root
