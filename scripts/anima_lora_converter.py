"""ForgeNeo 扩展：Anima LoRA 28→40 批量转换器。

提供两个入口：
- UI：新增「Anima LoRA 28→40」标签页
- API：POST /anima-lora-converter/convert
  {"files": ["anima/foo.safetensors"], "output_subfolder": "anima_40",
   "name_suffix": "_40", "output_format": "preserve", "overwrite": false}
"""

from __future__ import annotations

import gradio as gr

from modules import script_callbacks  # noqa: E402 (WebUI 环境)
import converter  # noqa: E402


def on_refresh(folder: str, output_subfolder: str):
    files = converter.list_files(folder, output_subfolder)
    if not files:
        return gr.update(choices=[], value=[]), "（该文件夹下没有模型文件）"
    return gr.update(choices=files, value=[]), f"共 {len(files)} 个文件，勾选后点击开始转换"


def on_convert(folder, files, output_subfolder, name_suffix, output_format, overwrite, progress=gr.Progress()):
    if not files:
        return "请先勾选要转换的文件（或先点刷新文件列表）"
    if output_format not in converter.OUTPUT_FORMATS:
        return f"无效的输出键名格式：{output_format!r}（可选 {', '.join(converter.OUTPUT_FORMATS)}）"

    total = len(files)
    report = {"converted": [], "skipped": [], "errors": []}
    for i, name in enumerate(files):
        progress((i + 1) / total, desc=f"转换中 {name}")
        step = converter.convert_files(
            [name], output_subfolder, name_suffix, output_format, overwrite
        )
        report["converted"].extend(step["converted"])
        report["skipped"].extend(step["skipped"])
        report["errors"].extend(step["errors"])
    return converter.format_report(report)


def on_ui_tabs():
    with gr.Blocks(analytics_enabled=False) as tab:
        with gr.Row():
            with gr.Column(scale=2):
                folder = gr.Dropdown(
                    label="源文件夹（models/Lora 下的子文件夹）",
                    choices=converter.list_folders(),
                    value="",
                )
                refresh = gr.Button("刷新文件列表", variant="secondary")
                files = gr.CheckboxGroup(label="文件（递归列出，可多选）", choices=[], value=[])
                file_hint = gr.Markdown("")
            with gr.Column(scale=1):
                output_subfolder = gr.Textbox(label="输出子文件夹", value="anima_40")
                name_suffix = gr.Textbox(label="名称后缀", value="_40")
                output_format = gr.Dropdown(
                    label="输出键名格式",
                    choices=list(converter.OUTPUT_FORMATS),
                    value="preserve",
                    info="preserve=保持原样；diffusion_model=diffusion_model.blocks.N.*；lora_unet=lora_unet_blocks_N_*",
                )
                overwrite = gr.Checkbox(label="覆盖已存在的目标文件", value=False)
                convert_btn = gr.Button("开始批量转换", variant="primary")
        result = gr.Textbox(label="结果", lines=14, max_lines=30, interactive=False)

        refresh.click(on_refresh, inputs=[folder, output_subfolder], outputs=[files, file_hint])
        convert_btn.click(
            on_convert,
            inputs=[folder, files, output_subfolder, name_suffix, output_format, overwrite],
            outputs=[result],
        )

    return [(tab, "Anima LoRA 28→40", "anima_lora_28to40_converter_tab")]


def on_app_started(_demo, app):
    try:
        from modules.api.api import api

        async def api_convert(request_data: dict):
            files = request_data.get("files") or []
            output_subfolder = request_data.get("output_subfolder", "anima_40")
            name_suffix = request_data.get("name_suffix", "_40")
            output_format = request_data.get("output_format", "preserve")
            overwrite = bool(request_data.get("overwrite", False))
            if not isinstance(files, list) or not all(isinstance(f, str) for f in files):
                return {"error": "files 必须是字符串数组"}
            if output_format not in converter.OUTPUT_FORMATS:
                return {"error": f"无效的输出键名格式：{output_format!r}"}
            report = {"converted": [], "skipped": [], "errors": []}
            for name in files:
                step = converter.convert_files(
                    [name], output_subfolder, name_suffix, output_format, overwrite
                )
                report["converted"].extend(step["converted"])
                report["skipped"].extend(step["skipped"])
                report["errors"].extend(step["errors"])
            return report

        api.app.add_api_route(
            "/anima-lora-converter/convert", api_convert, methods=["POST"]
        )
    except Exception:
        pass


script_callbacks.on_ui_tabs(on_ui_tabs)
script_callbacks.on_app_started(on_app_started)
