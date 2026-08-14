# Anima LoRA 28→40 批量转换器（ForgeNeo 扩展）

把 **28 层 Anima LoRA** 的键名重映射为 **40 层** 结构并批量保存到 ForgeNeo 的 `models/Lora` 文件夹。
映射规范与 [ComfyUI-Anima-28to40-Lora-Converter](https://github.com/R0smontis/ComfyUI-Anima-28to40-Lora-Converter) 完全一致：
插入层位置 2, 5, 8, 11, 14, 17, 21, 24, 27, 30, 33, 36 **不复制权重**（示例 0→0、2→3、14→20、27→39）。

## 与 ForgeNeo 内置重映射的区别

ForgeNeo 加载 Anima LoRA 时会自动把 28 层映射到 40 层，但：

- 只支持 `lora_unet_blocks_N_*` 一种键名；`diffusion_model.blocks.N.*`、`net.blocks.N.*` 的 LoRA 会直接错位加载
- 内置映射用「最近邻复制」填充插入层（如新第 2 层复制旧第 1 层权重），与本转换器的「插入层留空」语义不同，两种工具混用同一批 LoRA 时出图会有差异

本扩展离线性地按统一规范转换并落盘，转换结果可同时用于 ForgeNeo 和 ComfyUI。

最简单的方式：ForgeNeo「扩展」标签页 →「可下载」列表里搜索 `anima-lora-28to40-converter` 安装。

也可以手动把本目录放到 `extensions` 文件夹：

```
extensions/
└── sd-webui-anima-lora-28to40-converter/   ← 本目录
    ├── converter.py
    ├── remap_lora_28_to_40.py
    └── scripts/anima_lora_converter.py
```

重启 WebUI 后，界面顶部出现「**Anima LoRA 28→40**」标签页。无额外 Python 依赖。

## 用法

1. 把 28 层 Anima LoRA 放进 `models/Lora`（任意子文件夹，例如 `anima/`）
2. 打开「Anima LoRA 28→40」标签页
3. 选择源文件夹 → 点「刷新文件列表」→ 勾选要转换的文件
4. 按需修改输出子文件夹（默认 `anima_40`）、名称后缀（默认 `_40`）、输出键名格式
5. 点「开始批量转换」，结果逐文件显示在下方

### 输出键名格式

| 值 | 说明 |
| --- | --- |
| `preserve` | 保持源命名（推荐，与 ComfyUI 转换器一致） |
| `diffusion_model` | 转为 `diffusion_model.blocks.N.*`（ForgeNeo diffusers 风格） |
| `lora_unet` | 转为 `lora_unet_blocks_N_*`（ForgeNeo / A1111 风格） |

### 其他行为

- 输出保留源文件的相对子目录结构，文件名追加后缀，统一 `.safetensors`
- 元数据原样保留并追加 `ss_anima_remap = "28to40"` 标记
- 目标已存在且未勾选「覆盖」→ 跳过并记入结果；不同源映射到同一目标 → 报错
- 已是 40 层的 LoRA 会被识别并拒绝二次转换
- CLIP / Qwen3 文本编码器键（`lora_te_*`、`qwen3_06b.*`）原样透传

### API

```
POST /anima-lora-converter/convert
{"files": ["anima/foo.safetensors"], "output_subfolder": "anima_40",
 "name_suffix": "_40", "output_format": "preserve", "overwrite": false}
→ {"converted": [...], "skipped": [[name, reason]], "errors": [[name, reason]]}
```

### 环境变量

- `FORGENEO_LORA_DIR`：覆盖 `models/Lora` 路径（例如指向 ComfyUI 的 `models/loras` 共享目录）

## 测试

```bash
python -m unittest discover -s tests -v
```

## License

MIT
