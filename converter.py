"""ForgeNeo 扩展核心：批量把 Anima 28 层 LoRA 转换为 40 层并写入 models/Lora。

- 扫描 ForgeNeo 的 models/Lora（可用环境变量 FORGENEO_LORA_DIR 覆盖，便于测试与共享目录）
- 键名映射规范与 ComfyUI-Anima-28to40-Lora-Converter 完全一致
  （插入层 2/5/8/11/14/17/21/24/27/30/33/36 不复制权重；示例 0→0、2→3、14→20、27→39）
- 可选输出键名家族：
    preserve         保持源命名
    diffusion_model  转为 diffusion_model.blocks.N.*（ForgeNeo diffusers 风格）
    lora_unet        转为 lora_unet_blocks_N_*（ForgeNeo / A1111 风格）
- 元数据保留并追加 ss_anima_remap=28to40 标记
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import safetensors.torch

from remap_lora_28_to_40 import LoraRemapError, find_main_block, remap_lora_state_dict

SUPPORTED_EXTENSIONS = (".safetensors", ".sft", ".ckpt", ".pt")
METADATA_MARKER = "ss_anima_remap"
METADATA_MARKER_VALUE = "28to40"
OUTPUT_FORMATS = ("preserve", "diffusion_model", "lora_unet")

# lora_unet 家族：blocks_N_<下划线路径>.lora_down.weight / .alpha
# 点分家族（diffusion_model/net）：blocks.N.<点路径>.lora_A.weight / .alpha
_TAIL_RE = re.compile(
    r"^(?P<path>.+?)(?P<tail>\.lora_[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)+|\.alpha)$"
)

# Anima diffusers 模块名词汇：用于把 lora_unet_blocks_N_<下划线路径> 还原为
# diffusion_model.blocks.N.<点路径>（下划线→点不可盲目替换，self_attn 等是完整模块名）。
_ANIMA_VOCAB = (
    "adaln_modulation_cross_attn",
    "adaln_modulation_mlp",
    "adaln_modulation_self_attn",
    "cross_attn",
    "k_proj",
    "layer1",
    "layer2",
    "mlp",
    "output_proj",
    "proj_in",
    "proj_out",
    "q_proj",
    "self_attn",
    "v_proj",
    "fc1",
    "fc2",
    "norm",
    "norm1",
    "norm2",
    "scale",
    "attn",
    "layer",
)


class ConverterError(ValueError):
    """转换失败（单文件原因会记入报告）。"""


def lora_root() -> Path:
    """ForgeNeo 的 models/Lora 目录。"""
    override = os.environ.get("FORGENEO_LORA_DIR")
    if override:
        return Path(override).resolve()
    try:
        from modules import paths_internal  # type: ignore

        return (Path(paths_internal.models_path) / "Lora").resolve()
    except Exception:
        return Path("models/Lora").resolve()


def list_folders() -> list[str]:
    """models/Lora 下的子文件夹（含根目录 ""）。"""
    root = lora_root()
    if not root.is_dir():
        return [""]
    folders = [""]
    for path in sorted(root.rglob("*")):
        if path.is_dir():
            rel = str(path.relative_to(root)).replace("\\", "/")
            folders.append(rel)
    return folders


def list_files(folder: str = "", output_subfolder: str = "") -> list[str]:
    """递归列出所选文件夹内的模型文件，返回相对 models/Lora 的路径。"""
    root = lora_root()
    base = (root / folder).resolve() if folder else root
    if not base.is_dir():
        return []
    exclude_prefix = (
        f"{output_subfolder.strip('/')}/" if output_subfolder.strip("/") else None
    )
    result = []
    for path in sorted(base.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        rel = str(path.relative_to(root)).replace("\\", "/")
        if exclude_prefix and (rel == exclude_prefix[:-1] or rel.startswith(exclude_prefix)):
            continue
        result.append(rel)
    return result


def _split_key_family(key: str) -> tuple[str, int, str, str]:
    """拆解主干键：返回 (源家族, 层索引, 路径部分, 尾部)。

    层索引是键里当前写的数字（重映射后即 40 层索引）。路径部分为
    lora_unet 家族的下划线路径或点分家族的点路径；尾部如 .lora_A.weight/.alpha。
    """
    match, index = find_main_block(key)
    if match is None or index is None:
        raise ConverterError(f"无法识别主干层：{key!r}")
    prefix = match.group("prefix")
    if prefix == "lora_unet_blocks_":
        family = "lora_unet"
    elif "diffusion_model" in prefix:
        family = "diffusion_model"
    elif "net" in prefix:
        family = "net"
    else:
        raise ConverterError(f"无法识别键名家族：{key!r}")
    rest = key[match.end("suffix"):]
    tail_match = _TAIL_RE.match(rest)
    if tail_match is None:
        raise ConverterError(f"无法拆解键名结构（缺少 .lora_*/.alpha 尾部）：{key!r}")
    return family, index, tail_match.group("path"), tail_match.group("tail")


def _segment_underscored_path(body: str) -> str | None:
    """把下划线路径按词汇贪心切分为点路径；无法切分返回 None。"""
    tokens: list[str] = []
    rest = body
    while rest:
        if rest.isdigit():
            tokens.append(rest)
            rest = ""
            break
        hit = None
        for token in sorted(_ANIMA_VOCAB, key=len, reverse=True):
            if rest.startswith(token + "_") or rest == token:
                hit = token
                break
        if hit is None:
            return None
        tokens.append(hit)
        rest = rest[len(hit) + 1:] if rest != hit else ""
    return ".".join(tokens)


def rewrite_family_key(key: str, target_format: str) -> str:
    """把单个键改写为目标家族命名；非主干键原样返回。"""
    match, index = find_main_block(key)
    if match is None or index is None:
        return key
    family, index, path, tail = _split_key_family(key)
    if target_format == "preserve":
        return key
    if target_format == "lora_unet":
        if family == "lora_unet":
            return key
        # 点路径 → 下划线路径（与 ForgeNeO/ComfyUI 的 lora_unet 命名约定一致，有损但规范）
        return f"lora_unet_blocks_{index}_{path.replace('.', '_')}{tail}"
    if target_format == "diffusion_model":
        if family == "diffusion_model":
            return key
        if family == "lora_unet":
            dotted = _segment_underscored_path(path)
            if dotted is None:
                raise ConverterError(
                    f"无法把下划线路径还原为点路径（缺少模块词汇）：{key!r}"
                )
            path = dotted
        return f"diffusion_model.blocks.{index}.{path}{tail}"
    raise ConverterError(f"不支持的目标键名格式：{target_format!r}")


def convert_output_format(state_dict: dict[str, Any], target_format: str) -> dict[str, Any]:
    """整体转换键名家族；重名冲突时抛出错误。"""
    if target_format == "preserve":
        return state_dict
    if target_format not in OUTPUT_FORMATS:
        raise ConverterError(f"不支持的目标键名格式：{target_format!r}")
    out: dict[str, Any] = {}
    collisions: list[str] = []
    for key, value in state_dict.items():
        new_key = rewrite_family_key(key, target_format)
        if new_key in out:
            collisions.append(new_key)
            continue
        out[new_key] = value
    if collisions:
        preview = "\n  ".join(collisions[:20])
        raise ConverterError(f"改写键名后发生冲突：\n  {preview}")
    return out


def _load_torch_file(path: Path) -> tuple[dict[str, Any], dict[str, str] | None]:
    try:
        loaded = safetensors.torch.load_file(str(path))
    except Exception:
        # 兼容 .pt/.ckpt：交给 torch（WebUI 环境必有 torch）
        import torch  # type: ignore

        checkpoint = torch.load(str(path), map_location="cpu", weights_only=True)
        state_dict = (
            checkpoint.get("state_dict", checkpoint)
            if isinstance(checkpoint, dict)
            else checkpoint
        )
        if isinstance(state_dict, dict):
            return dict(state_dict), None
        raise ConverterError(f"加载结果不是 state dict：{type(checkpoint).__name__}")

    # safetensors 不随张量返回元数据，这里单独读 header
    try:
        with open(path, "rb") as file:
            import json
            import struct

            length = struct.unpack("<Q", file.read(8))[0]
            header = json.loads(file.read(length).decode("utf-8"))
        raw_meta = header.get("__metadata__") or {}
    except Exception:
        raw_meta = {}
    return dict(loaded), {str(k): str(v) for k, v in raw_meta.items()} or None


def _sanitize_suffix(suffix: str) -> str:
    return re.sub(r'[<>:"|?*\\/]+', "_", suffix).strip(" .")


def target_relative_path(source_rel: str, output_subfolder: str, name_suffix: str) -> str:
    """输出相对路径：保留源相对子目录，追加后缀，统一 .safetensors。"""
    rel = Path(source_rel.replace("\\", "/"))
    stem = rel.stem
    if name_suffix and not stem.endswith(name_suffix):
        stem = f"{stem}{name_suffix}"
    return str(Path(output_subfolder) / rel.parent / f"{stem}.safetensors").replace("\\", "/")


def convert_files(
    file_relpaths: list[str],
    output_subfolder: str = "anima_40",
    name_suffix: str = "_40",
    output_format: str = "preserve",
    overwrite: bool = False,
) -> dict[str, Any]:
    """批量转换。返回 {converted, skipped, errors} 三个列表；不抛出批次级异常。"""
    root = lora_root()
    suffix = _sanitize_suffix(name_suffix)
    if output_subfolder.strip("/") in ("", "."):
        raise ConverterError("输出子文件夹不能为空或根目录")
    out_root = (root / output_subfolder).resolve()
    del out_root  # 仅作校验，实际写入用 root / target_rel

    converted: list[str] = []
    skipped: list[tuple[str, str]] = []
    errors: list[tuple[str, str]] = []
    seen_targets: dict[Path, str] = {}

    for name in file_relpaths:
        rel = str(Path(name.replace("\\", "/")))
        if ".." in Path(rel).parts or Path(rel).is_absolute():
            errors.append((name, "路径非法（不允许绝对路径或 ..）"))
            continue
        source = (root / rel).resolve()
        if not source.is_file():
            errors.append((name, "源文件不存在"))
            continue

        target_rel = target_relative_path(rel, output_subfolder, suffix)
        target = (root / target_rel).resolve()
        if target == source:
            errors.append((name, "输出路径与源文件相同（请修改输出子文件夹或后缀）"))
            continue
        if target in seen_targets:
            errors.append((name, f"输出目标 {target_rel} 与 {seen_targets[target]} 冲突"))
            continue
        seen_targets[target] = name
        if target.exists() and not overwrite:
            skipped.append((name, "目标文件已存在（勾选覆盖可重写）"))
            continue

        try:
            state_dict, metadata = _load_torch_file(source)
            if not isinstance(state_dict, dict) or not state_dict:
                raise ConverterError("空文件或不是 state dict")
            remapped = remap_lora_state_dict(state_dict, source_name=name)
            remapped = convert_output_format(remapped, output_format)
        except (LoraRemapError, ConverterError, OSError, ValueError) as error:
            errors.append((name, f"加载或映射失败：{error}"))
            continue

        metadata_out = dict(metadata) if metadata else {}
        metadata_out.setdefault(METADATA_MARKER, METADATA_MARKER_VALUE)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            safetensors.torch.save_file(remapped, str(target), metadata=metadata_out)
        except Exception as error:
            errors.append((name, f"写入失败：{error}"))
            continue
        converted.append(f"{name} → {target_rel}")

    return {"converted": converted, "skipped": skipped, "errors": errors}


def format_report(result: dict[str, Any]) -> str:
    lines = [
        "Anima 28→40 批量转换完成",
        f"成功: {len(result['converted'])} | 跳过: {len(result['skipped'])} | 失败: {len(result['errors'])}",
    ]
    for line in result["converted"]:
        lines.append(f"[成功] {line}")
    for name, reason in result["skipped"]:
        lines.append(f"[跳过] {name}: {reason}")
    for name, reason in result["errors"]:
        lines.append(f"[失败] {name}: {reason}")
    return "\n".join(lines)
