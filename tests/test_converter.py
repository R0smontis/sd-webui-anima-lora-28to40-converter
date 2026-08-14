from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

import converter  # noqa: E402
from remap_lora_28_to_40 import LoraRemapError, remap_lora_state_dict  # noqa: E402

import safetensors.torch  # noqa: E402

ANIMA_STATE = {
    f"lora_unet_blocks_{index}_self_attn_q_proj.lora_down.weight": torch.ones((8, 16)) * index
    for index in range(28)
}
ANIMA_STATE["lora_unet_blocks_0_cross_attn_k_proj.alpha"] = torch.tensor(4.0)
ANIMA_STATE["lora_te_text_model_encoder_layers_0_mlp_fc1.lora_down.weight"] = torch.ones((8, 16))


class FamilyRewriteTests(unittest.TestCase):
    def test_lora_unet_to_diffusion_model(self):
        self.assertEqual(
            converter.rewrite_family_key(
                "lora_unet_blocks_14_self_attn_q_proj.lora_down.weight", "diffusion_model"
            ),
            "diffusion_model.blocks.14.self_attn.q_proj.lora_down.weight",
        )

    def test_diffusion_model_to_lora_unet(self):
        self.assertEqual(
            converter.rewrite_family_key(
                "diffusion_model.blocks.14.self_attn.q_proj.lora_A.weight", "lora_unet"
            ),
            "lora_unet_blocks_14_self_attn_q_proj.lora_A.weight",
        )

    def test_net_to_diffusion_model(self):
        self.assertEqual(
            converter.rewrite_family_key(
                "net.blocks.14.self_attn.output_proj.lora_A.weight", "diffusion_model"
            ),
            "diffusion_model.blocks.14.self_attn.output_proj.lora_A.weight",
        )

    def test_alpha_tail_rewrites(self):
        self.assertEqual(
            converter.rewrite_family_key(
                "lora_unet_blocks_0_cross_attn_k_proj.alpha", "diffusion_model"
            ),
            "diffusion_model.blocks.0.cross_attn.k_proj.alpha",
        )

    def test_preserve_and_clip_keys_untouched(self):
        clip_keys = (
            "lora_te_text_model_encoder_layers_0_mlp_fc1.lora_down.weight",
            "qwen3_06b.llm_adapter.0.weight",
        )
        main_key = "lora_unet_blocks_14_self_attn_q_proj.lora_down.weight"
        # 非主干键：任何目标格式下都原样保留
        for key in clip_keys:
            self.assertEqual(converter.rewrite_family_key(key, "preserve"), key)
            self.assertEqual(converter.rewrite_family_key(key, "diffusion_model"), key)
            self.assertEqual(converter.rewrite_family_key(key, "lora_unet"), key)
        # preserve 下主干键也不动
        self.assertEqual(converter.rewrite_family_key(main_key, "preserve"), main_key)

    def test_rewrite_collision_raises(self):
        state = {
            "diffusion_model.blocks.0.cross_attn.k_proj.lora_A.weight": torch.ones((4, 4)),
            "net.blocks.0.cross_attn.k_proj.lora_A.weight": torch.ones((4, 4)),
        }
        with self.assertRaisesRegex(converter.ConverterError, "冲突"):
            converter.convert_output_format(state, "lora_unet")

class EngineTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.temp_dir.name)
        os.environ["FORGENEO_LORA_DIR"] = str(self.root)
        (self.root / "anima" / "sub").mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        os.environ.pop("FORGENEO_LORA_DIR", None)
        self.temp_dir.cleanup()

    def write_lora(self, rel_name: str, state=None, metadata=None):
        path = self.root / rel_name
        path.parent.mkdir(parents=True, exist_ok=True)
        safetensors.torch.save_file(
            state if state is not None else dict(ANIMA_STATE), str(path),
            metadata=metadata or {"ss_sd_model_name": "anima v10"},
        )
        return path

    def test_list_folders_and_files(self):
        self.write_lora("anima/a.safetensors")
        self.write_lora("anima/sub/b.safetensors")
        self.write_lora("other/c.pt")
        (self.root / "anima" / "note.txt").write_text("x")

        self.assertIn("anima", converter.list_folders())
        self.assertIn("anima/sub", converter.list_folders())
        files = converter.list_files("")
        self.assertEqual(
            sorted(files),
            ["anima/a.safetensors", "anima/sub/b.safetensors", "other/c.pt"],
        )

    def test_list_files_excludes_output_folder(self):
        self.write_lora("anima/a.safetensors")
        self.write_lora("anima_40/a_40.safetensors")
        files = converter.list_files("", output_subfolder="anima_40")
        self.assertEqual(files, ["anima/a.safetensors"])

    def test_convert_preserve_format(self):
        self.write_lora("anima/foo.safetensors")
        result = converter.convert_files(["anima/foo.safetensors"])
        self.assertEqual(len(result["converted"]), 1)
        self.assertEqual(len(result["skipped"]), 0)
        self.assertEqual(len(result["errors"]), 0)
        out = self.root / "anima_40" / "anima" / "foo_40.safetensors"
        self.assertTrue(out.is_file())
        sd = safetensors.torch.load_file(str(out))
        self.assertIn("lora_unet_blocks_3_self_attn_q_proj.lora_down.weight", sd)
        self.assertIn("lora_unet_blocks_39_self_attn_q_proj.lora_down.weight", sd)
        self.assertNotIn("lora_unet_blocks_2_self_attn_q_proj.lora_down.weight", sd)
        header_meta = safetensors.safe_open(str(out), framework="pt").metadata()
        self.assertEqual(header_meta[converter.METADATA_MARKER], "28to40")
        self.assertEqual(header_meta["ss_sd_model_name"], "anima v10")

    def test_convert_to_lora_unet_and_diffusion_model_formats(self):
        self.write_lora("anima/foo.safetensors")
        converter.convert_files(
            ["anima/foo.safetensors"], output_format="diffusion_model",
            output_subfolder="out_dm",
        )
        sd = safetensors.torch.load_file(
            str(self.root / "out_dm" / "anima" / "foo_40.safetensors")
        )
        self.assertIn(
            "diffusion_model.blocks.20.self_attn.q_proj.lora_down.weight", sd
        )

        self.write_lora(
            "anima/dm.safetensors",
            {
                f"diffusion_model.blocks.{i}.self_attn.q.lora_A.weight": torch.ones((8, 16))
                for i in range(28)
            },
        )
        converter.convert_files(
            ["anima/dm.safetensors"], output_format="lora_unet",
            output_subfolder="out_lu",
        )
        sd = safetensors.torch.load_file(
            str(self.root / "out_lu" / "anima" / "dm_40.safetensors")
        )
        self.assertIn("lora_unet_blocks_20_self_attn_q.lora_A.weight", sd)

    def test_target_exists_skip_and_overwrite(self):
        self.write_lora("anima/foo.safetensors")
        first = converter.convert_files(["anima/foo.safetensors"])
        self.assertEqual(len(first["converted"]), 1)
        second = converter.convert_files(["anima/foo.safetensors"])
        self.assertEqual(len(second["converted"]), 0)
        self.assertEqual(len(second["skipped"]), 1)
        third = converter.convert_files(["anima/foo.safetensors"], overwrite=True)
        self.assertEqual(len(third["converted"]), 1)

    def test_non_anima_and_already_40_files_error(self):
        self.write_lora("anima/junk.safetensors", {"not_a_lora.alpha": torch.tensor(1.0)})
        self.write_lora(
            "anima/already40.safetensors",
            {f"lora_unet_blocks_{i}_x.lora_down.weight": torch.ones((4, 4)) for i in range(40)},
        )
        result = converter.convert_files(
            ["anima/junk.safetensors", "anima/already40.safetensors"]
        )
        self.assertEqual(len(result["converted"]), 0)
        self.assertEqual(len(result["errors"]), 2)
        reasons = " ".join(reason for _, reason in result["errors"])
        self.assertIn("未包含可识别", reasons)
        self.assertIn("40 层结构", reasons)

    def test_suffix_not_duplicated(self):
        self.write_lora("anima/foo_40.safetensors")
        converter.convert_files(["anima/foo_40.safetensors"])
        self.assertTrue((self.root / "anima_40" / "anima" / "foo_40.safetensors").is_file())

    def test_duplicate_target_conflict(self):
        self.write_lora("x.safetensors")
        self.write_lora("x.sft", dict(ANIMA_STATE))
        result = converter.convert_files(["x.safetensors", "x.sft"])
        self.assertEqual(len(result["converted"]), 1)
        self.assertEqual(len(result["errors"]), 1)
        self.assertIn("冲突", result["errors"][0][1])

    def test_path_traversal_rejected(self):
        result = converter.convert_files(["..\\evil.safetensors"])
        self.assertEqual(len(result["errors"]), 1)
        self.assertIn("路径非法", result["errors"][0][1])

    def test_format_report(self):
        report = {
            "converted": ["a → out/a"],
            "skipped": [("b", "目标文件已存在")],
            "errors": [],
        }
        text = converter.format_report(report)
        self.assertIn("成功: 1 | 跳过: 1 | 失败: 0", text)
        self.assertIn("[成功] a → out/a", text)


if __name__ == "__main__":
    unittest.main()
