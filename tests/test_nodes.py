"""Unit tests for ComfyUI-MAGI2-R2V-Boost."""

from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_plugin():
    pkg_name = "ComfyUI_MAGI2_R2V_Boost_test"
    if pkg_name in sys.modules:
        return sys.modules[pkg_name]
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        str(REPO_ROOT / "__init__.py"),
        submodule_search_locations=[str(REPO_ROOT)],
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestMAGI2R2VBoost(unittest.TestCase):
    def test_node_registry(self):
        mod = _load_plugin()
        expected = {
            "MAGI2BoostR2VPromptBatch",
            "MAGI2BoostNVMeTuner",
            "MAGI2BoostTurnaroundSplitter",
        }
        self.assertEqual(set(mod.NODE_CLASS_MAPPINGS.keys()), expected)
        self.assertEqual(set(mod.NODE_DISPLAY_NAME_MAPPINGS.keys()), expected)
        for cls in mod.NODE_CLASS_MAPPINGS.values():
            types = cls.INPUT_TYPES()
            self.assertIn("required", types)

    def test_nvme_tuner_passthrough(self):
        mod = _load_plugin()
        tuner = mod.NODE_CLASS_MAPPINGS["MAGI2BoostNVMeTuner"]()
        sentinel = {"model_path": "dummy"}
        (out,) = tuner.tune(sentinel, direct_chunk_mb=64, direct_threads=4)
        self.assertIs(out, sentinel)

    def test_turnaround_splitter_shapes(self):
        mod = _load_plugin()
        splitter = mod.NODE_CLASS_MAPPINGS["MAGI2BoostTurnaroundSplitter"]()
        img = torch.zeros((1, 720, 1280, 3), dtype=torch.float32)
        portrait, front, views = splitter.split(img, portrait_width_ratio=0.37, front_view_width_ratio=0.21)
        self.assertEqual(portrait.shape[1], 720)
        self.assertEqual(front.shape[1], 720)
        self.assertEqual(views.shape[1], 720)
        self.assertEqual(portrait.shape[2] + views.shape[2], 1280)
        self.assertGreater(front.shape[2], 200)

    def test_example_workflow_json_valid(self):
        wf_path = REPO_ROOT / "examples" / "r2v_multi_prompt_batch_5070ti.json"
        data = json.loads(wf_path.read_text(encoding="utf-8"))
        node_types = {n["type"] for n in data["nodes"]}
        self.assertIn("MAGI2BoostR2VPromptBatch", node_types)
        self.assertIn("MAGI2BoostNVMeTuner", node_types)
        self.assertIn("MAGI2W4A8DecodeBatch", node_types)


if __name__ == "__main__":
    unittest.main()
