"""Integration check using real processor and random miniature weights only."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image
from transformers import (
    AutoProcessor,
    Qwen2_5_VLConfig,
    Qwen2_5_VLForConditionalGeneration,
)

from experiment import Qwen, run


def smoke(source):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    cfg = Qwen2_5_VLConfig.from_pretrained(source)
    print("Source hidden size and layers", cfg.hidden_size, cfg.num_hidden_layers)
    cfg.update(
        {
            "hidden_size": 64,
            "num_hidden_layers": 3,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "intermediate_size": 128,
            "rope_scaling": {"rope_type": "default", "mrope_section": [4, 6, 6]},
        }
    )
    cfg.vision_config.update(
        {
            "depth": 1,
            "hidden_size": 32,
            "num_heads": 2,
            "intermediate_size": 64,
            "out_hidden_size": 64,
            "fullatt_block_indexes": [0],
        }
    )
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        AutoProcessor.from_pretrained(source).save_pretrained(root)
        Qwen2_5_VLForConditionalGeneration(cfg).save_pretrained(root)
        model = Qwen(root)
        for color in ("red", "blue", "green", "white"):
            Image.new("RGB", (84, 84), color).save(root / (color + ".jpg"))
        oh = [
            {"image_id": c, "caption": "It is " + c, "h_caption": "I see a " + obj}
            for c, obj in [("red", "cat"), ("blue", "dog")]
        ]

        def questions(color):
            return [
                {
                    "image": color + ".jpg",
                    "text": f"Is it {c}?",
                    "label": "yes" if c == color else "no",
                }
                for c in ("green", "white")
            ]

        result = run(
            model,
            root,
            root,
            {"fixture": questions("white")},
            root,
            oh,
            questions("green"),
            [0, 1],
            [-1.0, 1.0],
        )
        assert len(result["fixture"]) == 8
        assert len(json.loads((root / "selection.json").read_text())["grid"]) == 4
        assert all(not layer._forward_hooks for layer in model.layers)
        print(
            "PASS random-weight integration: 4 grid points, 8 variants, hooks removed"
        )


if __name__ == "__main__":
    smoke(sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-VL-3B-Instruct")
