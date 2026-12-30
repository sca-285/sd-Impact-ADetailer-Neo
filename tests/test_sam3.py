"""SAM 3 text detector: state-dict prep, tokens, list entry, -term filter.
No WebUI and no weights (the real model run is a manual check)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from iadetailer import detect  # noqa: E402
from iadetailer.sam3 import runtime  # noqa: E402

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


class Names(unittest.TestCase):
    def test_file_names(self):
        self.assertTrue(runtime.is_sam3_file(Path("sam3.1_multiplex_fp16.safetensors")))
        self.assertTrue(runtime.is_sam3_file(Path("SAM3.safetensors")))
        self.assertTrue(runtime.is_sam3_file(Path("sam_3.safetensors")))
        self.assertFalse(runtime.is_sam3_file(Path("sam3.pt")))
        self.assertFalse(runtime.is_sam3_file(Path("sam2.1_hiera_large.safetensors")))

    def test_text_detector_names(self):
        self.assertTrue(detect.is_text_detector("sam3/sam3.1_multiplex_fp16.safetensors"))
        self.assertFalse(detect.is_text_detector("face_yolov8n.pt"))
        self.assertFalse(detect.is_text_detector("None"))

    def test_iou(self):
        self.assertAlmostEqual(detect._box_overlap((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertAlmostEqual(detect._box_overlap((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)
        # a face inside a person is not "the same box"
        self.assertLess(detect._box_overlap((0, 0, 100, 200), (30, 10, 60, 40)), 0.6)


@unittest.skipIf(torch is None, "needs torch")
class StateDict(unittest.TestCase):
    def test_split(self):
        t = lambda *s: torch.zeros(*s)  # noqa: E731
        sd = {
            "detector.backbone.vision_backbone.trunk.blocks.0.attn.qkv.weight": t(3),
            "detector.backbone.vision_backbone.propagation_convs.0.conv_1x1.weight": t(1),
            "detector.backbone.language_backbone.resizer.weight": t(1),
            "detector.backbone.language_backbone.encoder.token_embedding.weight": t(2),
            "detector.backbone.language_backbone.encoder.transformer.resblocks.0.attn.in_proj_weight": t(6, 2),
            "detector.backbone.language_backbone.encoder.text_projection": t(2, 3),
            "tracker.model.foo.weight": t(1),
            "detector.x.attn.freqs_cis": t(1),
            "detector.y.in_proj_weight": t(6, 2),
            "tracker.sam_mask_decoder.transformer.layers.0.mlp.lin1.weight": t(1),
        }
        model, text, kind = runtime.split_state_dict(sd)
        self.assertEqual(kind, "SAM31")
        self.assertIn("detector.backbone.language_backbone.resizer.weight", model)
        self.assertIn("tracker.foo.weight", model)
        self.assertNotIn("detector.x.attn.freqs_cis", model)
        self.assertEqual(model["detector.y.q_proj.weight"].shape, (2, 2))
        self.assertIn("tracker.sam_mask_decoder.transformer.layers.0.mlp.0.weight", model)
        self.assertIn("text_model.embeddings.token_embedding.weight", text)
        self.assertEqual(text["text_model.encoder.layers.0.self_attn.v_proj.weight"].shape, (2, 2))
        self.assertFalse(any("language_backbone" in k for k in model if "resizer" not in k))

    def test_not_sam3(self):
        with self.assertRaises(ValueError):
            runtime.split_state_dict({"model.0.weight": torch.zeros(1)})

    def test_tokenize(self):
        class Tok:
            def __call__(self, text, add_special_tokens=False):
                return {"input_ids": [len(w) for w in text.split()]}

        ids, mask = runtime.tokenize(Tok(), "(Left) HAND")
        self.assertEqual(ids.shape, (1, 32))
        self.assertEqual(ids[0, :4].tolist(), [runtime.TOKEN_START, 4, 4, runtime.TOKEN_END])
        self.assertEqual(int(mask.sum()), 4)
        self.assertEqual(int(ids[0, 4]), runtime.TOKEN_PAD)


class Filter(unittest.TestCase):
    def _run(self, classes, found):
        fake = mock.Mock()
        fake.detect.return_value = found
        img = Image.new("RGB", (100, 100))
        with mock.patch.object(detect, "resolve_detector", return_value=Path(__file__)), \
                mock.patch.object(runtime, "get", return_value=fake):
            rep = {}
            out = detect.run_detector(img, "sam3/x_sam3.safetensors", 0.4, classes=classes, report=rep)
        return out, rep, fake

    def test_terms_and_ban(self):
        m = np.ones((100, 100), np.float32)
        found = [
            runtime.Found("hand", (10, 10, 30, 30), 0.9, m),
            runtime.Found("hand", (60, 60, 90, 90), 0.8, m),
            runtime.Found("left hand", (11, 10, 30, 31), 0.7, m),
        ]
        out, rep, fake = self._run("hand, -left hand", found)
        self.assertEqual(fake.detect.call_args[0][1], ["hand", "left hand"])
        self.assertEqual([d.bbox for d in out], [(60, 60, 90, 90)])
        self.assertEqual(rep["mode"], "text prompt (SAM 3)")
        self.assertEqual(len(rep["dropped"]), 1)
        self.assertIs(out[0].mask, m)

    def test_empty_classes_finds_nothing(self):
        out, rep, fake = self._run("", [])
        self.assertEqual(out, [])
        fake.detect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
