"""Dynamic denoise, cycle schedule and black patch retry. No WebUI."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from iadetailer import pipeline, schedule, settings  # noqa: E402
from iadetailer.args import UnitArgs  # noqa: E402
from iadetailer.detect import Detection  # noqa: E402


class DynamicDenoise(unittest.TestCase):
    def test_off(self):
        self.assertEqual(schedule.dynamic_denoise(0.5, 0, (0, 0, 500, 500), (1000, 1000)), 0.5)

    def test_small_box_keeps_more(self):
        small = schedule.dynamic_denoise(0.5, 3, (0, 0, 50, 50), (1000, 1000))
        large = schedule.dynamic_denoise(0.5, 3, (0, 0, 600, 600), (1000, 1000))
        self.assertAlmostEqual(small, 0.5 * (1 - 0.0025) ** 3)
        self.assertLess(large, small)
        self.assertLessEqual(small, 0.5)

    def test_never_above_tab(self):
        self.assertLessEqual(schedule.dynamic_denoise(0.5, -3, (0, 0, 900, 900), (1000, 1000)), 0.5)


class CycleSchedule(unittest.TestCase):
    def test_flat_by_default(self):
        self.assertEqual(schedule.cycle_values(0.5, 4.0, 3), [(0.5, 4.0)] * 3)

    def test_linear_down(self):
        plan = schedule.cycle_values(0.5, 6.0, 3, 0.5, 0.5)
        self.assertEqual([round(d, 4) for d, _ in plan], [0.5, 0.375, 0.25])
        self.assertEqual([round(g, 4) for _, g in plan], [6.0, 4.5, 3.0])

    def test_one_cycle_is_the_tab(self):
        self.assertEqual(schedule.cycle_values(0.4, 5.0, 1, 0.2, 0.3), [(0.4, 5.0)])


class BlackPatch(unittest.TestCase):
    def test_black(self):
        self.assertTrue(schedule.is_black_patch(Image.new("RGB", (64, 64), (0, 0, 0))))

    def test_dark_scene_is_not_black(self):
        a = (np.random.default_rng(0).random((64, 64, 3)) * 255).astype(np.uint8) // 4
        self.assertFalse(schedule.is_black_patch(Image.fromarray(a)))

    def test_grey(self):
        self.assertFalse(schedule.is_black_patch(Image.new("RGB", (64, 64), (128, 128, 128))))


class InLoop(unittest.TestCase):
    """enhance_one with a stand-in sampler: what it is asked for, per cycle."""

    def _run(self, outputs, opts):
        calls = []

        def fake(**kw):
            calls.append((round(kw["denoise"], 4), round(kw["cfg"], 4), kw["seed"]))
            return outputs[len(calls) - 1] if len(calls) <= len(outputs) else kw["crop"]

        saved = (pipeline.sample_crop, settings.get_opt)
        try:
            pipeline.sample_crop = fake
            settings.get_opt = lambda name, default: opts.get(name, default)
            image = Image.new("RGB", (512, 512), (120, 110, 100))
            unit = UnitArgs(enabled=True, denoise=0.5, cfg=6.0, cycle=3, steps=10)
            p = SimpleNamespace(
                prompt="a", negative_prompt="", prompts=["a"], negative_prompts=[""], steps=10,
                cfg_scale=6.0, sampler_name="Euler", scheduler="Automatic", scripts=None,
            )
            det = Detection(bbox=(200, 200, 264, 264), score=0.9, mask=None, label="face")
            pipeline.enhance_one(image, det, unit, p, seed=100)
        finally:
            pipeline.sample_crop, settings.get_opt = saved
        return calls

    def test_schedule_reaches_the_sampler(self):
        calls = self._run([], {"iad_cycle_denoise_end": 0.5, "iad_cycle_cfg_end": 0.5})
        self.assertEqual([(d, g) for d, g, _ in calls], [(0.5, 6.0), (0.375, 4.5), (0.25, 3.0)])
        self.assertEqual([s for _, _, s in calls], [100, 101, 102])

    def test_black_patch_is_retried_then_dropped(self):
        black = Image.new("RGB", (8, 8))
        calls = self._run([black, black], {"iad_black_patch_retries": 1})
        # cycle 1: black, retry black -> dropped; cycles 2 and 3 normal
        self.assertEqual([s for _, _, s in calls], [100, 1100, 101, 102])

    def test_dynamic_denoise_applies(self):
        calls = self._run([], {"iad_dynamic_denoise_power": 2.0})
        frac = (64 * 64) / (512 * 512)
        self.assertAlmostEqual(calls[0][0], round(0.5 * (1 - frac) ** 2, 4))


class MainLoras(unittest.TestCase):
    """The repaint keeps the LoRAs of the image's prompt (Forge reloads only
    what the inner job's own prompt names)."""

    def _p(self):
        return SimpleNamespace(
            prompts=["1girl, smile"], negative_prompts=["lowres"],
            all_prompts=["1girl, <lora:style:0.8>, smile"], all_negative_prompts=["lowres"],
            iteration=0, batch_size=1, batch_index=0, scripts=None,
        )

    def test_restore_networks(self):
        self.assertEqual(
            pipeline.restore_networks("1girl, smile", "1girl, <lora:style:0.8>, smile"),
            "1girl, smile, <lora:style:0.8>",
        )
        self.assertEqual(pipeline.restore_networks("x <LORA:style:0.8>", "<lora:style:0.8>"), "x <LORA:style:0.8>")

    def test_main_prompt_keeps_loras(self):
        pos, _ = pipeline._pick_prompts(UnitArgs(negative_prompt=""), self._p())
        self.assertIn("<lora:style:0.8>", pos)

    def test_prompt_token_keeps_loras(self):
        pos, _ = pipeline._pick_prompts(UnitArgs(prompt="[PROMPT], detailed face"), self._p())
        self.assertTrue(pos.endswith("detailed face"))
        self.assertIn("<lora:style:0.8>", pos)

    def test_own_prompt_only_when_asked(self):
        unit = UnitArgs(prompt="detailed face")
        pos, _ = pipeline._pick_prompts(unit, self._p())
        self.assertEqual(pos, "detailed face")
        saved = settings.get_opt
        try:
            settings.get_opt = lambda name, default: True if name == "iad_tabs_keep_main_networks" else default
            pos, _ = pipeline._pick_prompts(unit, self._p())
        finally:
            settings.get_opt = saved
        self.assertEqual(pos, "detailed face, <lora:style:0.8>")

    def test_backslash_in_main_prompt(self):
        p = self._p()
        p.prompts = [r"a \(b\) c"]
        p.all_prompts = [r"a \(b\) c"]
        pos, _ = pipeline._pick_prompts(UnitArgs(prompt="[PROMPT], d"), p)
        self.assertEqual(pos, r"a \(b\) c, d")


if __name__ == "__main__":
    unittest.main()
