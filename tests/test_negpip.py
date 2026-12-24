"""NegPiP inside the detail pass. No WebUI: stand-in runner and scripts."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from iadetailer import negpip  # noqa: E402
from iadetailer.args import UnitArgs  # noqa: E402


class _Script:
    def __init__(self, title, args_from=0, args_to=0):
        self._title = title
        self.args_from = args_from
        self.args_to = args_to

    def title(self):
        return self._title


class _Runner:
    def __init__(self, scripts):
        self.alwayson_scripts = list(scripts)
        self.callback_map = {"script_process": (len(scripts), ["cached"])}


def _parent(with_negpip=True):
    neg = _Script("NegPiP", 3, 4)
    scripts = [_Script("Impact ADetailer", 0, 3), _Script("Hires helper", 4, 5)]
    if with_negpip:
        scripts.insert(1, neg)
    raw = "1girl, (hat:-1.2), smile"
    # what p.prompts looks like after NegPiP's process_batch
    stripped = "1girl, , smile"
    return SimpleNamespace(
        scripts=_Runner(scripts),
        script_args=[1, 2, 3, True, 0.5],
        prompts=[stripped if with_negpip else raw],
        negative_prompts=["lowres, (blurry:-0.5)" if not with_negpip else "lowres, "],
        all_prompts=["other", raw],
        all_negative_prompts=["other", "lowres, (blurry:-0.5)"],
        iteration=1,
        batch_size=1,
        batch_index=0,
        prompt=raw,
        negative_prompt="lowres, (blurry:-0.5)",
    ), neg


class Terms(unittest.TestCase):
    def test_terms(self):
        self.assertEqual(negpip.terms("a, (hat:-1.2), (b:1.2), (c d: -1)"), ["(hat:-1.2)", "(c d: -1)"])

    def test_restore_adds_only_what_is_missing(self):
        self.assertEqual(negpip.restore("1girl, , smile", "1girl, (hat:-1.2), smile"), "1girl, , smile, (hat:-1.2)")
        self.assertEqual(negpip.restore("x, (hat:-1)", "(hat:-1)"), "x, (hat:-1)")
        self.assertEqual(negpip.restore("", "(hat:-1), (hat:-1)"), "(hat:-1)")

    def test_raw_prompt_uses_iteration(self):
        p, _ = _parent()
        self.assertEqual(negpip.raw_prompt(p), "1girl, (hat:-1.2), smile")
        self.assertEqual(negpip.raw_prompt(p, negative=True), "lowres, (blurry:-0.5)")


class Prompts(unittest.TestCase):
    def test_main_prompt_gets_negative_terms_back(self):
        from iadetailer.pipeline import _pick_prompts

        p, _ = _parent()
        pos, neg = _pick_prompts(UnitArgs(negative_prompt=""), p)
        self.assertIn("(hat:-1.2)", pos)
        self.assertIn("(blurry:-0.5)", neg)

    def test_without_negpip_prompt_is_untouched(self):
        from iadetailer.pipeline import _pick_prompts

        p, _ = _parent(with_negpip=False)
        pos, _ = _pick_prompts(UnitArgs(), p)
        self.assertEqual(pos, "1girl, (hat:-1.2), smile")


class Runner(unittest.TestCase):
    def test_empty_runner_gets_negpip_only(self):
        from iadetailer.sample import _add_negpip

        p, neg = _parent()
        job = SimpleNamespace(scripts_value=None, script_args_value=[])
        self.assertTrue(_add_negpip(job, p, None))
        self.assertEqual(job.scripts_value.alwayson_scripts, [neg])
        self.assertEqual(job.scripts_value.callback_map, {})
        self.assertEqual(p.scripts.callback_map["script_process"][1], ["cached"])
        self.assertEqual(len(p.scripts.alwayson_scripts), 3)
        # NegPiP's slice of the copied args is its own checkbox
        self.assertEqual(job.script_args_value[neg.args_from:neg.args_to], [True])

    def test_controlnet_runner_keeps_controlnet(self):
        from iadetailer.sample import _add_negpip

        p, neg = _parent()
        cn = _Script("ControlNet", 5, 6)
        runner = _Runner([cn])
        job = SimpleNamespace(scripts_value=runner, script_args_value=list(p.script_args) + ["unit"])
        self.assertTrue(_add_negpip(job, p, runner))
        self.assertEqual(runner.alwayson_scripts, [cn, neg])

    def test_no_negpip_in_parent(self):
        from iadetailer.sample import _add_negpip

        p, _ = _parent(with_negpip=False)
        job = SimpleNamespace(scripts_value="quiet", script_args_value=[])
        self.assertFalse(_add_negpip(job, p, None))
        self.assertEqual(job.scripts_value, "quiet")


if __name__ == "__main__":
    unittest.main()
