"""MediaPipe 0.10.30+ dropped mp.solutions: the Inspector must say what it needs."""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from iadetailer.anatomy import models  # noqa: E402


class NoSolutions(unittest.TestCase):
    def setUp(self):
        self.saved = (sys.modules.get("mediapipe"), models.anatomy_dir, models.find_mp_hand_model)
        sys.modules["mediapipe"] = types.SimpleNamespace(__version__="1.5.0")
        self.tmp = Path(tempfile.mkdtemp())
        models.anatomy_dir = lambda: self.tmp
        models._MP.clear()
        models._MP_WARNED[0] = False

    def tearDown(self):
        mp, models.anatomy_dir, models.find_mp_hand_model = self.saved
        if mp is None:
            sys.modules.pop("mediapipe", None)
        else:
            sys.modules["mediapipe"] = mp
        models._MP.clear()
        models._MP_WARNED[0] = False

    def test_missing_task_file_is_named(self):
        models.find_mp_hand_model = lambda: None
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertIsNone(models.mediapipe_hands())
        self.assertIn("hand_landmarker.task", out.getvalue())
        self.assertNotIn("AttributeError", out.getvalue())

    def test_status_line(self):
        models.find_mp_hand_model = lambda: None
        saved = models.mediapipe_installed
        try:
            models.mediapipe_installed = lambda: True
            self.assertIn("hand_landmarker.task", models._mp_status())
        finally:
            models.mediapipe_installed = saved


if __name__ == "__main__":
    unittest.main()
