"""No-GPU, no-weights unit tests for DeepSeek-V4.1 vision preprocessing (stbl/vision_vl.py).

Runs with or without Pillow installed: when Pillow is absent, verifies that pure-NumPy helpers
work and prepare_image() raises a clear RuntimeError mentioning Pillow.
"""

import base64
import io
import os
import sys
import unittest
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import vision_vl  # noqa: E402


class TestVisionVL(unittest.TestCase):
    def setUp(self):
        self.cfg = vision_vl.VisionConfig(
            patch_size=14,
            downsample_ratio=3,
            max_n_token=1024,
            min_pixels=295936,
            max_wh_ratio=None,
            image_token_id=129264,
            out_dim=5120,
        )

    def test_plan_image_grid_aspect_ratios(self):
        cases = [
            # (w, h) -> expected (n_llm_h, n_llm_w, best_h, best_w) matching inference/image_processor.py
            (256, 256, 13, 13, 546, 546),
            (800, 533, 13, 20, 546, 812),
            (2400, 1600, 25, 38, 1050, 1568),
            (200, 2000, 48, 5, 2002, 210),
            (2000, 180, 5, 48, 182, 2002),
        ]
        for w, h, eh, ew, ebh, ebw in cases:
            gh, gw, bh, bw = vision_vl.plan_image_grid(w, h, self.cfg)
            self.assertEqual((gh, gw, bh, bw), (eh, ew, ebh, ebw), f"mismatch on {w}x{h}")
            self.assertLessEqual(vision_vl.num_image_tokens(gh, gw), self.cfg.max_n_token)
            self.assertEqual(bh % self.cfg.patch_size, 0)
            self.assertEqual(bw % self.cfg.patch_size, 0)

    def test_image_token_types_layout(self):
        t = vision_vl.image_token_types(2, 3)
        expected = np.asarray([
            vision_vl.IMAGE_START,
            vision_vl.IMAGE, vision_vl.IMAGE, vision_vl.IMAGE, vision_vl.IMAGE_NEW_LINE,
            vision_vl.IMAGE, vision_vl.IMAGE, vision_vl.IMAGE, vision_vl.IMAGE_NEW_LINE,
            vision_vl.IMAGE_END,
        ], dtype=np.int32)
        self.assertTrue(np.array_equal(t, expected))
        self.assertEqual(int(t.size), vision_vl.num_image_tokens(2, 3))

    def test_load_image_bytes_base64_and_security(self):
        raw = b"\x89PNG\r\n\x1a\nhello"
        b64 = base64.b64encode(raw).decode("ascii")
        self.assertEqual(vision_vl.load_image_bytes({"url": f"data:image/png;base64,{b64}"}), raw)
        self.assertEqual(vision_vl.load_image_bytes({"source": {"type": "base64", "data": b64}}), raw)
        self.assertEqual(vision_vl.load_image_bytes({"data": raw}), raw)

        # Local paths must be rejected
        for bad in ("/etc/passwd", "file:///etc/passwd", "relative/image.png"):
            with self.assertRaises(ValueError):
                vision_vl.load_image_bytes({"url": bad})

        # Remote URLs must be rejected by default (nothing on the network by default)
        with mock.patch.dict(os.environ, {"STBL_VISION_ALLOW_REMOTE_URL": "0"}):
            with self.assertRaises(ValueError):
                vision_vl.load_image_bytes({"url": "https://example.com/pic.png"})

    def test_spans_match_prefix(self):
        s_a = ((10, 275, "aaa"),)
        s_b = ((10, 275, "bbb"),)
        # Same image fully inside prefix -> match
        self.assertTrue(vision_vl.spans_match_prefix(s_a, s_a, 300))
        # Different image at same offset/length -> no match
        self.assertFalse(vision_vl.spans_match_prefix(s_a, s_b, 300))
        # Prefix ends in the middle of an image span -> no match
        self.assertFalse(vision_vl.spans_match_prefix(s_a, s_a, 100))
        # Prefix ends before the image span -> match (system prompt prefix reuse)
        self.assertTrue(vision_vl.spans_match_prefix(s_a, (), 10))

    def test_missing_pillow_clear_error(self):
        b64 = base64.b64encode(b"not-a-real-png").decode("ascii")
        with mock.patch.dict(sys.modules, {"PIL": None, "PIL.Image": None, "PIL.ImageOps": None}):
            with self.assertRaises(RuntimeError) as ctx:
                vision_vl.prepare_image({"url": f"data:image/png;base64,{b64}"}, self.cfg)
            self.assertIn("Pillow", str(ctx.exception))

    def test_prepare_image_if_pillow_installed(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow not installed (optional [vision] extra)")
        img = Image.new("RGB", (800, 533), (255, 0, 128))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        prep = vision_vl.prepare_image({"url": f"data:image/png;base64,{b64}"}, self.cfg)
        self.assertEqual((prep.n_vit_h, prep.n_vit_w), (39, 58))
        self.assertEqual((prep.n_llm_h, prep.n_llm_w), (13, 20))
        self.assertEqual(prep.patches.shape, (39 * 58, 3 * 14 * 14))
        self.assertEqual(prep.patches.dtype, np.float32)
        self.assertEqual(prep.types.size, 275)
        self.assertGreaterEqual(float(prep.patches.min()), -1.0001)
        self.assertLessEqual(float(prep.patches.max()), 1.0001)


if __name__ == "__main__":
    unittest.main()
