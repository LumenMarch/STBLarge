"""No-GPU, no-weights unit tests for DeepSeek-V4.1 vision preprocessing (stbl/models/deepseek_v41/vision_pre.py).

Runs with or without Pillow installed: when Pillow is absent, verifies that pure-NumPy helpers
and SSRF checks work, and prepare_image() raises a clear RuntimeError mentioning Pillow.
"""

import base64
import io
import os
import socket
import struct
import sys
import unittest
import zlib
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import model_registry  # noqa: E402

vision_pre = model_registry._module("deepseek_v41", "vision_pre")


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def _synthetic_png_header_only(width: int, height: int) -> bytes:
    """Valid PNG signature + IHDR claiming width x height, with empty IDAT (tiny bytes)."""
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(b""))
        + _png_chunk(b"IEND", b"")
    )


class TestVisionPre(unittest.TestCase):
    def setUp(self):
        self.cfg = vision_pre.VisionConfig(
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
            gh, gw, bh, bw = vision_pre.plan_image_grid(w, h, self.cfg)
            self.assertEqual((gh, gw, bh, bw), (eh, ew, ebh, ebw), f"mismatch on {w}x{h}")
            self.assertLessEqual(vision_pre.num_image_tokens(gh, gw), self.cfg.max_n_token)
            self.assertEqual(bh % self.cfg.patch_size, 0)
            self.assertEqual(bw % self.cfg.patch_size, 0)

    def test_image_token_types_layout(self):
        t = vision_pre.image_token_types(2, 3)
        expected = np.asarray([
            vision_pre.IMAGE_START,
            vision_pre.IMAGE, vision_pre.IMAGE, vision_pre.IMAGE, vision_pre.IMAGE_NEW_LINE,
            vision_pre.IMAGE, vision_pre.IMAGE, vision_pre.IMAGE, vision_pre.IMAGE_NEW_LINE,
            vision_pre.IMAGE_END,
        ], dtype=np.int32)
        self.assertTrue(np.array_equal(t, expected))
        self.assertEqual(int(t.size), vision_pre.num_image_tokens(2, 3))

    def test_load_image_bytes_base64_and_security(self):
        raw = b"\x89PNG\r\n\x1a\nhello"
        b64 = base64.b64encode(raw).decode("ascii")
        self.assertEqual(vision_pre.load_image_bytes({"url": f"data:image/png;base64,{b64}"}), raw)
        self.assertEqual(vision_pre.load_image_bytes({"source": {"type": "base64", "data": b64}}), raw)
        self.assertEqual(vision_pre.load_image_bytes({"data": raw}), raw)

        # Local paths must be rejected
        for bad in ("/etc/passwd", "file:///etc/passwd", "relative/image.png"):
            with self.assertRaises(ValueError):
                vision_pre.load_image_bytes({"url": bad})

        # Remote URLs must be rejected by default (nothing on the network by default)
        with mock.patch.dict(os.environ, {"STBL_VISION_ALLOW_REMOTE_URL": "0"}):
            with self.assertRaises(ValueError):
                vision_pre.load_image_bytes({"url": "https://example.com/pic.png"})

    def test_remote_ssrf_cgnat_redirect_and_single_dns(self):
        # 1. CGNAT (100.64.0.0/10), RFC1918, loopback, link-local, and IPv4-mapped IPv6 must all be blocked
        blocked_ips = [
            "100.64.0.1",
            "100.100.100.100",
            "100.127.255.254",
            "127.0.0.1",
            "10.0.0.1",
            "172.16.0.1",
            "192.168.1.1",
            "169.254.169.254",
            "::1",
            "::ffff:100.64.0.1",
            "::ffff:127.0.0.1",
        ]
        for bad_ip in blocked_ips:
            fam = socket.AF_INET6 if ":" in bad_ip else socket.AF_INET
            fake_info = [(fam, socket.SOCK_STREAM, 6, "", (bad_ip, 443))]
            with mock.patch.dict(os.environ, {"STBL_VISION_ALLOW_REMOTE_URL": "1"}):
                with mock.patch.object(vision_pre.socket, "getaddrinfo", return_value=fake_info):
                    with self.assertRaisesRegex(ValueError, "non-public", msg=f"expected block for {bad_ip}"):
                        vision_pre.load_image_bytes({"url": "https://img.example.test/x.png"})

        # 2. Redirect from a public IP to CGNAT/private IP or file:// must be re-validated and blocked
        class FakeResp:
            def __init__(self, status, headers, body=b""):
                self.status = status
                self._headers = {k.lower(): v for k, v in headers.items()}
                self._body = body

            def getheader(self, k, default=None):
                return self._headers.get(k.lower(), default)

            def read(self, n=-1):
                return self._body[:n] if n >= 0 else self._body

        created_conns = []

        class RedirectConn:
            def __init__(self, target_host, target_port, resolved_ip, use_tls, timeout=15.0):
                created_conns.append((target_host, target_port, resolved_ip, use_tls))

            def request(self, method, path, headers=None):
                pass

            def getresponse(self):
                return FakeResp(302, {"Location": "http://100.64.0.5/secret.png"})

            def close(self):
                pass

        def fake_getaddrinfo(host, port, type=0):
            if host == "public.example.test":
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]
            if host == "100.64.0.5":
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("100.64.0.5", port))]
            raise AssertionError(f"unexpected host {host}")

        with mock.patch.dict(os.environ, {"STBL_VISION_ALLOW_REMOTE_URL": "1"}):
            with mock.patch.object(vision_pre.socket, "getaddrinfo", side_effect=fake_getaddrinfo) as m_dns:
                with mock.patch.object(vision_pre, "_PinnedHTTPConnection", RedirectConn):
                    with self.assertRaisesRegex(ValueError, "non-public"):
                        vision_pre.load_image_bytes({"url": "https://public.example.test/start.png"})
        self.assertEqual(created_conns, [("public.example.test", 443, "93.184.216.34", True)])
        self.assertEqual(m_dns.call_count, 2)  # once for public hop, once for redirect target

        # 3. Single-hop fetch resolves DNS once and pins connection directly to that IP
        created_conns.clear()

        class OkConn:
            def __init__(self, target_host, target_port, resolved_ip, use_tls, timeout=15.0):
                created_conns.append((target_host, target_port, resolved_ip, use_tls))

            def request(self, method, path, headers=None):
                pass

            def getresponse(self):
                return FakeResp(200, {}, b"\x89PNGtest")

            def close(self):
                pass

        with mock.patch.dict(os.environ, {"STBL_VISION_ALLOW_REMOTE_URL": "1"}):
            with mock.patch.object(
                vision_pre.socket,
                "getaddrinfo",
                return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))],
            ) as m_dns:
                with mock.patch.object(vision_pre, "_PinnedHTTPConnection", OkConn):
                    data = vision_pre.load_image_bytes({"url": "https://public.example.test/ok.png"})
        self.assertEqual(data, b"\x89PNGtest")
        self.assertEqual(m_dns.call_count, 1)
        self.assertEqual(created_conns, [("public.example.test", 443, "93.184.216.34", True)])

    def test_missing_pillow_clear_error(self):
        b64 = base64.b64encode(b"not-a-real-png").decode("ascii")
        with mock.patch.dict(sys.modules, {"PIL": None, "PIL.Image": None, "PIL.ImageOps": None}):
            with self.assertRaises(RuntimeError) as ctx:
                vision_pre.prepare_image({"url": f"data:image/png;base64,{b64}"}, self.cfg)
            self.assertIn("Pillow", str(ctx.exception))

    def test_format_whitelist_and_header_size_limit(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow not installed (optional [ds-images] extra)")

        # Allowed formats: PNG, JPEG, WEBP, GIF
        img = Image.new("RGB", (64, 48), (12, 34, 56))
        for fmt in ("PNG", "JPEG", "WEBP", "GIF"):
            buf = io.BytesIO()
            img.save(buf, format=fmt)
            prep = vision_pre.prepare_image({"data": buf.getvalue()}, self.cfg)
            self.assertEqual(prep.patches.dtype, np.float32)
            self.assertEqual(prep.types.dtype, np.int32)

        # Disallowed format: BMP (supported by Pillow, must be rejected by formats= whitelist)
        bmp_buf = io.BytesIO()
        img.save(bmp_buf, format="BMP")
        with self.assertRaises(ValueError):
            vision_pre.prepare_image({"data": bmp_buf.getvalue()}, self.cfg)

        # Disallowed format: EPS (must never invoke Ghostscript)
        eps_bytes = b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 10 10\nshowpage\n"
        with self.assertRaises(ValueError):
            vision_pre.prepare_image({"data": eps_bytes}, self.cfg)

        # Header pixel limit rejected BEFORE pixel decoding, and global Image.MAX_IMAGE_PIXELS untouched
        orig_limit = Image.MAX_IMAGE_PIXELS
        # 8000 x 6000 = 48M pixels > MAX_IMAGE_PIXELS (40M), below Pillow's ~89M default; empty IDAT would fail decode
        big_png = _synthetic_png_header_only(8000, 6000)
        with self.assertRaisesRegex(ValueError, "exceed limit"):
            vision_pre.prepare_image({"data": big_png}, self.cfg)
        self.assertEqual(Image.MAX_IMAGE_PIXELS, orig_limit)

    def test_prepare_image_if_pillow_installed(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow not installed (optional [ds-images] extra)")
        img = Image.new("RGB", (800, 533), (255, 0, 128))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        prep = vision_pre.prepare_image({"url": f"data:image/png;base64,{b64}"}, self.cfg)
        self.assertEqual((prep.n_vit_h, prep.n_vit_w), (39, 58))
        self.assertEqual((prep.n_llm_h, prep.n_llm_w), (13, 20))
        self.assertEqual(prep.patches.shape, (39 * 58, 3 * 14 * 14))
        self.assertEqual(prep.patches.dtype, np.float32)
        self.assertEqual(prep.types.size, 275)
        self.assertGreaterEqual(float(prep.patches.min()), -1.0001)
        self.assertLessEqual(float(prep.patches.max()), 1.0001)


if __name__ == "__main__":
    unittest.main()
