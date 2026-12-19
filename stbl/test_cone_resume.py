"""Unit tests for STBL_PREFIX_RESUME (multimodal + disk-spill + prefix-priority cone resume in serve.py)."""
from array import array
import hashlib
import os
import tempfile
import types
import unittest

import numpy as np

import serve


class _FakeLib:
    def __init__(self):
        self.pos = 0
        self.rewinds = []
        self.resets = 0
        self.loaded = []

    def stbl_state_load(self, m, ptr, nbytes):
        self.loaded.append(nbytes)
        # Encode donor pos in the first 4 bytes of fake state buffer
        import ctypes
        buf = (ctypes.c_uint8 * 4).from_address(ptr)
        self.pos = int.from_bytes(bytes(buf), "little")
        return 0

    def stbl_pos(self, m):
        return self.pos

    def stbl_cone_rewind(self, m, s_eff, d_eff):
        self.rewinds.append((s_eff, d_eff))
        self.pos = s_eff
        return 0

    def stbl_reset(self, m):
        self.resets += 1
        self.pos = 0


class _FakeVis:
    def __init__(self):
        self.synced = []

    def sync(self, spans):
        self.synced.append(list(spans))


def _fake_state(pos):
    arr = np.zeros(16, dtype=np.uint8)
    arr[:4] = np.frombuffer(int(pos).to_bytes(4, "little"), dtype=np.uint8)
    return arr


def _make_engine():
    eng = object.__new__(serve.Engine)
    eng.lib = _FakeLib()
    eng.m = 1
    eng.vis = _FakeVis()
    eng.store = serve.Sessions(budget=1 << 30, max_prefixes=8)
    eng.sessions, eng.prefixes = eng.store.items, eng.store.prefixes
    eng.cur = None
    eng.prefix_min = 64
    eng.lib_md5 = "testmd5"
    eng.ckpt_path = "/tmp/fake"
    eng.fp = "fp"
    eng.counters = {
        "prefix_hits": 0, "prefix_new": 0, "cone_resumes": 0,
        "loads": 0, "state_load_s": 0.0, "dropped": 0,
    }
    eng.check = lambda r: r
    eng.prefill = lambda ids: None
    eng.save_state = lambda: _fake_state(eng.lib.pos)
    eng.trim = lambda: None
    eng._snap_store = lambda: None
    return eng


class TestConeResume(unittest.TestCase):
    def test_cone_plan_multimodal_matching_and_straddle_backup(self):
        # 314K prompt sharing 310K with donor, 8 images (one straddling raw s_pos!)
        base = list(range(1000, 311000))
        donor_hist = array("i", base + [99] * 3000)
        req_ids = np.asarray(base + [77] * 4000, dtype=np.int32)
        # raw s_pos = min(310000 - 2560, 314000 - 5120) & ~1 = 307440
        # Place an image spanning [307301, 307551) (odd start, straddling 307440!)
        imgs = [
            (1000, 200, "k0", (1, 1)),
            (50000, 200, "k1", (1, 1)),
            (307301, 250, "k_straddle", (1, 1)),
            (311500, 200, "k_new", (1, 1)),
        ]
        donor_imgs = imgs[:3] + [(311500, 200, "k_old_diff", (1, 1))]
        plan = serve.Engine._cone_plan(donor_hist, req_ids, donor_imgs, imgs, min_skip=22863 + 512)
        self.assertIsNotNone(plan)
        s_pos, d = plan
        self.assertEqual(d, 310000)
        # Must back up out of [307301, 307551) to even 307300!
        self.assertEqual(s_pos, 307300)
        self.assertEqual(s_pos % 2, 0)
        # Verify serve.py chat() invariant: sess.imgs + new == spans
        kept = [x for x in imgs if x[0] + x[1] <= s_pos]
        new = [x for x in imgs if x[0] >= s_pos]
        self.assertEqual([x[2] for x in kept + new], [x[2] for x in imgs])
        self.assertEqual([x[2] for x in kept], ["k0", "k1"])
        self.assertEqual([x[2] for x in new], ["k_straddle", "k_new"])

    def test_cone_plan_rejects_different_image_with_same_placeholder_ids(self):
        # Two different images at slot 10000 with identical placeholder token IDs!
        shared = [42] * 40000
        donor_hist = array("i", shared)
        req_ids = np.asarray(shared, dtype=np.int32)
        donor_imgs = [(10000, 200, "img_A", (1, 1))]
        req_imgs = [(10000, 200, "img_B", (1, 1))]
        # d must clamp to 10000 -> s_pos = min(10000 - 2560, 40000 - 5120) = 7440 (before the mismatching image!)
        plan = serve.Engine._cone_plan(donor_hist, req_ids, donor_imgs, req_imgs, min_skip=512)
        self.assertEqual(plan, (7440, 10000))
        # If min_skip requires > 7440, must return None!
        self.assertIsNone(serve.Engine._cone_plan(donor_hist, req_ids, donor_imgs, req_imgs, min_skip=8000))

    def test_start_prefers_longer_multimodal_cone_over_short_prefix_hit(self):
        eng = _make_engine()
        prefix = list(range(10, 22873))  # 22,863 tok system prefix (already cached!)
        key = hashlib.sha256(
            np.asarray(prefix, np.int64).tobytes() + eng.lib_md5.encode()
            + os.path.abspath(eng.ckpt_path).encode() + eng.fp.encode()
        ).hexdigest()[:32]
        eng.prefixes[key] = _fake_state(len(prefix))

        # Donor session: 313K with 8 images (same 22K system prefix + 287K shared conversation)
        shared_body = list(range(30000, 30000 + 287000))
        donor = serve.Session("conv-donor")
        donor.hist = array("i", prefix + shared_body + [1] * 3313)
        donor.state = _fake_state(len(donor.hist))
        donor.imgs = [(30000 + i * 30000, 200, f"img_{i}", (1, 1)) for i in range(8)]
        eng.store.put(donor)

        # New forked 314K request with the SAME 8 images + diverged tail
        req_ids = prefix + shared_body + [2] * 4162
        req_spans = list(donor.imgs)
        sess = eng.session("conv-new", True)
        feed, how = eng.start(sess, req_ids, prefix, spans=req_spans)

        self.assertEqual(how, "cone")
        self.assertEqual(eng.counters["cone_resumes"], 1)
        self.assertEqual(eng.counters["prefix_hits"], 0)
        # Should skip ~307K tokens (instead of only 22,863!)
        self.assertGreater(len(sess.hist), 300000)
        self.assertEqual(len(sess.hist) + len(feed), len(req_ids))
        # Verify chat() image consistency invariant
        new = [x for x in req_spans if x[0] >= len(sess.hist)]
        self.assertEqual([x[2] for x in sess.imgs + new], [x[2] for x in req_spans])
        self.assertEqual(eng.vis.synced[-1], sess.imgs)

    def test_start_falls_back_to_prefix_hit_when_no_longer_donor(self):
        eng = _make_engine()
        prefix = list(range(10, 22873))
        key = hashlib.sha256(
            np.asarray(prefix, np.int64).tobytes() + eng.lib_md5.encode()
            + os.path.abspath(eng.ckpt_path).encode() + eng.fp.encode()
        ).hexdigest()[:32]
        eng.prefixes[key] = _fake_state(len(prefix))

        req_ids = prefix + [5] * 10000
        sess = eng.session("conv-short", True)
        feed, how = eng.start(sess, req_ids, prefix, spans=())
        self.assertEqual(how, "hit")
        self.assertEqual(eng.counters["prefix_hits"], 1)
        self.assertEqual(len(feed), 10000)

    def test_cone_resume_reads_disk_spilled_donor_non_destructively(self):
        eng = _make_engine()
        shared = list(range(100, 100 + 25000))
        with tempfile.TemporaryDirectory() as td:
            sp_path = os.path.join(td, "1.state")
            _fake_state(26000).tofile(sp_path)
            donor = serve.Session("conv-spilled")
            donor.hist = array("i", shared + [9] * 1000)
            donor.state = None
            donor.disk = (sp_path, 16)
            donor.imgs = [(5000, 100, "img_disk", (1, 1))]
            eng.store.put(donor)

            req_ids = shared + [8] * 3000
            req_spans = [(5000, 100, "img_disk", (1, 1))]
            sess = eng.session("conv-from-disk", True)
            feed, how = eng.start(sess, req_ids, None, spans=req_spans)

            self.assertEqual(how, "cone")
            self.assertTrue(os.path.isfile(sp_path))  # donor's spill file stays intact!
            self.assertEqual(len(sess.imgs), 1)
            self.assertEqual(len(sess.hist) + len(feed), len(req_ids))


if __name__ == "__main__":
    unittest.main()
