"""Unit tests for stbl/spec_sam.py (ContextSAM + SpecMemory)."""
import os
import tempfile
import unittest
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec_sam


class TestContextSAM(unittest.TestCase):
    def test_exact_match_and_no_self_match(self):
        sam = spec_sam.ContextSAM()
        # Prompt ends with [10, 20, 30, 40, 50]; earlier occurrence followed by [60, 70, 80]
        sam.feed([1, 2, 10, 20, 30, 40, 50, 60, 70, 80, 99, 10, 20, 30, 40, 50])
        cands, mlen = sam.query(max_k=5, min_len=5)
        self.assertEqual(mlen, 5)
        self.assertEqual(cands, [60, 70, 80, 99, 10])

    def test_backwards_extension_past_order_8(self):
        sam = spec_sam.ContextSAM()
        seq = list(range(100, 115))  # 15 tokens
        sam.feed(seq + [777, 888, 999] + seq)
        cands, mlen = sam.query(max_k=3, min_len=8)
        self.assertEqual(mlen, 15)
        self.assertEqual(cands, [777, 888, 999])

    def test_mode_b_extra_does_not_mutate(self):
        sam = spec_sam.ContextSAM()
        sam.feed([10, 20, 30, 40, 50, 60, 70, 80, 10, 20])
        before = len(sam.toks)
        cands, mlen = sam.query(max_k=3, min_len=4, extra=[30, 40])
        self.assertEqual(len(sam.toks), before)
        self.assertEqual(mlen, 4)
        self.assertEqual(cands, [50, 60, 70])

    def test_no_match_below_min_len(self):
        sam = spec_sam.ContextSAM()
        sam.feed([1, 2, 3, 4, 9, 9, 2, 3])
        cands, mlen = sam.query(max_k=4, min_len=4)
        self.assertEqual(cands, [])
        self.assertEqual(mlen, 0)

    def test_compaction_keeps_recent(self):
        sam = spec_sam.ContextSAM(max_tokens=64)
        sam.feed(list(range(1000, 1100)))
        sam.feed([50, 51, 52, 53, 54, 55, 56, 57, 999, 50, 51, 52, 53, 54])
        cands, mlen = sam.query(max_k=4, min_len=5)
        self.assertEqual(mlen, 5)
        self.assertEqual(cands, [55, 56, 57, 999])


class TestSpecMemory(unittest.TestCase):
    def test_learn_propose_and_confidence_gate(self):
        sm = spec_sam.SpecMemory(max_per_order=1024)
        phrase = [10, 11, 12, 13, 14, 15, 16, 17, 18]
        # Learn twice -> below min_hits=3
        sm.learn(phrase)
        sm.learn(phrase)
        cands, order, conf = sm.propose(phrase[:5], max_k=4, min_order=5, min_hits=3, min_prob=0.85)
        self.assertEqual(cands, [])
        # Third verified occurrence passes threshold and chains 4 tokens
        sm.learn(phrase)
        cands, order, conf = sm.propose(phrase[:5], max_k=4, min_order=5, min_hits=3, min_prob=0.85)
        self.assertEqual(cands, [15, 16, 17, 18])
        self.assertEqual(order, 5)
        self.assertAlmostEqual(conf, 1.0)

    def test_conflicting_observation_lowers_confidence(self):
        sm = spec_sam.SpecMemory(max_per_order=1024)
        for _ in range(3):
            sm.learn([1, 2, 3, 4, 5, 6])
        sm.learn([1, 2, 3, 4, 5, 99])  # 3/4 = 0.75 < 0.85
        cands, _, _ = sm.propose([1, 2, 3, 4, 5], max_k=2, min_order=5, min_hits=3, min_prob=0.85)
        self.assertEqual(cands, [])

    def test_atomic_save_load_and_fail_closed(self):
        sm = spec_sam.SpecMemory(max_per_order=1024)
        for _ in range(4):
            sm.learn([21, 22, 23, 24, 25, 26, 27, 28, 29, 30])
        fp = b"0123456789abcdef"
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "spec-memory.bin")
            saved = sm.save(p, fp)
            self.assertGreater(saved, 0)
            self.assertFalse(sm.dirty)

            sm2 = spec_sam.SpecMemory(max_per_order=1024)
            loaded = sm2.load(p, fp)
            self.assertEqual(loaded, saved)
            cands, order, _ = sm2.propose([21, 22, 23, 24, 25], max_k=5, min_order=5, min_hits=3, min_prob=0.85)
            self.assertEqual(cands, [26, 27, 28, 29, 30])
            self.assertEqual(order, 5)

            # Wrong fingerprint -> fail closed (0 loaded)
            sm3 = spec_sam.SpecMemory(max_per_order=1024)
            self.assertEqual(sm3.load(p, b"fedcba9876543210"), 0)

            # Corrupted byte -> SHA-256 fail closed (0 loaded)
            with open(p, "rb") as f:
                raw = bytearray(f.read())
            raw[len(raw) // 2] ^= 0xFF
            with open(p, "wb") as f:
                f.write(raw)
            sm4 = spec_sam.SpecMemory(max_per_order=1024)
            self.assertEqual(sm4.load(p, fp), 0)

    def test_engram_manifest_ctypes_binary_roundtrip(self):
        import ctypes, hashlib, struct
        keys = [1, (1 << 48) | 42, (1 << 48) | 999999]
        arr = (ctypes.c_uint64 * len(keys))(*keys)
        fp16 = b"0123456789abcdef"
        body = struct.pack("<4sI16sI", b"STEG", 1, fp16, len(keys)) + ctypes.string_at(arr, len(keys) * 8)
        raw = body + hashlib.sha256(body).digest()
        hdr_sz = 28
        self.assertEqual(hashlib.sha256(raw[:-32]).digest(), raw[-32:])
        magic, ver, fp_r, cnt = struct.unpack("<4sI16sI", raw[:hdr_sz])
        self.assertEqual((magic, ver, fp_r, cnt), (b"STEG", 1, fp16, 3))
        decoded = list(struct.unpack("<3Q", raw[hdr_sz:hdr_sz + cnt * 8]))
        self.assertEqual(decoded, keys)


if __name__ == "__main__":
    unittest.main()
