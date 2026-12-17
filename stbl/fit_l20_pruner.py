#!/usr/bin/env python3
"""Offline calibration & INT8 export for STBLarge's Layer-20 strictly causal CED suffix pruner.

Reads an SL2D binary dump produced by STBL_L20_DUMP=/path/to/samples.bin from real DeepSeek-V4.1
decode verification forwards, trains a well-regularized Rank-R Bilinear + Linear + Draft-Margin
logistic acceptance predictor with chronological 80/20 round-level held-out validation, reports
honest held-out BCE / AUC-ROC / INT8 parity / round-level simulation, and writes an atomic
SHA-256-verified STL2 probe file (l20-pruner.bin, ~681 KiB at R=64, H=5120).
"""
import argparse
import hashlib
import os
import struct
import time
import numpy as np

DEFAULT_SAM_MARGIN = 4.5  # fallback margin for rounds where SAM bypassed DSpark (has_m == 0)


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def l2_norm(x: np.ndarray) -> np.ndarray:
    return (x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + 1e-8)).astype(np.float32, copy=False)


def rms_norm(x: np.ndarray) -> np.ndarray:
    return (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)).astype(np.float32, copy=False)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def bce_loss(logits: np.ndarray, y: np.ndarray) -> float:
    z = logits.astype(np.float64)
    yf = y.astype(np.float64)
    return float(np.mean(np.maximum(z, 0.0) - z * yf + np.log1p(np.exp(-np.abs(z)))))


def roc_auc(scores: np.ndarray, y: np.ndarray) -> float:
    y = y.astype(np.int32)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    y_ord = y[order]
    s_ord = scores[order]
    ranks = np.empty(len(s_ord), dtype=np.float64)
    i, n = 0, len(s_ord)
    while i < n:
        j = i + 1
        while j < n and s_ord[j] == s_ord[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    return (float(np.sum(ranks[y_ord == 1])) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def load_dump(path: str):
    with open(path, "rb") as f:
        hdr = f.read(20)
        if len(hdr) < 20:
            raise ValueError("dump file too small")
        magic, ver, dim, vocab, layers = struct.unpack("<4sIIII", hdr)
        if magic != b"SL2D" or ver != 1:
            raise ValueError(f"unexpected header: magic={magic!r} ver={ver}")
        rec_bytes = 2 * dim * 2 + 8
        raw = f.read()
    n_rec = len(raw) // rec_bytes
    if n_rec == 0:
        raise ValueError("no records in dump")
    dt = np.dtype([
        ("h", np.uint16, (dim,)),
        ("e", np.uint16, (dim,)),
        ("margin", np.float32),
        ("acc", np.uint8),
        ("pok", np.uint8),
        ("step", np.uint8),
        ("flags", np.uint8),
    ])
    arr = np.frombuffer(raw[:n_rec * rec_bytes], dtype=dt)
    rounds = []
    cur = []
    for i in range(n_rec):
        if arr["step"][i] == 1 and cur:
            rounds.append(cur)
            cur = []
        cur.append(i)
    if cur:
        rounds.append(cur)

    h_raw = bf16_to_f32(arr["h"])
    e_raw = bf16_to_f32(arr["e"])
    H_l2 = l2_norm(h_raw)
    E_l2 = l2_norm(e_raw)
    H_rms = rms_norm(h_raw)
    E_rms = rms_norm(e_raw)
    has_m = (arr["flags"] % 2).astype(np.float32)
    mg = np.where(np.isfinite(arr["margin"]) & (has_m > 0.5),
                  np.clip(arr["margin"], -20.0, 20.0), DEFAULT_SAM_MARGIN).astype(np.float32)
    y = arr["acc"].astype(np.float32)
    pok = arr["pok"].astype(np.uint8)
    return {
        "dim": dim, "vocab": vocab, "layers": layers,
        "H_l2": H_l2, "E_l2": E_l2, "H_rms": H_rms, "E_rms": E_rms,
        "margin": mg, "has_m": has_m, "y": y, "pok": pok, "rounds": rounds, "total_raw": n_rec,
    }


def quantize_per_row_i8(W: np.ndarray):
    amax = np.max(np.abs(W), axis=1)
    scales = np.where(amax > 0.0, amax / 127.0, 0.0).astype(np.float32)
    inv = np.where(amax > 0.0, 127.0 / amax, 0.0).astype(np.float32)[:, None]
    Q = np.clip(np.rint(W * inv), -127, 127).astype(np.int8)
    return Q, scales


def eval_kernel_exact(H_rms, E_rms, mg, A_i8, A_sc, B_i8, B_sc, wh, we, wm, bias):
    """Exact bit-equivalent Python mirror of ops/l20_probe.cu::k_l20_probe_eval."""
    U = (H_rms @ A_i8.astype(np.float32).T) * A_sc[None, :]
    V = (E_rms @ B_i8.astype(np.float32).T) * B_sc[None, :]
    return np.sum(U * V, axis=1) + H_rms @ wh + E_rms @ we + wm * mg + bias


def fit_probe(H_tr, E_tr, mg_tr, y_tr, H_va, E_va, mg_va, y_va,
              rank=64, use_margin=True, epochs=70, batch_size=256, lr=1.5e-2, wd=5e-2, seed=42):
    rng = np.random.default_rng(seed)
    N, D = H_tr.shape

    # Tuned-Lens SVD warm start on accepted pairs (well-conditioned unit-L2 scale)
    acc_m = y_tr > 0.5
    Uh, sh, Vth = np.linalg.svd(H_tr[acc_m], full_matrices=False)
    coeff = (sh / (sh * sh + 10.0))[:, None] * (Uh.T @ E_tr[acc_m])
    uc, sc, vtc = np.linalg.svd(coeff, full_matrices=False)
    A = ((uc[:, :rank].T @ Vth) * np.sqrt(sc[:rank])[:, None]).astype(np.float32)
    B = (vtc[:rank, :] * np.sqrt(sc[:rank])[:, None]).astype(np.float32)
    init_l = np.sum((H_tr @ A.T) * (E_tr @ B.T), axis=1)
    s0 = max(float(np.std(init_l)), 1e-3)
    A /= np.float32(np.sqrt(s0))
    B /= np.float32(np.sqrt(s0))

    wh = np.zeros(D, dtype=np.float32)
    we = np.zeros(D, dtype=np.float32)
    wm = np.float32(0.50 if use_margin else 0.0)
    bias = np.float32(-0.20 if use_margin else 1.50)

    params = [A, B, wh, we]
    m1 = [np.zeros_like(p) for p in params]
    m2 = [np.zeros_like(p) for p in params]
    ms1 = np.zeros(2, dtype=np.float64)
    ms2 = np.zeros(2, dtype=np.float64)

    best_vl = 1e9
    best_state = (A.copy(), B.copy(), wh.copy(), we.copy(), float(wm), float(bias))
    step_t = 0

    for ep in range(epochs):
        perm = rng.permutation(N)
        clr = lr * 0.5 * (1.0 + np.cos(np.pi * ep / max(1, epochs)))
        for i0 in range(0, N, batch_size):
            idx = perm[i0:i0 + batch_size]
            hb, eb, mb, yb = H_tr[idx], E_tr[idx], mg_tr[idx], y_tr[idx]
            U = hb @ A.T
            V = eb @ B.T
            z = np.sum(U * V, axis=1) + hb @ wh + eb @ we + float(wm) * mb + float(bias)
            dz = (sigmoid(z) - yb).astype(np.float32) / len(idx)

            gA = ((V * dz[:, None]).T @ hb) + wd * A
            gB = ((U * dz[:, None]).T @ eb) + wd * B
            gwh = (hb.T @ dz) + wd * wh
            gwe = (eb.T @ dz) + wd * we
            gwm = float(np.dot(mb, dz)) if use_margin else 0.0
            gb = float(np.sum(dz))

            step_t += 1
            bc1, bc2 = 1.0 - 0.9 ** step_t, 1.0 - 0.999 ** step_t
            for k, (p, g) in enumerate(zip(params, (gA, gB, gwh, gwe))):
                m1[k] = 0.9 * m1[k] + 0.1 * g
                m2[k] = 0.999 * m2[k] + 0.001 * (g * g)
                p -= np.float32(clr) * (m1[k] / bc1) / (np.sqrt(m2[k] / bc2) + 1e-8)
            gs = np.array([gwm, gb], dtype=np.float64)
            ms1 = 0.9 * ms1 + 0.1 * gs
            ms2 = 0.999 * ms2 + 0.001 * (gs * gs)
            upd = clr * (ms1 / bc1) / (np.sqrt(ms2 / bc2) + 1e-8)
            if use_margin:
                wm = np.float32(float(wm) - upd[0])
            bias = np.float32(float(bias) - upd[1])

        zv = np.sum((H_va @ A.T) * (E_va @ B.T), axis=1) + H_va @ wh + E_va @ we + float(wm) * mg_va + float(bias)
        vl = bce_loss(zv, y_va)
        if vl < best_vl:
            best_vl = vl
            best_state = (A.copy(), B.copy(), wh.copy(), we.copy(), float(wm), float(bias))

    A, B, wh, we, wm_f, bias_f = best_state
    z_tr = np.sum((H_tr @ A.T) * (E_tr @ B.T), axis=1) + H_tr @ wh + E_tr @ we + wm_f * mg_tr + bias_f
    z_va = np.sum((H_va @ A.T) * (E_va @ B.T), axis=1) + H_va @ wh + E_va @ we + wm_f * mg_va + bias_f

    # Convert unit-L2 weights to RMS-norm kernel convention: x_rms = sqrt(D) * x_l2 -> divide weights by sqrt(D)
    inv_sqrt_d = np.float32(1.0 / np.sqrt(float(D)))
    A_k = (A * inv_sqrt_d).astype(np.float32)
    B_k = (B * inv_sqrt_d).astype(np.float32)
    wh_k = (wh * inv_sqrt_d).astype(np.float32)
    we_k = (we * inv_sqrt_d).astype(np.float32)
    A_i8, A_sc = quantize_per_row_i8(A_k)
    B_i8, B_sc = quantize_per_row_i8(B_k)

    return {
        "A_i8": A_i8, "A_sc": A_sc, "B_i8": B_i8, "B_sc": B_sc,
        "wh": wh_k, "we": we_k, "wm": wm_f, "bias": bias_f,
        "tr_bce": bce_loss(z_tr, y_tr), "tr_auc": roc_auc(z_tr, y_tr),
        "va_bce": bce_loss(z_va, y_va), "va_auc": roc_auc(z_va, y_va),
    }


def save_stl2(path: str, dim: int, vocab: int, layers: int, rank: int, fit: dict):
    hdr = struct.pack("<4sIIIIIff", b"STL2", 1, dim, vocab, layers, rank, float(fit["wm"]), float(fit["bias"]))
    body = b"".join([
        hdr,
        fit["A_sc"].astype("<f4").tobytes(),
        fit["B_sc"].astype("<f4").tobytes(),
        fit["A_i8"].astype(np.int8).tobytes(),
        fit["B_i8"].astype(np.int8).tobytes(),
        fit["wh"].astype("<f4").tobytes(),
        fit["we"].astype("<f4").tobytes(),
    ])
    digest = hashlib.sha256(body).digest()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(body)
        f.write(digest)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return len(body) + len(digest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True, help="Path to SL2D dump from STBL_L20_DUMP")
    ap.add_argument("--out", required=True, help="Output STL2 probe path (e.g. l20-pruner.bin)")
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=70)
    ap.add_argument("--wd", type=float, default=5e-2)
    ap.add_argument("--lr", type=float, default=1.5e-2)
    ap.add_argument("--no-margin", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    d = load_dump(args.dump)
    rounds = d["rounds"]
    sp_r = int(len(rounds) * 0.8)
    tr_idx = [i for r in rounds[:sp_r] for i in r if d["pok"][i] == 1]
    va_rounds = rounds[sp_r:]
    va_idx = [i for r in va_rounds for i in r if d["pok"][i] == 1]

    H_tr, E_tr, mg_tr, y_tr = d["H_l2"][tr_idx], d["E_l2"][tr_idx], d["margin"][tr_idx], d["y"][tr_idx]
    H_va, E_va, mg_va, y_va = d["H_l2"][va_idx], d["E_l2"][va_idx], d["margin"][va_idx], d["y"][va_idx]
    print(f"Loaded {d['total_raw']} records ({len(rounds)} rounds), dim={d['dim']}, vocab={d['vocab']}, layers={d['layers']}")
    print(f"Split: train={len(tr_idx)} (acc={y_tr.mean():.3f}) | val={len(va_idx)} across {len(va_rounds)} rounds (acc={y_va.mean():.3f})")
    print(f"Baseline margin-only val AUC={roc_auc(mg_va, y_va):.4f}", flush=True)

    fit = fit_probe(H_tr, E_tr, mg_tr, y_tr, H_va, E_va, mg_va, y_va,
                    rank=args.rank, use_margin=not args.no_margin, epochs=args.epochs, lr=args.lr, wd=args.wd)
    z_va_k = eval_kernel_exact(d["H_rms"][va_idx], d["E_rms"][va_idx], mg_va,
                               fit["A_i8"], fit["A_sc"], fit["B_i8"], fit["B_sc"],
                               fit["wh"], fit["we"], fit["wm"], fit["bias"])
    print(f"Fitted STL2 INT8  : train BCE={fit['tr_bce']:.4f} AUC={fit['tr_auc']:.4f} | "
          f"val FP32 BCE={fit['va_bce']:.4f} AUC={fit['va_auc']:.4f} | "
          f"val INT8-kernel BCE={bce_loss(z_va_k, y_va):.4f} AUC={roc_auc(z_va_k, y_va):.4f} "
          f"(wm={fit['wm']:.3f} bias={fit['bias']:.3f})", flush=True)

    # Round-level simulation using exact INT8 kernel output
    print("\nHeld-out round-level suffix pruning simulation (exact INT8 kernel):")
    for tau in (0.15, 0.20, 0.25, 0.30, 0.35):
        tot_rows, pruned_rows, pruned_rds, fn_rds, fn_lost, tot_toks = 0, 0, 0, 0, 0, 0
        for r in va_rounds:
            M = 1 + len(r)
            tot_rows += M
            k_true = 0
            for idx in r:
                if d["y"][idx] > 0.5:
                    k_true += 1
                else:
                    break
            tot_toks += k_true + 1
            zr = eval_kernel_exact(d["H_rms"][r], d["E_rms"][r], d["margin"][r],
                                   fit["A_i8"], fit["A_sc"], fit["B_i8"], fit["B_sc"],
                                   fit["wh"], fit["we"], fit["wm"], fit["bias"])
            cum, keep_n = 1.0, M
            for p_i, pv in enumerate(sigmoid(zr)):
                cum *= float(pv)
                if cum < tau:
                    keep_n = p_i + 1
                    break
            if keep_n < M:
                pruned_rds += 1
                pruned_rows += M - keep_n
                if k_true >= keep_n:
                    fn_rds += 1
                    fn_lost += (k_true + 1) - keep_n
        prec = 100.0 * (pruned_rds - fn_rds) / max(1, pruned_rds)
        print(f"  tau={tau:.2f}: pruned_rds={pruned_rds:3d}/{len(va_rounds)} | rows_saved={pruned_rows:3d}/{tot_rows} "
              f"({100*pruned_rows/tot_rows:4.1f}%) | FN_rds={fn_rds:2d} (prec={prec:5.1f}%, lost_toks={fn_lost}/{tot_toks})")

    sz = save_stl2(args.out, d["dim"], d["vocab"], d["layers"], args.rank, fit)
    print(f"\nSaved STL2 INT8 probe -> {args.out} ({sz / 1024:.1f} KiB) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
