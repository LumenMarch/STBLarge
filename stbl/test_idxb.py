"""STBL_IDX_BATCH 的 kernel 对拍（不加载模型）：批量路径（stbl_pf_index_score / stbl_pf_cand / stbl_pf_cand_mask /
stbl_pf_index_topk，每查询自己的键数 nd）与逐位置路径（stbl_index_score + 主机 candidate_mask + partial_sort，
或 stbl_index_topk）逐位相同；STBL_IDX_CAND 的 stbl_pf_index_cand（只给保留块的键打分）与全量打分 + 掩码 + top-k
逐位相同；STBL_IDX_TOPK_MB 的长行多 block top-k 与单 block 逐位相同。用法：python test_idxb.py LIBSTBL.so"""
import ctypes
import sys

import torch

lib = ctypes.CDLL(sys.argv[1])
P, I, Z = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t
lib.stbl_index_score.argtypes = [P, P, P, P, I, I, I, P]
lib.stbl_index_topk.argtypes = [P, P, I, I, I, P]
lib.stbl_pf_index_score.argtypes = [P, Z, P, P, P, P, I, I, I, P]
lib.stbl_pf_index_topk.argtypes = [P, I, P, Z, P, I, I, I, P]
lib.stbl_pf_cand.argtypes = [P, Z, P, Z, P, P, P, Z, P, I, I, I, I, P]
lib.stbl_pf_cand_mask.argtypes = [P, Z, P, Z, P, I, I, I, P]
lib.stbl_pf_index_cand.argtypes = [P, I, P, Z, P, P, P, P, P, P, Z, P, P, I, I, I, I, I, I, I, P]
dev = "cuda"
torch.manual_seed(0)
p = lambda t: t.data_ptr()
IH, D, K, OFF = 32, 128, 512, 128


def bfv(*shape, scale=1.0):  # bf16 值的 fp32
    return (torch.randn(*shape, device=dev) * scale).to(torch.bfloat16).float().contiguous()


def host_topk(s, k):  # index_pick 主机路径：partial_sort（大者先、并列下标小者先），再升序
    o = sorted(range(len(s)), key=lambda i: (-s[i], i))[:k]
    return sorted(o)


def host_cand(s, blocks, block):  # candidate_mask
    n = len(s)
    nb = (n + block - 1) // block
    bs = [float("-inf")] * nb
    for i in range(n):
        bs[i // block] = max(bs[i // block], s[i])
    bs[(n - 1) // block] = float("inf")
    o = sorted(range(nb), key=lambda b: (-bs[b], b))[: min(blocks, nb)]
    keep = [0] * n
    for b in o:
        if bs[b] > float("-inf"):
            for i in range(b * block, min(n, (b + 1) * block)):
                keep[i] = 1
    return keep


def case(nd, mh_on, blocks, block, total):
    nq = len(nd)
    q, k, w = bfv(nq, IH, D, scale=0.5), bfv(total, D, scale=0.5), bfv(nq, IH)
    q2, w2 = bfv(nq, IH, D, scale=0.5), bfv(nq, IH)  # 候选层之后的一层（同一组键，换查询）
    lds = total + 8
    ldk = total // block + 8
    nd_t = torch.tensor(nd, device=dev, dtype=torch.int32)
    md_t = torch.tensor([n if on else 0 for n, on in zip(nd, mh_on)], device=dev, dtype=torch.int32)
    maxn, maxm = max(nd), int(md_t.max())
    ok = True
    keep = torch.zeros(nq * ldk, device=dev, dtype=torch.uint8)
    bsb = torch.zeros(nq * ldk, device=dev)
    nb = torch.zeros(nq, device=dev, dtype=torch.int32)
    cp = torch.zeros(nq * blocks, device=dev, dtype=torch.int32)
    host_keep = [None] * nq
    for layer, (qq, ww) in enumerate([(q, w), (q2, w2)]):
        sc = torch.full((nq * lds,), float("nan"), device=dev)
        picks = torch.full((nq * K,), -1, device=dev, dtype=torch.int32)
        if maxn > K:
            lib.stbl_pf_index_score(p(sc), lds, p(qq), p(k), p(ww), p(nd_t), maxn, IH, nq, None)
        if maxm > 0:
            if layer == 0:
                lib.stbl_pf_cand(p(keep), ldk, p(bsb), ldk, p(nb), p(cp), p(sc), lds, p(md_t), maxm, nq, block, blocks, None)
            else:
                lib.stbl_pf_cand_mask(p(sc), lds, p(keep), ldk, p(md_t), maxm, nq, block, None)
        lib.stbl_pf_index_topk(p(picks), K, p(sc), lds, p(nd_t), nq, K, OFF, None)
        torch.cuda.synchronize()
        for y in range(nq):
            n = nd[y]
            kk = min(K, n)
            got = picks[y * K: y * K + kk].tolist()
            if n == 0:
                continue
            ref = torch.empty(n, device=dev)
            if n > K or mh_on[y]:
                lib.stbl_index_score(p(ref), p(qq[y]), p(k), p(ww[y]), n, IH, D, None)
                torch.cuda.synchronize()
                if n > K and not mh_on[y] and not torch.equal(ref.view(torch.int32), sc[y * lds: y * lds + n].view(torch.int32)):
                    print(f"FAIL score layer {layer} query {y} n {n}")
                    ok = False
            if not mh_on[y]:  # 解码的设备路径
                rp = torch.full((K,), -1, device=dev, dtype=torch.int32)
                lib.stbl_index_topk(p(rp), p(ref), n, K, OFF, None)
                torch.cuda.synchronize()
                want = rp[:kk].tolist()
            else:  # 主机候选路径
                s = ref.tolist()
                if layer == 0:
                    host_keep[y] = host_cand(s, blocks, block)
                else:
                    s = [v if host_keep[y][i] else float("-inf") for i, v in enumerate(s)]
                want = [i + OFF for i in host_topk(s, kk)]
            if got != want:
                print(f"FAIL picks layer {layer} query {y} n {n}: {sum(a != b for a, b in zip(got, want))} differ")
                ok = False
    return ok


def qkw(nq, total, ties):
    if ties:  # 取值 {-0.5, 0, 0.5}、一半头权重为 0：大量同分
        f = lambda *s: torch.randint(-1, 2, s, device=dev).float() * 0.5
        return f(nq, IH, D), f(total, D), (torch.rand(nq, IH, device=dev) < 0.5).float()
    return bfv(nq, IH, D, scale=0.5), bfv(total, D, scale=0.5), bfv(nq, IH)


def case_cand(nd, mh_on, blocks, block, total, ties=False, keep_p=None):
    """STBL_IDX_CAND：候选层之后一层，stbl_pf_index_cand 与原路径（stbl_pf_index_score 全量 + stbl_pf_cand_mask +
    stbl_pf_index_topk）比：picks 逐位相同，压缩行每个分数与原路径同一键的分数逐位相同。保留块由候选层
    （stbl_pf_cand）选；keep_p 时改成按概率随机保留（列表容量放大到全部块），可以少于 K 个键（走 -inf 门槛的退路）。"""
    nq = len(nd)
    lds, ldk = total + 8, total // block + 8
    nd_t = torch.tensor(nd, device=dev, dtype=torch.int32)
    md_t = torch.tensor([n if on else 0 for n, on in zip(nd, mh_on)], device=dev, dtype=torch.int32)
    maxn, maxm = max(nd), int(md_t.max())
    keep = torch.zeros(nq * ldk, device=dev, dtype=torch.uint8)
    q, k, w = qkw(nq, total, ties)
    if keep_p is None:
        cap = blocks
        sc = torch.full((nq * lds,), float("nan"), device=dev)
        lib.stbl_pf_index_score(p(sc), lds, p(q), p(k), p(w), p(nd_t), maxn, IH, nq, None)
        bsb = torch.zeros(nq * ldk, device=dev)
        nb = torch.zeros(nq, device=dev, dtype=torch.int32)
        cp = torch.zeros(nq * blocks, device=dev, dtype=torch.int32)
        lib.stbl_pf_cand(p(keep), ldk, p(bsb), ldk, p(nb), p(cp), p(sc), lds, p(md_t), maxm, nq, block, blocks, None)
    else:
        cap = ldk
        for y in range(nq):
            if mh_on[y]:
                nby = (nd[y] + block - 1) // block
                keep[y * ldk: y * ldk + nby] = (torch.rand(nby, device=dev) < keep_p).to(torch.uint8)
    q2, _, w2 = qkw(nq, 1, ties)
    full = torch.full((nq * lds,), float("nan"), device=dev)
    lib.stbl_pf_index_score(p(full), lds, p(q2), p(k), p(w2), p(nd_t), maxn, IH, nq, None)
    torch.cuda.synchronize()
    ref_sc = full.clone()
    lib.stbl_pf_cand_mask(p(full), lds, p(keep), ldk, p(md_t), maxm, nq, block, None)
    rp = torch.full((nq * K,), -1, device=dev, dtype=torch.int32)
    lib.stbl_pf_index_topk(p(rp), K, p(full), lds, p(nd_t), nq, K, OFF, None)
    sc2 = torch.full((nq * lds,), float("nan"), device=dev)
    pk = torch.full((nq * K,), -1, device=dev, dtype=torch.int32)
    bl = torch.zeros(nq * cap, device=dev, dtype=torch.int32)
    bc = torch.zeros(nq, device=dev, dtype=torch.int32)
    maxl = max(min(n, cap * block) if on else n for n, on in zip(nd, mh_on))
    lib.stbl_pf_index_cand(p(pk), K, p(sc2), lds, p(q2), p(k), p(w2), p(nd_t), p(md_t), p(keep), ldk, p(bl), p(bc), maxl, nq,
                           block, cap, IH, K, OFF, None)
    torch.cuda.synchronize()
    ok, fb = True, 0
    for y in range(nq):
        n = nd[y]
        kk = min(K, n)
        if not torch.equal(pk[y * K: y * K + kk], rp[y * K: y * K + kk]):
            print(f"FAIL cand picks query {y} n {n}: {int((pk[y * K: y * K + kk] != rp[y * K: y * K + kk]).sum())} differ")
            ok = False
        if mh_on[y]:
            kb = keep[y * ldk: y * ldk + (n + block - 1) // block].nonzero().flatten()
            keys = (kb[:, None] * block + torch.arange(block, device=dev)).flatten()
            keys = keys[keys < n]
            fb += len(keys) < K or int((ref_sc[y * lds + keys] > float("-inf")).sum()) < K
        else:
            keys = torch.arange(n, device=dev)
        got = sc2[y * lds: y * lds + len(keys)]
        if not torch.equal(got.view(torch.int32), ref_sc[y * lds + keys].view(torch.int32)):
            print(f"FAIL cand scores query {y} n {n} keys {len(keys)}")
            ok = False
    ties_n = 0
    for y in range(nq):  # 同分量：第 K 大分数在本行出现的次数
        if nd[y] > K:
            row = full[y * lds: y * lds + nd[y]]
            kth = row.topk(K).values[-1]
            ties_n = max(ties_n, int((row == kth).sum()))
    print(f"cand case nq {nq} n {min(nd)}..{maxn} blocks {blocks}x{block} ties {ties} keep_p {keep_p}: "
          f"{'ok' if ok else 'FAIL'}; queries below K kept (fallback) {fb}; max ties at the K-th score {ties_n}")
    return ok


ok = True
# 小参数让候选块真的被筛掉（nb 远大于 blocks）；查询混合：过门槛 / 没过 / 0 键 / 不足 K
ok &= case([0, 300, 513, 5000, 5001, 5001, 5002, 5003], [0, 0, 0, 0, 1, 1, 1, 1], 16, 8, 6000)
ok &= case([4097, 4097, 4098, 4098, 4098, 4098, 4099, 4099], [0, 0, 1, 1, 1, 1, 1, 1], 64, 8, 5000)
# 实际参数（2048 块 × 8）：压缩位置 > 16384 时才会筛块
ok &= case([20000, 20001, 20001, 20002, 20002, 20002, 20003, 20003], [1] * 8, 2048, 8, 20010)
ok &= case([5600, 5600, 5601, 5601], [1, 1, 1, 1], 2048, 8, 5610)  # 22.4k 样本的量级：全部块保留
# 门槛以下（不筛块）：τ（约 5k 位置）/ lbv2-66f39aa7（15.8k）量级的验证前向，及单位置前向
ok &= case([1250, 1250, 1251, 1251, 1251, 1252], [0] * 6, 2048, 8, 1260)
ok &= case([3950, 3951, 3951, 3952, 3952, 3952, 3953, 3953], [0] * 8, 2048, 8, 3960)
ok &= case([3953], [0], 2048, 8, 3960)
# STBL_IDX_CAND（候选层之后的层只给保留块的键打分）。实际参数 2048 块 × 8：跨门槛的验证前向（过 / 没过混合）
ok &= case_cand([16383, 16384, 16385, 16386, 16387, 16388, 16389, 16390], [0, 0, 1, 1, 1, 1, 1, 1], 2048, 8, 16400)
ok &= case_cand([20000, 20001, 20001, 20002, 20002, 20002, 20003, 20003], [1] * 8, 2048, 8, 20010)
ok &= case_cand([20000, 20001, 20002, 20003], [1] * 4, 2048, 8, 20010, ties=True)
# 128k / 256k 的解码形状（3 个查询）与预填一组 64 个查询
ok &= case_cand([131070, 131071, 131072], [1] * 3, 2048, 8, 131080)
ok &= case_cand([262142, 262143, 262144], [1] * 3, 2048, 8, 262150)
ok &= case_cand([262142, 262143, 262144], [1] * 3, 2048, 8, 262150, ties=True)
ok &= case_cand(list(range(131009, 131073)), [1] * 64, 2048, 8, 131080)
ok &= case_cand(list(range(262081, 262145)), [1] * 64, 2048, 8, 262150, ties=True)
ok &= case_cand(list(range(16353, 16417)), [int(n > 16384) for n in range(16353, 16417)], 2048, 8, 16420, ties=True)
# 保留的键不足 K 个（-inf 门槛的退路）：小参数 16 块 × 8 = 128 键 < 512；随机保留块（含一块不留、键数 <= K 的查询）
ok &= case_cand([0, 300, 513, 5000, 5001, 5001, 5002, 5003], [0, 0, 0, 0, 1, 1, 1, 1], 16, 8, 6000)
ok &= case_cand([5000, 5001, 5002, 5003], [1] * 4, 16, 8, 6000, ties=True)
ok &= case_cand([5000, 5001, 5002, 5003, 3000, 3001], [1] * 6, 64, 8, 6000, keep_p=0.01)
ok &= case_cand([5000, 5001, 300, 513, 3000, 3001], [1] * 6, 64, 8, 6000, keep_p=0.3, ties=True)
ok &= case_cand([5000, 5001, 5002, 5003], [1] * 4, 64, 8, 6000, keep_p=0.0)


def mb_scores(n, kind):  # 一行 n 个分数（fp32 存 bf16 值）
    if kind == "rand":
        return bfv(n)
    if kind == "ties":  # 只有 8 种值：每种约 n / 8 个并列
        return torch.randint(0, 8, (n,), device=dev).float() * 0.5
    if kind == "inf":  # 约 99% 为 -inf（像块外置 -inf），有限值的个数可能不足 K
        return torch.where(torch.rand(n, device=dev) < 0.01, bfv(n), torch.tensor(float("-inf"), device=dev))
    if kind == "inf_few":  # 只有 100 个有限值：第 K 名是 -inf，-inf 大量并列
        s = torch.full((n,), float("-inf"), device=dev)
        s[torch.randperm(n, device=dev)[:100]] = bfv(100)
        return s
    if kind == "zero":  # +0 / -0 混合（fkey 视为相同）加少量正值
        s = torch.where(torch.rand(n, device=dev) < 0.5, torch.tensor(0.0, device=dev), torch.tensor(-0.0, device=dev))
        s[torch.randperm(n, device=dev)[:300]] = 1.0
        return s
    return torch.full((n,), 0.25, device=dev)  # const：全部同分


def case_mb(nd, kind, k=K):
    """STBL_IDX_TOPK_MB：同一组分数，stbl_pf_index_topk 开 / 关两种模式的 picks（下标与顺序）逐位相同。"""
    nq, total = len(nd), max(nd)
    lds = total + 8
    nd_t = torch.tensor(nd, device=dev, dtype=torch.int32)
    sc = torch.full((nq * lds,), float("nan"), device=dev)
    for y, n in enumerate(nd):
        sc[y * lds: y * lds + n] = mb_scores(n, kind)
    got = []
    for mode in (0, 1):
        lib.stbl_pf_index_topk_mode(mode)
        pk = torch.full((nq * k,), -1, device=dev, dtype=torch.int32)
        lib.stbl_pf_index_topk(p(pk), k, p(sc), lds, p(nd_t), nq, k, OFF, None)
        torch.cuda.synchronize()
        got.append(pk)
    ok = True
    for y, n in enumerate(nd):
        kk = min(k, n)
        a, b = got[0][y * k: y * k + kk], got[1][y * k: y * k + kk]
        if not torch.equal(a, b):
            print(f"FAIL mb picks query {y} n {n} kind {kind} k {k}: {int((a != b).sum())} differ")
            ok = False
    print(f"mb case nq {nq} n {min(nd)}..{total} kind {kind} k {k}: {'ok' if ok else 'FAIL'}")
    return ok


def case_mb_cand(nd, kind, blocks=2048, block=8):
    """stbl_pf_cand 里的块 top-k（块数过门槛时走多 block）开 / 关两种模式：保留块与 cpicks 逐位相同。"""
    nq, total = len(nd), max(nd)
    lds, ldk = total + 8, total // block + 8
    nd_t = torch.tensor(nd, device=dev, dtype=torch.int32)
    sc = torch.full((nq * lds,), float("nan"), device=dev)
    for y, n in enumerate(nd):
        sc[y * lds: y * lds + n] = mb_scores(n, kind)
    res = []
    for mode in (0, 1):
        lib.stbl_pf_index_topk_mode(mode)
        keep = torch.zeros(nq * ldk, device=dev, dtype=torch.uint8)
        bsb = torch.zeros(nq * ldk, device=dev)
        nb = torch.zeros(nq, device=dev, dtype=torch.int32)
        cp = torch.full((nq * blocks,), -1, device=dev, dtype=torch.int32)
        lib.stbl_pf_cand(p(keep), ldk, p(bsb), ldk, p(nb), p(cp), p(sc), lds, p(nd_t), total, nq, block, blocks, None)
        torch.cuda.synchronize()
        res.append((keep, cp))
    ok = torch.equal(res[0][0], res[1][0]) and torch.equal(res[0][1], res[1][1])
    print(f"mb cand case nq {nq} n {min(nd)}..{total} kind {kind}: {'ok' if ok else 'FAIL'}")
    return ok


# STBL_IDX_TOPK_MB（长行 top-k 多 block）：门槛 32768 两侧、64k～1M 的解码形状、预填一组 64 个查询、k = 2048
lib.stbl_pf_index_topk_mode.argtypes = [I]
M1 = 1 << 20
for kind in ("rand", "ties", "inf", "inf_few", "zero", "const"):
    ok &= case_mb([32767, 32768, 32769, 49151, 65535, 65536, 65537], kind)
    ok &= case_mb([M1 - 2, M1 - 1, M1], kind)
for kind in ("rand", "ties", "inf"):
    ok &= case_mb([100003, 262143, 262144, 524287], kind)
    ok &= case_mb([1000000 + 37 * i for i in range(3)], kind)
    ok &= case_mb([300, 513, 16383, 16385, 40000, 131071], kind, k=2048)
ok &= case_mb(list(range(M1 - 63, M1 + 1)), "ties")
ok &= case_mb([M1 - 63 + i if i % 2 else 30000 + i for i in range(64)], "rand")
for kind in ("rand", "ties", "inf_few"):
    ok &= case_mb_cand([M1 - 2, M1 - 1, M1], kind)
    ok &= case_mb_cand([262144, 600001, 999999], kind)
print("idxb kernels:", "ok" if ok else "FAIL")
sys.exit(0 if ok else 1)
