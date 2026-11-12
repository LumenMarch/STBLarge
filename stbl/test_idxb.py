"""STBL_IDX_BATCH 的 kernel 对拍（不加载模型）：批量路径（stbl_pf_index_score / stbl_pf_cand / stbl_pf_cand_mask /
stbl_pf_index_topk，每查询自己的键数 nd）与逐位置路径（stbl_index_score + 主机 candidate_mask + partial_sort，
或 stbl_index_topk）逐位相同。用法：python test_idxb.py LIBSTBL.so"""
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
print("idxb kernels:", "ok" if ok else "FAIL")
sys.exit(0 if ok else 1)
