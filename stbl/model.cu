// STBLarge DeepSeek-V4.1 decode engine: the official inference/model.py forward, for one position or a
// few consecutive positions at a time (bit for bit the same), on the official safetensors checkpoint directory (its
// config.json and Engram layout read through ckpt_meta.py). Routed experts stay on SSD and are read into a
// GPU LRU cache, each matrix in the checkpoint's layout (its FP4 codes, then its E8M0 scales; the expert kernels decode
// that layout; STBL_MX_PACK=1: repacked on the GPU into 17-byte MXFP4 blocks instead, as before); Engram rows are read from the files on lookup;
// the token embedding rows are read from the file when a token is embedded (STBL_EMBED_RESIDENT=1 keeps the table on
// the GPU instead, 1.2 GiB less for the expert cache); everything else is resident on the GPU.
// STBL_DUMP=FILE appends the residual stream (hc x dim fp32) after every layer of every token;
// STBL_DUMP_ROUTES=FILE appends the routed expert ids (int32, top-k order) of every layer.
// STBL_DUMP_MOE=FILE appends, for every MoE layer of every forward: int32 layer, positions n, first
// position; int32 routed ids [n][top-k]; the router inputs [n][dim] as bf16 (round to nearest even).
// STBL_SPEC_LOG=FILE (sim/spec_eval.py): while a layer waits for its missing experts, runs the next layer's front half
// (Engram, hc, attention, hc, ffn norm, router) on the stream the layer gives without them (attention, shared expert
// and the cached experts' outputs), on scratch buffers, its cache writes undone; appends per forward and target
// layer: int32 layer, n, first position, the layer before's missing experts, 0, mode; float32 the cached share of
// that layer's routing weights, the relative error of its approximate sum; int32 routed ids [n][top-k]; uint8 per
// expert whether it was uncached at guess time; float32 stale-router and these scores + bias [n][experts] each.
// STBL_SPEC_CHECK=1 runs it on the exact stream after the sum instead and counts layers whose scores equal the router's.
// STBL_GUESS_LOG=FILE (sim/ssd_sched.py): int32 layers, experts, top-k, then float32 every layer's bias [layers][experts];
// then per forward and layer il at its routing: int32 il, n, first position, routed ids [n][top-k]; uint8 per expert
// whether it is uncached in layer il + 1 and in il + 2 (before this layer's prefetches); float32 the stale-router scores
// of il + 1 and of il + 2 on this layer's FFN input [n][experts] each (zeros past the last layer).
// With STBL_SPEC_LOG the guess also scores layer il + 2 (its router on the guessed layer il + 1 FFN input), next to
// layer il + 2's router on layer il's FFN input, with il + 2's uncached set at guess time: records of mode 3.
// STBL_SPEC_PF=B (default 4, 0: off; STBL_URING): in a layer with missing experts, that guess runs on its own stream beside
// the missing experts, and once its scores are in (polled while the demand reads land; at the latest after the layer's sum
// is queued) the next layer's B uncached experts ranked first by it (spec_rank) are prefetched, ahead of the stale-router
// guesses, which then follow only where the guess came too late (STBL_SPEC_STALE=1: always), and the queued
// stale-router guesses it does not rank are cancelled when it comes. The demand reads are submitted before
// the guess is queued; its stream has the lowest priority. STBL_SPEC_MIN=K (default 1): only in layers with at
// least K missing experts. STBL_SPEC_WAIT=MS: only in layers whose reads to wait for (the demand pieces and the rest of
// the routed prefetches still being read, at 12.3 GB/s) take at least MS, so that the guess fits in the GPU's wait;
// STBL_SPEC_WAIT=auto (default): MS starts at 3 and is tuned online so that about 5% of the guesses come after the reads.
// STBL_SPEC_RULE=1 (default; 0: off): the guess prefetches instead every uncached expert in some position's top STBL_SPEC_TOPK
// (default 6) under it, at most STBL_SPEC_CAP (default 32) of them, whatever B is (B = 0 still turns the guess off).
// STBL_SPEC_POLL=1 (default; 0: off): the guess's scores are also polled while the layer waits for its routed prefetches still
// being read (after its demand reads are in). STBL_SPEC_LATE=0 (default 1): a guess whose scores are not in when the
// layer's sum is queued is dropped (the stream still waits for it) instead of waited for and issued.
// STBL_SPEC_HOLD=1 (default; 0: off): while a guess is running, the stale-router guesses are not issued when the reads are in;
// only the guess's prefetches follow (a dropped guess: the stale ones then). STBL_SPEC_STATS=1: at close, per reason
// the layers without a guess, their waits (W -> X), the guesses' GPU and host times.
// STBL_LOOKAHEAD=M scores the next layer's router on this layer's FFN input (the stale-router guess) and
// counts how many of its top M would have covered the next layer's expert misses (stbl_lookahead).
// STBL_LENS (default 1; 0: this layer's FFN input): the stale-router guess scores the next layer's router on a lens instead of
// this layer's FFN input: the stream after this layer's attention, read through the next layer's attention-side mHC coefficients recomputed on
// it (the next layer's FFN reads its stream with those) and the next layer's FFN norm (sim/interp_lens.py V4). Its work
// (lens, router, scores into the pinned lens_h by layer parity) is queued after route_ev, behind its own route2_ev, and the
// host makes that guess once it needs it (when this layer's demand reads are submitted), so the layer's own routing is not
// held up.
// STBL_PREFETCH=M (default 5, 0: off) reads the uncached ones of that guess's top M into cache slots in the background, so
// the next layer finds them, with STBL_PREFETCH_THREADS (default 8) readers; reads the current layer is
// waiting for go first. Implies STBL_LOOKAHEAD >= M. STBL_PREFETCH2=M2 also reads the top M2 of the
// layer after next (its router on this layer's FFN input), queued behind the next layer's.
// STBL_DSGUESS=M scores every layer's router on the draft positions' hidden states (each layer's FFN
// norm on the draft head's output stream) and counts, at the verify forward, how its per-position top M
// covers the routed experts, next to the stale-router guess (stbl_dsguess).
// STBL_PREFETCH_VERIFY=C caps the guesses read per layer in a several-position forward (default 12, 0: all of
// them, interleaved by rank). STBL_PF_DEMOTE=1 (default; 0: off) moves a layer's unrouted prefetches that landed or are
// landing to the eviction end of the LRU once the layer has routed.
// STBL_PREDICTOR=FILE[,FILE] (sim/pred_train.py --save): learned guesses for the layer `ahead` (1 or 2) after
// this one, alpha * (stale-router score + bias) + U V x/rms(x), replace the stale-router ranking of that
// prefetch (ahead 2 needs STBL_PREFETCH2). Both prefetches order the positions' guesses by rank.
// STBL_PF_THRESH=T (with a predictor): those prefetches read instead every expert whose probability of
// being routed by some position reaches T (sim/miss_eval.py), most likely first, without the caps; the
// probabilities are taken over the target layer's uncached experts only (sim/pred_cold.py models).
// Read timing (STBL_URING): STBL_PF_EARLY=1 (default; 0: off) queues a layer's demand reads, then issues the next layer's
// prefetches, then waits (instead of issuing them once the reads are in); STBL_PF_WITH_DEMAND=K (default 8; 0: none) lets K
// prefetch pieces be in flight while demand pieces are; STBL_PF_BG=N also issues the next N guesses after
// the capped ones as background prefetches, started only when no demand or prefetch piece is queued or
// busy, STBL_PF_BG_INFLIGHT (default 2) at a time.
// STBL_PF_ABANDON=1 (default; 0: off): at a layer's routing, its unrouted prefetches that are partly read stop (their other pieces are
// skipped, the slot is freed once the pieces being read have landed; trace K). STBL_PF_PIECE=KiB: FP4 code bytes per
// prefetch piece (default 2048), so that fewer bytes of prefetch are in flight ahead of a demand read. STBL_PF_REFINE=1
// (with STBL_PREFETCH2): at a layer's routing, the next layer's prefetches from a layer earlier that are not in its new
// guess are cancelled (not started) or, with STBL_PF_ABANDON, abandoned (partly read).
// STBL_PF_DEFER=N (STBL_URING): N more pinned stages; a prefetch piece read before its layer routes it stays in its stage
// instead of landing in the slot at once (the copy's memory traffic slows the GPU), and is copied when its layer routes
// it, while the GPU waits for reads, or when fewer than STBL_URING_DEPTH stages are free; never when its job is abandoned
// (trace C: a staged piece's copy queued, U: a staged piece dropped). STBL_PF_DEFER_FROM=R: only the guesses from place R on
// of a layer's prefetch list (by rank, the positions interleaved) are staged; the likelier first R land at once.
// STBL_PF2_BG=1 (with STBL_URING and STBL_PREFETCH2): the layer-after-next prefetches go to the background class (started
// only while no demand or prefetch piece is queued or busy); one the next layer's guess also takes moves to the prefetch
// queue, and one still being read when its layer routes it moves to the front of that queue.
// STBL_PF_PROMOTE (with STBL_URING; default 1, 0: off): a prefetch still being read when its layer routes it has its pieces not
// yet started moved to the demand queue (read with the layer's demand pieces instead of after them).
// STBL_PF_PROB=T / STBL_PF2_PROB=T2: the next layer's (layer after next's) prefetches read instead the uncached experts in some
// position's top 16 whose hit rate reaches T (T2), most likely first, without caps; the hit rate is counted online over the
// run by guess source, best rank over the positions and position count (1, 2, 3, 4+), with 1 / (1 + rank) until 32 samples.
// STBL_PF_ADAPT (default 2 with STBL_PA_CAL=24; 0: off): prefetch value accounting by bucket = guess source (0 the next layer's router / lens guess,
// 1 the stall-time guess, 2 the router guess of the layer after next) x rank band (place in the guess list / positions: 0, 1,
// 2, 3, 4-5, 6+) x positions (one, several). At its layer's routing each guess counts as routed on time (landed), late (being
// read), taken (not started: read on demand, no cost, no gain) or unrouted, with its pieces started before the routing (useful
// early ones, or white), the white pieces still in flight then, and misses on experts evicted for its slot within 8 more
// evictions (pollution). Two prices are fitted online over the read waits, decayed: wait W -> X ~ a + beta x pieces awaited +
// gamma x white pieces in flight at the routing (beta: GPU wait one demand piece costs, the gain of a useful early piece; gamma:
// the queueing a white piece ahead of a demand read costs); a white piece's bandwidth cost is STBL_PF_BW_MS (default 0.03 ms per
// 2 MiB piece: calib_machine's expert-kernel slowdown per GB/s of read 0.0062 and of landing copy 0.0092, times the piece's GB).
// A bucket's net value = useful pieces x beta - white pieces x bandwidth cost - white pieces in flight x gamma - polluting
// misses x 9 beta (decayed sums; about 70 guesses' half-life). =1 counts only; =2 also admits a bucket's guesses only while its net
// value is positive (and its first 16 guesses, then one in 16, so that it keeps being measured). STBL_PF_OFF=c:b[:p],... (counts
// as =1) never issues those buckets (source c, rank band index b, positions p 0 one / 1 several; without p both): knock-out
// A/Bs. Counts and values per bucket at close; with STBL_TRACE, q (layer, bucket) follows each P.
// STBL_COSTLOG=FILE: after each draft, every layer's router on the draft positions' streams (each layer's
// FFN norm) gives each position's expected uncached experts, sum over layers and experts of uncached(e) *
// min(1, 6 softmax(4 (score + bias))); the verify forward that follows appends per position "position
// positions expected actual", actual = the uncached experts it routes that no earlier position does.
// STBL_DRAFT_ALT=1 also finds each draft's runner-up token on the host (stbl_draft_alt; slow, for measuring).
// STBL_HEAD_SCREEN=1 (default with the draft head's FP8 copy, which it reuses; 0: off): a forward asked for no logits gets
// its greedy tokens by certified screening: the FP8 copy of the output head (the draft's, else its own) scores every row, a per-row bound (Cauchy-Schwarz plus the fp32 rounding) keeps
// the rows that can be the top one, and only those are computed from the BF16 head in the full head's arithmetic, so the
// tokens and the top logits (stbl_top1) are the full head's bit for bit; more than kScreenCap candidates at a
// position: the full head. =2 (log only): screens next to the full head and checks them. Candidate counts at close.
// STBL_HEAD_MX6=2 (default; 0: off): STBL_HEAD_SCREEN scores every row with an MXFP6 (E2M3, E8M0 scale per 32 values) copy
// of the BF16 head made at load (517 MB for 129280 x 5120, read in place of the FP8 copy's 662 MB) and its own row bounds,
// the same certificate (stbl_head_bound_mx6), and the draft's head reads that copy too in place of an FP8 one (its MXFP4
// screen copy quantized from it, window rows and the full head in stbl_gemv_mx6_n's arithmetic on the FP8-quantized
// input), so no FP8 copy is made (STBL_DRAFT_VOCAB unused). =1: the screen only; the draft keeps its FP8 copy.
// STBL_DRAFT_LAZY=1 (default; 0: off): stbl_draft_auto takes run.py's --conf auto rule into the draft: after the blocks, draft k's confidence
// decides whether verifying it lowers the expected time per token, and only then are the output head (with the first) and
// draft k's markov step computed (stbl_draft_lazy tells the caller; off with STBL_DRAFT_ALT / _TOPK, STBL_DSGUESS, STBL_COSTLOG).
// STBL_CONF_PRICE (that rule's draft cost; 0: the caller's draft_s for every count): 1 (default): per count from the engine's own
// fits, the blocks (spent before the choice) plus, from one draft on, the output head and a markov step per draft; 2: the
// same costs, and the rule picks the count with the most expected tokens less the run's rate (tokens per second over the
// recent stbl_draft_auto rounds, each ending at stbl_rollback) times the expected seconds, in place of the least
// seconds per token. STBL_CONF_MARGIN=1 (default; 0: off): a draft's acceptance also from its margin (top 1 - top 2 of logits + markov
// bias, the argmax kernel's runner-up), so its markov step comes before its choice; the output head is read for the
// first draft unless even a margin of kMgGate would not verify it (sim/conf_price_eval.py). STBL_DRAFT_VOCAB=V (with the FP8
// draft head; default 0: all rows): that rule scores its drafts over the first V vocabulary rows only (BPE ids, roughly
// by merge order), reading V / vocab of the output head.
// STBL_DS_SCREEN=1 (with the FP8 draft head and that rule; default 1: on, =0 off): the rule's output head reads an MXFP4 copy of
// the FP8 copy (half the bytes) and computes in FP8 only the rows within STBL_DS_SCREEN_C (default 0.1) times their error
// bound of the top two, so a draft and its margin are the full FP8 head's unless its pick lies outside (not a proof; the
// drafts only steer the verification); more than kScreenCap rows: the full FP8 head. =2: also checks every draft against
// the full head. Window sizes, fallbacks and (=2) disagreements at close. STBL_HEAD_DUMP=<dir>: see stbl_open.
// STBL_DRAFT_EXT=1 (default; 0: off; with STBL_DRAFT_LAZY): after a round whose 5 or more drafts were all kept (stbl_rollback), stbl_draft_auto
// drafts from a 7-position block (6 noise tokens; the head was trained on 5) and may give up to 7 drafts (ids / conf need
// room for 7); on code, drafts 6 and 7 are right 0.82 and 0.76 of the time given those before
// (~/research/stblarge/d7a-2026-11-10). Other rounds keep the 5-position block, whose first drafts do better on prose.
// STBL_DS_NOWAIT=mask (default 7: every block; 0: off; bit b: draft block b + 1; STBL_URING, experts in the cache): in a 5-position draft, a draft
// expert of a masked block that was not in the expert cache when the draft began is left out (its products count as zero, the
// routing weights unchanged) and read in the background class (pf_bg) instead of waited for; whether an expert counts is
// fixed by the cache at the draft's start, never by a read landing mid-draft. STBL_DS_NOWAIT_K=K (default 0: never wait): a
// block with more than K such experts waits for them as before. Drafts only steer the verification; the 7-position block
// (STBL_DRAFT_EXT) always waits. Counts per block at close.
// STBL_CONF_LOG=FILE (measuring) writes each stbl_draft_auto round as text: "R round pos block a s dc_b head dc_m score0", per
// draft looked at "k idx conf margin p tokens score", "N nv", and at its stbl_rollback "K keep seconds". STBL_CONF_FORCE=i:n,...
// (measuring) makes round i (from 0 at open) verify n drafts whatever the rule says (n <= the block); i:n/b also drafts
// round i from a b-position block (5 or 7) whatever the last round kept.
// STBL_DRAFT_EXT_LOG=FILE (measuring) appends per stbl_draft: int32 pos, token, the 5 drafts' ids and conf, then the drafts
// of a 6- and a 7-position block (more noise tokens) and of a relay (5-position block on the 5th draft, 5 positions on),
// ids and conf each (int32 / float [6], [6], [7], [7], [5], [5]), and the seconds of the four (float [4]).
// STBL_DRAFT_TOPK=FILE appends per draft (measuring, slow): int32 pos, token, then per draft position k the top 16 of
// logits + markov bias (int32 ids[16], float values[16]) and the top 64 of the logits alone (int32 ids[64], float[64]).
// STBL_EXPERT_EARLY=2 (default; 1: per expert, 0: off; STBL_URING): while a layer waits for its reads, each missing expert's gate /
// up launch (with SwiGLU) is queued as soon as their pieces have landed, its down launch once the rest have (=1: the whole expert
// once all its pieces have; a prefetch still being read: once it has landed), instead of all of them after the last read. The
// outputs land in the same moe_eo slots and are summed in top-k order as before, so the results do not change.
// STBL_TRACE=FILE writes a timeline (ms since open, event, layer, expert) at close: F forward (layer = n,
// expert = first position), R routing known (expert = n), H cached, A prefetched and landed, I prefetch
// still reading, T queued prefetch taken by the demand read, M missed, P prefetch issued, L prefetch
// landed, W GPU starts waiting for the layer's reads, X the reads are in; STBL_SPEC_PF: S the stall-time guess
// queued (expert = microseconds the host took to queue it), G its prefetches issued (expert 1 before X, 0 after);
// draft head: d start, h blocks and output head done (logits on the host), e drafts done. With STBL_URING, per
// expert piece (layer, expert): D / Q / B a demand / prefetch / background piece's reads submitted, Y / Z / b its
// codes and scales read (sim/ssd_idle.py). V an expert evicted from the cache, K a partly read prefetch abandoned
// (STBL_PF_ABANDON), O a missing expert's kernels queued before the layer's reads are all in (STBL_EXPERT_EARLY).
// The draft head's routed experts share the expert cache (keys: layer c.layers + block), read when a draft routes them
// and not cached; STBL_DRAFT_RESIDENT=1 keeps all 3 x 128 of them resident instead (7.2 GB less for the cache).
// STBL_READ_THREADS=N (default 4) reads the missing experts of a layer in 2 MiB pieces with N threads.
// STBL_URING=1 (default; 0: the reader threads) does every expert read (demand and prefetch) on one
// io_uring thread instead, with STBL_URING_DEPTH (default 16) pieces in flight, at most STBL_URING_PF
// (default 8) of them prefetch pieces; demand pieces go first, and prefetch pieces are only
// started while no demand piece is queued or in flight.
// STBL_IO_SPIN=1 (default; 0: sleeps in io_uring_enter): while a demand piece is reading, that thread polls the completion
// queue instead of sleeping (a CPU that sleeps through a demand read may sit in a deep idle state, whose wake-up delays
// the completion); 2: while any piece is reading. STBL_IO_CPU=N pins that thread to CPU N.
// STBL_ENGRAM_URING=1 (default; 0: 32 reader threads per forward) submits all of a forward's Engram row reads (codes and
// scales) in one io_uring batch at its start; each Engram layer waits only for its own rows.
// STBL_TIMING=1 syncs the stream at every section boundary and adds the wall time to per-section
// totals (stbl_timing); it slows decoding down and serializes the expert reads with the GPU work they
// otherwise overlap, so it is for measurement runs only. STBL_TIMING=2 records a CUDA event at each
// section boundary instead (no syncs) and adds the GPU-timeline time between them, per forward; time the
// GPU spends waiting for the host (expert reads, routing) lands in the section the GPU has reached.
// STBL_GRAPH=1 (default; 0: plain launches) replays the fixed-shape stretches of each layer (up to the per-position
// attention loop, and from there to the router scores and the shared expert) as CUDA graphs, captured once per layer,
// position count and buffer parity; the RoPE rows of those stretches come from the forward's first position on the
// device (d_pos). Not with STBL_TIMING, STBL_DUMP_ATTN or STBL_EARLY.
// STBL_ATTN_BATCH=1 (default; 0: position by position) runs the sparse attention of all of a forward's positions in one
// launch each (scores, outputs) and then writes their window KV slots in one more, at the start of the second stretch
// (so inside its CUDA graph); the per-position loop keeps only the compressor and indexer work of the layers that have it.
// STBL_IDX_BATCH=1 (default; 0: position by position; needs STBL_ATTN_BATCH): an index source layer's loop builds every
// position's compressor rows and index keys, then the indexer scores, candidate blocks and top-k of all positions run on
// the device in one launch each (the layer-wise prefill's kernels), each query over its own (pos + 1) / ratio keys, so
// past cand_blocks * cand_block positions no forward waits for the host. STBL_IDX_SHARE=1 (default; 0: off): a forward of
// several positions scores them in one launch that reads each key once (k_pf_index_score_q; the same scores).
// STBL_IDX_CAND=1 (default; 0: off; with STBL_IDX_BATCH, and in the prefill): past that threshold the index source layers after
// the candidate layer score only the keys of the kept candidate blocks (cand_blocks * cand_block of them, not all) and
// pick among them, mapped back to keys (stbl_pf_index_cand); the picks are those of the masked full row, bit for bit.
#include <cuda.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <future>
#include <list>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "kernels.h"
#include "safetensors.h"
#include "stbl.h"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(e_)); } while (0)
#define CU(x) do { CUresult e_ = (x); if (e_ != CUDA_SUCCESS) throw std::runtime_error(std::string(#x) + ": driver error " + std::to_string(e_)); } while (0)

namespace {

struct Cfg {
    int vocab, dim, inter, layers, heads, head_dim, rope, q_rank, o_rank, o_groups, experts, topk, window;
    int ih, idim, index_topk, cand_layer, cand_blocks, cand_block, hc, sinkhorn;
    float eps, hc_eps, swiglu_limit, route_scale;
    std::vector<int> ratio, kv_source, index_source;
};

struct Linear {  // FP8 weight with E8M0 32x32 block scales, BF16 or F32
    uint32_t type = 0;
    void *w = nullptr, *s = nullptr;
    int rows = 0, k = 0;
};

struct Layer {
    void *wo_a8 = nullptr, *wo_a8s = nullptr;  // wo_a in its checkpoint FP8 (STBL_WOA8, default on; 0: wo_a in BF16)
    float *hc_fn[2], *hc_scale[2], *hc_base[2], *norm[2];  // [0] attention, [1] ffn
    float *sinks, *q_norm, *kv_norm;
    Linear wq_a, wq_b, wkv, wo_a, wo_b;
    Linear comp_wkv, comp_gate, idx_wk, idx_wq_b, idx_proj;
    float *comp_norm = nullptr, *idx_k_norm = nullptr;
    float *gate_w, *gate_b;
    void *gate16 = nullptr;  // the router in BF16 (its checkpoint dtype); gate_w stays null
    std::vector<float> bias_h;  // gate_b on the host
    Linear sh_w1, sh_w2, sh_w3;
    struct ExpSrc {
        int shard;
        uint64_t w, s;  // file offsets of the packed FP4 codes and of their E8M0 scales
    };
    std::vector<ExpSrc> exp_src[3];  // per routed expert: gate (w1), up (w3), down (w2)
    uint64_t exp_bytes[3];           // in the cache slot: 17 bytes per 32 values (16 of codes, then the scales)
    Linear eng_kv;
    float *eng_q = nullptr, *eng_k = nullptr;
    uint64_t eng_rows_off = 0, eng_scale_off = 0;  // the table's E4M3 rows (256 bytes) and E8M0 scales (8 bytes)
    int eng_fd[2] = {-1, -1};
    int eng_shard[2] = {-1, -1}, eng_dfd[2] = {-1, -1};  // the rows' and scales' shards; STBL_ENG_DIRECT: their O_DIRECT descriptors
    int engram = -1;
    bool kv_source = false, index_source = false;
    float *win_kv;                                          // [window][head_dim]
    float *comp_kv = nullptr, *idx_k = nullptr;             // kv sources: [ctx/ratio][head_dim], [ctx/ratio][idim]
    float *comp_state_kv = nullptr, *comp_state_sc = nullptr;  // ratio > 1: [ratio][head_dim]
};

constexpr int kMaxPos = 8;  // positions per forward
constexpr double kTurboBaseGiB = 4.0, kHostPerPos = 4096;  // the default expert cache headroom (see load; serve11: fastest)
constexpr int kScreenCap = 4096;  // STBL_HEAD_SCREEN: candidate rows per position before the full head

enum TimeCat { T_HC, T_ENGRAM, T_ATTN, T_ROUTER, T_READ, T_EXPERT, T_SHARED, T_HEAD, T_ATTN_POS, T_N };

// bytes of packed FP4 codes at off and their bytes / 16 scales at soff (file fd): copied to dst and sdst as read, or
// (sdst null, STBL_MX_PACK=1) repacked into bytes / 16 * 17 at dst
struct Piece {
    uint8_t *dst;
    int fd;
    uint64_t off, bytes, soff;
    int16_t layer = -1, e = -1;  // the expert it belongs to (STBL_TRACE)
    uint8_t *sdst = nullptr;
    bool nur = false;  // STBL_NURSERY: dst / sdst are in a nursery slot, at the file's offset within the 4 KiB page: read there
    int8_t mat = 0;    // its matrix: 0 gate, 1 up, 2 down (STBL_EXPERT_EARLY)
    bool dir = false;  // STBL_DIRECT_SLOT: dst / sdst are in a host NUMA cache slot: read straight there, nothing to copy
};

// STBL_PREFETCH: a background read of a guessed expert into its cache slot. Its pieces are spread over
// all prefetch readers, so one expert lands as fast as a demand read would.
struct PfJob {
    int layer, e;
    std::vector<Piece> ps;
    std::atomic<int> state{0};  // 0 queued, 1 reading, 2 landed, 3 cancelled, 4 failed, 5 taken on demand, 6 abandoned
    std::atomic<int> done{0};   // pieces landed
    bool bg = false;            // STBL_PF_BG: background class
    int inflight = 0, slot = -1;  // STBL_PF_ABANDON (under pf_mu): pieces being read or copied; the cache slot
    bool spec = false;          // STBL_SPEC_PF: issued from the stall-time guess
    std::atomic<bool> urgent{false};  // STBL_PF_DEFER: its layer routed it, so its pieces land at once
    bool nur = false;           // STBL_NURSERY: slot is a nursery slot
    std::atomic<int> gu_done{0};  // STBL_EXPERT_EARLY: gate / up pieces landed
    int8_t bk = -1;             // STBL_PF_ADAPT: bucket (source x rank band x positions)
    bool seen = false;          // STBL_PF_ADAPT: counted at its layer's routing
};

// STBL_URING: a piece to read, for a read_pieces call (left / ok) or a prefetch job.
struct UrReq {
    Piece pc{};
    std::atomic<int> *left = nullptr;
    std::atomic<bool> *ok = nullptr;
    std::shared_ptr<PfJob> job;
    bool bg = false;
    bool counted = true;  // in pf_busy / bg_busy (not once staged)
    std::atomic<int> *left2 = nullptr;  // STBL_EXPERT_EARLY: its expert's pieces not yet landed
    std::atomic<int> *left3 = nullptr;  // STBL_EXPERT_EARLY: its expert's gate / up pieces not yet landed
    bool dem = false;     // STBL_PF_PROMOTE: a prefetch piece in the demand class (in demand_busy)
};

// STBL_URING: the ring, one pinned stage + copy stream per piece in flight (0 free, 1 reading, 2 copying); a piece is
// two reads (codes, scales), then their copies into the slot (STBL_MX_PACK=1: the repacking).
struct Uring {
    int fd = -1;
    unsigned *sq_tail = nullptr, *sq_mask = nullptr, *sq_arr = nullptr, *cq_head = nullptr, *cq_tail = nullptr,
             *cq_mask = nullptr;
    io_uring_sqe *sqes = nullptr;
    io_uring_cqe *cqes = nullptr;
    bool fixed = false;  // stages registered (IORING_OP_READ_FIXED)
    int nur_buf = -1;    // STBL_NURSERY: the nursery chunks registered too, as buffers nur_buf.. (STBL_NURSERY_FIXED=0: not)
    struct Buf {
        uint8_t *stage = nullptr;
        cudaStream_t st = nullptr;
        cudaEvent_t ev = nullptr;
        int state = 0, reads = 0;  // reads still in flight
        bool bad = false;
        uint64_t need[6] = {};  // bytes each read must return (STBL_DIRECT_SLOT: up to 6 reads per piece)
        uint8_t *fdst[4] = {};  // STBL_DIRECT_SLOT: the unaligned head / tail bytes, read into the stage and copied by the CPU
        const uint8_t *fsrc[4] = {};
        uint32_t flen[4] = {};
        int nf = 0;
        const uint8_t *src[2] = {};
        UrReq rq;
    };
    std::vector<Buf> b;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<UrReq> demand;
    int demand_busy = 0;  // demand pieces reading or copying
    int spin = 0;         // STBL_IO_SPIN
    int cpu = -1;         // STBL_IO_CPU
    int pf_busy = 0, pf_max = 0;  // prefetch pieces reading or copying (reader thread only), and the cap
    int bg_busy = 0, bg_max = 2, with_demand = 0;  // background pieces busy and cap; prefetch pieces allowed beside demand
    unsigned sq_n = 0;       // submission ring entries
    int depth = 0;           // stages reading at most (STBL_PF_DEFER: the rest hold staged pieces, state 3)
    std::deque<int> staged;  // STBL_PF_DEFER: stages holding a read prefetch piece not yet copied, oldest first
    bool stop = false;
    std::thread th;
};

struct ExpertCache {
    int slots = 0;
    uint64_t slot_bytes = 0;
    uint8_t *mem = nullptr;
    std::unordered_map<uint64_t, std::pair<int, std::list<uint64_t>::iterator>> where;
    std::list<uint64_t> lru;
    uint64_t hits = 0, misses = 0;
};

// STBL_NURSERY: a pinned slot that an expert is read into and computed from. Its codes keep the cache slot's offsets (matrix
// p at base + the codes' offset in a cache slot) with base at the file's offset within the 4 KiB page, so that O_DIRECT reads
// land in place; the scales are in their own areas, likewise. key ~0: free (or held while abandoned reads land).
struct NurSlot {
    uint64_t key = ~0ull;
    uint8_t *start = nullptr, *base = nullptr, *scale[3] = {};
    int uses = 0;         // routed lookups (a prefetch starts at 0, a demand read at 1)
    uint32_t tick = 0;    // the moe() call that last routed it (its kernels may still run while that call lasts)
    uint32_t gen = 0;     // assignments (nur_age entries of an earlier one are stale)
    int cslot = -1;       // being copied into this cache slot (promotion)
};

// A learned next-layer predictor (STBL_PREDICTOR) for target layers ahead..layers-1: V [rank][dim] and
// U [experts][rank] per layer on the device, alpha per layer on the host; d holds U V x/rms(x) [n][experts].
struct Predictor {
    int ahead = 0, rank = 0;
    std::vector<float> alpha;
    float *V = nullptr, *U = nullptr, *d = nullptr;
};

}  // namespace

struct PfState;  // prefill.cuh

struct stbl_model {
    StDir f;        // the checkpoint's shards
    Cfg c;
    std::vector<Layer> L;
    void *embed = nullptr, *head = nullptr;  // embed: the table, or with emb_fd >= 0 the rows of this forward [kMaxPos][dim]
    int emb_fd = -1;                          // the table's shard (buffered); emb_off its data, emb_stage pinned rows
    uint64_t emb_off = 0;
    uint8_t *emb_stage = nullptr;
    float *out_norm = nullptr;
    cudaStream_t st = nullptr;
    int ctx = 0, pos = 0;
    std::string err;
    // engram
    std::vector<int> eng_layers;
    std::vector<uint64_t> token_map, primes, mult;
    int eng_pad = 0, eng_heads = 0, eng_ngram = 0;
    std::vector<int64_t> history;
    uint8_t *eng_stage = nullptr;  // [engram layer][64 rows][264 bytes]
    std::future<void> eng_read;     // this token's rows of every engram layer, read at the token's start
    std::unique_ptr<Uring> eur;     // STBL_ENGRAM_URING: the Engram reads' ring (only the ring fields are used)
    std::vector<int> eng_left;      // per engram layer: reads not yet reaped
    unsigned eng_inflight = 0;
    bool eng_bad = false;
    // STBL_ENG_DIRECT & 2: per ring read, the 2 * dio_align bytes its O_DIRECT read lands in, and where its bytes go
    struct EngCopy {
        uint8_t *dst;
        const uint8_t *src;
        uint32_t len, need;  // need: the bytes the read must return to cover them
        int fd;              // the buffered descriptor, for reading them again
        uint64_t off;
    };
    uint8_t *eng_dio = nullptr;
    std::vector<EngCopy> eng_cp;
    // rope tables [ctx][rope/2][cos, sin]
    float *rope_plain = nullptr, *rope_comp = nullptr;
    // activations
    float *h, *h2, *res, *xn, *sub, *xq, *pre_mix, *pre_attn, *pre_ffn, *post, *comb;
    // activations: [kMaxPos][...] per position, except idx_score (used one position at a time)
    float *t0, *qr, *q, *o, *low, *idx_q, *idx_w, *idx_score, *kvs, *compk, *compg;
    uint8_t *eng_raw = nullptr;  // [kMaxPos][64 rows][264 bytes] on the device
    float *router, *moe_xq, *moe_g, *moe_u, *moe_mid, *moe_out, *moe_eo, *eng_vals, *eng_kv, *logits;
    int *attn_idx;
    ExpertCache ec;
    // expert readers: one pinned stage and copy stream each; rfd: the shards' O_DIRECT descriptors when direct,
    // else f.fd (buffered)
    std::vector<int> rfd;
    bool direct = false;
    std::vector<uint8_t *> rstage;
    std::vector<cudaStream_t> rstream;
    // per position: the latest index source layer's picks ([kMaxPos][index_topk] on the device) and their count
    int *picks = nullptr;
    int npick[kMaxPos] = {};
    std::vector<int> last_route;
    // STBL_LOOKAHEAD: guessed experts of layer pred_layer, and whether each was uncached when guessed;
    // la = {uncached guesses, of them routed, misses at guessed layers, of them guessed}
    int ahead = 0, pred_layer = -1;
    float *router2 = nullptr;
    // STBL_LENS: the lens's mHC coefficients (post / comb unused), hc_pre and its normed row (router2's input)
    bool lens = true;
    cudaEvent_t route2_ev[2] = {};  // by layer parity: the lens scores are in lens_h[parity]
    float *lens_h[2] = {};           // pinned: the lens scores [kMaxPos][experts] by layer parity
    bool lens_now[2] = {};           // by layer parity: moe_front queued the lens (block_front; not stbl_block_test)
    float *lens_pre = nullptr, *lens_post = nullptr, *lens_comb = nullptr, *lens_t0 = nullptr, *lens_xn = nullptr;
    std::vector<int> pred;
    std::vector<char> pred_cold;
    uint64_t la[4] = {};
    // STBL_DSGUESS: per layer, the draft positions' guesses; per layer {guesses, of them routed, routed,
    // stale-router guesses, of them routed, routed covered by either}
    int dsguess = 0;
    FILE *costlog = nullptr;  // STBL_COSTLOG
    bool cost_ready = false;
    float cost_pred[kMaxPos] = {};
    int cost_act[kMaxPos] = {};
    std::vector<std::vector<std::vector<int>>> dsg_pred;
    std::vector<uint64_t> dsg;
    // STBL_PREFETCH: jobs stay in pf_jobs until their layer consumes them or the slot is evicted; slots
    // come from next_slot (never used), free_slots (cancelled prefetches) or the LRU end
    int prefetch = 0, prefetch2 = 0, next_slot = 0, pf_verify = 0, pf_demote = 0;
    float pf_thresh = 0.f;
    // STBL_EVICT_TAIL (default 1024): evict the lowest decayed use count among this many least recently used (0: LRU).
    // The decay clock is ev_clock() = pos + ev_off: the position within one sequence, and it carries on across
    // stbl_reset / stbl_state_load (ev_off grows by the positions left behind), so it never runs backwards between sequences
    int ev_tail = 0;
    int64_t ev_pos0 = 0, ev_off = 0;
    double ev_half = 128;
    // STBL_EVICT_LONG=G[,TAIL[,HALF]] (default 1024; 0: off): once G positions have followed the last layer-wise prefill (or the
    // sequence's start), the eviction takes the lowest decayed use count among TAIL (default 4096) least recently used with
    // half-life HALF (default 256) positions instead (long outputs: the cache is full and most misses are experts it evicted);
    // the counts are first decayed to the switch with the old half-life. A prefill, stbl_reset or stbl_state_load switches
    // back the same way. In that mode the tail scan looks a slot's prefetch job up only when its count would win.
    int ev_long = 0, ev_long_tail = 4096, ev_tail0 = 0;
    double ev_long_half = 256, ev_half0 = 128;
    int64_t ev_long_from = 0;
    bool ev_long_on = false;
    uint64_t ev_long_switches = 0;
    double ev_scan_ms = 0;               // take_slot: host time in the tail scan, scans, slots looked at
    uint64_t ev_scans = 0, ev_seen = 0;
    std::vector<double> ev_freq;
    // STBL_HEAT_SOFT=RHO[,K] (default 0.5,12; =0 off): in decoding, the unrouted experts at rank r = 7..K (default 12) of a
    // position's ranking also add RHO^(r - 6) uses to the decayed use counts (the largest over the forward's positions)
    double ev_soft = 0.5;
    int ev_soft_k = 12;
    float *router3 = nullptr;
    float *route_h = nullptr;  // pinned: router, router2, router3 scores ([kMaxPos][experts] each)
    cudaEvent_t route_ev[2] = {};  // by layer parity: the next layer's front half may be queued before this one is read
    // early fronts: each layer's front half (block_front) is queued on s2 one layer ahead, behind a flag that the
    // back half of the layer before writes on st (tick + layer + 1); front_ev[parity] marks a front half's end
    cudaStream_t s2 = nullptr;
    cudaEvent_t front_ev[2] = {};
    CUdeviceptr flag = 0;
    uint32_t tick = 0;
    bool early_on = false;  // STBL_EARLY=1 (off by default: the per-kernel gaps are on the GPU side, early1 -1.2%)
    bool etrace = false;   // STBL_EARLY_TRACE: host progress of the layer halves on stderr
    float *b_in = nullptr, *b_out = nullptr;  // the back half's hc_post buffers
    // STBL_GRAPH: graph_now in a forward that replays them; d_pos its first position; gexec by gkey()
    bool graphs = true, graph_now = false, capturing = false;
    bool attn_batch = true;  // STBL_ATTN_BATCH
    // STBL_IDX_BATCH: scores [kMaxPos][ctx + 8]; key / candidate counts per index source layer [layers][2][kMaxPos]
    // (pinned, and on the device); candidate blocks kept per query [kMaxPos][ib_ldk] and stbl_pf_cand's scratch
    bool idx_batch = true;
    bool idx_cand = true;  // STBL_IDX_CAND
    bool idx_share = true;  // STBL_IDX_SHARE (0: off): index_batch's scores of several positions in one pass over the keys
    float *ib_score = nullptr, *ib_bs = nullptr;
    int *ib_nh = nullptr, *ib_nd = nullptr, *ib_nb = nullptr, *ib_cpicks = nullptr;
    uint8_t *ib_keep = nullptr;
    size_t ib_ldk = 0;
    // STBL_FUSE bits (default 3, =0 the plain kernels): 1 the attention side's small kernels fused (hc_pre + norm + quantization, q / kv norms with their
    // quantization and RoPE, the output RoPE + quantization), 2 the FFN side's (the routed experts' input quantized by the
    // ffn norm for the shared and the routed experts, SwiGLU + quantization). fuse_xq: bit 2 in this forward (not with
    // early fronts, which would overwrite moe_xq before the back half reads it); xq_attn: m->xq holds x's quantization
    // for attention part 0 (block_front); xq2: q_norm's quantization.
    int fuse = 3, fuse_skip = 0;  // STBL_FUSE_SKIP (debug): bit-1 parts left plain: 1 attn norm, 2 q norm, 4 kv, 8 index q, 16 output, 32 ffn / output norm; 64: hc_pre on its own before the fused norm
    bool fuse_xq = false, xq_attn = false;
    // STBL_GEMV_MERGE bits: GEMVs that read the same input in one launch (stbl_gemv_multi, bit for bit the separate ones):
    // 1 the router with the look-ahead routers, 2 the shared expert's w1 + w3, 4 wq_a + wkv, 8 the compressor's wkv + wgate
    int gmerge = 15;
    // STBL_HC_FUSE (default 1, =0 off): a layer half's hc_dot_pos + hc_mixes + hc_pre_norm in one launch (stbl_hc_fused, bit for bit)
    bool hc_fuse = true;
    // STBL_HC_RIDE=mask (default 254: 2..8 positions; 0: off; bit n - 1: forwards of n positions): a layer half's hc dot products + Sinkhorn
    // (stbl_hc_fused's blocks writing pre / post / comb) ride in front of a later GEMV's grid, attention: wq_b, ffn: the shared
    // expert's w1 + w3 (stbl_gemv_*_hc, bit for bit); stbl_hc_pre_norm alone stays in place. ride: queued by that GEMV.
    int hc_ride = 254;
    StblHcRide ride = {};
    bool ride_on = false;
    float *xq2 = nullptr;
    CUdeviceptr d_pos = 0;
    float *pre_mix0 = nullptr, *h0 = nullptr;
    std::unordered_map<uint64_t, cudaGraphExec_t> gexec;
    Predictor pr[3];  // by ahead
    float *pr_one = nullptr, *pr_xs = nullptr, *pr_h = nullptr;
    // STBL_SPEC_LOG / STBL_SPEC_CHECK (spec 1 / 2): scratch stream and buffers, the save area of the attention's cache
    // writes, the guess (sp_rh, pinned) for layer sp_layer with the uncached set and stale scores at guess time
    int spec = 0, sp_layer = -1, sp_nmiss = 0;
    FILE *spec_log = nullptr;
    FILE *guess_log = nullptr;  // STBL_GUESS_LOG
    float *sp_h = nullptr, *sp_res = nullptr, *sp_sub = nullptr, *sp_sub0 = nullptr, *sp_xn = nullptr;
    float *sp_pre_attn = nullptr, *sp_pre_ffn = nullptr, *sp_post = nullptr, *sp_comb = nullptr, *sp_router = nullptr;
    float *sp_rh = nullptr, *sp_save = nullptr;
    int *sp_picks = nullptr;
    size_t sp_cap = 0, sp_used = 0;
    std::vector<std::tuple<float *, float *, size_t>> sp_keep;
    std::vector<char> sp_cold;
    std::vector<float> sp_stale;
    float sp_wfrac = 0.f, sp_err = 0.f;
    bool sp_ran = false;
    cudaEvent_t sp_t0 = nullptr, sp_t1 = nullptr;
    double sp_ms = 0;
    uint64_t sp_runs = 0, sp_check[2] = {};
    int spec_pf = 4, spec_stale = 0;  // STBL_SPEC_PF, STBL_SPEC_STALE
    int spec_rule = 1, spec_topk = 6;  // STBL_SPEC_RULE, STBL_SPEC_TOPK
    cudaStream_t sp_st = nullptr;
    cudaEvent_t sp_ready = nullptr;
    // STBL_WAVE (default 1, 0: off): the next layer's cached experts for the stall's exact positions (wave_launch); wave_st: launches,
    // pairs computed, pairs used, row differed, position 0 blocked, weight differed, experts skipped, experts computed
    int wave = 0, wave_layer = -1, wave_rows = 0;
    std::vector<std::tuple<int, int, float>> wave_cols;  // pair p (output wave_eo + p * dim): position, expert, weight
    std::vector<uint64_t> wave_pin;                      // keys take_slot skips (pf_mu)
    float *wave_x = nullptr, *wave_xq = nullptr, *wave_g = nullptr, *wave_u = nullptr, *wave_mid = nullptr, *wave_eo = nullptr;
    int *wave_eq = nullptr;  // pinned
    cudaEvent_t wave_ev = nullptr;
    uint64_t wave_st[8] = {};
    uint64_t sp_pf[3] = {};  // guesses on time, late, issued reads
    int spec_min = 1;        // STBL_SPEC_MIN
    float spec_wait = 0.f;   // STBL_SPEC_WAIT
    bool spec_wait_auto = false;
    int spec_cap = 32, spec_late = 1, spec_poll = 1, spec_hold = 1, spec_stats = 0;  // STBL_SPEC_CAP / LATE / POLL / HOLD / STATS
    // STBL_SPEC_STATS, by n > 1 and gate (0 last layer, 1 nothing to read, 2 under STBL_SPEC_MIN, 3 under STBL_SPEC_WAIT,
    // 4 guessed): layers, those whose wait (W -> X) took over 0.05 ms, the waits in ms
    uint64_t sp_gate[2][5] = {}, sp_gstall[2][5] = {}, sp_drop = 0, sp_gpu_n = 0;
    double sp_gms[2][5] = {}, sp_host_ms = 0, sp_gpu_ms = 0;  // on-time guesses: queued -> issued (host); all: sp_t0 -> sp_t1
    // STBL_SPEC_LOG, two layers ahead (by target parity): guess and stale scores (pinned), uncached set, layer
    float *sp_router2 = nullptr, *sp_rh2[2] = {}, *sp_st2h[2] = {};
    std::vector<char> sp2_cold[2];
    int sp2_layer[2] = {-1, -1}, sp2_nmiss[2] = {};
    float sp2_wfrac[2] = {};
    uint64_t sp_use[5] = {};  // guessed reads at their layer: routed and landed, routed not landed, unrouted read,
                              // unrouted cancelled; stale-router reads cancelled by the guess
    std::vector<int> free_slots;
    std::unordered_map<uint64_t, std::shared_ptr<PfJob>> pf_jobs;
    std::deque<std::pair<std::shared_ptr<PfJob>, int>> pf_queue;  // (job, piece), best guesses first
    std::deque<std::pair<std::shared_ptr<PfJob>, int>> pf_bg;     // STBL_PF_BG background pieces
    int pf_early = 0, pf_bgn = 0;
    int pf_refine = 0;              // STBL_PF_REFINE: drop the next layer's earlier prefetches its new guess leaves out
    uint64_t pf_refined = 0;
    int pf_abandon = 1;             // STBL_PF_ABANDON: stop the reads of a layer's unrouted prefetches at its routing
    uint64_t pf_piece = 0;          // STBL_PF_PIECE: FP4 code bytes per prefetch piece (0: kPiece)
    std::vector<int> pf_free;       // STBL_PF_ABANDON: slots of abandoned prefetches whose last piece has landed (pf_mu)
    uint64_t pf_abandoned = 0;
    int pf2_bg = 0;                  // STBL_PF2_BG
    int pf_dem = 1;                  // STBL_PF_PROMOTE
    int pf_defer = 0;                // STBL_PF_DEFER
    int pf_defer_from = 0;           // STBL_PF_DEFER_FROM
    std::atomic<int> gpu_wait{0};    // STBL_PF_DEFER: the host waits for reads; the GPU is idle once idle_ev has passed
    cudaEvent_t idle_ev = nullptr;
    uint64_t pf_staged = 0, pf_unused = 0, pf_idle_copied = 0;  // staged pieces, dropped unused, copied while the GPU waited
    uint64_t pf_promoted = 0;
    int pf_adapt = 2;                // STBL_PF_ADAPT
    static constexpr int kPaB = 3 * 6 * 2;  // buckets: source x rank band x positions
    // per bucket, totals: issued, on time, late, taken, unrouted read, useful pieces, white pieces, white in flight at routing,
    // polluting misses, held back
    uint64_t pa_cnt[kPaB][10] = {};
    double pa_dec[kPaB][5] = {};     // decayed: issued, useful pieces, white pieces, white in flight, polluting misses
    uint32_t pa_tick[kPaB] = {};
    bool pa_off[kPaB] = {};          // STBL_PF_OFF
    // STBL_PA_CAL (with STBL_PF_ADAPT): fit f (+0 / 1 / 2 / 3) of the read wait gives beta / gamma: 0 y ~ [1 x z]; 1 [1 s x z] (s:
    // several positions); 2 [1 s xd xp z] (x split into demand pieces and the rest of the prefetches being read; beta from xd);
    // 3 [1 x z3], z3 = max(0, z - 3) (the drive serves about 3 pieces ahead of a demand read for free), and each guess's white
    // pieces in flight count by the routing's share above 3. +4: a useful guess's pieces still in flight at its routing count
    // half; +8: not at all (only landed pieces are useful); +16: gamma 0 (a white read costs only its bandwidth). All four fits
    // run and print at close. Default 24 (fit 0, +8, +16).
    int pa_cal = 24;
    double pa_g[4][6][7] = {};       // the fits' decayed normal equations [features | y]
    double pa_fb[4][2] = {{0.15, 0.12}, {0.15, 0.12}, {0.15, 0.12}, {0.15, 0.12}};  // the fits' beta, gamma
    uint64_t pa_fly[kPaB] = {};      // per bucket: useful pieces still in flight at the routing
    double pa_beta = 0.15, pa_gamma = 0.12, pa_bw = 0.03;  // ms: per demand piece, per white piece ahead, per white piece's bandwidth
    uint64_t pa_waits = 0;
    int pa_by = -1;                  // the bucket whose prefetch is taking a slot
    std::unordered_map<uint64_t, std::pair<int, uint64_t>> pa_evicted;  // experts evicted for a prefetch's slot -> its bucket, pa_evn then
    uint64_t pa_evn = 0;             // evictions so far
    float pf_prob = 0.f, pf2_prob = 0.f;  // STBL_PF_PROB / STBL_PF2_PROB
    uint32_t hr[2][16][4][2] = {};   // hit counts of uncached guesses: source (next layer, after next), best rank, positions: routed, all
    std::vector<std::vector<std::pair<int, int>>> hr_cand[2];  // per target layer: its uncached guesses (expert, best rank)
    std::vector<int> hr_n[2];        // and the positions of that forward
    std::mutex pf_mu;
    std::condition_variable pf_cv;
    bool pf_stop = false;
    std::vector<std::thread> pf_threads;
    std::unique_ptr<Uring> ur;  // STBL_URING
    std::atomic<int> demand{0};  // demand reads in flight; prefetch readers wait while it is non-zero
    uint64_t pf[4] = {};         // issued, routed and landed, routed and still reading, cancelled
    std::vector<std::vector<char>> cand = std::vector<std::vector<char>>(kMaxPos);  // per position
    // the last forward's positions, and the log of the slots it overwrote (position j, saved copy)
    struct UndoRec {
        float *dst, *saved;
        size_t n;
        int j;
    };
    int batch_pos0 = 0, batch_n = 0;
    std::vector<UndoRec> undo;
    float *undo_mem = nullptr;
    size_t undo_cap = 0, undo_used = 0;
    float *undo_win = nullptr;  // STBL_ATTN_BATCH: the window slots' saved rows [layer][kMaxPos][head_dim]
    // DSpark draft head (STBL_DSPARK, the checkpoint's mtp.*): layers, resident experts [3][128][slot] (STBL_DRAFT_RESIDENT=1;
    // else they live in the expert cache, and ds_hits / ds_misses count their lookups), main_x inputs mh
    // [kMaxPos][3 targets][dim] of the last forward, draft windows filled through ds_pos
    bool ds = false;
    std::vector<Layer> D;
    uint8_t *ds_exp = nullptr;
    uint64_t ds_hits = 0, ds_misses = 0;
    // STBL_DS_NOWAIT: block mask and K; on for the current draft; its start's snapshot [block][expert] of cached experts;
    // per block: experts left out, experts over K waited for, background reads issued, misses read at once, in-flight waits
    int ds_nowait = 7, ds_nowait_k = 0;
    bool ds_nw_on = false;
    std::vector<char> ds_have;
    uint64_t ds_nw[3][5] = {}, ds_nw_drafts = 0;
    Linear ds_proj;
    float *ds_main_norm = nullptr, *ds_norm = nullptr, *mh = nullptr, *ds_mx = nullptr, *ds_emb = nullptr, *ds_bias = nullptr;
    void *ds_mk_embd = nullptr, *ds_mk_head = nullptr;
    float *ds_embs = nullptr, *ds_pv = nullptr, *ds_pv2 = nullptr;  // markov embeddings of the drafts; argmax scratch
    float *ds_top2 = nullptr;  // per draft: the top two of logits + markov bias
    uint8_t *ds_head8 = nullptr, *ds_head8_s = nullptr;  // STBL_DS_HEAD8: FP8 copy of the output head for the drafts
    // STBL_DS_SCREEN: MXFP4 copy of ds_head8 (codes, scales), its row bounds, the drafts' input norms, scratch, candidate
    // counts per position (device), and per screened draft its count
    uint8_t *ds_q4 = nullptr, *ds_q4_s = nullptr;
    float *ds_cb = nullptr, *ds_xnorm = nullptr, ds_screen_c = 0.1f;  // and STBL_DS_SCREEN_C, the window factor
    void *ds_scr = nullptr;
    int *ds_cnt = nullptr;
    std::vector<int> dss_counts;
    uint64_t dss_full = 0, dss_bad = 0;
    float *ds_chk = nullptr;  // =2: the full head's logits [kMaxPos][vocab], its pick {id, -, top, second}
    int *ds_chk_id = nullptr;
    int *ds_ids = nullptr, *ds_pi = nullptr;
    // STBL_HEAD_SCREEN: the FP8 head copy (ds_head8's or its own), per-row bounds, scratch, results [kMaxPos][4]; the
    // last screened forward's top logits (top1_n positions, -1: none); candidate counts per position, fallbacks, and
    // (=2) positions where screening and the full head disagree
    int head_screen = 0, top1_n = -1;
    uint8_t *head8 = nullptr, *head8_s = nullptr;
    uint8_t *head6 = nullptr;  // STBL_HEAD_MX6: the MXFP6 copy the screen reads instead of head8
    uint8_t *ds_head6 = nullptr;  // STBL_HEAD_MX6=2: head6, read by the draft's head in place of ds_head8
    float *hs_c = nullptr;
    void *hs_scr = nullptr;
    int *hs_dev = nullptr;
    float top1[kMaxPos] = {};
    std::vector<int> hs_counts;
    uint64_t hs_fallback = 0, hs_bad = 0;
    bool draft_alt = false, draft_lazy = false;  // STBL_DRAFT_LAZY
    // STBL_CONF_PRICE / STBL_CONF_MARGIN: seconds of the draft's blocks, of the first draft's step (output head + markov)
    // and of a later markov step (moving averages), the rounds' tokens and seconds (decaying sums) and the open round's start
    int conf_price = 1, draft_vocab = 0;  // and STBL_DRAFT_VOCAB
    bool conf_margin = true;
    double dc_b = 0.0065, dc_hm = 0.0035, dc_m = 0.0004, rt_tok = 3.2, rt_sec = 0.22, fit_a = 0, fit_s = 0;  // + the caller's last fit
    uint64_t conf_rounds = 0;
    bool round_open = false;
    std::chrono::steady_clock::time_point round_t0;
    bool draft_ext = true, ext_next = false;  // STBL_DRAFT_EXT; the next draft takes the long block
    int ext_nv = 0;  // drafts the last stbl_draft_auto gave
    FILE *conf_log = nullptr;  // STBL_CONF_LOG
    std::vector<int> conf_force, conf_force_blk;  // STBL_CONF_FORCE: the draft count and block of round i (-1 / 0: the rule's)
    int alt[kMaxPos] = {};  // STBL_DRAFT_ALT: runner-up of each draft
    FILE *draft_topk = nullptr;  // STBL_DRAFT_TOPK
    FILE *draft_ext_log = nullptr;  // STBL_DRAFT_EXT_LOG
    FILE *hd_draft = nullptr, *hd_main = nullptr;  // STBL_HEAD_DUMP: output head inputs of the drafts / screened forwards
    std::vector<float> ds_conf;
    int ds_pos = 0;
    FILE *dump = nullptr, *dump_routes = nullptr, *dump_moe = nullptr;
    FILE *dump_attn = nullptr;  // STBL_DUMP_ATTN: each layer's attention input (hc_pre, before the norm), as dump_moe
    // STBL_ORACLE: the route dump (STBL_DUMP_ROUTES) of an identical earlier run; this forward's records start at or_base
    std::vector<int> oracle;
    size_t or_base = 0, or_next = 0;
    // STBL_TRACE: events (ms, kind, layer, expert), appended under tr_mu (the reader thread adds L)
    struct TraceEv {
        double t;
        char k;
        int16_t layer, e;
    };
    bool trace = false;
    std::string trace_path;
    std::mutex tr_mu;
    std::vector<TraceEv> tr;
    std::chrono::steady_clock::time_point tr0 = std::chrono::steady_clock::now();
    // STBL_TIMING
    int timing = 0;
    std::vector<cudaEvent_t> tev;  // STBL_TIMING=2: this forward's section events and their sections
    std::vector<int> tev_cat;
    size_t tev_n = 0;
    int tcat = T_HC;
    double tsum[T_N] = {};
    std::chrono::steady_clock::time_point tlast;
    PfState *lwp = nullptr;  // layer-wise prefill, unless STBL_PREFILL_LAYERWISE=0 (prefill.cuh)
    // STBL_NURSERY=<slots> (default 0: off; 64 as measured): experts read from the drive land in pinned nursery slots (cudaMallocHost in chunks, counted against
    // the cache's memory) and the expert kernels read them there; while the host waits for reads with the GPU idle, the oldest
    // nursery experts used at least nur_promote times are copied into cache slots (promoted) and the others dropped, so that
    // nur_keep slots stay free. STBL_NURSERY_PF=0: demand reads only; STBL_NURSERY_PROMOTE (1), STBL_NURSERY_FREE (slots / 8),
    // STBL_NURSERY_IDLE=0: promote without waiting for an idle GPU.
    int nur_n = 0, nur_promote = 1, nur_keep = 0;
    bool nur_pf = true, nur_idle = true;
    int expert_early = 2;  // STBL_EXPERT_EARLY
    // STBL_DIRECT_SLOT (default on; STBL_DIRECT_SLOT=0 turns it off): the expert cache is host NUMA memory (cuMemCreate, mapped for the GPU and the CPU)
    // and the drive reads experts straight into their slots (O_DIRECT; per range the dio_align-aligned middle in place, the
    // unaligned head and tail blocks through the stage, copied by the CPU); a piece has landed at its last completion. The
    // prefill buffers get device memory of their own (pf_dev) instead of borrowed slots. Checked at load (O_DIRECT memory
    // alignment <= 4, every expert's codes and scales at the slot's phase mod 4, MX split layout, no nursery); else off.
    bool dslot = false;
    uint64_t dio_align = 512;
    // STBL_ENG_DIRECT (default 3; 0: off), bit 1: the layer-wise prefill reads the Engram rows (256 bytes) and their scales (8 bytes) through
    // the shards' O_DIRECT descriptors instead of the page cache (a 16k-position pass reads about 0.8 M of each, nearly all
    // on pages of their own: some GiB of page cache in a few seconds, which the kernel reclaims partly from this process);
    // bit 2: the forwards' Engram ring reads (STBL_ENGRAM_URING) likewise (through the page cache they piled up about
    // 0.2 - 0.3 MiB per generated token, some GiB over a long generation, until reclaim swapped this process out)
    int eng_direct = 3;
    uint8_t *pf_dev = nullptr;
    uint64_t pf_dev_bytes = 0;
    uint64_t nur_slot_bytes = 0;
    std::vector<std::pair<uint8_t *, size_t>> nur_chunk;  // the pinned chunks (16 slots each)
    std::vector<NurSlot> nur;
    std::unordered_map<uint64_t, int> nur_where;
    std::unordered_map<const void *, const uint8_t *> nur_sc;  // codes of a nursery expert's matrix -> its scales
    std::vector<int> nur_free;
    std::deque<std::pair<int, uint32_t>> nur_age;  // (slot, gen) in the order filled
    std::vector<int> nur_freed;  // pf_mu: slots of abandoned nursery prefetches whose last piece has landed
    std::vector<int> nur_hold;   // promoted experts that this moe() call routed (its kernels may read them): free at the next
    uint32_t nur_tick = 0;
    // STBL_DIRECT_SLOT: per cache slot, the ds_tick of the last moe() / ds_moe() call whose kernels read it; take_slot
    // skips a slot of the current call (its kernels may still be queued: a direct read is outside the stream order)
    std::vector<uint32_t> ds_use;
    uint32_t ds_tick = 1;
    uint64_t ds_skip = 0;                   // take_slot: candidates skipped as read by the current call
    std::unordered_map<int, int> cc_fd;     // STBL_CACHE_CHECK=1: O_DIRECT descriptor -> buffered one
    std::atomic<uint64_t> cc_n{0}, cc_bad{0};  // STBL_CACHE_CHECK: direct pieces compared, differing
    int nur_copying = -1;  // the slot whose promotion copy is queued on nur_st (one at a time)
    cudaStream_t nur_st = nullptr;
    cudaEvent_t nur_ev = nullptr, nur_cev = nullptr;  // the GPU's work before a read wait; the promotion copy's end
    // demand reads, prefetch reads into the nursery, nursery hits, promoted, dropped unused, dropped below nur_promote, reads
    // that found no free slot (to the cache), promoted at a prefill's start
    uint64_t nur_stat[8] = {};
    bool mx_split = true;    // experts in the checkpoint's layout (STBL_MX_PACK=1: false, 17-byte blocks)
};

// The eviction decay clock (see ev_off).
inline int64_t ev_clock(const stbl_model *m) { return m->pos + m->ev_off; }

// STBL_EVICT_LONG: switches the eviction parameters (on: the long-output ones), the counts first decayed to the current clock
// with the half-life in force, so that the uses before and after the switch stay comparable.
void ev_long_set(stbl_model *m, bool on) {
    if (m->ev_long <= 0 || m->ev_long_on == on) return;
    const double f = exp(-(ev_clock(m) - m->ev_pos0) / m->ev_half);
    for (double &v : m->ev_freq) v *= f;
    m->ev_pos0 = ev_clock(m);
    m->ev_long_on = on;
    m->ev_tail = on ? m->ev_long_tail : m->ev_tail0;
    m->ev_half = on ? m->ev_long_half : m->ev_half0;
    m->ev_long_switches += on;
}

namespace {

const StTensor &need(const StDir &f, const std::string &name) {
    const StTensor *t = f.tensor(name);
    if (!t) throw std::runtime_error("missing tensor " + name);
    return *t;
}

void *upload(const StDir &f, const StTensor &t) {
    void *d;
    CK(cudaMalloc(&d, t.nbytes));
    CK(cudaMemcpy(d, f.data(t), t.nbytes, cudaMemcpyHostToDevice));
    return d;
}

// An F32 tensor, or a BF16 one widened to F32 (exact), on the host.
std::vector<float> host_f32(const StDir &f, const std::string &name) {
    const StTensor &t = need(f, name);
    if (t.type == DT_F32) {
        const float *p = (const float *)f.data(t);
        return std::vector<float>(p, p + t.nbytes / 4);
    }
    if (t.type != DT_BF16) throw std::runtime_error(name + " is not F32 or BF16");
    const uint16_t *p = (const uint16_t *)f.data(t);
    std::vector<float> v(t.nbytes / 2);
    for (size_t i = 0; i < v.size(); i++) {
        const uint32_t u = (uint32_t)p[i] << 16;
        memcpy(&v[i], &u, 4);
    }
    return v;
}

float *upload_f32(const StDir &f, const std::string &name) {
    const std::vector<float> v = host_f32(f, name);
    float *d;
    CK(cudaMalloc(&d, v.size() * 4));
    CK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return d;
}

// The router weights stay in their checkpoint BF16: the BF16 GEMV gives bit for bit the products of their exact F32
// widening (the GEMVs add in the same order), reading half the bytes.
void gate_bf16(Layer &l, const StDir &f, const std::string &name, int rows, int k) {
    const StTensor &t = need(f, name);
    if (t.type != DT_BF16 || t.nbytes != (uint64_t)rows * k * 2) throw std::runtime_error(name + ": unexpected router");
    l.gate16 = upload(f, t);
}

void router_gemv(const Layer &l, float *y, const float *x, int rows, int k, int n, cudaStream_t st) {
    if (l.gate16) stbl_gemv_bf16_n(y, l.gate16, x, (size_t)k, rows, k, 0, 0, n, st);
    else stbl_gemv_f32_n(y, l.gate_w, x, rows, k, 0, n, st);
}

Linear load_linear(const StDir &f, const std::string &name) {
    const StTensor &t = need(f, name + ".weight");
    Linear l;
    l.type = t.type;
    l.k = (int)t.dims[0];
    l.rows = (int)t.dims[1];
    l.w = upload(f, t);
    if (t.type == DT_F8_E4M3) l.s = upload(f, need(f, name + ".scale"));
    else if (t.type != DT_BF16 && t.type != DT_F32) throw std::runtime_error(name + ": unexpected type");
    return l;
}

// wo_a is FP8 in the checkpoint (e4m3, e8m0 per 32 x 32) and is used as is (k_gemv_fp8w_n gives bit for bit the BF16
// GEMV on its exact BF16 values). STBL_WOA8=0 widens it to that BF16 copy instead (every e4m3 * 2^s fits BF16).
void load_wo_a(Layer &l, const StDir &f, const std::string &name) {
    l.wo_a = load_linear(f, name);
    if (l.wo_a.type != DT_F8_E4M3 || l.wo_a.rows % 32 || l.wo_a.k % 32)
        throw std::runtime_error(name + ": expected FP8 in 32 x 32 blocks");
    if (const char *e = getenv("STBL_WOA8"); e && e[0] && !atoi(e)) {
        const int rows = l.wo_a.rows, k = l.wo_a.k;
        const uint8_t *q = f.data(need(f, name + ".weight")), *s = f.data(need(f, name + ".scale"));
        std::vector<uint16_t> b((size_t)rows * k);
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < k; c++) {
                const uint8_t x = q[(size_t)r * k + c];
                const int ex = (x >> 3) & 15, man = x & 7;
                float v = ex ? ldexpf(1.f + man / 8.f, ex - 7) : ldexpf(man / 8.f, -6);
                v = ldexpf(x & 0x80 ? -v : v, (int)s[(size_t)(r / 32) * (k / 32) + c / 32] - 127);
                uint32_t u;
                memcpy(&u, &v, 4);
                b[(size_t)r * k + c] = (uint16_t)(u >> 16);
            }
        CK(cudaFree(l.wo_a.w));
        CK(cudaFree(l.wo_a.s));
        CK(cudaMalloc(&l.wo_a.w, b.size() * 2));
        CK(cudaMemcpy(l.wo_a.w, b.data(), b.size() * 2, cudaMemcpyHostToDevice));
        l.wo_a.s = nullptr;
        l.wo_a.type = DT_BF16;
        return;
    }
    l.wo_a8 = l.wo_a.w, l.wo_a8s = l.wo_a.s;
    l.wo_a.w = l.wo_a.s = nullptr;
}

float *dalloc(size_t n) {
    float *p;
    CK(cudaMalloc(&p, n * sizeof(float)));
    CK(cudaMemset(p, 0, n * sizeof(float)));
    // cudaMemset returns before the zeroing has run (default stream): it must not land on what a kernel of the compute
    // stream, which does not wait for it, writes next (the output-head screen's row bounds: stbl_head_bound)
    CK(cudaDeviceSynchronize());
    return p;
}

// Official precompute_freqs_cis in fp32: base frequencies, YaRN ramp when orig > 0.
float *rope_table(int dim, int ctx, double orig, double base, double factor, double fast, double slow) {
    std::vector<float> freqs(dim / 2);
    for (int i = 0; i < dim / 2; i++) freqs[i] = 1.0f / powf((float)base, (float)(2 * i) / (float)dim);
    if (orig > 0) {
        auto corr = [&](double rot) { return dim * log(orig / (rot * 2 * M_PI)) / (2 * log(base)); };
        const int low = std::max((int)floor(corr(fast)), 0), high = std::min((int)ceil(corr(slow)), dim - 1);
        const float span = (float)std::max((double)(high - low), 1e-3);
        for (int i = 0; i < dim / 2; i++) {
            const float ramp = std::min(std::max(((float)i - (float)low) / span, 0.f), 1.f);
            const float smooth = 1 - ramp;
            freqs[i] = freqs[i] / (float)factor * (1 - smooth) + freqs[i] * smooth;
        }
    }
    std::vector<float> t((size_t)ctx * dim);
    for (int p = 0; p < ctx; p++)
        for (int i = 0; i < dim / 2; i++) {
            const float a = (float)p * freqs[i];
            t[((size_t)p * (dim / 2) + i) * 2] = cosf(a);
            t[((size_t)p * (dim / 2) + i) * 2 + 1] = sinf(a);
        }
    float *d = dalloc(t.size());
    CK(cudaMemcpy(d, t.data(), t.size() * 4, cudaMemcpyHostToDevice));
    return d;
}

// STBL_FUSE bit 2: the ffn norm writes the experts' FP8 input moe_xq (in the front half's graph), the shared expert reads it.
bool moe_xq_early(const stbl_model *m, const Layer &l) {
    return m->fuse_xq && l.sh_w1.type == DT_F8_E4M3 && l.sh_w3.type == DT_F8_E4M3;
}

// official linear(): FP8 weights quantize their input to FP8 per 32 (power-of-two scales) first
// xq_ready: m->xq already holds the FP8 quantization of x (an FP8 gemv of the same x just ran).
void gemv(stbl_model *m, const Linear &l, float *y, const float *x, bool round_out, bool xq_ready = false) {
    if (l.type == DT_F8_E4M3) {
        if (!xq_ready) {
            stbl_act_quant_fp8_to(m->xq, x, l.k, m->st);
        }
        stbl_gemv_fp8(y, l.w, l.s, m->xq, l.rows, l.k, round_out, m->st);
    } else if (l.type == DT_BF16) {
        stbl_gemv_bf16(y, l.w, x, l.rows, l.k, round_out, 0, m->st);
    } else {
        stbl_gemv_f32(y, (const float *)l.w, x, l.rows, l.k, round_out, m->st);
    }
}

// Start timing section `cat`: the time since the previous mark goes to the previous section.
void mark(stbl_model *m, int cat) {
    if (!m->timing) return;
    if (m->timing == 2) {
        if (m->tev_n == m->tev.size()) {
            cudaEvent_t e;
            CK(cudaEventCreate(&e));
            m->tev.push_back(e), m->tev_cat.push_back(0);
        }
        CK(cudaEventRecord(m->tev[m->tev_n], m->st));
        m->tev_cat[m->tev_n++] = cat;
        return;
    }
    CK(cudaStreamSynchronize(m->st));
    const auto now = std::chrono::steady_clock::now();
    m->tsum[m->tcat] += std::chrono::duration<double>(now - m->tlast).count();
    m->tlast = now;
    m->tcat = cat;
}

std::vector<float> to_host(stbl_model *m, const float *d, int n) {
    std::vector<float> v(n);
    CK(cudaMemcpyAsync(v.data(), d, (size_t)n * 4, cudaMemcpyDeviceToHost, m->st));
    CK(cudaStreamSynchronize(m->st));
    return v;
}

// ---- experts ------------------------------------------------------------------------------------

void trace_ev(stbl_model *m, char k, int layer, int e) {
    if (!m->trace) return;
    const double t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - m->tr0).count();
    std::lock_guard<std::mutex> lk(m->tr_mu);
    m->tr.push_back({t, k, (int16_t)layer, (int16_t)e});
}

// STBL_DIRECT_SLOT: the expert cache in host NUMA memory when the checks pass (see dslot), else nullptr; on success the
// prefill buffers' slots come off *slots and get device memory (pf_dev).
uint8_t *dslot_alloc(stbl_model *m, const std::vector<std::string> &paths, int &slots, uint64_t expert_bytes,
                     uint64_t pf_bytes) {
    auto no = [](const char *why) {
        fprintf(stderr, "stbl: STBL_DIRECT_SLOT off: %s\n", why);
        return (uint8_t *)nullptr;
    };
    if (!m->mx_split) return no("STBL_MX_PACK layout");
    if (m->nur_n) return no("STBL_NURSERY on");
    if (expert_bytes % 4) return no("slot size not a multiple of 4");
    uint64_t A = 0;
    for (const std::string &p : paths) {
        struct statx sx;
        if (statx(AT_FDCWD, p.c_str(), 0, STATX_DIOALIGN, &sx) || !(sx.stx_mask & STATX_DIOALIGN) || !sx.stx_dio_offset_align ||
            !sx.stx_dio_mem_align || sx.stx_dio_mem_align > 4 || sx.stx_dio_offset_align > 4096)
            return no("O_DIRECT alignment unknown or memory alignment above 4");
        A = std::max<uint64_t>(A, sx.stx_dio_offset_align);
    }
    for (int li = 0; li < m->c.layers + (int)m->D.size(); li++) {
        const Layer &l = li < m->c.layers ? m->L[li] : m->D[li - m->c.layers];
        for (uint64_t p = 0, at = 0; p < 3; at += l.exp_bytes[p++]) {
            const uint64_t blocks = l.exp_bytes[p] / 17;
            for (const Layer::ExpSrc &x : l.exp_src[p])
                if ((at - x.w) % 4 || (at + blocks * 16 - x.s) % 4) return no("an expert's codes or scales off the slot's phase mod 4");
        }
    }
    const int take = (int)((pf_bytes + expert_bytes - 1) / expert_bytes);
    if (slots - take < m->c.topk) return no("too few slots");
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA, prop.location.id = 0;
    size_t gran = 0;
    if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS || !gran)
        return no("no host NUMA allocation granularity");
    const size_t sz = ((size_t)(slots - take) * expert_bytes + gran - 1) / gran * gran;
    CUmemGenericAllocationHandle h;
    if (cuMemCreate(&h, sz, &prop, 0) != CUDA_SUCCESS) return no("cuMemCreate on the host NUMA node failed");
    CUdeviceptr ptr = 0;
    CUmemAccessDesc ad[2] = {};
    ad[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE, ad[0].location.id = 0, ad[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    ad[1].location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA, ad[1].location.id = 0, ad[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (cuMemAddressReserve(&ptr, sz, gran, 0, 0) != CUDA_SUCCESS || cuMemMap(ptr, sz, 0, h, 0) != CUDA_SUCCESS ||
        cuMemSetAccess(ptr, sz, ad, 2) != CUDA_SUCCESS) {
        if (ptr) cuMemUnmap(ptr, sz), cuMemAddressFree(ptr, sz);
        cuMemRelease(h);
        return no("mapping the host NUMA memory failed");
    }
    cuMemRelease(h);  // freed with the mapping
    if (pf_bytes) {
        m->pf_dev_bytes = pf_bytes;
        CK(cudaMalloc(&m->pf_dev, m->pf_dev_bytes));
    }
    slots -= take;
    m->dslot = true, m->dio_align = A;
    fprintf(stderr, "stbl: direct slots: expert cache %d slots (%.1f GiB) in host NUMA memory, reads land in place (%llu-byte "
            "alignment), prefill buffers %.2f GiB in device memory (%d slots)\n",
            slots, slots * (double)expert_bytes / (1 << 30), (unsigned long long)A, m->pf_dev_bytes / (double)(1 << 30), take);
    return (uint8_t *)ptr;
}

// A piece holds at most kPiece bytes of FP4 codes. A stage holds its codes at 0 and its scales at kScaleAt, each read
// as the 4 KiB-aligned range around it (O_DIRECT).
constexpr uint64_t kPiece = 2 << 20, kAlign = 4096, kScaleAt = kPiece + 2 * kAlign, kStage = kScaleAt + kPiece / 16 + 2 * kAlign;

// Reads `bytes` at offset `off` of file fd into `stage`; returns where the data starts.
const uint8_t *read_range(stbl_model *m, uint8_t *stage, int fd, uint64_t off, uint64_t bytes) {
    const uint64_t start = m->direct ? off & ~(kAlign - 1) : off, need = off - start + bytes;
    const uint64_t len = m->direct ? (need + kAlign - 1) & ~(kAlign - 1) : need;
    uint64_t got = 0;
    while (got < need) {
        const ssize_t n = pread(fd, stage + got, len - got, (off_t)(start + got));
        if (n <= 0) return nullptr;  // n == 0: end of file (an O_DIRECT read may run past it)
        got += (uint64_t)n;
    }
    return stage + (off - start);
}

// Queues the copy of a piece's codes w and scales s (pinned) into the cache slot on st (or with STBL_MX_PACK=1 their
// repacking); returns the cudaError_t.
int land_copy(const Piece &pc, const uint8_t *w, const uint8_t *s, cudaStream_t st) {
    if (!pc.sdst) return stbl_mxfp4_pack(pc.dst, w, s, pc.bytes / 16, st);
    const cudaError_t e = cudaMemcpyAsync(pc.dst, w, pc.bytes, cudaMemcpyHostToDevice, st);
    return e != cudaSuccess ? e : cudaMemcpyAsync(pc.sdst, s, pc.bytes / 16, cudaMemcpyHostToDevice, st);
}

// STBL_DIRECT_SLOT: reads `bytes` at off of fd into dst (a host NUMA cache slot): the aligned middle straight there, the
// head and tail blocks into stage and copied by the CPU; false on a failed read.
bool read_direct(stbl_model *m, uint8_t *stage, int fd, uint64_t off, uint64_t bytes, uint8_t *dst) {
    const uint64_t A = m->dio_align, end = off + bytes, a0 = (off + A - 1) / A * A, a1 = end / A * A;
    auto rd = [&](uint8_t *buf, uint64_t at, uint64_t len, uint64_t need) {
        for (uint64_t got = 0; got < need;) {
            const ssize_t n = pread(fd, buf + got, len - got, (off_t)(at + got));
            if (n <= 0) return false;
            got += (uint64_t)n;
        }
        return true;
    };
    if (a1 <= a0) {  // no whole block inside: all through the stage
        const uint64_t s = off / A * A;
        if (!rd(stage, s, (end + A - 1) / A * A - s, end - s)) return false;
        memcpy(dst, stage + (off - s), bytes);
        return true;
    }
    if (!rd(dst + (a0 - off), a0, a1 - a0, a1 - a0)) return false;
    if (off < a0) {
        if (!rd(stage, a0 - A, A, A)) return false;
        memcpy(dst, stage + A - (a0 - off), a0 - off);
    }
    if (a1 < end) {
        if (!rd(stage, a1, A, end - a1)) return false;
        memcpy(dst + (a1 - off), stage, end - a1);
    }
    return true;
}

// STBL_CACHE_CHECK: a direct read's codes and scales in the slot against the file (buffered descriptor).
void cache_check(stbl_model *m, const Piece &pc) {
    auto it = m->cc_fd.find(pc.fd);
    if (it == m->cc_fd.end()) return;
    std::vector<uint8_t> b(pc.bytes + pc.bytes / 16);
    const bool rd = pread(it->second, b.data(), pc.bytes, pc.off) == (ssize_t)pc.bytes &&
                    pread(it->second, b.data() + pc.bytes, pc.bytes / 16, pc.soff) == (ssize_t)(pc.bytes / 16);
    const bool bad = !rd || memcmp(b.data(), pc.dst, pc.bytes) || memcmp(b.data() + pc.bytes, pc.sdst, pc.bytes / 16);
    m->cc_n++;
    if (bad && m->cc_bad++ < 8)
        fprintf(stderr, "stbl: STBL_CACHE_CHECK: layer %d expert %d piece at %llu differs\n", pc.layer, pc.e, (unsigned long long)pc.off);
}

// Reads a piece into `stage` and queues its landing in the cache slot on st; false on a failed read or launch.
// STBL_DIRECT_SLOT (pc.dir): read into the slot, nothing queued.
bool land_piece(stbl_model *m, uint8_t *stage, const Piece &pc, cudaStream_t st) {
    if (pc.dir) {
        const bool ok = read_direct(m, stage, pc.fd, pc.off, pc.bytes, pc.dst) &&
                        read_direct(m, stage, pc.fd, pc.soff, pc.bytes / 16, pc.sdst);
        if (ok && !m->cc_fd.empty()) cache_check(m, pc);
        return ok;
    }
    const uint8_t *w = read_range(m, stage, pc.fd, pc.off, pc.bytes);
    const uint8_t *s = w ? read_range(m, stage + kScaleAt, pc.fd, pc.soff, pc.bytes / 16) : nullptr;
    return s && land_copy(pc, w, s, st) == 0;
}

// STBL_URING: demand pieces queued by uring_submit; uring_wait returns once every copy has landed.
struct UrWait {
    std::atomic<int> left{0};
    std::atomic<bool> ok{true};
};

void uring_submit(stbl_model *m, const std::vector<Piece> &ps, UrWait &w, const std::vector<std::atomic<int> *> *per = nullptr,
                  const std::vector<std::atomic<int> *> *per3 = nullptr) {
    if (ps.empty()) return;
    w.left = (int)ps.size();
    {
        std::lock_guard<std::mutex> lk(m->ur->mu);
        for (size_t i = 0; i < ps.size(); i++) {
            m->ur->demand.push_back({ps[i], &w.left, &w.ok, nullptr});
            if (per) m->ur->demand.back().left2 = (*per)[i];
            if (per3) m->ur->demand.back().left3 = (*per3)[i];
        }
    }
    m->ur->cv.notify_all();
}

void uring_wait(UrWait &w) {
    while (w.left.load()) std::this_thread::yield();
    if (!w.ok) throw std::runtime_error("expert read failed");
}

// Reads the pieces into device memory with all reader threads; returns once every copy has landed.
void read_pieces(stbl_model *m, const std::vector<Piece> &ps) {
    struct Demand {
        std::atomic<int> &n;
        explicit Demand(std::atomic<int> &c) : n(c) { n++; }
        ~Demand() { n--; }
    } demand(m->demand);
    if (m->ur) {
        UrWait w;
        uring_submit(m, ps, w);
        uring_wait(w);
        return;
    }
    std::atomic<size_t> next{0};
    std::atomic<bool> ok{true};
    auto work = [&](int w) {
        for (size_t j; ok && (j = next++) < ps.size();) {
            if (!land_piece(m, m->rstage[w], ps[j], m->rstream[w]) || cudaStreamSynchronize(m->rstream[w]) != cudaSuccess)
                ok = false;
        }
    };
    std::vector<std::thread> pool;
    const int n = (int)std::min(m->rstage.size(), ps.size());
    for (int w = 1; w < n; w++) pool.emplace_back(work, w);
    work(0);
    for (auto &t : pool) t.join();
    if (!ok) throw std::runtime_error("expert read failed");
}

// Reads queued prefetch pieces with its own pinned stage and copy stream, waiting before each piece
// while a demand read is in flight.
void prefetch_worker(stbl_model *m) {
    uint8_t *stage = nullptr;
    cudaStream_t st = nullptr;
    if (cudaMallocHost(&stage, kStage) != cudaSuccess ||
        cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess)
        return;  // queued jobs stay at 0 and are read on demand
    for (;;) {
        std::shared_ptr<PfJob> job;
        int piece;
        {
            std::unique_lock<std::mutex> lk(m->pf_mu);
            m->pf_cv.wait(lk, [&] { return m->pf_stop || !m->pf_queue.empty(); });
            if (m->pf_stop) break;
            std::tie(job, piece) = m->pf_queue.front();
            m->pf_queue.pop_front();
        }
        while (m->demand.load() > 0) std::this_thread::yield();
        int state = 0;
        if (!job->state.compare_exchange_strong(state, 1) && state != 1) continue;  // cancelled, failed or taken
        if (!land_piece(m, stage, job->ps[piece], st) || cudaStreamSynchronize(st) != cudaSuccess) {
            job->state = 4;
            continue;
        }
        if (++job->done == (int)job->ps.size()) {
            state = 1;
            job->state.compare_exchange_strong(state, 2);
        }
    }
    cudaFreeHost(stage);
    cudaStreamDestroy(st);
}

// STBL_URING: the next piece to start: a demand piece, else (with no demand piece busy) a prefetch piece.
bool uring_next(stbl_model *m, UrReq &rq) {
    Uring &u = *m->ur;
    {
        std::lock_guard<std::mutex> lk(u.mu);
        if (!u.demand.empty()) {
            rq = u.demand.front();
            u.demand.pop_front();
            u.demand_busy++;
            return true;
        }
        if (u.demand_busy > 0 && u.pf_busy >= u.with_demand) return false;
    }
    const bool idle = u.demand_busy == 0;
    std::lock_guard<std::mutex> lk(m->pf_mu);
    auto take = [&](std::deque<std::pair<std::shared_ptr<PfJob>, int>> &q, bool bg) {
        while (!q.empty()) {
            auto [job, piece] = q.front();
            q.pop_front();
            int state = 0;
            if (!job->state.compare_exchange_strong(state, 1) && state != 1) continue;  // cancelled, failed or taken
            rq = {job->ps[piece], nullptr, nullptr, job, bg};
            job->inflight++;
            (bg ? u.bg_busy : u.pf_busy)++;
            return true;
        }
        return false;
    };
    if (u.pf_busy < u.pf_max && take(m->pf_queue, false)) return true;
    return idle && m->pf_queue.empty() && u.bg_busy < u.bg_max && take(m->pf_bg, true);
}

// STBL_URING: a piece has been read and copied (ok) or failed.
void uring_done(stbl_model *m, UrReq &rq, bool ok) {
    if (rq.left) {
        if (!ok) *rq.ok = false;
        {
            std::lock_guard<std::mutex> lk(m->ur->mu);
            m->ur->demand_busy--;
        }
        if (rq.left3) rq.left3->fetch_sub(1);
        if (rq.left2) rq.left2->fetch_sub(1);  // before the total, so that a zero total implies every expert's zero
        rq.left->fetch_sub(1);
    } else {
        if (rq.dem) {
            std::lock_guard<std::mutex> lk(m->ur->mu);
            m->ur->demand_busy--;
        } else if (rq.counted) (rq.bg ? m->ur->bg_busy : m->ur->pf_busy)--;
        if (m->pf_abandon) {
            std::lock_guard<std::mutex> lk(m->pf_mu);
            if (--rq.job->inflight == 0 && rq.job->state.load() == 6) (rq.job->nur ? m->nur_freed : m->pf_free).push_back(rq.job->slot);
        }
        if (!ok) {
            int st = rq.job->state.load();
            while (st != 6 && !rq.job->state.compare_exchange_weak(st, 4)) {}
        } else {
            if (rq.pc.mat < 2) rq.job->gu_done++;
            if (++rq.job->done == (int)rq.job->ps.size()) {
                int state = 1;
                if (rq.job->state.compare_exchange_strong(state, 2)) trace_ev(m, 'L', rq.job->layer, rq.job->e);
            }
        }
    }
    rq = UrReq();
}

// STBL_URING: the reader thread.
void uring_loop(stbl_model *m) {
    Uring &u = *m->ur;
    int reading = 0, extra = 0;  // reads in flight; of them, STBL_DIRECT_SLOT reads past a piece's first two
    const char *dd = getenv("STBL_DS_DEBUG");  // STBL_DS_DEBUG=1: log submissions, completions and stalls
    const bool dbg = dd && dd[0] && atoi(dd);
    long dbg_n = 0;
    auto dbg_t = std::chrono::steady_clock::now();
    if (u.cpu >= 0) {  // STBL_IO_CPU
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(u.cpu, &cs);
        pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
    }
    for (;;) {
        bool copying = false;
        for (Uring::Buf &bf : u.b) {
            if (bf.state != 2) continue;
            const cudaError_t q = cudaEventQuery(bf.ev);
            if (q == cudaErrorNotReady) {
                copying = true;
                continue;
            }
            uring_done(m, bf.rq, q == cudaSuccess);
            bf.state = 0;
        }
        if (!u.staged.empty()) {  // STBL_PF_DEFER: drop the abandoned, copy the urgent (or all while the GPU waits)
            const bool idle = m->gpu_wait.load() && cudaEventQuery(m->idle_ev) == cudaSuccess;
            int short_ = u.depth;
            for (const Uring::Buf &bf : u.b) short_ -= bf.state == 0;
            for (auto it = u.staged.begin(); it != u.staged.end();) {
                Uring::Buf &bf = u.b[*it];
                const int st = bf.rq.job->state.load();
                if (st == 6 || st == 3) {
                    if (m->pf_abandon) {
                        std::lock_guard<std::mutex> lk(m->pf_mu);
                        if (--bf.rq.job->inflight == 0 && st == 6) (bf.rq.job->nur ? m->nur_freed : m->pf_free).push_back(bf.rq.job->slot);
                    }
                    trace_ev(m, 'U', bf.rq.pc.layer, bf.rq.pc.e);
                    m->pf_unused++;
                    bf.rq = UrReq();
                    bf.state = 0;
                    it = u.staged.erase(it);
                    continue;
                }
                const bool urgent = bf.rq.job->urgent.load();
                if (!urgent && !idle && short_ <= 0) {
                    ++it;
                    continue;
                }
                if (!urgent && idle) m->pf_idle_copied++;
                short_--;
                trace_ev(m, 'C', bf.rq.pc.layer, bf.rq.pc.e);
                if (land_copy(bf.rq.pc, bf.src[0], bf.src[1], bf.st) != 0 || cudaEventRecord(bf.ev, bf.st) != cudaSuccess) {
                    uring_done(m, bf.rq, false);
                    bf.state = 0;
                } else {
                    bf.state = 2;
                    copying = true;
                }
                it = u.staged.erase(it);
            }
        }
        unsigned tail = *u.sq_tail, queued = 0, qextra = 0;
        for (int i = 0; i < (int)u.b.size(); i++) {
            Uring::Buf &bf = u.b[i];
            if (bf.state || reading - extra + (int)(queued - qextra) >= 2 * u.depth || !uring_next(m, bf.rq)) continue;
            const Piece &pc = bf.rq.pc;
            int nr = 0;
            auto sub = [&](uint8_t *buf, uint64_t start, uint64_t len, uint64_t need, int bi) {
                io_uring_sqe *e = &u.sqes[tail & *u.sq_mask];
                memset(e, 0, sizeof *e);
                e->opcode = u.fixed && bi >= 0 ? IORING_OP_READ_FIXED : IORING_OP_READ;
                e->fd = pc.fd, e->off = start, e->addr = (uint64_t)buf, e->len = (unsigned)len;
                e->buf_index = (uint16_t)std::max(bi, 0), e->user_data = (uint64_t)i * 8 + nr;
                bf.need[nr] = need;
                u.sq_arr[tail & *u.sq_mask] = tail & *u.sq_mask;
                tail++, queued++, qextra += nr >= 2, nr++;
            };
            bf.nf = 0;
            for (int r = 0; r < 2; r++) {  // codes, scales
                const uint64_t off = r ? pc.soff : pc.off, bytes = r ? pc.bytes / 16 : pc.bytes;
                if (pc.dir) {  // STBL_DIRECT_SLOT: the aligned middle into the slot, the head / tail blocks into the stage
                    uint8_t *dst = r ? pc.sdst : pc.dst;
                    const uint64_t A = m->dio_align, end = off + bytes, a0 = (off + A - 1) / A * A, a1 = end / A * A;
                    auto frag = [&](uint64_t s, uint64_t e2, uint64_t from, uint8_t *to, uint64_t n) {  // blocks [s, e2)
                        uint8_t *fb = bf.stage + (uint64_t)bf.nf * 2 * A;
                        bf.fsrc[bf.nf] = fb + (from - s), bf.fdst[bf.nf] = to, bf.flen[bf.nf] = (uint32_t)n, bf.nf++;
                        sub(fb, s, e2 - s, from + n - s, i);
                    };
                    if (a1 <= a0) frag(off / A * A, (end + A - 1) / A * A, off, dst, bytes);
                    else {
                        sub(dst + (a0 - off), a0, a1 - a0, a1 - a0, -1);
                        if (off < a0) frag(a0 - A, a0, off, dst, a0 - off);
                        if (a1 < end) frag(a1, a1 + A, a1, dst + (a1 - off), end - a1);
                    }
                    continue;
                }
                const uint64_t start = m->direct ? off & ~(kAlign - 1) : off;
                uint8_t *buf = pc.nur ? (r ? pc.sdst : pc.dst) - (off - start) : bf.stage + (r ? kScaleAt : 0);  // STBL_NURSERY: in place
                const uint64_t need = off - start + bytes;
                bf.src[r] = buf + (off - start);
                int bi = i;  // STBL_NURSERY: the registered chunk holding buf, or a plain read
                if (pc.nur) {
                    bi = -1;
                    for (int c = 0; u.nur_buf >= 0 && c < (int)m->nur_chunk.size(); c++)
                        if (buf >= m->nur_chunk[c].first && buf < m->nur_chunk[c].first + m->nur_chunk[c].second) bi = u.nur_buf + c;
                }
                sub(buf, start, m->direct ? (need + kAlign - 1) & ~(kAlign - 1) : need, need, bi);
            }
            bf.state = 1, bf.reads = nr, bf.bad = false;
            if (dbg && dbg_n++ < 400)
                fprintf(stderr, "stbl: ds-debug piece buf %d layer %d e %d dir %d reads %d nf %d\n", i, pc.layer, pc.e, (int)pc.dir, nr, bf.nf);
            trace_ev(m, bf.rq.left ? 'D' : bf.rq.bg ? 'B' : 'Q', pc.layer, pc.e);
        }
        __atomic_store_n(u.sq_tail, tail, __ATOMIC_RELEASE);
        reading += (int)queued, extra += (int)qextra;
        if (dbg && queued && (queued > u.sq_n || dbg_n++ < 400))
            fprintf(stderr, "stbl: ds-debug submit %u (extra %u) reading %d extra %d sq %u%s\n", queued, qextra, reading, extra,
                    u.sq_n, queued > u.sq_n ? " SQ OVERFLOW" : "");
        if (dbg && reading && std::chrono::steady_clock::now() - dbg_t > std::chrono::seconds(2)) {
            dbg_t = std::chrono::steady_clock::now();
            fprintf(stderr, "stbl: ds-debug stall? reading %d extra %d copying %d staged %zu bufs:", reading, extra, (int)copying,
                    u.staged.size());
            for (int i = 0; i < (int)u.b.size(); i++)
                if (u.b[i].state) fprintf(stderr, " %d:s%d/r%d", i, u.b[i].state, u.b[i].reads);
            fprintf(stderr, "\n");
        }
        if (!reading && !copying && !(m->gpu_wait.load() && !u.staged.empty())) {
            std::unique_lock<std::mutex> lk(u.mu);
            if (u.stop) break;
            if (u.demand.empty()) u.cv.wait_for(lk, std::chrono::milliseconds(1));
            continue;
        }
        bool spin = u.spin == 2 && reading;  // STBL_IO_SPIN: poll the completion queue instead of sleeping in it
        for (const Uring::Buf &bf : u.b)
            if (u.spin == 1 && bf.state == 1 && (bf.rq.left || bf.rq.dem)) spin = true;
        const unsigned wait = reading && !copying && !spin ? 1 : 0;  // pending copies are polled
        if (syscall(__NR_io_uring_enter, u.fd, queued, wait, IORING_ENTER_GETEVENTS, nullptr, 0) < 0 && errno != EINTR)
            throw std::runtime_error("io_uring_enter failed");
        unsigned head = *u.cq_head, reaped = 0;
        while (head != __atomic_load_n(u.cq_tail, __ATOMIC_ACQUIRE)) {
            const io_uring_cqe &c = u.cqes[head & *u.cq_mask];
            Uring::Buf &bf = u.b[c.user_data / 8];
            head++, reaped++, reading--, extra -= c.user_data % 8 >= 2;
            if (c.res < 0 || (uint64_t)c.res < bf.need[c.user_data % 8]) bf.bad = true;
            if (dbg && (c.res < 0 || (uint64_t)c.res < bf.need[c.user_data % 8] || dbg_n++ < 400))
                fprintf(stderr, "stbl: ds-debug cqe buf %llu read %llu res %d need %llu reads left %d reading %d\n",
                        (unsigned long long)(c.user_data / 8), (unsigned long long)(c.user_data % 8), c.res,
                        (unsigned long long)bf.need[c.user_data % 8], bf.reads - 1, reading);
            if (--bf.reads) continue;
            trace_ev(m, bf.rq.left ? 'Y' : bf.rq.bg ? 'b' : 'Z', bf.rq.pc.layer, bf.rq.pc.e);
            if (bf.rq.pc.dir && !bf.bad)  // STBL_DIRECT_SLOT: the head / tail bytes from the stage
                for (int k = 0; k < bf.nf; k++) memcpy(bf.fdst[k], bf.fsrc[k], bf.flen[k]);
            if (bf.rq.pc.dir && !bf.bad && !m->cc_fd.empty()) cache_check(m, bf.rq.pc);
            if (bf.rq.pc.nur || bf.rq.pc.dir) {  // STBL_NURSERY / STBL_DIRECT_SLOT: read in place, nothing to copy
                uring_done(m, bf.rq, !bf.bad);
                bf.state = 0;
                continue;
            }
            if (!bf.bad && !bf.rq.left && m->pf_defer && !bf.rq.job->urgent.load()) {  // STBL_PF_DEFER: stays staged
                (bf.rq.bg ? u.bg_busy : u.pf_busy)--;
                bf.rq.counted = false;
                bf.state = 3;
                u.staged.push_back((int)(c.user_data / 8));
                m->pf_staged++;
                continue;
            }
            if (bf.bad || land_copy(bf.rq.pc, bf.src[0], bf.src[1], bf.st) != 0 ||
                cudaEventRecord(bf.ev, bf.st) != cudaSuccess) {
                uring_done(m, bf.rq, false);
                bf.state = 0;
                continue;
            }
            bf.state = 2;
        }
        __atomic_store_n(u.cq_head, head, __ATOMIC_RELEASE);
        if (!reaped && (copying || !u.staged.empty() || spin)) std::this_thread::yield();
    }
}

// Sets up an io_uring of `entries` submission entries and maps its rings into u.
void ring_setup(Uring &u, unsigned entries) {
    io_uring_params pr;
    memset(&pr, 0, sizeof pr);
    u.fd = (int)syscall(__NR_io_uring_setup, entries, &pr);
    if (u.fd < 0) throw std::runtime_error("io_uring_setup failed");
    auto ring = [&](size_t bytes, uint64_t what) {
        void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, u.fd, (off_t)what);
        if (p == MAP_FAILED) throw std::runtime_error("io_uring mmap failed");
        return (uint8_t *)p;
    };
    uint8_t *sq = ring(pr.sq_off.array + pr.sq_entries * 4, IORING_OFF_SQ_RING);
    uint8_t *cq = ring(pr.cq_off.cqes + pr.cq_entries * sizeof(io_uring_cqe), IORING_OFF_CQ_RING);
    u.sqes = (io_uring_sqe *)ring(pr.sq_entries * sizeof(io_uring_sqe), IORING_OFF_SQES);
    u.sq_tail = (unsigned *)(sq + pr.sq_off.tail), u.sq_mask = (unsigned *)(sq + pr.sq_off.ring_mask);
    u.sq_arr = (unsigned *)(sq + pr.sq_off.array);
    u.cq_head = (unsigned *)(cq + pr.cq_off.head), u.cq_tail = (unsigned *)(cq + pr.cq_off.tail);
    u.cq_mask = (unsigned *)(cq + pr.cq_off.ring_mask), u.cqes = (io_uring_cqe *)(cq + pr.cq_off.cqes);
    u.sq_n = pr.sq_entries;
}

void uring_open(stbl_model *m, int depth, int pf_max, int extra) {
    auto u = std::make_unique<Uring>();
    u->pf_max = pf_max;
    u->depth = depth;
    const char *wd = getenv("STBL_PF_WITH_DEMAND"), *bi = getenv("STBL_PF_BG_INFLIGHT");
    u->with_demand = wd && wd[0] ? atoi(wd) : 8;
    const char *sp = getenv("STBL_IO_SPIN"), *ic = getenv("STBL_IO_CPU");
    u->spin = sp && sp[0] ? atoi(sp) : 1;
    u->cpu = ic && ic[0] ? atoi(ic) : -1;
    u->bg_max = bi && bi[0] ? atoi(bi) : 2;
    ring_setup(*u, (m->dslot ? 6 : 2) * depth);  // two reads per piece (STBL_DIRECT_SLOT: up to six)
    const int nb = depth + extra;
    u->b.resize(nb);
    std::vector<iovec> iov(nb);
    for (int i = 0; i < nb; i++) {
        CK(cudaMallocHost(&u->b[i].stage, kStage));
        if ((uintptr_t)u->b[i].stage % kAlign) throw std::runtime_error("reader stage is not page aligned");
        CK(cudaStreamCreateWithFlags(&u->b[i].st, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&u->b[i].ev, cudaEventDisableTiming));
        iov[i] = {u->b[i].stage, kStage};
    }
    const char *nf = getenv("STBL_NURSERY_FIXED");
    if (!m->nur_chunk.empty() && (!nf || !nf[0] || atoi(nf))) {  // with the nursery chunks, else the stages alone
        for (auto [p, n] : m->nur_chunk) iov.push_back({p, n});
        u->fixed = syscall(__NR_io_uring_register, u->fd, IORING_REGISTER_BUFFERS, iov.data(), (unsigned)iov.size()) == 0;
        if (u->fixed) u->nur_buf = nb;
        fprintf(stderr, "stbl: nursery chunks %sregistered with io_uring\n", u->fixed ? "" : "not ");
    }
    if (!u->fixed) u->fixed = syscall(__NR_io_uring_register, u->fd, IORING_REGISTER_BUFFERS, iov.data(), nb) == 0;
    m->ur = std::move(u);
    m->ur->th = std::thread(uring_loop, m);
}

// STBL_PF2_BG: a background prefetch's queued pieces move to the prefetch queue, at its front when its layer is waiting
// for it (pf_mu held).
void pf_promote(stbl_model *m, const std::shared_ptr<PfJob> &jb, bool front) {
    std::vector<std::pair<std::shared_ptr<PfJob>, int>> mv;
    for (auto it = m->pf_bg.begin(); it != m->pf_bg.end();) {
        if (it->first == jb) {
            mv.push_back(*it);
            it = m->pf_bg.erase(it);
        } else {
            ++it;
        }
    }
    jb->bg = false;
    m->pf_promoted++;
    m->pf_queue.insert(front ? m->pf_queue.begin() : m->pf_queue.end(), mv.begin(), mv.end());
}

// STBL_PF_PROMOTE: the queued pieces of a prefetch its layer has routed move to the demand queue.
void pf_demand(stbl_model *m, const std::shared_ptr<PfJob> &jb) {
    std::vector<UrReq> mv;
    {
        std::lock_guard<std::mutex> lk(m->pf_mu);
        for (auto *q : {&m->pf_queue, &m->pf_bg})
            for (auto it = q->begin(); it != q->end();) {
                if (it->first == jb) {
                    mv.push_back({jb->ps[it->second], nullptr, nullptr, jb, false, true, nullptr, nullptr, true});
                    it = q->erase(it);
                } else {
                    ++it;
                }
            }
        jb->inflight += (int)mv.size();
    }
    if (mv.empty()) return;
    m->pf_promoted++;
    {
        std::lock_guard<std::mutex> lk(m->ur->mu);
        m->ur->demand.insert(m->ur->demand.end(), mv.begin(), mv.end());
    }
    m->ur->cv.notify_all();
}

// A slot to fill: never used, freed by a cancelled prefetch, or the least recently used one that no
// prefetch is still reading into.
int take_slot(stbl_model *m) {
    ExpertCache &ec = m->ec;
    if (!m->free_slots.empty()) {
        const int s = m->free_slots.back();
        m->free_slots.pop_back();
        return s;
    }
    if (m->next_slot < ec.slots) return m->next_slot++;
    auto best = ec.lru.end();  // STBL_EVICT_TAIL: the lowest decayed use count of the tail (never used: at once)
    double best_f = 0;
    int seen = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (auto it = ec.lru.end(); it != ec.lru.begin();) {
        --it;
        if (!m->wave_pin.empty() && std::find(m->wave_pin.begin(), m->wave_pin.end(), *it) != m->wave_pin.end()) continue;
        if (m->dslot && m->ds_use[ec.where.find(*it)->second.first] == m->ds_tick) {  // STBL_DIRECT_SLOT: still read
            m->ds_skip++;
            continue;
        }
        if (m->ev_long_on) {  // STBL_EVICT_LONG: the job lookup only for a slot whose count would win
            const double f = m->ev_freq[(size_t)(*it >> 32) * m->c.experts + (uint32_t)*it];
            if (best != ec.lru.end() && f >= best_f) {
                if (++seen >= m->ev_tail) break;
                continue;
            }
            auto job = m->pf_jobs.find(*it);
            if (job != m->pf_jobs.end() && job->second->state.load() < 2) continue;
            best = it, best_f = f;
            if (++seen >= m->ev_tail || f == 0.0) break;
            continue;
        }
        auto job = m->pf_jobs.find(*it);
        if (job != m->pf_jobs.end() && job->second->state.load() < 2) continue;
        const double f = m->ev_tail > 0 ? m->ev_freq[(size_t)(*it >> 32) * m->c.experts + (uint32_t)*it] : 0.0;
        if (best == ec.lru.end() || f < best_f) best = it, best_f = f;
        if (++seen >= m->ev_tail || f == 0.0) break;
    }
    m->ev_scan_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    m->ev_scans++, m->ev_seen += seen;
    if (best == ec.lru.end()) throw std::runtime_error("every expert cache slot is being read into");
    const uint64_t key = *best;
    trace_ev(m, 'V', (int)(key >> 32), (int)(uint32_t)key);
    if (m->pf_adapt && ++m->pa_evn && m->pa_by >= 0) {  // STBL_PF_ADAPT: evicted for a prefetch
        if (m->pa_evicted.size() >= 8192) m->pa_evicted.clear();
        m->pa_evicted[key] = {m->pa_by, m->pa_evn};
    }
    if (auto job = m->pf_jobs.find(key); job != m->pf_jobs.end()) m->pf_jobs.erase(job);
    const int s = ec.where[key].first;
    ec.where.erase(key);
    ec.lru.erase(best);
    return s;
}

// Appends the reads of expert e of a layer (gate, up, down) to `ps`, landing at dst: runs of at most kPiece / 16
// blocks of 32 values, each its FP4 codes and their scales. A matrix's region of the slot holds its codes, then its
// scales (STBL_MX_PACK=1: its 17-byte blocks).
// STBL_NURSERY (ns): dst is ns->base, the scales go to ns->scale.
void expert_pieces(const stbl_model *m, int layer, int e, uint8_t *dst, std::vector<Piece> &ps, uint64_t piece = kPiece,
                   const NurSlot *ns = nullptr) {
    const Layer &l = layer < m->c.layers ? m->L[layer] : m->D[layer - m->c.layers];  // the draft blocks follow the layers
    const size_t first = ps.size();
    for (uint64_t p = 0, at = 0; p < 3; at += l.exp_bytes[p++]) {
        const Layer::ExpSrc &x = l.exp_src[p][e];
        const uint64_t blocks = l.exp_bytes[p] / 17;
        for (uint64_t b = 0; b < blocks; b += piece / 16)
            ps.push_back({dst + at + b * (m->mx_split ? 16 : 17), m->rfd[x.shard], x.w + b * 16, std::min(piece / 16, blocks - b) * 16,
                          x.s + b, (int16_t)layer, (int16_t)e,
                          ns ? ns->scale[p] + b : m->mx_split ? dst + at + blocks * 16 + b : nullptr, ns != nullptr});
    }
    const bool dir = m->dslot && !ns && dst >= m->ec.mem && dst < m->ec.mem + (uint64_t)m->ec.slots * m->ec.slot_bytes;
    for (size_t i = first, p = 0, at = 0; i < ps.size(); i++) {  // the matrix of each piece (STBL_EXPERT_EARLY)
        while (p < 2 && ps[i].dst >= dst + at + l.exp_bytes[p]) at += l.exp_bytes[p++];
        ps[i].mat = (int8_t)p, ps[i].dir = dir;
    }
}

// ---- STBL_NURSERY ---------------------------------------------------------------------------------
// Slots are filled only from moe(), after its cudaEventSynchronize(route_ev): every kernel of the layers before has run, so
// a slot whose expert this call has not routed (tick) is read by no queued kernel, except through a promotion copy (cslot).

bool resident(const stbl_model *m, uint64_t key) { return m->ec.where.count(key) || m->nur_where.count(key); }

// The expert leaves the nursery's map; its slot is free once nur_free has it.
void nur_unmap(stbl_model *m, int s) {
    NurSlot &x = m->nur[s];
    if (x.key == ~0ull) return;
    m->nur_where.erase(x.key);
    for (int p = 0; p < 3; p++) m->nur_sc.erase(x.base + (p ? m->L[0].exp_bytes[0] + (p > 1 ? m->L[0].exp_bytes[1] : 0) : 0));
    x.key = ~0ull, x.cslot = -1;
}

// A prefetch's expert leaves the cache or the nursery, its slot free now or (abandoned reads) once its pieces have landed.
void job_unmap(stbl_model *m, uint64_t key, const PfJob &jb, bool now) {
    if (jb.nur) {
        nur_unmap(m, jb.slot);
        if (now) m->nur_free.push_back(jb.slot);
        return;
    }
    auto w = m->ec.where.find(key);
    if (now) m->free_slots.push_back(w->second.first);
    m->ec.lru.erase(w->second.second);
    m->ec.where.erase(w);
}

// Expert e of a main layer goes into free nursery slot s (its three matrices' codes must share their place within a page).
bool nur_fits(const stbl_model *m, int layer, int e) {
    const Layer &l = m->L[layer];
    const uint64_t ph = l.exp_src[0][e].w & (kAlign - 1);
    return !(ph & 7) && (l.exp_src[1][e].w & (kAlign - 1)) == ph && (l.exp_src[2][e].w & (kAlign - 1)) == ph;
}

NurSlot &nur_assign(stbl_model *m, int s, int layer, int e, int uses) {
    const Layer &l = m->L[layer];
    NurSlot &x = m->nur[s];
    x.key = (uint64_t)layer << 32 | (uint32_t)e, x.uses = uses, x.tick = m->nur_tick, x.gen++, x.cslot = -1;
    x.base = x.start + (l.exp_src[0][e].w & (kAlign - 1));
    uint8_t *area = x.start + l.exp_bytes[0] + l.exp_bytes[1] + l.exp_bytes[2] + kAlign;
    for (uint64_t p = 0, at = 0; p < 3; at += l.exp_bytes[p++]) {
        x.scale[p] = area + (l.exp_src[p][e].s & (kAlign - 1));
        area += (l.exp_bytes[p] / 17 + 2 * kAlign - 1) & ~(kAlign - 1);
        m->nur_sc[x.base + at] = x.scale[p];
    }
    m->nur_where[x.key] = s;
    m->nur_age.emplace_back(s, x.gen);
    return x;
}

// The oldest nursery expert that nothing reads or holds (no prefetch job, not routed by this call, not being copied).
std::deque<std::pair<int, uint32_t>>::iterator nur_oldest(stbl_model *m, bool promotable) {
    for (auto it = m->nur_age.begin(); it != m->nur_age.end();) {
        const NurSlot &x = m->nur[it->first];
        if (x.gen != it->second || x.key == ~0ull) {  // stale
            it = m->nur_age.erase(it);
            continue;
        }
        if (x.tick != m->nur_tick && x.cslot < 0 && !m->pf_jobs.count(x.key) && (promotable || x.uses < m->nur_promote)) return it;
        ++it;
    }
    return m->nur_age.end();
}

// A slot for a read: a free one, else the oldest expert below the promotion count is dropped; -1: none (the read goes to the
// cache, as without the nursery).
int nur_take(stbl_model *m) {
    if (m->nur_free.empty()) {
        auto it = nur_oldest(m, false);
        if (it == m->nur_age.end()) return -1;
        const int s = it->first;
        m->nur_stat[m->nur[s].uses ? 5 : 4]++;
        trace_ev(m, 'd', (int)(m->nur[s].key >> 32), (int)(uint32_t)m->nur[s].key);
        nur_unmap(m, s);
        m->nur_age.erase(it);
        return s;
    }
    const int s = m->nur_free.back();
    m->nur_free.pop_back();
    return s;
}

// Queues the copy of nursery slot s into a cache slot on nur_st.
void nur_copy(stbl_model *m, int s) {
    NurSlot &x = m->nur[s];
    const Layer &l = m->L[x.key >> 32];
    x.cslot = take_slot(m);
    uint8_t *dst = m->ec.mem + (uint64_t)x.cslot * m->ec.slot_bytes;
    for (uint64_t p = 0, at = 0; p < 3; at += l.exp_bytes[p++]) {
        const uint64_t codes = l.exp_bytes[p] / 17 * 16;
        CK(cudaMemcpyAsync(dst + at, x.base + at, codes, cudaMemcpyHostToDevice, m->nur_st));
        CK(cudaMemcpyAsync(dst + at + codes, x.scale[p], codes / 16, cudaMemcpyHostToDevice, m->nur_st));
    }
    CK(cudaEventRecord(m->nur_cev, m->nur_st));
    trace_ev(m, 'p', (int)(x.key >> 32), (int)(uint32_t)x.key);
}

// The copied expert joins the cache; its nursery slot is free.
void nur_commit(stbl_model *m, int s) {
    NurSlot &x = m->nur[s];
    m->ec.lru.push_front(x.key);
    m->ec.where[x.key] = {x.cslot, m->ec.lru.begin()};
    m->nur_stat[3]++;
    trace_ev(m, 'c', (int)(x.key >> 32), (int)(uint32_t)x.key);
    (x.tick == m->nur_tick ? m->nur_hold : m->nur_free).push_back(s);
    nur_unmap(m, s);
}

// While the host waits for reads: a finished promotion copy is committed; once the GPU is idle (event `idle` has passed; or
// STBL_NURSERY_IDLE=0), the oldest experts are dropped (below the promotion count) or one is copied, until nur_keep slots are
// free.
void nur_service(stbl_model *m, cudaEvent_t idle) {
    if (m->nur_copying >= 0) {
        if (cudaEventQuery(m->nur_cev) != cudaSuccess) return;
        nur_commit(m, m->nur_copying);
        m->nur_copying = -1;
    }
    if ((int)m->nur_free.size() >= m->nur_keep || (m->nur_idle && (!idle || cudaEventQuery(idle) != cudaSuccess))) return;
    while ((int)m->nur_free.size() < m->nur_keep) {
        auto it = nur_oldest(m, true);
        if (it == m->nur_age.end()) return;
        const int s = it->first;
        m->nur_age.erase(it);
        if (m->nur[s].uses < m->nur_promote) {
            m->nur_stat[m->nur[s].uses ? 5 : 4]++;
            trace_ev(m, 'd', (int)(m->nur[s].key >> 32), (int)(uint32_t)m->nur[s].key);
            nur_unmap(m, s);
            m->nur_free.push_back(s);
            continue;
        }
        nur_copy(m, s);
        m->nur_copying = s;
        return;
    }
}

// Before a prefill: the nursery empties into the cache (the experts used at least nur_promote times, copied one after another
// while the GPU is idle) or is dropped, so that the prefill and its retention see only the cache.
void nur_flush(stbl_model *m) {
    if (!m->nur_n) return;
    if (m->nur_copying >= 0) {
        CK(cudaEventSynchronize(m->nur_cev));
        nur_commit(m, m->nur_copying);
        m->nur_copying = -1;
    }
    m->nur_tick++;
    m->nur_free.insert(m->nur_free.end(), m->nur_hold.begin(), m->nur_hold.end());
    m->nur_hold.clear();
    for (const auto &[s, gen] : std::vector<std::pair<int, uint32_t>>(m->nur_age.begin(), m->nur_age.end())) {
        NurSlot &x = m->nur[s];
        if (x.gen != gen || x.key == ~0ull) continue;
        if (x.uses >= m->nur_promote) {
            nur_copy(m, s);
            CK(cudaEventSynchronize(m->nur_cev));
            m->nur_stat[7]++;
            nur_commit(m, s);
        } else {
            m->nur_stat[x.uses ? 5 : 4]++;
            nur_unmap(m, s);
            m->nur_free.push_back(s);
        }
    }
    m->nur_age.clear();
}

// The routed experts' products of a launch: n matrices w[j] of rows x k (each its region of a cache slot), as
// stbl_gemv_mxfp4_cols takes them, in the cache's layout. STBL_NURSERY: a nursery expert's scales are elsewhere, and matrices
// whose codes are not 16-byte aligned (the slower loads) get their own launch.
void expert_gemv(const stbl_model *m, const std::vector<const void *> &w, const int *nc, const float *const *x, float *const *y,
                 int n, int rows, int k) {
    if (!m->mx_split) return stbl_gemv_mxfp4_cols(w.data(), nc, x, y, n, rows, k, m->st);
    std::vector<const void *> s(n);
    int odd = 0;
    for (int j = 0; j < n; j++) {
        s[j] = (const uint8_t *)w[j] + (size_t)rows * k / 2;
        if (!m->nur_n) continue;
        if (auto f = m->nur_sc.find(w[j]); f != m->nur_sc.end()) s[j] = f->second;
        odd += ((uintptr_t)w[j] & 15) != 0;
    }
    if (odd == 0 || odd == n) return stbl_gemv_mxfp4_cols_split(w.data(), s.data(), nc, x, y, n, rows, k, m->st);
    for (int a = 0; a < 2; a++) {  // the aligned ones, then the others
        std::vector<const void *> w2, s2;
        std::vector<int> nc2;
        std::vector<const float *> x2;
        std::vector<float *> y2;
        for (int j = 0; j < n; j++) {
            if ((((uintptr_t)w[j] & 15) != 0) != (a == 1)) continue;
            w2.push_back(w[j]), s2.push_back(s[j]), nc2.push_back(nc[j]);
            x2.insert(x2.end(), x + (size_t)j * 8, x + (size_t)j * 8 + 8);
            y2.insert(y2.end(), y + (size_t)j * 8, y + (size_t)j * 8 + 8);
        }
        stbl_gemv_mxfp4_cols_split(w2.data(), s2.data(), nc2.data(), x2.data(), y2.data(), (int)w2.size(), rows, k, m->st);
    }
}

// STBL_PF_ADAPT: a bucket's decayed counts take one more observation (issued, useful pieces, white pieces, white in flight,
// polluting misses).
void pa_note(stbl_model *m, int k, double iss, double use, double white, double ahead, double poll) {
    constexpr double d = 0.99;  // about 70 observations' half-life
    const double x[5] = {iss, use, white, ahead, poll};
    for (int i = 0; i < 5; i++) m->pa_dec[k][i] = m->pa_dec[k][i] * d + x[i];
}

// STBL_PF_ADAPT: a bucket's net value per guess issued (ms, decayed counts, current prices).
double pa_value(const stbl_model *m, int k, bool total = false) {
    const double *q = m->pa_dec[k];
    const double v = q[1] * m->pa_beta - q[2] * m->pa_bw - q[3] * m->pa_gamma - q[4] * 9 * m->pa_beta;
    return total ? v : v / std::max(q[0], 1e-9);
}

// STBL_PF_ADAPT: the read wait of a layer (ms) against its awaited pieces x and the white pieces in flight at its routing z:
// decayed least squares of y ~ a + beta x + gamma z (STBL_PA_CAL: the fit), kept to sane ranges until 200 waits are in.
void pa_fit(stbl_model *m, double xd, double xp, double z, bool sev, double y) {
    constexpr double d = 0.998;
    const double r[4][5] = {{1, xd + xp, z}, {1, (double)sev, xd + xp, z}, {1, (double)sev, xd, xp, z},
                            {1, xd + xp, std::max(0.0, z - 3)}};
    const int K[4] = {3, 4, 5, 3}, bi[4] = {1, 2, 2, 1}, gi[4] = {2, 3, 4, 2};
    ++m->pa_waits;
    for (int f = 0; f < 4; f++) {
        double(*g)[7] = m->pa_g[f];
        const int k = K[f];
        for (int i = 0; i < k; i++) {
            for (int j = 0; j < k; j++) g[i][j] = g[i][j] * d + r[f][i] * r[f][j];
            g[i][k] = g[i][k] * d + r[f][i] * y;
        }
        if (m->pa_waits < 200) continue;
        double a[6][7];
        memcpy(a, g, sizeof a);
        bool ok = true;
        for (int i = 0; i < k && ok; i++) {
            int pv = i;
            for (int j = i + 1; j < k; j++)
                if (fabs(a[j][i]) > fabs(a[pv][i])) pv = j;
            if (fabs(a[pv][i]) < 1e-9) {
                ok = false;
                break;
            }
            for (int c = 0; c <= k; c++) std::swap(a[i][c], a[pv][c]);
            for (int j = 0; j < k; j++) {
                if (j == i) continue;
                const double fj = a[j][i] / a[i][i];
                for (int c = 0; c <= k; c++) a[j][c] -= fj * a[i][c];
            }
        }
        if (ok) m->pa_fb[f][0] = a[bi[f]][k] / a[bi[f]][bi[f]], m->pa_fb[f][1] = a[gi[f]][k] / a[gi[f]][gi[f]];
    }
    if (m->pa_waits < 200) return;
    const int f = m->pa_cal & 3;
    m->pa_beta = std::min(1.0, std::max(0.02, m->pa_fb[f][0]));
    m->pa_gamma = m->pa_cal & 16 ? 0.0 : std::min(2 * m->pa_beta, std::max(0.0, m->pa_fb[f][1]));
}

// STBL_PF_ADAPT: whether a guess of bucket k is read.
bool pa_admit(stbl_model *m, int k) {
    if (m->pa_off[k]) {
        m->pa_cnt[k][9]++;
        return false;
    }
    if (m->pf_adapt < 2 || m->pa_dec[k][0] < 16 || pa_value(m, k) > 0 || ++m->pa_tick[k] % 16 == 0) return true;
    m->pa_cnt[k][9]++;
    return false;
}

// Cache slot of expert e of a layer, in *ptr. Returns 0 when its bytes are there; 1 when they were
// appended to `ps` (the caller reads them before the slot is used); 2 when a prefetch is still reading
// them (the caller waits for *job, and reads job->ps itself if that read failed). STBL_NURSERY: or its nursery slot (a miss
// with `nursery` goes there when one can be had).
int expert(stbl_model *m, int layer, int e, std::vector<Piece> &ps, const uint8_t **ptr, std::shared_ptr<PfJob> *job,
           bool nursery = false) {
    ExpertCache &ec = m->ec;
    const uint64_t key = (uint64_t)layer << 32 | (uint32_t)e;
    auto it = ec.where.find(key);
    NurSlot *ns = nullptr;
    if (it == ec.where.end() && m->nur_n)
        if (auto nt = m->nur_where.find(key); nt != m->nur_where.end()) ns = &m->nur[nt->second];
    if (it != ec.where.end() || ns) {
        if (ns) {
            ns->uses++, ns->tick = m->nur_tick;
            *ptr = ns->base;
        } else {
            ec.lru.splice(ec.lru.begin(), ec.lru, it->second.second);
            *ptr = ec.mem + (uint64_t)it->second.first * ec.slot_bytes;
        }
        auto jt = m->pf_jobs.find(key);
        if (jt == m->pf_jobs.end()) {
            ec.hits++;
            m->nur_stat[2] += ns != nullptr;
            trace_ev(m, ns ? 'N' : 'H', layer, e);
            return 0;
        }
        std::shared_ptr<PfJob> jb = jt->second;
        m->pf_jobs.erase(jt);
        int state = 0;
        if (jb->state.compare_exchange_strong(state, 5) || state == 4) {  // not started, or failed
            ps.insert(ps.end(), jb->ps.begin(), jb->ps.end());
            ec.misses++;
            trace_ev(m, 'T', layer, e);
            return 1;
        }
        ec.hits++;
        if (state == 2) {
            m->pf[1]++;
            trace_ev(m, 'A', layer, e);
            return 0;
        }
        m->pf[2]++;
        trace_ev(m, 'I', layer, e);
        if (m->pf_defer) {
            jb->urgent = true;
            m->ur->cv.notify_all();
        }
        if (m->pf_dem && m->ur) {
            pf_demand(m, jb);
        } else if (jb->bg) {
            {
                std::lock_guard<std::mutex> lk(m->pf_mu);
                pf_promote(m, jb, true);
            }
            if (m->ur) m->ur->cv.notify_all();
        }
        *job = jb;
        return 2;
    }
    ec.misses++;
    if (m->pf_adapt)  // STBL_PF_ADAPT: a miss on an expert evicted for a prefetch's slot
        if (auto pt = m->pa_evicted.find(key); pt != m->pa_evicted.end()) {
            const int bb = pt->second.first;
            if (m->pa_evn - pt->second.second <= 8) {
                m->pa_cnt[bb][8]++;
                pa_note(m, bb, 0, 0, 0, 0, 1);
            }
            m->pa_evicted.erase(pt);
        }
    trace_ev(m, 'M', layer, e);
    if (nursery && m->nur_n && nur_fits(m, layer, e)) {
        if (const int s = nur_take(m); s >= 0) {
            NurSlot &x = nur_assign(m, s, layer, e, 1);
            expert_pieces(m, layer, e, x.base, ps, kPiece, &x);
            m->nur_stat[0]++;
            *ptr = x.base;
            return 1;
        }
        m->nur_stat[6]++;
    }
    uint8_t *dst = ec.mem + (uint64_t)take_slot(m) * ec.slot_bytes;
    expert_pieces(m, layer, e, dst, ps);
    ec.lru.push_front(key);
    ec.where[key] = {(int)((dst - ec.mem) / ec.slot_bytes), ec.lru.begin()};
    if (m->dslot) m->ds_use[(dst - ec.mem) / ec.slot_bytes] = m->ds_tick;
    *ptr = dst;
    return 1;
}

// ---- several positions --------------------------------------------------------------------------
// A forward of n <= kMaxPos consecutive positions (pos .. pos + n - 1) runs layer by layer: the weight
// products of a layer take all positions at once (each column computed as a one-position call would),
// the rest runs position by position in order. So the n positions give bit for bit the results of n
// one-position forwards. With n > 1 every overwrite of a position's window KV slot or compressor state
// slot is logged first, so that stbl_rollback can drop the later positions of the batch.

void undo_save(stbl_model *m, float *dst, size_t n, int j) {
    if (m->batch_n <= 1) return;
    if (m->undo_used + n > m->undo_cap) throw std::runtime_error("undo log full");
    float *saved = m->undo_mem + m->undo_used;
    CK(cudaMemcpyAsync(saved, dst, n * 4, cudaMemcpyDeviceToDevice, m->st));
    m->undo.push_back({dst, saved, n, j});
    m->undo_used += n;
}

// y[n][rows] = W x[n][k]; FP8 weights quantize the inputs to FP8 per 32 first (into m->xq).
void gemv_n(stbl_model *m, const Linear &l, float *y, const float *x, int n, bool round_out, bool xq_ready = false) {
    if (l.type == DT_F8_E4M3) {
        if (!xq_ready) {
            stbl_act_quant_fp8_to(m->xq, x, n * l.k, m->st);
        }
        stbl_gemv_fp8_n(y, l.w, l.s, m->xq, l.rows, l.k, round_out, n, m->st);
    } else if (l.type == DT_BF16) {
        stbl_gemv_bf16_n(y, l.w, x, (size_t)l.k, l.rows, l.k, round_out, 0, n, m->st);
    } else {
        stbl_gemv_f32_n(y, (const float *)l.w, x, l.rows, l.k, round_out, n, m->st);
    }
}

// Stable top-k of s + bias (ties to the lower index), as the router and the guesses sort.
std::vector<int> top_k(const float *s, const std::vector<float> &bias, int n, int k) {
    std::vector<int> o(n);
    std::iota(o.begin(), o.end(), 0);
    std::partial_sort(o.begin(), o.begin() + k, o.end(), [&](int a, int b) {
        const float va = s[a] + bias[a], vb = s[b] + bias[b];
        return va > vb || (va == vb && a < b);
    });
    o.resize(k);
    return o;
}

// ---- MoE ------------------------------------------------------------------------------------------

// Queues the learned predictor's correction U V x/rms(x) for target layer t into p.d (pr_xs must hold
// x/rms(x)), on m->st with the router products, so no extra sync is needed.
void learned_queue(stbl_model *m, const Predictor &p, int t, int n) {
    const Cfg &c = m->c;
    stbl_gemv_f32_n(m->pr_h, p.V + (size_t)t * p.rank * c.dim, m->pr_xs, p.rank, c.dim, 0, n, m->st);
    stbl_gemv_f32_n(p.d, p.U + (size_t)t * c.experts * p.rank, m->pr_h, c.experts, p.rank, 0, n, m->st);
}

// Turns the stale-router scores s [n][E] of target layer t into the learned predictor's ranking scores,
// bias included (rank them with a zero bias); call after the stream has passed learned_queue.
void learned_scores(stbl_model *m, const Predictor &p, int t, int n, std::vector<float> &s) {
    const int E = m->c.experts;
    const std::vector<float> d = to_host(m, p.d, n * E);
    const std::vector<float> &bias = m->L[t].bias_h;
    for (int j = 0; j < n; j++)
        for (int e = 0; e < E; e++)
            s[(size_t)j * E + e] = p.alpha[t] * (s[(size_t)j * E + e] + bias[e]) + d[(size_t)j * E + e];
}

// Uncached experts whose probability of being routed by any of the n positions reaches T, most likely first:
// p_j(e) = min(1, topk * softmax(z_j)(e)) with the softmax over all experts (so p follows each position's rank among all of
// them; over the uncached ones only, a position whose top-k are all cached would give its next ones p = 1),
// p(e) = 1 - prod_j (1 - p_j(e)), z the learned scores (bias in).
std::vector<int> likely(const stbl_model *m, int t, const std::vector<float> &z, int n, int E, int topk, float T) {
    std::vector<char> cold(E);
    for (int e = 0; e < E; e++) cold[e] = !resident(m, (uint64_t)t << 32 | (uint32_t)e);
    std::vector<double> miss(E, 1.0);
    for (int j = 0; j < n; j++) {
        const float *r = z.data() + (size_t)j * E;
        float mx = -INFINITY;
        for (int e = 0; e < E; e++) mx = std::max(mx, r[e]);
        double sum = 0;
        for (int e = 0; e < E; e++) sum += exp((double)r[e] - mx);
        for (int e = 0; e < E; e++)
            if (cold[e]) miss[e] *= 1.0 - std::min(1.0, topk * exp((double)r[e] - mx) / sum);
    }
    std::vector<int> out;
    for (int e = 0; e < E; e++)
        if (cold[e] && 1.0 - miss[e] >= T) out.push_back(e);
    std::sort(out.begin(), out.end(), [&](int a, int b) { return miss[a] < miss[b]; });
    return out;
}

// Each position's top k by s (+ bias), merged by rank: every position's best, then every second best, ...
std::vector<int> interleave_topk(const std::vector<float> &s, const std::vector<float> &bias, int n, int E, int k) {
    std::vector<std::vector<int>> g(n);
    for (int j = 0; j < n; j++) g[j] = top_k(s.data() + (size_t)j * E, bias, E, k);
    std::vector<int> out;
    for (int r = 0; r < k; r++)
        for (int j = 0; j < n; j++)
            if (std::find(out.begin(), out.end(), g[j][r]) == out.end()) out.push_back(g[j][r]);
    return out;
}

// STBL_PF_PROB: the experts of layer t not cached (or only being prefetched) among some position's top kRankMax of s
// (+ bias), with their best rank.
constexpr int kRankMax = 16;
std::vector<std::pair<int, int>> best_ranks(const stbl_model *m, int t, const std::vector<float> &s, int n) {
    const int E = m->c.experts;
    std::vector<int> best(E, kRankMax);
    for (int j = 0; j < n; j++) {
        const std::vector<int> o = top_k(s.data() + (size_t)j * E, m->L[t].bias_h, E, kRankMax);
        for (int r = 0; r < kRankMax; r++) best[o[r]] = std::min(best[o[r]], r);
    }
    std::vector<std::pair<int, int>> out;
    for (int e = 0; e < E; e++) {
        const uint64_t key = (uint64_t)t << 32 | (uint32_t)e;
        if (best[e] < kRankMax && (!resident(m, key) || m->pf_jobs.count(key))) out.push_back({e, best[e]});
    }
    return out;
}

// The online hit rate of a guess of source src (0: next layer, 1: layer after next) at best rank r with n positions.
float hit_rate(const stbl_model *m, int src, int r, int n) {
    const uint32_t *h = m->hr[src][r][std::min(n, 4) - 1];
    return h[1] >= 32 ? (float)h[0] / (float)h[1] : 1.f / (1 + r);
}

// STBL_PF_PROB / STBL_PF2_PROB: the guesses for layer t whose hit rate reaches T, most likely first (kept for the counts).
std::vector<int> prob_guess(stbl_model *m, int src, int t, const std::vector<float> &s, int n, float T) {
    m->hr_cand[src][t] = best_ranks(m, t, s, n);
    m->hr_n[src][t] = n;
    std::vector<std::pair<float, int>> g;
    for (auto [e, r] : m->hr_cand[src][t]) {
        const float p = hit_rate(m, src, r, n);
        if (p >= T) g.push_back({-p, e});
    }
    std::sort(g.begin(), g.end());
    std::vector<int> out;
    for (auto &x : g) out.push_back(x.second);
    return out;
}

// STBL_ORACLE: the experts layer t routes in this forward (distinct, by position then rank), from the dump.
std::vector<int> oracle_set(const stbl_model *m, int t, int n) {
    const size_t K = m->c.topk, at = m->or_base + (size_t)t * n * K;
    std::vector<int> s;
    for (size_t i = at; i < at + n * K && i < m->oracle.size(); i++)
        if (std::find(s.begin(), s.end(), m->oracle[i]) == s.end()) s.push_back(m->oracle[i]);
    return s;
}

// STBL_LENS: layer il + 1's router input from res, the stream after layer il's attention, into lens_xn.
void lens_input(stbl_model *m, int il, const float *res, int n) {
    const Cfg &c = m->c;
    const Layer &t = m->L[il + 1];
    if (!stbl_lens_pre(m->lens_pre, res, t.hc_fn[0], t.hc_scale[0], t.hc_base[0], c.hc, c.dim, c.eps, c.hc_eps, n, m->st))
        stbl_hc_mixes_n(m->lens_pre, m->lens_post, m->lens_comb, res, t.hc_fn[0], t.hc_scale[0], t.hc_base[0], c.hc, c.dim,
                        c.sinkhorn, c.eps, c.hc_eps, n, m->st);
    if (!stbl_hc_pre_norm(m->lens_xn, nullptr, m->lens_t0, res, m->lens_pre, t.norm[1], c.hc, c.dim, c.eps, n, m->st)) {
        stbl_hc_pre_n(m->lens_t0, res, m->lens_pre, c.hc, c.dim, n, m->st);
        stbl_rms_norm(m->lens_xn, m->lens_t0, t.norm[1], n, c.dim, c.eps, m->st);
    }
}

// STBL_HC_RIDE: the pending hc blocks on their own when the GEMV meant to carry them did not
void ride_flush(stbl_model *m, int n) {
    if (!m->ride_on) return;
    m->ride_on = false;
    if (!stbl_hc_ride_alone(&m->ride, n, m->st)) throw std::runtime_error("STBL_HC_RIDE: hc shape not covered");
}
// STBL_HC_RIDE: whether this layer half's hc blocks ride (then pending in m->ride)
bool ride_set(stbl_model *m, int n, float *pre, const float *x, const float *fn, const float *scale, const float *base) {
    const Cfg &c = m->c;
    if (!(m->hc_ride >> (n - 1) & 1) || !stbl_hc_ride_ok(c.hc, c.dim, x, fn, n)) return false;
    m->ride = {pre, m->post, m->comb, scale, base, x, fn, c.hc, c.dim, c.sinkhorn, c.eps, c.hc_eps};
    m->ride_on = true;
    return true;
}

// The front half of the MoE: the routers, their scores to the host behind route_ev[il & 1], the shared expert.
// res (STBL_LENS): the stream after layer il's attention, for the next layer's router.
void moe_front(stbl_model *m, int il, const float *x, int n, const float *res = nullptr) {
    const Cfg &c = m->c;
    Layer &l = m->L[il];
    const int E = c.experts;
    mark(m, T_ROUTER);
    const bool ahead = m->ahead > 0 && il + 1 < c.layers, ahead2 = (m->prefetch2 > 0 || m->guess_log) && il + 2 < c.layers;
    const bool learned1 = ahead && m->pr[1].rank > 0, learned2 = ahead2 && m->pr[2].rank > 0;
    const bool lens = ahead && res && m->lens;
    const bool a1 = ahead && !lens;  // router2 with the others (STBL_LENS: after route_ev, on the lens)
    if (!res) m->lens_now[il & 1] = false;  // stbl_block_test (block_front sets it, outside its graph)
    // STBL_FUSE bit 2: router, router2, router3 are consecutive [kMaxPos][E] blocks (as in route_h): the routers' scores
    // in one sqrt_softplus and one copy to the host over the span from router to the last one's n rows (the rows past n
    // of the blocks before are scratch nobody reads)
    const int nr = 1 + a1 + ahead2;
    const bool rjoin = (m->fuse & 2) && !learned1 && !learned2 && (nr == 1 || a1) &&
                       m->router2 == m->router + (size_t)kMaxPos * E && m->router3 == m->router2 + (size_t)kMaxPos * E;
    const size_t rspan = (size_t)(nr - 1) * kMaxPos * E + (size_t)n * E;
    bool rm = false;  // STBL_GEMV_MERGE bit 1: the routers in one launch
    if ((m->gmerge & 1) && nr > 1) {
        float *ry[3];
        const void *rw[3];
        const int rr[3] = {E, E, E}, r0[3] = {0, 0, 0};
        int nm = 0;
        ry[nm] = m->router, rw[nm++] = l.gate16;
        if (a1) ry[nm] = m->router2, rw[nm++] = m->L[il + 1].gate16;
        if (ahead2) ry[nm] = m->router3, rw[nm++] = m->L[il + 2].gate16;
        rm = std::all_of(rw, rw + nm, [](const void *p) { return p != nullptr; }) &&
             stbl_gemv_multi(0, nm, ry, rw, nullptr, rr, r0, x, (size_t)c.dim, c.dim, n, m->st);
    }
    if (!rm) router_gemv(l, m->router, x, E, c.dim, n, m->st);
    if (!rjoin) stbl_sqrt_softplus(m->router, n * E, m->st);
    if (a1) {
        if (!rm) router_gemv(m->L[il + 1], m->router2, x, E, c.dim, n, m->st);
        if (!rjoin) stbl_sqrt_softplus(m->router2, n * E, m->st);
    }
    if (ahead2) {
        if (!rm) router_gemv(m->L[il + 2], m->router3, x, E, c.dim, n, m->st);
        if (!rjoin) stbl_sqrt_softplus(m->router3, n * E, m->st);
    }
    // with rjoin the scores go straight into route_h (pinned, device-accessible): no copy node (its ~7 us seam on each side)
    if (rjoin) stbl_sqrt_softplus_to(m->route_h, m->router, (int)rspan, m->st);
    if (learned1 || learned2) stbl_rms_norm(m->pr_xs, x, m->pr_one, n, c.dim, 1e-6f, m->st);
    if (learned1) learned_queue(m, m->pr[1], il + 1, n);
    if (learned2) learned_queue(m, m->pr[2], il + 2, n);
    // the router scores come back behind route_ev; the shared expert queued after it runs while the host routes
    float *rh = m->route_h;
    const size_t RS = (size_t)kMaxPos * E;
    if (!rjoin) {
        CK(cudaMemcpyAsync(rh, m->router, (size_t)n * E * 4, cudaMemcpyDeviceToHost, m->st));
        if (a1) CK(cudaMemcpyAsync(rh + RS, m->router2, (size_t)n * E * 4, cudaMemcpyDeviceToHost, m->st));
        if (ahead2) CK(cudaMemcpyAsync(rh + 2 * RS, m->router3, (size_t)n * E * 4, cudaMemcpyDeviceToHost, m->st));
    }
    CK(m->capturing ? cudaEventRecordWithFlags(m->route_ev[il & 1], m->st, cudaEventRecordExternal)
                    : cudaEventRecord(m->route_ev[il & 1], m->st));
    if (lens) {
        lens_input(m, il, res, n);
        router_gemv(m->L[il + 1], m->router2, m->lens_xn, E, c.dim, n, m->st);
        stbl_sqrt_softplus_to(m->lens_h[il & 1], m->router2, n * E, m->st);
        CK(m->capturing ? cudaEventRecordWithFlags(m->route2_ev[il & 1], m->st, cudaEventRecordExternal)
                        : cudaEventRecord(m->route2_ev[il & 1], m->st));
    }
    mark(m, T_SHARED);
    // STBL_GEMV_MERGE bit 2: w1 and w3 in one launch (x quantized first, as gemv_n would)
    const bool sm = (m->gmerge & 2) && l.sh_w1.type == DT_F8_E4M3 && l.sh_w3.type == DT_F8_E4M3 && l.sh_w1.k == l.sh_w3.k;
    const float *sxq = moe_xq_early(m, l) ? m->moe_xq : nullptr;  // STBL_FUSE bit 2: x's quantization is in moe_xq
    if (!sxq && sm) {
        stbl_act_quant_fp8_to(m->xq, x, n * l.sh_w1.k, m->st);
        sxq = m->xq;
    }
    if (sxq) {
        float *sy[2] = {m->moe_g, m->moe_u};
        const void *sw[2] = {l.sh_w1.w, l.sh_w3.w}, *ss[2] = {l.sh_w1.s, l.sh_w3.s};
        const int sr[2] = {l.sh_w1.rows, l.sh_w3.rows}, s1[2] = {1, 1};
        if (sm && m->ride_on && stbl_gemv_multi_hc(&m->ride, 2, sy, sw, ss, sr, s1, sxq, l.sh_w1.k, n, m->st)) {
            m->ride_on = false;
        } else if (!sm || !stbl_gemv_multi(1, 2, sy, sw, ss, sr, s1, sxq, 0, l.sh_w1.k, n, m->st)) {
            stbl_gemv_fp8_n(m->moe_g, l.sh_w1.w, l.sh_w1.s, sxq, l.sh_w1.rows, l.sh_w1.k, 1, n, m->st);
            stbl_gemv_fp8_n(m->moe_u, l.sh_w3.w, l.sh_w3.s, sxq, l.sh_w3.rows, l.sh_w3.k, 1, n, m->st);
        }
    } else {
        gemv_n(m, l.sh_w1, m->moe_g, x, n, true);
        gemv_n(m, l.sh_w3, m->moe_u, x, n, true, l.sh_w1.type == DT_F8_E4M3);
    }
    ride_flush(m, n);
    const float one = 1.f;
    if ((m->fuse & 2) && l.sh_w2.type == DT_F8_E4M3 &&
        stbl_swiglu_q_batch(nullptr, m->xq, m->moe_g, m->moe_u, &one, 1, c.swiglu_limit, n * c.inter, m->st))
        gemv_n(m, l.sh_w2, m->moe_out, m->moe_mid, n, true, true);
    else {
        stbl_swiglu(m->moe_mid, m->moe_g, m->moe_u, 1.f, c.swiglu_limit, n * c.inter, m->st);
        gemv_n(m, l.sh_w2, m->moe_out, m->moe_mid, n, true);
    }
}

// STBL_SPEC (defined after engram()).
void spec_guess(stbl_model *m, int il, int n, const std::vector<float> &sc, const std::vector<std::vector<int>> &order,
                const std::vector<int> &routed_all, const std::vector<char> &missing);
void spec_after(stbl_model *m, int il, int n, const float *out);
void spec_record(stbl_model *m, int il, int n, const std::vector<float> &sc, const std::vector<std::vector<int>> &order);
void spec_launch(stbl_model *m, int il, int n, const std::vector<std::vector<int>> &order,
                 const std::vector<int> &routed_all, const std::vector<char> &missing);
std::vector<int> spec_rank(const stbl_model *m, int t, int n);

// The back half: routing on the host, the routed experts (reading the missing ones), the sum into out.
// STBL_WAVE: in layer il's stall once the guess is in. The positions before the first one with a missing expert have their
// exact stream, so (checked in moe(il + 1): wave_eq) their exact layer il + 1 FFN input; layer il + 1's cached experts the
// guess routes them to are computed now on sp_st into wave_eo, each column as moe() would (input row, routing weight). Their
// cache slots stay pinned (take_slot skips them) until moe(il + 1) has waited for wave_ev.
void wave_unpin(stbl_model *m) {
    std::lock_guard<std::mutex> lk(m->pf_mu);
    m->wave_pin.clear();
}

void wave_launch(stbl_model *m, int il, int n, const std::vector<std::vector<int>> &order, const std::vector<int> &routed_all,
                 const std::vector<char> &missing) {
    const Cfg &c = m->c;
    const int E = c.experts, K = c.topk, t = il + 1;
    Layer &l = m->L[t];
    if (m->wave_layer >= 0) CK(cudaEventSynchronize(m->wave_ev));
    m->wave_layer = -1, m->wave_cols.clear();
    wave_unpin(m);
    int P = 0;
    for (; P < n; P++) {
        bool blk = false;
        for (int e : order[P]) blk = blk || missing[std::find(routed_all.begin(), routed_all.end(), e) - routed_all.begin()];
        if (blk) break;
    }
    if (!P) {
        m->wave_st[4]++;
        return;
    }
    std::vector<int> es;
    std::vector<std::vector<std::pair<int, float>>> by(E);
    std::vector<const uint8_t *> ptr(E, nullptr);
    {
        std::lock_guard<std::mutex> lk(m->pf_mu);
        for (int j = 0; j < P; j++) {
            const float *s = m->sp_rh + (size_t)j * E;
            const std::vector<int> o = top_k(s, l.bias_h, E, K);
            float sum = 0.f;
            for (int e : o) sum += s[e];
            for (int e : o) {
                const uint64_t key = (uint64_t)t << 32 | (uint32_t)e;
                auto it = m->ec.where.find(key);
                if (it == m->ec.where.end()) continue;
                if (auto jb = m->pf_jobs.find(key); jb != m->pf_jobs.end() && jb->second->state.load() < 2) continue;
                float wt = s[e];
                wt /= sum + 1e-20f;
                wt *= c.route_scale;
                if (by[e].empty()) {
                    es.push_back(e), m->wave_pin.push_back(key);
                    ptr[e] = m->ec.mem + (uint64_t)it->second.first * m->ec.slot_bytes;
                }
                by[e].emplace_back(j, wt);
            }
        }
    }
    if (es.empty()) return;
    const uint64_t up = l.exp_bytes[0], down = l.exp_bytes[0] + l.exp_bytes[1];
    const bool fq = (m->fuse & 2) && c.inter % 32 == 0;
    cudaStream_t main = m->st;
    m->st = m->sp_st;
    CK(cudaMemcpyAsync(m->wave_x, m->sp_xn, (size_t)P * c.dim * 4, cudaMemcpyDeviceToDevice, m->st));
    stbl_act_quant_fp8_to(m->wave_xq, m->sp_xn, P * c.dim, m->st);
    int q = 0;
    for (size_t u0 = 0; u0 < es.size(); u0 += kMxBatch / 2) {
        const int ne = (int)std::min<size_t>(kMxBatch / 2, es.size() - u0), q0 = q;
        std::vector<const void *> w(2 * ne), wd(ne);
        std::vector<int> nc(2 * ne);
        std::vector<const float *> x(2 * ne * 8), xd(ne * 8);
        std::vector<float *> y(2 * ne * 8), yd(ne * 8);
        std::vector<float> ws;
        for (int g = 0; g < ne; g++) {
            const int e = es[u0 + g];
            w[g] = ptr[e], w[ne + g] = ptr[e] + up, wd[g] = ptr[e] + down;
            int col = 0;
            for (auto [j, wt] : by[e]) {
                ws.push_back(wt);
                x[g * 8 + col] = x[(ne + g) * 8 + col] = m->wave_xq + (size_t)j * c.dim;
                y[g * 8 + col] = m->wave_g + (size_t)q * c.inter, y[(ne + g) * 8 + col] = m->wave_u + (size_t)q * c.inter;
                xd[g * 8 + col] = m->wave_mid + (size_t)q * c.inter, yd[g * 8 + col] = m->wave_eo + (size_t)q * c.dim;
                m->wave_cols.emplace_back(j, e, wt);
                col++, q++;
            }
            nc[g] = nc[ne + g] = col;
        }
        expert_gemv(m, w, nc.data(), x.data(), y.data(), 2 * ne, c.inter, c.dim);
        for (int a = q0; a < q; a += kMxBatch) {
            const int cnt = std::min<int>(kMxBatch, q - a);
            float *mid = m->wave_mid + (size_t)a * c.inter;
            const float *g = m->wave_g + (size_t)a * c.inter, *u = m->wave_u + (size_t)a * c.inter;
            if (fq) stbl_swiglu_q_batch(nullptr, mid, g, u, ws.data() + (a - q0), cnt, c.swiglu_limit, c.inter, m->st);
            else stbl_swiglu_batch(mid, g, u, ws.data() + (a - q0), cnt, c.swiglu_limit, c.inter, m->st);
        }
        if (!fq) stbl_act_quant_fp8(m->wave_mid + (size_t)q0 * c.inter, (q - q0) * c.inter, m->st);
        expert_gemv(m, wd, nc.data(), xd.data(), yd.data(), ne, c.dim, c.inter);
    }
    CK(cudaEventRecord(m->wave_ev, m->st));
    m->st = main;
    m->wave_layer = t, m->wave_rows = P;
    m->wave_st[0]++, m->wave_st[1] += q, m->wave_st[7] += es.size();
}

void moe(stbl_model *m, int il, const float *x, float *out, int n) {
    const Cfg &c = m->c;
    Layer &l = m->L[il];
    const int E = c.experts, K = c.topk;
    const bool ahead = m->ahead > 0 && il + 1 < c.layers, ahead2 = (m->prefetch2 > 0 || m->guess_log) && il + 2 < c.layers;
    const bool learned1 = ahead && m->pr[1].rank > 0, learned2 = ahead2 && m->pr[2].rank > 0;
    float *rh = m->route_h;
    const size_t RS = (size_t)kMaxPos * E;
    CK(cudaEventSynchronize(m->route_ev[il & 1]));
    m->ds_tick++;  // STBL_DIRECT_SLOT: the kernels of the calls before have run
    if (m->etrace) fprintf(stderr, "early: routed %d\n", il);
    const bool wv = m->wave_layer == il;  // STBL_WAVE: compare the stall's rows with this layer's input while the host routes
    if (wv) {
        stbl_rows_eq(m->wave_eq, m->wave_x, x, m->wave_rows, c.dim, m->sp_st);
        CK(cudaEventRecord(m->wave_ev, m->sp_st));
    } else if (m->wave_layer >= 0) {
        CK(cudaEventSynchronize(m->wave_ev));
        m->wave_layer = -1;
        wave_unpin(m);
    }
    if (m->nur_n) {  // the experts the layers before routed are no longer read (STBL_NURSERY)
        m->nur_tick++;
        m->nur_free.insert(m->nur_free.end(), m->nur_hold.begin(), m->nur_hold.end());
        m->nur_hold.clear();
        nur_service(m, nullptr);
        std::lock_guard<std::mutex> lk(m->pf_mu);
        m->nur_free.insert(m->nur_free.end(), m->nur_freed.begin(), m->nur_freed.end());
        m->nur_freed.clear();
    }
    const std::vector<float> sc(rh, rh + (size_t)n * E);
    trace_ev(m, 'R', il, n);
    std::vector<float> s3 = ahead2 ? std::vector<float>(rh + 2 * RS, rh + 2 * RS + (size_t)n * E) : std::vector<float>();
    const std::vector<float> zero(E, 0.f);
    if (learned2) learned_scores(m, m->pr[2], il + 2, n, s3);
    std::vector<std::vector<int>> order(n);
    std::vector<float> sum(n, 0.f);
    std::vector<int> routed_all;  // distinct experts of all positions, by position then rank
    for (int j = 0; j < n; j++) {
        order[j] = top_k(sc.data() + (size_t)j * E, l.bias_h, E, K);
        for (int i = 0; i < K; i++) sum[j] += sc[(size_t)j * E + order[j][i]];
        for (int e : order[j])
            if (std::find(routed_all.begin(), routed_all.end(), e) == routed_all.end()) routed_all.push_back(e);
    }
    m->last_route = order[n - 1];
    if (m->spec) spec_record(m, il, n, sc, order);
    if (m->cost_ready && n > 1) {  // STBL_COSTLOG: uncached experts each position adds
        std::vector<int> seen;
        for (int j = 0; j < n; j++)
            for (int e : order[j]) {
                if (std::find(seen.begin(), seen.end(), e) != seen.end()) continue;
                seen.push_back(e);
                if (!resident(m, (uint64_t)il << 32 | (uint32_t)e)) m->cost_act[j]++;
            }
    }
    auto routed = [&](int e) { return std::find(routed_all.begin(), routed_all.end(), e) != routed_all.end(); };
    if (m->dsguess > 0 && n > 1 && (int)m->dsg_pred.size() > il && !m->dsg_pred[il].empty()) {
        std::vector<int> g;
        for (int j = 0; j < std::min<int>(n, (int)m->dsg_pred[il].size()); j++)
            for (int e : m->dsg_pred[il][j])
                if (std::find(g.begin(), g.end(), e) == g.end()) g.push_back(e);
        const bool stale = m->pred_layer == il;
        uint64_t *d = &m->dsg[(size_t)il * 6];
        d[0] += g.size(), d[2] += routed_all.size();
        for (int e : g) d[1] += routed(e);
        if (stale) {
            d[3] += m->pred.size();
            for (int e : m->pred) d[4] += routed(e);
        }
        for (int e : routed_all)
            d[5] += std::find(g.begin(), g.end(), e) != g.end() ||
                    (stale && std::find(m->pred.begin(), m->pred.end(), e) != m->pred.end());
        m->dsg_pred[il].clear();
    }
    if (m->pred_layer == il && n == 1) {
        for (size_t i = 0; i < m->pred.size(); i++)
            if (m->pred_cold[i]) m->la[0]++, m->la[1] += routed(m->pred[i]);
        for (int i = 0; i < K; i++)
            if (!resident(m, (uint64_t)il << 32 | (uint32_t)order[0][i]))
                m->la[2]++, m->la[3] += std::find(m->pred.begin(), m->pred.end(), order[0][i]) != m->pred.end();
    }
    for (int src = 0; src < 2; src++) {  // STBL_PF_PROB / STBL_PF2_PROB: this layer's guesses' hits
        if ((int)m->hr_cand[src].size() <= il) continue;
        const int nb = std::min(m->hr_n[src][il], 4) - 1;
        for (auto [e, r] : m->hr_cand[src][il]) {
            m->hr[src][r][nb][0] += routed(e);
            m->hr[src][r][nb][1]++;
        }
        m->hr_cand[src][il].clear();
    }
    // STBL_LENS: the guess is made when first needed (its scores come behind route2_ev)
    bool pred_due = ahead && m->lens_now[il & 1];
    const float *s2h = pred_due ? m->lens_h[il & 1] : rh + RS;
    auto make_pred = [&] {  // the guesses of every position, interleaved by rank
        if (pred_due) CK(cudaEventSynchronize(m->route2_ev[il & 1]));
        pred_due = false;
        std::vector<float> s2(s2h, s2h + (size_t)n * E);
        if (learned1) learned_scores(m, m->pr[1], il + 1, n, s2);
        m->pred = learned1 && m->pf_thresh > 0 ? likely(m, il + 1, s2, n, E, K, m->pf_thresh)
                  : m->pf_prob > 0             ? prob_guess(m, 0, il + 1, s2, n, m->pf_prob)
                                               : interleave_topk(s2, learned1 ? zero : m->L[il + 1].bias_h, n, E, std::min(m->ahead, E));
        if (!m->oracle.empty()) m->pred = oracle_set(m, il + 1, n);
        m->pred_cold.assign(m->pred.size(), 0);
        for (size_t i = 0; i < m->pred.size(); i++)
            m->pred_cold[i] = !resident(m, (uint64_t)(il + 1) << 32 | (uint32_t)m->pred[i]);
        m->pred_layer = il + 1;
    };
    if (ahead && !pred_due) make_pred();
    if (m->guess_log) {  // STBL_GUESS_LOG
        if (pred_due) make_pred();
        const int hdr[3] = {il, n, m->pos};
        fwrite(hdr, 4, 3, m->guess_log);
        for (int j = 0; j < n; j++) fwrite(order[j].data(), 4, K, m->guess_log);
        std::vector<uint8_t> cold(2 * E, 0);
        for (int d = 1; d <= 2; d++)
            for (int e = 0; e < E && il + d < c.layers; e++)
                cold[(d - 1) * E + e] = !resident(m, (uint64_t)(il + d) << 32 | (uint32_t)e);
        fwrite(cold.data(), 1, cold.size(), m->guess_log);
        const std::vector<float> z((size_t)n * E, 0.f);
        fwrite(ahead ? s2h : z.data(), 4, (size_t)n * E, m->guess_log);
        fwrite(ahead2 ? rh + 2 * RS : z.data(), 4, (size_t)n * E, m->guess_log);
    }
    if (m->dump_routes)
        for (int j = 0; j < n; j++) fwrite(order[j].data(), 4, K, m->dump_routes);
    if (m->dump_moe) {
        const int hdr[3] = {il, n, m->pos};
        fwrite(hdr, 4, 3, m->dump_moe);
        for (int j = 0; j < n; j++) fwrite(order[j].data(), 4, K, m->dump_moe);
        const std::vector<float> xh = to_host(m, x, n * c.dim);
        std::vector<uint16_t> xb(xh.size());
        for (size_t i = 0; i < xh.size(); i++) {
            uint32_t u;
            memcpy(&u, &xh[i], 4);
            xb[i] = (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
        }
        fwrite(xb.data(), 2, xb.size(), m->dump_moe);
    }
    if (m->spec_pf > 0)
        for (auto &kv : m->pf_jobs) {
            PfJob &jb = *kv.second;
            if (jb.layer != il || !jb.spec) continue;
            jb.spec = false;
            const int st = jb.state.load();
            m->sp_use[routed(jb.e) ? (st == 2 ? 0 : 1) : (st == 0 ? 3 : 2)]++;
        }
    int pa_ahead = 0;  // STBL_PF_ADAPT: white pieces in flight at this routing
    std::vector<std::pair<int, int>> pa_ahead_bk;  // STBL_PA_CAL fit 3: per guess, its bucket and white pieces in flight
    if (m->prefetch > 0) {  // this layer's unrouted guesses: cancel the ones not started; forget landed older ones
        std::unique_lock<std::mutex> plk(m->pf_mu, std::defer_lock);
        if (m->pf_abandon) {
            plk.lock();
            m->free_slots.insert(m->free_slots.end(), m->pf_free.begin(), m->pf_free.end());
            m->pf_free.clear();
        }
        if (m->pf_adapt)  // STBL_PF_ADAPT: this layer's guesses, each counted once, at its routing
            for (auto &kv : m->pf_jobs) {
                PfJob &jb = *kv.second;
                if (jb.layer != il || jb.seen || jb.bg || jb.bk < 0) continue;
                jb.seen = true;
                const int st = jb.state.load(), fly = m->pf_abandon ? jb.inflight : 0, go = jb.done.load() + fly;  // pieces started
                const bool r = routed(jb.e), w = !r && (st == 1 || st == 2);
                uint64_t *k = m->pa_cnt[jb.bk];
                if (r && st <= 2) k[st == 2 ? 1 : st == 1 ? 2 : 3]++;
                else if (w) k[4]++;
                const int use = r && st <= 2 ? go : 0, white = w ? go : 0, ahead = w && st == 1 ? fly : 0;
                k[5] += use, k[6] += white, k[7] += ahead;
                pa_ahead += ahead;
                const int ufly = r && st == 1 ? fly : 0;  // useful pieces still in flight
                m->pa_fly[jb.bk] += ufly;
                pa_note(m, jb.bk, 1, use - (m->pa_cal & 8 ? ufly : m->pa_cal & 4 ? 0.5 * ufly : 0), white,
                        (m->pa_cal & 3) == 3 ? 0 : ahead, 0);
                if ((m->pa_cal & 3) == 3 && ahead) pa_ahead_bk.emplace_back(jb.bk, ahead);
            }
        if (pa_ahead > 3)  // STBL_PA_CAL fit 3: the white pieces in flight above 3, shared out over the guesses
            for (auto [bk, a] : pa_ahead_bk) m->pa_dec[bk][3] += a * (pa_ahead - 3.0) / pa_ahead;
        // STBL_PF_REFINE: the next layer's prefetches issued a layer earlier (STBL_PREFETCH2) that its guess made now
        // leaves out are dropped like a routed layer's unrouted ones
        std::vector<int> keep;
        if (pred_due && m->pf_refine) make_pred();
        const bool refine = m->pf_refine && ahead && m->pred_layer == il + 1;
        if (refine) {
            const bool all = (m->pr[1].rank > 0 && m->pf_thresh > 0) || m->pf_prob > 0 || !m->oracle.empty() || (n > 1 && m->pf_verify <= 0);
            const int cap1 = all ? (int)m->pred.size() : n == 1 ? m->prefetch : m->pf_verify;
            keep.assign(m->pred.begin(), m->pred.begin() + std::min<int>(cap1, (int)m->pred.size()));
        }
        auto drop = [&](const PfJob &jb) {
            if (jb.layer == il) return !routed(jb.e);
            return refine && jb.layer == il + 1 && std::find(keep.begin(), keep.end(), jb.e) == keep.end();
        };
        for (auto it = m->pf_jobs.begin(); it != m->pf_jobs.end();) {
            PfJob &jb = *it->second;
            int state = 0;
            if (m->pf_abandon && drop(jb) && (state = 1, jb.state.compare_exchange_strong(state, 6))) {
                // partly read: its other pieces are skipped; the slot is freed once the pieces being read have landed
                job_unmap(m, it->first, jb, jb.inflight == 0);
                m->pf_abandoned++;
                m->pf_refined += jb.layer != il;
                trace_ev(m, 'K', jb.layer, jb.e);
                it = m->pf_jobs.erase(it);
                continue;
            }
            state = 0;
            if (drop(jb) && jb.state.compare_exchange_strong(state, 3)) {
                job_unmap(m, it->first, jb, true);
                m->pf[3]++;
                m->pf_refined += jb.layer != il;
                it = m->pf_jobs.erase(it);
            } else if (jb.nur && jb.layer == il && !routed(jb.e) && state == 2) {  // landed unused: dropped, never copied
                m->nur_stat[4]++;
                trace_ev(m, 'd', jb.layer, jb.e);
                job_unmap(m, it->first, jb, true);
                it = m->pf_jobs.erase(it);
            } else if (m->pf_demote && !jb.nur && jb.layer == il && !routed(jb.e) && (state == 1 || state == 2)) {
                m->ec.lru.splice(m->ec.lru.end(), m->ec.lru, m->ec.where.find(it->first)->second.second);
                ++it;
            } else if (jb.layer < il && jb.state.load() == 2) {
                it = m->pf_jobs.erase(it);
            } else {
                ++it;
            }
        }
    }
    // the GPU has passed route_ev (the shared expert after it reads no slot), so evicted slots are no longer
    // read by earlier kernels.
    // Cached experts of this layer are touched first so that a miss cannot evict one of them.
    for (int e : routed_all) {
        auto it = m->ec.where.find((uint64_t)il << 32 | (uint32_t)e);
        if (it != m->ec.where.end()) {
            m->ec.lru.splice(m->ec.lru.begin(), m->ec.lru, it->second.second);
            if (m->dslot) m->ds_use[it->second.first] = m->ds_tick;
        } else if (auto nt = m->nur_where.find((uint64_t)il << 32 | (uint32_t)e); nt != m->nur_where.end()) m->nur[nt->second].tick = m->nur_tick;
    }
    if (m->ev_long > 0 && !m->ev_long_on && m->pos - m->ev_long_from >= m->ev_long) ev_long_set(m, true);
    if (m->ev_tail > 0) {  // decayed use counts, each use weighted exp((clock - ev_pos0) / ev_half)
        if ((ev_clock(m) - m->ev_pos0) / m->ev_half > 600) {
            const double f = exp(-(ev_clock(m) - m->ev_pos0) / m->ev_half);
            for (double &v : m->ev_freq) v *= f;
            m->ev_pos0 = ev_clock(m);
        }
        for (int e : routed_all) m->ev_freq[(size_t)il * E + e] += exp((ev_clock(m) - m->ev_pos0) / m->ev_half);
        if (m->ev_soft > 0 && m->ev_soft_k > K) {  // STBL_HEAT_SOFT
            std::vector<std::pair<int, double>> soft;
            for (int j = 0; j < n; j++) {
                const std::vector<int> o = top_k(sc.data() + (size_t)j * E, l.bias_h, E, m->ev_soft_k);
                double v = 1;
                for (int i = K; i < m->ev_soft_k; i++) {
                    v *= m->ev_soft;
                    if (routed(o[i])) continue;
                    auto it = std::find_if(soft.begin(), soft.end(), [&](const std::pair<int, double> &q) { return q.first == o[i]; });
                    if (it == soft.end()) soft.emplace_back(o[i], v);
                    else it->second = std::max(it->second, v);
                }
            }
            const double w = exp((ev_clock(m) - m->ev_pos0) / m->ev_half);
            for (auto [e, v] : soft) m->ev_freq[(size_t)il * E + e] += v * w;
        }
    }
    std::vector<Piece> ps;
    const int U = (int)routed_all.size();
    std::vector<const uint8_t *> ew(U);
    std::vector<char> missing(U);
    std::vector<std::shared_ptr<PfJob>> pending(U);
    std::vector<size_t> pfrom(U + 1, 0);  // STBL_EXPERT_EARLY: expert u's demand pieces are ps[pfrom[u] .. pfrom[u + 1])
    for (int u = 0; u < U; u++) {
        pfrom[u] = ps.size();
        missing[u] = expert(m, il, routed_all[u], ps, &ew[u], &pending[u], true) != 0;
    }
    pfrom[U] = ps.size();
    if (!moe_xq_early(m, l)) stbl_act_quant_fp8_to(m->moe_xq, x, n * c.dim, m->st);
    const uint64_t up = l.exp_bytes[0], down = l.exp_bytes[0] + l.exp_bytes[1];
    // the experts with missing == want, each taking its (position j, rank i) pairs as columns: gate and up
    // of up to kMxBatch / 2 experts per launch, then SwiGLU and quantization of their pairs, then down;
    // pair (j, i) lands in moe_eo[j][i] and the outputs are added in top-k order at the end, so the
    // grouping does not change the sums (each column is computed as a one-position call would)
    // phase 1: gate + up, SwiGLU and its quantization; 2: down. qb (STBL_EXPERT_EARLY): expert u's pairs at qb[u] (fixed, so that
    // its SwiGLU outputs wait for its down launch untouched), else from 0 in each launch
    std::vector<char> wskip((size_t)n * K, 0), wdone(U, 0);  // STBL_WAVE: pairs taken from the stall; experts with none left
    auto run_set = [&](const std::vector<int> &us, int phase = 3, const std::vector<int> *qb = nullptr) {
        for (size_t u0 = 0; u0 < us.size(); u0 += kMxBatch / 2) {
            const int ne = (int)std::min<size_t>(kMxBatch / 2, us.size() - u0);
            std::vector<const void *> w(2 * ne), wd(ne);
            std::vector<int> nc(2 * ne);
            std::vector<const float *> x(2 * ne * 8), xd(ne * 8);
            std::vector<float *> y(2 * ne * 8), yd(ne * 8);
            std::vector<float> ws;
            std::vector<std::pair<int, int>> seg;  // qb: each expert's first pair and its pairs
            int q = 0;
            for (int g = 0; g < ne; g++) {
                const int u = us[u0 + g];
                if (qb) q = (*qb)[u];
                seg.emplace_back(q, 0);
                const uint8_t *we = ew[u];
                w[g] = we, w[ne + g] = we + up, wd[g] = we + down;
                int col = 0;
                for (int j = 0; j < n; j++)
                    for (int i = 0; i < K; i++) {
                        if (order[j][i] != routed_all[u] || wskip[(size_t)j * K + i]) continue;
                        float wt = sc[(size_t)j * E + order[j][i]];
                        wt /= sum[j] + 1e-20f;
                        wt *= c.route_scale;
                        ws.push_back(wt);
                        x[g * 8 + col] = x[(ne + g) * 8 + col] = m->moe_xq + (size_t)j * c.dim;
                        y[g * 8 + col] = m->moe_g + (size_t)q * c.inter, y[(ne + g) * 8 + col] = m->moe_u + (size_t)q * c.inter;
                        xd[g * 8 + col] = m->moe_mid + (size_t)q * c.inter, yd[g * 8 + col] = m->moe_eo + ((size_t)j * K + i) * c.dim;
                        col++, q++;
                    }
                nc[g] = nc[ne + g] = col;
                seg.back().second = col;
            }
            const bool fq = (m->fuse & 2) && c.inter % 32 == 0;  // STBL_FUSE bit 2: SwiGLU and its quantization in one
            if (phase & 1) {
                expert_gemv(m, w, nc.data(), x.data(), y.data(), 2 * ne, c.inter, c.dim);
                if (!qb) {
                    for (int q0 = 0; q0 < q; q0 += kMxBatch) {
                        const int cnt = std::min<int>(kMxBatch, q - q0);
                        float *mid = m->moe_mid + (size_t)q0 * c.inter;
                        const float *g = m->moe_g + (size_t)q0 * c.inter, *u = m->moe_u + (size_t)q0 * c.inter;
                        if (fq) stbl_swiglu_q_batch(nullptr, mid, g, u, ws.data() + q0, cnt, c.swiglu_limit, c.inter, m->st);
                        else stbl_swiglu_batch(mid, g, u, ws.data() + q0, cnt, c.swiglu_limit, c.inter, m->st);
                    }
                    if (!fq) stbl_act_quant_fp8(m->moe_mid, q * c.inter, m->st);
                } else {
                    for (size_t g = 0, wi = 0; g < seg.size(); wi += seg[g++].second) {  // each expert's pairs (at most 8 <= kMxBatch)
                        const auto [q0, cnt] = seg[g];
                        float *mid = m->moe_mid + (size_t)q0 * c.inter;
                        const float *gg = m->moe_g + (size_t)q0 * c.inter, *uu = m->moe_u + (size_t)q0 * c.inter;
                        if (fq) stbl_swiglu_q_batch(nullptr, mid, gg, uu, ws.data() + wi, cnt, c.swiglu_limit, c.inter, m->st);
                        else stbl_swiglu_batch(mid, gg, uu, ws.data() + wi, cnt, c.swiglu_limit, c.inter, m->st);
                        if (!fq) stbl_act_quant_fp8(mid, cnt * c.inter, m->st);
                    }
                }
            }
            if (phase & 2) expert_gemv(m, wd, nc.data(), xd.data(), yd.data(), ne, c.dim, c.inter);
        }
    };
    std::vector<char> launched(U, 0);  // STBL_EXPERT_EARLY: missing experts' phases queued (bit 1 gate / up, bit 2 down)
    const int xe = m->ur ? m->expert_early : 0;
    std::vector<int> qb(U, 0);  // STBL_EXPERT_EARLY: each missing expert's first (position, rank) pair
    for (int u = 0, q = 0; u < U; u++) {
        qb[u] = q;
        if (!missing[u]) continue;
        for (int j = 0; j < n; j++) q += (int)std::count(order[j].begin(), order[j].end(), routed_all[u]);
    }
    auto run_experts = [&](bool want) {
        if (want && xe) {  // the rest of the missing experts, at their fixed pairs
            std::vector<int> both, dn;
            for (int u = 0; u < U; u++)
                if (missing[u] && launched[u] != 3) (launched[u] & 1 ? dn : both).push_back(u);
            run_set(dn, 2, &qb);
            run_set(both, 3, &qb);
            return;
        }
        std::vector<int> us;
        for (int u = 0; u < U; u++)
            if ((bool)missing[u] == want && !wdone[u]) us.push_back(u);
        run_set(us);
    };
    std::unique_ptr<std::atomic<int>[]> eleft(xe ? new std::atomic<int>[2 * U] : nullptr);  // pieces, gate / up pieces not landed
    std::vector<std::atomic<int> *> per, per3;
    if (xe) {
        per.resize(ps.size()), per3.resize(ps.size(), nullptr);
        for (int u = 0; u < U; u++) {
            eleft[u] = (int)(pfrom[u + 1] - pfrom[u]);
            eleft[U + u] = 0;
            for (size_t i = pfrom[u]; i < pfrom[u + 1]; i++) {
                per[i] = &eleft[u];
                if (ps[i].mat < 2) per3[i] = &eleft[U + u], eleft[U + u]++;
            }
        }
    }
    auto launch_ready = [&] {  // STBL_EXPERT_EARLY: the missing experts (=2: their gate / up, then down) whose pieces have landed
        if (!xe) return;
        for (int u = 0; u < U; u++) {
            if (!missing[u] || launched[u] == 3) continue;
            const PfJob *jb = pending[u].get();
            const bool all = jb ? jb->state.load() == 2 : eleft[u].load() == 0;
            if (xe == 1) {
                if (!all) continue;
                launched[u] = 3;
                trace_ev(m, 'O', il, routed_all[u]);
                run_set(std::vector<int>{u}, 3, &qb);
                continue;
            }
            if (!(launched[u] & 1)) {
                int gu = 0;
                if (jb)
                    for (const Piece &pc : jb->ps) gu += pc.mat < 2;
                if (!(all || (jb ? jb->state.load() == 1 && jb->gu_done.load() >= gu : eleft[U + u].load() == 0))) continue;
                launched[u] |= 1;
                trace_ev(m, 'O', il, routed_all[u]);
                run_set(std::vector<int>{u}, 1, &qb);
            }
            if (all && !(launched[u] & 2)) {
                launched[u] |= 2;
                run_set(std::vector<int>{u}, 2, &qb);
            }
        }
    };
    if (wv) {  // STBL_WAVE: the pairs whose input row and routing weight match take the stall's outputs
        CK(cudaEventSynchronize(m->wave_ev));
        m->wave_layer = -1;
        wave_unpin(m);
        std::vector<int> d, s;
        for (size_t p = 0; p < m->wave_cols.size(); p++) {
            const auto [j, e, wt] = m->wave_cols[p];
            const int i = (int)(std::find(order[j].begin(), order[j].end(), e) - order[j].begin());
            const int u = (int)(std::find(routed_all.begin(), routed_all.end(), e) - routed_all.begin());
            if (i == K || missing[u]) continue;
            float w = sc[(size_t)j * E + e];
            w /= sum[j] + 1e-20f;
            w *= c.route_scale;
            if (!m->wave_eq[j]) {
                m->wave_st[3]++;
                continue;
            }
            if (w != wt) {
                m->wave_st[5]++;
                continue;
            }
            wskip[(size_t)j * K + i] = 1, d.push_back(j * K + i), s.push_back((int)p);
        }
        m->wave_st[2] += d.size();
        for (int u = 0; u < U; u++) {
            if (missing[u]) continue;
            bool all = true;
            for (int j = 0; j < n; j++)
                for (int i = 0; i < K; i++) all = all && (order[j][i] != routed_all[u] || wskip[(size_t)j * K + i]);
            wdone[u] = all, m->wave_st[6] += all;
        }
        if (!d.empty()) {
            CK(cudaStreamWaitEvent(m->st, m->wave_ev));
            stbl_rows_copy(m->moe_eo, m->wave_eo, d.data(), s.data(), (int)d.size(), c.dim, m->st);
        }
    }
    mark(m, T_EXPERT);
    run_experts(false);
    if (m->spec && il + 1 < c.layers) {
        if (pred_due) make_pred();
        spec_guess(m, il, n, sc, order, routed_all, missing);
    }
    auto read_ms = [&] {  // STBL_SPEC_WAIT: the reads this layer waits for at the device rate
        size_t pcs = ps.size();
        for (auto &jb : pending)
            if (jb) pcs += jb->ps.size() - std::min<size_t>(jb->ps.size(), (size_t)jb->done.load());
        return (double)pcs * (kPiece + kPiece / 16) / 12.3e6;
    };
    const int nmiss = (int)std::count(missing.begin(), missing.end(), 1);
    const int gate = il + 1 >= c.layers ? 0 : !nmiss ? 1 : nmiss < m->spec_min ? 2 : m->spec_wait > 0 && read_ms() < m->spec_wait ? 3 : 4;
    const bool spf = m->spec_pf > 0 && !m->spec && m->ur && gate == 4;
    // under pf_mu; cls / bk: STBL_PF_ADAPT's guess source and rank bucket (bk < 0: the place in guess / positions)
    auto issue = [&](int layer, const std::vector<int> &guess, int count, int from = 0, bool bg = false, int cls = 0, int bk = -1) {
        for (int i = from; i < std::min<int>(count, (int)guess.size()); i++) {
            const uint64_t key = (uint64_t)layer << 32 | (uint32_t)guess[i];
            if (resident(m, key)) {  // STBL_PF2_BG: a background prefetch this guess also takes becomes a prefetch
                if (auto jt = m->pf_jobs.find(key); !bg && jt != m->pf_jobs.end() && jt->second->bg) pf_promote(m, jt->second, false);
                continue;
            }
            const int rk = bk >= 0 ? bk : i / std::max(n, 1), band = rk < 4 ? rk : rk < 6 ? 4 : 5;
            const int kb = (cls * 6 + band) * 2 + (n > 1);
            if (m->pf_adapt && !bg && !pa_admit(m, kb)) continue;
            auto jb = std::make_shared<PfJob>();
            jb->layer = layer, jb->e = guess[i], jb->bg = bg;
            if (m->pf_adapt && !bg) jb->bk = (int8_t)kb, m->pa_cnt[kb][0]++, m->pa_evicted.erase(key), m->pa_by = kb;
            jb->urgent = i < m->pf_defer_from;  // STBL_PF_DEFER_FROM: the likeliest land at once
            const int ns = m->nur_n && m->nur_pf && nur_fits(m, layer, jb->e) ? nur_take(m) : -1;
            if (ns >= 0) {  // STBL_NURSERY
                jb->nur = true, jb->slot = ns;
                NurSlot &x = nur_assign(m, ns, layer, jb->e, 0);
                expert_pieces(m, layer, jb->e, x.base, jb->ps, m->pf_piece ? m->pf_piece : kPiece, &x);
                m->nur_stat[1]++;
            } else {
                if (m->nur_n && m->nur_pf) m->nur_stat[6]++;
                const int slot = take_slot(m);
                jb->slot = slot;
                expert_pieces(m, layer, jb->e, m->ec.mem + (uint64_t)slot * m->ec.slot_bytes, jb->ps, m->pf_piece ? m->pf_piece : kPiece);
                m->ec.lru.push_front(key);
                m->ec.where[key] = {slot, m->ec.lru.begin()};
            }
            m->pa_by = -1;
            m->pf_jobs[key] = jb;
            for (int pc = 0; pc < (int)jb->ps.size(); pc++) (bg ? m->pf_bg : m->pf_queue).emplace_back(jb, pc);
            m->pf[0]++;
            trace_ev(m, 'P', layer, jb->e);
            if (jb->bk >= 0) trace_ev(m, 'q', layer, jb->bk);
        }
    };
    auto prefetch_next = [&] {
        if (pred_due) make_pred();
        if (m->prefetch > 0 && m->pred_layer == il + 1) {
            std::lock_guard<std::mutex> lk(m->pf_mu);
            const bool thresh1 = (m->pr[1].rank > 0 && m->pf_thresh > 0) || m->pf_prob > 0;
            const int cap1 = thresh1 || !m->oracle.empty() || n > 1 && m->pf_verify <= 0 ? (int)m->pred.size()
                             : n == 1 ? m->prefetch : m->pf_verify;
            issue(il + 1, m->pred, cap1);
            if (m->ur && m->pf_bgn > 0) issue(il + 1, m->pred, cap1 + m->pf_bgn, cap1, true);
            if (ahead2 && m->prefetch2 > 0) {
                const bool thresh2 = (learned2 && m->pf_thresh > 0) || m->pf2_prob > 0;
                const std::vector<int> o3 =
                    !m->oracle.empty() ? oracle_set(m, il + 2, n)
                    : learned2 && m->pf_thresh > 0 ? likely(m, il + 2, s3, n, E, K, m->pf_thresh)
                    : m->pf2_prob > 0 ? prob_guess(m, 1, il + 2, s3, n, m->pf2_prob)
                              : interleave_topk(s3, learned2 ? zero : m->L[il + 2].bias_h, n, E, std::min(m->prefetch2, E));
                issue(il + 2, o3, thresh2 || !m->oracle.empty() || n == 1 || m->pf_verify <= 0 ? (int)o3.size() : m->pf_verify, 0,
                      m->ur && m->pf2_bg, 2);
            }
            m->pf_cv.notify_all();
            if (m->ur) m->ur->cv.notify_all();
        }
    };
    mark(m, T_READ);
    trace_ev(m, 'W', il, 0);
    const auto tw = std::chrono::steady_clock::now();
    double pa_x = 0, pa_xp = 0;  // STBL_PF_ADAPT: pieces this layer waits for (demand, the rest of prefetches)
    if (m->pf_adapt) {
        pa_x = (double)ps.size();
        for (auto &jb : pending)
            if (jb) pa_xp += (double)(jb->ps.size() - std::min<size_t>(jb->ps.size(), (size_t)jb->done.load()));
    }
    if (m->pf_defer) {  // the GPU is idle once the work queued so far is done, until the reads are in
        CK(cudaEventRecord(m->idle_ev, m->st));
        m->gpu_wait = 1;
        m->ur->cv.notify_all();
    }
    const bool early = m->ur && m->pf_early && !spf;
    bool sp_done = false;
    if (m->nur_n) CK(cudaEventRecord(m->nur_ev, m->st));  // the GPU is idle once it has passed
    auto svc = [&] {  // STBL_NURSERY: promotions while the host waits (not while the guess runs)
        if (m->nur_n) nur_service(m, !spf || sp_done ? m->nur_ev : nullptr);
    };
    auto wait_reads = [&](UrWait &w) {
        while (w.left.load()) {
            launch_ready();
            svc();
            std::this_thread::yield();
        }
        if (!w.ok) throw std::runtime_error("expert read failed");
    };
    auto spec_issue = [&] {  // the guess's B most likely uncached experts of il + 1, ahead of the stale ones
        sp_done = true;
        if (float ms = 0; m->spec_stats && cudaEventElapsedTime(&ms, m->sp_t0, m->sp_t1) == cudaSuccess) m->sp_gpu_ms += ms, m->sp_gpu_n++;
        std::vector<int> g = spec_rank(m, il + 1, n);
        g.resize(std::min<size_t>(g.size(), m->spec_rule ? m->spec_cap : m->spec_pf));
        std::lock_guard<std::mutex> lk(m->pf_mu);
        if (!m->spec_stale)  // the stale-router guesses of il + 1 not started that this guess does not rank
            for (auto it = m->pf_jobs.begin(); it != m->pf_jobs.end();) {
                PfJob &jb = *it->second;
                int state = 0;
                if (jb.layer == il + 1 && !jb.spec && std::find(g.begin(), g.end(), jb.e) == g.end() &&
                    jb.state.compare_exchange_strong(state, 3)) {
                    job_unmap(m, it->first, jb, true);
                    m->pf[3]++, m->sp_use[4]++;
                    it = m->pf_jobs.erase(it);
                } else {
                    ++it;
                }
            }
        for (size_t gi = 0; gi < g.size(); gi++) {  // a stale-router prefetch of the same expert is adopted
            const int e = g[gi];
            const uint64_t key = (uint64_t)(il + 1) << 32 | (uint32_t)e;
            if (auto jb = m->pf_jobs.find(key); jb != m->pf_jobs.end()) {
                jb->second->spec = true;
                continue;
            }
            if (resident(m, key)) continue;
            issue(il + 1, std::vector<int>{e}, 1, 0, false, 1, (int)gi / std::max(n, 1));
            if (auto jt = m->pf_jobs.find(key); jt != m->pf_jobs.end()) jt->second->spec = true, m->sp_pf[2]++;  // not held back
        }
        m->pf_cv.notify_all();
        m->ur->cv.notify_all();
    };
    std::chrono::steady_clock::time_point q0;
    auto on_time = [&] {  // the guess's scores are in: its prefetches
        if (sp_done || cudaEventQuery(m->sp_t1) != cudaSuccess) return false;
        m->sp_pf[0]++, spec_issue(), trace_ev(m, 'G', il, 1);
        if (m->wave) wave_launch(m, il, n, order, routed_all, missing);
        if (m->spec_stats) m->sp_host_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - q0).count();
        if (m->spec_wait_auto) m->spec_wait = std::max(0.5f, m->spec_wait - 0.025f);  // on time: a little lower
        return true;
    };
    if (spf) {  // the demand pieces first; the guess's prefetches as soon as its scores are in
        UrWait w;
        uring_submit(m, ps, w, xe ? &per : nullptr, xe ? &per3 : nullptr);
        q0 = std::chrono::steady_clock::now();
        spec_launch(m, il, n, order, routed_all, missing);
        trace_ev(m, 'S', il, (int)std::min<long>(32767, std::chrono::duration_cast<std::chrono::microseconds>(
                                                               std::chrono::steady_clock::now() - q0).count()));
        while (w.left.load()) {
            if (!on_time()) {
                launch_ready();
                svc();
                std::this_thread::yield();
            }
        }
        if (!w.ok) throw std::runtime_error("expert read failed");
    } else if (early) {  // the demand pieces go first, the next layer's prefetches queue behind them
        UrWait w;
        uring_submit(m, ps, w, xe ? &per : nullptr, xe ? &per3 : nullptr);
        prefetch_next();
        wait_reads(w);
    } else if (m->nur_n) {
        UrWait w;
        uring_submit(m, ps, w, xe ? &per : nullptr, xe ? &per3 : nullptr);
        wait_reads(w);
    } else {
        read_pieces(m, ps);  // the GPU runs the kernels queued above meanwhile
    }
    for (auto &jb : pending) {
        if (!jb) continue;
        while (jb->state.load() == 1)
            if (!(spf && m->spec_poll && on_time())) launch_ready(), svc(), std::this_thread::yield();
        if (jb->state.load() == 4) read_pieces(m, jb->ps);
    }
    trace_ev(m, 'X', il, 0);
    if (m->pf_adapt && pa_x + pa_xp > 0)
        pa_fit(m, pa_x, pa_xp, pa_ahead, n > 1,
               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw).count());
    if (m->spec_stats && m->spec_pf > 0 && !m->spec && m->ur) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw).count();
        m->sp_gate[n > 1][gate]++, m->sp_gstall[n > 1][gate] += ms > 0.05, m->sp_gms[n > 1][gate] += ms;
    }
    m->gpu_wait = 0;
    const bool hold = spf && !sp_done && m->spec_hold && !m->spec_stale;  // STBL_SPEC_HOLD: the guess's prefetches only
    if (!early && (!spf || m->spec_stale || !sp_done) && !hold) prefetch_next();
    mark(m, T_EXPERT);
    run_experts(true);
    stbl_moe_sum(out, m->moe_eo, m->moe_out, n, K, c.dim, m->st);
    if (spf) {  // the next layer's front half reuses the guess's scratch buffers
        if (!sp_done) {
            if (m->spec_late) {
                CK(cudaEventSynchronize(m->sp_t1));
                m->sp_pf[1]++, spec_issue(), trace_ev(m, 'G', il, 0);
            } else {  // STBL_SPEC_LATE=0
                m->sp_drop++;
                if (hold) prefetch_next();
            }
            if (m->spec_wait_auto) m->spec_wait = std::min(12.f, m->spec_wait + 0.475f);  // late: higher (about 5% late)
        }
        CK(cudaStreamWaitEvent(m->st, m->sp_t1));
    }
    if (m->spec && il + 1 < c.layers) spec_after(m, il, n, out);
    if (pred_due) make_pred();  // a layer that issued only the stall-time guess's prefetches
    mark(m, T_HC);
}

// ---- attention ------------------------------------------------------------------------------------

int owner_of(const Cfg &c, int il) {
    int o = -1;
    for (int s : c.kv_source) if (s <= il) o = s;
    return o;
}

// The compression ratio of the latest index source layer up to il (whose picks layer il reads).
int pick_ratio(const Cfg &c, int il) {
    int r = 0;
    for (int s : c.index_source) if (s <= il) r = c.ratio[s];
    if (!r) throw std::runtime_error("no index source layer before a compressed layer");
    return r;
}

// official select_candidate_blocks for one decode query: blocks scored by their best position, the
// newest (partial) block pinned, top `blocks` blocks kept.
std::vector<char> candidate_mask(const std::vector<float> &s, int n, int blocks, int block) {
    const int nb = (n + block - 1) / block;
    std::vector<float> bs(nb, -INFINITY);
    for (int i = 0; i < n; i++) bs[i / block] = std::max(bs[i / block], s[i]);
    bs[(n - 1) / block] = INFINITY;
    std::vector<int> o(nb);
    std::iota(o.begin(), o.end(), 0);
    const int k = std::min(blocks, nb);
    std::partial_sort(o.begin(), o.begin() + k, o.end(), [&](int a, int b) { return bs[a] > bs[b] || (bs[a] == bs[b] && a < b); });
    std::vector<char> keep(n, 0);
    for (int j = 0; j < k; j++)
        if (bs[o[j]] > -INFINITY)
            for (int i = o[j] * block; i < std::min(n, (o[j] + 1) * block); i++) keep[i] = 1;
    return keep;
}

// Indexer scores of position j of an index source layer (its idx_q / idx_w already computed): keeps the
// top index_topk compressed positions as that position's shared picks. Up to cand_blocks * cand_block
// positions every candidate block survives (the scores are finite), so the picks are a top-k on the device;
// past that the candidate mask runs on the host.
void index_pick(stbl_model *m, int il, int j, int comp_len) {
    const Cfg &c = m->c;
    const Layer &owner = m->L[owner_of(c, il)];
    const int k = std::min(c.index_topk, comp_len);
    int *picks = m->picks + (size_t)j * c.index_topk;
    m->npick[j] = k;
    const bool host = c.cand_layer >= 0 && m->pos + j + 1 > (int64_t)c.cand_blocks * c.cand_block;
    if (comp_len > k || host)
        stbl_index_score(m->idx_score, m->idx_q + (size_t)j * c.ih * c.idim, owner.idx_k, m->idx_w + (size_t)j * c.ih,
                         comp_len, c.ih, c.idim, m->st);
    if (!host) {
        stbl_index_topk(picks, m->idx_score, comp_len, k, c.window, m->st);
        return;
    }
    std::vector<float> s = to_host(m, m->idx_score, comp_len);
    if (il == c.cand_layer) {
        m->cand[j] = candidate_mask(s, comp_len, c.cand_blocks, c.cand_block);
    } else if (c.cand_layer >= 0 && il > c.cand_layer) {
        for (int i = 0; i < comp_len; i++) if (!m->cand[j][i]) s[i] = -INFINITY;
    }
    std::vector<int> o(comp_len);
    std::iota(o.begin(), o.end(), 0);
    std::partial_sort(o.begin(), o.begin() + k, o.end(), [&](int a, int b) { return s[a] > s[b] || (s[a] == s[b] && a < b); });
    o.resize(k);
    std::sort(o.begin(), o.end());
    for (int &p : o) p += c.window;  // decode: every pick is < comp_len, so valid
    CK(cudaMemcpyAsync(picks, o.data(), (size_t)k * 4, cudaMemcpyHostToDevice, m->st));
    CK(cudaStreamSynchronize(m->st));
}

// STBL_IDX_BATCH: index_pick for positions 0 .. n - 1 of the forward at index source layer il (its keys and every
// position's idx_q / idx_w in place), as pf_index does it: position j's query reads its (pos + 1) / ratio keys, past
// cand_blocks * cand_block positions with the candidate blocks (chosen at the candidate layer, applied after it).
// The counts' pinned row is the layer's own; a forward ends with a sync before the next one rewrites it.
void index_batch(stbl_model *m, int il, int n) {
    const Cfg &c = m->c;
    const Layer &owner = m->L[owner_of(c, il)];
    const int ratio = c.ratio[il];
    int *nh = m->ib_nh + (size_t)il * 2 * kMaxPos, *mh = nh + kMaxPos;
    int *nd = m->ib_nd + (size_t)il * 2 * kMaxPos, *md = nd + kMaxPos;
    int maxn = 0, maxm = 0;
    for (int j = 0; j < n; j++) {
        const int64_t pos = m->pos + j;
        nh[j] = (int)((pos + 1) / ratio);
        m->npick[j] = std::min(c.index_topk, nh[j]);
        maxn = std::max(maxn, nh[j]);
        const bool cand = c.cand_layer >= 0 && il >= c.cand_layer && pos + 1 > (int64_t)c.cand_blocks * c.cand_block;
        mh[j] = cand ? nh[j] : 0;
        maxm = std::max(maxm, mh[j]);
    }
    CK(cudaMemcpyAsync(nd, nh, 2 * kMaxPos * sizeof(int), cudaMemcpyHostToDevice, m->st));
    const size_t lds = (size_t)m->ctx + 8;
    if (m->idx_cand && maxm > 0 && il > c.cand_layer) {  // STBL_IDX_CAND: only the kept blocks' keys (stbl_pf_cand's scratch)
        if (!m->ib_keep) throw std::runtime_error("no candidate buffers");
        int maxl = 0;
        for (int j = 0; j < n; j++) maxl = std::max(maxl, mh[j] ? std::min(nh[j], c.cand_blocks * c.cand_block) : nh[j]);
        stbl_pf_index_cand(m->picks, c.index_topk, m->ib_score, lds, m->idx_q, owner.idx_k, m->idx_w, nd, md, m->ib_keep,
                           m->ib_ldk, m->ib_cpicks, m->ib_nb, maxl, n, c.cand_block, c.cand_blocks, c.ih, c.index_topk, c.window,
                           m->st);
        return;
    }
    if (maxn > c.index_topk)
        (m->idx_share && n > 1 ? stbl_pf_index_score_q : stbl_pf_index_score)(m->ib_score, lds, m->idx_q, owner.idx_k, m->idx_w, nd,
                                                                              maxn, c.ih, n, m->st);
    if (maxm > 0) {
        if (!m->ib_keep) throw std::runtime_error("no candidate buffers");
        if (il == c.cand_layer)
            stbl_pf_cand(m->ib_keep, m->ib_ldk, m->ib_bs, m->ib_ldk, m->ib_nb, m->ib_cpicks, m->ib_score, lds, md, maxm, n,
                         c.cand_block, c.cand_blocks, m->st);
        else
            stbl_pf_cand_mask(m->ib_score, lds, m->ib_keep, m->ib_ldk, md, maxm, n, c.cand_block, m->st);
    }
    stbl_pf_index_topk(m->picks, c.index_topk, m->ib_score, lds, nd, n, c.index_topk, c.window, m->st);
}

// low = wo_a o, grouped (block-diagonal over the o_groups); the exact FP8 copy when there is one.
void wo_a_gemv(stbl_model *m, const Layer &l, int n) {
    const Cfg &c = m->c;
    const size_t qd = (size_t)c.heads * c.head_dim;
    if (l.wo_a8) stbl_gemv_fp8w_n(m->low, l.wo_a8, l.wo_a8s, m->o, qd, c.o_groups * c.o_rank, (int)qd / c.o_groups, 1, c.o_rank, n, m->st);
    else stbl_gemv_bf16_n(m->low, l.wo_a.w, m->o, qd, c.o_groups * c.o_rank, (int)qd / c.o_groups, 1, c.o_rank, n, m->st);
}

// RoPE of the forward's positions pos .. pos + n - 1 (in a graph forward the first one is read from d_pos).
void rope_pos(stbl_model *m, int ratio, float *x, size_t xs, int n, int heads, int width, int inverse) {
    const float *t = ratio ? m->rope_comp : m->rope_plain;
    if (m->graph_now) stbl_rope_n_at(x, xs, t, (const int *)m->d_pos, n, heads, width, m->c.rope, inverse, m->st);
    else stbl_rope_n(x, xs, t + (size_t)m->pos * m->c.rope, n, heads, width, m->c.rope, inverse, m->st);
}

// part 0: the products before the per-position loop (fixed shape), 1: the loop, 2: the output products (fixed shape).
void attention(stbl_model *m, int il, const float *x, float *out, int n, int part) {
    const Cfg &c = m->c;
    Layer &l = m->L[il];
    const int ratio = c.ratio[il];
    const size_t qd = (size_t)c.heads * c.head_dim;
    const bool fz = m->fuse & 1;  // STBL_FUSE bit 1
    const float *cs = ratio ? m->rope_comp : m->rope_plain;  // rope_pos's table and first position
    const int *cs_pos = m->graph_now ? (const int *)m->d_pos : nullptr;
    if (!m->graph_now) cs += (size_t)m->pos * c.rope;
    if (part == 0) {
        // STBL_GEMV_MERGE bit 4: wq_a and wkv in one launch, wkv's output in t0 past wq_a's kMaxPos rows
        const bool am = (m->gmerge & 4) && l.wq_a.type == DT_F8_E4M3 && l.wkv.type == DT_F8_E4M3 && l.wq_a.k == l.wkv.k;
        float *kvt = m->t0;
        bool amd = false;
        if (am) {
            if (!m->xq_attn) stbl_act_quant_fp8_to(m->xq, x, n * l.wq_a.k, m->st);
            float *ay[2] = {m->t0, m->t0 + (size_t)kMaxPos * l.wq_a.rows};
            const void *aw[2] = {l.wq_a.w, l.wkv.w}, *as[2] = {l.wq_a.s, l.wkv.s};
            const int ar[2] = {l.wq_a.rows, l.wkv.rows}, a1[2] = {1, 1};
            amd = stbl_gemv_multi(1, 2, ay, aw, as, ar, a1, m->xq, 0, l.wq_a.k, n, m->st);
            if (amd) kvt = ay[1];
        }
        if (!amd) gemv_n(m, l.wq_a, m->t0, x, n, true, (am || m->xq_attn) && l.wq_a.type == DT_F8_E4M3);
        const bool q2 = fz && !(m->fuse_skip & 2) && stbl_norm_q(m->qr, m->xq2, m->t0, l.q_norm, n, c.q_rank, c.eps, nullptr, nullptr, 0, m->st);
        if (!q2) stbl_rms_norm(m->qr, m->t0, l.q_norm, n, c.q_rank, c.eps, m->st);
        if (!amd) gemv_n(m, l.wkv, m->t0, x, n, true, l.wq_a.type == DT_F8_E4M3);  // before wq_b, which requantizes m->xq
        if (!fz || (m->fuse_skip & 4) || !stbl_norm_q(m->kvs, nullptr, kvt, l.kv_norm, n, c.head_dim, c.eps, cs, cs_pos, c.rope, m->st)) {
            stbl_rms_norm(m->kvs, kvt, l.kv_norm, n, c.head_dim, c.eps, m->st);
            rope_pos(m, ratio, m->kvs, c.head_dim, n, 1, c.head_dim, 0);
            stbl_act_quant_fp8(m->kvs, n * c.head_dim, m->st);
        }
        if (q2 && l.wq_b.type == DT_F8_E4M3) {
            if (m->ride_on && stbl_gemv_fp8_n_hc(&m->ride, m->q, l.wq_b.w, l.wq_b.s, m->xq2, l.wq_b.rows, l.wq_b.k, 1, n, m->st))
                m->ride_on = false;
            else stbl_gemv_fp8_n(m->q, l.wq_b.w, l.wq_b.s, m->xq2, l.wq_b.rows, l.wq_b.k, 1, n, m->st);
        } else gemv_n(m, l.wq_b, m->q, m->qr, n, true);
        ride_flush(m, n);
        rope_pos(m, ratio, m->q, qd, n, c.heads, c.head_dim, 0);
        if (ratio) {
            if (l.kv_source) {  // STBL_GEMV_MERGE bit 8: wkv and wgate in one launch
                const bool cm = (m->gmerge & 8) && ratio > 1 && l.comp_wkv.type == DT_BF16 && l.comp_gate.type == DT_BF16 &&
                                l.comp_wkv.k == l.comp_gate.k;
                float *cy[2] = {m->compk, m->compg};
                const void *cw[2] = {l.comp_wkv.w, l.comp_gate.w};
                const int cr[2] = {l.comp_wkv.rows, l.comp_gate.rows}, c0[2] = {0, 0};
                if (!cm || !stbl_gemv_multi(0, 2, cy, cw, nullptr, cr, c0, x, (size_t)l.comp_wkv.k, l.comp_wkv.k, n, m->st)) {
                    gemv_n(m, l.comp_wkv, m->compk, x, n, ratio == 1);
                    if (ratio > 1) gemv_n(m, l.comp_gate, m->compg, x, n, false);
                }
            }
            if (l.index_source) {
                if (q2 && l.idx_wq_b.type == DT_F8_E4M3)
                    stbl_gemv_fp8_n(m->idx_q, l.idx_wq_b.w, l.idx_wq_b.s, m->xq2, l.idx_wq_b.rows, l.idx_wq_b.k, 1, n, m->st);
                else gemv_n(m, l.idx_wq_b, m->idx_q, m->qr, n, true);
                if (!fz || (m->fuse_skip & 8) || !stbl_rope_quant_n(m->idx_q, (size_t)c.ih * c.idim, cs, cs_pos, n, c.ih, c.idim, c.rope, 0, 1, m->st)) {
                    rope_pos(m, ratio, m->idx_q, (size_t)c.ih * c.idim, n, c.ih, c.idim, 0);
                    stbl_act_quant_fp4(m->idx_q, n * c.ih * c.idim, 32, 0, m->st);
                }
                gemv_n(m, l.idx_proj, m->idx_w, x, n, true);
                stbl_scale_bf16(m->idx_w, (float)(1.0 / sqrt((double)c.idim) * (1.0 / sqrt((double)c.ih))), n * c.ih, m->st);
            }
        }
        return;
    }
    if (part == 2) {
        if (m->attn_batch) {  // all positions at once, then their window slots (the loop logged the undo records)
            const int *pd = m->graph_now ? (const int *)m->d_pos : nullptr;
            const int rs = ratio ? pick_ratio(c, il) : 0, last = (int)m->pos + n - 1;
            const int nmax = m->graph_now ? c.window + (ratio ? c.index_topk : 0)
                                          : std::min(c.window, last + 1) + (ratio ? std::min(c.index_topk, (last + 1) / rs) : 0);
            stbl_sparse_attn_n(m->o, m->q, l.win_kv, c.window, ratio ? m->L[owner_of(c, il)].comp_kv : l.win_kv, m->kvs,
                               m->picks, c.index_topk, c.index_topk, rs, pd, (int)m->pos, n, nmax, l.sinks, c.heads,
                               c.head_dim, (float)(1.0 / sqrt((double)c.head_dim)), m->st);
            stbl_win_write(l.win_kv, c.window, m->kvs, m->batch_n > 1 ? m->undo_win + (size_t)il * kMaxPos * c.head_dim : nullptr,
                           pd, (int)m->pos, n, c.head_dim, m->st);
        }
        mark(m, T_ATTN);
        if (!fz || (m->fuse_skip & 16) || !stbl_rope_quant_n(m->o, qd, cs, cs_pos, n, c.heads, c.head_dim, c.rope, 1, 0, m->st)) {
            rope_pos(m, ratio, m->o, qd, n, c.heads, c.head_dim, 1);
            stbl_act_quant_fp8(m->o, n * (int)qd, m->st);
        }
        wo_a_gemv(m, l, n);
        gemv_n(m, l.wo_b, out, m->low, n, true);
        return;
    }
    const float *comp_kv = ratio ? m->L[owner_of(c, il)].comp_kv : nullptr;
    // STBL_IDX_BATCH: the keys of all positions first (a query reads none of the later ones), then index_batch
    const bool ib = ratio && l.index_source && m->idx_batch && m->attn_batch;
    mark(m, T_ATTN_POS);
    for (int j = 0; j < n; j++) {
        const int pos = m->pos + j;
        float *slot_kv = l.win_kv + (size_t)(pos % c.window) * c.head_dim;
        if (!m->attn_batch) {
            undo_save(m, slot_kv, c.head_dim, j);
            CK(cudaMemcpyAsync(slot_kv, m->kvs + (size_t)j * c.head_dim, (size_t)c.head_dim * 4, cudaMemcpyDeviceToDevice, m->st));
        } else if (m->batch_n > 1) {  // part 2 saves the slot there before writing it
            m->undo.push_back({slot_kv, m->undo_win + ((size_t)il * kMaxPos + j) * c.head_dim, (size_t)c.head_dim, j});
        }
        const int nwin = std::min(c.window, pos + 1);
        if (ratio) {
            const int comp_len = (pos + 1) / ratio;
            bool have_latent = false;
            // the latent and the index key are built in place in their cache rows
            float *lat = l.kv_source ? l.comp_kv + (size_t)(pos / ratio) * c.head_dim : nullptr;
            if (l.kv_source) {  // Compressor
                if (ratio == 1) {
                    stbl_rms_norm(lat, m->compk + (size_t)j * c.head_dim, l.comp_norm, 1, c.head_dim, c.eps, m->st);
                    have_latent = true;
                } else {
                    const int slot = pos % ratio;
                    float *skv = l.comp_state_kv + (size_t)slot * c.head_dim, *ssc = l.comp_state_sc + (size_t)slot * c.head_dim;
                    undo_save(m, skv, c.head_dim, j);
                    undo_save(m, ssc, c.head_dim, j);
                    CK(cudaMemcpyAsync(skv, m->compk + (size_t)j * c.head_dim, (size_t)c.head_dim * 4, cudaMemcpyDeviceToDevice, m->st));
                    CK(cudaMemcpyAsync(ssc, m->compg + (size_t)j * c.head_dim, (size_t)c.head_dim * 4, cudaMemcpyDeviceToDevice, m->st));
                    if ((pos + 1) % ratio == 0) {
                        stbl_compress_pool(m->t0, l.comp_state_kv, l.comp_state_sc, ratio, c.head_dim, m->st);
                        stbl_rms_norm(lat, m->t0, l.comp_norm, 1, c.head_dim, c.eps, m->st);
                        have_latent = true;
                    }
                }
            }
            const float *lat_cs = m->rope_comp + (size_t)(pos + 1 - ratio) * c.rope;
            if (l.index_source) {
                if (have_latent) {  // index keys from the latent before its RoPE
                    float *key = l.idx_k + (size_t)(pos / ratio) * c.idim;
                    gemv(m, l.idx_wk, m->t0, lat, true);
                    stbl_rms_norm(key, m->t0, l.idx_k_norm, 1, c.idim, c.eps, m->st);
                    stbl_rope(key, lat_cs, 1, c.idim, c.rope, 0, m->st);
                    stbl_act_quant_fp4(key, c.idim, 32, 0, m->st);
                }
                if (ib) m->npick[j] = std::min(c.index_topk, comp_len);  // the picks after the loop
                else if (comp_len == 0) m->npick[j] = 0;
                else index_pick(m, il, j, comp_len);
            }
            if (have_latent) {
                stbl_rope(lat, lat_cs, 1, c.head_dim, c.rope, 0, m->st);
                stbl_act_quant_fp4(lat, c.head_dim, 16, 1, m->st);
            }
        }
        const int npick = ratio ? m->npick[j] : 0;
        if (m->attn_batch) {  // part 2 counts the picks from the position
            if (ratio && npick != std::min(c.index_topk, (pos + 1) / pick_ratio(c, il))) throw std::runtime_error("unexpected pick count");
            continue;
        }
        int *aidx = m->attn_idx + (size_t)j * (c.window + c.index_topk + 8);
        stbl_attn_idx(aidx, nwin, m->picks + (size_t)j * c.index_topk, npick, m->st);
        stbl_sparse_attn(m->o + (size_t)j * qd, m->q + (size_t)j * qd, l.win_kv, c.window, comp_kv ? comp_kv : l.win_kv,
                         aidx, nwin + npick, l.sinks, c.heads, c.head_dim, (float)(1.0 / sqrt((double)c.head_dim)),
                         m->st);
    }
    if (ib) index_batch(m, il, n);
}

// With the embedding table on SSD, reads the rows of tokens[0..n) into embed[0..n), so that token j is row j there
// (the same kernel then reads the same bytes).
void embed_rows(stbl_model *m, const int *tokens, int n) {
    if (m->emb_fd < 0) return;
    const size_t row = (size_t)m->c.dim * 2;
    for (int j = 0; j < n; j++)
        if (pread(m->emb_fd, m->emb_stage + j * row, row, (off_t)(m->emb_off + (uint64_t)tokens[j] * row)) != (ssize_t)row)
            throw std::runtime_error("embedding row read failed");
    // the stage is rewritten only by the next forward or draft, after this one's final sync
    CK(cudaMemcpyAsync(m->embed, m->emb_stage, n * row, cudaMemcpyHostToDevice, m->st));
}

// ---- Engram ----------------------------------------------------------------------------------------

// Table rows of engram layer li for history position p.
std::vector<int64_t> engram_rows(const stbl_model *m, int li, int p) {
    const int per_layer = (m->eng_ngram - 1) * m->eng_heads;
    std::vector<int64_t> rows(per_layer);
    uint64_t rolling = 0;
    for (int shift = 0; shift < m->eng_ngram; shift++) {
        const int64_t tok = p < shift ? m->eng_pad : m->history[p - shift];
        const uint64_t prod = (uint64_t)tok * m->mult[(size_t)li * m->eng_ngram + shift];
        rolling = shift == 0 ? prod : rolling ^ prod;
        if (shift == 0) continue;
        for (int h = 0; h < m->eng_heads; h++) {
            const int j = (shift - 1) * m->eng_heads + h;
            const uint64_t pr = m->primes[(size_t)li * per_layer + j];
            uint64_t off = 0;
            for (int q = 0; q < j; q++) off += m->primes[(size_t)li * per_layer + q];
            rows[j] = (int64_t)(rolling % pr + off);
        }
    }
    return rows;
}

// STBL_ENGRAM_URING: reaps the Engram ring's completions until engram layer li's reads (li < 0: all) are in.
void eng_reap(stbl_model *m, int li) {
    Uring &u = *m->eur;
    for (;;) {
        unsigned head = *u.cq_head;
        while (head != __atomic_load_n(u.cq_tail, __ATOMIC_ACQUIRE)) {
            const io_uring_cqe &c = u.cqes[head & *u.cq_mask];  // user_data: length << 32 | engram layer
            if (c.user_data >> 63) {  // STBL_ENG_DIRECT & 2: 1 << 63 | eng_cp index << 32 | engram layer
                const stbl_model::EngCopy &x = m->eng_cp[(c.user_data >> 32) & 0x7fffffff];
                if (c.res >= (int)x.need) memcpy(x.dst, x.src, x.len);
                else if (pread(x.fd, x.dst, x.len, (off_t)x.off) != (ssize_t)x.len) m->eng_bad = true;  // again, buffered
            } else if (c.res != (int)(c.user_data >> 32)) m->eng_bad = true;
            m->eng_left[(uint32_t)c.user_data]--, m->eng_inflight--, head++;
        }
        __atomic_store_n(u.cq_head, head, __ATOMIC_RELEASE);
        if (li < 0 ? !m->eng_inflight : !m->eng_left[li]) break;
        if (syscall(__NR_io_uring_enter, u.fd, 0, 1, IORING_ENTER_GETEVENTS, nullptr, 0) < 0 && errno != EINTR)
            throw std::runtime_error("io_uring_enter failed");
    }
    if (m->eng_bad) throw std::runtime_error("engram row read failed");
}

// Reads the rows of every engram layer for the last n history positions into eng_stage
// [position][engram layer][64 rows][264 bytes], first engram layer first: in one io_uring batch submitted here
// (STBL_ENGRAM_URING, reaped by engram()), else with 32 threads; the rows depend only on the tokens, so
// the reads run while the GPU works through the layers before them.
void read_engram(stbl_model *m, int n) {
    struct Row {
        uint8_t *dst;
        const Layer *l;
        uint64_t row;
        int li;
    };
    std::vector<Row> todo;
    const int nl = (int)m->eng_layers.size();
    for (int li = 0; li < nl; li++) {
        const Layer *l = &m->L[m->eng_layers[li]];
        for (int j = 0; j < n; j++) {
            const std::vector<int64_t> rows = engram_rows(m, li, (int)m->history.size() - n + j);
            for (size_t r = 0; r < rows.size(); r++)
                todo.push_back({m->eng_stage + (((size_t)j * nl + li) * 64 + r) * 264, l, (uint64_t)rows[r], li});
        }
    }
    if (m->eur) {
        Uring &u = *m->eur;
        eng_reap(m, -1);  // the last forward's reads (its engram layers have reaped them unless it failed)
        unsigned tail = *u.sq_tail;
        const uint64_t A = m->dio_align;
        for (size_t i = 0; i < todo.size(); i++)
            for (int r = 0; r < 2; r++) {  // its 256 E4M3 bytes, its 8 E8M0 scales
                const Row &w = todo[i];
                io_uring_sqe *e = &u.sqes[tail & *u.sq_mask];
                memset(e, 0, sizeof *e);
                e->opcode = IORING_OP_READ;
                e->fd = w.l->eng_fd[r];
                e->off = r ? w.l->eng_scale_off + w.row * 8 : w.l->eng_rows_off + w.row * 256;
                e->addr = (uint64_t)(w.dst + r * 256);
                e->len = r ? 8 : 256;
                e->user_data = (uint64_t)e->len << 32 | (uint32_t)w.li;
                if (m->eng_dio && w.l->eng_dfd[r] >= 0) {  // STBL_ENG_DIRECT & 2: the dio_align-aligned blocks around them
                    const size_t k = 2 * i + r;
                    const uint64_t a0 = e->off / A * A, a1 = (e->off + e->len + A - 1) / A * A;
                    uint8_t *src = m->eng_dio + k * 2 * A;
                    m->eng_cp[k] = {(uint8_t *)e->addr, src + (e->off - a0), e->len, (uint32_t)(e->off + e->len - a0), e->fd, e->off};
                    e->fd = w.l->eng_dfd[r], e->off = a0, e->addr = (uint64_t)src, e->len = (uint32_t)(a1 - a0);
                    e->user_data = 1ull << 63 | (uint64_t)k << 32 | (uint32_t)w.li;
                }
                u.sq_arr[tail & *u.sq_mask] = tail & *u.sq_mask;
                tail++, m->eng_left[w.li]++, m->eng_inflight++;
            }
        __atomic_store_n(u.sq_tail, tail, __ATOMIC_RELEASE);
        for (unsigned left = (unsigned)todo.size() * 2; left;) {
            const int k = (int)syscall(__NR_io_uring_enter, u.fd, left, 0, 0, nullptr, 0);
            if (k < 0 && errno != EINTR && errno != EAGAIN && errno != EBUSY) throw std::runtime_error("io_uring_enter failed");
            if (k > 0) left -= (unsigned)k;
        }
        return;
    }
    std::atomic<size_t> next{0};
    std::atomic<bool> ok{true};
    auto work = [&] {
        for (size_t r; ok && (r = next++) < todo.size();) {  // a row: its 256 E4M3 bytes, then its 8 E8M0 scales
            const Row &w = todo[r];
            if (pread(w.l->eng_fd[0], w.dst, 256, (off_t)(w.l->eng_rows_off + w.row * 256)) != 256 ||
                pread(w.l->eng_fd[1], w.dst + 256, 8, (off_t)(w.l->eng_scale_off + w.row * 8)) != 8)
                ok = false;
        }
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < 32; t++) pool.emplace_back(work);  // two small reads per row (32 threads: 5.7 -> 2.2 ms/token waited)
    for (auto &t : pool) t.join();
    if (!ok) throw std::runtime_error("engram row read failed");
}

void engram(stbl_model *m, int il, int n) {
    const Cfg &c = m->c;
    Layer &l = m->L[il];
    const int li = l.engram, nl = (int)m->eng_layers.size();
    mark(m, T_ENGRAM);
    const int per_layer = (m->eng_ngram - 1) * m->eng_heads;
    if (m->eng_read.valid()) m->eng_read.get();  // rethrows a failed read
    else if (m->eur) eng_reap(m, li);
    for (int j = 0; j < n; j++) {
        uint8_t *raw = m->eng_raw + (size_t)j * 64 * 264;
        CK(cudaMemcpyAsync(raw, m->eng_stage + ((size_t)j * nl + li) * 64 * 264, (size_t)per_layer * 264,
                           cudaMemcpyHostToDevice, m->st));
        stbl_engram_rows(m->eng_vals + (size_t)j * per_layer * 256, raw, per_layer, m->st);
    }
    gemv_n(m, l.eng_kv, m->eng_kv, m->eng_vals, n, true);
    for (int j = 0; j < n; j++)
        stbl_engram_gate(m->h + (size_t)j * c.hc * c.dim, m->eng_kv + (size_t)j * (c.hc + 1) * c.dim, l.eng_q, l.eng_k,
                         c.dim, c.hc, c.eps, m->st);
    // eng_stage is rewritten only by the next forward's read_engram, after this forward's final sync
    mark(m, T_HC);
}

// ---- STBL_SPEC: the next layer's routing, guessed while a layer waits for its reads ---------------------

// Saves n floats at dst into the spec save area; spec_front puts them back.
void spec_keep(stbl_model *m, float *dst, size_t n) {
    if (m->sp_used + n > m->sp_cap) throw std::runtime_error("spec save area full");
    float *saved = m->sp_save + m->sp_used;
    CK(cudaMemcpyAsync(saved, dst, n * 4, cudaMemcpyDeviceToDevice, m->st));
    m->sp_keep.emplace_back(dst, saved, n);
    m->sp_used += n;
}

// Layer t's front half for the n positions on the stream sp_h (Engram, hc, attention, hc, ffn norm, router), on scratch
// buffers: the cache rows its attention writes (window slots, compressor state and rows, index keys) and the picks are
// saved first and put back after, its undo records dropped, so the real front half finds everything as it was. The
// router scores go to sp_rh.
void spec_front(stbl_model *m, int t, int n) {
    const Cfg &c = m->c;
    Layer &l = m->L[t];
    const int ratio = c.ratio[t], E = c.experts;
    CK(cudaEventRecord(m->sp_t0, m->st));
    if (l.engram >= 0) {
        float *h = m->h;
        m->h = m->sp_h;
        engram(m, t, n);
        m->h = h;
    }
    stbl_hc_mixes_n(m->sp_pre_attn, m->sp_post, m->sp_comb, m->sp_h, l.hc_fn[0], l.hc_scale[0], l.hc_base[0], c.hc, c.dim,
                    c.sinkhorn, c.eps, c.hc_eps, n, m->st);
    stbl_hc_pre_n(m->t0, m->sp_h, m->pre_mix, c.hc, c.dim, n, m->st);
    stbl_rms_norm(m->sp_xn, m->t0, l.norm[0], n, c.dim, c.eps, m->st);
    m->sp_used = 0;
    m->sp_keep.clear();
    for (int j = 0; j < n; j++) spec_keep(m, l.win_kv + (size_t)((m->pos + j) % c.window) * c.head_dim, c.head_dim);
    if (ratio && l.kv_source) {
        const int r0 = m->pos / ratio, r1 = (m->pos + n - 1) / ratio;
        if (ratio > 1) {
            spec_keep(m, l.comp_state_kv, (size_t)ratio * c.head_dim);
            spec_keep(m, l.comp_state_sc, (size_t)ratio * c.head_dim);
        }
        spec_keep(m, l.comp_kv + (size_t)r0 * c.head_dim, (size_t)(r1 - r0 + 1) * c.head_dim);
        if (l.index_source) spec_keep(m, l.idx_k + (size_t)r0 * c.idim, (size_t)(r1 - r0 + 1) * c.idim);
    }
    CK(cudaMemcpyAsync(m->sp_picks, m->picks, (size_t)kMaxPos * c.index_topk * 4, cudaMemcpyDeviceToDevice, m->st));
    int npick[kMaxPos];
    memcpy(npick, m->npick, sizeof npick);
    const std::vector<std::vector<char>> cand = m->cand;
    const size_t undo_n = m->undo.size(), undo_used = m->undo_used;
    for (int part = 0; part < 3; part++) attention(m, t, m->sp_xn, m->sp_sub, n, part);
    for (auto it = m->sp_keep.rbegin(); it != m->sp_keep.rend(); ++it)
        CK(cudaMemcpyAsync(std::get<0>(*it), std::get<1>(*it), std::get<2>(*it) * 4, cudaMemcpyDeviceToDevice, m->st));
    CK(cudaMemcpyAsync(m->picks, m->sp_picks, (size_t)kMaxPos * c.index_topk * 4, cudaMemcpyDeviceToDevice, m->st));
    memcpy(m->npick, npick, sizeof npick);
    m->cand = cand;
    m->undo.resize(undo_n), m->undo_used = undo_used;
    stbl_hc_post_n(m->sp_res, m->sp_sub, m->sp_h, m->sp_post, m->sp_comb, c.hc, c.dim, n, m->st);
    stbl_hc_mixes_n(m->sp_pre_ffn, m->sp_post, m->sp_comb, m->sp_res, l.hc_fn[1], l.hc_scale[1], l.hc_base[1], c.hc, c.dim,
                    c.sinkhorn, c.eps, c.hc_eps, n, m->st);
    stbl_hc_pre_n(m->t0, m->sp_res, m->sp_pre_attn, c.hc, c.dim, n, m->st);
    stbl_rms_norm(m->sp_xn, m->t0, l.norm[1], n, c.dim, c.eps, m->st);
    router_gemv(l, m->sp_router, m->sp_xn, E, c.dim, n, m->st);
    stbl_sqrt_softplus(m->sp_router, n * E, m->st);
    CK(cudaMemcpyAsync(m->sp_rh, m->sp_router, (size_t)n * E * 4, cudaMemcpyDeviceToHost, m->st));
    if (m->spec == 1 && t + 1 < c.layers) {
        router_gemv(m->L[t + 1], m->sp_router2, m->sp_xn, E, c.dim, n, m->st);
        stbl_sqrt_softplus(m->sp_router2, n * E, m->st);
        CK(cudaMemcpyAsync(m->sp_rh2[(t + 1) & 1], m->sp_router2, (size_t)n * E * 4, cudaMemcpyDeviceToHost, m->st));
    }
    CK(cudaEventRecord(m->sp_t1, m->st));
    m->sp_ran = true;
}

// In layer il's back half once its cached experts are queued: layer il + 1's uncached set and stale-router scores now,
// the cached share of il's routing weights; spec 1: the stream without the missing experts' outputs (their output
// rows zeroed, the missing experts write them later) and the guess on it.
void spec_guess(stbl_model *m, int il, int n, const std::vector<float> &sc, const std::vector<std::vector<int>> &order,
                const std::vector<int> &routed_all, const std::vector<char> &missing) {
    const Cfg &c = m->c;
    const int E = c.experts, K = c.topk, t = il + 1;
    m->sp_cold.assign(E, 0);
    for (int e = 0; e < E; e++) m->sp_cold[e] = !resident(m, (uint64_t)t << 32 | (uint32_t)e);
    m->sp_stale.assign((size_t)n * E, 0.f);
    const float *st = m->lens_now[il & 1] ? m->lens_h[il & 1] : m->route_h + (size_t)kMaxPos * E;  // STBL_LENS: the lens
    if (m->ahead > 0)
        for (int j = 0; j < n; j++)
            for (int e = 0; e < E; e++) m->sp_stale[(size_t)j * E + e] = st[(size_t)j * E + e] + m->L[t].bias_h[e];
    auto miss = [&](int e) { return (bool)missing[std::find(routed_all.begin(), routed_all.end(), e) - routed_all.begin()]; };
    double wf = 0;
    for (int j = 0; j < n; j++) {
        double a = 0, b = 0;
        for (int i = 0; i < K; i++) {
            const float w = sc[(size_t)j * E + order[j][i]];
            b += w, a += miss(order[j][i]) ? 0 : w;
        }
        wf += a / std::max(b, 1e-20);
    }
    m->sp_wfrac = (float)(wf / n);
    m->sp_nmiss = 0;
    for (char x : missing) m->sp_nmiss += x;
    m->sp_layer = t, m->sp_ran = false, m->sp_err = 0.f;
    if (m->spec != 1) return;
    if (const int t2 = t + 1; t2 < c.layers) {  // two ahead: uncached set now, its router on this layer's FFN input
        std::vector<char> &cold2 = m->sp2_cold[t2 & 1];
        cold2.assign(E, 0);
        for (int e = 0; e < E; e++) cold2[e] = !resident(m, (uint64_t)t2 << 32 | (uint32_t)e);
        router_gemv(m->L[t2], m->sp_router2, m->xn, E, c.dim, n, m->st);
        stbl_sqrt_softplus(m->sp_router2, n * E, m->st);
        CK(cudaMemcpyAsync(m->sp_st2h[t2 & 1], m->sp_router2, (size_t)n * E * 4, cudaMemcpyDeviceToHost, m->st));
        m->sp2_layer[t2 & 1] = t2, m->sp2_nmiss[t2 & 1] = m->sp_nmiss, m->sp2_wfrac[t2 & 1] = m->sp_wfrac;
    }
    for (int j = 0; j < n; j++)
        for (int i = 0; i < K; i++)
            if (miss(order[j][i])) CK(cudaMemsetAsync(m->moe_eo + ((size_t)j * K + i) * c.dim, 0, (size_t)c.dim * 4, m->st));
    stbl_moe_sum(m->sp_sub0, m->moe_eo, m->moe_out, n, K, c.dim, m->st);
    stbl_hc_post_n(m->sp_h, m->sp_sub0, m->b_in, m->post, m->comb, c.hc, c.dim, n, m->st);
    spec_front(m, t, n);
}

// STBL_SPEC_PF: the stream without layer il's missing experts on the main stream, then the guess for il + 1 on sp_st
// (its kernels run beside the missing experts; it reads no buffer they write).
void spec_launch(stbl_model *m, int il, int n, const std::vector<std::vector<int>> &order,
                 const std::vector<int> &routed_all, const std::vector<char> &missing) {
    const Cfg &c = m->c;
    const int K = c.topk;
    for (int j = 0; j < n; j++)
        for (int i = 0; i < K; i++)
            if (missing[std::find(routed_all.begin(), routed_all.end(), order[j][i]) - routed_all.begin()])
                CK(cudaMemsetAsync(m->moe_eo + ((size_t)j * K + i) * c.dim, 0, (size_t)c.dim * 4, m->st));
    stbl_moe_sum(m->sp_sub0, m->moe_eo, m->moe_out, n, K, c.dim, m->st);
    stbl_hc_post_n(m->sp_h, m->sp_sub0, m->b_in, m->post, m->comb, c.hc, c.dim, n, m->st);
    CK(cudaEventRecord(m->sp_ready, m->st));
    cudaStream_t main = m->st;
    m->st = m->sp_st;
    CK(cudaStreamWaitEvent(m->st, m->sp_ready));
    spec_front(m, il + 1, n);
    m->st = main;
}

// Layer t's uncached (or still being prefetched) experts among the positions' top kRankMax under the guess (sp_rh + bias),
// in each position's rank among all experts, interleaved by rank (interleave_topk; a softmax over the uncached ones only
// would put a position's 7th or 8th expert first whenever its top-k are all cached).
std::vector<int> spec_rank(const stbl_model *m, int t, int n) {
    const int E = m->c.experts;
    const std::vector<float> s(m->sp_rh, m->sp_rh + (size_t)n * E);
    std::vector<int> out;
    for (int e : interleave_topk(s, m->L[t].bias_h, n, E, std::min(E, m->spec_rule ? m->spec_topk : kRankMax))) {
        const uint64_t key = (uint64_t)t << 32 | (uint32_t)e;
        auto jb = m->pf_jobs.find(key);
        if (!resident(m, key) || (jb != m->pf_jobs.end() && jb->second->state.load() < 2)) out.push_back(e);
    }
    return out;
}

// After layer il's sum (out): spec 1: the approximate sum's relative error; spec 2: the guess on the exact stream.
void spec_after(stbl_model *m, int il, int n, const float *out) {
    const Cfg &c = m->c;
    if (m->spec == 2) {
        stbl_hc_post_n(m->sp_h, out, m->b_in, m->post, m->comb, c.hc, c.dim, n, m->st);
        spec_front(m, il + 1, n);
        return;
    }
    const std::vector<float> a = to_host(m, m->sp_sub0, n * c.dim), b = to_host(m, out, n * c.dim);
    double d = 0, s = 0;
    for (size_t i = 0; i < a.size(); i++) d += (double)(a[i] - b[i]) * (a[i] - b[i]), s += (double)b[i] * b[i];
    m->sp_err = (float)sqrt(d / std::max(s, 1e-30));
}

// At layer il's routing (sc, order): the record of the guess made for it.
void spec_record(stbl_model *m, int il, int n, const std::vector<float> &sc, const std::vector<std::vector<int>> &order) {
    if (m->spec_log && m->sp2_layer[il & 1] == il) {  // the two-ahead guess made two layers back (the stream is past it)
        m->sp2_layer[il & 1] = -1;
        const int E = m->c.experts, K = m->c.topk;
        std::vector<float> st((size_t)n * E), gs((size_t)n * E);
        for (int j = 0; j < n; j++)
            for (int e = 0; e < E; e++) {
                st[(size_t)j * E + e] = m->sp_st2h[il & 1][(size_t)j * E + e] + m->L[il].bias_h[e];
                gs[(size_t)j * E + e] = m->sp_rh2[il & 1][(size_t)j * E + e] + m->L[il].bias_h[e];
            }
        const int hdr[6] = {il, n, m->pos, m->sp2_nmiss[il & 1], 0, 3};
        const float f[2] = {m->sp2_wfrac[il & 1], 0.f};
        fwrite(hdr, 4, 6, m->spec_log);
        fwrite(f, 4, 2, m->spec_log);
        for (int j = 0; j < n; j++) fwrite(order[j].data(), 4, K, m->spec_log);
        fwrite(m->sp2_cold[il & 1].data(), 1, E, m->spec_log);
        fwrite(st.data(), 4, (size_t)n * E, m->spec_log);
        fwrite(gs.data(), 4, (size_t)n * E, m->spec_log);
    }
    if (m->sp_layer != il) return;
    m->sp_layer = -1;
    const Cfg &c = m->c;
    const int E = c.experts, K = c.topk;
    std::vector<float> guess((size_t)n * E, 0.f);
    if (m->sp_ran) {
        float ms = 0;
        CK(cudaEventSynchronize(m->sp_t1));
        CK(cudaEventElapsedTime(&ms, m->sp_t0, m->sp_t1));
        m->sp_ms += ms, m->sp_runs++;
        if (m->spec == 2) m->sp_check[0]++, m->sp_check[1] += !memcmp(m->sp_rh, sc.data(), (size_t)n * E * 4);
        for (int j = 0; j < n; j++)
            for (int e = 0; e < E; e++) guess[(size_t)j * E + e] = m->sp_rh[(size_t)j * E + e] + m->L[il].bias_h[e];
    }
    if (!m->spec_log) return;
    const int hdr[6] = {il, n, m->pos, m->sp_nmiss, 0, m->spec};
    const float f[2] = {m->sp_wfrac, m->sp_err};
    fwrite(hdr, 4, 6, m->spec_log);
    fwrite(f, 4, 2, m->spec_log);
    for (int j = 0; j < n; j++) fwrite(order[j].data(), 4, K, m->spec_log);
    fwrite(m->sp_cold.data(), 1, E, m->spec_log);
    fwrite(m->sp_stale.data(), 4, (size_t)n * E, m->spec_log);
    fwrite(guess.data(), 4, (size_t)n * E, m->spec_log);
}

// ---- DSpark draft head ------------------------------------------------------------------------------
// The official forward_spec (model.py DSparkBlock / DSparkAttention / forward_head). The draft only
// steers which tokens get verified, so it follows the official arithmetic without the bit-for-bit care
// of the main forward. Every main position p leaves main_x_p = main_norm(main_proj(mean-of-hc attention
// inputs of the target layers)); each draft layer keeps a 128-slot window of kv_norm(wkv(main_x_p)).
// The window is filled lazily (ds_flush) so that positions a rollback drops never enter it.

constexpr int kDsBlock = 5, kDsNoise = 128799, kDsExperts = 128, kDsTopk = 3;
// STBL_DRAFT_EXT: a block of kDsExt positions (verify kDsExt + 1 <= kMaxPos); drafts past kDsBlock are accepted with
// sigmoid(1.15 conf - 0.1 + kDsExtBias): their confidence runs high (~/research/stblarge/d7a-2026-11-10: 0.97 said, 0.89 right).
constexpr int kDsExt = 7;
constexpr double kDsExtBias = -0.5;
constexpr int kDsTargets[3] = {37, 38, 39};

// Writes the draft windows for positions ds_pos .. pos - 1, which belong to the last forward.
void ds_flush(stbl_model *m) {
    if (!m->ds || m->ds_pos >= m->pos) return;
    const Cfg &c = m->c;
    const int j0 = m->ds_pos - m->batch_pos0, cnt = m->pos - m->ds_pos;
    if (j0 < 0) throw std::runtime_error("draft window has a gap");
    gemv_n(m, m->ds_proj, m->t0, m->mh + (size_t)j0 * 3 * c.dim, cnt, true);
    stbl_rms_norm(m->ds_mx, m->t0, m->ds_main_norm, cnt, c.dim, c.eps, m->st);
    for (Layer &l : m->D) {
        gemv_n(m, l.wkv, m->t0, m->ds_mx, cnt, true);
        stbl_rms_norm(m->kvs, m->t0, l.kv_norm, cnt, c.head_dim, c.eps, m->st);
        stbl_rope_n(m->kvs, c.head_dim, m->rope_plain + (size_t)m->ds_pos * c.rope, cnt, 1, c.head_dim, c.rope, 0, m->st);
        stbl_act_quant_fp8(m->kvs, cnt * c.head_dim, m->st);
        for (int j = 0; j < cnt; j++)
            CK(cudaMemcpyAsync(l.win_kv + (size_t)((m->ds_pos + j) % c.window) * c.head_dim, m->kvs + (size_t)j * c.head_dim,
                               (size_t)c.head_dim * 4, cudaMemcpyDeviceToDevice, m->st));
    }
    m->ds_pos = m->pos;
}

// Draft attention for the n-position block at positions r0 .. r0 + n - 1 (r0 = i + 1, or later for a relay): each
// query sees the window slots of positions <= i and the whole block.
void ds_attention(stbl_model *m, Layer &l, int i, int n, int r0, const float *x, float *out) {
    const Cfg &c = m->c;
    const size_t qd = (size_t)c.heads * c.head_dim;
    auto cs = [&](int j) { return m->rope_plain + (size_t)(r0 + j) * c.rope; };
    gemv_n(m, l.wq_a, m->t0, x, n, true);
    stbl_rms_norm(m->qr, m->t0, l.q_norm, n, c.q_rank, c.eps, m->st);
    gemv_n(m, l.wkv, m->t0, x, n, true, l.wq_a.type == DT_F8_E4M3);
    stbl_rms_norm(m->kvs, m->t0, l.kv_norm, n, c.head_dim, c.eps, m->st);
    stbl_rope_n(m->kvs, c.head_dim, cs(0), n, 1, c.head_dim, c.rope, 0, m->st);
    stbl_act_quant_fp8(m->kvs, n * c.head_dim, m->st);
    gemv_n(m, l.wq_b, m->q, m->qr, n, true);
    stbl_rope_n(m->q, qd, cs(0), n, c.heads, c.head_dim, c.rope, 0, m->st);
    std::vector<int> idx;
    for (int s = 0; s < std::min(c.window, i + 1); s++) idx.push_back(s);
    for (int j = 0; j < n; j++) idx.push_back(c.window + j);
    CK(cudaMemcpyAsync(m->attn_idx, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice, m->st));
    for (int j = 0; j < n; j++)
        stbl_sparse_attn(m->o + (size_t)j * qd, m->q + (size_t)j * qd, l.win_kv, c.window, m->kvs, m->attn_idx,
                         (int)idx.size(), l.sinks, c.heads, c.head_dim, (float)(1.0 / sqrt((double)c.head_dim)), m->st);
    CK(cudaStreamSynchronize(m->st));  // idx is a host vector
    stbl_rope_n(m->o, qd, cs(0), n, c.heads, c.head_dim, c.rope, 1, m->st);
    stbl_act_quant_fp8(m->o, n * (int)qd, m->st);
    wo_a_gemv(m, l, n);
    gemv_n(m, l.wo_b, out, m->low, n, true);
}

// Draft MoE: 128 experts, top 3, plus the shared expert.
void ds_moe(stbl_model *m, int L, int n, const float *x, float *out) {
    const Cfg &c = m->c;
    Layer &l = m->D[L];
    const int E = kDsExperts, K = kDsTopk;
    router_gemv(l, m->router, x, E, c.dim, n, m->st);
    stbl_sqrt_softplus(m->router, n * E, m->st);
    const std::vector<float> sc = to_host(m, m->router, n * E);
    stbl_act_quant_fp8_to(m->moe_xq, x, n * c.dim, m->st);
    const uint64_t up = l.exp_bytes[0], down = l.exp_bytes[0] + l.exp_bytes[1];
    std::vector<std::pair<int, int>> pairs;
    std::vector<std::vector<int>> order(n);
    std::vector<float> sum(n, 0.f);
    for (int j = 0; j < n; j++) {
        order[j] = top_k(sc.data() + (size_t)j * E, l.bias_h, E, K);
        for (int i = 0; i < K; i++) sum[j] += sc[(size_t)j * E + order[j][i]], pairs.emplace_back(j, i);
    }
    // grouped by expert (positions of the block often pick the same ones): each expert's weights are read
    // once for all its (position, rank) pairs, as moe() does
    std::vector<int> us;
    for (auto [j, i] : pairs)
        if (std::find(us.begin(), us.end(), order[j][i]) == us.end()) us.push_back(order[j][i]);
    // their slots: resident, or in the expert cache under layer c.layers + L, the missing ones read now (to_host above
    // synced the stream, so no queued kernel still reads a slot that a miss evicts)
    std::vector<const uint8_t *> ew(us.size());
    std::vector<char> zero(us.size(), 0);  // STBL_DS_NOWAIT: left out
    int nz = 0;
    if (m->ds_exp) {
        for (size_t u = 0; u < us.size(); u++) ew[u] = m->ds_exp + ((size_t)L * E + us[u]) * m->ec.slot_bytes;
    } else {
        const int il = c.layers + L;
        m->ds_tick++;  // STBL_DIRECT_SLOT: to_host synced the stream
        const uint64_t h0 = m->ec.hits, m0 = m->ec.misses;
        if (m->ds_nw_on && L < 3 && (m->ds_nowait >> L & 1)) {  // by the draft's snapshot only
            for (size_t u = 0; u < us.size(); u++) nz += zero[u] = !m->ds_have[(size_t)L * E + us[u]];
            if (m->ds_nowait_k > 0 && nz > m->ds_nowait_k) m->ds_nw[L][1] += nz, nz = 0, std::fill(zero.begin(), zero.end(), 0);
        }
        for (int e : us) {  // touched first so that a miss cannot evict one of them; use counts as moe() keeps them
            auto it = m->ec.where.find((uint64_t)il << 32 | (uint32_t)e);
            if (it != m->ec.where.end()) m->ec.lru.splice(m->ec.lru.begin(), m->ec.lru, it->second.second);
            if (it != m->ec.where.end() && m->dslot) m->ds_use[it->second.first] = m->ds_tick;
            if (m->ev_tail > 0) m->ev_freq[(size_t)il * c.experts + e] += exp((ev_clock(m) - m->ev_pos0) / m->ev_half);
        }
        std::vector<Piece> ps;
        std::vector<std::shared_ptr<PfJob>> pending(us.size());
        for (size_t u = 0; u < us.size(); u++)
            if (!zero[u]) expert(m, il, us[u], ps, &ew[u], &pending[u]);
        read_pieces(m, ps);
        for (auto &jb : pending) {
            if (!jb) continue;
            if (L < 3) m->ds_nw[L][4]++;
            while (jb->state.load() == 1) std::this_thread::yield();
            if (jb->state.load() == 4) read_pieces(m, jb->ps);
        }
        if (L < 3) m->ds_nw[L][3] += m->ec.misses - m0;
        m->ds_hits += m->ec.hits - h0, m->ds_misses += m->ec.misses - m0;  // apart from the main model's counts
        m->ec.hits = h0, m->ec.misses = m0;
        if (nz > 0) {  // STBL_DS_NOWAIT: the left-out experts are read in the background class, as a prefetch job (slots the
                       // kernels of this call read are skipped by take_slot)
            std::lock_guard<std::mutex> lk(m->pf_mu);
            for (size_t u = 0; u < us.size(); u++) {
                const uint64_t key = (uint64_t)il << 32 | (uint32_t)us[u];
                if (!zero[u] || resident(m, key)) continue;
                auto jb = std::make_shared<PfJob>();
                jb->layer = il, jb->e = us[u], jb->bg = true;
                jb->slot = take_slot(m);
                expert_pieces(m, il, us[u], m->ec.mem + (uint64_t)jb->slot * m->ec.slot_bytes, jb->ps);
                m->ec.lru.push_front(key);
                m->ec.where[key] = {jb->slot, m->ec.lru.begin()};
                m->pf_jobs[key] = jb;
                for (int pc = 0; pc < (int)jb->ps.size(); pc++) m->pf_bg.emplace_back(jb, pc);
                m->ds_nw[L][2]++;
            }
            m->ds_nw[L][0] += nz;
            m->ur->cv.notify_all();
        }
    }
    std::vector<int> cu;  // the experts computed
    std::vector<const uint8_t *> cw;
    for (size_t u = 0; u < us.size(); u++)
        if (!zero[u]) cu.push_back(us[u]), cw.push_back(ew[u]);
    if (nz > 0) CK(cudaMemsetAsync(m->moe_eo, 0, (size_t)n * K * c.dim * sizeof(float), m->st));  // the left-out pairs' rows
    for (size_t u0 = 0; u0 < cu.size(); u0 += kMxBatch / 2) {
        const int ne = (int)std::min<size_t>(kMxBatch / 2, cu.size() - u0);
        std::vector<const void *> w(2 * ne), wd(ne);
        std::vector<int> nc(2 * ne);
        std::vector<const float *> xs(2 * ne * 8), xd(ne * 8);
        std::vector<float *> y(2 * ne * 8), yd(ne * 8);
        std::vector<float> ws;
        int q = 0;
        for (int g = 0; g < ne; g++) {
            const uint8_t *we = cw[u0 + g];
            w[g] = we, w[ne + g] = we + up, wd[g] = we + down;
            int col = 0;
            for (auto [j, i] : pairs) {
                if (order[j][i] != cu[u0 + g]) continue;
                ws.push_back(sc[(size_t)j * E + order[j][i]] / (sum[j] + 1e-20f) * c.route_scale);
                xs[g * 8 + col] = xs[(ne + g) * 8 + col] = m->moe_xq + (size_t)j * c.dim;
                y[g * 8 + col] = m->moe_g + (size_t)q * c.inter, y[(ne + g) * 8 + col] = m->moe_u + (size_t)q * c.inter;
                xd[g * 8 + col] = m->moe_mid + (size_t)q * c.inter, yd[g * 8 + col] = m->moe_eo + ((size_t)j * K + i) * c.dim;
                col++, q++;
            }
            nc[g] = nc[ne + g] = col;
        }
        expert_gemv(m, w, nc.data(), xs.data(), y.data(), 2 * ne, c.inter, c.dim);
        for (int q0 = 0; q0 < q; q0 += kMxBatch) {
            const int cnt = std::min<int>(kMxBatch, q - q0);
            stbl_swiglu_batch(m->moe_mid + (size_t)q0 * c.inter, m->moe_g + (size_t)q0 * c.inter,
                              m->moe_u + (size_t)q0 * c.inter, ws.data() + q0, cnt, c.swiglu_limit, c.inter, m->st);
        }
        stbl_act_quant_fp8(m->moe_mid, q * c.inter, m->st);
        expert_gemv(m, wd, nc.data(), xd.data(), yd.data(), ne, c.dim, c.inter);
    }
    gemv_n(m, l.sh_w1, m->moe_g, x, n, true);
    gemv_n(m, l.sh_w3, m->moe_u, x, n, true, l.sh_w1.type == DT_F8_E4M3);
    stbl_swiglu(m->moe_mid, m->moe_g, m->moe_u, 1.f, c.swiglu_limit, n * c.inter, m->st);
    gemv_n(m, l.sh_w2, m->moe_out, m->moe_mid, n, true);
    stbl_moe_sum(out, m->moe_eo, m->moe_out, n, K, c.dim, m->st);
}

void ds_block(stbl_model *m, int L, int i, int n, int r0) {
    const Cfg &c = m->c;
    Layer &l = m->D[L];
    stbl_hc_mixes_n(m->pre_attn, m->post, m->comb, m->h, l.hc_fn[0], l.hc_scale[0], l.hc_base[0], c.hc, c.dim,
                    c.sinkhorn, c.eps, c.hc_eps, n, m->st);
    stbl_hc_pre_n(m->t0, m->h, m->pre_mix, c.hc, c.dim, n, m->st);
    stbl_rms_norm(m->xn, m->t0, l.norm[0], n, c.dim, c.eps, m->st);
    ds_attention(m, l, i, n, r0, m->xn, m->sub);
    stbl_hc_post_n(m->res, m->sub, m->h, m->post, m->comb, c.hc, c.dim, n, m->st);  // the new stream into the other buffer
    std::swap(m->h, m->res);
    stbl_hc_mixes_n(m->pre_ffn, m->post, m->comb, m->h, l.hc_fn[1], l.hc_scale[1], l.hc_base[1], c.hc, c.dim,
                    c.sinkhorn, c.eps, c.hc_eps, n, m->st);
    stbl_hc_pre_n(m->t0, m->h, m->pre_attn, c.hc, c.dim, n, m->st);
    stbl_rms_norm(m->xn, m->t0, l.norm[1], n, c.dim, c.eps, m->st);
    ds_moe(m, L, n, m->xn, m->sub);
    stbl_hc_post_n(m->res, m->sub, m->h, m->post, m->comb, c.hc, c.dim, n, m->st);  // the new stream into the other buffer
    std::swap(m->h, m->res);
    std::swap(m->pre_mix, m->pre_ffn);  // pre_ffn is written afresh before its next read
}

// run.py's --conf auto: verify seconds ~ a + s * positions, draft_s the draft's seconds.
struct DraftRule {
    double a, s, draft_s;
};
// STBL_CONF_MARGIN: P(draft right | the drafts before it right) = sigmoid(w0 conf + w1 + w2 margin), fitted on the
// rerank1 runs of en-essay, zh-story and en-chat (none in the speed suite; sim/conf_price_eval.py); kMgGate: see above.
constexpr double kMgW[3] = {0.736, -0.837, 0.387}, kMgGate = 4.0;

// Drafts the kDsBlock tokens after `token`, the greedy token following the last position. ids[k] is
// the guess for the position k + 1 after `token`; conf[k] its confidence logit. Returns kDsBlock; with a rule
// (STBL_DRAFT_LAZY), only the drafts the rule verifies, their count (the rest: ids -1, conf NaN past the deciding one).
// n (<= kMaxPos) other than kDsBlock: a longer block (more noise tokens); shift > 0: a relay, `token` taken to sit
// shift positions after the last position's successor (the window still ends at the last position).
int ds_draft(stbl_model *m, int token, int *ids, float *conf, const DraftRule *rule = nullptr, int n = kDsBlock,
             int shift = 0) {
    const Cfg &c = m->c;
    if (!m->ds) throw std::runtime_error("no draft head loaded (STBL_DSPARK)");
    if (m->pos < 2) throw std::runtime_error("draft needs at least two positions");
    if (token < 0 || token >= c.vocab) throw std::runtime_error("token out of range");
    using clk = std::chrono::steady_clock;
    const auto t_start = clk::now();
    auto since = [](clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); };
    trace_ev(m, 'd', 0, 0);
    ds_flush(m);
    const int i = m->pos - 1;
    if (n < 1 || n > kMaxPos || shift < 0) throw std::runtime_error("bad draft block");
    const size_t H = (size_t)c.hc * c.dim;
    const float one_hot[4] = {1.f, 0.f, 0.f, 0.f};
    int toks[kMaxPos];
    for (int j = 0; j < n; j++) toks[j] = j == 0 ? token : kDsNoise;
    embed_rows(m, toks, n);
    for (int j = 0; j < n; j++) {
        stbl_embed(m->h + j * H, m->embed, m->emb_fd >= 0 ? j : toks[j], c.dim, c.hc, m->st);
        CK(cudaMemcpyAsync(m->pre_mix + (size_t)j * c.hc, one_hot, sizeof(one_hot), cudaMemcpyHostToDevice, m->st));
    }
    m->ds_nw_on = m->ds_nowait && n == kDsBlock && !m->ds_exp && m->ur;
    if (m->ds_nw_on) {  // STBL_DS_NOWAIT: which draft experts count as cached is fixed here, before any block runs
        m->ds_nw_drafts++;
        m->ds_have.resize(m->D.size() * kDsExperts);
        for (size_t L = 0; L < m->D.size(); L++)
            for (int e = 0; e < kDsExperts; e++)
                m->ds_have[L * kDsExperts + e] = resident(m, (uint64_t)(c.layers + L) << 32 | (uint32_t)e);
    }
    for (int L = 0; L < (int)m->D.size(); L++) ds_block(m, L, i, n, i + 1 + shift);
    m->ds_nw_on = false;
    stbl_hc_pre_n(m->t0, m->h, m->pre_mix, c.hc, c.dim, n, m->st);
    stbl_rms_norm(m->xn, m->t0, m->ds_norm, n, c.dim, c.eps, m->st);
    auto head = [&] {
        if (m->ds_head8) {  // STBL_DS_HEAD8: drafts only steer the verification, so an FP8 head reading half the bytes will do
            stbl_act_quant_fp8_to(m->xq, m->xn, n * c.dim, m->st);
            stbl_gemv_fp8_n(m->logits, m->ds_head8, m->ds_head8_s, m->xq, c.vocab, c.dim, 0, n, m->st);
        } else if (m->ds_head6) {  // STBL_HEAD_MX6=2
            stbl_act_quant_fp8_to(m->xq, m->xn, n * c.dim, m->st);
            stbl_gemv_mx6_n(m->logits, m->ds_head6, m->xq, (size_t)c.dim, c.vocab, c.dim, n, m->st);
        } else {
            stbl_gemv_bf16_n(m->logits, m->head, m->xn, (size_t)c.dim, c.vocab, c.dim, 0, 0, n, m->st);
        }
    };
    if (!rule) head();
    const std::vector<float> xk = to_host(m, m->t0, n * c.dim);  // also completes the blocks (and the output head)
    trace_ev(m, 'h', 0, 0);
    const int R = 256;
    auto confidence = [&](int k, const float *emb) {  // draft k's: its block output and the markov embedding of the token before
        double s = 0;
        for (int d = 0; d < c.dim; d++) s += (double)m->ds_conf[d] * xk[(size_t)k * c.dim + d];
        for (int d = 0; d < R; d++) s += (double)m->ds_conf[c.dim + d] * emb[d];
        return (float)s;
    };
    if (rule) {  // drafts_to_verify step by step: its expected time per token falls to one minimum, so stop at the first rise
        m->dc_b = 0.9 * m->dc_b + 0.1 * since(t_start);
        m->round_t0 = t_start, m->round_open = true, m->fit_a = rule->a, m->fit_s = rule->s;
        for (int k = 0; k < n; k++) ids[k] = -1, conf[k] = NAN;
        stbl_embed(m->ds_emb, m->ds_mk_embd, token, R, 1, m->st);
        const bool mg = m->conf_margin;
        const double H = std::max(m->dc_hm - m->dc_m, 0.0), rate = m->rt_tok / m->rt_sec;
        auto score = [&](int nv, double tokens) {  // the rule minimises this over the draft count nv
            const double draft = m->conf_price ? m->dc_b + (nv ? H + nv * m->dc_m : 0.0) : rule->draft_s;
            const double sec = draft + rule->a + rule->s * (nv + 1);
            return m->conf_price == 2 ? rate * sec - tokens : sec / tokens;
        };
        auto p_right = [&](int k, float cf, double margin) {  // drafts past kDsBlock (STBL_DRAFT_EXT) with kDsExtBias
            const double ext = k < kDsBlock ? 0.0 : kDsExtBias;
            return 1 / (1 + exp(-((mg ? kMgW[0] * cf + kMgW[1] + kMgW[2] * margin : 1.15 * cf - 0.1) + ext)));
        };
        const int V = m->draft_vocab > 0 && m->ds_head8 ? std::min(m->draft_vocab, c.vocab) : c.vocab;  // rows scored
        float hv[256 + 2];  // host: the markov embedding of the newest draft, then its top two values
        int id[kMaxPos];
        std::copy_n(to_host(m, m->ds_emb, R).data(), R, hv);
        int steps = 0;  // STBL_HEAD_DUMP: drafts whose argmax ran
        // STBL_DS_SCREEN: logits hold the MXFP4 copy's scores until a position has too many candidates (then the full head)
        bool exact = !(m->ds_q4 && V == c.vocab);
        auto step = [&](int k) {  // draft k: (with the first, the output head,) markov bias, argmax and the next embedding
            const auto t0 = clk::now();
            steps++;
            if (k == 0 && V == c.vocab) {
                if (exact) head();
                else {
                    stbl_act_quant_fp8_to(m->xq, m->xn, n * c.dim, m->st);
                    const uint8_t *w4 = m->ds_q4, *s4 = m->ds_q4_s;
                    const float *xs[kMaxPos];
                    float *ys[kMaxPos];
                    for (int j = 0; j < n; j++) xs[j] = m->xq + (size_t)j * c.dim, ys[j] = m->logits + (size_t)j * V;
                    const void *wp = w4, *sp = s4;
                    stbl_gemv_mxfp4_cols_split(&wp, &sp, &n, xs, ys, 1, V, c.dim, m->st);
                    stbl_norm_ru(m->ds_xnorm, m->xq, n, c.dim, m->st);
                    if (m->ds_chk && m->ds_head6)  // STBL_DS_SCREEN=2: the full head too, to check every screened draft against
                        stbl_gemv_mx6_n(m->ds_chk, m->ds_head6, m->xq, (size_t)c.dim, V, c.dim, n, m->st);
                    else if (m->ds_chk)
                        stbl_gemv_fp8_n(m->ds_chk, m->ds_head8, m->ds_head8_s, m->xq, V, c.dim, 0, n, m->st);
                }
            }
            if (k == 0 && V < c.vocab) {  // STBL_DRAFT_VOCAB: logits [n][V]
                stbl_act_quant_fp8_to(m->xq, m->xn, n * c.dim, m->st);
                stbl_gemv_fp8_n(m->logits, m->ds_head8, m->ds_head8_s, m->xq, V, c.dim, 0, n, m->st);
            }
            stbl_gemv_bf16(m->ds_bias, m->ds_mk_head, m->ds_emb, c.vocab, R, 0, 0, m->st);
            auto pick = [&] {
                if (exact)
                    stbl_argmax2_add(m->ds_ids + k, m->ds_top2 + 2 * k, m->logits + (size_t)k * V, m->ds_bias, V, m->ds_pv,
                                     m->ds_pi, m->ds_pv2, m->st);
                else
                    stbl_ds_screen(m->ds_ids + k, m->ds_top2 + 2 * k, m->ds_cnt + k, m->logits + (size_t)k * V, m->ds_bias,
                                   m->ds_cb, m->ds_head6 ? m->ds_head6 : m->ds_head8, m->ds_head6 ? nullptr : m->ds_head8_s,
                                   m->xq + (size_t)k * c.dim, m->ds_xnorm + k,
                                   m->ds_screen_c, V, c.dim, kScreenCap, m->ds_scr, m->st);
                if (k + 1 < n) stbl_embed_dev(m->ds_emb, m->ds_mk_embd, m->ds_ids + k, R, m->st);
                CK(cudaMemcpyAsync(hv, m->ds_emb, R * 4, cudaMemcpyDeviceToHost, m->st));
                CK(cudaMemcpyAsync(hv + R, m->ds_top2 + 2 * k, 2 * 4, cudaMemcpyDeviceToHost, m->st));
                CK(cudaMemcpyAsync(id + k, m->ds_ids + k, 4, cudaMemcpyDeviceToHost, m->st));
            };
            pick();
            int cnt = 0, cid = 0;
            float cv[2];
            if (!exact) CK(cudaMemcpyAsync(&cnt, m->ds_cnt + k, 4, cudaMemcpyDeviceToHost, m->st));
            if (!exact && m->ds_chk) {
                stbl_argmax2_add(m->ds_chk_id, (float *)(m->ds_chk_id + 2), m->ds_chk + (size_t)k * V, m->ds_bias, V, m->ds_pv, m->ds_pi,
                                 m->ds_pv2, m->st);
                CK(cudaMemcpyAsync(&cid, m->ds_chk_id, 4, cudaMemcpyDeviceToHost, m->st));
                CK(cudaMemcpyAsync(cv, m->ds_chk_id + 2, 8, cudaMemcpyDeviceToHost, m->st));
            }
            CK(cudaStreamSynchronize(m->st));
            if (!exact) {
                m->dss_counts.push_back(cnt);
                if (m->ds_chk && cnt <= kScreenCap && (cid != id[k] || memcmp(cv, hv + R, 8))) m->dss_bad++;
                if (cnt > kScreenCap) {  // too many candidates: the full head from here on
                    m->dss_full++;
                    exact = true;
                    head();
                    pick();  // the bias is still that of draft k; the next embedding comes from the new id
                    CK(cudaStreamSynchronize(m->st));
                }
            }
            double &avg = k == 0 ? m->dc_hm : m->dc_m;
            avg = 0.9 * avg + 0.1 * since(t0);
        };
        double acc = 1, tokens = 1, best = score(0, tokens);
        int nv = 0;
        const uint64_t rd = m->conf_rounds;
        const int force = rd < m->conf_force.size() ? m->conf_force[rd] : -1;
        if (m->conf_log)
            fprintf(m->conf_log, "R %llu %d %d %.6f %.6f %.6f %.6f %.6f %.6f\n", (unsigned long long)rd, m->pos, n, rule->a, rule->s,
                    m->dc_b, H, m->dc_m, best);
        for (int k = 0; k < n; k++) {
            conf[k] = confidence(k, hv);
            if (force >= 0 ? k >= force : mg && k == 0 && !(score(1, 1 + p_right(0, conf[0], kMgGate)) < best)) break;  // not even then: skip the head
            if (mg) step(k);
            const double mgn = mg ? hv[R] - hv[R + 1] : 0.0, p = p_right(k, conf[k], mgn);
            acc *= p;
            tokens += acc;
            const double v = score(k + 1, tokens);
            if (m->conf_log) fprintf(m->conf_log, "k %d %.4f %.4f %.5f %.5f %.6f\n", k, conf[k], mgn, p, tokens, v);
            if (force < 0 && !(v < best)) break;
            best = v, nv = k + 1;
            if (!mg) step(k);
        }
        if (m->conf_log) fprintf(m->conf_log, "N %d\n", nv);
        std::copy(id, id + nv, ids);
        if (m->hd_draft) {  // STBL_HEAD_DUMP: {pos, token, n, nv, steps, ids[kMaxPos]}, xq [n][dim], xn [n][dim]
            int hdr[5 + kMaxPos] = {m->pos, token, n, nv, steps};
            for (int k = 0; k < kMaxPos; k++) hdr[5 + k] = k < n && k < steps ? id[k] : -1;
            stbl_act_quant_fp8_to(m->xq, m->xn, n * c.dim, m->st);
            const std::vector<float> q = to_host(m, m->xq, n * c.dim), x = to_host(m, m->xn, n * c.dim);
            fwrite(hdr, 4, 5 + kMaxPos, m->hd_draft);
            fwrite(q.data(), 4, q.size(), m->hd_draft);
            fwrite(x.data(), 4, x.size(), m->hd_draft);
            fflush(m->hd_draft);
        }
        trace_ev(m, 'e', 0, 0);
        m->ext_nv = nv;
        return nv;
    }
    if (m->dsguess > 0 || m->costlog) {  // STBL_DSGUESS / STBL_COSTLOG: every layer's router on the draft streams
        const int E = c.experts;
        m->dsg_pred.assign(c.layers, {});
        std::fill(m->cost_pred, m->cost_pred + kMaxPos, 0.f);
        for (int il = 0; il < c.layers; il++) {
            stbl_rms_norm(m->moe_xq, m->t0, m->L[il].norm[1], n, c.dim, c.eps, m->st);
            router_gemv(m->L[il], m->router2, m->moe_xq, E, c.dim, n, m->st);
            stbl_sqrt_softplus(m->router2, n * E, m->st);
            const std::vector<float> s = to_host(m, m->router2, n * E);
            for (int j = 0; j < n; j++) {
                const float *r = s.data() + (size_t)j * E;
                if (m->dsguess > 0) m->dsg_pred[il].push_back(top_k(r, m->L[il].bias_h, E, std::min(m->dsguess, E)));
                if (!m->costlog) continue;
                double mx = -1e30, sum = 0, exp_cold = 0;
                for (int e = 0; e < E; e++) mx = std::max(mx, 4.0 * (r[e] + m->L[il].bias_h[e]));
                std::vector<double> w(E);
                for (int e = 0; e < E; e++) sum += w[e] = exp(4.0 * (r[e] + m->L[il].bias_h[e]) - mx);
                for (int e = 0; e < E; e++)
                    if (!resident(m, (uint64_t)il << 32 | (uint32_t)e)) exp_cold += std::min(1.0, 6 * w[e] / sum);
                m->cost_pred[j] += (float)exp_cold;
            }
        }
        m->cost_ready = m->costlog != nullptr;
        std::fill(m->cost_act, m->cost_act + kMaxPos, 0);
    }
    for (int k = 0; k < n; k++) {  // on the device: the markov bias of the previous token, then argmax
        if (k == 0) stbl_embed(m->ds_emb, m->ds_mk_embd, token, R, 1, m->st);
        else stbl_embed_dev(m->ds_emb, m->ds_mk_embd, m->ds_ids + k - 1, R, m->st);
        CK(cudaMemcpyAsync(m->ds_embs + (size_t)k * R, m->ds_emb, R * 4, cudaMemcpyDeviceToDevice, m->st));
        stbl_gemv_bf16(m->ds_bias, m->ds_mk_head, m->ds_emb, c.vocab, R, 0, 0, m->st);
        stbl_argmax_add(m->ds_ids + k, m->logits + (size_t)k * c.vocab, m->ds_bias, c.vocab, m->ds_pv, m->ds_pi, m->st);
        if (m->draft_alt) {  // the runner-up of row k + bias, on the host
            const std::vector<float> row = to_host(m, m->logits + (size_t)k * c.vocab, c.vocab), b = to_host(m, m->ds_bias, c.vocab);
            int b1 = 0, b2 = -1;
            for (int v = 1; v < c.vocab; v++) {
                const float x = row[v] + b[v];
                if (x > row[b1] + b[b1]) b2 = b1, b1 = v;
                else if (b2 < 0 || x > row[b2] + b[b2]) b2 = v;
            }
            m->alt[k] = b2;
        }
        if (m->draft_topk) {  // STBL_DRAFT_TOPK: the top candidates of row k with and without the bias, on the host
            const std::vector<float> row = to_host(m, m->logits + (size_t)k * c.vocab, c.vocab), b = to_host(m, m->ds_bias, c.vocab);
            std::vector<float> rb(c.vocab);
            for (int v = 0; v < c.vocab; v++) rb[v] = row[v] + b[v];
            if (k == 0) {
                const int head[2] = {m->pos, token};
                fwrite(head, 4, 2, m->draft_topk);
            }
            for (int t = 0; t < 2; t++) {
                const std::vector<float> &x = t ? row : rb;
                const int K = t ? 64 : 16;
                std::vector<int> ix(c.vocab);
                for (int v = 0; v < c.vocab; v++) ix[v] = v;
                std::partial_sort(ix.begin(), ix.begin() + K, ix.end(), [&](int p, int q) { return x[p] > x[q]; });
                std::vector<float> val(K);
                for (int j = 0; j < K; j++) val[j] = x[ix[j]];
                fwrite(ix.data(), 4, K, m->draft_topk);
                fwrite(val.data(), 4, K, m->draft_topk);
            }
        }
    }
    std::vector<int> id(n);
    CK(cudaMemcpyAsync(id.data(), m->ds_ids, n * sizeof(int), cudaMemcpyDeviceToHost, m->st));
    const std::vector<float> emb = to_host(m, m->ds_embs, n * R);  // completes the copy above too
    for (int k = 0; k < n; k++) ids[k] = id[k], conf[k] = confidence(k, emb.data() + (size_t)k * R);
    trace_ev(m, 'e', 0, 0);
    return n;
}

void load_predictor(stbl_model *m, const std::string &path) {
    const Cfg &c = m->c;
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open STBL_PREDICTOR " + path);
    char magic[4];
    int h[6];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "STBP", 4) || fread(h, 4, 6, f) != 6 || h[0] != 1 ||
        h[1] != c.layers || h[2] < 1 || h[2] > 2 || h[3] < 1 || h[4] != c.dim || h[5] != c.experts) {
        fclose(f);
        throw std::runtime_error("bad STBL_PREDICTOR " + path);
    }
    Predictor &p = m->pr[h[2]];
    p.ahead = h[2], p.rank = h[3];
    p.alpha.assign(c.layers, 0.f);
    std::vector<float> U((size_t)c.layers * c.experts * p.rank, 0.f), V((size_t)c.layers * p.rank * c.dim, 0.f);
    bool ok = true;
    for (int t = p.ahead; t < c.layers && ok; t++) {
        float ab[2];
        ok = fread(ab, 4, 2, f) == 2 &&
             fread(V.data() + (size_t)t * p.rank * c.dim, 4, (size_t)p.rank * c.dim, f) == (size_t)p.rank * c.dim &&
             fread(U.data() + (size_t)t * c.experts * p.rank, 4, (size_t)c.experts * p.rank, f) == (size_t)c.experts * p.rank;
        p.alpha[t] = ab[0];
    }
    fclose(f);
    if (!ok) throw std::runtime_error("short STBL_PREDICTOR " + path);
    p.V = dalloc(V.size()), p.U = dalloc(U.size()), p.d = dalloc((size_t)kMaxPos * c.experts);
    CK(cudaMemcpy(p.V, V.data(), V.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(p.U, U.data(), U.size() * 4, cudaMemcpyHostToDevice));
}

// The routed experts in the checkpoint under `pre` (layers.L. / mtp.S.): gate w1, up w3, down w2, each FP4 codes
// (I8 [rows][cols / 2], value 2i in the low nibble) and E8M0 scales ([rows][cols / 32]) in one shard. A cache slot holds
// each as its codes, then its scales (STBL_MX_PACK=1: as 17-byte blocks, stbl_mxfp4_pack); returns the slot bytes.
uint64_t expert_srcs(const StDir &f, Layer &l, const std::string &pre, int experts) {
    const char *w[3] = {"w1", "w3", "w2"};
    for (int p = 0; p < 3; p++) {
        l.exp_src[p].resize(experts);
        for (int e = 0; e < experts; e++) {
            const std::string n = pre + "ffn.experts." + std::to_string(e) + "." + w[p];
            const StTensor *t = f.tensor(n + ".weight"), *s = f.tensor(n + ".scale");
            if (!t || !s || t->type != DT_I8 || s->type != DT_F8_E8M0 || t->nbytes != s->nbytes * 16 ||
                t->shard != s->shard || (e && s->nbytes * 17 != l.exp_bytes[p]))
                throw std::runtime_error("unexpected expert tensor " + n);
            l.exp_src[p][e] = {t->shard, t->offset, s->offset};
            l.exp_bytes[p] = s->nbytes * 17;
        }
    }
    return l.exp_bytes[0] + l.exp_bytes[1] + l.exp_bytes[2];
}

// STBL_HEAD_MX6 at least `level`: the MXFP6 copy of the output head (made once; false when off or the shape is not covered).
bool head6_make(stbl_model *m, int level) {
    const Cfg &c = m->c;
    const char *e = getenv("STBL_HEAD_MX6");
    if ((e && e[0] ? atoi(e) : 2) < level || c.dim % 512) return false;
    if (!m->head6) {
        CK(cudaMalloc(&m->head6, stbl_mx6_bytes(c.vocab, c.dim)));
        stbl_quant_mx6(m->head6, m->head, c.vocab, c.dim, m->st);
    }
    return true;
}

void load_dspark(stbl_model *m, uint64_t slot) {
    const StDir &f = m->f;
    const Cfg &c = m->c;
    m->D.resize(3);
    const char *res = getenv("STBL_DRAFT_RESIDENT");  // 1: the routed experts resident; else read into the expert cache
    if (res && res[0] && atoi(res)) CK(cudaMalloc(&m->ds_exp, (size_t)3 * kDsExperts * slot));
    for (int s = 0; s < 3; s++) {
        Layer &l = m->D[s];
        const std::string b = "mtp." + std::to_string(s) + ".";
        const char *site[2] = {"attn", "ffn"};
        for (int k = 0; k < 2; k++) {
            l.hc_fn[k] = upload_f32(f, b + "hc_" + site[k] + "_fn");
            l.hc_scale[k] = upload_f32(f, b + "hc_" + site[k] + "_scale");
            l.hc_base[k] = upload_f32(f, b + "hc_" + site[k] + "_base");
            l.norm[k] = upload_f32(f, b + site[k] + "_norm.weight");
        }
        l.sinks = upload_f32(f, b + "attn.attn_sink");
        l.q_norm = upload_f32(f, b + "attn.q_norm.weight");
        l.kv_norm = upload_f32(f, b + "attn.kv_norm.weight");
        l.wq_a = load_linear(f, b + "attn.wq_a");
        l.wq_b = load_linear(f, b + "attn.wq_b");
        l.wkv = load_linear(f, b + "attn.wkv");
        load_wo_a(l, f, b + "attn.wo_a");
        l.wo_b = load_linear(f, b + "attn.wo_b");
        gate_bf16(l, f, b + "ffn.gate.weight", kDsExperts, c.dim);
        l.bias_h = host_f32(f, b + "ffn.gate.bias");
        if ((int)l.bias_h.size() != kDsExperts) throw std::runtime_error("unexpected draft expert count");
        l.sh_w1 = load_linear(f, b + "ffn.shared_experts.w1");
        l.sh_w3 = load_linear(f, b + "ffn.shared_experts.w3");
        l.sh_w2 = load_linear(f, b + "ffn.shared_experts.w2");
        expert_srcs(f, l, b, kDsExperts);
        for (int p = 0; p < 3; p++)
            if (l.exp_bytes[p] != m->L[0].exp_bytes[p]) throw std::runtime_error("draft experts differ in size");
        l.win_kv = dalloc((size_t)c.window * c.head_dim);
        if (!m->ds_exp) continue;
        uint8_t *raw;  // one part's codes and scales, repacked into the slot
        CK(cudaMalloc(&raw, l.exp_bytes[0] / 17 * 16 + l.exp_bytes[0] / 17));
        uint64_t at = 0;
        for (int p = 0; p < 3; p++) {
            const uint64_t blocks = l.exp_bytes[p] / 17;
            for (int x = 0; x < kDsExperts; x++) {
                const Layer::ExpSrc &src = l.exp_src[p][x];
                if (m->mx_split) {  // as read
                    uint8_t *dst = m->ds_exp + ((size_t)s * kDsExperts + x) * slot + at;
                    CK(cudaMemcpy(dst, f.map[src.shard] + src.w, blocks * 16, cudaMemcpyHostToDevice));
                    CK(cudaMemcpy(dst + blocks * 16, f.map[src.shard] + src.s, blocks, cudaMemcpyHostToDevice));
                    continue;
                }
                CK(cudaMemcpy(raw, f.map[src.shard] + src.w, blocks * 16, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(raw + blocks * 16, f.map[src.shard] + src.s, blocks, cudaMemcpyHostToDevice));
                if (stbl_mxfp4_pack(m->ds_exp + ((size_t)s * kDsExperts + x) * slot + at, raw, raw + blocks * 16, blocks, 0) != 0)
                    throw std::runtime_error("draft expert repacking failed");
            }
            at += l.exp_bytes[p];
        }
        CK(cudaDeviceSynchronize());
        CK(cudaFree(raw));
    }
    m->ds_proj = load_linear(f, "mtp.0.main_proj");
    m->ds_main_norm = upload_f32(f, "mtp.0.main_norm.weight");
    m->ds_norm = upload_f32(f, "mtp.2.norm.weight");
    m->ds_mk_embd = upload(f, need(f, "mtp.2.markov_head.embed.weight"));
    m->ds_mk_head = upload(f, need(f, "mtp.2.markov_head.head.weight"));
    m->ds_conf = host_f32(f, "mtp.2.confidence_head.proj.weight");
    if (m->ds_conf.size() != (size_t)c.dim + 256) throw std::runtime_error("unexpected draft confidence head");
    m->mh = dalloc((size_t)kMaxPos * 3 * c.dim);
    m->ds_mx = dalloc((size_t)kMaxPos * c.dim);
    m->ds_emb = dalloc(256);
    m->ds_bias = dalloc(c.vocab);
    m->ds_embs = dalloc((size_t)kMaxPos * 256), m->ds_pv = dalloc(256), m->ds_pv2 = dalloc(256);
    m->ds_top2 = dalloc(2 * kMaxPos);
    CK(cudaMalloc(&m->ds_ids, kMaxPos * sizeof(int)));
    CK(cudaMalloc(&m->ds_pi, 256 * sizeof(int)));
    if (const char *h8 = getenv("STBL_DS_HEAD8"); !h8 || !h8[0] || atoi(h8)) {  // the draft's output head in FP8 (=0: BF16)
        if (head6_make(m, 2)) {  // STBL_HEAD_MX6=2: MXFP6 instead
            m->ds_head6 = m->head6;
        } else {
            CK(cudaMalloc(&m->ds_head8, (size_t)c.vocab * c.dim));
            CK(cudaMalloc(&m->ds_head8_s, (size_t)c.vocab / 32 * (c.dim / 32)));
            stbl_quant_fp8_tiles(m->ds_head8, m->ds_head8_s, m->head, c.vocab, c.dim, m->st);
        }
        CK(cudaStreamSynchronize(m->st));
        // STBL_DS_SCREEN=1: the drafts' head scored by an MXFP4 copy of the FP8 copy, exact (FP8) on the rows within
        // STBL_DS_SCREEN_C (default 0.1) times their error bound of the top two; =2 also counts the drafts where the full
        // FP8 head picks otherwise
        const char *dse = getenv("STBL_DS_SCREEN");
        if (const int ds = dse && dse[0] ? atoi(dse) : 1; ds) {
            if (const char *sc = getenv("STBL_DS_SCREEN_C"); sc && sc[0]) m->ds_screen_c = (float)atof(sc);
            CK(cudaMalloc(&m->ds_q4, (size_t)c.vocab * c.dim / 2));
            CK(cudaMalloc(&m->ds_q4_s, (size_t)c.vocab * (c.dim / 32)));
            m->ds_cb = dalloc(c.vocab), m->ds_xnorm = dalloc(kMaxPos);
            CK(cudaMalloc(&m->ds_scr, stbl_ds_screen_scratch(kScreenCap)));
            CK(cudaMalloc(&m->ds_cnt, kMaxPos * sizeof(int)));
            const void *hq = m->ds_head6 ? (const void *)m->ds_head6 : m->ds_head8, *hs = m->ds_head6 ? nullptr : m->ds_head8_s;
            stbl_quant_mx4(m->ds_q4, m->ds_q4_s, hq, hs, c.vocab, c.dim, m->st);
            stbl_ds_bound(m->ds_cb, hq, hs, m->ds_q4, m->ds_q4_s, c.vocab, c.dim, m->st);
            if (ds == 2) {
                m->ds_chk = dalloc((size_t)kMaxPos * c.vocab);
                CK(cudaMalloc(&m->ds_chk_id, 4 * sizeof(int)));
            }
            CK(cudaStreamSynchronize(m->st));
        }
    }
    m->ds = true;
}

// ---- block / forward ---------------------------------------------------------------------------------

// The front half of a layer, up to the router scores and the shared expert; it leaves h / pre_mix as the next
// layer reads them (the back half's hc_post writes the buffer that becomes h).
// STBL_GRAPH: queues f's work on m->st as a CUDA graph, captured from f on the second call with this key (the first
// runs f plainly, so its kernels are loaded before any capture; f may only queue work on m->st). Plain forwards run f.
template <class F>
void graph_part(stbl_model *m, uint64_t key, F &&f) {
    if (!m->graph_now) return f();
    auto it = m->gexec.find(key);
    if (it == m->gexec.end()) {
        m->gexec.emplace(key, nullptr);
        return f();
    }
    if (!it->second) {
        cudaGraph_t g;
        cudaGraphExec_t e;
        CK(cudaStreamBeginCapture(m->st, cudaStreamCaptureModeThreadLocal));
        m->capturing = true;
        f();
        m->capturing = false;
        CK(cudaStreamEndCapture(m->st, &g));
        CK(cudaGraphInstantiate(&e, g, 0));
        CK(cudaGraphDestroy(g));
        it->second = e;
    }
    CK(cudaGraphLaunch(it->second, m->st));
}

// A layer's stretch `part` for n positions under the current buffer assignment (pre_mix / pre_ffn alternate).
uint64_t gkey(const stbl_model *m, int il, int n, int part) {
    return (((uint64_t)il * 16 + n) * 2 + part) * 4 + (m->pre_mix == m->pre_mix0) * 2 + (m->h == m->h0);
}

void block_front(stbl_model *m, int il, int n) {
    const Cfg &c = m->c;
    Layer &l = m->L[il];
    graph_part(m, gkey(m, il, n, 0), [&] {
        bool f0 = (m->fuse & 1) && !(m->fuse_skip & 1) && !m->dump_attn && l.wq_a.type == DT_F8_E4M3;
        const bool rd = f0 && m->hc_fuse && !(m->fuse_skip & 64) &&
                        ride_set(m, n, m->pre_attn, m->h, l.hc_fn[0], l.hc_scale[0], l.hc_base[0]);
        const bool hf = !rd && f0 && m->hc_fuse && !(m->fuse_skip & 64) &&
                        stbl_hc_fused(m->pre_attn, m->post, m->comb, m->xn, m->xq, m->t0, m->h, l.hc_fn[0], l.hc_scale[0], l.hc_base[0],
                                      m->pre_mix, l.norm[0], c.hc, c.dim, c.sinkhorn, c.eps, c.hc_eps, n, m->st);
        if (!hf && !rd)
            stbl_hc_mixes_n(m->pre_attn, m->post, m->comb, m->h, l.hc_fn[0], l.hc_scale[0], l.hc_base[0], c.hc, c.dim,
                            c.sinkhorn, c.eps, c.hc_eps, n, m->st);
        if (hf) {
        } else if (f0 && (m->fuse_skip & 64)) {  // (debug) hc_pre on its own, then norm + quantization
            stbl_hc_pre_n(m->t0, m->h, m->pre_mix, c.hc, c.dim, n, m->st);
            if (!stbl_norm_q(m->xn, m->xq, m->t0, l.norm[0], n, c.dim, c.eps, nullptr, nullptr, 0, m->st))
                throw std::runtime_error("STBL_FUSE: norm shape not covered");
        } else if (f0) {
            f0 = stbl_hc_pre_norm(m->xn, m->xq, m->t0, m->h, m->pre_mix, l.norm[0], c.hc, c.dim, c.eps, n, m->st);
        }
        if (!f0) stbl_hc_pre_n(m->t0, m->h, m->pre_mix, c.hc, c.dim, n, m->st);
        if (m->dump_attn) {
            const int hdr[3] = {il, n, m->pos};
            fwrite(hdr, 4, 3, m->dump_attn);
            const std::vector<float> th = to_host(m, m->t0, n * c.dim);
            std::vector<uint16_t> tb(th.size());
            for (size_t i = 0; i < th.size(); i++) {
                uint32_t u;
                memcpy(&u, &th[i], 4);
                tb[i] = (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
            }
            fwrite(tb.data(), 2, tb.size(), m->dump_attn);
        }
        if (!f0) stbl_rms_norm(m->xn, m->t0, l.norm[0], n, c.dim, c.eps, m->st);
        mark(m, T_ATTN);
        m->xq_attn = f0;
        attention(m, il, m->xn, m->sub, n, 0);
        m->xq_attn = false;
    });
    attention(m, il, m->xn, m->sub, n, 1);
    if (il == 0) m->or_base = m->or_next, m->or_next += (size_t)c.layers * n * c.topk;
    // the new stream goes into res (the back half's input), the back half's output into h
    m->lens_now[il & 1] = m->lens && m->ahead > 0 && il + 1 < c.layers;  // STBL_LENS: moe_front queues the lens
    graph_part(m, gkey(m, il, n, 1), [&] {
        attention(m, il, m->xn, m->sub, n, 2);
        mark(m, T_HC);
        stbl_hc_post_n(m->res, m->sub, m->h, m->post, m->comb, c.hc, c.dim, n, m->st);
        const bool xe = moe_xq_early(m, l);
        const bool fn = ((m->fuse & 1) && !(m->fuse_skip & 32)) || xe;
        const bool rd = fn && m->hc_fuse && !(m->fuse_skip & 64) &&
                        ride_set(m, n, m->pre_ffn, m->res, l.hc_fn[1], l.hc_scale[1], l.hc_base[1]);
        const bool hf = !rd && fn && m->hc_fuse && !(m->fuse_skip & 64) &&
                        stbl_hc_fused(m->pre_ffn, m->post, m->comb, m->xn, xe ? m->moe_xq : nullptr, m->t0, m->res, l.hc_fn[1],
                                      l.hc_scale[1], l.hc_base[1], m->pre_attn, l.norm[1], c.hc, c.dim, c.sinkhorn, c.eps, c.hc_eps, n, m->st);
        if (!hf && !rd)
            stbl_hc_mixes_n(m->pre_ffn, m->post, m->comb, m->res, l.hc_fn[1], l.hc_scale[1], l.hc_base[1], c.hc, c.dim,
                            c.sinkhorn, c.eps, c.hc_eps, n, m->st);
        if (fn && (m->fuse_skip & 64)) stbl_hc_pre_n(m->t0, m->res, m->pre_attn, c.hc, c.dim, n, m->st);
        if (hf) {
        } else if (!fn || ((m->fuse_skip & 64) ? !stbl_norm_q(m->xn, xe ? m->moe_xq : nullptr, m->t0, l.norm[1], n, c.dim, c.eps, nullptr, nullptr, 0, m->st)
                                      : !stbl_hc_pre_norm(m->xn, xe ? m->moe_xq : nullptr, m->t0, m->res, m->pre_attn, l.norm[1], c.hc, c.dim, c.eps, n, m->st))) {
            if (xe) throw std::runtime_error("STBL_FUSE: ffn norm shape not covered");
            stbl_hc_pre_n(m->t0, m->res, m->pre_attn, c.hc, c.dim, n, m->st);
            stbl_rms_norm(m->xn, m->t0, l.norm[1], n, c.dim, c.eps, m->st);
        }
        moe_front(m, il, m->xn, n, m->res);
    });
    m->b_in = m->res, m->b_out = m->h;
    std::swap(m->pre_mix, m->pre_ffn);  // pre_ffn is written afresh before its next read
}

void block_back(stbl_model *m, int il, int n) {
    const Cfg &c = m->c;
    moe(m, il, m->xn, m->sub, n);
    stbl_hc_post_n(m->b_out, m->sub, m->b_in, m->post, m->comb, c.hc, c.dim, n, m->st);
}

// Positions pos .. pos + n - 1 with tokens[0..n): logits_out (if given) gets [n][vocab], next[j] the
// greedy token after position j.
void forward(stbl_model *m, const int *tokens, int n, float *logits_out, int *next) {
    const Cfg &c = m->c;
    if (n < 1 || n > kMaxPos) throw std::runtime_error("bad position count");
    if (m->pos + n > m->ctx) throw std::runtime_error("context full");
    for (int j = 0; j < n; j++)
        if (tokens[j] < 0 || tokens[j] >= c.vocab) throw std::runtime_error("token out of range");
    if (m->timing == 2) m->tev_n = 0, mark(m, T_HC);
    trace_ev(m, 'F', n, m->pos);
    ds_flush(m);  // the previous forward's kept positions, before mh is overwritten
    m->batch_pos0 = m->pos, m->batch_n = n;
    m->undo.clear(), m->undo_used = 0;
    for (int j = 0; j < n; j++) m->history.push_back((int64_t)m->token_map[tokens[j]]);
    if (!m->eur && !m->eng_layers.empty()) m->eng_read = std::async(std::launch::async, read_engram, m, n);
    else if (m->eur && m->L[0].engram >= 0) read_engram(m, n);
    const size_t H = (size_t)c.hc * c.dim;
    const float one_hot[4] = {1.f, 0.f, 0.f, 0.f};
    embed_rows(m, tokens, n);
    for (int j = 0; j < n; j++) {
        stbl_embed(m->h + j * H, m->embed, m->emb_fd >= 0 ? j : tokens[j], c.dim, c.hc, m->st);
        CK(cudaMemcpyAsync(m->pre_mix + (size_t)j * c.hc, one_hot, sizeof(one_hot), cudaMemcpyHostToDevice, m->st));
    }
    // Early fronts (not with timing, dumps or the host candidate path, which sync the stream; STBL_IDX_BATCH has none):
    // layer il + 1's front half is queued on s2 before layer il's back half, so its launches overlap the host's waits
    // for routing and reads; the flag keeps the GPU order of the plain sequence.
    const bool host_cand = !(m->idx_batch && m->attn_batch) && c.cand_layer >= 0 && m->pos + n > (int64_t)c.cand_blocks * c.cand_block;
    const bool early = m->early_on && !m->timing && !m->dump && !m->dump_attn && !host_cand;
    cudaStream_t main = m->st, front = early ? m->s2 : m->st;
    m->graph_now = m->graphs && !early && !m->timing && !m->dump_attn;
    m->fuse_xq = (m->fuse & 2) && !early && c.dim % 256 == 0;
    if (m->graph_now) CU(cuStreamWriteValue32((CUstream)m->st, m->d_pos, (uint32_t)m->pos, CU_STREAM_WRITE_VALUE_DEFAULT));
    if (early) {
        CK(cudaEventRecord(m->front_ev[1], main));
        CK(cudaStreamWaitEvent(front, m->front_ev[1]));
    }
    if (m->etrace) fprintf(stderr, "early: forward pos %d n %d early %d tick %u\n", m->pos, n, (int)early, m->tick);
    auto run_front = [&](int il) {
        if (m->etrace) fprintf(stderr, "early: front %d\n", il);
        m->st = front;
        if (early && il > 0) CU(cuStreamWaitValue32((CUstream)front, m->flag, m->tick + il, CU_STREAM_WAIT_VALUE_GEQ));
        if (m->L[il].engram >= 0) engram(m, il, n);
        for (int t = 0; m->ds && t < 3; t++)  // the draft head reads the attention input of its target layers
            if (il == kDsTargets[t])
                for (int j = 0; j < n; j++) stbl_hc_mean(m->mh + ((size_t)j * 3 + t) * c.dim, m->h + j * H, c.hc, c.dim, m->st);
        block_front(m, il, n);
        if (early) CK(cudaEventRecord(m->front_ev[il & 1], front));
        m->st = main;
    };
    run_front(0);
    // STBL_ENGRAM_URING: submitting the reads keeps the host busy for a while (page cache lookups, the misses sent to
    // the drive), so unless layer 0 has Engram it runs once layer 0's front half is queued
    if (m->eur && m->L[0].engram < 0) read_engram(m, n);
    for (int il = 0; il < c.layers; il++) {
        if (early && il + 1 < c.layers) run_front(il + 1);
        if (early) CK(cudaStreamWaitEvent(main, m->front_ev[il & 1]));
        if (m->etrace) fprintf(stderr, "early: back %d\n", il);
        block_back(m, il, n);
        if (early) CU(cuStreamWriteValue32((CUstream)main, m->flag, m->tick + il + 1, CU_STREAM_WRITE_VALUE_DEFAULT));
        else if (il + 1 < c.layers) run_front(il + 1);
        if (m->dump && n == 1) {
            std::vector<float> h = to_host(m, m->h, (int)H);
            fwrite(h.data(), 4, h.size(), m->dump);
        }
    }
    m->tick += c.layers;
    m->graph_now = false;
    m->fuse_xq = false;
    mark(m, T_HEAD);
    if (!(m->fuse & 1) || (m->fuse_skip & 32) || !stbl_hc_pre_norm(m->xn, nullptr, m->t0, m->h, m->pre_mix, m->out_norm, c.hc, c.dim, c.eps, n, m->st)) {
        stbl_hc_pre_n(m->t0, m->h, m->pre_mix, c.hc, c.dim, n, m->st);
        stbl_rms_norm(m->xn, m->t0, m->out_norm, n, c.dim, c.eps, m->st);
    }
    const bool screen = m->head_screen == 2 || (m->head_screen == 1 && !logits_out);
    int hs[kMaxPos][4];
    bool full = !screen;
    if (screen) {  // STBL_HEAD_SCREEN
        if (m->head6) stbl_gemv_mx6_n(m->logits, m->head6, m->xn, (size_t)c.dim, c.vocab, c.dim, n, m->st);
        else stbl_gemv_fp8w_n(m->logits, m->head8, m->head8_s, m->xn, (size_t)c.dim, c.vocab, c.dim, 0, 0, n, m->st);
        stbl_head_screen(m->hs_dev, m->logits, m->hs_c, m->head, m->xn, c.vocab, c.dim, n, kScreenCap, m->hs_scr, m->st);
        CK(cudaMemcpyAsync(hs, m->hs_dev, sizeof(int) * 4 * n, cudaMemcpyDeviceToHost, m->st));
        CK(cudaStreamSynchronize(m->st));  // also completes the stream (one_hot)
        for (int j = 0; j < n; j++) {
            m->hs_counts.push_back(hs[j][1]);
            if (hs[j][1] < 1 || hs[j][1] > kScreenCap) full = true;
        }
        if (full) m->hs_fallback++;
        if (m->head_screen == 2) full = true;
        if (m->hd_main) {  // STBL_HEAD_DUMP: {pos, n, (row, count) [kMaxPos]}, xn [n][dim]
            int hdr[2 + 2 * kMaxPos] = {m->pos, n};
            for (int j = 0; j < n; j++) hdr[2 + 2 * j] = hs[j][0], hdr[3 + 2 * j] = hs[j][1];
            const std::vector<float> x = to_host(m, m->xn, n * c.dim);
            fwrite(hdr, 4, 2 + 2 * kMaxPos, m->hd_main);
            fwrite(x.data(), 4, x.size(), m->hd_main);
            fflush(m->hd_main);
        }
    }
    std::vector<float> lg;
    if (full) {
        stbl_gemv_bf16_n(m->logits, m->head, m->xn, (size_t)c.dim, c.vocab, c.dim, 0, 0, n, m->st);
        lg = to_host(m, m->logits, n * c.vocab);  // also completes the stream (one_hot)
    }
    mark(m, T_HC);
    if (m->timing == 2) {
        CK(cudaEventSynchronize(m->tev[m->tev_n - 1]));
        for (size_t i = 0; i + 1 < m->tev_n; i++) {
            float ms;
            CK(cudaEventElapsedTime(&ms, m->tev[i], m->tev[i + 1]));
            m->tsum[m->tev_cat[i]] += ms / 1000;
        }
        m->tev_n = 0;
    }
    if (m->cost_ready && n > 1) {
        for (int j = 0; j < n; j++) fprintf(m->costlog, "%d %d %.3f %d\n", j, n, m->cost_pred[j], m->cost_act[j]);
        m->cost_ready = false;
    }
    m->pos += n;
    if (logits_out) memcpy(logits_out, lg.data(), lg.size() * 4);
    m->top1_n = screen && m->head_screen == 1 ? n : -1;
    for (int j = 0; j < n; j++) {
        if (!full) {
            next[j] = hs[j][0];
            memcpy(&m->top1[j], &hs[j][2], 4);
            continue;
        }
        const float *row = lg.data() + (size_t)j * c.vocab;
        next[j] = (int)(std::max_element(row, row + c.vocab) - row);
        if (!screen) continue;
        if (m->head_screen == 1) m->top1[j] = row[next[j]];
        else if (hs[j][1] >= 1 && hs[j][1] <= kScreenCap && (hs[j][0] != next[j] || memcmp(&row[next[j]], &hs[j][2], 4))) m->hs_bad++;
    }
}

// STBL_HEAD_SCREEN: the FP8 copy of the output head (the draft's if loaded), or with STBL_HEAD_MX6 an MXFP6 copy, and
// each row's bound.
void head_screen_init(stbl_model *m) {
    const Cfg &c = m->c;
    m->hs_c = dalloc(c.vocab);
    if (head6_make(m, 1)) {
        stbl_head_bound_mx6(m->hs_c, m->head, m->head6, c.vocab, c.dim, m->st);
    } else if (m->ds_head8) {
        m->head8 = m->ds_head8, m->head8_s = m->ds_head8_s;
    } else {
        CK(cudaMalloc(&m->head8, (size_t)c.vocab * c.dim));
        CK(cudaMalloc(&m->head8_s, (size_t)c.vocab / 32 * (c.dim / 32)));
        stbl_quant_fp8_tiles(m->head8, m->head8_s, m->head, c.vocab, c.dim, m->st);
    }
    if (!m->head6) stbl_head_bound(m->hs_c, m->head, m->head8, m->head8_s, c.vocab, c.dim, m->st);
    CK(cudaMalloc(&m->hs_scr, stbl_head_screen_scratch(kMaxPos, kScreenCap)));
    CK(cudaMalloc(&m->hs_dev, kMaxPos * 4 * sizeof(int)));
    CK(cudaStreamSynchronize(m->st));
}

// Keeps the first `keep` positions of the last forward and drops the rest.
void rollback(stbl_model *m, int keep) {
    if (keep < 0 || keep > m->batch_n) throw std::runtime_error("bad rollback");
    if (keep < m->batch_n && m->batch_n > 1) {
        for (auto it = m->undo.rbegin(); it != m->undo.rend(); ++it)
            if (it->j >= keep) CK(cudaMemcpyAsync(it->dst, it->saved, it->n * 4, cudaMemcpyDeviceToDevice, m->st));
        CK(cudaStreamSynchronize(m->st));
    }
    m->pos = m->batch_pos0 + keep;
    m->history.resize(m->pos);
    m->batch_n = keep;
    m->undo.clear(), m->undo_used = 0;
}

#include "prefill.cuh"

void load(stbl_model *m, const char *path, int ctx, int slots) {
    // early fronts need eager module loading: a kernel's first launch under lazy loading waits for the device,
    // and a front half queued behind the flag never finishes before the back half that launches it
    setenv("CUDA_MODULE_LOADING", "EAGER", 0);
    // and a stream of its own per hardware queue: a front half waiting on s2 must not hold up the read copies
    // of a stream that would share its queue (18+ streams with the io_uring copy streams; 8 queues by default)
    setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32", 0);
    std::string e;
    std::string dir = path;
    while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
    if (!m->f.open(dir, e)) throw std::runtime_error(e);
    const StDir &f = m->f;
    CkptMeta g;  // config.json and the Engram layout (ckpt_meta.py)
    if (!g.open(dir, e)) throw std::runtime_error(e);
    Cfg &c = m->c;
    if (const char *mp = getenv("STBL_MX_PACK"); mp && mp[0]) m->mx_split = !atoi(mp);
    c.vocab = g.u32("vocab_size");
    c.dim = g.u32("hidden_size");
    c.inter = g.u32("moe_intermediate_size");
    c.layers = g.u32("num_hidden_layers");
    c.heads = g.u32("num_attention_heads");
    c.head_dim = g.u32("head_dim");
    c.rope = g.u32("qk_rope_head_dim");
    c.q_rank = g.u32("q_lora_rank");
    c.o_rank = g.u32("o_lora_rank");
    c.o_groups = g.u32("o_groups");
    c.experts = g.u32("n_routed_experts");
    c.topk = g.u32("num_experts_per_tok");
    c.window = g.u32("sliding_window");
    c.ih = g.u32("index_n_heads");
    c.idim = g.u32("index_head_dim");
    c.index_topk = g.u32("index_topk");
    c.cand_layer = (int)g.u32("candidate_source_layer_id");
    c.cand_blocks = g.u32("candidate_topk_blocks");
    c.cand_block = g.u32("candidate_block_size");
    c.hc = g.u32("hc_mult");
    c.sinkhorn = g.u32("hc_sinkhorn_iters");
    c.eps = g.f32("rms_norm_eps");
    c.hc_eps = g.f32("hc_eps");
    c.swiglu_limit = g.f32("swiglu_limit");
    c.route_scale = g.f32("routed_scaling_factor");
    for (uint64_t v : g.uints("compress_ratios")) c.ratio.push_back((int)v);
    for (uint64_t v : g.uints("kv_source_layer_ids")) c.kv_source.push_back((int)v);
    for (uint64_t v : g.uints("index_source_layer_ids")) c.index_source.push_back((int)v);
    if (c.hc != 4) throw std::runtime_error("hc_mult must be 4");
    m->ctx = ctx;
    // the compute stream at the highest priority: the expert reads' repacking kernels (STBL_MX_PACK=1: stbl_mxfp4_pack, on
    // the copy streams) only take the SMs it leaves
    int prio_lo, prio_hi;
    CK(cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi));
    CK(cudaStreamCreateWithPriority(&m->st, cudaStreamNonBlocking, prio_hi));

    m->rope_plain = rope_table(c.rope, ctx, 0, g.u32("rope_theta"), 1, 0, 0);
    m->rope_comp = rope_table(c.rope, ctx, g.f32("rope_scaling.original_max_position_embeddings"),
                              g.u32("compress_rope_theta"), g.f32("rope_scaling.factor"),
                              g.f32("rope_scaling.beta_fast"), g.f32("rope_scaling.beta_slow"));

    for (uint64_t v : g.uints("engram.layer_ids")) m->eng_layers.push_back((int)v);
    m->token_map = g.uints("engram.token_map");
    m->primes = g.uints("engram.primes");
    m->mult = g.uints("engram.multipliers");
    m->eng_pad = g.u32("engram.pad_id");
    m->eng_ngram = (int)(m->mult.size() / m->eng_layers.size());
    m->eng_heads = (int)(m->primes.size() / m->eng_layers.size() / (m->eng_ngram - 1));

    const StTensor &emb = need(f, "embed.weight");
    if (emb.type != DT_BF16 || emb.dims[0] != (uint64_t)c.dim) throw std::runtime_error("unexpected token embedding");
    const char *er = getenv("STBL_EMBED_RESIDENT");  // set and not 0: the whole table on the GPU
    if (er && er[0] && strcmp(er, "0")) {
        m->embed = upload(f, emb);
    } else {
        m->emb_fd = f.fd[emb.shard], m->emb_off = emb.offset;
        CK(cudaMalloc(&m->embed, (size_t)kMaxPos * c.dim * 2));
        CK(cudaMallocHost(&m->emb_stage, (size_t)kMaxPos * c.dim * 2));
    }
    m->head = upload(f, need(f, "head.weight"));
    m->out_norm = upload_f32(f, "norm.weight");
    m->L.resize(c.layers);
    uint64_t expert_bytes = 0;
    for (int il = 0; il < c.layers; il++) {
        Layer &l = m->L[il];
        const std::string b = "layers." + std::to_string(il) + ".";
        const char *site[2] = {"attn", "ffn"};
        for (int s = 0; s < 2; s++) {
            l.hc_fn[s] = upload_f32(f, b + "hc_" + site[s] + "_fn");
            l.hc_scale[s] = upload_f32(f, b + "hc_" + site[s] + "_scale");
            l.hc_base[s] = upload_f32(f, b + "hc_" + site[s] + "_base");
            l.norm[s] = upload_f32(f, b + site[s] + "_norm.weight");
        }
        l.sinks = upload_f32(f, b + "attn.attn_sink");
        l.q_norm = upload_f32(f, b + "attn.q_norm.weight");
        l.kv_norm = upload_f32(f, b + "attn.kv_norm.weight");
        l.wq_a = load_linear(f, b + "attn.wq_a");
        l.wq_b = load_linear(f, b + "attn.wq_b");
        l.wkv = load_linear(f, b + "attn.wkv");
        load_wo_a(l, f, b + "attn.wo_a");
        l.wo_b = load_linear(f, b + "attn.wo_b");
        l.kv_source = std::find(c.kv_source.begin(), c.kv_source.end(), il) != c.kv_source.end();
        l.index_source = std::find(c.index_source.begin(), c.index_source.end(), il) != c.index_source.end();
        const int ratio = c.ratio[il];
        if (l.kv_source) {
            l.comp_wkv = load_linear(f, b + "attn.compressor.wkv");
            l.comp_norm = upload_f32(f, b + "attn.compressor.norm.weight");
            l.idx_wk = load_linear(f, b + "attn.indexer.wk");
            l.idx_k_norm = upload_f32(f, b + "attn.indexer.k_norm.weight");
            if (ratio > 1) {
                l.comp_gate = load_linear(f, b + "attn.compressor.wgate");
                l.comp_state_kv = dalloc((size_t)ratio * c.head_dim);
                l.comp_state_sc = dalloc((size_t)ratio * c.head_dim);
                std::vector<float> ninf((size_t)ratio * c.head_dim, -INFINITY);
                CK(cudaMemcpy(l.comp_state_sc, ninf.data(), ninf.size() * 4, cudaMemcpyHostToDevice));
            }
            l.comp_kv = dalloc((size_t)(ctx / ratio + 1) * c.head_dim);
            l.idx_k = dalloc((size_t)(ctx / ratio + 1) * c.idim);
        }
        if (l.index_source) {
            l.idx_wq_b = load_linear(f, b + "attn.indexer.wq_b");
            l.idx_proj = load_linear(f, b + "attn.indexer.weights_proj");
        }
        gate_bf16(l, f, b + "ffn.gate.weight", c.experts, c.dim);
        l.gate_b = upload_f32(f, b + "ffn.gate.bias");
        l.bias_h = host_f32(f, b + "ffn.gate.bias");
        l.sh_w1 = load_linear(f, b + "ffn.shared_experts.w1");
        l.sh_w3 = load_linear(f, b + "ffn.shared_experts.w3");
        l.sh_w2 = load_linear(f, b + "ffn.shared_experts.w2");
        expert_bytes = std::max(expert_bytes, expert_srcs(f, l, "layers." + std::to_string(il) + ".", c.experts));
        auto eit = std::find(m->eng_layers.begin(), m->eng_layers.end(), il);
        if (eit != m->eng_layers.end()) {
            l.engram = (int)(eit - m->eng_layers.begin());
            l.eng_kv = load_linear(f, b + "engram.wkv");
            l.eng_q = upload_f32(f, b + "engram.q_weight");
            l.eng_k = upload_f32(f, b + "engram.k_weight");
            const StTensor &ew = need(f, b + "engram.embed.weight"), &es = need(f, b + "engram.embed.scale");
            if (ew.type != DT_F8_E4M3 || es.type != DT_F8_E8M0 || ew.dims[0] != 256 || es.dims[0] != 8 ||
                ew.dims[1] != es.dims[1])
                throw std::runtime_error("unexpected Engram table in layer " + std::to_string(il));
            l.eng_rows_off = ew.offset, l.eng_scale_off = es.offset;
            l.eng_fd[0] = f.fd[ew.shard], l.eng_fd[1] = f.fd[es.shard];
            l.eng_shard[0] = (int)ew.shard, l.eng_shard[1] = (int)es.shard;
        }
        l.win_kv = dalloc((size_t)c.window * c.head_dim);
    }
    const char *dsp = getenv("STBL_DSPARK");  // set and not 0: the draft head too
    if (dsp && dsp[0] && strcmp(dsp, "0")) load_dspark(m, expert_bytes);  // before the cache is sized from free memory
    const char *hs = getenv("STBL_HEAD_SCREEN");
    m->head_screen = hs && hs[0] ? atoi(hs) : m->ds_head8 || m->ds_head6 ? 1 : 0;
    if (m->head_screen) head_screen_init(m);  // so is its FP8 copy when the draft has none
    if (const char *pl = getenv("STBL_PREFILL_LAYERWISE"); !pl || !pl[0] || atoi(pl)) {  // buffers: borrowed slots (prefill.cuh)
        m->lwp = new PfState();
        PfState &p = *m->lwp;
        auto env = [](const char *k, int d) {
            const char *v = getenv(k);
            return v && v[0] ? atoi(v) : d;
        };
        p.cap = std::max(1, std::min(env("STBL_PREFILL_MAX", 16384), ctx));
        p.sub = std::max(8, std::min(env("STBL_PF_SUB", 256), p.cap));
        p.pool_n = env("STBL_PF_POOL", 1024);
        p.lazy = env("STBL_PF_LAZY", 1);
        p.ahead = env("STBL_PF_AHEAD", 512);
        p.tr = env("STBL_PF_TR", 2) == 1 ? 1 : 2;
        p.min_n = env("STBL_PF_MIN", 64);
        p.keep = env("STBL_PF_KEEP", 64);
        p.all_n = env("STBL_PF_ALL", 0);
        p.retain = env("STBL_PF_RETAIN", 1);
        p.par = std::max(1, env("STBL_PF_PAR", 8));
        p.timing = env("STBL_PF_TIMING", 0);
        if (const char *d = getenv("STBL_PF_DUMP"); d && d[0] && !(p.dump = fopen(d, "wb"))) throw std::runtime_error("cannot open STBL_PF_DUMP");
        pf_alloc(m, p, p.cap, nullptr);  // counts only
        fprintf(stderr, "stbl: layer-wise prefill: %d positions per pass, up to %.2f GiB borrowed from the expert cache\n", p.cap,
                p.bytes / (double)(1 << 30));
    }
    {  // STBL_NURSERY: pinned slots in chunks of 16 (large pinned blocks can stall on GB10), before the cache takes the rest
        const char *nv = getenv("STBL_NURSERY"), *ur = getenv("STBL_URING");
        const int want = nv && nv[0] ? std::max(0, atoi(nv)) : 0;  // default off (milestone 13-sample A/B); 64: nurs4 / nurs5
        bool same = m->mx_split && (!ur || !ur[0] || atoi(ur));
        for (int il = 1; il < c.layers; il++)
            for (int p = 0; p < 3; p++) same = same && m->L[il].exp_bytes[p] == m->L[0].exp_bytes[p];
        if (want > 0 && !same && nv && nv[0]) fprintf(stderr, "stbl: STBL_NURSERY needs io_uring, the checkpoint layout and equal experts: off\n");
        if (want > 0 && same) {
            const uint64_t *eb = m->L[0].exp_bytes;
            m->nur_slot_bytes = eb[0] + eb[1] + eb[2] + kAlign;
            for (int p = 0; p < 3; p++) m->nur_slot_bytes += (eb[p] / 17 + 2 * kAlign - 1) & ~(kAlign - 1);
            m->nur.resize(want);
            for (int s0 = 0; s0 < want; s0 += 16) {
                const int k = std::min(16, want - s0);
                uint8_t *chunk;
                CK(cudaMallocHost(&chunk, (size_t)k * m->nur_slot_bytes));
                m->nur_chunk.emplace_back(chunk, (size_t)k * m->nur_slot_bytes);
                if ((uintptr_t)chunk % kAlign) throw std::runtime_error("nursery chunk is not page aligned");
                for (int i = 0; i < k; i++) m->nur[s0 + i].start = chunk + (size_t)i * m->nur_slot_bytes;
            }
            for (int s0 = want - 1; s0 >= 0; s0--) m->nur_free.push_back(s0);
            m->nur_n = want;
            auto env = [](const char *k, int d) {
                const char *v = getenv(k);
                return v && v[0] ? atoi(v) : d;
            };
            m->nur_pf = env("STBL_NURSERY_PF", 1) != 0;
            m->nur_promote = std::max(1, env("STBL_NURSERY_PROMOTE", 1));
            m->nur_keep = std::max(1, std::min(env("STBL_NURSERY_FREE", std::max(8, want / 8)), want));
            m->nur_idle = env("STBL_NURSERY_IDLE", 1) != 0;
            int lo, hi;
            CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
            CK(cudaStreamCreateWithPriority(&m->nur_st, cudaStreamNonBlocking, lo));
            CK(cudaEventCreateWithFlags(&m->nur_ev, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&m->nur_cev, cudaEventDisableTiming));
            if (slots > 0) slots = std::max(c.topk, slots - (int)((uint64_t)want * m->nur_slot_bytes / expert_bytes));
            fprintf(stderr, "stbl: nursery %d slots (%.1f GiB pinned), promote at %d uses, %d kept free%s%s\n", want,
                    want * (double)m->nur_slot_bytes / (1 << 30), m->nur_promote, m->nur_keep, m->nur_pf ? "" : ", demand reads only",
                    m->nur_idle ? "" : ", copies without waiting for an idle GPU");
        }
    }
    if (slots <= 0) {
        // MemAvailable less the headroom; on GB10 cudaMemGetInfo counts only MemFree, which leaves out the page cache Linux can
        // give back
        uint64_t avail_kb = 0;
        if (FILE *mi = fopen("/proc/meminfo", "r")) {
            char line[128];
            while (fgets(line, sizeof line, mi))
                if (sscanf(line, "MemAvailable: %lu kB", &avail_kb) == 1) break;
            fclose(mi);
        }
        // Headroom left to the rest of the process and the system: STBL_CACHE_HEADROOM_GIB, or by default (turbo: the machine
        // is ours) kTurboBaseGiB plus the host memory that grows with the sequence (Engram history, the caller's token lists:
        // kHostPerPos bytes per position of ctx); the KV buffers of ctx are allocated above, so MemAvailable already lacks them.
        // STBL_CACHE_RESERVE_GIB more for host buffers the caller will fill later (serve.py: its saved sessions).
        const char *hr = getenv("STBL_CACHE_HEADROOM_GIB"), *rs = getenv("STBL_CACHE_RESERVE_GIB");
        const double head = (hr && hr[0] ? atof(hr) : kTurboBaseGiB + (double)ctx * kHostPerPos / (1LL << 30)) + (rs && rs[0] ? atof(rs) : 0.0);
        const int64_t room = (int64_t)(avail_kb << 10) - (int64_t)(head * (1LL << 30));
        slots = (int)std::max<int64_t>(0, room / (int64_t)expert_bytes);
        if (const char *mx = getenv("STBL_CACHE_MAX_GIB"); mx && mx[0] && atof(mx) > 0)  // a fixed upper bound
            slots = (int)std::min<int64_t>(slots, (int64_t)(atof(mx) * (1LL << 30)) / (int64_t)expert_bytes);
        if (slots < c.topk) throw std::runtime_error("not enough memory for the expert cache");
        fprintf(stderr, "stbl: expert cache %d slots (%.1f GiB)\n", slots, slots * (double)expert_bytes / (1 << 30));
    }
    m->ec.slots = slots;
    m->ec.slot_bytes = expert_bytes;
    // The load read the resident weights through the shards' mappings (about 10 GiB of mapped page cache, which reclaim can only
    // take by unmapping). Dropped here (STBL_LOAD_DROPCACHE=0: kept): unmapped from the process, then out of the page cache, so the
    // cache allocation right below finds free memory instead of making the kernel reclaim in a hurry, which swaps out anonymous
    // pages (0.6 - 0.9 GiB per load, serve3 / serve4). Anything read from the mappings or files later faults in again.
    if (const char *dc = getenv("STBL_LOAD_DROPCACHE"); !dc || !dc[0] || atoi(dc))
        for (size_t i = 0; i < f.fd.size(); i++) {
            if (i < f.map.size()) madvise((void *)f.map[i], f.size[i], MADV_DONTNEED);
            posix_fadvise(f.fd[i], 0, 0, POSIX_FADV_DONTNEED);
        }
    if (const char *ds = getenv("STBL_DIRECT_SLOT"); !ds || !ds[0] || atoi(ds)) m->ec.mem = dslot_alloc(m, f.paths, slots, expert_bytes,
                                                                                        m->lwp ? m->lwp->bytes : 0);
    m->ec.slots = slots;
    if (!m->ec.mem) CK(cudaMalloc(&m->ec.mem, (size_t)slots * expert_bytes));
    if (m->dslot) m->ds_use.assign(slots, 0);
    if (m->lwp) m->lwp->pool_n = std::max(0, std::min(m->lwp->pool_n, slots / 4));
    const char *rt = getenv("STBL_READ_THREADS");
    const int readers = std::max(1, std::min(rt && rt[0] ? atoi(rt) : 4, 16));
    m->rstage.resize(readers);
    m->rstream.resize(readers);
    for (int w = 0; w < readers; w++) {
        CK(cudaMallocHost(&m->rstage[w], kStage));
        if ((uintptr_t)m->rstage[w] % kAlign) throw std::runtime_error("reader stage is not page aligned");  // O_DIRECT needs it
        CK(cudaStreamCreateWithFlags(&m->rstream[w], cudaStreamNonBlocking));
    }
    m->direct = true;  // O_DIRECT descriptors for the expert reads, or buffered ones where the file system refuses it
    for (const std::string &p : f.paths) {
        m->rfd.push_back(open(p.c_str(), O_RDONLY | O_DIRECT));
        if (m->rfd.back() < 0) m->direct = false;
    }
    if (!m->direct && m->dslot) {  // STBL_DIRECT_SLOT: the pieces are copied from the stage into the host NUMA slots
        m->dslot = false;
        fprintf(stderr, "stbl: STBL_DIRECT_SLOT: no O_DIRECT descriptors, reads go through the stage\n");
    }
    if (!m->direct) {
        for (int d : m->rfd)
            if (d >= 0) close(d);
        m->rfd = f.fd;
    }
    if (const char *ed = getenv("STBL_ENG_DIRECT"); ed && ed[0]) m->eng_direct = atoi(ed);
    if (m->eng_direct && m->direct)
        for (int il : m->eng_layers)
            for (int r = 0; r < 2; r++) m->L[il].eng_dfd[r] = m->rfd[m->L[il].eng_shard[r]];
    if (const char *cc = getenv("STBL_CACHE_CHECK"); m->dslot && cc && cc[0] && atoi(cc)) {  // keyed by the pieces' O_DIRECT fds
        for (size_t i = 0; i < m->rfd.size(); i++) m->cc_fd[m->rfd[i]] = open(f.paths[i].c_str(), O_RDONLY);
        fprintf(stderr, "stbl: STBL_CACHE_CHECK: every direct read compared with the file\n");
    }
    if ((m->eng_ngram - 1) * m->eng_heads > 64) throw std::runtime_error("too many engram rows per layer");
    CK(cudaMallocHost(&m->eng_stage, (size_t)kMaxPos * std::max<size_t>(m->eng_layers.size(), 1) * 64 * 264));
    CK(cudaMalloc(&m->eng_raw, (size_t)kMaxPos * 64 * 264));
    const char *eu = getenv("STBL_ENGRAM_URING");
    if (!m->eng_layers.empty() && (!eu || !eu[0] || atoi(eu))) {
        m->eur = std::make_unique<Uring>();
        ring_setup(*m->eur, (unsigned)(kMaxPos * m->eng_layers.size() * 64 * 2));
        m->eng_left.assign(m->eng_layers.size(), 0);
        if ((m->eng_direct & 2) && m->direct && m->dio_align >= 256) {  // a row or its scales span at most 2 blocks
            m->eng_cp.resize(kMaxPos * m->eng_layers.size() * 64 * 2);
            m->eng_dio = (uint8_t *)aligned_alloc(4096, (m->eng_cp.size() * 2 * m->dio_align + 4095) / 4096 * 4096);
        }
    }

    const size_t n = (size_t)c.hc * c.dim, qd = (size_t)c.heads * c.head_dim, NP = kMaxPos;
    m->h = dalloc(NP * n); m->h2 = dalloc(NP * n); m->res = dalloc(NP * n);
    m->xn = dalloc(NP * c.dim); m->sub = dalloc(NP * c.dim);
    m->xq = dalloc(NP * std::max<size_t>(qd, 32768));
    m->pre_mix = dalloc(NP * c.hc); m->pre_attn = dalloc(NP * c.hc); m->pre_ffn = dalloc(NP * c.hc);
    m->post = dalloc(NP * c.hc); m->comb = dalloc(NP * c.hc * c.hc);
    m->t0 = dalloc(NP * std::max<size_t>(c.dim, qd)); m->qr = dalloc(NP * c.q_rank); m->q = dalloc(NP * qd);
    m->o = dalloc(NP * qd);
    m->kvs = dalloc(NP * c.head_dim); m->compk = dalloc(NP * c.head_dim); m->compg = dalloc(NP * c.head_dim);
    m->low = dalloc(NP * c.o_groups * c.o_rank);
    m->idx_q = dalloc(NP * c.ih * c.idim); m->idx_w = dalloc(NP * c.ih); m->idx_score = dalloc(ctx);
    m->router = dalloc(3 * NP * c.experts); m->moe_xq = dalloc(NP * c.dim);  // router, router2, router3 (moe_front)
    m->moe_g = dalloc(NP * c.topk * c.inter);  // one row per (position, rank) pair; also the shared expert's
    m->moe_u = dalloc(NP * c.topk * c.inter); m->moe_mid = dalloc(NP * c.topk * c.inter);
    m->moe_out = dalloc(NP * c.dim);
    m->moe_eo = dalloc(NP * c.topk * c.dim);
    if (2 * c.topk > kMxBatch || kMaxPos > kMxBatch / 2) throw std::runtime_error("batched expert kernels too narrow");
    m->router2 = m->router + NP * c.experts;
    m->router3 = m->router2 + NP * c.experts;
    CK(cudaMallocHost(&m->route_h, 3 * NP * c.experts * sizeof(float)));
    for (int i = 0; i < 2; i++) {
        CK(cudaEventCreateWithFlags(&m->route_ev[i], cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&m->route2_ev[i], cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&m->front_ev[i], cudaEventDisableTiming));
    }
    CK(cudaStreamCreateWithFlags(&m->s2, cudaStreamNonBlocking));
    CU(cuMemAlloc(&m->flag, 4));
    CU(cuMemsetD32(m->flag, 0, 1));
    if (const char *ea = getenv("STBL_EARLY"); ea && ea[0]) m->early_on = atoi(ea) != 0;
    if (const char *wv = getenv("STBL_WAVE"); !wv || !wv[0] || atoi(wv)) {  // kMaxPos * topk pairs
        const size_t P = (size_t)kMaxPos * c.topk;
        m->wave = 1;
        m->wave_x = dalloc((size_t)kMaxPos * c.dim), m->wave_xq = dalloc((size_t)kMaxPos * c.dim), m->wave_eo = dalloc(P * c.dim);
        m->wave_g = dalloc(P * c.inter), m->wave_u = dalloc(P * c.inter), m->wave_mid = dalloc(P * c.inter);
        CK(cudaMallocHost(&m->wave_eq, kMaxPos * sizeof(int)));
        CK(cudaEventCreateWithFlags(&m->wave_ev, cudaEventDisableTiming));
    }
    if (const char *gr = getenv("STBL_GRAPH"); gr && gr[0]) m->graphs = atoi(gr) != 0;
    if (const char *ab = getenv("STBL_ATTN_BATCH"); ab && ab[0]) m->attn_batch = atoi(ab) != 0;
    if (const char *fz = getenv("STBL_FUSE"); fz && fz[0]) m->fuse = atoi(fz) & 3;
    if (const char *fs = getenv("STBL_FUSE_SKIP"); fs && fs[0]) m->fuse_skip = atoi(fs);
    if (const char *gm = getenv("STBL_GEMV_MERGE"); gm && gm[0]) m->gmerge = atoi(gm) & 15;
    if (const char *hf = getenv("STBL_HC_FUSE"); hf && hf[0]) m->hc_fuse = atoi(hf) != 0;
    if (const char *hr = getenv("STBL_HC_RIDE"); hr && hr[0]) m->hc_ride = atoi(hr) & 255;
    m->xq2 = dalloc(NP * c.q_rank);
    CU(cuMemAlloc(&m->d_pos, 4));
    m->pre_mix0 = m->pre_mix, m->h0 = m->h;
    if (const char *et = getenv("STBL_EARLY_TRACE"); et && et[0]) m->etrace = atoi(et) != 0;
    CUmoduleLoadingMode lm;
    CU(cuModuleGetLoadingMode(&lm));
    if (m->early_on && lm == CU_MODULE_LAZY_LOADING) {  // CUDA was set up before this library (lazy): plain sequence
        m->early_on = false;
        fprintf(stderr, "stbl: lazy CUDA module loading, early fronts off\n");
    }
    m->undo_cap = (size_t)c.layers * NP * 3 * c.head_dim;
    m->undo_mem = dalloc(m->undo_cap);
    m->undo_win = dalloc((size_t)c.layers * kMaxPos * c.head_dim);
    const char *ahead = getenv("STBL_LOOKAHEAD"), *pf = getenv("STBL_PREFETCH");
    m->ahead = ahead && ahead[0] ? atoi(ahead) : 0;
    m->prefetch = pf && pf[0] ? atoi(pf) : 5;
    const char *pf2 = getenv("STBL_PREFETCH2");
    m->prefetch2 = m->prefetch > 0 && pf2 && pf2[0] ? atoi(pf2) : 0;
    m->ahead = std::max(m->ahead, m->prefetch);
    if (const char *ln = getenv("STBL_LENS"); ln && ln[0]) m->lens = atoi(ln) != 0;
    if (m->lens) {
        m->lens_pre = dalloc(NP * c.hc), m->lens_post = dalloc(NP * c.hc), m->lens_comb = dalloc(NP * c.hc * c.hc);
        m->lens_t0 = dalloc(NP * c.dim), m->lens_xn = dalloc(NP * c.dim);
        CK(cudaMallocHost(&m->lens_h[0], 2 * NP * c.experts * sizeof(float)));
        m->lens_h[1] = m->lens_h[0] + NP * c.experts;
    }
    const char *pfv = getenv("STBL_PREFETCH_VERIFY"), *pfd = getenv("STBL_PF_DEMOTE");
    m->pf_verify = pfv && pfv[0] ? atoi(pfv) : 12;
    m->pf_demote = pfd && pfd[0] ? atoi(pfd) : 1;
    const char *pfe = getenv("STBL_PF_EARLY"), *pfb = getenv("STBL_PF_BG");
    m->pf_early = pfe && pfe[0] ? atoi(pfe) : 1;
    m->pf_bgn = pfb && pfb[0] ? atoi(pfb) : 0;
    if (const char *v = getenv("STBL_PF_ABANDON"); v && v[0]) m->pf_abandon = atoi(v);
    if (const char *v = getenv("STBL_PF_REFINE"); v && v[0]) m->pf_refine = atoi(v);
    if (const char *v = getenv("STBL_PF2_BG"); v && v[0]) m->pf2_bg = atoi(v);
    if (const char *v = getenv("STBL_PF_PROMOTE"); v && v[0]) m->pf_dem = atoi(v);
    if (const char *v = getenv("STBL_PF_ADAPT"); v && v[0]) m->pf_adapt = atoi(v);
    if (const char *v = getenv("STBL_PA_CAL"); v && v[0]) m->pa_cal = atoi(v);
    if (m->pa_cal & 16) m->pa_gamma = 0;
    if (const char *v = getenv("STBL_PF_OFF"); v && v[0]) {  // c:b[:p],...
        for (const char *q = v; *q;) {
            int c = -1, b = -1, pp = -1, k = 0;
            if (sscanf(q, "%d:%d%n", &c, &b, &k) >= 2) {
                q += k;
                if (*q == ':') pp = (int)strtol(q + 1, (char **)&q, 10);
                for (int x = 0; x < 2; x++)
                    if (c >= 0 && c < 3 && b >= 0 && b < 6 && (pp < 0 || pp == x)) m->pa_off[(c * 6 + b) * 2 + x] = true;
            }
            while (*q && *q != ',') q++;
            if (*q == ',') q++;
        }
        if (const char *pa = getenv("STBL_PF_ADAPT"); !(pa && pa[0]) || !m->pf_adapt) m->pf_adapt = 1;
    }
    if (const char *v = getenv("STBL_PF_BW_MS"); v && v[0]) m->pa_bw = atof(v);
    if (const char *v = getenv("STBL_PF_PROB"); v && v[0]) m->pf_prob = (float)atof(v);
    if (const char *v = getenv("STBL_PF2_PROB"); v && v[0]) m->pf2_prob = (float)atof(v);
    for (int src = 0; src < 2; src++) m->hr_cand[src].assign(c.layers, {}), m->hr_n[src].assign(c.layers, 1);
    if (const char *v = getenv("STBL_PF_PIECE"); v && v[0])
        m->pf_piece = std::max<uint64_t>(64, std::min<uint64_t>(kPiece >> 10, (uint64_t)atoi(v))) << 10;
    const char *pth = getenv("STBL_PF_THRESH");
    m->pf_thresh = pth && pth[0] ? (float)atof(pth) : 0.f;
    const char *evt = getenv("STBL_EVICT_TAIL"), *evh = getenv("STBL_EVICT_HALF");
    m->ev_tail = evt && evt[0] ? atoi(evt) : 1024;
    if (evh && evh[0]) m->ev_half = atof(evh);
    m->ev_tail0 = m->ev_tail, m->ev_half0 = m->ev_half;
    if (m->ev_tail > 0) {
        const char *v = getenv("STBL_EVICT_LONG");
        double g = 1024, t = 4096, h = 256;
        const int k = v && v[0] ? sscanf(v, "%lf,%lf,%lf", &g, &t, &h) : 1;
        m->ev_long = k >= 1 ? (int)g : 0, m->ev_long_tail = (int)t, m->ev_long_half = h;
        if (m->ev_long > 0)
            fprintf(stderr, "stbl: evict long: after %d positions, tail %d, half-life %g\n", m->ev_long, m->ev_long_tail, m->ev_long_half);
    }
    if (const char *hs = getenv("STBL_HEAT_SOFT"); hs && hs[0]) {
        m->ev_soft = atof(hs);
        if (const char *k2 = strchr(hs, ',')) m->ev_soft_k = std::max(c.topk, std::min(atoi(k2 + 1), c.experts));
        if (m->ev_soft > 0) fprintf(stderr, "stbl: heat soft counts %g^(rank - %d) to rank %d\n", m->ev_soft, c.topk, m->ev_soft_k);
    }
    m->ev_freq.assign((size_t)(c.layers + 3) * c.experts, 0.0);  // the draft blocks' too
    if (const char *cl = getenv("STBL_COSTLOG"); cl && cl[0] && !(m->costlog = fopen(cl, "w")))
        throw std::runtime_error("cannot open STBL_COSTLOG");
    // STBL_HEAD_DUMP=<dir>: the draft's FP8 head copy (head8.bin, head8_s.bin) and, per draft round with a rule
    // (draft.bin) and per screened forward (main.bin), the output head's inputs, for sim/head_screen4.py
    if (const char *hd = getenv("STBL_HEAD_DUMP"); hd && hd[0] && m->ds_head8) {
        const std::string d = hd;
        auto put = [&](const char *name, const void *p, size_t bytes) {
            std::vector<uint8_t> h(bytes);
            CK(cudaMemcpy(h.data(), p, bytes, cudaMemcpyDeviceToHost));
            FILE *f = fopen((d + name).c_str(), "wb");
            if (!f || fwrite(h.data(), 1, bytes, f) != bytes) throw std::runtime_error("cannot write STBL_HEAD_DUMP");
            fclose(f);
        };
        put("/head8.bin", m->ds_head8, (size_t)c.vocab * c.dim);
        put("/head8_s.bin", m->ds_head8_s, (size_t)c.vocab / 32 * (c.dim / 32));
        m->hd_draft = fopen((d + "/draft.bin").c_str(), "wb"), m->hd_main = fopen((d + "/main.bin").c_str(), "wb");
        if (!m->hd_draft || !m->hd_main) throw std::runtime_error("cannot open STBL_HEAD_DUMP");
    }
    const char *dg = getenv("STBL_DSGUESS");
    m->dsguess = dg && dg[0] ? atoi(dg) : 0;
    m->dsg.assign((size_t)c.layers * 6, 0);
    const char *pt = getenv("STBL_PREFETCH_THREADS");
    const char *ur = getenv("STBL_URING"), *ud = getenv("STBL_URING_DEPTH"), *up = getenv("STBL_URING_PF");
    if (!ur || !ur[0] || atoi(ur)) {
        const int depth = std::max(1, std::min(ud && ud[0] ? atoi(ud) : 16, 64));
        if (const char *v = getenv("STBL_PF_DEFER"); v && v[0]) m->pf_defer = std::max(0, std::min(atoi(v), 512));
        if (m->pf_defer) CK(cudaEventCreateWithFlags(&m->idle_ev, cudaEventDisableTiming));
        if (const char *v = getenv("STBL_PF_DEFER_FROM"); v && v[0]) m->pf_defer_from = std::max(0, atoi(v));
        uring_open(m, depth, up && up[0] ? std::max(1, atoi(up)) : std::min(depth, 8), m->pf_defer);
    }
    const int pf_readers = m->prefetch > 0 && !m->ur ? std::max(1, std::min(pt && pt[0] ? atoi(pt) : 8, 16)) : 0;
    for (int t = 0; t < pf_readers; t++) m->pf_threads.emplace_back(prefetch_worker, m);
    m->eng_vals = dalloc(NP * 64 * 256); m->eng_kv = dalloc(NP * (c.hc + 1) * c.dim);
    m->logits = dalloc(NP * c.vocab);
    CK(cudaMalloc(&m->attn_idx, NP * (c.window + c.index_topk + 8) * sizeof(int)));
    CK(cudaMalloc(&m->picks, NP * c.index_topk * sizeof(int)));
    if (const char *v = getenv("STBL_IDX_BATCH"); v && v[0]) m->idx_batch = atoi(v) != 0;
    if (const char *v = getenv("STBL_IDX_SHARE"); v && v[0]) m->idx_share = atoi(v) != 0;
    if (c.idim != 128) m->idx_batch = false;  // stbl_pf_index_score's width
    if (const char *v = getenv("STBL_IDX_CAND"); v && v[0]) m->idx_cand = atoi(v) != 0;
    // fewer kept keys than picks possible past the threshold: the masked full row
    if ((int64_t)(c.cand_blocks - 1) * c.cand_block + 1 < c.index_topk) m->idx_cand = false;
    if (m->idx_batch && m->attn_batch) {
        m->ib_score = dalloc(NP * ((size_t)m->ctx + 8));
        CK(cudaMalloc(&m->ib_nd, (size_t)c.layers * 2 * NP * sizeof(int)));
        CK(cudaMallocHost(&m->ib_nh, (size_t)c.layers * 2 * NP * sizeof(int)));
        if (c.cand_layer >= 0 && m->ctx > (int64_t)c.cand_blocks * c.cand_block) {
            m->ib_ldk = (size_t)m->ctx / c.cand_block + 8;
            CK(cudaMalloc(&m->ib_keep, NP * m->ib_ldk));
            m->ib_bs = dalloc(NP * m->ib_ldk);
            CK(cudaMalloc(&m->ib_nb, NP * sizeof(int)));
            CK(cudaMalloc(&m->ib_cpicks, NP * c.cand_blocks * sizeof(int)));
        }
    }
    CK(cudaDeviceSynchronize());  // the uploads and memsets above ran on the legacy stream, which m->st does not wait for
    const char *timing = getenv("STBL_TIMING");
    m->timing = timing && timing[0] ? atoi(timing) : 0;
    m->tlast = std::chrono::steady_clock::now();
    const char *dump = getenv("STBL_DUMP");
    if (dump && dump[0] && !(m->dump = fopen(dump, "wb"))) throw std::runtime_error("cannot open STBL_DUMP");
    const char *routes = getenv("STBL_DUMP_ROUTES");
    if (routes && routes[0] && !(m->dump_routes = fopen(routes, "wb"))) throw std::runtime_error("cannot open STBL_DUMP_ROUTES");
    if (const char *orc = getenv("STBL_ORACLE"); orc && orc[0]) {
        FILE *f = fopen(orc, "rb");
        if (!f) throw std::runtime_error("cannot open STBL_ORACLE");
        fseek(f, 0, SEEK_END);
        m->oracle.resize(ftell(f) / 4);
        fseek(f, 0, SEEK_SET);
        if (fread(m->oracle.data(), 4, m->oracle.size(), f) != m->oracle.size()) throw std::runtime_error("short STBL_ORACLE");
        fclose(f);
    }
    if (const char *pf = getenv("STBL_PREDICTOR"); pf && pf[0]) {
        m->pr_xs = dalloc(NP * c.dim);
        std::vector<float> one(c.dim, 1.f);
        m->pr_one = dalloc(c.dim);
        CK(cudaMemcpy(m->pr_one, one.data(), c.dim * 4, cudaMemcpyHostToDevice));
        std::string list = pf;
        for (size_t at = 0; at <= list.size();) {
            const size_t end = std::min(list.find(',', at), list.size());
            load_predictor(m, list.substr(at, end - at));
            at = end + 1;
        }
        int rank = 0;
        for (const Predictor &p : m->pr) rank = std::max(rank, p.rank);
        m->pr_h = dalloc(NP * rank);
    }
    if (const char *da = getenv("STBL_DRAFT_ALT"); da && da[0] && atoi(da)) m->draft_alt = true;
    if (const char *dt = getenv("STBL_DRAFT_TOPK"); dt && dt[0] && !(m->draft_topk = fopen(dt, "wb")))
        throw std::runtime_error("cannot open STBL_DRAFT_TOPK");
    const char *dl = getenv("STBL_DRAFT_LAZY");
    m->draft_lazy = !dl || !dl[0] || atoi(dl);
    if (const char *de = getenv("STBL_DRAFT_EXT"); de && de[0]) m->draft_ext = atoi(de) != 0;
    if (const char *v = getenv("STBL_DS_NOWAIT"); v && v[0]) m->ds_nowait = atoi(v) & 7;
    if (const char *v = getenv("STBL_DS_NOWAIT_K"); v && v[0]) m->ds_nowait_k = std::max(0, atoi(v));
    if (const char *dx = getenv("STBL_DRAFT_EXT_LOG"); dx && dx[0] && !(m->draft_ext_log = fopen(dx, "wb")))
        throw std::runtime_error("cannot open STBL_DRAFT_EXT_LOG");
    if (m->draft_alt || m->draft_topk || m->draft_ext_log || m->dsguess > 0 || m->costlog) m->draft_lazy = false;  // they read every draft
    if (const char *cp = getenv("STBL_CONF_PRICE"); cp && cp[0]) m->conf_price = atoi(cp);
    if (const char *cl = getenv("STBL_CONF_LOG"); cl && cl[0] && !(m->conf_log = fopen(cl, "w")))
        throw std::runtime_error("cannot open STBL_CONF_LOG");
    if (const char *cf = getenv("STBL_CONF_FORCE"); cf && cf[0])
        for (const char *q = cf; *q;) {
            const int i = atoi(q);
            const char *c2 = strchr(q, ':');
            if (!c2 || i < 0) throw std::runtime_error("bad STBL_CONF_FORCE");
            if ((int)m->conf_force.size() <= i) m->conf_force.resize(i + 1, -1), m->conf_force_blk.resize(i + 1, 0);
            m->conf_force[i] = atoi(c2 + 1);
            const char *sl = strchr(c2, '/'), *cm = strchr(c2, ',');
            if (sl && (!cm || sl < cm)) {
                const int b = atoi(sl + 1);
                if (b != kDsBlock && b != kDsExt) throw std::runtime_error("bad STBL_CONF_FORCE block");
                m->conf_force_blk[i] = b;
            }
            const char *nx = strchr(c2, ',');
            q = nx ? nx + 1 : c2 + strlen(c2);
        }
    if (const char *cm = getenv("STBL_CONF_MARGIN"); cm && cm[0]) m->conf_margin = atoi(cm);
    if (const char *dv = getenv("STBL_DRAFT_VOCAB"); dv && dv[0]) m->draft_vocab = atoi(dv) / 32 * 32;
    if (const char *tp = getenv("STBL_TRACE"); tp && tp[0]) m->trace = true, m->trace_path = tp;
    const char *dmoe = getenv("STBL_DUMP_MOE");
    if (dmoe && dmoe[0] && !(m->dump_moe = fopen(dmoe, "wb"))) throw std::runtime_error("cannot open STBL_DUMP_MOE");
    if (const char *da = getenv("STBL_DUMP_ATTN"); da && da[0] && !(m->dump_attn = fopen(da, "wb")))
        throw std::runtime_error("cannot open STBL_DUMP_ATTN");
    if (const char *gl = getenv("STBL_GUESS_LOG"); gl && gl[0]) {
        if (!(m->guess_log = fopen(gl, "wb"))) throw std::runtime_error("cannot open STBL_GUESS_LOG");
        const int hdr[3] = {c.layers, c.experts, c.topk};
        fwrite(hdr, 4, 3, m->guess_log);
        for (int il = 0; il < c.layers; il++) {
            std::vector<float> b = m->L[il].bias_h;
            b.resize(c.experts, 0.f);
            fwrite(b.data(), 4, c.experts, m->guess_log);
        }
    }
    {
        const char *sl = getenv("STBL_SPEC_LOG"), *sk = getenv("STBL_SPEC_CHECK");
        if (sl && sl[0] && !(m->spec_log = fopen(sl, "wb"))) throw std::runtime_error("cannot open STBL_SPEC_LOG");
        m->spec = sk && sk[0] && atoi(sk) ? 2 : m->spec_log ? 1 : 0;
        const char *sp = getenv("STBL_SPEC_PF"), *ss = getenv("STBL_SPEC_STALE");
        m->spec_pf = sp && sp[0] ? std::max(0, atoi(sp)) : 4;
        m->spec_stale = ss && ss[0] && atoi(ss) != 0;
        if (const char *v = getenv("STBL_SPEC_RULE"); v && v[0]) m->spec_rule = atoi(v) != 0;
        if (const char *v = getenv("STBL_SPEC_TOPK"); v && v[0]) m->spec_topk = std::max(1, atoi(v));
        if (const char *v = getenv("STBL_SPEC_CAP"); v && v[0]) m->spec_cap = std::max(1, atoi(v));
        if (const char *v = getenv("STBL_SPEC_LATE"); v && v[0]) m->spec_late = atoi(v) != 0;
        if (const char *v = getenv("STBL_SPEC_POLL"); v && v[0]) m->spec_poll = atoi(v) != 0;
        if (const char *v = getenv("STBL_EXPERT_EARLY"); v && v[0]) m->expert_early = std::max(0, std::min(2, atoi(v)));
        if (const char *v = getenv("STBL_SPEC_HOLD"); v && v[0]) m->spec_hold = atoi(v) != 0;
        if (const char *v = getenv("STBL_SPEC_STATS"); v && v[0]) m->spec_stats = atoi(v) != 0;
        if (const char *sm = getenv("STBL_SPEC_MIN"); sm && sm[0]) m->spec_min = std::max(1, atoi(sm));
        const char *sw = getenv("STBL_SPEC_WAIT");
        m->spec_wait_auto = !sw || !sw[0] || !strcmp(sw, "auto");
        m->spec_wait = m->spec_wait_auto ? 3.f : (float)atof(sw);
    }
    if (m->spec || m->spec_pf) {
        int lo, hi;
        CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        CK(cudaStreamCreateWithPriority(&m->sp_st, cudaStreamNonBlocking, lo));
        CK(cudaEventCreateWithFlags(&m->sp_ready, cudaEventDisableTiming));
        int rmax = 1;
        for (int r : c.ratio) rmax = std::max(rmax, r);
        m->sp_h = dalloc(NP * n), m->sp_res = dalloc(NP * n);
        m->sp_sub = dalloc(NP * c.dim), m->sp_sub0 = dalloc(NP * c.dim), m->sp_xn = dalloc(NP * c.dim);
        m->sp_pre_attn = dalloc(NP * c.hc), m->sp_pre_ffn = dalloc(NP * c.hc), m->sp_post = dalloc(NP * c.hc);
        m->sp_comb = dalloc(NP * c.hc * c.hc), m->sp_router = dalloc(NP * c.experts);
        m->sp_cap = (NP + 2 * rmax + NP + 1) * (size_t)c.head_dim + (NP + 1) * (size_t)c.idim;
        m->sp_save = dalloc(m->sp_cap);
        CK(cudaMalloc(&m->sp_picks, NP * c.index_topk * sizeof(int)));
        CK(cudaMallocHost(&m->sp_rh, NP * c.experts * sizeof(float)));
        m->sp_router2 = dalloc(NP * c.experts);
        for (int i = 0; i < 2; i++) {
            CK(cudaMallocHost(&m->sp_rh2[i], NP * c.experts * sizeof(float)));
            CK(cudaMallocHost(&m->sp_st2h[i], NP * c.experts * sizeof(float)));
        }
        CK(cudaEventCreate(&m->sp_t0));
        CK(cudaEventCreate(&m->sp_t1));
        CK(cudaDeviceSynchronize());
    }
}

}  // namespace

extern "C" {

stbl_model *stbl_open(const char *path, int ctx, int expert_slots, char *err, int errlen) {
    stbl_model *m = new stbl_model();
    try {
        load(m, path, ctx, expert_slots);
        return m;
    } catch (const std::exception &e) {
        if (err && errlen > 0) snprintf(err, errlen, "%s", e.what());
        delete m;
        return nullptr;
    }
}

int stbl_step(stbl_model *m, int token, float *logits) {
    try {
        int next;
        forward(m, &token, 1, logits, &next);
        return next;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_step_n(stbl_model *m, const int *tokens, int n, float *logits, int *next) {
    try {
        forward(m, tokens, n, logits, next);
        return 0;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_prefill(stbl_model *m, const int *tokens, int n, float *logits) {
    try {
        ev_long_set(m, false);
        const int r = prefill(m, tokens, n, logits);
        m->ev_long_from = m->pos;
        return r;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_rollback(stbl_model *m, int keep) {
    try {
        if (m->round_open) {  // a stbl_draft_auto round ends here: its tokens and seconds (draft + verify) for the rate
            m->round_open = false, m->conf_rounds++;
            m->rt_tok = 0.97 * m->rt_tok + keep;
            m->rt_sec = 0.97 * m->rt_sec + std::chrono::duration<double>(std::chrono::steady_clock::now() - m->round_t0).count();
            if (m->conf_log)
                fprintf(m->conf_log, "K %d %.6f\n", keep, std::chrono::duration<double>(std::chrono::steady_clock::now() - m->round_t0).count());
        }
        m->ext_next = m->ext_nv >= kDsBlock && keep > m->ext_nv;  // the round's 5 or more drafts all kept
        m->ext_nv = 0;
        rollback(m, keep);
        return 0;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

void stbl_reset(stbl_model *m) {
    ev_long_set(m, false);
    m->ev_off += m->pos;  // the eviction clock carries on
    m->pos = 0;
    m->ev_long_from = 0;
    m->history.clear();
    m->batch_n = 0;
    m->ds_pos = 0;
    m->round_open = false;
    m->ext_next = false, m->ext_nv = 0;
}

void stbl_draft_alt(const stbl_model *m, int *alt) {
    std::copy(m->alt, m->alt + kDsBlock, alt);
}

int stbl_draft(stbl_model *m, int token, int *ids, float *conf) {
    try {
        using clk = std::chrono::steady_clock;
        auto t = clk::now();
        auto lap = [&] {
            const auto t1 = clk::now();
            const float d = (float)std::chrono::duration<double>(t1 - t).count();
            t = t1;
            return d;
        };
        const int r = ds_draft(m, token, ids, conf);
        if (m->draft_ext_log && m->pos + 1 + 5 + kDsBlock <= m->ctx) {  // STBL_DRAFT_EXT_LOG: the longer blocks and the relay too
            float sec[4] = {lap()}, c6[6], c7[7], cr[kDsBlock];
            int i6[6], i7[7], ir[kDsBlock];
            ds_draft(m, token, i6, c6, nullptr, 6), sec[1] = lap();
            ds_draft(m, token, i7, c7, nullptr, 7), sec[2] = lap();
            ds_draft(m, ids[kDsBlock - 1], ir, cr, nullptr, kDsBlock, kDsBlock), sec[3] = lap();
            const int head[2] = {m->pos, token};
            fwrite(head, 4, 2, m->draft_ext_log);
            fwrite(ids, 4, kDsBlock, m->draft_ext_log), fwrite(conf, 4, kDsBlock, m->draft_ext_log);
            fwrite(i6, 4, 6, m->draft_ext_log), fwrite(c6, 4, 6, m->draft_ext_log);
            fwrite(i7, 4, 7, m->draft_ext_log), fwrite(c7, 4, 7, m->draft_ext_log);
            fwrite(ir, 4, kDsBlock, m->draft_ext_log), fwrite(cr, 4, kDsBlock, m->draft_ext_log);
            fwrite(sec, 4, 4, m->draft_ext_log);
        }
        return r;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_head_screen_mode(const stbl_model *m) { return m->head_screen; }

int stbl_top1(const stbl_model *m, float *out) {
    std::copy(m->top1, m->top1 + std::max(m->top1_n, 0), out);
    return m->top1_n;
}

int stbl_draft_lazy(const stbl_model *m) { return m->ds && m->draft_lazy; }

int stbl_draft_auto(stbl_model *m, int token, int *ids, float *conf, double a, double s, double draft_s) {
    try {
        const DraftRule rule{a, s, draft_s};
        int n = m->draft_ext && m->ext_next && m->pos + kDsExt <= m->ctx ? kDsExt : kDsBlock;
        if (m->conf_rounds < m->conf_force_blk.size() && m->conf_force_blk[m->conf_rounds] > 0 && m->pos + kDsExt <= m->ctx)
            n = m->conf_force_blk[m->conf_rounds];
        return ds_draft(m, token, ids, conf, &rule, n);
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_block_test(stbl_model *m, int il, int pos, int token, const float *h_in, const float *pre_in,
                    float *h_out, float *pre_out, int stage) {
    try {
        const Cfg &c = m->c;
        const size_t n = (size_t)c.hc * c.dim;
        m->pos = pos;
        m->batch_n = 1;
        if (pos == 0) m->history.clear();
        if ((int)m->history.size() == pos) m->history.push_back((int64_t)m->token_map[token]);
        if ((int)m->history.size() != pos + 1) throw std::runtime_error("positions must be fed in order");
        // copies go on m->st: a plain cudaMemcpy runs on the legacy stream, which the non-blocking
        // m->st does not wait for, and may return before a pageable source reaches the device
        if (stage >= 3) {
            CK(cudaMemcpyAsync(m->xn, h_in, (size_t)c.dim * 4, cudaMemcpyHostToDevice, m->st));
            if (stage == 3)
                for (int part = 0; part < 3; part++) attention(m, il, m->xn, m->sub, 1, part);
            else moe_front(m, il, m->xn, 1), moe(m, il, m->xn, m->sub, 1);
            CK(cudaStreamSynchronize(m->st));
            CK(cudaMemcpy(h_out, m->sub, (size_t)c.dim * 4, cudaMemcpyDeviceToHost));
            return 0;
        }
        CK(cudaMemcpyAsync(m->h, h_in, n * 4, cudaMemcpyHostToDevice, m->st));
        CK(cudaMemcpyAsync(m->pre_mix, pre_in, (size_t)c.hc * 4, cudaMemcpyHostToDevice, m->st));
        if (m->L[il].engram >= 0 && stage != 2) {
            read_engram(m, 1);
            engram(m, il, 1);
        }
        if (stage != 1) block_front(m, il, 1), block_back(m, il, 1);
        CK(cudaStreamSynchronize(m->st));
        CK(cudaMemcpy(h_out, m->h, n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(pre_out, m->pre_mix, (size_t)c.hc * 4, cudaMemcpyDeviceToHost));
        return 0;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_last_route(const stbl_model *m, int *ids) {
    std::copy(m->last_route.begin(), m->last_route.end(), ids);
    return (int)m->last_route.size();
}

int stbl_timing(const stbl_model *m, double *sec, int n) {
    for (int i = 0; i < n && i < T_N; i++) sec[i] = m->tsum[i];
    return T_N;
}

int stbl_vocab(const stbl_model *m) { return m->c.vocab; }
const char *stbl_error(const stbl_model *m) { return m->err.c_str(); }

void stbl_prefetch(const stbl_model *m, uint64_t *out) {
    for (int i = 0; i < 4; i++) out[i] = m->pf[i];
}

void stbl_lookahead(const stbl_model *m, uint64_t *out) {
    for (int i = 0; i < 4; i++) out[i] = m->la[i];
}

void stbl_dsguess(const stbl_model *m, uint64_t *out) {
    std::copy(m->dsg.begin(), m->dsg.end(), out);
}

void stbl_stats(const stbl_model *m, uint64_t *hits, uint64_t *misses) {
    *hits = m->ec.hits;
    *misses = m->ec.misses;
}

void stbl_draft_stats(const stbl_model *m, uint64_t *hits, uint64_t *misses) {
    *hits = m->ds_hits;
    *misses = m->ds_misses;
}

void stbl_close(stbl_model *m) {
    if (m && m->head_screen && !m->hs_counts.empty()) {
        std::vector<int> v = m->hs_counts;
        std::sort(v.begin(), v.end());
        auto q = [&](double f) { return v[std::min(v.size() - 1, (size_t)(f * v.size()))]; };
        std::string h;
        for (int lo = 0, hi = 2; lo <= kScreenCap; lo = hi + 1, hi = hi * 2) {
            const size_t k = std::upper_bound(v.begin(), v.end(), std::min(hi, kScreenCap)) - std::lower_bound(v.begin(), v.end(), lo);
            if (k) h += " " + std::to_string(lo) + "-" + std::to_string(std::min(hi, kScreenCap)) + ":" + std::to_string(k);
        }
        const size_t over = v.end() - std::upper_bound(v.begin(), v.end(), kScreenCap);
        fprintf(stderr, "stbl: head screen%s: %zu positions, candidates median %d p90 %d p99 %d max %d; histogram%s >%d:%zu; "
                "full-head forwards %llu; mismatches %llu\n", m->head6 ? " (mx6)" : "", v.size(), q(0.5), q(0.9), q(0.99), v.back(), h.c_str(), kScreenCap,
                over, (unsigned long long)m->hs_fallback, (unsigned long long)m->hs_bad);
    }
    if (m && !m->dss_counts.empty()) {  // STBL_DS_SCREEN
        std::vector<int> v = m->dss_counts;
        std::sort(v.begin(), v.end());
        auto q = [&](double f) { return v[std::min(v.size() - 1, (size_t)(f * v.size()))]; };
        fprintf(stderr, "stbl: draft screen: %zu drafts, candidates median %d p90 %d p99 %d max %d; full-head fallbacks %llu; "
                "mismatches %llu%s\n", v.size(), q(0.5), q(0.9), q(0.99), v.back(), (unsigned long long)m->dss_full,
                (unsigned long long)m->dss_bad, m->ds_chk ? "" : " (unchecked)");
    }
    if (m && m->dump) fclose(m->dump);
    if (m && m->dump_routes) fclose(m->dump_routes);
    if (m && m->dump_moe) fclose(m->dump_moe);
    if (m && m->dump_attn) fclose(m->dump_attn);
    if (m && m->costlog) fclose(m->costlog);
    if (m && m->draft_topk) fclose(m->draft_topk);
    if (m && m->draft_ext_log) fclose(m->draft_ext_log);
    if (m && m->conf_log) fclose(m->conf_log);
    if (m && m->guess_log) fclose(m->guess_log);
    if (m && m->conf_rounds)
        fprintf(stderr, "stbl: conf auto: draft blocks %.2f ms, first draft (output head + markov) %.2f ms, later markov step "
                "%.2f ms; rate %.2f tok/s over the last rounds; verify fit %.1f + %.1f ms x positions\n", m->dc_b * 1e3, m->dc_hm * 1e3,
                m->dc_m * 1e3, m->rt_tok / m->rt_sec, m->fit_a * 1e3, m->fit_s * 1e3);
    if (m && m->ds_nowait) {  // STBL_DS_NOWAIT
        auto f = [&](int k) {
            return std::to_string(m->ds_nw[0][k]) + "/" + std::to_string(m->ds_nw[1][k]) + "/" + std::to_string(m->ds_nw[2][k]);
        };
        fprintf(stderr, "stbl: draft no-wait (mask %d, K %d): %llu drafts; per block 1/2/3: left out %s, over K waited %s, background "
                "reads %s, misses read at once %s, waited in flight %s\n", m->ds_nowait, m->ds_nowait_k,
                (unsigned long long)m->ds_nw_drafts, f(0).c_str(), f(1).c_str(), f(2).c_str(), f(3).c_str(), f(4).c_str());
    }
    if (m && m->spec_pf && m->spec_wait > 0) fprintf(stderr, "stbl: spec wait threshold %.2f ms\n", m->spec_wait);
    if (m && m->spec_pf)
        fprintf(stderr, "stbl: spec prefetch: guesses on time %llu, late %llu, reads issued %llu; at their layer: routed and "
                "landed %llu, routed not landed %llu, unrouted read %llu, unrouted cancelled %llu; stale cancelled %llu\n",
                (unsigned long long)m->sp_pf[0], (unsigned long long)m->sp_pf[1], (unsigned long long)m->sp_pf[2],
                (unsigned long long)m->sp_use[0], (unsigned long long)m->sp_use[1], (unsigned long long)m->sp_use[2],
                (unsigned long long)m->sp_use[3], (unsigned long long)m->sp_use[4]);
    if (m && m->wave)
        fprintf(stderr, "stbl: wave: launches %llu, experts computed %llu, pairs computed %llu, used %llu, row differed %llu, "
                "weight differed %llu, experts skipped %llu, position 0 blocked %llu\n",
                (unsigned long long)m->wave_st[0], (unsigned long long)m->wave_st[7], (unsigned long long)m->wave_st[1],
                (unsigned long long)m->wave_st[2], (unsigned long long)m->wave_st[3], (unsigned long long)m->wave_st[5],
                (unsigned long long)m->wave_st[6], (unsigned long long)m->wave_st[4]);
    if (m && m->spec_pf && m->spec_stats) {
        static const char *const gn[5] = {"last layer", "nothing to read", "under STBL_SPEC_MIN", "under STBL_SPEC_WAIT", "guessed"};
        for (int k = 0; k < 2; k++)
            for (int g = 0; g < 5; g++)
                fprintf(stderr, "stbl: spec gate: %s, %s: layers %llu, stalled %llu, wait %.1f ms\n", k ? "several positions" : "one position",
                        gn[g], (unsigned long long)m->sp_gate[k][g], (unsigned long long)m->sp_gstall[k][g], m->sp_gms[k][g]);
        fprintf(stderr, "stbl: spec guess: GPU %.3f ms each over %llu; on time: queued to issued %.3f ms each; late dropped %llu\n",
                m->sp_gpu_ms / std::max<uint64_t>(m->sp_gpu_n, 1), (unsigned long long)m->sp_gpu_n,
                m->sp_host_ms / std::max<uint64_t>(m->sp_pf[0], 1), (unsigned long long)m->sp_drop);
    }
    if (m && m->spec) {
        fprintf(stderr, "stbl: spec guesses %llu, GPU %.3f ms each\n", (unsigned long long)m->sp_runs,
                m->sp_ms / std::max<uint64_t>(m->sp_runs, 1));
        if (m->spec == 2)
            fprintf(stderr, "stbl: spec check %llu / %llu layers identical\n", (unsigned long long)m->sp_check[1],
                    (unsigned long long)m->sp_check[0]);
        if (m->spec_log) fclose(m->spec_log);
    }
    if (m && m->ev_long > 0) fprintf(stderr, "stbl: evict long: switched on %llu times\n", (unsigned long long)m->ev_long_switches);
    if (m && m->dslot)
        fprintf(stderr, "stbl: direct slot: %llu eviction candidates skipped as still read; cache check %llu pieces, %llu differ\n",
                (unsigned long long)m->ds_skip, (unsigned long long)m->cc_n.load(), (unsigned long long)m->cc_bad.load());
    if (m && m->ev_scans)
        fprintf(stderr, "stbl: evict scans %llu, %.1f ms in all (%.2f us each), %.0f slots looked at each\n",
                (unsigned long long)m->ev_scans, m->ev_scan_ms, 1e3 * m->ev_scan_ms / m->ev_scans, (double)m->ev_seen / m->ev_scans);
    if (m && m->pf_adapt) {
        fprintf(stderr, "stbl: pf value: beta %.4f ms per demand piece, gamma %.4f ms per white piece in flight at routing, bandwidth %.4f ms "
                "per white piece, over %llu read waits\n", m->pa_beta, m->pa_gamma, m->pa_bw, (unsigned long long)m->pa_waits);
        for (int f = 0; f < 4; f++) fprintf(stderr, "stbl: pf fit %d: beta %.4f gamma %.4f\n", f, m->pa_fb[f][0], m->pa_fb[f][1]);
        static const char *src[3] = {"router", "stall", "router+2"}, *band[6] = {"0", "1", "2", "3", "4-5", "6+"};
        for (int k = 0; k < stbl_model::kPaB; k++) {
            const uint64_t *c = m->pa_cnt[k];
            if (!c[0] && !c[9]) continue;
            fprintf(stderr, "stbl: pf bucket %s rank %s %s: issued %llu, on time %llu, late %llu, taken %llu, unrouted read %llu, useful pieces %llu, "
                    "white pieces %llu, white in flight at routing %llu, polluting misses %llu, held back %llu, useful in flight %llu; value now %.4f ms per guess%s\n",
                    src[k / 12], band[k / 2 % 6], k % 2 ? "several" : "one", (unsigned long long)c[0], (unsigned long long)c[1],
                    (unsigned long long)c[2], (unsigned long long)c[3], (unsigned long long)c[4], (unsigned long long)c[5],
                    (unsigned long long)c[6], (unsigned long long)c[7], (unsigned long long)c[8], (unsigned long long)c[9],
                    (unsigned long long)m->pa_fly[k], pa_value(m, k), m->pa_off[k] ? " (off)" : "");
        }
    }
    if (m && (m->pf_abandon || m->pf_refine))
        fprintf(stderr, "stbl: prefetch abandoned %llu, dropped by the next guess %llu, promoted from background %llu\n",
                (unsigned long long)m->pf_abandoned, (unsigned long long)m->pf_refined, (unsigned long long)m->pf_promoted);
    if (m && m->nur_n)
        fprintf(stderr, "stbl: nursery: demand reads %llu, prefetch reads %llu, hits %llu, promoted %llu (%llu at prefills), dropped "
                "unused %llu, dropped below %d uses %llu, reads to the cache (no free slot) %llu\n", (unsigned long long)m->nur_stat[0],
                (unsigned long long)m->nur_stat[1], (unsigned long long)m->nur_stat[2], (unsigned long long)m->nur_stat[3],
                (unsigned long long)m->nur_stat[7], (unsigned long long)m->nur_stat[4], m->nur_promote,
                (unsigned long long)m->nur_stat[5], (unsigned long long)m->nur_stat[6]);
    if (m && m->pf_defer)
        fprintf(stderr, "stbl: prefetch staging: staged pieces %llu, dropped unused %llu, copied while the GPU waited %llu\n",
                (unsigned long long)m->pf_staged, (unsigned long long)m->pf_unused, (unsigned long long)m->pf_idle_copied);
    if (m && (m->pf_prob > 0 || m->pf2_prob > 0))
        for (int src = 0; src < 2; src++) {
            fprintf(stderr, "stbl: prefetch hit rate %s (rank: 1 / 2 / 3 / 4+ positions):", src ? "after next" : "next layer");
            for (int r = 0; r < 8; r++) {
                fprintf(stderr, " r%d", r);
                for (int b = 0; b < 4; b++) fprintf(stderr, "%s%.0f%%", b ? "/" : " ", 100.0 * hit_rate(m, src, r, b + 1));
            }
            fprintf(stderr, "\n");
        }
    if (m && m->trace) {
        if (FILE *f = fopen(m->trace_path.c_str(), "w")) {
            std::lock_guard<std::mutex> lk(m->tr_mu);
            for (const auto &ev : m->tr) fprintf(f, "%.3f %c %d %d\n", ev.t, ev.k, ev.layer, ev.e);
            fclose(f);
        }
    }
    if (m) {
        {
            std::lock_guard<std::mutex> lk(m->pf_mu);
            m->pf_stop = true;
        }
        m->pf_cv.notify_all();
        for (auto &t : m->pf_threads) t.join();
        if (m->ur) {
            {
                std::lock_guard<std::mutex> lk(m->ur->mu);
                m->ur->stop = true;
            }
            m->ur->cv.notify_all();
            m->ur->th.join();
            close(m->ur->fd);
        }
        if (m->eur) close(m->eur->fd);
    }
    if (m && m->direct)
        for (int d : m->rfd) close(d);
    delete m;  // device memory is released with the process
}

}  // extern "C"

#include "session.cuh"
