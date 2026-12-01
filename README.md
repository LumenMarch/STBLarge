<!-- README.zh-CN.md is this page in 简体中文: change them together. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/logo-dark.png">
    <img src=".github/assets/logo.png" alt="STBLarge" width="440">
  </picture>
</p>

<p align="center"><sub><b>English</b>&ensp;·&ensp;<a href="README.zh-CN.md">简体中文</a></sub></p>

DeepSeek-V4.1-Flash-1017 at full precision on a single DGX Spark (GB10, 121 GiB unified memory, one NVMe drive): the routed experts are streamed from the SSD, and the output (greedy decoding) agrees with the official implementation to within the official code's own summation-order differences ([Correctness](#correctness)).

The engine is one core shared by every model plus a recipe per model (`stbl/models/<model_type>/`). DeepSeek-V4.1-Flash-1017's recipe is on main; the recipes for Hy4-flash and GLM-5.3-Flash are on separate branches.

## Measured speed

Commit 678a1b9, the default memory use (no `--reserve`: the expert cache takes all the memory it can). Every sample starts cold and runs to its natural length, and **every run is token-for-token identical to the engine's anchor outputs**. Generation speed is the highest of three runs of the default configuration, and excludes prefill. The table's three runs were measured at c0a2531; three runs at 678a1b9 replace them once done. Since c0a2531, 678a1b9 adds: eviction skips expert-cache slots still in use; small caches whose layer-wise prefill pool runs short make room instead of stopping; prefetch outcome counters; load-time checks (failed kernel launches, too few cache slots for one forward, an output head that is not BF16); the core shared with the other models' recipes; and the draft head's acceptance curve and long-block offset refitted on prompts outside the speed suite. In the default configuration the skip, the small-cache path and the checks never fire, and outputs stay token-for-token identical; on four samples (two runs each) the refitted values are within 0.2% of the build before it, +0.01% on average.

| Category | Sample | Input tokens | Generated tokens | Tokens per forward pass | Generation tok/s |
| --- | --- | --- | --- | --- | --- |
| Code | `c-hashtable` | 37 | 910 | 6.3 | 30.0 |
| Code | `py-lru` | 31 | 1024 | 4.6 | 25.4 |
| Tool calling (BFCL v4) | `bfcl-simple_python_0` | 365 | 82 | 5.8 | 22.6 |
| Tool calling (BFCL v4) | `bfcl-parallel_0` | 357 | 114 | 5.7 | 21.9 |
| Multi-turn agent (τ-bench) | `tau-airline-113` | 5267 | 3549 | 3.4 | 20.9 |
| Tool calling (BFCL v4) | `bfcl-multiple_0` | 685 | 95 | 5.2 | 20.7 |
| Long input (LongBench v2) | `lbv2-66fcf2f2` | 22435 | 512 | 2.8 | 19.9 |
| Chat | `chat` | 28 | 736 | 2.1 | 19.8 |
| Long input (LongBench v2) | `lbv2-66f39aa7` | 15834 | 512 | 2.5 | 18.5 |
| Long output (LongBench-Write) | `lbw-en-98` | 15 | 4594 | 1.9 | 17.9 |
| Long output (LongBench-Write) | `lbw-zh-95` | 40 | 3272 | 1.6 | 17.6 |
| Prose | `zh-essay` | 24 | 632 | 1.7 | 17.4 |
| Prose | `en-story` | 29 | 1024 | 1.6 | 17.1 |
| **Mean of 13 samples** |  |  |  |  | **20.76** |

- The three runs' 13-sample means were 20.728 / 20.690 / 20.720 (mean 20.71), all measured more than a day after boot, on the machine's steady plateau.
- "Tokens per forward pass" is the average number of tokens each forward pass produces: the draft head guesses several tokens, the main model verifies them in one forward pass, and every correct guess is kept. Code and tool calls have regular formats that are easy to guess, at 5 to 6 tokens per pass, so they are the fastest (`c-hashtable` at 30.0 tok/s); prose has free word choice, at about 1.6 tokens per pass, so it is the slowest.
- Variation: repeated runs of the same configuration usually differ by 1–2% per sample, and by about ±2.5% on long-input samples. A sample of only a few dozen tokens can differ by about 8%, since one more or one fewer accepted draft token adds or removes a whole pass.
- Long uptime: after the machine has been up for many days the same build can run about 5% slower (seen after 12 days; a reboot restored it). Compare speeds only between runs taken close together, and reboot before measuring if the numbers look low. Long contexts and a `--reserve` (smaller expert cache) are slower by design, not by drift.
- Prefill: about 196 tok/s at around 20k tokens (`lbv2-66fcf2f2`, 22.4k tokens in 114 s).
- 1M-token context: prefill averages about 110 tok/s, about 2.5 hours in total (commit d746fda). It slows down as the context grows (about 141 tok/s over the first 512k tokens, about 81 tok/s over the last 232k), because the sparse-attention indexer (the scorer that picks which past blocks to attend to) scans the whole existing context at every position. Generation on a full context reaches 14.6 tok/s (commit 52089ff).

## Correctness

- The 13 benchmark samples are token-for-token identical to the engine's anchor outputs (greedy decoding, full length).
- The engine was checked layer by layer against a pure-PyTorch reference of the official model (`ref/`). The reference and the official implementation (the official `model.py` with its TileLang kernels) differ by as much as the official code does when only the order of sums changes. Teacher-forced over 128 positions of `en-story`: the anchor token's logit differs by a median of 0.52 (sums reordered: 0.57), and the top token differs at 12 of 128 positions (sums reordered: 13). The two sets of kernels compute the same arithmetic; the small summation-order differences grow through FP8 activation quantization and router flips.

## Optimizations

None of the optimizations change the output (bit-for-bit or token-for-token identical). Most can be turned off one by one with `STBL_*` environment variables.

- **SSD streaming + expert cache**: io_uring reads experts at 11–12 GB/s, and experts land in cache slots in the official layout, unchanged. Eviction goes by decayed usage, with a different eviction policy for long outputs. On DeepSeek-V4.1-Flash the eviction tail defaults to half the expert cache's slots (`STBL_DS_EVICT_FRAC`, default 0.5; 0 restores the tail derived from the weights, 1024 / 4096 for long outputs). Optionally (`STBL_DIRECT_SLOT=1`, off by default) the cache slots live in host NUMA memory and io_uring reads experts straight into them with O_DIRECT, which saves one staging copy; it is off by default because pinning each read's pages costs kernel time that varies with how that memory was mapped at load, which made decoding slower and less steady than reading through the registered staging buffers. Without io_uring (`STBL_URING=0`), a pool of reader threads reads the same pieces with plain O_DIRECT reads.
  - The Hy4-flash recipe turns it on by default (`STBL_DIRECT_SLOT=0` turns it off). Measured with `STBL_F12=1 STBL_F12_RES=1`: decode tok/s +0.70% (en-story), +0.85% (zh-essay), +1.45% (c-hashtable), as the expert and resident kernels no longer share memory bandwidth with the staging copy. Costs: the load takes about 8 s longer; about 36-52 fewer cache slots; page tables about 15 -> 207 MB and 10-17 s more kernel time a run (each read pins its pages); when host memory is fragmented, a load now and then swaps out some of the engine's own pages (1 of 12 timed loads in the latest comparison, 18 MB, no visible change in speed). DeepSeek and GLM keep it off (GLM's entropy-coded store refuses it).
- **Prediction and scheduling**: the next layer's router guesses the experts it will need ahead of time and prefetches them; a wrong guess stops its read at once. Demand reads come first, and prefetches yield as needed.
- **Putting the wait to use**: while waiting on the disk, the engine computes the next layer's routing and the experts already in the cache; a missing expert's gate / up matrices are computed as soon as they land.
- **Dynamic MTP (draft head)**: the official DSpark draft head guesses several tokens at once, and confidence plus an online cost measurement decide how many to verify; uncertain drafts are skipped. When a draft needs an expert that is not in the cache, the draft does not wait for the disk: that expert counts as zero this time and is read in the background (`STBL_DS_NOWAIT=0` to turn off).
- **Screened output head**: a low-precision copy (MXFP6, built from the official BF16 head at load time and shared by the main and draft heads) scores every row, an error bound proves the candidate range, and only the candidate rows are computed exactly (`STBL_HEAD_MX6=0` to go back to the FP8 copy).
- **GPU kernels**: small-kernel fusion, segmented CUDA Graphs and programmatic dependent launch; the expert kernels and GEMVs run close to memory bandwidth. The mHC coefficients of the next sublayer (dot products + Sinkhorn) ride in the grid of a later large GEMV, off the critical path (`STBL_HC_RIDE=0` to turn off; `STBL_KOLD`, the older kernels, turns it off by itself).
- **Long input and long context**: layer-wise prefill (5–6× faster on long inputs); prefill and decoding read the Engram table with O_DIRECT, so it takes no page cache and the engine's own pages are not pushed into swap (`STBL_ENG_DIRECT=0` to turn off, `=1` for prefill only). The indexer scores in batches and only scores candidate blocks.
  - The Hy4-flash recipe computes the layer-wise prefill's matrix products with a batched kernel by default (`STBL_PF_XBATCH`): the routed experts (F12), the packed resident matrices (shared expert, routed_expert_down / up_proj, layer 0's dense gate / up) and the attention's linear_gate, q_a_proj, kv_a_proj_with_mqa, q_b_proj and o_proj read each matrix's weights once for up to 64 positions instead of once for 8; every output is bit for bit the decode kernels' (full-vocabulary logits too). Switches: `STBL_PF_XBATCH` 1 = the batched kernel (the recipe's default), 0 = the decode kernels 8 positions at a time, 2 = check (the decode kernels' outputs are used, then the batched kernel's are compared with them bit for bit); `STBL_PF_XBATCH_MASK` picks the parts, bit 1 the experts, bit 2 the packed resident matrices, bit 4 the attention (the recipe's default 7). A value set is used as is; the load prints a line for each default it sets. Expert items of fewer than 16 positions and resident or attention products of at most 8 positions stay with the decode kernels (they read the weights once for those as well). Measured (development, `lbv2-66f39aa7`, 17,411 positions, prefill seconds, two runs each): experts + resident matrices 230.3 / 231.9 -> 164.8 / 167.5 s, then the attention 164.6 / 166.0 -> 116.5 / 116.7 s, about 231 -> 117 s in all; `tau-airline-113` (first 3 turns) 63.6 -> 58.3 -> 46.4 s and `bfcl-multiple_0` 18.3 -> 17.8 -> 16.2 s (one run each); decode tok/s unchanged. DeepSeek and GLM keep their own paths. The strided prefill kernel `STBL_PF_STRIDED` is in the build and off on Hy4-flash (it only takes the routers and layer 0's down_proj here, about 1.4 of 231 s).
- **Resident server**: session state is swapped between GPU memory and host memory, and a resumed session is bit-for-bit identical to one that never switched.

## Usage

Requires a DGX Spark (CUDA 13, `sm_121`), Python 3.12, and about 520 GB of NVMe space for the official weights (475 GiB, 510 GB).

```bash
git clone https://github.com/joyzhang14-14/STBLarge.git && cd STBLarge
python3 -m venv .venv && . .venv/bin/activate && pip install -e .   # installs the stblarge command
make -C stbl                                                        # builds the engine, stbl/libstbl.so
stblarge run deepseek-ai/DeepSeek-V4.1-Flash-1017 -p "Introduce yourself in one sentence."
```

- The model argument can be a Hugging Face repo name (downloaded automatically on first use) or a local directory; the official safetensors are read directly, with no format conversion.
- `pip install -e .` installs only what running needs (tokenizers, numpy, huggingface_hub; no PyTorch). The engine reads `config.json` itself and the Engram hash layout from `stbl/meta/`, made in advance from the official tokenizer (for another checkpoint: `python stbl/ckpt_meta.py DIR --write`). Tests, benchmarks and the official reference implementation need the dev extra: `pip install -e ".[dev]"` (PyTorch and others).
- Memory for other programs, with the same output: `--reserve GIB` leaves that many GiB free beyond the engine's own headroom (4 GiB plus 4 KiB per position of the context). The default 0 gives STBLarge the whole machine (fastest); `serve` by default leaves 15 GiB free in all (`--reserve 10.75` at its default context of 65536). The older `--mode turbo` (= `--reserve 0`) and `--mode agent` (= 11 GiB less 4 KiB per position of the context) still work. The expert cache sizes itself from free memory.
- The first load on a machine measures the SSD's read speed, the read latency and the GPU's read bandwidth once (about 0.8 s) and keeps them in `calib.json` in the state directory (`~/.cache/stblarge`, or `--state-dir`); later loads read the file. The drive speed is measured with 2 MiB O_DIRECT reads at random places in the experts, at the io_uring depth, 5 to 10 passes of 1 GiB; if something else was using the drive meanwhile, or the passes disagree, the value is used for that load only and measured again at the next. Read-ahead depths follow from these numbers and the model's shape (`STBL_CALIB=redo` measures again; `STBL_DISK_GBPS` fixes the drive speed, in GB/s as this self-test measures it: 10.72 on the reference Spark).

### Lossless expert stores (optional)

Two models can read their routed experts from a smaller copy on the drive that decodes back to the official bytes exactly (outputs are token for token the same, with full-vocabulary logits bit for bit equal). Each is made once per checkpoint and then turned on with its switch; without the switch the engine reads the official weights as before, and with it a copy that does not match the checkpoint stops the load with an error.

| Model | Store | Make it | Turn it on | Drive space |
|---|---|---|---|---|
| Hy4-flash (BF16 experts) | 12-bit packing, decoded inside the expert kernel; the cache holds the packed form (about 32% more experts) | `make -C stbl f12conv && stblarge f12-convert tencent/Hy4-flash` | `STBL_F12=1` | about 0.76 x the expert bytes (225 GB) |
| GLM-5.3-Flash (FP8 experts) | entropy coding of the exponents, decoded by CPU threads as a piece lands | `make -C stbl entconv && stblarge ent-convert zai-org/GLM-5.3-Flash` | `STBL_ENT=1` | about 0.83 x the expert bytes (about 259 GB, sparse files) |

- The copy goes beside the checkpoint (`<checkpoint>.f12`, `<checkpoint>.ent`; `--out` and `STBL_F12=<dir>` / `STBL_ENT=<dir>` for another place) and keeps 100 GB free besides (`--min-free-gb`). The converter reads every layer back and compares it with the official bytes before keeping it, can resume after an interruption, and writes its manifest (the checkpoint's identity) last; the load checks the manifest and decodes a few random experts against the official bytes. One store a load.
- Copy an `.ent` directory with `cp` or `rsync -S` (it is sparse).

#### Hy4-flash: 12-bit packed experts (`STBL_F12`)

- **Turn it on explicitly:** `STBL_F12=1` (or `STBL_F12=<dir>`). It is never on by default.
- **What it does:** the BF16 expert weights are stored as 12-bit codes plus an escape list (152.7 MB, kept on the device); the expert kernel decodes them as it reads, and the cache holds the packed form, so about 32% more experts fit. Outputs are token for token the same, full-vocabulary logits bit for bit equal.
- **Measured (development, two samples, same build, natural length):** en-story x1.42, c-hashtable x1.81 decode tok/s; the cold bytes read per token drop to about 0.48 x.
- **Expert kernel (`STBL_F12_NCOL`, default 2):** the packed experts' products go through `kc5_f12`, a kernel per column count (the count a template constant) that stages the activations in shared memory; a launch of mixed column counts runs its NC 0 instance, which takes each matrix's own count. Outputs are the same as the original kernel `k_gemv_f12_cols`'s, bit for bit (full-vocabulary logits too). With it on, the first expert launch prints one line `stbl: STBL_F12_NCOL: on, 2 (...)`. `STBL_F12_NCOL=0` restores `k_gemv_f12_cols`; `=1` picks `k_gemv_f12_n<NC>` (the launch's largest column count a template constant).
  - **Measured (development, five samples, 512 tokens or natural length, against `k_gemv_f12_cols`, the same configuration):** decode tok/s +1.36% (en-story), +1.26% (c-hashtable), +1.59% (zh-essay), +1.31% (lbw-en-98), +0.65% (bfcl-simple_python_0); none slower.
- The prefetch depth and `SPEC_CAP` derived at load count the official expert bytes, so the store does not change them (7 / 44 on a DGX Spark, the same as without it).
- **Limits:** verified on Hy4-flash's BF16 experts only.

#### Hy4-flash: packed resident matrices (`STBL_F12_RES`)

- **Make the copy** (once per checkpoint, CPU only, about 5 minutes): `make -C stbl f12resconv`, then `stbl/f12resconv --model-type hy_v4_flash <checkpoint> <checkpoint>.f12res 'model.layers.{L}.self_attn.linear_gate.weight' 'model.layers.{L}.self_attn.q_b_proj.weight' 'model.layers.{L}.self_attn.o_proj.weight' 'model.layers.{L}.mlp.shared_experts.gate_proj.weight' 'model.layers.{L}.mlp.shared_experts.up_proj.weight' 'model.layers.{L}.mlp.shared_experts.down_proj.weight' 'model.layers.{L}.mlp.routed_expert_down_proj.weight' 'model.layers.{L}.mlp.routed_expert_up_proj.weight' 'model.layers.{L}.mlp.gate_proj.weight' 'model.layers.{L}.mlp.up_proj.weight' 'model.layers.{L}.engram_layer.key_projs.0.weight' 'model.layers.{L}.engram_layer.key_projs.1.weight' 'model.layers.{L}.engram_layer.key_projs.2.weight' 'model.layers.{L}.engram_layer.key_projs.3.weight' 'model.layers.{L}.engram_layer.value_proj.weight' 'model.dfly_layers.{L}.self_attn.q_b_proj.weight' 'model.dfly_layers.{L}.self_attn.linear_gate.weight' 'model.dfly_layers.{L}.self_attn.o_proj.weight' 'model.dfly_layers.{L}.mlp.gate_proj.weight' 'model.dfly_layers.{L}.mlp.up_proj.weight' 'model.dfly_layers.{L}.mlp.down_proj.weight' 'model.dfly_layers.mtp_fusion.eh_proj.weight' 'model.dfly_layers.hidden_correction.gate_proj.weight' 'model.dfly_layers.hidden_correction.up_proj.weight' 'model.dfly_layers.hidden_correction.down_proj.weight'`. Every block is read back and decoded against the official bytes before it is kept; the manifest (the checkpoint's identity, each matrix's place, shape and CRC32C) is written last.
- **On by default** when `<checkpoint>.f12res` (with its res.manifest) is there; `STBL_F12_RES=0` turns it off, `STBL_F12_RES=<dir>` uses another directory. It goes with `STBL_F12` or without it, and refuses `STBL_HY_SCOUT_Q4`.
- **What it does:** every layer's linear_gate, q_b_proj and o_proj stay resident in a 12-bit form laid out for the wide-row GEMV (about 0.75 x their BF16 bytes); the GEMV kernel decodes as it reads, bit for bit what the BF16 matrices give. The load checks every block's CRC32C and row records and decodes a few random matrices against the official bytes (`STBL_F12_RES_SAMPLE`, default 4).
- **Measured (development, three samples, with `STBL_F12=1`, all 126 matrices packed):** decode tok/s +8.02% (en-story), +8.36% (zh-essay), +5.92% (c-hashtable); resident 14.9 -> 12.9 GB; load 56.7 -> 45.0 s; about 220 more expert cache slots.
- **Which matrices:** the patterns above pack, besides every layer's linear_gate / q_b_proj / o_proj, the shared expert's gate / up / down, routed_expert_down_proj / up_proj, Engram's key_projs and value_proj, layer 0's dense gate_proj / up_proj, and the DFly draft head's q_b_proj / linear_gate / o_proj, MLP, mtp_fusion.eh_proj and hidden_correction (387 matrices in all). A pattern without `{L}` names one tensor.
  - The manifest says which matrices are packed: the load reads those in their wv12 form and the others BF16, so leaving a pattern out leaves that class BF16. A directory made with the attention's three patterns only (126 matrices) loads and runs exactly as before.
  - The draft head's matrices are taken by its own load (`STBL_DSPARK`), checked there; without the draft head they are not loaded. q_a_proj / kv_a_proj_with_mqa (main model and draft head), kv_b_proj, the routers, the output head and layer 0's down_proj stay BF16.
  - Products are bit for bit the BF16 ones (the same wv12 kernel). Merged launches of two BF16 matrices (STBL_GEMV_MERGE) become one launch per packed matrix; the layer-wise prefill computes a packed matrix's products 8 columns at a time, or with the batched kernel (`STBL_PF_XBATCH`, above) up to 64.

#### GLM-5.3-Flash: entropy-coded experts (`STBL_ENT`)

- **Make the copy** (once per checkpoint, CPU only): `make -C stbl entconv && stblarge ent-convert zai-org/GLM-5.3-Flash`.
  - Writes `<checkpoint>.ent` beside the checkpoint: 257 GB on the drive for 312 GB of expert bytes (0.825; sparse files).
  - Needs at least 0.86 x the expert bytes plus 100 GB free before it starts (`--min-free-gb`); before every layer it checks again that a whole uncoded layer plus that reserve still fits.
  - About 4 minutes on a DGX Spark (16 threads; `--threads`, default all CPUs).
  - Every layer is read back and decoded against the official bytes before it is kept. An interrupted run resumes. The manifest (the checkpoint's identity, and CRC32C of the index and the code tables) is written last.
- **Turn it on explicitly:** `STBL_ENT=1` (or `STBL_ENT=<dir>`). It is never on by default.
  - The load checks the manifest against the checkpoint and decodes 4 random experts against the official bytes (`STBL_ENT_SAMPLE`); any mismatch stops the load.
  - Needs the io_uring reader (the default); refuses `STBL_URING=0`, `STBL_NURSERY`, `STBL_DIRECT_SLOT` and `STBL_PF_DEFER`.
- **What it does:** the drive reads the coded pieces; CPU threads decode each 2 MiB piece as it lands; the cache and the GPU see the official FP8 bytes. Outputs are token for token the same, full-vocabulary logits bit for bit equal.
- **Measured (development, two samples, same build, natural length):** en-story x1.084, c-hashtable x1.162 decode tok/s.
  - The gain is the 0.825 bytes read, less the time a needed piece waits to be decoded (read speed 0.94-0.96 of plain).
  - Plus more tokens confirmed per forward, because the online verify-length fit sees cheaper positions.
- **Decode threads are chosen at load.**
  - CPUs: the lowest kind of core by `cpu_capacity` among the process's CPUs, leaving the faster cores to the engine's own threads (at least 3 CPUs are always left out).
  - Count: enough for the calibrated drive speed at 70% utilisation, from a self-test of the real decode on those CPUs (8 pieces; 41-51 ms of load time, occasionally about 100 ms; it is part of the load, not of generation).
  - On a DGX Spark: 9 threads on the A725 cores.
  - `STBL_ENT_THREADS` / `STBL_ENT_CPUS` override for measurements; `STBL_ENT_STATS=1` prints per-piece timings at the close.
- **Limits:** verified on GLM-5.3-Flash's FP8 experts only. If the slowest kind of core cannot keep up with the drive, the thread count stops at that kind's CPUs (faster cores are not borrowed).

#### GLM-5.3-Flash: packed resident attention matrices (`STBL_F12_RES`)

- **Make the copy** (once per checkpoint, CPU only, under a minute): `make -C stbl f12resconv`, then `stbl/f12resconv --model-type glm5_next --not-bf16 pass <checkpoint> <checkpoint>.f12res 'model.language_model.layers.{L}.self_attn.q_proj.weight' 'model.language_model.layers.{L}.self_attn.k_proj.weight' 'model.language_model.layers.{L}.self_attn.v_proj.weight' 'model.language_model.layers.{L}.self_attn.o_proj.weight'`.
  - `--not-bf16 pass` passes over the matching tensors that are not 2-D BF16 and counts them: the MLA layers' and the draft head's `o_proj` are FP8 and share the name of the KDA layers' BF16 one (12 passed over). Without it the converter stops at the first one, as before.
  - Writes 136 matrices: 9.13 GB -> 6.89 GB (0.755). Same checks and manifest as for Hy4-flash.
- **Turn it on explicitly:** `STBL_F12_RES=1` (or `STBL_F12_RES=<dir>`), the same switch and directory rule as Hy4-flash. It is never on by default; it goes with `STBL_ENT` or without it.
- **What it does:** the KDA attention's q / k / v / o projections stay resident in the 12-bit wide-row form and go through the same GEMV kernel as Hy4-flash's, bit for bit what the BF16 matrices give. The layer-wise prefill decodes each layer's four matrices back to BF16 once a pass, into 268 MB borrowed from the expert cache for the prefill, and runs the same prefill GEMM as on the checkpoint's matrices.
- **Measured (development, three samples, 512 tokens, against the same `STBL_ENT=1 STBL_EVICT_TAIL=3072 STBL_EVICT_LONG=1024,3072,256` without it):** decode tok/s +5.26% (en-story), +5.06% (zh-essay), +4.39% (c-hashtable); about 100 more expert cache slots (resident 9.13 -> 6.89 GB), and the packed attention kernels read less per token.
- **Recommended GLM-5.3-Flash configuration:** `STBL_ENT=1 STBL_F12_RES=1 STBL_EVICT_TAIL=3072 STBL_EVICT_LONG=1024,3072,256`. The two stores are explicit switches. The eviction tail 3072 is the value measured with this machine's cache slots (about 0.73 x the slots; the default derived from the weights is 768); the tail as a fraction of the slots is the default on DeepSeek-V4.1-Flash only (0.5); on GLM-5.3-Flash and Hy4-flash a shared fraction measured no better, so GLM keeps this value separately.

## Server

```bash
stblarge serve deepseek-ai/DeepSeek-V4.1-Flash-1017   # defaults to 127.0.0.1:8008, ctx 65536
```

- OpenAI-compatible: `/v1/chat/completions` (`stream`, `tools`), `/v1/completions`; Anthropic-compatible: `/v1/messages` (`stream`, `tools`, `thinking`). Also `/health`, `/v1/models`, `/metrics`, `/tokenize`, `/detokenize`.
- Multi-turn sessions (`conversation_id`) only prefill what is new; the system prompt + tool list prefix is computed once; the expert cache manifest is read back after a restart.
- `--host`, `--port`, `--ctx` and `--api-key` work as in vLLM / llama-server. Greedy decoding only (`temperature` and `top_p` are accepted but have no effect), one request at a time.
