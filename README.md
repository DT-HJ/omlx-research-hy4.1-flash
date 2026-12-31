# oMLX — Hy4.1 Flash Optimization Fork (`omlx-research-hy4.1-flash`)

## 2026-12-31 23:25 KST · `jundot/omlx@5883092a` — Synced Upstream `#7368` (`pr/hy4-swa-nax`) and Standalone ABBA E2E

Synced the pre-submit review fixes from upstream **[`jundot/omlx#7368`](https://github.com/jundot/omlx/pull/7368)** (`4392bf40` / standalone `f8cbb065`, `perf(hy4): add M5 NAX split-operand sliding-window attention with hi/lo fp16 probs`) into the 12-PR stack and rebased stacked commits `#6` (`bc562d0e`) through `#12` (`abb7498e`):

- **Synced [`#7368`](https://github.com/jundot/omlx/pull/7368) review fixes**:
  - Removed the 25-line 2D `MultiLinear` branch in `omlx/patches/hy_v4/layers.py` after full `(B, L, Kn)` sweeps showed it was 15–80% slower than 3D `MultiLinear` across `L = 17–4096` (due to `29.4 MiB` weight transpose copies and non-contiguous `swapaxes` copies), checked `swa_nax.available()` up front, and moved the check ahead of `if mask is None:`.
  - Fixed a permanent CPU latch in `swa_nax.available()` by running the compile probe inside `with mx.stream(mx.gpu):`, added `sinks`/`left_padding`/`q_offset` bounds guards against GPU OOB reads, replaced `vec<half, 8>` pointer casts with aligned `threadgroup vec<half, 8>`, and replaced 36 redundant parametrized cases with 5 boundary cases plus CPU non-latch/guards and `Attention._prefill()` + `BatchRotatingKVCache` integration/fallback tests.
- **Standalone `omlx serve` ABBA E2E (`5883092a` vs `f8cbb065`)**:
  - Measured on **MacBook Pro M5 Max 40c, 128 GiB**, macOS `27.3.1`, MLX `0.33.0`, `tencent/Hy4.1-flash-INT4`, `hy4_engram_ssd_offload=true`, default BF16 KV, `a8_prefill=false`, `mtp_enabled=true`, `temperature=0.0`, `enable_thinking=false`, `--no-cache` (`cached_tokens=0` asserted on every request, ABBA `A1 -> B1 -> B2 -> A2`, 1 fresh server process per arm, 0 runtime `ERROR`/`Traceback` lines):

| E2E (`cached_tokens=0`) | `main` (`5883092a`) | `#7368` (`f8cbb065`) | Delta |
|---|---:|---:|---:|
| `16K` prefill (`15,065` tok) TTFT / PP | `11.159s` / `1,350 tok/s` | `10.172s` / `1,483 tok/s` | **`-8.8%` / `+9.8%`** |
| `32K` prefill (`30,183` tok) TTFT / PP | `22.539s` / `1,339 tok/s` | `20.618s` / `1,465 tok/s` | **`-8.5%` / `+9.4%`** |
| `batch=2` asymmetric (`3,673+4,591` tok) max TTFT / agg PP | `8.478s` / `975 tok/s` | `8.054s` / `1,026 tok/s` | **`-5.0%` / `+5.3%`** |
| Decode / MTP (6 timed reqs: `tok/cycle` / accept / warm backbone) | `2.68` / `77.7%` / `51.17 ms/c` | `2.63` / `77.1%` / `51.22–51.25 ms/c` | Unchanged |
| Peak wired memory (`32K`) | `92.59 GiB` | `92.64–92.68 GiB` | Unchanged |

- **Diff & verification**: `38 files, +6,513 / -213` total (`15 files, +153 / -34` outside `omlx/patches/hy_v4/` and `tests/`). `ruff check omlx/patches/hy_v4 tests/test_hy4_verify_sliding.py` (`0 errors`); `pytest` across `test_grammar.py`, `test_deepseek_v4_dspark.py`, `test_hy_v4.py`, `test_hy4_verify_sliding.py`, `test_dsa_indexer_scores_mma.py`, `test_memory_monitor_vlm_config.py` (`628 passed, 7 skipped, 0 failed`).

### 12-PR Atomic Commit Stack (`5883092a..abb7498e`)

| # | Commit | Upstream PR | Summary | Prod (`Tot+`) | Base |
|---:|---|---|---|---|---|
| 1 | `db04479d` | [`#7362`](https://github.com/jundot/omlx/pull/7362) | `fix(grammar): integrate Hy4 <think:opensource> with template grammar reasoning` | `+50/-7` (`+106`) | Standalone (`5883092a`) |
| 2 | `fa692928` | [`#7360`](https://github.com/jundot/omlx/pull/7360) | `perf(hy4): raise fp32_head GEMV row limit from 6 to 8 for DFly2.1` | `+6/-5` (`+16`) | Standalone (`5883092a`) |
| 3 | `11261054` | [`#7361`](https://github.com/jundot/omlx/pull/7361) | `perf(hy4): support 16-head dsa_decode_scores for CompressedIndexer` | `+62/-11` (`+104`) | Standalone (`5883092a`) |
| 4 | `7e870e40` | Pending | `perf(hy4): chunk NAX CompressedIndexer scoring, pool closed groups, and price Hy4 KV` | `+277/-33` (`+541`) | Stacked on #3 |
| 5 | `4392bf40` | [`#7368`](https://github.com/jundot/omlx/pull/7368) | `perf(hy4): add M5 NAX split-operand sliding-window attention with hi/lo fp16 probs` | `+468/-5` (`+680`) | Standalone (`5883092a`) |
| 6 | `bc562d0e` | Pending | `perf(hy4): prefetch Engram SSD reads during prefill and decode` | `+305/-51` (`+410`) | Stacked on #5 |
| 7 | `d864f3e7` | Pending | `perf(hy4): keep native 128x128 BlockFP8 weights with constant-LUT QMV` | `+572/-42` (`+743`) | Stacked on #6 |
| 8 | `8d2e376b` | Pending | `perf(hy4): drop materialized biases for symmetric INT4 routed MoE` | `+619/-16` (`+801`) | Stacked on #7 |
| 9 | `2a2557da` | Pending | `perf(hy4): add opt-in M5 NAX a8_prefill W8A8 for BlockFP8 linears` | `+605/-11` (`+764`) | Stacked on #8 (opt-in) |
| 10 | `88469721` | Pending | `perf(hy4): add opt-in M5 NAX a8_prefill W4A8 for symmetric INT4 MoE` | `+680/-6` (`+723`) | Stacked on #9 (opt-in) |
| 11 | `9e595da3` | Pending | `perf(hy4): pack Affine8 MLA latents into standard KVCache with NAX prefill` | `+929/-40` (`+1182`) | Stacked on #10 (opt-in) |
| 12 | `abb7498e` | Pending | `perf(hy4): attend packed Affine8 MLA KV in place during decode and verify` | `+299/-14` (`+482`) | Stacked on #11 (opt-in) |

## 2026-12-31 21:55 KST · `jundot/omlx@5883092a` — 12-PR Stack (Pruned `logits_to_keep`; Synced Upstream `#7360` / `#7361` / `#7362`)

Updated the Hy4.1 Flash stack on top of `jundot/omlx@5883092a` to drop a dead-code PR discovered during pre-submit review and sync the three PRs already submitted upstream:

- **Pruned `pr/hy4-logits-to-keep` (removed from stack)**:
  - End-to-end call-chain audit confirmed `hy_v4_vl` and `hy_v4_flash` are already in `VLMModelAdapter._SKIP_LOGITS_MODEL_TYPES` (`skip_lm_head=True` -> `skip_logits=True` skips `self.project()` on every prefill chunk) and do not set `prefills_last_token = True`. Therefore `logits_to_keep` is never passed on `omlx serve` (the earlier direct-harness figure evaluated full logits without `skip_logits=True`, matching the `omlx#6774` pitfall). Zero downstream commits depend on it.
- **Synced upstream PR revisions (`jundot/omlx`)**:
  - **[`#7362`](https://github.com/jundot/omlx/pull/7362)** (`db04479d`, `fix(grammar): integrate Hy4 <think:opensource> with template grammar reasoning`): normalized fallback via `_apply_hy_v4_reasoning_mode("hy_v4_flash", ...)`, integrated `/v1/chat/completions` + `/v1/responses` + `ThinkingBudgetProcessor` + `json_object` scalar-rejection tests, verified 8/8 standalone on `Hy4.1-flash-INT4`.
  - **[`#7360`](https://github.com/jundot/omlx/pull/7360)** (`fa692928` / standalone `31418b95`, `perf(hy4): raise fp32_head GEMV row limit from 6 to 8 for DFly2.1`, **CI green**): relaxed non-NAX GEMM reference check in `tests/test_deepseek_v4_dspark.py` (`rtol=1e-6, atol=4e-5`) while keeping bit-exact 1-row GEMV equality.
  - **[`#7361`](https://github.com/jundot/omlx/pull/7361)** (`11261054` / standalone `e888254f`, `perf(hy4): support 16-head dsa_decode_scores for CompressedIndexer`, **CI green**): deferred `groups.astype(mx.float32)` to the MLX fallback in `flash.py`, added `_DECODE_16H_SINGLE_MIN_KEYS = 4096` (`b == 1` 16-head crossover), reverted unrelated `_nax_scores()` hunk, moved the Metal probe out of `pytest.mark.skipif`, and added `B=1`/`B=2` gate and `_native_select()` coverage.
  - Rebased stacked `#4` (`7e870e40`) through `#12` (`0dab2122`) cleanly onto the synced base.
- **Diff & verification**: `38 files, +6,465 / -213` total (`15 files, +153 / -34` outside `omlx/patches/hy_v4/` and `tests/`). `ruff check omlx/patches/hy_v4` (`0 errors`); `pytest` across `test_grammar.py`, `test_deepseek_v4_dspark.py`, `test_hy_v4.py`, `test_dsa_indexer_scores_mma.py`, `test_memory_monitor_vlm_config.py` (`596 passed, 11 skipped, 0 failed`).

### 12-PR Atomic Commit Stack (`5883092a..0dab2122`)

| # | Commit | Upstream PR | Summary | Prod (`Tot+`) | Base |
|---:|---|---|---|---|---|
| 1 | `db04479d` | [`#7362`](https://github.com/jundot/omlx/pull/7362) | `fix(grammar): integrate Hy4 <think:opensource> with template grammar reasoning` | `+50/-7` (`+106`) | Standalone (`5883092a`) |
| 2 | `fa692928` | [`#7360`](https://github.com/jundot/omlx/pull/7360) | `perf(hy4): raise fp32_head GEMV row limit from 6 to 8 for DFly2.1` | `+6/-5` (`+16`) | Standalone (`5883092a`) |
| 3 | `11261054` | [`#7361`](https://github.com/jundot/omlx/pull/7361) | `perf(hy4): support 16-head dsa_decode_scores for CompressedIndexer` | `+62/-11` (`+104`) | Standalone (`5883092a`) |
| 4 | `7e870e40` | Pending | `perf(hy4): chunk NAX CompressedIndexer scoring, pool closed groups, and price Hy4 KV` | `+277/-33` (`+541`) | Stacked on #3 |
| 5 | `d9671ec1` | Pending | `perf(hy4): add M5 NAX split-operand sliding-window attention with hi/lo fp16 probs` | `+500/-4` (`+640`) | Standalone (`5883092a`) |
| 6 | `4f23fcd6` | Pending | `perf(hy4): prefetch Engram SSD reads during prefill and decode` | `+305/-51` (`+410`) | Stacked on #5 |
| 7 | `ac83d176` | Pending | `perf(hy4): keep native 128x128 BlockFP8 weights with constant-LUT QMV` | `+572/-42` (`+743`) | Stacked on #6 |
| 8 | `39b64389` | Pending | `perf(hy4): drop materialized biases for symmetric INT4 routed MoE` | `+619/-16` (`+801`) | Stacked on #7 |
| 9 | `62eb8418` | Pending | `perf(hy4): add opt-in M5 NAX a8_prefill W8A8 for BlockFP8 linears` | `+607/-12` (`+764`) | Stacked on #8 (opt-in) |
| 10 | `24f6be7e` | Pending | `perf(hy4): add opt-in M5 NAX a8_prefill W4A8 for symmetric INT4 MoE` | `+680/-6` (`+723`) | Stacked on #9 (opt-in) |
| 11 | `010f5f82` | Pending | `perf(hy4): pack Affine8 MLA latents into standard KVCache with NAX prefill` | `+929/-40` (`+1173`) | Stacked on #10 (opt-in) |
| 12 | `0dab2122` | Pending | `perf(hy4): attend packed Affine8 MLA KV in place during decode and verify` | `+299/-14` (`+482`) | Stacked on #11 (opt-in) |

---

## 2026-12-31 19:40 KST · `jundot/omlx@5883092a` (2026-12-31) — 13-PR Ablation-Pruned Maintainer-Ready Stack

Rebased onto latest upstream `main` **`5883092a`** (`#7347`), split all large commits into **13 atomic, bisect-green PR commits** (every PR `< 930` production lines; all 9 default/lossless PRs `<= 801` total lines with zero MLX private headers), and pruned 3 features whose isolated real-model ablations did not justify their complexity:

- **Ablation-driven pruning**:
  - Removed **`M=1 LayerStack`** (`+0.7%` MTP-OFF only).
  - Removed **`ConfidenceCut`** (`+0.7%` mean; regressed `write_code -3.6%` and `explain_arch -4.9%`; restored `omlx/patches/mlx_lm_mtp/batch_generator.py` to **0 lines diff**).
  - Removed **`dfly_sparse`** (`+986` lines; regressed 16K BF16 DFly draft `5.64ms -> 6.75ms` (`0.84x`) after FP32 partial upgrade; deleted `dfly_sparse.py` and restored `dfly.py` and `tests/test_hy4_verify_sparse.py` to **0 lines diff**).
- **Zero SSD cache invalidation & tighter contracts**:
  - Restored `hy4-flash-ranges-1` (zero SSD prefix-cache invalidation, `0.00ms` overhead on `select_compressed_nax`, zero `left.tolist()` decode syncs).
  - Fixed **`EXACT_VERIFY=True` + `affine8`** to **100% live-server SHA-256 bit-exact match** between MTP ON and MTP OFF (`pt=38` and `pt=3811`, 128 tokens each).
  - Upgraded `swa_nax` to hi/lo split fp16 probability tiles (`p_hi`/`p_lo`, `max_abs=0.000488`, `+0.32s` total across 95K prefill).
  - Added first-launch compile probes to all custom Metal kernels, unconditional `mx.contiguous` guards in `mla_affine8`, non-NAX `M <= 4` QMV guard (`_MAX_QMV_ROWS_NON_NAX = 4`), `LoRALinear` + `oQ4`/`oQ8` + HF Hub repo ID + Optiq vision sidecar compatibility, and `hy4_a8.tag()` matching `mistral_large5/a8.py`.
- **Diff & blast-radius discipline**: `38 files, +6,467 / -210` total (`-2,620` lines vs original fork) — only **`15 files, +150 / -33`** outside `omlx/patches/hy_v4/` and `tests/` (`0` new test files; `21` `metal_kernel` sites in `hy_v4/`, `+15` net vs `5883092a`).

### 13-PR Atomic Commit Stack (`5883092a..HEAD`) & Isolated Real-Model Gains

Every commit is individually verified with `ruff 0` + `pytest` pass (`Hy4.1-flash-INT4`, M5 Max 40c 128 GiB).

| # | Commit | Summary | Prod (`Tot+`) | Base | Isolated Real-Model Gain |
|---:|---|---|---:|---|---|
| 1 | `3d13449d` | `fix(grammar): integrate Hy4 <think:opensource> with template grammar reasoning` | `+47/-6` (`+107`) | Standalone (`5883092a`) | Fixes `json_object`/`json_schema` + thinking (`rlen 3 -> 321`) |
| 2 | `c2ba5472` | `perf(hy4): raise fp32_head GEMV row limit from 6 to 8 for DFly2.1` | `+6/-5` (`+7`) | Standalone (`5883092a`) | `rows=8` `lm_head` `2.80ms -> 1.55ms` (`1.80x`, `max_diff=0.0`) |
| 3 | `74be237d` | `perf(hy4): honor logits_to_keep on final prefill chunk` | `+10/-1` (`+65`) | Standalone (`5883092a`) | Final 4K prefill chunk `3.22s -> 2.56s` (`-658ms`, `-2.52 GiB` peak) |
| 4 | `507aeb91` | `perf(sparse_index): support 16-head dsa_decode_scores and short-block scoring` | `+62/-9` (`+89`) | Standalone (`5883092a`) | Native 16-head DSA decode scoring |
| 5 | `ab598d65` | `perf(hy4): chunk NAX CompressedIndexer scoring, pool closed groups, and price Hy4 KV` | `+278/-34` (`+500`) | Stacked on #4 | 16K `-0.305s` (`-3.0%`), keeps `hy4-flash-ranges-1`, avoids long-ctx OOM, prices Hy4 KV |
| 6 | `5b0303ff` | `perf(hy4): add M5 NAX split-operand sliding-window attention with hi/lo fp16 probs` | `+500/-4` (`+640`) | Standalone (`5883092a`) | **16K prefill `10.914s -> 9.947s` (`-8.85%`)**, `p_hi`/`p_lo` `max_abs=0.000488` |
| 7 | `032c3c5c` | `perf(hy4): prefetch Engram SSD reads during prefill and decode` | `+305/-51` (`+409`) | Stacked on #6 | Warm 16K `-0.298s` (`-2.8%`), `M=1` `-0.36ms` (+ hides cold SSD reads) |
| 8 | `5d546a28` | `perf(hy4): keep native 128x128 BlockFP8 weights with constant-LUT QMV` | `+572/-42` (`+744`) | Stacked on #7 | **RAM `-4.55 GiB` (`88.95 -> 84.40 GiB`), `M=1 -14.1%` (`43.83 -> 37.64ms`), `M=4 -11.5%`** |
| 9 | `f1b137fb` | `perf(hy4): drop materialized biases for symmetric INT4 routed MoE` | `+619/-16` (`+801`) | Stacked on #8 | **RAM `-2.16 GiB` (`84.40 -> 82.24 GiB`), `M=1 -2.5%`, `M=8 -2.8%`**, 0 private headers |
| 10 | `75ff7998` | `perf(hy4): add opt-in M5 NAX a8_prefill W8A8 for BlockFP8 linears` | `+605/-11` (`+764`) | Stacked on #9 (opt-in) | **16K `-9.3%` (`9.95 -> 9.02s`), 32K `-13.5%` (`21.26 -> 18.39s`)**, `top1 63/64` |
| 11 | `035d00f0` | `perf(hy4): add opt-in M5 NAX a8_prefill W4A8 for symmetric INT4 MoE` | `+680/-6` (`+723`) | Stacked on #10 (opt-in) | **16K `-11.7%` (`9.95 -> 8.78s`), 32K `-17.7%` (`21.26 -> 17.49s`)** (`#10+#11 -29.8%`) |
| 12 | `fbb45532` | `perf(hy4): pack Affine8 MLA latents into standard KVCache with NAX prefill` | `+929/-40` (`+1173`) | Stacked on #11 (opt-in) | **32K KV `-24.5%` (`776 -> 586 MiB`, sparse latent `-49.6%`)**, `top1 64/64` |
| 13 | `c9b77c4c` | `perf(hy4): attend packed Affine8 MLA KV in place during decode and verify` | `+299/-14` (`+482`) | Stacked on #12 (opt-in) | **32K `M=4` verify `47.80 -> 43.84ms` (`-8.3%`)**, `EXACT_VERIFY` 100% SHA match |

### Controlled E2E Server Benchmarks (`main` vs `lossless` `#1–#9` vs `turbo` `#1–#13`)

Measured on **MacBook Pro M5 Max 40c, 128 GiB**, macOS `27.3.1`, MLX `0.33.0`, `Hy4.1-flash-INT4` (`hy4_engram_ssd_offload: true`, `mtp_enabled: true`, `mtp_adaptive_max_depth: 7`, `temperature: 0.0`, isolated `OMLX_BASE_PATH`).

| Workload | `main` (`8d0ed701`) | `lossless` (`#1–#9`) | vs `main` | `turbo` (`#1–#13`) | vs `main` |
|---|---:|---:|---:|---:|---:|
| Model load `actual` / `wired` | `101.90 GB / 92.26 GiB` | **`86.03 GB / 85.58 GiB`** | **`-15.9 GB / -6.7 GiB`** | `86.24 GB / 85.47 GiB` | **`-15.7 GB / -6.8 GiB`** |
| SSD cache `numerics` revision | `hy4-flash-ranges-1` | **`hy4-flash-ranges-1`** | **100% compatible** | `a8-prefill-1,hy4-flash-ranges-1,kv-affine8-1` | Isolated |
| Warm 5-prompt decode mean (`ct=256`) | `47.71 tok/s` | **`56.63 tok/s`** | **`+18.7%`** | `54.52 tok/s` | `+14.3%` |
| `batch=4` long (`3.7K × 4`) wall / `sum_gen_tps` | `30.61s` / `43.38` | `26.80s` / **`52.99`** | `-12.4%` / **`+22.2%`** | **`17.39s`** / `48.40` | **`-43.2%`** / `+11.6%` |
| `36K` interleave (`pt=31,838`): wall / `a4k` gap | `40.24s` / `0.78s` | `35.41s` / `0.69s` | `-12.0%` / `-12%` | **`26.33s` / `0.66s`** | **`-34.6%` / `-15%`** |
| `#6939` checks: `copy_heavy` / `MTP 4-short` | `104.87` / `58.79 tok/s` | `114.95` / **`63.81 tok/s`** | `+9.6%` / **`+8.5%`** | **`119.26`** / `63.11 tok/s` | **`+13.7%`** / `+7.3%` |
| `95K` isolated (`pt=94,715`): `stream_model_ttft` | `76.11s` | `68.67s` | **`-9.8%`** | **`48.45s`** | **`-36.3%` (`1.57×`)** |
| `95K` isolated: peak `wired` / KV reserved | `95.53 GiB` / `+1.75 GB` | `87.38 GiB` / `+1.75 GB` | `-8.15 GiB` | **`87.15 GiB` / `+1.22 GB`** | **`-8.38 GiB` / `-30%`** |
| Smoke (`json_think_on` `rlen` / `schema` / `tool` / `vision` / `partial_hit`) | `rlen=3` (broken) / OK / OK / OK / OK | `rlen=321` / OK / OK / OK / OK | Fixed | `rlen=321` / OK / OK / OK / OK (`6144` cached) | Fixed |

### Standalone Real-Commit Waterfall (`16K` `chunk=4096`, `Hy4.1-flash-INT4`)

| Commit Stage | `active` / `wired` | `16K` Prefill | `M=1` Decode | `M=4` Verify | `M=8` Verify |
|---|---:|---:|---:|---:|---:|
| `base` (`8d0ed701`) | `88.95` / `93.21 GiB` | `11.350s` | `44.72 ms` | `49.44 ms` | `71.81 ms` |
| `+PR #1–#7` (pre-`block-fp8`) | `88.95` / `93.12 GiB` | **`9.910s` (`-12.7%`)** | `43.83 ms` | `48.93 ms` | **`61.70 ms` (`-14.1%`)** |
| `+PR #8` (`block-fp8`) | **`84.40` / `88.55 GiB`** | `9.908s` | **`37.64 ms` (`-14.1%`)** | **`43.31 ms` (`-11.5%`)** | `60.24 ms` |
| `+PR #9` (`moe-sym4`) | **`82.24` / `86.41 GiB`** | `9.904s` | **`36.70 ms` (`-17.9%` vs base)** | **`42.67 ms` (`-13.7%`)** | **`58.58 ms` (`-18.4%`)** |

### 16K 64-Position KLD & PPL Verification (`chunk=2048`, Same Corpus)

Includes `base (c=1024)` vs `base (c=2048)` to establish upstream BF16 chunk-size variance as a control noise floor.

| Arm | `16K` Prefill | PPL (`dPPL`) | vs `base` `mean / med KLD` (`top1`) | vs `lossless` `mean / med KLD` (`top1`) |
|---|---:|---:|---:|---:|
| `base` (`8d0ed701`, `c=2048`) | `14.49s` | `4.4116` (`+0.0000`) | `0.000000 / 0.000000` (`64/64`) | `0.063084 / 0.000068` (`58/64`) |
| **`base` self-noise (`c=1024` vs `c=2048`)** | — | — | **`0.104746 / 0.000076` (`60/64`)** | *(upstream BF16 control floor)* |
| `lossless` (`#1–#9`) | `11.56s` | `4.1354` (`-0.2762`) | `0.130020 / 0.000074` (`58/64`) | `0.000000 / 0.000000` (`64/64`) |
| `w8a8_only` (`+#10`) | `10.68s` | `4.4584` (`+0.0468`) | `0.203510 / 0.000104` (`58/64`) | **`0.045276 / 0.000081` (`63/64`)** |
| `w4a8_only` (`+#11`) | `9.74s` | `4.3626` (`-0.0490`) | `0.181808 / 0.000062` (`59/64`) | **`0.050130 / 0.000065` (`60/64`)** |
| `a8_all` (`+#10+#11`) | `8.31s` | `4.3906` (`-0.0210`) | `0.142768 / 0.000114` (`59/64`) | **`0.049775 / 0.000169` (`60/64`)** |
| `affine8_only` (`+#12+#13`) | `11.89s` | `4.0150` (`-0.3966`) | `0.134596 / 0.000040` (`58/64`) | **`0.033038 / 0.000028` (`64/64`)** |
| `turbo` (`a8` + `affine8`) | `8.52s` | `4.1680` (`-0.2436`) | **`0.096049 / 0.000088` (`60/64`)** | `0.104516 / 0.000117` (`59/64`) |

### Correctness, Non-NAX & Multi-Platform Test Suite

- **`EXACT_VERIFY=True` + `affine8` live HTTP server (MTP ON vs MTP OFF)**: **100% SHA-256 bit-exact match** on both `pt=38` (`e37c7a07b8c3320e`) and `pt=3811` (`f7c8f991b7bc13fb`) across all 128 generated tokens.
- **Simulated non-NAX (M1–M4) real-model smoke (`is_nax_available=False`)**: `hy4_a8.tag() == 0`, `prefill(256) + M=1 + M=4 + M=8 + dspark_forward` pass with **0 errors / 0 NaN** (`BlockFP8Linear` enforces `_MAX_QMV_ROWS_NON_NAX = 4`).
- **Tests**: `pytest` **1,118 passed, 15 skipped** (`tests/test_hy_v4.py` 124/124 passed), `ruff check omlx/patches/hy_v4` **0 errors**, Web UI JS test (`apps/omlx-web/tests/qwen_oq_a8_ui.test.cjs`) **pass**, macOS Swift `ModelSettingsScreenVMTests` **51/51 passed (`** TEST SUCCEEDED **`)**.

### Standard Upstream `model_settings.json` Configuration (No Custom `hy4_*` Keys)

```json
{
  "Hy4.1-flash-INT4": {
    "hy4_engram_ssd_offload": true,
    "a8_prefill_enabled": true,
    "a8_prefill_min_tokens": 128,
    "turboquant_kv_enabled": true,
    "turboquant_kv_scheme": "affine8",
    "turboquant_kv_bits": 8,
    "mtp_enabled": true,
    "mtp_adaptive_max_depth": 7,
    "max_context_window": 1048576,
    "max_tokens": 131072,
    "temperature": 0.9,
    "top_p": 1.0,
    "top_k": 0
  }
}
```

- For **`lossless`** mode, set `a8_prefill_enabled: false` and `turboquant_kv_enabled: false` (native `BlockFP8Linear`, bias-free `SymmetricInt4SwitchLinear`, NAX SWA/chunked indexer, and Engram SSD prefetch stay active automatically with full `hy4-flash-ranges-1` SSD cache compatibility).

---

## 2026-12-31 17:20 KST · `jundot/omlx@8d0ed701` (2026-12-31) — Clean 8-PR Maintainer-Ready Stack

Refactored the previous 29-commit experimental stack into **8 atomic, bisect-green PR commits** on top of upstream `main` **`8d0ed701`** (`0.8.10.dev2`), addressing all upstream maintainer review criteria:

- **Diff & blast-radius discipline**: `41 files, +7,367 / -254` total — only **`16 files, +169 / -32`** outside `omlx/patches/hy_v4/` and `tests/` (`0` new test files; `23` `metal_kernel` sites in `hy_v4/`, `+17` net vs `8d0ed701`).
- **Zero custom `hy4_*` settings or cache classes**: Deleted all 7 `hy4_*` knobs and all custom cache classes (`CompressedIndexCache`, `MLALatentInt8Cache`, `Batch*`). Reuses upstream `a8_prefill_enabled`, `a8_prefill_min_tokens`, and `turboquant_kv_enabled` + `turboquant_kv_scheme="affine8"` + `turboquant_kv_bits=8` inside standard `KVCache`/`BatchKVCache` (`CacheList` stays 100% block-sliceable with `cachelist_subtypes=no`).
- **Built-in safe defaults**: `BlockFP8Linear` (2-cap `(1,4)/(4,4)` QMV), bias-free `SymmetricInt4SwitchLinear` (non-NAX `M=5–8` fallback guard), `ConfidenceCut` (`threshold=0.65`, automatically disabled under `EXACT_VERIFY`), and scoped load hooks with zero leaked global monkey-patches.

### 8-PR Atomic Commit Stack (`8d0ed701..HEAD`)

| # | Branch | Commit Summary | Base |
|---:|---|---|---|
| 1 | `pr/hy4-grammar-7231` | `fix(grammar): integrate Hy4 <think:opensource> with template grammar reasoning` | Standalone (`8d0ed701`) |
| 2 | `pr/hy4-fp32-head-8` | `perf(hy4): raise fp32_head GEMV row limit from 6 to 8 for DFly2.1` | Standalone (`8d0ed701`) |
| 3 | `pr/hy4-swa-nax` | `perf(hy4): add M5 NAX split-operand sliding-window attention` | Standalone (`8d0ed701`) |
| 4 | `pr/hy4-dsa-indexer-packed` | `perf(hy4): support 16-head dsa_decode_scores, chunked NAX indexer, and packed KVCache groups` | Standalone (`8d0ed701`) |
| 5 | `pr/hy4-engram-prefetch-m1-stack` | `perf(hy4): add Engram SSD prefetch, logits_to_keep, and M=1 LayerStack` | Stacked on #4 |
| 6 | `pr/hy4-dfly-sparse-confidence` | `perf(hy4): add zero-copy DFly sparse MLA attention and built-in ConfidenceCut` | Stacked on #5 |
| 7 | `pr/hy4-native-fp8-sym4-a8` | `perf(hy4): add native BlockFP8, bias-free sym4 MoE, and a8_prefill W8A8/W4A8` | Stacked on #6 |
| 8 | `pr/hy4-mla-affine8` | `perf(hy4): pack Affine8 MLA latents into standard KVCache with in-place NAX/verify kernels` | Stacked on #7 |

### Controlled E2E Benchmarks (`main 8d0ed701` vs `lossless` vs `turbo`)

Measured on **MacBook Pro M5 Max 40c, 128 GiB**, macOS `27.3.1`, MLX `0.33.0`, `Hy4.1-flash-INT4` (`hy4_engram_ssd_offload: true`, `mtp_enabled: true`, `mtp_adaptive_max_depth: 7` identical across all 3 arms, `temperature: 0.0`, isolated `OMLX_BASE_PATH`).

| Workload | `main` (`8d0ed701`) | `lossless` (default) | vs `main` | `turbo` (`a8` + `affine8`) | vs `main` |
|---|---:|---:|---:|---:|---:|
| Model load `actual` / `wired` | `102.35 GB / 92.00 GiB` | `86.16 GB / 86.04 GiB` | **`-16.2 GB / -6.0 GiB`** | `86.22 GB / 85.94 GiB` | **`-16.1 GB / -6.1 GiB`** |
| Warm 5-prompt decode mean (`ct=256`) | `47.71 tok/s` | `60.91 tok/s` | **`+27.7%`** | **`61.54 tok/s`** | **`+29.0%`** |
| `batch=4` long (`3.7K × 4`) wall / `sum_gen_tps` | `30.61s` / `43.38` | `26.96s` / **`54.57`** | `1.14×` / **`+25.8%`** | **`21.24s`** / `51.81` | **`1.44×`** / `+19.4%` |
| `36K` interleave (`pt=31,838`): wall / `a4k` gap / decode | `40.24s` / `0.78s` / `11.30` | `33.92s` / `0.71s` / **`12.59`** | `1.19×` / `-9%` | **`26.84s`** / **`0.68s`** / `12.25` | **`1.50×`** / **`-13%`** |
| `#6939` checks: `copy_heavy` / `MTP 4-short` | `104.87` / `58.79 tok/s` | `118.87` / **`64.58 tok/s`** | `+13.3%` / **`+9.8%`** | **`119.91`** / `63.26 tok/s` | **`+14.3%`** / `+7.6%` |
| `95K` isolated (`pt=94,715`): `stream_model_ttft` | `76.11s` (`1,244 tok/s`) | `63.35s` (`1,495 tok/s`) | **`1.20×`** | **`46.89s` (`2,020 tok/s`)** | **`1.62×`** |
| `95K` isolated: peak `wired` / KV reserved | `95.53 GiB` / `+1.75 GB` | `87.10 GiB` / `+1.55 GB` | `-8.43 GiB` / `-11.4%` | **`86.89 GiB` / `+1.01 GB`** | **`-8.64 GiB` / `-42.3%`** |
| `95K` isolated: `store_cache_main_boundary` / needle | `1.6 ms` / `COBALT-9182` OK | `1.6 ms` / OK | Identical | `1.6 ms` / OK | Identical |
| `json_object` (`think=ON` `rlen`) / `json_schema` / `tool` / `vision` | `rlen=3` (broken) / OK / OK / OK | `rlen=325` / OK / OK / OK | Fixed | `rlen=294` / OK / OK / OK | Fixed |

### Cross-Chip, Quality & Correctness Verification

- **Apple M4 Max (non-NAX, Mac Studio)**: All 5 NAX probes return `False`/`None`; `BlockFP8Linear` is **`0.67–0.72×`** faster than BF16 at `M=1,4` and `1.08–1.11×` at `M=8`; `SymmetricInt4SwitchLinear` is **`0.86–0.94×`** at `M=1,4`, `1.05×` at `M=8`, prefill `1.01–1.02×` (`max_diff=0.0`), `exact=True` `M=8` vs `M=1` bit-identical.
- **Fixed `16K` 64-position PPL**: `main 4.558 (45/64)` vs `lossless 4.327 (-5.1%, 48/64)` vs `turbo 4.564 (+0.14%, 46/64; median KLD=0.000046 vs lossless)`.
- **`EXACT_VERIFY=True` MTP ON vs OFF**: 100% SHA-256 match on both 38-tok (`e37c7a07b8c3320e`) and 3,811-tok (`32b498839c995b71`) prompts.
- **`make dev-no-kernels` fallback**: `max_logit_diff=0.0000e+00` (`affine8=False/True`).
- **Tests**: `1,840 passed, 37 skipped, 0 failed`, `ruff` 0 errors, Web UI JS test passing; every PR commit verified individually green.

### Standard Upstream `model_settings.json` Configuration (No Custom `hy4_*` Keys)

```json
{
  "Hy4.1-flash-INT4": {
    "hy4_engram_ssd_offload": true,
    "a8_prefill_enabled": true,
    "a8_prefill_min_tokens": 128,
    "turboquant_kv_enabled": true,
    "turboquant_kv_scheme": "affine8",
    "turboquant_kv_bits": 8,
    "mtp_enabled": true,
    "mtp_adaptive_max_depth": 7,
    "max_context_window": 1048576,
    "max_tokens": 131072,
    "temperature": 0.9,
    "top_p": 1.0,
    "top_k": 0
  }
}
```

- For **`lossless`** mode, set `a8_prefill_enabled: false` and `turboquant_kv_enabled: false` (native `BlockFP8Linear`, bias-free `SymmetricInt4SwitchLinear`, NAX SWA/indexer/DFly sparse, Engram prefetch, and `ConfidenceCut` remain active automatically).

---

# oMLX — Hy4.1 Flash Optimization Fork (`omlx-research-hy4.1-flash`)

Experimental public fork of [`jundot/omlx`](https://github.com/jundot/omlx) containing **only Hy4.1 Flash (`hy_v4_flash`) patches**, rebased onto upstream `main` **`8d0ed701`** (`0.8.10.dev2`, 2026-12-31). Non-Hy4 patches (Qwen4, Muse Glimmer, usage logging, sidecar overrides) are excluded.

> **Scope & trade-off note:** 29 commits (50 files, `+9,090 / -255` lines; 24 `mx.fast.metal_kernel` sites). Benchmarked only on **Apple M5 Max 40c (128 GiB), macOS 27.3.1, MLX 0.33.0**. This fork is intended for experimentation and reproducible Hy4.1 Flash serving rather than as a single upstream PR.

## Changes vs upstream `main` (`8d0ed701`)

| # | Area | Change (summary) | Default / Mode |
|---:|---|---|---|
| 1 | `block_fp8` | Keep `128×128` block-FP8 attention/DFly weights native (`-4.55 GiB`) with constant-LUT QMV (`M=1–8`) and fast BF16 prefill expand | `hy4_block_fp8_native: true` |
| 2 | `engram_ssd` load | Skip `mlx_vlm` eager FP8 dequantization during load (`2.07×` faster load, `-9.23 GiB` load peak); resolve symlinks in shard lookup | On with `block_fp8` |
| 3 | `moe_sym4` (A16) | Drop materialized `-8 * scales` MoE expert biases (`-2.16 GiB`) with bias-free `M=1–8` decode/verify GEMV (`M=1` tuned grid) | `hy4_sym4_moe: true` |
| 4 | `swa_nax` | M5 NAX sliding-window attention kernel (split-operand `k_pe` + 2D `kv_b`, replaces `block_mask_attention`) | Auto on M5/NAX |
| 5 | `engram_ssd` I/O | `EngramPrefetch` SSD read pipelining, `mx.async_eval(streams)` overlap, and cross-chunk `submit_carry` | Auto (Engram SSD) |
| 6 | `dfly_sparse` | In-place NAX DFly target KV attention (incl. short context `<= 2048` and INT8 MLA backing buffer specialization) | Auto on M5/NAX |
| 7 | `fp32_head` | Raise `fp32_head` GEMV row limit from `6` to `8` for DFly2.1 | Always on |
| 8 | `logits_to_keep` | Slice `hidden` before final FP32 `lm_head` projection (avoids projecting full `4096`-row chunk) | Always on |
| 9 | `M=1` `LayerStack` | Enable compiled `LayerStack` for single-token `M=1` BF16 decode | Always on |
| 10 | `grammar` | Wrap grammar-constrained Hy4 output in `<think:opensource>` tags | Always on |
| 11 | `dsa_decode_scores` | Add 16-head `dsa_decode_scores` native Metal kernel for `CompressedIndexer` (requires kernel rebuild) | Auto (native build) |
| 12 | `CompressedIndexer` | Fold causal mask and chunk top-k in NAX prefill (removes ~`275 MiB/chunk` allocator growth at `81K–114K`) | Auto on M5/NAX |
| 13 | `CompressedIndexCache` | Store closed 4-token groups contiguously with rolling raw tail, geometric growth, and per-member `@pm` SSD boundary caching | Always on (`hy4-flash-ranges-3`) |
| 14 | `MLALatentInt8Cache` | Opt-in per-token symmetric INT8 MLA latent KV with fused RMSNorm+INT8 quant, zero-copy geometric buffers, and in-place NAX prefill/verify | `hy4_mla_latent_scheme: "int8"` |
| 15 | `w4a8` MoE prefill | Opt-in fused SWAR-`v8` `W4A8 g128/g64` NAX prefill for `sym4` MoE | `hy4_w4a8_prefill: true` |
| 16 | `fp8_w8a8` prefill | Opt-in `W8A8 INT8` NAX GEMM for `128×128` block-FP8 prefill (`M >= 128`) with fused `o_proj` gate + `sigmoid` | `hy4_fp8_w8a8_prefill: true` |
| 17 | `ConfidenceCut` | Load DFly2.1 `confidence_head` and add opt-in cumulative-probability draft clipping | `hy4_confidence_cut_threshold: 0.65` |
| 18 | `hy4_*` settings | Wire all 8 `hy4_*` keys in `ModelSettings`, `engine_pool`, `model_profiles`, and Admin API (`ModelSettingsRequest` validation & `hy_v4_flash` gating) | Per-model settings |
| 19 | Hardening | Dynamic `M`/`R_TOTAL` buffers (no per-tail-length Metal recompilation), per-model flag isolation (`ContextVar` + module attrs), `mx.contiguous` guards, atomic `mtp_partial_rollback()` (`can_trim`), `from_state()` offset fix | Always on |

> Upstream `main` (`8d0ed701`) already includes `#7175` (A8 guard) and `#7177` (short verify row limit `8`). Rebuilding native kernels is required to include the 16-head `dsa_decode_scores` shader.

---

## E2E Benchmarks: `main` (`8d0ed701`) vs `hy4.1-flash`

Measured on **MacBook Pro M5 Max 40c, 128 GiB**, macOS `27.3.1`, MLX `0.33.0`, `Hy4.1-flash-INT4` (`hy4_engram_ssd_offload: true`, `max_context_window: 262144`, `max_tokens: 131072`). Isolated `OMLX_BASE_PATH` per arm with **byte-identical prompts**, `temperature: 0.0`, `enable_thinking: false` (except `json_object`), 0 server errors.

### 1. Prefill (HTTP SSE E2E + standalone `124K`)

| Workload | `main` (`8d0ed701`) | `lossless` | vs `main` | `full_turbo` | vs `main` |
|---|---:|---:|---:|---:|---:|
| Server `4K` (`pt=4,017`) | `2.92s` (`1,375.7 tok/s`) | `2.49s` (`1,613.3 tok/s`) | **`1.17×`** | **`1.97s` (`2,039.1 tok/s`)** | **`1.48×`** |
| Server `16K` (`pt=16,016`) | `13.50s` (`1,186.4 tok/s`) | `10.73s` (`1,492.6 tok/s`) | **`1.26×`** | **`8.18s` (`1,957.9 tok/s`)** | **`1.65×`** |
| Server `34K` (`pt=34,018`) | `26.62s` (`1,277.9 tok/s`) | `22.82s` (`1,490.7 tok/s`) | **`1.17×`** | **`17.31s` (`1,965.2 tok/s`)** | **`1.54×`** |
| Server `119K` (`pt=109,917`) | `91.56s` (`1,200.5 tok/s`) | `74.10s` (`1,483.4 tok/s`) | **`1.24×`** | **`55.38s` (`1,984.8 tok/s`)** | **`1.65×`** |
| Standalone `124K` total (`126,976` tok)¹ | `178.85s` (`709.9 tok/s`) | `131.00s` (`969.3 tok/s`) | `1.37×` | **`82.96s` (`1,530.6 tok/s`)** | **`2.16×`** |
| Standalone `124K` steady (`32K→124K`)¹ | `1,056.1 tok/s` | `1,285.2 tok/s` | **`1.22×`** | **`1,685.3 tok/s`** | **`1.60×`** |

¹ Separate processes on the same repeated-code `126,976`-token corpus with `mx.clear_cache()` every chunk. `main` ran `chunk=2048` (`lossless`/`full_turbo` ran `chunk=4096`). Earlier chunks (`0–32K`) reflect progressive cold-SSD Engram page-cache warmup across runs (`main` `0→8K` `66.1s`, `lossless` `0→16K` `44.1s`, `full_turbo` `0→16K` `18.2s`), so steady-state `32K→124K` and HTTP SSE `p4k–p119k` are the fairest throughput comparisons.

### 2. Decode (HTTP SSE E2E + standalone `M=1`)

| Workload | `main` (`8d0ed701`) | `lossless` | vs `main` | `full_turbo` | vs `main` |
|---|---:|---:|---:|---:|---:|
| Warm 5-prompt mean (DFly2.1 ON, `max_tokens=512`)² | `45.29 tok/s` | `53.08 tok/s` | **`+17.2%`** | **`57.15 tok/s`** | **`+26.2%`** |
| — `write_code` (`4K`) | `43.42 tok/s` | `50.86 tok/s` | `+17.1%` | **`51.38 tok/s`** | `+18.3%` |
| — `review_code` (`4K`) | `43.95 tok/s` | `49.66 tok/s` | `+13.0%` | **`50.62 tok/s`** | `+15.2%` |
| — `explain_arch` (`4K`, KO prose) | `42.22 tok/s` | `51.48 tok/s` | `+21.9%` | **`55.06 tok/s`** | `+30.4%` |
| — `json_struct` (`4K`) | `51.80 tok/s` | `65.09 tok/s` | `+25.7%` | **`74.34 tok/s`** | `+43.5%` |
| — `sql_debug` (`160`) | `45.08 tok/s` | `48.30 tok/s` | `+7.1%` | **`54.34 tok/s`** | `+20.5%` |
| Server `4K` / `16K` / `34K` (DFly2.1 ON) | `40.98 / 46.23 / 45.31` | `50.84 / 55.58 / 55.22` | `1.20–1.24×` | **`60.79 / 67.86 / 67.81`** | **`1.47–1.50×`** |
| Server `119K` (`pt=109,917`, `ct=128`³) | `48.47 tok/s` | **`70.27 tok/s`** | **`1.45×`** | `67.82 tok/s` | **`1.40×`** |
| Standalone `M=1` `4K` (MTP OFF) | `44.04 ms` (`22.71 tok/s`) | **`33.36 ms` (`29.98 tok/s`)** | **`1.32×`** | `33.56 ms` (`29.80 tok/s`) | **`1.31×`** |
| Standalone `M=1` `124K` (MTP OFF) | `47.69 ms` (`20.97 tok/s`) | **`35.25 ms` (`28.37 tok/s`)** | **`1.35×`** | `35.47 ms` (`28.19 tok/s`) | **`1.34×`** |

² Mean of 2 measured runs after warmup per prompt (`max_tokens=512`).
³ `lossless` stopped at `ct=123` (natural EOS); `main` and `full_turbo` hit `ct=128`. All three recovered the needle (`CYAN-PUBLIC-9831`).

### 3. Memory & Model Load

| Metric | `main` (`8d0ed701`) | `lossless` | `full_turbo` | Delta (`full_turbo` vs `main`) |
|---|---:|---:|---:|---:|
| Standalone load time | `14.89s` | **`7.19s`** | `7.21s` | **`2.07×` faster** |
| Standalone active weights (post-load) | `88.95 GiB` | **`82.24 GiB`** | **`82.24 GiB`** | **`-6.71 GiB` (`-7.5%`)** |
| Standalone load peak (MLX) | `92.32 GiB` | **`83.09 GiB`** | **`83.09 GiB`** | **`-9.23 GiB`** |
| Standalone `124K` live KV + indexer | `2.48 GiB` | `1.91 GiB` | **`1.21 GiB`** | **`-1.27 GiB` (`-51.2%`)** |
| Standalone `124K` peak GPU / max pool | `92.53 / 15.46 GiB` | `85.93 / 8.33 GiB` | **`85.19 / 7.77 GiB`** | **`-7.34 / -7.69 GiB`** |
| Standalone `124K` compressor | `4.74 GiB` | `4.65 GiB` | **`1.01 GiB`** | **`-3.73 GiB`** |
| Server load `actual` (reported GB) | `102.28 GB` | **`86.13 GB`** | `86.22 GB` | **`-16.06 GB`** |
| Server peak `wired` (full E2E suite) | `106.27 GiB` | `89.82 GiB` | **`89.16 GiB`** | **`-17.11 GiB`** |
| Server peak `compressor` / min avail | `1.56 / 18.30 GiB` | `0.91 / 33.31 GiB` | **`0.78 / 33.88 GiB`** | **`-0.78 / +15.58 GiB`** |
| Server `RSS` at `119K` | `45.90 GiB` | `57.88 GiB` | `58.24 GiB` | `+12.34 GiB`⁴ |
| `1Mi` total GPU budget *(estimated)* | `108.48 GiB` *(>107.52 cap)* | `96.52 GiB` | **`90.55 GiB`** | **`-17.93 GiB`** |

⁴ `RSS` is reported directly from `ps` (`vm_stat` shows total system `wired` actually dropped **`-17.11 GiB`**, `106.27 → 89.16 GiB`, and available headroom increased **`+15.58 GiB`**).

### 4. Concurrent Requests, Interleaving & Prefix Caching (`omlx serve`)

| Test (unique passcodes per request) | `main` (`8d0ed701`) | `lossless` | `full_turbo` | Note |
|---|---:|---:|---:|---|
| `batch=2` long (`4.1K + 5.9K`) | `15.02s` (`17.04` wall ct/s, `2/2`) | `13.39s` (`19.12`, `2/2`) | **`10.50s` (`24.38`, `2/2`)** | **`1.43×`** wall, bleed `0` |
| `batch=4` long (`2.5K–5.5K`)⁵ | `24.03s` (`14.48`, `sum=75.26`, `3/4`) | `21.74s` (`16.28`, `sum=93.37`, `3/4`) | **`16.29s` (`17.31`, `sum=57.80`, `3/4`)** | **`1.48×`** wall, bleed `0` |
| `batch=8` long (`2.4K–3.1K`)⁵ | `41.94s` (`20.84`, `sum=68.61`, `5/8`) | `37.59s` (`23.23`, `sum=76.34`, `5/8`) | **`30.26s` (`27.80`, `sum=69.67`, `5/8`)** | **`1.39×`** wall, bleed `0` |
| Interleave (`36K` prefill + active `4K`) | `a36k=29.50s`, gap `0.69s` (`b4k=False`) | `a36k=34.76s`, gap `0.74s` (`b4k=False`) | **`a36k=26.49s`**, gap `0.74s` (`b4k=True`) | Bleed `False` across all |
| Concurrent `2×24K` cold prefills | `34.59s` (`2/2`) | `31.62s` (`2/2`) | **`23.52s` (`2/2`)** | **`1.47×`** wall, bleed `False` |
| Partial RAM prefix (`26K → 16K + 17K`) | `5.56s` (`cached=16,384`, OK) | `5.11s` (`cached=16,384`, OK) | **`3.83s` (`cached=16,384`, OK)** | **`1.45×`** cont TTFT |
| SSD prefix restart restore (`25,544` tok) | `0.27s` (`cached=25,538`, OK) | `0.31s` (`cached=25,538`, OK) | `0.29s` (`cached=25,538`, OK) | Restart-safe (`@pm`) |
| `json_object` (think ON) / `tool_call` / `vision` | OK / OK / OK (`Blue`) | OK / OK / OK (`Blue`) | OK / OK / OK (`Blue`) | All 3 arms pass |

⁵ `ok` counts (`2/2`, `3/4`, `5/8`) are identical across `main`, `lossless`, and `full_turbo` (misses come from `max_tokens=128` truncation/prompt echo, not cross-request bleed). In `b4_long`, `full_turbo` finished fastest wall-clock (`16.29s`, `17.31` completed tok/s), while `sum_gen_tps` (sum of per-request decode rates) was lower (`57.80`) than `main` (`75.26`) / `lossless` (`93.37`).

### 5. Quality, Tests & Dynamic-Shape Verification

- **Unit & regression suite (`hy41-public` @ `8d0ed701`)**: `2,268 passed, 16 skipped, 0 failed` (covering `hy*`, `admin_model_settings`, `model_settings*`, `cache_type_handlers`, `paged_ssd_cache`, `prefix_cache*`, `grammar*`, `dspark*`, `deepseek_v41*`; requires `zstandard>=0.23.0` from upstream `#7305`).
- **Fixed `16K` real-code KLD (64 positions vs `lossless`, prior run)**:
  - `turbo` (`w4a8` + `int8kv`): `mean=0.008159`, `median=0.000083`, `max=0.197498`, `top1=64/64`
  - `full_turbo` (`fp8_w8a8` fused `sigmoid` + `w4a8` + `int8kv`): `mean=0.014391`, `median=0.000130`, `max=0.325480`, `top1=63/64`
- **Dynamic-shape Metal recompilation fix** (M5 Max microbench, unseen `M = 137, 251, 513, 1029`):
  - `w8a8` linear: `229.69–239.25 ms` → **`0.86–2.44 ms`** (`M=4096` steady `1.596 → 1.577 ms`)
  - `w4a8` MoE layer: `457.08–470.15 ms` → **`2.04–6.88 ms`** (`M=1029` steady `1.502 → 1.468 ms`)

## Mode Settings (`model_settings.json`)

```json
{
  "Hy4.1-flash-INT4": {
    "hy4_engram_ssd_offload": true,
    "hy4_block_fp8_native": true,
    "hy4_sym4_moe": true,
    "hy4_w4a8_prefill": true,
    "hy4_fp8_w8a8_prefill": true,
    "hy4_mla_latent_scheme": "int8",
    "hy4_dfly_fp8_lm_head": false,
    "hy4_confidence_cut_threshold": 0.65,
    "mtp_enabled": true,
    "mtp_adaptive_max_depth": 7,
    "max_context_window": 1048576,
    "max_tokens": 131072,
    "temperature": 0.9,
    "top_p": 1.0,
    "top_k": 0
  }
}
```

- Context and sampling match the official `tencent/Hy4.1-flash-INT4` model card and `generation_config.json` (`max_position_embeddings: 1048576`, `temperature: 0.9`, `top_p: 1.0`, `top_k: -1` mapped to oMLX `0` = disabled; vLLM recipe `num_speculative_tokens: 7`). Note: on 128 GiB Macs, E2E serving has been verified up to `119K` (standalone `196K`); `256K–1Mi` is estimated within the `107.52 GiB` wired cap under `full_turbo` (`~90.55 GiB`) but remains empirically untested.
- For **`lossless`**, set `hy4_w4a8_prefill: false`, `hy4_fp8_w8a8_prefill: false`, `hy4_mla_latent_scheme: null`, `hy4_confidence_cut_threshold: null`, and `mtp_adaptive_max_depth: 3`.

---

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/icon-rounded-dark.svg" width="140">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/icon-rounded-light.svg" width="140">
    <img alt="oMLX" src="docs/images/icon-rounded-light.svg" width="140">
  </picture>
</p>

<h1 align="center">oMLX</h1>
<p align="center"><b>LLM inference, optimized for your Mac</b><br>Continuous batching and tiered KV caching, managed directly from your menu bar.</p>

<p align="center">
  <img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="License">
  <img src="https://img.shields.io/badge/python-3.11--3.13-green" alt="Python 3.11-3.13">
  <img src="https://img.shields.io/badge/platform-Apple%20Silicon-black?logo=apple" alt="Apple Silicon">
</p>

<p align="center">
  <a href="mailto:junkim.dot@gmail.com">junkim.dot@gmail.com</a> · <a href="https://omlx.ai/me">https://omlx.ai/me</a>
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#features">Features</a> ·
  <a href="#models">Models</a> ·
  <a href="#cli-configuration">CLI Configuration</a> ·
  <a href="https://omlx.ai/benchmarks">Benchmarks</a> ·
  <a href="https://omlx.ai">oMLX.ai</a>
</p>

<p align="center">
  <b>English</b> ·
  <a href="README.zh.md">中文</a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.it.md">Italiano</a>
</p>

---

<p align="center">
  <img src="docs/images/omlx_dashboard.png" alt="oMLX Admin Dashboard" width="800">
</p>

> *Every LLM server I tried made me choose between convenience and control. I wanted to pin everyday models in memory, auto-swap heavier ones on demand, set context limits - and manage it all from a menu bar.*
>
> *oMLX persists KV cache across a hot in-memory tier and cold SSD tier - even when context changes mid-conversation, all past context stays cached and reusable across requests, making local LLMs practical for real coding work with tools like Claude Code. That's why I built it.*

## Install

### macOS App

Install with Homebrew (no tap needed):

```bash
brew install --cask omlx
```

Or download the `.dmg` from [Releases](https://github.com/jundot/omlx/releases), drag to Applications, done. The app includes in-app auto-update, so future upgrades are just one click. The macOS app also installs a lightweight `~/.omlx/bin/omlx` CLI shim so terminal commands and Apple Shortcuts can control the app-managed server.

### Homebrew

```bash
brew tap jundot/omlx https://github.com/jundot/omlx
brew install jundot/omlx/omlx --with-custom-kernel   # With native custom kernels (needs full Xcode)
# No full Xcode? brew install jundot/omlx/omlx installs without the kernels

# Upgrade to the latest version
brew update && brew upgrade jundot/omlx/omlx

# Run as a background service (auto-restarts on crash)
omlx start

# Optional: MCP (Model Context Protocol) support, then restart to load it
/opt/homebrew/opt/omlx/libexec/bin/pip install mcp
omlx restart
```

### From Source

```bash
git clone https://github.com/jundot/omlx.git
cd omlx
make install                # Editable install with the web UI and native custom kernels
# No full Xcode? make install-no-kernels installs without the kernels
make mcp                    # Optional: MCP support, restart `omlx serve` to load it
```

Requires macOS 15.0+ (Sequoia), Python 3.11–3.13, and Apple Silicon (M1/M2/M3/M4/M5).

> **Note on native custom kernels:** GLM-5.2, MiniMax M3, and Qwen3.5 need them.
> Without them those families silently fall back to much slower generic paths --
> for GLM-5.2 the fused DSA prefill is roughly 30x faster with the kernels
> (measured 845 vs ~29 tok/s on an M3 Ultra), and the fallback also uses more
> memory (#2137). `make install` builds them and checks that each one loads. That
> needs full Xcode with the Metal toolchain (`xcodebuild -downloadComponent
> MetalToolchain`); Command Line Tools alone do not provide it (`xcrun: error:
> unable to find utility "metal"`). Without Xcode, use the official DMG, which
> ships the kernels precompiled, or `make install-no-kernels`. A plain
> `pip install -e .` also skips them. `make kernels` rebuilds only the kernels
> from scratch. Homebrew builds them with `--with-custom-kernel`, which also needs
> full Xcode. To verify any install:
>
> ```bash
> python -c "from omlx.custom_kernels import native_kernel_status; print(native_kernel_status())"
> ```

## Quickstart

### macOS App

Launch oMLX from your Applications folder. The Welcome screen guides you through three steps - model directory, server start, and first model download. That's it. To connect OpenClaw, OpenCode, Codex, Hermes Agent, Copilot, or DeepSeek Harness, see [Integrations](#integrations).

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.36.32.png" alt="oMLX Welcome Screen" width="360">
  <img src="docs/images/Screenshot 2026-02-10 at 00.34.30.png" alt="oMLX Menubar" width="240">
</p>

### CLI

```bash
# Managed background server (macOS app or Homebrew install)
omlx start
omlx stop
omlx restart

# Foreground server attached to this terminal
omlx serve --model-dir ~/models
```

The server discovers LLMs, VLMs, embedding models, and rerankers from subdirectories automatically. Any OpenAI-compatible client can connect to `http://localhost:8000/v1`. A built-in chat UI is also available at `http://localhost:8000/admin/chat`.

### Homebrew Service

If you installed via Homebrew, you can run oMLX as a managed background service:

```bash
omlx start                    # Start via brew services
omlx stop                     # Stop
omlx restart                  # Restart

brew services start omlx    # Start (auto-restarts on crash)
brew services stop omlx     # Stop
brew services restart omlx  # Restart
brew services info omlx     # Check status
```

The service runs `omlx serve` with zero-config defaults (`~/.omlx/models`, port 8000). `omlx start`, `omlx stop`, and `omlx restart` are the portable lifecycle commands; Homebrew installs delegate them to `brew services`. To customize, run `omlx serve --model-dir /your/path` once to persist settings to `~/.omlx/settings.json`.

Logs are written to two locations:
- **Service log**: `$(brew --prefix)/var/log/omlx.log` (stdout/stderr)
- **Server log**: `~/.omlx/logs/server.log` (structured application log)

## Features

Supports text LLMs, vision-language models (VLM), OCR models, embeddings, and rerankers on Apple Silicon.

### Admin Dashboard

Web UI at `/admin` for real-time monitoring, model management, chat, benchmark, and per-model settings. Supports English, Korean, Japanese, Chinese, French, Russian, Spanish, and Brazilian Portuguese. All CDN dependencies are vendored for fully offline operation.

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.45.34.png" alt="oMLX Admin Dashboard" width="720">
</p>

### Experimental Multi-Mac Inference

Source builds can split one downloaded language model across unequal-memory Macs
using MLX pipeline ranks over Ring or Thunderbolt RDMA/JACCL. The Cluster
dashboard handles read-only peer discovery, strict SSH/runtime verification,
byte-aware unequal shard planning, measured compute/link rebalancing,
headroom-aware execution tuning, activation, and a live shard/performance map
on both Macs. Interactive, balanced, and throughput profiles expose coalesced
batching, prompt-cache affinity, rotating-KV limits, Ring connection tuning,
and a capability-gated experimental token-only output path. See
[Distributed inference across Macs](docs/experimental/distributed-cluster.md) for setup,
security boundaries, current limitations, and the physical-hardware validation
checklist.

A paired Mac can also speed up prefill without splitting the model: the
[Prefill Accelerator](docs/experimental/prefill-accelerator.md) runs the first
layers of long prompts on the other Mac while the model, its cache and
decoding stay on this one (DeepSeek V4.1, GLM-5.3, Qwen3.8 Flash-Next,
Qwen3.8 27B, MiniMax M3, Inkling 2 and Muse Glimmer 1.5). The helper can also be a Linux machine with
NVIDIA GPUs running [omlx-cuda-helper](apps/omlx-cuda-helper/README.md).

### Vision-Language Models

Run VLMs with the same continuous batching and tiered KV cache stack as text LLMs. Supports multi-image chat, base64/URL/file image inputs, and tool calling with vision context. MiMo V2.6 checkpoints with bundled sidecars also accept sampled-frame video and 24 kHz audio. Qwen3.5, Qwen3.6 and Qwen3.8 checkpoints (dense and MoE) and Muse Glimmer 1.5 checkpoints with a video processor accept native video input as base64 `video_url` / `input_video` data URIs; video needs OpenCV (`opencv-python-headless`). Glimmer samples up to 64 frames per clip and pairs them with timestamps. Send video separately from images and audio. oQ conversion of official MiMo V2.6 checkpoints preserves image and audio support. OCR models (DeepSeek-OCR, DOTS-OCR, GLM-OCR) are auto-detected with optimized prompts.

### Tiered KV Cache (Hot + Cold)

Block-based KV cache management inspired by vLLM, with prefix sharing and Copy-on-Write. The cache operates across two tiers:

- **Hot tier (RAM)**: Frequently accessed blocks stay in memory for fast access.
- **Cold tier (SSD)**: When the hot cache fills up, blocks are offloaded to SSD in safetensors format. On the next request with a matching prefix, they're restored from disk instead of recomputed from scratch - even after a server restart.

While the cache is enabled, decision models (Clef, OpenJev) also reuse the system prompt, images and state that `/v1/systemone` requests repeat with other questions, kept in memory per model up to 1 GB.

Optional [Affine4](docs/affine4.md) and [Affine8](docs/affine8.md) KV compression add signed 4-bit and 8-bit cache formats with Metal TensorOps decode attention and a portable fallback. Select either under **Model settings → Memory Saving → KV cache compression**.

<p align="center">
  <img src="docs/images/omlx_hot_cold_cache.png" alt="oMLX Hot & Cold Cache" width="720">
</p>

### Continuous Batching

Handles concurrent requests through mlx-lm's BatchGenerator. Max concurrent requests is configurable via CLI or admin panel.

### Claude Code Optimization

Runs smaller context models with Claude Code by reporting the model's real context window to auto-compact instead of scaling token counts, and SSE keep-alive prevents read timeouts during long prefill.

### Multi-Model Serving

Load LLMs, VLMs, embedding models, and rerankers within the same server. Models are managed through a combination of automatic and manual controls:

- **LRU eviction**: Least-recently-used models are evicted automatically when memory runs low.
- **Manual load/unload**: Interactive status badges in the admin panel let you load or unload models on demand.
- **Model pinning**: Pin frequently used models to keep them always loaded.
- **Per-model TTL**: Set an idle timeout per model to auto-unload after a period of inactivity.
- **Process memory enforcement**: Total memory limit (default: system RAM - 8GB) prevents system-wide OOM.

### Per-Model Settings

Configure sampling parameters, chat template kwargs, TTL, model alias, model type override, and more per model directly from the admin panel. Changes apply immediately without server restart.

- **Model alias**: set a custom API-visible name. `/v1/models` returns the alias, and requests accept both the alias and directory name.
- **Model type override**: manually set a model as LLM or VLM regardless of auto-detection.
- **External engine**: serve the models [Splash](https://github.com/incoai/splash) supports, including GGUF files, from your model directories on Splash's Metal engine in its own process. See [docs/Splash.md](docs/Splash.md) for the supported models and Splash versions.
- **Profiles**: save named bundles of per-model settings and switch between them from the admin panel. A profile can optionally be exposed as its own model: `/v1/models` then also lists `<model>:<profile>` (e.g. `qwen3-8b:thinking`), which serves on the same engine as the base model with the profile's settings overlaid per request — no extra memory, no reload. When the base model has an alias, the exposed ID is advertised as `<alias>:<profile>`; the directory-name form keeps working, just like for the base model.

<p align="center">
  <img src="docs/images/omlx_ChatTemplateKwargs.png" alt="oMLX Chat Template Kwargs" width="480">
</p>

### Built-in Chat

Chat directly with any loaded model from the admin panel. Supports conversation history, model switching, dark mode, reasoning model output, and image upload for VLM/OCR models.

Document attachments support PDF, DOCX, PPTX, TXT, and MD. Attachments are accepted by filename extension. If the client reports a MIME type oMLX does not recognize, such as `application/octet-stream`, the converter MIME type is inferred from the extension.

<p align="center">
  <img src="docs/images/ScreenShot_2026-03-14_104350_610.png" alt="oMLX Chat" width="720">
</p>


### Model Downloader

Search and download models from HuggingFace directly in the admin dashboard, in MLX, GGUF or all formats. Browse model cards, then pick the files to download: an MLX checkpoint keeps the files it needs, and a GGUF brings its vision projector.

<p align="center">
  <img src="docs/images/downloader_omlx.png" alt="oMLX Model Downloader" width="720">
</p>

### Integrations

Set up OpenClaw, OpenCode, Codex, Hermes Agent, Copilot, Pi, Oh My Pi, Mistral Vibe, and DeepSeek Harness directly from the admin dashboard with a single click. No manual config editing required.

<p align="center">
  <img src="docs/images/omlx_integrations.png" alt="oMLX Integrations" width="720">
</p>

`omlx launch codex` and `omlx launch codex_app` give Codex a catalog of every chat model on the server, so you switch models with `/model` or the app's model picker. `--model`, the saved Codex model, or the server default picks the starting model. This needs Codex 0.148 or newer; relaunch after you add or remove models.

`omlx launch copilot` gives Copilot CLI a catalog of every chat model on the server, so you switch models with `/model`. `--model`, the saved Copilot model, or the server default picks the starting model. The catalog goes into Copilot's `providers.json` next to your other providers, and the file is kept at `0600` because it holds the server's API key. This needs Copilot CLI 1.0.83 or newer; relaunch after you add or remove models.

Install [Mistral Vibe](https://github.com/mistralai/mistral-vibe) 2.26.0 or newer with `uv tool install mistral-vibe`, then run `omlx launch vibe` to select a local model, or `omlx launch vibe --model <model-id>`. Vibe's provider, model, API-key reference and context window are configured for that process through its `VIBE_*` environment overrides. Existing `config.toml`, `VIBE_HOME`, tool permissions and cloud configuration are preserved. Pass Vibe arguments after `--`, for example `omlx launch vibe --model <model-id> -- --resume`.

### Performance Benchmark

One-click benchmarking from the admin panel. Measures prefill (PP) and text generation (TG) tokens per second, with partial prefix cache hit testing for realistic performance numbers.

<p align="center">
  <img src="docs/images/benchmark_omlx.png" alt="oMLX Benchmark Tool" width="720">
</p>

### macOS Menubar App

Native Swift / SwiftUI menubar app (not Electron). Start, stop, and monitor the server without opening a terminal. Includes [local usage history](docs/usage-analytics.md) with per-model totals and an hourly heatmap, persistent serving stats (survives restarts), auto-restart on crash, and built-in auto-update.

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.51.54.png" alt="oMLX Menubar Stats" width="400">
</p>

### API Compatibility

Drop-in replacement for OpenAI and Anthropic APIs. Supports streaming usage stats (`stream_options.include_usage`), llama.cpp-style prefill progress (`return_progress`), Anthropic adaptive thinking, and vision inputs (images as base64 or URL, video as base64).

| Endpoint | Description |
|----------|-------------|
| `POST /v1/chat/completions` | Chat completions (streaming) |
| `POST /v1/completions` | Text completions (streaming) |
| `POST /v1/messages` | Anthropic Messages API |
| `POST /v1/embeddings` | [Text and multimodal embeddings](#multimodal-embeddings) |
| `POST /v1/rerank` | Document reranking |
| `POST /v1/systemone` | Typed decisions with decision models or chat models (TypeSafe System One) |
| `GET /v1/models` | List available models |
| `GET /v1/models/{model_id}` | Retrieve one model |
| `POST /v1/audio/transcriptions` | Speech-to-text, including speaker labels when supported |
| `POST /tokenize`, `POST /detokenize` | vLLM-compatible tokenizer API (also under `/v1`); embedding models take `prompt` only |

The admin API for settings, models, downloads, quantization, and benchmarks takes the main API key as a Bearer token and also works in headless mode. See [Admin API](docs/admin-api.md).

#### Multimodal embeddings

For multimodal batches, `POST /v1/embeddings` aims to match the [OpenRouter embeddings contract](https://github.com/OpenRouterTeam/python-sdk/blob/46295ba3e889273023095bb8bf8cfc9c5ba58688/.speakeasy/in.openapi.yaml#L53802-L53899) for `input` objects with a `content` array. Each object produces one vector, in input order. A flat list of content parts still produces a single vector. Text inputs and the existing `items` field work as before.

This example produces two vectors, one for the caption and image together and one for the video. Replace the model ID and the base64 placeholders with your local model and media.

```json
{
  "model": "embeddinggemma-2",
  "input": [
    {"content": [
      {"type": "text", "text": "A cat at the window"},
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
    ]},
    {"content": [
      {"type": "input_video", "input_video": {"data": "data:video/mp4;base64,...", "format": "mp4"}}
    ]}
  ]
}
```

Use inline base64 data URIs for images and videos. For audio, use `input_audio` with `data` and `format` on a model with audio enabled. Each item can include at most one image, one audio clip and one video, subject to model support. oMLX joins text parts with newlines and groups media by type. It does not preserve arbitrary interleaving or support OpenRouter's `input_file`, remote media URLs or local file paths.

#### Transcription with speaker labels

Select an installed speech model that supports timed speaker attribution, such as VibeVoice-ASR or Nemotron 3.5 Transcribe. Send a multipart request with the model ID from `GET /v1/models`:

```sh
curl http://127.0.0.1:8000/v1/audio/transcriptions \
  -H "Authorization: Bearer $OMLX_API_KEY" \
  -F "file=@meeting.wav" \
  -F "model=$MODEL_ID" \
  -F "response_format=diarized_json" \
  -F "chunking_strategy=auto"
```

The response includes text, the audio duration, and one segment per speaker turn with `speaker`, `start`, `end`, and `text`. Speaker labels are local to the recording.

Streaming is not supported, and `chunking_strategy` must be `auto` or omitted; the whole file goes to the model. Models without timed speaker labels, including Nemotron checkpoints without the CTC alignment files, return HTTP 400.

### Tool Calling & Structured Output

Supports all function calling formats available in mlx-lm, JSON schema validation, and MCP tool integration. Tool calling requires the model's chat template to support the `tools` parameter. The following model families are auto-detected:

| Model Family | Format |
|---|---|
| Llama, Qwen, DeepSeek, etc. | JSON `<tool_call>` |
| Qwen3.5 Series, Raon-1 mini, Nemotron-Labs Dory2.0 | XML `<function=...>` |
| Gemma | `<start_function_call>` |
| GLM (4.7, 5) | `<arg_key>/<arg_value>` XML |
| MiniMax | Namespaced `<minimax:tool_call>` |
| Mistral | `[TOOL_CALLS]` |
| IFM K2 Horizon | XML or JSON inside `<ifm\|tool_calls>`. Requires `omlx[grammar]` |
| Kimi K2 | `<\|tool_calls_section_begin\|>` |
| Longcat | `<longcat_tool_call>` |

Models not listed above may still work if their chat template accepts `tools` and their output uses a recognized `<tool_call>` XML format. For tool-enabled streaming, assistant text is emitted incrementally while known tool-call control markup is suppressed from visible content; structured tool calls are emitted after parsing the completed turn.

When tools are combined with `response_format` or `structured_outputs`, models with declared tool-call markers can make tool calls before returning the final text answer in the requested format; `tool_choice="none"` disables them. Tool arguments retain the existing parser validation. JSON format instructions stay in the leading system message across tool turns, so clients do not need to repeat the schema in their prompt. Requests without tools, models without declared markers, and Inkling 2 and Harmony models, which write tool calls as separate messages, keep their existing prompt and grammar.

A bare JSON, EBNF, or regex grammar constrains the answer from the first generated token, so `thinking_budget` is ignored. Configure a compatible `reasoning_parser` to combine constrained output with a separate, budgeted reasoning phase. Several thinking model types need no setting: Qwen3, Qwen3.5, GLM-4.7 and 5, DeepSeek R1 and V3.1 to V4.1, MiniMax M2 and Kimi K2.5 take the matching structural tag when their chat template opens the reasoning block, as do Gemma 4 and MiniMax M3, and a prompt with a closed reasoning block is constrained directly. Templates that leave the model to open the block, such as the Qwen3 hybrid and GLM-4.5 and 4.6 ones, keep the bare grammar. Qwen4 (`qwen4_moe`) automatically uses its native `qwen4` structural tag when no parser is configured. It closes the reasoning block already opened by the chat encoder, including empty reasoning, and constrains the answer immediately after `</think>` without requiring padding newlines. `enable_thinking=false` or `reasoning_effort="off"` constrains the answer directly because the encoder prefills the closed block. Explicit parser selections take precedence.

## Models

Point `--model-dir` at a directory containing MLX-format model subdirectories. Two-level organization folders (e.g., `mlx-community/model-name/`) are also supported. GGUF files in these folders are listed one model per file and run on an [external engine](docs/Splash.md#gguf-models).

```
~/models/
├── Step-3.5-Flash-8bit/
├── Qwen3-Coder-Next-8bit/
├── gpt-oss-120b-MXFP4-Q8/
├── Qwen3.5-122B-A10B-4bit/
└── bge-m3/
```

Models are auto-detected by type. You can also download models directly from the admin dashboard.

| Type | Models |
|------|--------|
| LLM | Any model supported by [mlx-lm](https://github.com/ml-explore/mlx-lm) |
| VLM | Qwen3.5 Series, GLM-4V, Pixtral, and other [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) models |
| OCR | DeepSeek-OCR, DOTS-OCR, GLM-OCR |
| Embedding | BERT, BGE-M3, ModernBERT, EmbeddingGemma 2, Jina Embeddings v5 omni |
| Reranker | ModernBERT, XLM-RoBERTa |
| Decision | Clef, Clef-Flash, OpenJev, Decision 3.0 (d3, d3-flash, d3-mini, d3-nano, d3-lite, d3-edge), Perplexity Decider v1.3 |

## CLI Configuration

```bash
# Managed background server (macOS app or Homebrew install)
omlx start
omlx stop
omlx restart

# Start with default settings (memory guard tier = balanced, manage via admin UI)
omlx serve --model-dir ~/models

# Choose a memory guard tier at startup
omlx serve --model-dir ~/models --memory-guard safe

# Set a custom memory guard ceiling in GB
omlx serve --model-dir ~/models --memory-guard-gb 48

# Enable SSD cache for KV blocks
omlx serve --model-dir ~/models --paged-ssd-cache-dir ~/.omlx/cache

# Set in-memory hot cache size
omlx serve --model-dir ~/models --hot-cache-max-size 20%

# Adjust max concurrent requests (default: 8)
omlx serve --model-dir ~/models --max-concurrent-requests 16

# With MCP tools
omlx serve --model-dir ~/models --mcp-config mcp.json

# HuggingFace mirror endpoint (for restricted regions)
omlx serve --model-dir ~/models --hf-endpoint https://hf-mirror.com

# API key authentication
omlx serve --model-dir ~/models --api-key your-secret-key
# Localhost-only: skip verification via admin panel global settings

# Network access requires authentication
omlx serve --model-dir ~/models --host 0.0.0.0 --api-key your-secret-key

# Serve the API and dashboard over HTTPS on the configured host
omlx serve --model-dir ~/models \
  --host 0.0.0.0 --api-key your-secret-key \
  --tls-port 8443 \
  --tls-cert ~/certs/chain.pem \
  --tls-key ~/certs/key.pem

# Inference and admin APIs only, without the web UI (not saved to settings)
omlx serve --model-dir ~/models --headless
```

With TLS enabled, `--host` and `--tls-port` (default `8443`) serve HTTPS, and plain HTTP on `--port` moves to `127.0.0.1` for the macOS app and other local tools. `chain.pem` starts with the server certificate, then any intermediates. The certificate must list every DNS name or IP that remote clients use, and those clients need its CA in their trust store. TLS cannot be combined with distributed inference yet.

The default SSD cache limit, `auto`, uses 50% of the sum of free disk space and existing SSD cache files, including GDN sidecars. The budget is refreshed during use and does not shrink simply because the cache grows or the server restarts. Other disk usage can change the budget. Set `--paged-ssd-cache-max-size 20GB` for a fixed limit.

**Hot Cache Only** keeps cached vision features in memory and disables reads and writes in the `vision_features` SSD cache. Files saved before enabling this setting stay on disk.

Most settings can also be configured from the web admin panel at `/admin`. Settings are persisted to `~/.omlx/settings.json`, and CLI flags take precedence.
Set the main API key before changing the server host to a LAN address or `0.0.0.0`, or save both settings together. oMLX refuses to start on any non-loopback address without a main API key. "Disable all authentication" (`skip_api_key_verification`) turns off both inference and admin authentication, so it stays restricted to loopback-only binds.

For keyless inference on a network bind, turn on "Allow inference without API key" in the web admin settings or the Security screen of the macOS app. It sets `auth.allow_unauthenticated_inference`, defaults to `false`, and applies without a restart. This allows anyone who can reach the server to use inference (including stored Responses and audio), MCP tools, and web search. Web pages from other sites still need an API key for MCP tools, web search, and realtime audio. Management endpoints still require the main API key or an admin login.

<details>
<summary>Architecture</summary>

```
FastAPI Server (OpenAI / Anthropic API)
    │
    ├── EnginePool (multi-model, LRU eviction, TTL, manual load/unload)
    │   ├── BatchedEngine (LLMs, continuous batching)
    │   ├── VLMEngine (vision-language models)
    │   ├── EmbeddingEngine
    │   ├── RerankerEngine
    │   └── DecisionEngine
    │
    ├── ProcessMemoryEnforcer (total memory limit, TTL checks)
    │
    ├── Scheduler (FCFS, configurable concurrency)
    │   └── mlx-lm BatchGenerator
    │
    └── Cache Stack
        ├── PagedCacheManager (GPU, block-based, CoW, prefix sharing)
        ├── Hot Cache (in-memory tier, write-back)
        └── PagedSSDCacheManager (SSD cold tier, safetensors format)
```

</details>

## Development

### Build commands

| Command | What it does |
|---|---|
| `make install` | Editable install of the server and the web UI, then the native custom kernels |
| `make install-no-kernels` | The same without the kernels, for machines without full Xcode |
| `make mcp` | Add MCP (Model Context Protocol) support |
| `make dev` | Same as `make install`, with dev tools (`make dev-no-kernels` skips the kernels) |
| `make kernels` | Delete any built native custom kernels, compile them again in place, and check that each one loads |
| `make web` | Rebuild the web UI CSS and normalize the translation files |
| `make app` | Stage a runnable `oMLX.app` with freshly compiled native custom kernels |

The native custom kernels need full Xcode with the Metal toolchain (`xcodebuild -downloadComponent MetalToolchain`).

### CLI Server

```bash
git clone https://github.com/jundot/omlx.git
cd omlx
make dev
pytest
```

### Web UI

The web admin UI lives in `apps/omlx-web/` and ships in the same package, so `make dev` installs it too. After editing its templates, JavaScript, or translations, run `make web` to rebuild the CSS and normalize the translation files.

### macOS App

The native SwiftUI app lives at `apps/omlx-mac/`. Requires Xcode 26.5+ and Python 3.11+. venvstacks is declared as a dev dependency so `make dev` (or `uv sync --dev`) brings the pinned version in. The build script also falls back to `uvx venvstacks` or `pipx run venvstacks` if you prefer a host-global tool runner.

```bash
# Stage a runnable oMLX.app (xcodebuild + venvstacks Python layers + native kernels + ad-hoc sign)
make app

# Result lands at apps/omlx-mac/build/Stage/oMLX.app
open apps/omlx-mac/build/Stage/oMLX.app

# Force a fresh venvstacks rebuild (otherwise it's cached by fingerprint)
apps/omlx-mac/Scripts/build.sh release --rebuild-donor
```

First cold build takes 10–20 minutes (venvstacks Python layer assembly). Subsequent builds reuse the cached `packaging/_export/` and finish in about 4 minutes. See [packaging/README.md](packaging/README.md) for the layer configuration and [apps/omlx-mac/](apps/omlx-mac/) for the Swift sources.

## Contributing

Contributions are welcome! See [Contributing Guide](docs/CONTRIBUTING.md) for details.

- Bug fixes and improvements
- Performance optimizations
- Documentation improvements

## License

[Apache 2.0](LICENSE)

## Acknowledgments

- [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm) by Apple
- [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) - Vision-language model inference on Apple Silicon
- [vllm-mlx](https://github.com/waybarrios/vllm-mlx) - oMLX started from vllm-mlx v0.1.0 and evolved significantly with multi-model serving, tiered KV caching, VLM with full paged cache support, an admin panel, and a macOS menu bar app
- [venvstacks](https://venvstacks.lmstudio.ai) - Portable Python environment layering for the macOS app bundle
- [mlx-embeddings](https://github.com/Blaizzy/mlx-embeddings) - Embedding model support for Apple Silicon
- [dflash-mlx](https://github.com/bstnxbt/dflash-mlx) - Block diffusion speculative decoding on Apple Silicon
- [MTPLX](https://github.com/youssofal/mtplx) - Lightning MTP's verify-shape Metal kernels are powered by MTPLX by Youssof Altoukhi, which also inspired the depth-k pipeline
- [mlx-serve](https://github.com/ddalcu/mlx-serve) - Qwen GDN and QSA kernels (one via its mlxfast-challenge port) and the Linux helper's expert kernels and MLX CUDA patches are adapted from its MIT-licensed code
- [TensorFold](https://github.com/ashhart/TensorFold) - The Linux helper's sparse-attention and Gated DeltaNet CUDA kernels for MiniMax M3, GLM-5.3 and Qwen3.8 Flash-Next are adapted from its Apache-2.0 kernels
- [QTIP](https://arxiv.org/abs/2406.11235) - oQh builds on QTIP's trellis quantization for LLMs by Albert Tseng, Qingyao Sun, David Hou and Christopher De Sa
- [FITQ](https://github.com/Morrowmake/fitq) - oQh uses FITQ's trellis code types (spec by Morrowmake, CC BY 4.0), and its tile search rules and rounding are adapted from the FITQ converter (Apache-2.0) and rewritten for Metal
- [@robrrrrt](https://github.com/robrrrrt) - The shared oQh v2 expert offloader adapts the layout checks, slot cache and memory estimate from [Flint expert offload in #6404](https://github.com/jundot/omlx/pull/6404).
- [suntp/vllm-metal](https://github.com/suntp/vllm-metal) - Qwen4's packed QSA verify scoring and radix block selection kernels for batches beyond the Metal selector limit are adapted from suntp's Qwen4 work
- [Splash](https://github.com/incoai/splash) - The verify-shape linear and attention kernels and GGUF tokenizer loading are adapted from its Apache-2.0 code, and it can serve models as an external engine
- [SiliconScope](https://github.com/kennss/SiliconScope) - The menu bar statistics take their design and rendering approach from SiliconScope by Kennt Kim, which also inspired the energy-efficient re-render gating
- [m5gpu](https://github.com/beamivalice/m5gpu) - The GPU power limit writes the AGX GPU power target that m5gpu by beamivalice documented (`SetMaxGPUAbsolutePower` with `AbsoluteTarget`, and `-1000` to remove it)
- [vLLM](https://github.com/vllm-project/vllm) - The Nemotron-Labs Dory2.0 model code follows the Apache-2.0 implementation NVIDIA wrote for vLLM
- [ming-tts-serve](https://github.com/sbusso/ming-tts-serve) - Ming-3.0-tts's pipelined decode loop follows Stéphane Busso's ming-tts-serve, and its fused DiT kernels are adapted from ming-tts-serve's MIT-licensed `ming_fused.zig`
- [Wikipedia](https://www.wikipedia.org) - Parts of the built-in oQ and oQe calibration text are truncated excerpts of Wikipedia articles, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
