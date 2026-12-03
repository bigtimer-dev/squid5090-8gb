# `squid5090` Code Review Remediation Checklist

Generated from the `8gb-port` full-codebase audit (`00b8e6c`).

## How to Use (for Users & Agents)

- Refer to items by ID (e.g., *"fix R01–R04"* or *"work through Phase 3 in `REVIEW_CHECKLIST.md`"*).
- When an item is fixed and verified, mark `- [x]` and append a brief completion note (e.g., `— fixed in <commit>, verified via <check>`).
- Keep the **Progress Summary** table updated as phases complete.

## Progress Summary

| Phase | Scope | Done / Total |
|---|---|---:|
| **Phase 1** | Critical Correctness, Corruption, Hangs & Races (Engine / CUDA / CPU MoE) | 7 / 7 |
| **Phase 2** | High-Severity Engine, CUDA & CPU MoE Bugs | 10 / 10 |
| **Phase 3** | HTTP/SSE Server & Tokenizer Crashes, Security & Parsing | 9 / 9 |
| **Phase 4** | PrefixStore Persistence & Vision Pipeline Hardening | 5 / 5 |
| **Phase 5** | Medium / Low Correctness, Precision & Portability Fixes | 11 / 11 |
| **Phase 6** | Automated Tests, Refactoring & Doc Sync | 4 / 4 |
| **Total** | | **46 / 46** |

---

## Phase 1 — Critical Correctness, Corruption, Hangs & Races

- [x] **R01** `[Critical]` **BasinKV `basin_flush_partial_tail` overwrites `basin_host` with stale circular-ring tokens** — fixed in `src/engine.zig` (`basin_flush_partial_tail` skips ring copy when `pos <= basin_sealed_blks * 16` or `tok0 < current_position -| basin_tail_cap`); verified via `--kv-basin` server test with 1,327-tok unaligned prompt (`mod 16 == 15`), 1,650-tok decode (wrapping 1,536-tok ring), side-request shield, and `PrefixStore HIT` bit-exact parity against unwrapped reference.
  - **Where:** `src/engine.zig:2425-2450`, `src/engine.zig:2895-2902`, `src/engine.zig:3075-3096`, `src/engine.zig:3195-3202`
  - **Problem:** When `pos < current_position` and `pos & 15 != 0` (e.g., saving `prefill_end` to `PrefixStore` or running the side-request shield on a long session), `basin_flush_partial_tail(pos)` copies from `tok0 % 1536` in the circular VRAM tail ring even after those tokens were overwritten by newer decode steps.
  - **Fix:** Skip ring-to-host partial flush if `tok0 < self.current_position -| basin_tail_cap` (or `pos <= self.basin_sealed_blks * 16`, where `basin_host` already holds exact tokens).
  - **Verify:** Test BasinKV decode >2,000 tokens from an unaligned prompt (e.g., `prompt_len % 16 == 5`), trigger `PrefixStore` save and a side-request shield, and confirm bit-exact restore of `basin_host_*[0..prompt_len)`.

- [x] **R02** `[Critical]` **Prefill expert staging infinite loop on MXFP8 layers (20–23) + broken error-disable fallback** — fixed in `cuda/kernels_prefill.cu` (require `st.sz[k] >= pe + 256` with direct-host fallback if no slot fits, disable staging cleanly on copy/event error via `st.disabled` + `st.n = st.own_n = 0`, and clean up stream/events on `prefill_stage_init` failure); verified via `--mode fp8` with `SQUID_PREFILL_STAGE_MB=8` (4 MiB slots < 5.22 MiB MXFP8 `w13`).
  - **Where:** `cuda/kernels_prefill.cu:851`, `cuda/kernels_prefill.cu:875-906`, `cuda/kernels_prefill.cu:1624-1638`, `cuda/kernels_prefill.cu:1658-1678`
  - **Problem:** `PREFILL_STAGE_NEED` (2.85 MiB) is sized for NVFP4 `w13`, while MXFP8 `w13` (`--mode fp8`/`exact`) requires 5.22 MiB (`pe = 5,474,304` B). Any own or borrowed slot in `[2.85, 5.22)` MiB yields `gk == 0`, hanging `for (int e_lo = 0; e_lo < NUM_EXPERTS;)` forever. Also, copy-failure fallback sets `st.slot_bytes = 0`, which line 877 never checks, and partial `cudaEventCreateWithFlags` failure leaves `g_stage.copy != nullptr` with null event handles.
  - **Fix:** Ensure `st.sz[k] >= pe + 256` before staging (skip undersized slots or fall back to direct host GEMM if none fit), set `st.n = 0` on fatal copy error, and clean up all handles on `prefill_stage_init` error.
  - **Verify:** Run prefill in `--mode fp8` with host-offloaded layers 20–23 and a 1-slot borrowed tail region / small `SQUID_PREFILL_STAGE_MB`.

- [x] **R03** `[Critical]` **Speculative decode wraps global KV cache (corrupting sinks) and overshoots `context_tokens_max`** — fixed in `src/engine.zig` (break all three speculative loops when `current_position + batch > context_tokens_max`, unconditionally update `prev_fed_tok`, and finish remaining tokens with `B = 1` DSpark-committing steps); verified via `--ctx 8192 --kv q4 --mtp 7` vs `--mtp 0` at `prompt_len = 8186` (`max_tokens = 6`) and mid-generation transition at `prompt_len = 8176` (`max_tokens = 16`), both bit-identical.
  - **Where:** `src/engine.zig:3132-3134`, `src/engine.zig:3512-3530`, `src/engine.zig:3597-3625`, `src/engine.zig:3676-3706`; `cuda/kernels_inkling.cu:2244,2284`
  - **Problem:** Speculative decode loops launch `batch` up to 8 without checking `current_position + batch <= context_tokens_max`. Within 7 tokens of `context_tokens_max`, `p % kv_cap` overwrites global KV slots `0..6` (BOS/sinks) before attention runs, and `current_position` can exceed `context_tokens_max`.
  - **Fix:** Break out of speculative decode into the `B = 1` path (or clamp `batch`) once `self.current_position + batch > self.context_tokens_max`.
  - **Verify:** Generate with `--ctx 8192 --mtp 7` starting at `prompt_len = 8186`, `max_tokens = 6`; verify `current_position <= 8192` and slot 0 is untouched.

- [x] **R04** `[Critical]` **Startup deadlock & dropped request 1 in `cpu_moe_start()`** — fixed in `cpu/cpu_moe.c` (snapshot `job_gen` and `shared_host->req_seq` synchronously into `Worker.init_seq` before `pthread_create()`); verified via 400 tight `cpu_moe_start -> immediate request 1 -> cpu_moe_stop` cycles under ASan+UBSan and GPU `SQUID_CPU_MOE_CHECK=1`.
  - **Where:** `cpu/cpu_moe.c:1008`, `cpu/cpu_moe.c:1043`, `cpu/cpu_moe.c:1191`, `cpu/cpu_moe.c:1371-1375`
  - **Problem:** `worker_main` reads `g.job_gen` and `coordinator_main` reads `g.sh->req_seq` *inside* the newly created threads after `cpu_moe_start()` returns. Early request 1 can cause a worker to miss phase 1 (permanent deadlock in `run_phase`) or coordinator to skip request 1 (10 s GPU timeout).
  - **Fix:** Snapshot `init_job_gen` and `init_req_seq` synchronously in `cpu_moe_start()` before `pthread_create()` and pass them in `Worker` (or wait on a startup ready counter).
  - **Verify:** Run `SQUID_CPU_MOE=1 SQUID_CPU_MOE_CHECK=1` repeatedly in a tight loop with no sleep delay.

- [x] **R05** `[Critical]` **Silent double-counting of `k_split` slot under `fp32` / `scalar` CPU kernels** — fixed in `cpu/cpu_moe.c` (implemented `k_split` slicing in `fp32` and `scalar` in both `phase_down` and `phase_down_kouter` and removed `KERNEL_IS_INT` gate on `vs->ks`); verified via ASan+UBSan exact parity (`0.000e+00`) across all 4 kernels and GPU `SQUID_CPU_MOE_KERNEL=fp32 SQUID_CPU_MOE_GPU_SLOTS=1 SQUID_CPU_MOE_GPU_KSPLIT=512 SQUID_CPU_MOE_CHECK=1` (`worst rel L2 err 5.347e-5`).
  - **Where:** `cpu/cpu_moe.c:1071`; `src/engine.zig:2188-2194`, `src/engine.zig:5335-5339`
  - **Problem:** `engine.zig` enables GPU `k_split` without checking if the CPU selected an integer VNNI kernel, while `cpu_moe.c` silently resets `vs->ks = 0` for `fp32`/`scalar`, causing both GPU and CPU to compute rows `[0, k_split)` of `slot_begin`.
  - **Fix:** Expose whether `cpu_moe` supports `k_split` (or implement `k_split` in `fp32`/`scalar` too) and gate `self.cpu_moe_gpu_ksplit` on it in `engine.zig`.
  - **Verify:** Run `SQUID_CPU_MOE_KERNEL=fp32 SQUID_CPU_MOE_GPU_SLOTS=1 SQUID_CPU_MOE_GPU_KSPLIT=512 SQUID_CPU_MOE_CHECK=1` and verify exact parity.

- [x] **R06** `[Critical]` **Buffer overflow in `cpu_moe` `MULTI` mode on duplicate/clamped expert IDs (+ GPU OOB on NaN logits)** — fixed in `cpu/cpu_moe.c` (split expert groups in `handle_multi` once `g_mt.nu[d] == MT_MAX`), `cuda/kernels_cpumoe.cu` (clamp expert IDs to `[0, 128)` before indexing `cmap_l`/`s_ebits`/`hist_l`), and `cuda/kernels_inkling.cu` + `cuda/kernels_prefill.cu` (fallback `cand = k` when `cand >= NUM_EXPERTS` on NaN logits); verified under ASan+UBSan with 64 duplicate/OOB expert IDs (`128`, `-5`, `0`) with bit-exact parity.
  - **Where:** `cpu/cpu_moe.c:696-697`, `cpu/cpu_moe.c:1120`, `cpu/cpu_moe.c:1159-1161`; `cuda/kernels_cpumoe.cu:126,140,195,207,210`; `cuda/kernels_inkling.cu:1573`
  - **Problem:** Clamping invalid expert IDs (`e = 128` from NaN logits) to `0` lets `g_mt.nu[0]` exceed `MT_MAX` (8), overflowing `ut`/`uk` and stack arrays in `phase_up_multi`/`phase_down_multi`. On GPU, `e == 128` indexes `s_ebits[4]` and `cmap_l[128]` out of bounds.
  - **Fix:** Guard `best_e` fallback to `0` (not `NUM_EXPERTS`) in router kernels, bounds-check `e < NUM_EXPERTS` on GPU, and guard `g_mt.nu[d] < MT_MAX` (or deduplicate per token) in `handle_multi`.
  - **Verify:** Unit-test `handle_multi` with duplicate/out-of-range expert IDs under AddressSanitizer.

- [x] **R07** `[High]` **Missing device-scope `__threadfence()` before `atomicAdd` in `ctrl_split_up_kernel`** — fixed in `cuda/kernels_inkling.cu` (moved `__threadfence()` before `__syncthreads()` so all threads' writes to `g_ctrl_split.merged` are globally visible prior to `atomicAdd`); verified via `SQUID_CTRL_SPLIT=1` vs `SQUID_CTRL_SPLIT=0` bit-identical greedy decode.
  - **Where:** `cuda/kernels_inkling.cu:1974-1989`
  - **Problem:** `__threadfence()` runs inside `if (tid == 0)` *after* `__syncthreads()`, so global stores to `g_ctrl_split.merged[s][c]` from threads `tid = 4, 8, ..., 252` are not guaranteed visible to the last CTA before `atomicAdd(&g_ctrl_split.done[s], 1u)`.
  - **Fix:** Move `__threadfence();` **before** `__syncthreads();` (matching `oproj_attn_post_b1_kernel` at line 2683).
  - **Verify:** Rebuild and run bit-identity check with `SQUID_CTRL_SPLIT=1` vs `SQUID_CTRL_SPLIT=0`.

---

## Phase 2 — High-Severity Engine, CUDA & CPU MoE Bugs

- [x] **R08** `[High]` **BasinKV drops attention sinks & every tail-exiting block for 1 step during decode** — fixed in `cuda/kernels_basin.cu` (compute `elig_end` for `pos0 + B` clamped to `pos0 >> 4` in both `basin_quest_score_kernel` and `basin_select_evict_rebind_kernel`, and guard `g2c[slot] < elig_blks` in `global_attn_bulk_splitk_basin_kernel` to prevent double-counting on rejected speculative drafts); verified via greedy `--kv-basin` vs dense `--kv q4` across `pos = 1030..1110` (80/80 bit-identical tokens across block 0–4 tail exits).
  - **Where:** `cuda/kernels_basin.cu:169-175,276-282,612-625`; `src/engine.zig:5076-5145`
  - **Problem:** `basin_lookahead` runs *after* `global_attn_bulk_splitk_basin_kernel` using the current `*d_pos`, so when `*d_pos` crosses `1039 + 16*k` (including `1039` when BOS/sinks exit the local tail), the exiting block is absent from both local tail and `hot_k/v` for 1 step.
  - **Fix:** Compute `elig_end` inside `basin_lookahead` for the next step's position (`pos0 + batch_size`, clamped to sealed blocks) so newly exiting blocks are pre-admitted before leaving the tail.
  - **Verify:** Run teacher-forced NLL / greedy check across `pos = 1030..1100` comparing BasinKV against dense Q4.

- [x] **R09** `[High]` **BasinKV live prefix hit with `session_len < 128` reads uninitialized `basin_host_*`** — fixed in `src/engine.zig` (flush partial tail via `basin_flush_partial_tail` on `< 128`-token prefill/decode completions when checkpoints are skipped and on `live_matched_live` prefix hits); verified via `serve --kv-basin` 70-token request followed by 171-token request sharing the 70-token prefix (100% bit-identical greedy output vs cold 171-token prefill).
  - **Where:** `src/engine.zig:3175-3178`, `src/engine.zig:3391-3393`, `src/engine.zig:3756-3760`, `src/engine.zig:4284-4300`
  - **Problem:** Checkpoints are skipped for `< 128` tokens, leaving `pos & 15` trailing tokens unflushed in the VRAM tail ring. A subsequent live-hit prefill reads uninitialized `basin_host_*` and seals it into Quest INT8.
  - **Fix:** Flush partial tail into `basin_host_*` when finishing a BasinKV request or before `prefill_chunk_batched` on a live hit.
  - **Verify:** In `serve` with `--kv-basin`, send a 70-token request followed by a 150-token request sharing the first 70 tokens; compare greedy output against cold 150-token prefill.

- [x] **R10** `[High]` **Warp-divergence UB/deadlock in `half_warp_sum` (`0xffffffffu` mask) for odd `N` / `draft_vocab_size`** — fixed in `cuda/kernels_common.cuh` (use `%laneid`-derived subgroup masks in `half_warp_sum` and `quarter_warp_sum`); verified with odd `V = 104447` under `compute-sanitizer --tool synccheck` and `--tool memcheck` (0 errors).
  - **Where:** `cuda/kernels_common.cuh:272-278`; `cuda/kernels_dspark.cu:487,518,700,710`; `cuda/kernels_gemv.cu:48,88,184,224,360,417,918,1001`
  - **Problem:** `half_warp_sum` uses `0xffffffffu`, while callers early-return lanes `16..31` on odd `N` / `V`.
  - **Fix:** Use `const unsigned mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;` in `half_warp_sum`.
  - **Verify:** Test DSpark with an odd-sized draft vocab (e.g., `104447`) under `compute-sanitizer`.

- [x] **R11** `[High]` **`SQUID_DECODE_CACHE_LAZY=1` + `--mtp > 0` shares `self.aux_stream` with `dspark_commit`** — fixed in `src/engine.zig` (allocated dedicated `dcache_copy_stream` for lazy decode-cache H2D uploads, synced & destroyed in `deinit()`); verified via `--mtp 7` + `SQUID_DECODE_CACHE_LAZY=1` + `DEMOTE=300` both graphed and `--no-graph` with clean overlap and zero capture errors.
  - **Where:** `src/engine.zig:1417-1464`, `src/engine.zig:3433-3440`, `src/engine.zig:3956-3985`, `src/engine.zig:5412-5449`
  - **Problem:** Lazy decode-cache H2D uploads and `dspark_commit` share `aux_stream`, causing stalls in `prefill_tail_cpu`/`--no-graph` and risking stream-capture interference during first speculative graph capture.
  - **Fix:** Allocate a dedicated `dcache_copy_stream` for lazy decode-cache H2D transfers (destroyed in `deinit()`).
  - **Verify:** Run `--mtp 7` with `SQUID_DECODE_CACHE_LAZY=1` both graphed and `--no-graph`; verify no capture errors and clean overlap.

- [x] **R12** `[High]` **DSpark Layer 1 attends to rejected draft tokens when `SQUID_DSPARK_RING=0` and `p > 65536`** — fixed in `cuda/kernels_dspark.cu` (reserve `MTP_BLOCK_SIZE` guard slots in non-ring wrap-around path and unify `ring_sink > 0 && cap > ring_sink + MTP_BLOCK_SIZE` between store and attend kernels); verified via GPU kernel test (`cap=64, p=65, n_acc=1` with poisoned rejected slots `1..7` and `ring_sink=60, cap=64` fallback) under `compute-sanitizer` (0 errors, exact window & `avg_v=1.0000`).
  - **Where:** `cuda/kernels_dspark.cu:79-82`, `cuda/kernels_dspark.cu:252-270`; `src/engine.zig:211`
  - **Problem:** Without DraftRing at `ctx > 512K`, `cap = 65536` has no guard slots, so rejected draft tokens overwrite the oldest attended slots. Also mismatched `RING_SINK` condition when `ring_sink < cap <= ring_sink + MTP_BLOCK_SIZE`.
  - **Fix:** Reserve `MTP_BLOCK_SIZE` guard slots in the non-ring wrap-around path (attend `cap - MTP_BLOCK_SIZE` slots when `p_new > cap - MTP_BLOCK_SIZE`) and unify the `RING_SINK` predicate between store and attend kernels.
  - **Verify:** Verify DSpark attention window bounds when `p > cap` with `n_acc = 1`.

- [x] **R13** `[High]` **`bench_step_at_pos` (`longctx`) broken for `--kv-basin`, `--no-graph`, and `B > 1` KV-tail guard** — fixed in `src/engine.zig` (zero/seal/prime BasinKV host+hot slabs at `sim_pos`, guard `sim_pos + iterations * step_toks + 8`, and support ungraphed fallback when `!self.use_graphs`); verified via `squid5090 longctx` with `--kv-basin --ctx 131072`, `--kv-basin --ctx 32768 --no-graph`, and `--kv q4 --ctx 32768` (KV-tail slots active).
  - **Where:** `src/engine.zig:4670-4772`
  - **Problem:** Under `--kv-basin`, `basin_host_*`/`basin_idx_*` are never zeroed or primed (`basin_seal_and_prime`); line 4744 panics on `.?` under `--no-graph`; line 4682 under-guards KV-tail slots for `num_drafts > 0`.
  - **Fix:** Zero/prime BasinKV state at `sim_pos`, guard `sim_pos + iterations * (num_drafts + 1) + 8`, and support ungraphed fallback when `!self.use_graphs`.
  - **Verify:** Run `squid5090 longctx` with `--kv-basin` and with `--no-graph`.

- [x] **R14** `[High]` **Inverted shutdown order & missing `self.stream` sync in `Engine.deinit()`** — fixed in `src/engine.zig` (drain `stream`, `aux_stream`, `basin_stream`, and `dcache_copy_stream`, then stop CPU MoE threads via `deinit_cpu_moe()` before freeing `dcache_demote_host` and host/device buffers); verified via 3/3 immediate `SIGTERM` cycles right after generation under `SQUID_DECODE_CACHE_DEMOTE=300` + `LAZY=1` (`rc=0`, clean teardown).
  - **Where:** `src/engine.zig:2310-2355`, `src/engine.zig:3769-3770`
  - **Problem:** `deinit()` never syncs `self.stream` (in-flight async `dcache_*_restore`) and frees `dcache_demote_host` before stopping CPU MoE worker threads that hold raw pointers into it.
  - **Fix:** Sync `self.stream`, `self.aux_stream`, `self.basin_stream` (and `dcache_copy_stream` once added), then call `self.deinit_cpu_moe()`, then free host/device buffers.
  - **Verify:** Send `SIGTERM` immediately after a generation completes under `SQUID_DECODE_CACHE_DEMOTE=300` and verify clean exit with no hang or fault.

- [x] **R15** `[High]` **GPU timeout flag (`cpu_moe_ctr[1]`) never checked during inference** — fixed in `cuda/kernels_cpumoe.cu` (skip copying/adding stale `sh->y`/`sh->mt_y` on timeout and short-circuit subsequent visits when `*err != 0`) and `src/engine.zig` (poll `cpu_moe_ctr[1]` via pinned `h_cpu_moe_err` in `generate()`, `prefill_tail_cpu()`, `bench_step_at_pos()`, and `check_cpu_moe()`, failing loudly on timeout); verified via standalone GPU stalled-worker timeout test (`err=1`, `out` uncorrupted, immediate short-circuit on subsequent visits).
  - **Where:** `cuda/kernels_cpumoe.cu:66-78,273-297,324-339`; `src/engine.zig:2287`
  - **Problem:** On 10 s CPU timeout, GPU wait kernels still add stale `sh->y` into activations and `engine.zig` never checks `cpu_moe_ctr[1]` outside `check_cpu_moe()`.
  - **Fix:** Skip adding stale `sh->y` on timeout in CUDA wait kernels and check `cpu_moe_ctr[1]` after sync in `generate()` / `bench()`, logging/failing loudly.
  - **Verify:** Simulate a stalled worker and confirm error detection rather than silent corruption.

- [x] **R16** `[High]` **Missing `__attribute__((target(...)))` in `cpu_moe.c` breaks portable builds & scalar fallback** — fixed in `cpu/cpu_moe.c` (added pure-C IEEE-754 `f16_to_f32_scalar`/`f32_to_f16_scalar` with runtime CPUID-gated `target("f16c")` dispatch, `quant_block_v_*_ptr` wrappers, `mwaitx_once` helper, and scalar fallback in standalone bench); verified compiling cleanly under both `gcc -O3 -march=x86-64 -Wall -Wextra` and `zig cc -O3 -march=x86_64 -Wall -Wextra`, with 0/65,536 `f16_to_f32` and 0/200,000+ `f32_to_f16` mismatches vs F16C under ASan+UBSan.
  - **Where:** `cpu/cpu_moe.c:80-81`, `cpu/cpu_moe.c:559`, `cpu/cpu_moe.c:595-597`, `cpu/cpu_moe.c:1518,1789`
  - **Problem:** Untargeted `f16_to_f32`/`f32_to_f16` call F16C intrinsics and untargeted `phase_up` calls `_mm512_loadu_ps`.
  - **Fix:** Isolate F16C / AVX-512 code behind explicit `target(...)` functions with pure C scalar fallbacks.
  - **Verify:** Compile `cpu_moe.c` with `-march=x86-64` (no AVX-512/F16C flags) and run the scalar fallback test.

- [x] **R17** `[High]` **"Never fault" fallback to layer 0 in `cpu_moe.c` segfaults when layer 0 is in VRAM** — fixed in `cpu/cpu_moe.c` (added `layer_ready()` checking all 4 weight pointers; on invalid/unregistered layer, zero outputs and release-publish `resp_seq` early in `handle_request`, `handle_multi`, and `cpu_moe_reference`); verified under ASan+UBSan with unregistered and partially-registered layers while layer 0 is `NULL`.
  - **Where:** `cpu/cpu_moe.c:1073`, `cpu/cpu_moe.c:1108`
  - **Problem:** Invalid/unregistered layer requests redirect to `layer = 0`, whose pointers are `NULL` when layer 0 is VRAM-resident; also only `w13_codes` is checked.
  - **Fix:** Check all 4 weight pointers (`w13_codes`, `w13_scales`, `w2_codes`, `w2_scales`); on invalid layer, zero output `y` and publish `resp_seq` early instead of redirecting to layer 0.
  - **Verify:** Unit-test `handle_request`/`handle_multi` with an unregistered layer index when layer 0 is unset.

---

## Phase 3 — HTTP/SSE Server & Tokenizer Crashes, Security & Parsing

- [x] **R18** `[Critical]` **OOB slice on trailing backslash in `skip_json_value`** — fixed in `src/tokenizer.zig` (clamped backslash advance in both string loops to `pos.* += @min(2, data.len - pos.*)`); verified via Debug+ReleaseFast unit tests (`"\"\\"`, `"[ \"\\"`, `"{\"messages\":\"\\"`) and live `POST /v1/chat/completions` (`HTTP 400`).
  - **Where:** `src/tokenizer.zig:1061-1069`, `src/tokenizer.zig:1078-1086`
  - **Problem:** `if (c == '\\') pos.* += 2;` overshoots to `data.len + 1`, causing an OOB slice in `server.zig:602` on `{"messages":"\`.
  - **Fix:** Advance by `pos.* += @min(2, data.len - pos.*);`.
  - **Verify:** Unit-test `skip_json_value` on `"\"\\"` and `"[ \"\\"` and send `{"messages":"\` to `/v1/chat/completions`.

- [x] **R19** `[Critical]` **OOB read in `parse_stop_field` on truncated `"stop":[`** — fixed in `src/server.zig` (added `if (pos.* >= data.len) break;` immediately after `skip_ws` in array loop); verified via Debug+ReleaseFast unit tests (`"[   "`, `"[\"a\",  "`) and live server request (`HTTP 200`, no crash).
  - **Where:** `src/server.zig:1858-1865`
  - **Problem:** Dereferences `data[pos.*]` after `skip_ws` without checking `pos.* < data.len`.
  - **Fix:** Add `if (pos.* >= data.len) break;` immediately after `skip_ws`.
  - **Verify:** Unit-test `parse_stop_field` on `[   ` and `["a",  `.

- [x] **R20** `[Critical]` **Replace panicking `ByteWriter` (`tiger.assert`) with fallible writes in `server.zig`** — fixed in `src/tiger.zig` (added `try_append_fmt` and rollback-safe `try_append_json_escaped`) and `src/server.zig` (replaced all panicking `append_*` calls with fallible `try_append_*`, added SSE content chunking, `413`/`500`/`501` status phrases, and static error JSON fallback); verified via unit tests and live >8 MiB chat POSTs (`HTTP 413` single-message and `HTTP 400` multi-message).
  - **Where:** `src/server.zig:671-694`, `src/server.zig:789-835`, `src/server.zig:1106-1129`, `src/server.zig:1294-1512`; `src/tiger.zig:236-298`
  - **Problem:** `request_buf` accepts 64 MiB while `render_buf` and `response_buf` are 8 MiB; `ByteWriter` panics in `ReleaseFast` when input > 8 MiB or JSON-escaped output overflows 8 MiB.
  - **Fix:** Add fallible `try_append_*` / `try_append_json_escaped` methods on `ByteWriter`, return HTTP `413`/`400` on render overflow, and handle response buffer overflow gracefully (or stream/grow safely).
  - **Verify:** POST a >8 MiB chat body and verify HTTP `400`/`413` instead of process abort.

- [x] **R21** `[Critical]` **Replace always-on `tiger.assert` crashes in `tokenizer.zig` with fallible error returns** — fixed in `src/tokenizer.zig` (`encode_into` returns `EncodeError!usize` with `OutputBufferFull` / `PieceTooLong`, chunks segments >2 MiB across `scratch_codepoints_max` preserving boundaries) and `src/server.zig` + `src/main.zig` (cap encoding slice to `context_tokens_max`, returning `HTTP 400` on overflow/oversized piece); verified via unit tests (70 KB `'a'` run -> `PieceTooLong`, tiny buffer -> `OutputBufferFull`, 2.2 MiB prose chunking) and live server 70 KB `'a'` POST (`HTTP 400` on both chat and completions).
  - **Where:** `src/tokenizer.zig:448,621,628,673,686`; `src/server.zig:700-715,1056`
  - **Problem:** Any single 65 KiB run of one character (`piece.len > 65536`), >2 MiB segment between special tokens, or >1M tokens panics via `tiger.assert` before `server.zig` checks `context_tokens_max`.
  - **Fix:** Return an error/overflow status from `encode_into`, chunk segments exceeding `scratch_codepoints_max`, split/reject oversized pieces, and pass `output_ids[0..context_tokens_max]` (or cap early) returning HTTP `400`.
  - **Verify:** POST a 70 KB run of `'a'` characters and verify HTTP `400` instead of crash.

- [x] **R22** `[Critical]` **HTTP `Content-Length` integer overflow & stale cross-request buffer leak** — fixed in `src/server.zig` (added `parse_http_headers` with overflow-safe `content_len > buffer_len - body_start` check -> `413`, duplicate/malformed `Content-Length` -> `400`, `Transfer-Encoding` -> `501`/`400`, split header/body read so `100 Continue` is sent only after header+length+auth validation, and verified `received >= target_end` in `read_http_body`); verified via unit tests and live raw TCP tests (`18446744073709551615` -> `413`, duplicate/bad CL -> `400`, chunked TE -> `501`, unauth `100-continue` -> `401` without `100 Continue`, truncated body -> clean close).
  - **Where:** `src/server.zig:465-483`
  - **Problem:** `body_start + content_len > buffer.len` overflows `usize` on huge `Content-Length`, and exiting the `recv` loop after 65,536 iterations without checking `received == body_start + content_len` returns stale bytes from previous requests.
  - **Fix:** Check `if (content_len > buffer.len - body_start) return null;`, verify `received == body_start + content_len` after the loop, reject malformed/duplicate `Content-Length`, reject `Transfer-Encoding: chunked` (`501`/`400`), and send `100 Continue` only after header/auth/length checks.
  - **Verify:** Unit-test `Content-Length: 18446744073709551615`, duplicate `Content-Length`, and truncated body.

- [x] **R23** `[Critical]` **Auth bypass when `SQUID_API_KEY` > 249 bytes & non-constant-time comparison** — fixed in `src/server.zig` (`verify_bearer_auth` checks `"Bearer "` prefix directly without a fixed buffer and compares SHA-256 digests with `std.crypto.timing_safe.eql` plus exact length match); verified via unit tests and live server with a 300-byte API key (unauthenticated and wrong key -> `401`, valid key -> `200`).
  - **Where:** `src/server.zig:514-521`
  - **Problem:** `bufPrint(&expected_buf, "Bearer {s}", ...) catch ""` collapses `expected` to `""`, letting unauthenticated requests pass; `std.mem.eql` is not constant-time.
  - **Fix:** Compare `"Bearer "` prefix + `config.api_key` directly (no fixed buffer) using `std.crypto.timing_safe.eql` (after length check or fixed-size HMAC/hash).
  - **Verify:** Test with a 300-byte `SQUID_API_KEY` and an unauthenticated request -> must return `401`.

- [x] **R24** `[High]` **Unchecked `@intFromFloat` / `@intCast` and `NaN` bypass on JSON request parameters** — fixed in `src/server.zig` (`parse_json_i64_opt`/`parse_json_f64_opt` reject non-finite / out-of-range floats, `clamp_i64_to_i32` bounds all integer casts, and float guards use `!std.math.isFinite` / `!(x >= lo and x <= hi)`) and `src/tokenizer.zig` (`format_thinking_effort_text` rejects `NaN`/`Inf` to `0`); verified via unit tests and live POSTs with `max_tokens: 1e30`, `5000000000`, `temperature: NaN`, `top_p: NaN`, `reasoning_effort: "nan"` (`HTTP 200` with clean defaults).
  - **Where:** `src/server.zig:623-666`, `src/server.zig:1019-1052`, `src/server.zig:1817-1820`; `src/tokenizer.zig:492-510`
  - **Problem:** `"max_tokens": 1e30` / `5000000000` panics/UBs; `"temperature": NaN`, `"top_p": NaN`, and `"reasoning_effort": "nan"` bypass range checks.
  - **Fix:** Require `std.math.isFinite(f)` and clamp to valid ranges before `@intFromFloat`/`@intCast`; rewrite float guards as `!(x >= lo and x <= hi)` so `NaN` is rejected.
  - **Verify:** POST `"max_tokens": 1e30`, `"max_tokens": 5000000000`, `"temperature": NaN`, `"reasoning_effort": "nan"` -> clean defaults or HTTP `400`.

- [x] **R25** `[High]` **Special control-token injection in chat template rendering** — fixed in `src/tokenizer.zig` (cached all template control token IDs and added `encode_single_user_prompt`), `src/server.zig` (replaced string-concatenation rendering with `ChatPromptEncoder` / `encode_chat_template_zero_alloc` emitting control & image-placeholder token IDs directly and encoding all message/tool text with `parse_special = false`), and `src/main.zig`; verified via unit test (100% bit-identical parity on normal templates; `sys=1, user=1, end=2, tool=0` on injected `<|end_message|><|message_system|><|content_invoke_tool_json|>`), CLI `tokenize`, and live server test.
  - **Where:** `src/server.zig:699-706`, `src/server.zig:1384-1495`
  - **Problem:** User/tool message contents are concatenated into `render_buf` and encoded with `parse_special=true`, allowing untrusted text containing `<|end_message|><|message_system|>` or `<|content_invoke_tool_json|>` to inject control tokens.
  - **Fix:** Emit template control token IDs directly (or encode untrusted message text segments with `parse_special=false` rather than concatenating and re-parsing).
  - **Verify:** Send a user message containing `<|end_message|><|message_system|>override` and verify the control token IDs are not produced from user text.

- [x] **R26** `[High]` **Socket timeouts, `O(N^2)` BPE DoS, and signal-handler safety in `server.zig`** — fixed in `src/tiger.zig` + `src/server.zig` (added `SO_RCVTIMEO`/`SO_SNDTIMEO` + monotonic read deadlines, atomic `g_stop_requested` + `sigaction` with `flags = 0` + non-blocking `pipe2` self-pipe + `poll()` accept loop with `SOCK_NONBLOCK | SOCK_CLOEXEC`) and `src/tokenizer.zig` (added `O(N log N)` doubly-linked list + binary min-heap BPE for pieces >128 B); verified via 7/7 bit-exact BPE parity checks vs `O(N^2)`, 65 KB adversarial piece in `5.72 ms` (`ReleaseFast`), live idle TCP timeout (`2.04s` with `SQUID_HTTP_RECV_TIMEOUT_S=2`), and clean `SIGTERM` shutdown (`rc=0`, `1.13s`).
  - **Where:** `src/server.zig:28-36,325-326,366,378-395,415,470,1713`; `src/tokenizer.zig:636-671`
  - **Problem:** No `SO_RCVTIMEO`/`SO_SNDTIMEO` (Slowloris blocks single-threaded server indefinitely); non-atomic `g_stop_requested`; `SA_RESTART` + `close(g_listen_fd)` race in signal handler; `O(N^2)` BPE loop on large pieces.
  - **Fix:** Set socket send/recv timeouts; switch signal handling to `std.atomic.Value` + `sigaction` (no `SA_RESTART`) + self-pipe/`eventfd` + `poll()`; cap or optimize `encode_bpe_piece` (`O(N log N)` heap/linked-list or piece length cap).
  - **Verify:** Open an idle TCP connection and verify timeout; send `SIGTERM` while idle and verify clean shutdown without CPU spin.

---

## Phase 4 — PrefixStore Persistence & Vision Pipeline Hardening

- [x] **R27** `[High]` **`PrefixStore`: file locking, `fsync` crash-atomicity, payload checksum, and `0o600`/`0o700` permissions** — fixed in `src/tiger.zig` (added `O_DIRECTORY`, `LOCK_EX`/`LOCK_NB`, `fsync`, `flock`, `getpid`) and `src/prefix_store.zig` (exclusive non-blocking `flock` on `prefix_store.lock` with RAM-only fallback, PID-qualified `.sqkv.<pid>.tmp` + `getdents64` stale-tmp cleanup, `fsync(fd)` before `close`/`rename` + `fsync(dir_fd)` after `rename`/`unlink`, 64-bit Wyhash `payload_hash` in `FileHeader` verified on reload, `0o700` dirs / `0o600` files, and `O_DIRECTORY` check on `EEXIST`); verified via Debug+ReleaseFast unit tests (dir `0o700`, lock/slot `0o600`, `flock` contention -> RAM-only, non-dir `EEXIST` rejection, stale tmp cleanup, and 1-byte payload flip -> rejected & unlinked cleanly) and live server run.
  - **Where:** `src/prefix_store.zig:22-34,211-218,612-680,682-784,813-818`
  - **Problem:** Concurrent instances clobber shared `slot_XX.sqkv.tmp`; missing `fsync(fd)` + `fsync(dir_fd)` before/after `rename`; no payload checksum on hundreds of MB of KV copied straight to VRAM; plaintext prompt tokens written `0o644` in `0o755` dir; `ensure_dir_recursive` ignores non-dir `EEXIST`.
  - **Fix:** Acquire `flock` on a directory lockfile (and PID-qualify `.tmp`), `fsync` file + parent dir, store/verify a 64-bit Wyhash/XXH3 payload checksum in `FileHeader.reserved`, create dirs `0o700` and files `0o600`, and verify `S_ISDIR`.
  - **Verify:** Flip 1 byte in a saved `.sqkv` payload and confirm `PrefixStore` rejects it cleanly on reload.

- [x] **R28** `[High]` **`PrefixStore`: header overflow, missing reload checks (`image_count`, `flags`), and LRU epoch clamping** — fixed in `src/prefix_store.zig` (saturating env budget multiply, validate header fields before checked `compute_file_layout` arithmetic, verify `image_count`, `flag_use_mtp`, unknown flag bits, `payload_hash`, and exact file size on reload, validate `ri.tokens > 0 and ri.start + ri.tokens <= hdr.token_count`, clamp `last_used_epoch` to `[0, now]` and normalize `last_used_seq` / `access_seq` to `1..loaded_count`); verified via Debug+ReleaseFast unit tests (maxInt header overflow, OOB `StoredImage`, post-scan `flag_use_mtp`/`image_count` tampering, extreme future/negative epochs, and huge `SQUID_PREFIX_CACHE_RAM_MB`).
  - **Where:** `src/prefix_store.zig:121,125,671-680,712-759`
  - **Problem:** `expected_file_bytes` adds untrusted `u64` fields *before* `if (!valid_hdr)`; `read_slot_payload_from_disk` skips checking `hdr.image_count == slot.image_count` and `flag_use_mtp`; `StoredImage` bounds aren't validated; `access_seq` trusts disk `last_used_epoch`.
  - **Fix:** Check `valid_hdr` first with checked/saturating arithmetic, validate `image_count`, `flag_use_mtp`, and `ri.start + ri.tokens <= hdr.token_count`, and normalize `access_seq` on load.
  - **Verify:** Fuzz/unit-test `scan_disk_slots` and `read_slot_payload_from_disk` with truncated/corrupted headers.

- [x] **R29** `[High]` **`PrefixStore`: budget enforcement & victim preservation on OOM** — fixed in `src/prefix_store.zig` and `src/engine.zig` (`begin_save` checks pinned budgets and allocates both payload and token buffers via `SaveReservation` before touching any victim; `commit_save` evicts RAM/disk, re-checks budgets after eviction, writes disk atomically before replacing victim, and preserves victim intact on OOM/blocked budgets/disk-write failure; `acquire_payload` re-checks RAM budget after eviction; `scan_disk_slots` enforces `disk_budget_bytes` after load); verified via Debug+ReleaseFast unit tests (occupied-victim OOM on both payload and token allocs, pinned slot RAM->disk fallback and full-block skip, and reduced `SQUID_PREFIX_CACHE_DISK_MB=1` eviction on reload).
  - **Where:** `src/prefix_store.zig:349-365,433-440,486-500,552-610,780`
  - **Problem:** `begin_save` unlinks the victim's disk file *before* new allocations succeed; eviction loops don't re-check budget after early `break`; `scan_disk_slots` never enforces `disk_budget_bytes`.
  - **Fix:** Allocate new RAM/token buffers before dropping victim; re-check budget after eviction (falling back to disk-only / skipping save if pinned slots block eviction); enforce `disk_budget_bytes` after scan.
  - **Verify:** Unit-test budget limits with pinned slots and simulated OOM.

- [x] **R30** `[High]` **`cpu/image_decode.c`: WebP dimension verification / single-buffer decode, probe-decode parity, and DoS limits** — fixed in `cpu/image_decode.c` (`WebPGetFeatures` animation rejection + single-buffer `WebPDecoderConfig` decode with strict output dimension parity, TurboJPEG 3/2.x CMYK/YCCK + non-8-bit + 64-scan progressive limit in both probe and decode, PNG dimension parity), `src/vision.zig` (`request_pixels_max = 64 MP`), and `src/server.zig` (per-request total pixel cap in `ImageCollector`); verified via ASan+UBSan C unit tests (valid PNG/JPEG/progressive/opaque+alpha WebP + rejected animated WebP, CMYK JPEG, >64-scan progressive JPEG, oversized PNGs) and live `squid5090 serve` (`stream: true` -> HTTP `400` JSON before SSE start on all invalid cases, HTTP `200` SSE on valid PNG).
  - **Where:** `cpu/image_decode.c:13-14,55-65,73-75,95-112`
  - **Problem:** `WebPDecodeRGBA` double-allocates (up to 448 MiB peak) and doesn't verify decoded `*w/*h` against probed `pixels`; animated WebP and CMYK JPEGs pass `squid_image_probe` and fail after SSE headers are sent; no progressive JPEG scan limit; 64 MP × 64 images/request allows large RAM/CPU spikes.
  - **Fix:** Use `WebPGetFeatures` (reject `has_animation`) and `WebPDecodeRGBAInto`, reject/convert CMYK JPEGs in probe, set `TJFLAG_LIMITSCANS` (or TurboJPEG 3 `TJPARAM_SCANLIMIT`), and cap per-request total decoded pixels.
  - **Verify:** Test animated WebP, CMYK JPEG, progressive JPEG, and oversized PNG -> rejected cleanly with HTTP `400` before SSE start.

- [x] **R31** `[High]` **`src/vision.zig`: `deinit()` leak, stale slot metadata on realloc failure, dtype check, and `.?` unwraps** — fixed in `src/safetensors.zig` (parsed/stored `DType` in `TensorInfo`), `src/vision.zig` (added idempotent `Vision.deinit()`, cleared slot metadata before realloc in `take_slot`, allowed `fit == 0` -> `max_tokens = 0` cleanly, validated `info.dtype == .bf16` in `Loader.bf16`, removed all unchecked `.?` unwraps), `src/engine.zig` (`Engine.deinit()` calls `vision.deinit()`), and `src/main.zig` (hoisted `vision` lifetime above `defer engine.deinit()` and added `vision_test` cleanup + `max_tokens == 0` check); verified via Zig unit tests (`DType` parsing, `fit == 0`, pinned-alloc leak count -> 0 on `deinit()`), GPU `vision-test` (PNG/WebP/progressive JPEG + `SQUID_VISION_SCRATCH_MB=1` -> clean exit 1), and live server `SIGTERM` teardown (`rc=0`).
  - **Where:** `src/vision.zig:179-202,243-256,377,459-473,614`
  - **Problem:** No `Vision.deinit()` (~610 MiB pinned host RAM leaked); `take_slot` leaves stale metadata on failed realloc; `fit` stays `1` if scratch cannot hold 1 token; `Loader.bf16` doesn't validate dtype; unchecked `.?` at lines 377 and 614.
  - **Fix:** Add `Vision.deinit()` called from `Engine.deinit()`, clear slot metadata on realloc failure, reject `max_tokens == 0`, record/check tensor dtype in `safetensors.zig`, and remove unchecked `.?`.
  - **Verify:** Run `vision-test` and confirm clean init/teardown and error-path handling.

---

## Phase 5 — Medium / Low Correctness, Precision & Portability Fixes

- [x] **R32** `[Medium]` **`--use_fast_math` precision hazards in DSpark RoPE (64K–1M) and BasinKV Quest outward rounding** — fixed in `cuda/kernels_dspark.cu` (added IEEE double-precision `dspark_rope_cos_sin` using `pow` + `sincos` immune to `--use_fast_math`) and `cuda/kernels_basin.cu` (switched Quest scale & quantization divisions to `__fdiv_ru` / `__fdiv_rd`); verified via `--use_fast_math` GPU tests (`max_err = 2.979e-8` across `pos = 0..1M`, `0 / 262,144` Quest outward-enclosure violations).
  - **Where:** `build.zig:66`; `cuda/kernels_dspark.cu:109-111,192-194`; `cuda/kernels_basin.cu:103-119`
  - **Fix:** Use IEEE range-reduced `sincosf` / double-precision angle reduction (`fmod`/precomputed table) for DSpark RoPE, and `__fdiv_ru` / `__fdiv_rd` for BasinKV Quest outward bounds.

- [x] **R33** `[Medium]` **Q4/FP8 KV scale floor underflow & `WHT_Q4` missing inverse in inline fallback** — fixed in `cuda/kernels_common.cuh` (raised FP16 scale floor in `store_kv_head_128` to smallest normal `0x1p-14f` and quantized with `__half2float(h_sc)`) and `cuda/kernels_inkling.cu` (templated `relative_attention_gated_inline_kernel` on `WHT_INV`, fixed `KV_TOTAL_SPLITS`, added 256-thread-barrier-safe inverse WHT-128, and wired `WHT_INV` in `dispatch_relative_attention_fmt`); verified via GPU tests (`fp8_sc = q4_sc = 0.00006104` on `1e-9` inputs, `max_diff(split vs inline WHT_Q4) = 7.037e-5`).
  - **Where:** `cuda/kernels_common.cuh:467-480`; `cuda/kernels_inkling.cu:1202,3278`
  - **Fix:** Raise FP16 scale floor to `>= 6.1e-5f` (or `1e-4f` / smallest normal `2^-14`) and quantize using the rounded `__half2float(h_sc)`; support `wht128_inv` (or forbid `split_buf == nullptr`) for `WHT_Q4`.

- [x] **R34** `[Medium]` **Unchecked CUDA API/kernel errors & `cudaStreamCaptureModeGlobal` in `cuda_abi.cu` / `kernels_vision.cu`** — fixed in `cuda/cuda_abi.cu` (guarded `bytes == 0`/overflow in `squid_cuda_malloc_host_thp` / `free_host_thp`, switched `squid_cuda_graph_begin` to `cudaStreamCaptureModeThreadLocal`, added `CUDA_CHECK(cudaGetLastError())` on all packing launches, checked all 3 `cudaMemcpyAsync` calls in `squid_adaptive_graph_create`), `cuda/kernels_vision.cu` (propagated `cublasGemmEx` and CUDA API errors + event-creation cleanup on failure), and `cuda/kernels_prefill.cu` (checked `cudaFuncSetAttribute` via `CUDA_CHECK`); verified via GPU THP-0 + graph/inference tests.
  - **Where:** `cuda/cuda_abi.cu:420-451,515-527,543-584,937-939`; `cuda/kernels_vision.cu:315,354-358`; `cuda/kernels_prefill.cu:870-872,904`
  - **Fix:** Check `cudaMemcpyAsync` and `cudaGetLastError()` on packing launches; guard `bytes == 0` in `squid_cuda_malloc_host_thp`; use `cudaStreamCaptureModeThreadLocal` in `squid_cuda_graph_begin`; propagate `cublasGemmEx` / `cudaEventCreateWithFlags` errors in `kernels_vision.cu`.

- [x] **R35** `[Medium]` **CUDA arch portability (`sm_120` vs `sm_120a`, CUDA 13.1 `L2::cache_hint`, `sm_89` PDL)** — fixed in `build.zig` (pass `-DSQUID_CUDA_SM=<num>`), `cuda/kernels_common.cuh` (guarded `cvt.rn.f16x2.e2m1x2` behind `SQUID_HAS_HW_E2M1_CVT` requiring `__CUDA_ARCH_SPECIFIC__`/`__CUDA_ARCH_FAMILY_SPECIFIC__`/`__CUDA_ARCH_FEAT_SM*`, and gated `launch_pdl` PDL attributes on `SQUID_CUDA_SM >= 90` + runtime `cc_major >= 9`), and `cuda/kernels_cpumoe.cu` (guarded `L2::cache_hint` / `createpolicy` on `< sm_80` and CUDA 13.1); verified compiling `kernels_gemv.cu` & `kernels_cpumoe.cu` cleanly for `sm_120`, `sm_120a` (`7,432` hw `cvt.rn.f16x2.e2m1x2` emitted), and running full `sm_89` build on RTX 4060 Laptop.
  - **Where:** `cuda/kernels_common.cuh:16,42-54,123,148,174`; `cuda/kernels_cpumoe.cu:358,368`
  - **Fix:** Guard `cvt.rn.f16x2.e2m1x2` properly for arch-accelerated targets (`__CUDA_ARCH_FEAT_SM100_ALL` / `SM120_ALL` or explicit macro), align `kernels_cpumoe.cu` with the CUDA 13.1 `L2::cache_hint` policy, and skip `cudaLaunchKernelEx` PDL attributes when compiling for `< sm_90`.

- [x] **R36** `[Medium]` **`cpu_moe.c` secondary fixes: idle keepalive traffic, E4M3 sign bit, `aligned_alloc`, thread leaks, lost wakeups, false sharing** — fixed in `cpu/cpu_moe.c` (masked E4M3 scale bytes `& 0x7f` in all 4 integer dots, gated `keepalive_step` on `hot_until` + `isfinite` rate + free on re-init, rounded `aligned_alloc(64, ...)` size up + null-checked in `cpu_moe_reference`, stopped/cleaned up on re-init & `pthread_create` failure, two-stage coordinator-then-workers shutdown with `stop` re-check before `futex_wait_u32` and `job_gen` bump, cache-line padded control atomics in `g`, subtracted `g.phase_t0` in `run_phase` stats); verified under ASan+UBSan (`rel=1.66e-5`/`1.20e-7` on sign-bit scales, `ka_total=0` idle, `stop_ms=3.83`, 64 B atomic alignment, 0 leaks/UB).
  - **Where:** `cpu/cpu_moe.c:326,376,416,456,829-836,885-913,1019-1030,1052-1056,1206-1221,1325-1396,1497-1510`
  - **Fix:** Gate `keepalive_step` on `now_ns() < hot_until` and finite rate; mask E4M3 scale `& 0x7f` in `i16`/`i16x2` dots; round `aligned_alloc` size up to 64 B + null check; clean up threads/buffer on `pthread_create` failure or re-init; re-check `g.stop` before `futex_wait_u32` and bump `job_gen` on stop; cache-line pad control atomics in `g`; subtract `g.phase_t0` in stats.

- [x] **R37** `[Medium]` **`SQUID_CPU_MOE=1` env parsing mismatch & bypass without decode cache** — fixed in `src/tiger.zig` (added `env_flag_enabled`), `src/weights.zig` + `src/engine.zig` (unified `SQUID_CPU_MOE` parsing and enabled `dbank_use` on `spec_cpu` paths whenever `cpu_moe_layers != 0` even without a decode bank/cache); verified via Debug+ReleaseFast unit tests and live GPU `SQUID_CPU_MOE=true SQUID_DECODE_CACHE=0 --mtp 3` run.
  - **Where:** `src/weights.zig:1217` vs `src/engine.zig:2121-2122,3430-3438,3525,5286-5288`
  - **Fix:** Unify `SQUID_CPU_MOE` truthiness parsing and allow `spec_cpu` to run when `cpu_moe_active` is true even without a decode bank/cache (or clearly document/enforce the requirement).

- [x] **R38** `[Medium]` **Shielded side-request `prepare_images` failure wipes active main session** — fixed in `src/engine.zig` (tracked `side_wrote_kv` before prefill, preserved `prefix_cache` metadata when `prepare_images` fails under `shield_tokens > 0`, and let `defer` cleanly restore the shield); verified via live server test (1,778-tok main session -> corrupt-IDAT PNG side request fails `prepare_images` -> next main turn gets `cached=1778`).
  - **Where:** `src/engine.zig:3199-3202,3281-3293,3305-3316`
  - **Fix:** Do not zero `prefix_cache.session_len` when `prepare_images` fails before any side-request tokens are written to KV (preserve main session & let defer skip/restore cleanly).

- [x] **R39** `[Medium]` **`weights.zig` `d_fold_bf16` peak VRAM reservation & `safetensors.zig` `EINTR` retry** — fixed in `src/weights.zig` (included `fold_stage_bytes` alongside `stage_bytes` in `peak_load_scratch_bytes` passed to `plan_host_expert_banks`) and `src/safetensors.zig` (retried `pread` on `EINTR` in `read_chunk`); verified via `zig build` and live MTP load.
  - **Where:** `src/weights.zig:235,887-891`; `src/safetensors.zig:101-117`
  - **Fix:** Account for `d_fold_bf16` concurrent with `d_stage` in VRAM budget planning; retry `pread` on `EINTR` in `safetensors.zig:read_chunk`.

- [x] **R40** `[Medium]` **Server streaming & JSON parser edge cases** — fixed in `src/server.zig` (UTF-8-aligned SSE stop-hold slicing, `echo` + `stop` + chunked streaming in `/v1/completions`, `500 Internal Server Error`, `skip_json_value` fallback on oversized strings) and `src/tokenizer.zig` (`parse_json_string` restores `pos` on overflow/error, `Tokenizer.load` OOB/EOF/range guards + `defer` cleanup on failure, RFC-3629 continuation/overlong/surrogate validation in `next_utf8`); verified via Debug+ReleaseFast unit tests and live server streaming `echo`+`stop`, emoji UTF-8 + stop, and oversized `model`/`stop` recovery.
  - **Where:** `src/server.zig:204-313,584,882-890,1001,1134-1177,1724-1730,1762-1776`; `src/tokenizer.zig:143-146,185,211,308,318,752-775,953-1053`
  - **Fix:** Align SSE stop-hold slicing to `valid_utf8_prefix_len`; support `stop` and `echo` in streaming `/v1/completions`; fix `500` status phrase (`"Internal Server Error"`); restore/consume `pos` when `parse_json_string` overflows `out_buf`; fix `Tokenizer.load` OOB guards, leaks on error, and `next_utf8` continuation validation.

- [x] **R41** `[Low]` **Minor leaks & diagnostics (`engine.zig`, `main.zig`, `tiger.zig`, `kernels_gemv.cu`, `kernels_basin.cu`)** — fixed in `src/engine.zig` (freed `score_*` slices in `deinit()`, translated device->host pointers in `dcache_tail_verify`, logged `self.kv_format.name()`), `src/tiger.zig` (used `std.Io.Writer.fixed` in `print_stdout`/`print_stderr`), `cuda/kernels_gemv.cu` (added `pos_offset` in `lm_head_stage2_argmax_kernel` for `B > 8` loop), `cuda/kernels_basin.cu` (bounded slot/protection loops against `BASIN_SINK_BLKS + s_cnt`), `cuda/kernels_prefill.cu` (clamped negative `SQUID_PREFILL_STAGE_MB`/`MIN_B`/`TM32_MAX`), and `src/main.zig` (`vision_test()` cleanup); verified via unit tests and live GPU `--kv-basin --kv bf16` (`kv=q4` logged) + `SQUID_DECODE_CACHE_TAIL_CHECK=1`.
  - **Where:** `src/engine.zig:981,2018-2022,2055-2059`; `src/main.zig:454-488`; `src/tiger.zig:343-351`; `cuda/kernels_gemv.cu:2347-2353`; `cuda/kernels_basin.cu:337,454`; `cuda/kernels_prefill.cu:1618`
  - **Fix:** Free `score_*` buffers in `Engine.deinit()`; translate device->host pointers in `dcache_tail_verify`; log `self.kv_format.name()`; clean up `vision_test()`; avoid printing uninitialized `stack_buffer` tail in `tiger.print_std*`; clamp negative `SQUID_PREFILL_STAGE_MB`; pass per-token pos offset in `launch_lm_head_argmax` `default` branch; bound `s_prot` against `BASIN_SINK_BLKS + s_cnt`.

- [x] **R42** `[Low]` **PrefixStore disk flag sync (`flag_system_prefix`) & `vision.zig` base64/TurboJPEG polish** — fixed in `src/prefix_store.zig` (synced `flag_system_prefix` + `fsync` to on-disk `FileHeader` on RAM promotion in `has_exact`), `src/vision.zig` (rejected misplaced/excess `=` padding & stray tails and decoded `\u00XX` JSON escapes in `base64_decode`), and `cpu/image_decode.c` (switched TurboJPEG 3/2.x macro guards to `TURBOJPEG_VERSION_NUMBER`/`TJ_NUMERR` and distinguished `TJERR_WARNING` from `TJERR_FATAL`); verified via Debug+ReleaseFast unit tests (`PrefixStore` reload preserves `is_system_prefix`, `base64_decode` edge cases) and ASan+UBSan `image_decode` test (truncated-EOI `TJERR_WARNING` decodes cleanly, fatal corrupt JPEG returns `NULL`).
  - **Where:** `src/prefix_store.zig:288`; `src/vision.zig:116-167`; `cpu/image_decode.c:99`
  - **Fix:** Persist `flag_system_prefix` promotion when promoted in RAM; reject misplaced `=` padding / handle JSON `\u002f`/`\u002b` in base64 decoder; distinguish `TJERR_WARNING` from `TJERR_FATAL` in TurboJPEG decode.

---

## Phase 6 — Automated Tests, Refactoring & Doc Sync

- [x] **R43** `[Engineering]` **Add `zig build test` unit test suite** — added GPU-free `test` step in `build.zig` (links only libc + `cpu/image_decode.c`, no `nvcc`/CUDA) and 21 unit tests in `src/unit_tests.zig` covering `ByteWriter` bounds/rollback, `skip_json_value`/`parse_json_string`, `parse_stop_field`/`StopList`, `parse_http_headers`/`verify_bearer_auth`/JSON numeric params/`valid_utf8_prefix_len`, `next_utf8`/`format_thinking_effort_text`/BPE heap+errors+chat template injection defense, `PrefixStore` layout overflow/disk round-trip/flag sync/checksum corruption/`flock`/budget eviction, `vision.base64_decode`/`vision.probe`/`safetensors.parse_dtype`, and BasinKV/DecodeCache/PrefixCache/speculative/DraftRing boundary math; verified via `zig build test` (21/21 pass in 13 ms Debug, 5 ms ReleaseFast).
  - **Where:** `build.zig`, `src/`
  - **Scope:** Fast, GPU-free unit tests covering `skip_json_value`, `parse_stop_field`, HTTP header/`Content-Length`/auth parsing, `ByteWriter` bounds, `tokenizer` edge cases (UTF-8, long pieces, special tokens), `PrefixStore` round-trip/corruption/budget eviction, and BasinKV/speculative boundary math.

- [x] **R44** `[Engineering]` **Modularize monolithic `src/engine.zig` (5,763 LOC)** — extracted `src/basin_kv.zig` (431 LOC), `src/prefix_cache.zig` (608 LOC), and `src/decode_cache.zig` (1,154 LOC) with explicit cross-feature invariant helpers (`partial_tail_copy`, `lookahead_elig_end`, `encode_slot`/`decode_slot`, `tail_usable_count`, `merge_contiguous_regions`, `should_admit_swap`, `select_persist_checkpoint`, `filter_snapshot_images`, `speculative_batch_fits`, `dspark_global_kv_spec_for`), shrinking `src/engine.zig` from 5,972 LOC to 4,084 LOC; verified via `zig build test` (Debug+ReleaseFast), `zig build -Doptimize=ReleaseFast -Dcuda-arch=89 -Dcuda-path=/opt/cuda`, and live GPU `generate --kv-basin --mtp 7` with CPU MoE + decode cache (`74.99 tok/s`, clean teardown).
  - **Where:** `src/engine.zig`
  - **Scope:** Split cohesive subsystems into dedicated modules (`src/decode_cache.zig`, `src/basin_kv.zig`, `src/prefix_cache.zig`) so cross-feature invariants (tail ring vs cold host, decode cache vs prefill stage, side shield vs snapshots) are explicit and testable.

- [x] **R45** `[Docs]` **Reconcile uncommitted doc mismatch for Inkblot routing prior path** — added `tools/decode-cache/inkblot-2-mini-routing-prior.bin`, documented both Inkblot and Inkling priors in `tools/decode-cache/README.md` and `README.md`, and aligned `README.md` and `USAGE_AND_RECOMMENDATIONS.txt` to `SQUID_DECODE_CACHE=tools/decode-cache/inkblot-2-mini-routing-prior.bin`; verified loading the repo-relative prior in live GPU run (`prior covers 64.8% of their routing`).
  - **Where:** `README.md:111` vs `USAGE_AND_RECOMMENDATIONS.txt:36`
  - **Problem:** `USAGE_AND_RECOMMENDATIONS.txt` points `SQUID_DECODE_CACHE` at `~/Work/models/inkblot-2-mini-routing-prior.bin` while `README.md` still points the Inkblot daily driver at `tools/decode-cache/inkling-2-mini-routing-prior.bin`.

- [x] **R46** `[Docs]` **Update or clearly label `deploy/squid5090.service` (still RTX 5090 defaults)** — labeled `deploy/squid5090.service` explicitly as the upstream RTX 5090 (32 GB VRAM) unit pointing 8 GB users to `deploy/squid5090-8gb.service`, and created `deploy/squid5090-8gb.service` with the 8 GB daily-driver defaults (128K BasinKV + WHT-INT4 local SWA + AVX-512 CPU MoE + Inkblot routing prior + `--embed-host --mtp 7`).
  - **Where:** `deploy/squid5090.service`
  - **Problem:** Still configures `--ctx 524288 --kv q4 --ablation ...` from upstream RTX 5090 rather than 8 GB laptop defaults (or add a note / `deploy/squid5090-8gb.service`).
