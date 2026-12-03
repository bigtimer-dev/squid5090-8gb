# squid5090-8gb

**A single-binary, zero-Python Zig + CUDA inference engine and OpenAI-compatible API server for [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) / [`Ex0bit/Inkblot-2-mini`](https://huggingface.co/Ex0bit/Inkblot-2-mini) up to 256K context on an 8 GB laptop GPU.** Forked from [`tensorfish/squid5090`](https://github.com/tensorfish/squid5090) (based on `3ee093c`), built and benchmarked on an MSI Thin A15 AI B8VF (Ryzen 9 8945HS, RTX 4060 Laptop GPU `sm_89` 8 GB VRAM, 32 GB DDR5).

> Quick presets & tuning reference: see **[`USAGE_AND_RECOMMENDATIONS.txt`](USAGE_AND_RECOMMENDATIONS.txt)**.

![squid5090-8gb RTX 4060 Laptop Optimization & Refinement Benchmarks](assets/benchmark-4060-8gb.png)

## Target laptop specs

This fork and its default tuning target this exact laptop hardware (any similar x86-64 AVX-512 + 8 GB NVIDIA GPU laptop works with the same setup):

| Component | Spec | Why it matters for this engine |
|---|---|---|
| **Laptop** | MSI Thin A15 AI B8VF | Thermal/power envelope of a thin-and-light laptop |
| **GPU** | NVIDIA GeForce RTX 4060 Laptop GPU (`sm_89`, 24 SMs, 8,188 MiB GDDR6 VRAM) | Holds **20/48** expert banks (Loop Layers 6–15) + 96–110 Bank-B slots with `--kv-basin` (or **18/48** banks at dense `128K q4`/`wht_q4`) |
| **PCIe link** | PCIe 4.0 x8 (16.0 GT/s, ~13.3 GB/s DMA) | Streams host-RAM experts during prefill staging and vision encoder runs |
| **CPU** | AMD Ryzen 9 8945HS (8 cores / 16 threads, AVX-512 F/BW/DQ/VBMI/VNNI, FCLK 1960 MHz) | Computes the 15 host-RAM MoE layers during decode (`int16-vnni`, 8 pinned threads, ~62.7 GB/s peak DRAM read) |
| **System RAM** | 32 GB DDR5 (~30 GiB usable) | Engine pins ~10–11 GiB at `128K` (host expert banks `8.01 GiB` + embed `0.86 GiB` + `markov_w1` `98 MiB` + demoted copies `1.28 GiB` + prefix cache `1.04 GiB`) |
| **OS & Toolchain** | Omarchy (Arch Linux, kernel 7.2), NVIDIA driver `615.78.08`, CUDA `13.4` (`/opt/cuda`), `g++` (GCC 16), Zig `0.17.1` | Built with `-Dcuda-arch=89 -Dcuda-path=/opt/cuda` and system `libpng` / `libjpeg-turbo` / `libwebp` |

## What this fork changes

- **BasinKV bounded-VRAM sparse bulk KV (`--kv-basin` / `SQUID_BASIN_KV=1`) — 20/48 expert banks in VRAM, 91.3 tok/s @ 62K, and 256K context on 8 GB VRAM.** Inspired by [`zellige-ai/basinkv`](https://github.com/zellige-ai/basinkv), [`cuda/kernels_basin.cu`](cuda/kernels_basin.cu) keeps all 8 global visits' cold Q4 KV in mapped pinned host RAM (`1.06 GiB` at 128K, `2.13 GiB` at 256K) and maintains a bounded `W=2048`-token HND Q4 hot slab + 1,536-token VRAM tail ring per global visit (`~152 MiB` GPU at 128K, `~286 MiB` at 256K), driven by Quest INT8 (`alpha=0.25`) block boxes, 1-hop `b+1` successor co-fetch, LRU eviction, async UVA gather on a dedicated `basin_stream` inside CUDA graphs, tiled exact prefill (0 extra VRAM), and full `PrefixCache`/`PrefixStore` save/restore. This moves **Loop Layer 15 into VRAM (`20/48` banks, `36/96` host bank-visits/token)** plus room for **96–110 persistent Bank-B decode-cache slots**, boosting 62K decode from `81.9` to **91.3 tok/s (+11.5%)** with **128/128 bit-identical greedy tokens**, **`+0.00017 ± 0.00027` NLL** (`999/1000` argmax match vs dense `q4` at 62K), and **PASS** on needle retrieval at **64K (50%), 120K (50%), and 200K (50%, 198,292 tok, 64.8 tok/s decode)**.
- **Orthogonal `WHT-INT4` KV quantization (`--kv wht_q4` and `SQUID_LOCAL_KV=wht_q4`).** Applies a randomized 128-point Walsh-Hadamard transform to `Q`/`K`/`V` on prep/store and `R^T` in the merge/prefill epilogue — zero changes and **0.00% overhead** in the inner Tensor Core attention loops. Cuts global Q4 teacher-forced NLL drift in half vs `bf16` (`+0.00419` vs `+0.00844` for plain `q4`, `p99 0.619` vs `0.712`), and on the 40 sliding-window visits cuts NLL drift 6× vs plain local `q4` (`+0.00501` vs `+0.03021`), **beating 8-bit `fp8` (`+0.00676`)** while freeing **`~147 MiB` VRAM**.
- **DSpark `DraftRing` global KV (`SQUID_DSPARK_RING=16384`, default on).** Replaces DSpark Layer 1's full-context global KV buffer with a static 64-token sink + 16,384-token rolling ring + 8-token guard (`PrefixCache`-checkpointed), freeing **118.9 MiB VRAM** at 128K (**254.9 MiB** at 256K) and cutting 62K pass latency by ~8% while unlocking the full 128 MiB prefill stage.
- **128K context (`--ctx 131072 --kv q4`) with Loop Layer 14 back in VRAM (`18/48` banks), per-chunk KV-tail lending, and faster decode + prefill.** Pinning DSpark's `markov_w1` (98 MiB) in zero-copy host RAM, aliasing disjoint prefill & runtime scratch buffers (`~297 MiB` reclaimed, bit-identical), indexing pruned draft vocabularies (`draft_vocab_104k.bin`, 100% pure-ASCII coverage, built by [`tools/draft-vocab/build_draft_vocab.py`](tools/draft-vocab/build_draft_vocab.py)) directly into `unembed` (0 extra VRAM, ~2× faster draft head), fusing rank-1 uncensor projection into `cpu_moe_wait_add_multi`, compacting CPU MoE multi-token activation buffers (`737 KB -> 221 KB` in L2 + register-clean `M >= 5` dots), packing `p_wgemm` e2m1 decode, fixing whole-layer VRAM placement and borrow-only prefill staging, and lending KV-tail VRAM progressively **per prefill chunk** (guarding/zeroing only up to each chunk's end so chunks 0..N-1 of 64K–125K prompts borrow up to 957 MiB of idle KV tails) push `128K q4 --mtp 7` to **~70.5 tok/s** short (vs ~66 at `64K fp8`), **96.9 tok/s** at 12.6K (vs ~92.6), **81.5 tok/s** / **71.1 s** prefill at 63.6K (vs 74.8 tok/s / 81.8 s), **151.5 s** prefill at 120K (down from 164.3 s, -7.8%), **160.9 s** prefill at 125K (down from ~182 s, -11.3%), and **81.9 tok/s** / **70.1 s** prefill on 42 replayed OpenCode requests (vs 77.2 tok/s / 75.1 s; **82.7 tok/s** with `Inkblot-2-Mini`). Teacher-forced NLL of `q4` global KV matches `bf16`/`fp8` within noise (`0.7000` vs `0.6986` `bf16` and `0.6961` `fp8` over 1,024 natural-text tokens after 3.3K prompt; `1000/1000` argmax agreement at 62K), and needle retrieval passes at 64K (50%), 120K (50%), and 125K (10%).
- **16K-token PrefixCache side-request KV shield.** Raised from upstream's 4K to **16,384 tokens** (`1,064.3 MiB` host RAM, `0.0 MiB` extra VRAM) with speculative `side_need` padding so short side requests from coding agents (Hermes, OpenCode, pi — title generation, summaries, compaction, helper calls) run without evicting the active long-context conversation's KV cache.
- **Multi-slot RAM + disk `PrefixStore` (`src/prefix_store.zig`).** Enabled by default in `serve` mode (`0.0 MiB` extra VRAM, up to 32 LRU slots, default `4 GiB` RAM / `16 GiB` disk under `~/.cache/squid5090/prefix-cache/<fingerprint>/`). Persists shared system prompts + tool schemas on first prefill, snapshots outgoing sessions (`prefill_end`, safe when clients strip history thinking) before thread switches, large prefills (`>= 1024` new tokens), and clean `SIGTERM`/`SIGINT` shutdown, and isolates checkpoints/KV formats/adapters by content fingerprint. Switching between ~4.7K-token threads restores in **~37–52 ms** from RAM or **~60 ms** from NVMe after a server restart (vs ~6.25 s cold prefill).
- **Generation is ~4× faster when the CPU computes the experts that live in RAM** (opt-in, see [Fast generation](#fast-generation-cpu--gpu-experts)): 54–55 tok/s instead of 12.5 on a short prompt without drafting, and **~70.5–97 tok/s** with `--mtp 7` at `128K q4`. While one sequence generates, the CPU computes the routed experts held in host RAM straight from RAM and the GPU computes the rest. Up to 625 (at `128K q4`) or ~690 (at `64K fp8`) of the most-used host experts are also copied into VRAM that sits idle during generation: the prefill buffers, the unused end of the KV cache, and the slots of the 300 least-used VRAM-layer experts, which the CPU computes instead.
- **Speculative drafting works with CPU + GPU experts** (`--mtp 7`, see [Drafting](#drafting-on-the-cpu--gpu-path)): ~70.5 tok/s short and ~82 tok/s over replayed OpenCode requests at `128K q4` (~67 and 74 tok/s at the earlier `64K fp8` baseline). The built-in DSpark drafter proposes 7 tokens and one target pass checks 1, 3 or 7 of them, depending on the drafter's confidence. In that pass the CPU computes the RAM experts of all the tokens in one request, and the GPU reads each cached expert once for all of them. Prompts take ~10% longer with the drafter on.
- **Prompts of up to ~80 tokens are read 1.7–2.9× faster with CPU + GPU experts** (see [Reading prompts](#reading-prompts-on-the-cpu--gpu-path)): the last ≤ 160 tokens of a prompt go through the generation path instead of a batched chunk that streams the host experts over PCIe. A 41-token prompt takes 0.50 s instead of 1.22 s. Prefill chunks also use 128-token tiles at every size when experts live in host RAM, which reads them fewer times: a 500-token prompt takes 2.2 s instead of 3.3, and 2.0 s instead of 2.9 with GPU experts. Replayed OpenCode requests spend 18% less time reading prompts.
- **Prompts longer than 160 tokens are read 1.3–1.8× faster when experts live in host RAM** (see [Reading prompts](#reading-prompts-on-the-cpu--gpu-path)). Prefill now copies the host experts into VRAM with the copy engine, a group at a time, and multiplies them there. Before, each 128-token tile read its experts over PCIe again. With CPU + GPU experts and `--mtp 7`, a 32K-token prompt takes 37.7 s instead of 66.9 s, and a 500-token prompt 1.44 s instead of 2.17 s. With GPU experts, a 12.6K-token prompt takes 15.3 s instead of 24.5 s. The output is bit-identical. Replayed OpenCode requests spend 35% less time reading prompts.
- **Prompts longer than 160 tokens are read another 9–14% faster with CPU + GPU experts** (see [Reading prompts](#reading-prompts-on-the-cpu--gpu-path)). While a prompt is read, the expert stage also borrows the decode cache's KV-tail slots per chunk, up to 957 MiB, so the copy engine can fetch the next host layers' experts during attention and the VRAM layers. With `--mtp 7`, a 12.6K-token prompt takes 12.7–13.0 s instead of 15.1 s, a 32K-token prompt 33.0 s instead of 37.5 s, and a 63.6K-token prompt 71.1 s instead of 81.8 s. The output is bit-identical. Replayed OpenCode requests spend 11% less time reading prompts.
- **Image input.** Chat requests can carry images in user and tool messages: OpenAI-style `image_url` parts with base64 `data:` URLs, in PNG, JPEG or WebP. Inkling-2-Mini's vision encoder runs on the GPU inside the prefill buffers. Its 609 MiB of weights stay in pinned host RAM and stream over PCIe one layer at a time, so it takes no extra VRAM and keeps the full 128K context. See [Images](#images).
- **Experts that don't fit in VRAM are read from host RAM.** Upstream keeps every weight in VRAM (15.6 GiB at 8K context). Here, the expert banks beyond the VRAM budget go into one mapped, pinned host buffer that the GPU reads zero-copy over PCIe. VRAM goes to the looped core layers first, because layers 6–17 run three times per token. If everything fits, nothing moves.
- **`--uncensor PATH` applies the [AtomicChat uncensored LoRA](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) exactly.** That rank-1 LoRA is a projection removal, `y -= b·(b·y)`, on the attention output and on every expert's down projection, plus an edit to the embedding table. A new kernel applies the projection before the short conv. Upstream's `--ablation` hook runs after the conv, so it can't reproduce the LoRA. [`tools/uncensor-lora/`](tools/uncensor-lora/) checks the equivalence on the real weights and bakes the embedding edit into a reflinked copy of the checkpoint.
- **Loads in 16–18 s instead of ~2.5–3 min.** Layers 20–23 ship as MXFP8 and are converted to NVFP4 at load. For banks bound for host RAM, the conversion now runs in VRAM staging and the result is copied to the host by DMA; storing straight into mapped host memory ran at ~12 MB/s. Large safetensors files are read with `O_DIRECT` through a pinned bounce buffer.
- **Less fixed VRAM.** The DSpark drafter loads only when `--mtp` > 0, and `SQUID_PREFILL_CHUNK` caps the prefill batch. `[mem]` log lines report free VRAM after init and after a run.

## Install, build, and run (8 GB laptop setup)

### 1. Prerequisites

- **NVIDIA driver** `580+` + **CUDA Toolkit `13.0+`** (`nvcc`, `libcudart`, `libcublas`)
- **Host C++ compiler** (`g++`), `git`, `curl`, and **Zig `0.17.1+`**
- **Image decoding libraries** (linked at build time for vision requests): `libpng`, `libjpeg-turbo` (2.x or 3.x), `libwebp`
- **Optional (for downloading weights & building helper files):** `python3` and `uv`

```bash
# Arch Linux / Omarchy (this laptop — CUDA installs to /opt/cuda)
sudo pacman -S --needed cuda libpng libjpeg-turbo libwebp gcc git curl
mise install zig@0.17.1        # or install Zig 0.17.1+ via your preferred method

# Debian / Ubuntu (CUDA usually installs to /usr/local/cuda)
sudo apt-get update && sudo apt-get install -y build-essential git curl libpng-dev libturbojpeg0-dev libwebp-dev
```

### 2. Clone and build

> Pass `-Dcuda-arch=89` for RTX 40xx (Ada Lovelace) and `-Dcuda-path=/opt/cuda` on Arch/Omarchy (omit `-Dcuda-path` if CUDA is in `/usr/local/cuda`).

```bash
git clone https://github.com/bigtimer-dev/squid5090-8gb.git
cd squid5090-8gb

# Build with mise-managed Zig (Arch/Omarchy)
mise exec zig@0.17.1 -- zig build -Doptimize=ReleaseFast -Dcuda-arch=89 -Dcuda-path=/opt/cuda

# Or if zig 0.17.1+ is already on PATH:
# zig build -Doptimize=ReleaseFast -Dcuda-arch=89 -Dcuda-path=/opt/cuda
```

This produces a single binary at `zig-out/bin/squid5090` (~30 s clean build).

### 3. Download weights and prepare optional model files

1. **Base checkpoint** (`thinkingmachines/Inkling-2-Mini`, ~20.2 GB):
   ```bash
   mkdir -p ~/Work/models
   uvx --from huggingface-hub hf download thinkingmachines/Inkling-2-Mini \
     --local-dir ~/Work/models/inkling-2-mini-official
   ```
2. **Optional — Uncensored checkpoint** (reflinked copy, only ~0.9 GB extra on btrfs/xfs):
   Download `Inkling-2-Mini-Uncensored-LoRA.gguf` from [`AtomicChat/Inkling-2-Mini-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) and follow the header in [`tools/uncensor-lora/make_uncensored.py`](tools/uncensor-lora/make_uncensored.py):
   ```bash
   SRC=~/Work/models/inkling-2-mini-official
   DST=~/Work/models/inkling-2-mini-uncensored-squid
   mkdir -p "$DST" && cp --reflink=always "$SRC/model-00001-of-00001.safetensors" "$DST/"
   for f in "$SRC"/*; do [ -e "$DST/$(basename "$f")" ] || ln -s "$f" "$DST/"; done
   uv run --no-project --with numpy --with gguf python -I \
     tools/uncensor-lora/make_uncensored.py "$SRC" "$DST" /path/to/Inkling-2-Mini-Uncensored-LoRA.gguf
   ```
   *(Drop-in variant: [`Ex0bit/Inkblot-2-mini`](https://huggingface.co/Ex0bit/Inkblot-2-mini) applies 327 BF16/FP32 loop-control/attention/router edits to the same checkpoint layout and can be prepared the same way — A/B tested on this laptop at 6/7 vs 4/7 on `kv_problem_bench`, 45% fewer thinking tokens on math/coding, and `82.7 tok/s` vs `81.5 tok/s` on the 42-request OpenCode replay.)*
3. **Pruned 104K draft vocabulary** (recommended for `--mtp 7`, 0 extra VRAM, ~2× faster draft head, 100% pure-ASCII + bytes + special tokens):
   ```bash
   python3 tools/draft-vocab/build_draft_vocab.py \
     ~/Work/models/inkling-2-mini-uncensored-squid/tokenizer.json \
     ~/Work/models/inkling-2-mini-uncensored-squid/draft_vocab_104k.bin
   ```
   `squid5090` auto-loads `draft_vocab_104k.bin` from the model directory when present (`SQUID_DRAFT_VOCAB=full` disables pruning).
4. **Routing prior:** ready to use at [`tools/decode-cache/inkblot-2-mini-routing-prior.bin`](tools/decode-cache/inkblot-2-mini-routing-prior.bin) for `Ex0bit/Inkblot-2-mini` or [`tools/decode-cache/inkling-2-mini-routing-prior.bin`](tools/decode-cache/inkling-2-mini-routing-prior.bin) for base `Inkling-2-Mini` (or build your own with `SQUID_ROUTE_TRACE` and `tools/decode-cache/route_prior.py`).

### 4. Run the server

**Recommended daily driver (`Ex0bit/Inkblot-2-mini`, 128K BasinKV + WHT-INT4 local SWA, 20/48 VRAM banks + 96 Bank-B slots, ~91 tok/s @ 62K):**

```bash
export SQUID_CPU_MOE=1 SQUID_CPU_MOE_GPU_SLOTS=1 SQUID_CPU_MOE_DOWN=kouter SQUID_CPU_MOE_L2PF=2 \
       SQUID_CPU_MOE_KEEPALIVE=20 SQUID_MOE_UP_PERSIST=1 SQUID_MOE_DOWN_PERSIST=1 SQUID_CTRL_SPLIT=1 \
       SQUID_DECODE_CACHE=tools/decode-cache/inkblot-2-mini-routing-prior.bin SQUID_DECODE_CACHE_LAYERS=host \
       SQUID_DECODE_CACHE_PCIE=2 SQUID_DECODE_CACHE_ADAPT=16,16,0.9,4,reset SQUID_DECODE_CACHE_TAIL=256 \
       SQUID_DECODE_CACHE_DEMOTE=300 SQUID_DECODE_CACHE_LAZY=1 \
       SQUID_LOCAL_KV=wht_q4 SQUID_DECODE_CACHE_N2=96

./zig-out/bin/squid5090 serve ~/Work/models/inkblot-2-mini-uncensored-squid \
  --uncensor ~/Work/models/inkblot-2-mini-uncensored-squid/uncensor.safetensors \
  --mode nvfp4 --embed-host --mtp 7 --ctx 131072 --kv-basin --host 127.0.0.1 --port 8080
```

*(For **256K context**, pass `--ctx 262144` with `SQUID_DECODE_CACHE_N2=80`. For **strictly dense global KV** with fastest cold prefill and 2× lower Q4 NLL drift, replace `--kv-basin` with `--kv wht_q4` and omit `SQUID_DECODE_CACHE_N2`. Omit `--uncensor ...` for the official checkpoint. For the simpler GPU-only fallback without AVX-512 CPU MoE, drop the `export` lines and use `--mtp 0`. See [`USAGE_AND_RECOMMENDATIONS.txt`](USAGE_AND_RECOMMENDATIONS.txt) for all presets.)*

The load log confirms the memory split (~16–17 s load, ~10–11 GiB pinned RAM, ~96 MiB free VRAM after init):

```text
[dspark] markov_w1 pinned in zero-copy host RAM (saved 98 MiB VRAM)
[dspark] Draft vocab size=104448 (pruned)
[weights] Experts: 18/48 banks in VRAM, 30 in pinned host RAM (8.01 GiB, zero-copy) | host bank-visits/token=42/96 | Uncensor=on
[engine] Initialized max_ctx=131072 | kv=q4 | runtime VRAM=1.86 GiB (1 arena, 381 slices) | graphs=on
[dcache] B = 1 decode: 625 experts of layers mask 0xff803f cached, 101 in the prefill buffers (431 of 432 MiB) + 0 in bank B (0 MiB); + 300 in VRAM-bank holes; + 224 in KV tails (224 usable at once, margin 64 positions); prior covers 73.0% of their routing
[stage] prefill expert GEMMs copy host-RAM experts through 48 MiB of VRAM
[stage] prefill also borrows the decode cache's usable KV-tail slots (up to 957 MiB)
[mem] VRAM free after init: 96 MiB of 7889 MiB
[cache] Prefix KV cache enabled (4 checkpoints + 16384-tok side-request shield, host RAM=1064.3 MiB, extra VRAM=0.0 MiB)
```

### 5. Connecting coding agents (Hermes, OpenCode, pi)

The server exposes an OpenAI-compatible Chat Completions API at `http://127.0.0.1:8080/v1` with streaming, tool calls, `reasoning_content`, and base64 `image_url` vision input. Because long prefills (64K–125K tokens) can take 70–160 s, set a generous client request timeout (`900 s` / `900000 ms`) and match the `131072` context length:

- **Hermes** (`~/.hermes/config.yaml`): point `provider: custom:local-inkling` at `http://127.0.0.1:8080/v1` (or `:8081/v1` if fronted by an API-key LAN/on-demand proxy), `api_mode: chat_completions`, `model: inkling-2-mini-uncensored`, `context_length: 131072`, `request_timeout_seconds: 900`.
- **OpenCode** (`~/.config/opencode/opencode.json`): `@opencode/ai/providers/openai-compatible`, `baseURL: "http://127.0.0.1:8080/v1"`, `headerTimeout: 900000`, `limit.context: 131072`, `limit.output: 16384`, `compatibility.reasoningField: "reasoning_content"`, `capabilities.tools: true`, and `capabilities.input: ["text", "image/jpeg", "image/png", "image/webp"]`.
- **pi** (`~/.pi/agent/models.json`): `api: "openai-completions"`, `baseUrl: "http://127.0.0.1:8080/v1"`, `contextWindow: 131072`, `maxTokens: 16384`, `reasoning: true`, `input: ["text", "image"]`, `compat.thinkingFormat: "openai"`, `compat.supportsReasoningEffort: true`.

The engine caches the active conversation in GPU KV memory, protects it from short auxiliary agent calls (titles, summaries, compaction) with a **16K-token side-request KV shield**, and keeps up to 32 reusable prefix snapshots (shared system prompts + concurrent agent threads) across host RAM and disk (`PrefixStore`) so thread switches and server restarts resume in tens of milliseconds instead of re-prefilling.

## Fast generation: CPU + GPU experts

How one generated token runs at **128K context with `q4` KV** (and `--mtp 7`) on the 8 GB RTX 4060 Laptop:
- **9 layers keep their experts in VRAM** (`18/48` banks: Loop Layers 6–14). They account for 27 of the 48 layer visits per token (54 of 96 bank-visits), because layers 6–17 run three times. Their experts run on the unchanged GPU kernels.
- **The other 15 layers keep their experts in pinned host RAM** (`30/48` banks, `8.01 GiB`) and get 21 visits per token (`42/96` bank-visits). In each of these visits:
  - The routed experts that are in the VRAM decode cache run on the GPU.
  - When at most 2 of the 8 are cached, the GPU also reads one more over PCIe.
  - Meanwhile the CPU computes the rest straight from RAM: 8 threads pinned to CPUs 0–7, AVX-512 VNNI on int16 activations, with work stealing. The GPU then adds the CPU's partial sum.
- **The decode cache lives in VRAM that sits idle while one sequence generates (625 experts at `128K q4`, covering 73.0% of host routing by prior):**
  - The prefill buffers hold 101 experts (431 of 432 MiB) at `128K q4` (169 experts / 722 MiB at `64K fp8` before scratch aliasing).
  - The unused ends of the 16 global-layer KV arrays hold up to 224 more (957 MiB, `SQUID_DECODE_CACHE_TAIL`). In a conversation shorter than the context limit, most of each array is empty. A slot is switched off 64 positions before the conversation reaches it: at `128K q4`, 224 are usable on a short prompt, 112 at 64K, 16 at 120K, and 0 past ~125K (at `64K fp8`: 192 at 12.6K, 112 at 32K, 0 past ~61K). While a prompt is read, the prefill expert stage borrows the usable ones per chunk (see [Reading prompts](#reading-prompts-on-the-cpu--gpu-path)).
  - The 300 least-used experts of the 9 VRAM layers (4.0% of those layers' routing, by the prior) are handed to the CPU, which computes them from pinned RAM copies (1.28 GiB, `SQUID_DECODE_CACHE_DEMOTE`). Their VRAM holds 300 more host experts while a sequence generates. Prefill needs every expert on the GPU, so they are copied back after each answer and their slots are refilled for the next one (in the background with `SQUID_DECODE_CACHE_LAZY=1`).
  - Each request starts from the experts that a routing prior ranks highest ([`tools/decode-cache/`](tools/decode-cache/)).
  - Every 16 tokens, up to 16 cached experts are swapped for ones this request uses more.
  - Every prompt overwrites the prefill buffers and the demoted experts' slots, so that part of the cache is refilled for each request (~190–200 ms of copies with `SQUID_DECODE_CACHE_DEMOTE=300`). With `SQUID_DECODE_CACHE_LAZY=1` the refill runs in the background while the reply starts: chunks of 32 experts go over on a second stream, and each chunk's experts move from the CPU to the GPU at the next token boundary once it has landed. Nothing waits for it, so the second token comes 0.8 ms after the first instead of ~170 ms later; a 64-token reply runs at 52.3 tok/s after its first token instead of 47.0, and a 256-token one at 53.2 instead of 52.2. Copying the demoted experts back runs after the answer has gone out; it delays the next prompt by up to ~65 ms only when requests come back to back. The KV-tail part is put back after the answer, so it adds no wait.
- **`SQUID_CPU_MOE_KEEPALIVE=20` keeps the AMD fabric clock up.** While generating, one CPU thread reads a private 64 MB buffer at up to 20 GB/s. Without that traffic, the fabric clock (FCLK) drops from 1960 to 1400 MHz during the GPU-only stretches of each token, and the CPU then reads RAM up to 30% slower.

### Drafting on the CPU + GPU path

With `--mtp 7`, the DSpark drafter drafts 7 tokens after each target pass, and the next target pass checks drafts as a batch of 2, 4 or 8 tokens. Upstream's adaptive switch picks the width from the number of leading drafts whose confidence is at least `--spec-threshold` (0.80). In the batched pass:
- **The CPU gets one request for all the tokens.** It computes each token's RAM experts, reading an expert that several tokens share once.
- **The GPU runs the cached experts of all the tokens in one up and one down launch** and reads each distinct expert once: each token is one column of the tensor-core tile, with the same per-token sums as the one-token kernels.
- **Sampling stays on the GPU,** so the output follows the target's distribution. Greedy text matches `--mtp 0` until the first near-tie, where the batched arithmetic can pick the other token. On three of four test prompts that happened after 202, 81 and 39 tokens; the fourth matched to the end.

A batched pass reads the union of its tokens' experts. Two tokens cost ~1.5 one-token passes, four ~2 and eight ~2.9. On chat and code text, acceptance falls quickly with draft depth, so the switch mostly checks one draft: on a code prompt it ran 81 passes of width 2, 25 of width 4 and 10 of width 8. Always checking all 7 drafts (`SQUID_SPEC_ADAPT=0`) is slower than not drafting on such text (44 vs 54 tok/s), but it is the fastest option on text that copies its context.

Measured on the 64K `fp8` baseline between `--mtp 0` runs before and after (median of 6 runs, 3 for 12.6K; temperature 0 unless noted; see [Results](#results-on-the-rtx-4060-laptop-8-gb) for the newer `128K q4` numbers):

| | `--mtp 0` | `--mtp 7` |
|---|---:|---:|
| Generation, code prompt | 54.4 / 55.1 tok/s | **67.6 tok/s** |
| Same, temperature 1.0 | 52.9 / 52.7 tok/s | **70.6 tok/s** |
| Generation, chat prompt | 55.7 / 55.7 tok/s | **67.4 tok/s** |
| Generation, editing a file (copies its context) | 52.2 / 52.2 tok/s | **102.4 tok/s** |
| Generation after a 12.6K-token prompt (repeats its context) | 46.6 / 46.7 tok/s | **95.2 tok/s** |
| Reading that 12.6K-token prompt (before [the prompt changes](#reading-prompts-on-the-cpu--gpu-path)) | **25.1 s** | 27.6 s |
| 42 replayed OpenCode requests: generation | 47.8 / 47.8 tok/s | **74.2 tok/s** |
| Same: prompt reading, total (before the prompt changes) | **165.3 s** | 183.1 s |
| Same: whole replay | 308 / 311 s | **278 s** |

Prompts take ~10% longer because the drafter also runs over every prompt token to fill its own KV cache. Tool calls, the needle tests at 32K and 62K, the KV-tail and hole checks, and image input pass with `--mtp 7`.

### Reading prompts on the CPU + GPU path

Upstream reads a prompt in batched chunks and ends with passes of up to 8 tokens. With experts in host RAM, both read those experts over PCIe: a chunk reads every host expert its tokens route to, which costs ~1.1 s even for 32 tokens, and an 8-token pass reads its tokens' experts in ~250 ms. Four changes:
- **The last ≤ 160 tokens of a prompt run on the generation path,** 8 per pass, like the passes that check drafts: the CPU computes the RAM experts and the GPU computes the cached ones, in ~75 ms per pass. The decode cache is set up first, so its background refill runs while the prompt is read, and the first tokens of the reply come faster too. Longer prompts are still chunked, down to their last ≤ 8 tokens. 160 is about the break-even point on this machine (`SQUID_PREFILL_CPU_MAX`; `0` restores upstream).
- **Prefill chunks use 128-token tiles at every size** when any expert bank is in host RAM. Upstream uses 32-token tiles for chunks of up to 512 tokens. Each tile reads its experts' weights, so with small tiles a 500-token chunk read the host experts several times and took longer than an 800-token chunk. The output is bit-identical (`SQUID_PREFILL_TM32_MAX`). This also applies with GPU experts. When every bank fits in VRAM, upstream's tiles are kept.
- **Prefill copies the host experts into VRAM before multiplying them.** A chunk's expert GEMMs read each host expert from RAM once per 128-token tile that routes to it, in 64-byte pieces, and the GPU's L2 cache doesn't keep those reads. A 2048-token chunk got ~5 GB/s of weights out of a link that does 13.3. Now the copy engine copies up to 22 experts at a time into one of two VRAM slots, on its own stream. The GEMM for that group reads them from VRAM while the next group is copied. The tiles and their arithmetic don't change, so the output is bit-identical. This also applies with GPU experts. The slots take 128 MiB of VRAM that was free (free after init: 338 → 210 MiB). They get less if fewer than 192 MiB would stay free. With GPU experts, whose banks fill VRAM, they get 16 MiB, which still gives most of the gain (`SQUID_PREFILL_STAGE_MB`; `0` reads host RAM directly).
- **While a prompt is read, the stage borrows the decode cache's KV-tail slots per chunk.** With its two slots, the copy engine could only run 128 MiB ahead of the GEMMs, less than a quarter of a host layer's experts. It sat idle through attention and through the VRAM-bank layers 6–14, ~0.3 s per loop pass. Then the next host layer waited for its copies: ~0.5 s of a 2048-token chunk's ~2.1 s. The usable tail slots lie past the current chunk's end, so the chunk never touches them. For each prefill chunk they become more stage slots (up to 957 MiB on a short prompt, shrinking progressively only as chunks advance through the KV cache — giving `-7.8%` prefill time at 120K and `-11.3%` at 125K on `128K q4`, and up to 820 MiB at 12.6K / 480 MiB at 32K on `64K fp8`). The decode cache then copies its experts back into them before the reply, in the background with `SQUID_DECODE_CACHE_LAZY=1`. The output is bit-identical. With GPU experts there is no decode cache, so nothing changes (`SQUID_PREFILL_STAGE_LEND`; `0` = off).

The first two changes, measured with the settings above and `--mtp 7` against the build before them, run before and after (median of 3 runs, 32-token replies):

| Prompt | Before | Now | Generation of the reply, before → now |
|---|---:|---:|---:|
| 41 tokens | 1.22 s | **0.50 s** | 62.9 → 69.9 tok/s |
| 81 tokens | 1.43 s | **0.83 s** | 63.8 → 73.1 tok/s |
| 130 tokens | 1.74 s | **1.28 s** | 63.7 → 76.4 tok/s |
| 201 tokens | 1.94 s | **1.67 s** | 63.3 → 67.3 tok/s |
| 300 tokens | 2.48 s | **1.81 s** | 69.8 → 73.5 tok/s |
| 500 tokens | 3.33 s | **2.17 s** | 63.9 → 68.4 tok/s |
| 800 tokens | 2.79 s | **2.54 s** | 53.6 → 56.4 tok/s |
| 12.6K tokens | 27.6 s | **26.9 s** | |
| 32K tokens | 67.2 s | **66.9 s** | |
| 42 replayed OpenCode requests: prompt reading, total | 183.2 / 183.1 s | **150.9 s** | 76.1 / 74.3 → **79.8 tok/s** |

With GPU experts (`--mtp 0`) the tiles alone take a 130-token prompt from 1.48 to 1.36 s, 300 tokens from 2.14 to 1.68 s and 500 tokens from 2.91 to 2.03 s.

The expert stage, measured the same way against the build before it, run before and after (median of 3 runs up to 3K tokens, one run each for longer prompts):

| Prompt | Before | Now |
|---|---:|---:|
| 41 tokens | 0.49 s | 0.49 s |
| 201 tokens | 1.68 / 1.68 s | **1.29 s** |
| 300 tokens | 1.82 / 1.81 s | **1.36 s** |
| 500 tokens | 2.17 / 2.16 s | **1.44 s** |
| 800 tokens | 2.56 / 2.57 s | **1.63 s** |
| 1.5K tokens | 3.49 / 3.50 s | **2.01 s** |
| 3K tokens | 6.84 / 6.86 s | **3.89 s** |
| 12.6K tokens | 26.9 / 26.8 s | **15.1 s** |
| 32K tokens | 66.9 / 66.9 / 66.9 s | **37.7 / 37.8 s** |
| 63.6K tokens | 139.8 s ¹ | **82.3 s** |
| 42 replayed OpenCode requests: prompt reading, total | 150.3 / 150.3 s | **97.2 s** |

Prompts of up to 160 tokens take the generation path, so they don't change. Generation speed doesn't change either: 100.0 / 100.4 → 100.0 tok/s after the 12.6K-token prompt, 79.6 / 81.4 → 80.0 tok/s over the OpenCode replay. With GPU experts (`--mtp 0`), 500 tokens go from 2.03 / 2.01 to 1.47 s, 12.6K tokens from 24.5 / 24.5 to 15.3 s, and 32K tokens from 61.0 to 38.1 s ¹. Greedy output matched the build before it on 201-, 800-, 1.5K- and 12.6K-token prompts at `--mtp 0` and `--mtp 7`, and with GPU experts. Tool calls, the needle tests at 32K and 62K, the KV-tail and hole checks, and image input pass. ¹ The new build with `SQUID_PREFILL_STAGE_MB=0`, which reads prompts as fast as the build before it.

Borrowing the tail slots, measured the same way against the build before it, run before and after (refill in the background; median of 3 runs up to 3K tokens and at 12.6K, one run each at 32K):

| Prompt | Before | Now |
|---|---:|---:|
| 41 tokens | 0.49 / 0.49 s | 0.49 s |
| 130 tokens | 1.28 / 1.27 s | 1.28 s |
| 201 tokens | 1.29 / 1.28 s | **1.17 s** |
| 300 tokens | 1.35 / 1.35 s | **1.20 s** |
| 500 tokens | 1.44 / 1.44 s | **1.28 s** |
| 800 tokens | 1.61 / 1.63 s | **1.45 s** |
| 1.5K tokens | 2.02 / 2.03 s | **1.79 s** |
| 3K tokens | 3.82 / 3.83 s | **3.33 s** |
| 12.6K tokens | 15.06 / 15.05 s | **12.98 s** |
| 32K tokens | 37.5 / 37.6 / 37.6 s | **33.0 / 33.0 s** |
| 42 replayed OpenCode requests: prompt reading, total | 97.1 / 97.2 s | **86.7 s** |

Prompts of up to 160 tokens take the generation path, so they don't change. Generation is as fast as before. With the refill in the foreground (`SQUID_DECODE_CACHE_LAZY` off) the text stays the same, and after the 12.6K-token prompt it runs at 104.5 → 104.5 tok/s with `--mtp 7` and 47.1 → 47.2 tok/s with `--mtp 0`. With the refill in the background, the first tokens of a reply compute the borrowed slots' experts on the CPU until they are back. That changes timing, and with it the text: 99.8 / 100.0 → 94.8 tok/s after the 12.6K-token prompt, because fewer drafts were accepted (6.38 instead of 6.89 tokens per pass; the passes themselves ran at 14.9 instead of 14.5 per second). Over the OpenCode replay it is 81.1 / 81.1 → 80.1 tok/s. Greedy output matched the build before it on 201-, 800-, 1.5K- and 12.6K-token prompts at `--mtp 0` and `--mtp 7`, with the refill in the foreground. Tool calls, the needle tests at 32K and 62K, the KV-tail and hole checks, and image input pass.

Over a 256-token reply to a 25-token code prompt the gain in generation is gone: 66.4 tok/s against 67.4 and 67.3. The prompt is computed differently, so the reply's text changes, and with it the share of accepted drafts (59.1% instead of 61.5%).

**Numerical change:** the prompt tokens that take the generation path get its arithmetic, including the CPU kernels' rounding. In 8 greedy test runs the text matched the previous build for the first 9 to 222 tokens, then diverged. Teacher-forced on five texts, the mean NLL difference from the previous build is +0.0001 ± 0.0010 nats, pooled. Against the GPU-only path it is −0.0007 ± 0.0028 nats on 1024 tokens of upstream's README (top token 997/1024), and between −0.0033 and +0.0062 nats on four 256-token answers (top token 251–255/256). Of the 40 top-token disagreements, 37 were near-ties (top-2 margin ≤ 0.3); the other three had margins of 0.37, 0.44 and 0.97. The previous build had 34 disagreements on the same texts, all ≤ 0.3. With the tile change alone the output is bit-identical. Tool calls, the needle tests at 32K and 62K, the KV-tail and hole checks, and image input pass. Images in a short prompt are injected on the generation path.

Requirements and costs:
- **CPU:** needs AVX-512 (F/BW/DQ/VBMI, plus VNNI for the int16 kernel). Without it the log prints `[cpu-moe] needs AVX-512 ...` and the engine stays GPU-only.
- **Scope:** one-sequence generation uses this path, including the batched passes that check drafts, and so do the last ≤ 160 tokens of a prompt. Larger prefill chunks and multi-sequence decode don't.
- **CPU load:** 8 cores work while a sequence generates and sleep when the server is idle.

**Numerical change:** greedy output is not bit-identical to the GPU-only path, because the CPU kernels round differently from the GPU's. It was compared with the GPU-only path on the uncensored model, teacher-forced:
- Mean NLL difference: −0.0043 ± 0.0024 nats on 1024 tokens of upstream's README, and +0.0026 ± 0.0017 on 256 tokens of a greedy answer.
- The top token agreed at 1003/1024 and 255/256 positions. Every disagreement was a near-tie (top-2 margin ≤ 0.23).
- With `SQUID_DECODE_CACHE_DEMOTE=300` (the demoted experts also move to the CPU's arithmetic): −0.0039 ± 0.0025 and +0.0018 ± 0.0018 nats, top token 1003/1024 and 253/256 (margins ≤ 0.23), and at positions 12.6K–12.9K +0.00001 ± 0.00001 nats with 256/256.
- With `SQUID_DECODE_CACHE_LAZY=1` as well (the first tokens of a reply compute more experts on the CPU while the refill lands): −0.0026 ± 0.0032 and +0.0023 ± 0.0019 nats, top token 1002/1024 and 254/256, and at 12.6K +0.00000 ± 0.00001 with 256/256.
- A fact placed at 50% depth of a 32K-token prompt and at 10% depth of a 61K-token prompt was still retrieved, and tool calls pass, plain and streamed.

**Numerical change in both modes:** decode attention over a long context now splits the context into 24 parts instead of 64, which fills the 4060's 24 SMs in two whole waves. This changes the order of an fp32 merge, so output also differs slightly from upstream's GPU-only path once the context passes 1024 tokens. On 1024 teacher-forced tokens at positions 12.6K–13.6K, GPU-only: mean NLL +0.00003 ± 0.00002 nats, top token 1024/1024, largest change in a token's log-probability 0.012. The split count is `KV_SPLIT_K` in `cuda/config.hpp`; 64 restores upstream's arithmetic.

## Images

Put images in the `content` parts of user or tool messages as `image_url` parts with a base64 data URL. The part types `input_image` and `image` also work. The server doesn't fetch `http(s)` URLs.

```bash
IMG=$(base64 -w0 photo.jpg)
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "What is in this picture?"},
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,'"$IMG"'"}}]}]}'
```

- **Token cost:** one prompt token per 40×40 pixels. A 640×480 image is 192 tokens and 1920×1080 is 1296. An image above `SQUID_IMAGE_MAX_TOKENS` (default 1600) is downscaled by area averaging to fit, keeping its aspect ratio; with the current `128K q4` scratch layout the prefill buffers fit at most 2,003 tokens (3,548 at `64K fp8` before aliasing). Transparent images are composited onto white.
- **The encoder** is a 23-layer ViT with 2D RoPE, a 2×2 patch merge and a two-layer projector. It runs as FP16 tensor-core GEMMs with FP32 accumulation, an FP32 residual stream and FP32 flash-style attention. The image embeddings replace the placeholder tokens after the token embedding.
- **Encoder time on the RTX 4060 Laptop:** ~50 ms for a small image (the weights stream over PCIe each time), 70 ms for 640×640, 0.9 s for 1920×1080, and 1.3 s for 4000×3000 (downscaled to 1564 tokens). The first image also loads the weights from the checkpoint, which takes ~1 s.
- **Caching:** recent images' embeddings are cached by content hash. The prompt cache reuses an image's span across the turns of a conversation only when the same image sits at the same position.
- **Accuracy:** the encoder matches a float64 NumPy port of llama.cpp's Inkling 2 vision graph to a relative L2 error of 0.07–0.16% on the projector output ([`tools/vision/`](tools/vision/)). `squid5090 vision-test MODEL_DIR --image FILE` runs the encoder alone; `SQUID_VISION_DUMP=prefix` writes its intermediate tensors.
- **Text-only requests** run exactly as before.

## Results on the RTX 4060 Laptop (8 GB)

### Latest build: BasinKV (`--kv-basin`) + Orthogonal `WHT-INT4` + `DraftRing` (up to 256K)

Measured on the MSI Thin A15 AI B8VF (RTX 4060 Laptop 8 GB, `FAST=1`, `DEMOTE=300`, `LAZY=1`, `DraftRing=16384`):

| Config | Context | VRAM banks | 62K Decode (`--mtp 7`) | 62K Decode (`--mtp 0`) | 62K NLL vs dense `q4` (1,000 tok) | Needle retrieval |
|---|---|---:|---:|---:|---:|---|
| Dense `--kv q4` | 128K | 18/48 | 81.9 tok/s (66.4 s prefill) | 35.5 tok/s | ref (`0.00150`, 999/1000) | PASS 64K, 120K, 125K |
| **`--kv-basin` (`local=bf16`)** | 128K | **20/48** | **88.0 tok/s** (73.8 s prefill) | **42.8 tok/s (+20.7%)** | **`+0.00017 ± 0.00027`** (999/1000, 128/128 greedy) | PASS |
| **`--kv-basin` + `SQUID_LOCAL_KV=wht_q4` + `N2=110`** | 128K | **20/48** | **91.3 tok/s (+11.5%)** (74.0 s prefill) | **43.2 tok/s (+21.9%)** | **`+0.00055 ± 0.00036`** (999/1000, 128/128 greedy) | PASS |
| **`--kv-basin` + `SQUID_LOCAL_KV=wht_q4`** | **256K** | **20/48** | **78.2 @ 64K / 62.3 @ 120K / 64.8 @ 198K** | — | `runtime VRAM = 0.83 GiB` (522 MiB free) | **PASS 64K, 120K, 200K (50%)** |

Orthogonal `WHT-INT4` teacher-forced NLL vs `bf16` (`1.75942`, 1,024 forced tokens on `readme-prompt.ids`, 0.00% decode overhead):
- Global `--kv wht_q4`: **`+0.00419 ± 0.00491`** (`p99 0.619`) vs plain `--kv q4` `+0.00844 ± 0.00499` (`p99 0.712`) — **2× lower drift**.
- Local `SQUID_LOCAL_KV=wht_q4`: **`+0.00501 ± 0.00808`** (`p99 0.873`, `-147 MiB` VRAM) — **6× lower drift** than plain local `q4` (`+0.03021`) and **beats 8-bit local `fp8`** (`+0.00676`, `p99 0.928`).

### Dense 128K build: `q4` KV, `--mtp 7`, `draft_vocab_104k.bin`

Measured on the MSI Thin A15 AI B8VF (Ryzen 9 8945HS + RTX 4060 Laptop 8 GB, CPU + GPU experts, `DEMOTE=300`, `LAZY=1`, per-chunk KV-tail lending), compared against the earlier `64K fp8` (`38d93f1`) build:

| Workload | Earlier `64K fp8 --mtp 7` | Current `128K q4 --mtp 7` |
|---|---:|---:|
| Generation, short prompt (greedy) | 66.1 tok/s | **70.5 tok/s** *(71.6 with 64K draft vocab)* |
| Generation after 12.6K prompt | 92.6 tok/s (13.0 s prefill) | **96.9 tok/s (12.7 s prefill)** |
| Generation after 63.6K prompt | 74.8 tok/s (81.8 s prefill) | **81.5 tok/s (71.1 s prefill)** |
| Reading a 120K-token prompt | — | **784 tok/s (151.5 s)** |
| Reading a 125K-token prompt | — | **769 tok/s (160.9 s)** |
| 42 replayed OpenCode requests (Inkling-2-Mini) | 77.2 tok/s (75.1 s prefill) | **81.9 tok/s (70.1 s prefill)** |
| 42 replayed OpenCode requests (Inkblot-2-Mini) | — | **82.7 tok/s** *(6/7 vs 4/7 on `kv_problem_bench`, 0/32 refusals)* |

`q4` global KV quality was verified against `bf16` and `fp8`: natural-text teacher-forced NLL `0.7000` vs `0.6986` (`bf16`) and `0.6961` (`fp8`) over 1,024 tokens after a 3.3K prompt (`1004/1024` top-token match); `1000/1000` argmax match at 62K; needle retrieval passes at 64K (50%), 120K (50%), and 125K (10%).

### Baseline comparison vs. `llama.cpp` (64K context, `fp8` KV, `--mtp 0` unless noted)

Both engines got the same prompts: 64K context, 8-bit KV cache, the uncensored model, temperature 0. `llama.cpp` runs the Q4_K GGUF with the experts on the CPU except for 6 loop layers (`-ub 64`, `q8_0` KV, 8 threads). "GPU experts" is this fork's default without `SQUID_CPU_MOE`; "CPU + GPU experts" enables the CPU MoE path.

| | llama.cpp | GPU experts | CPU + GPU experts |
|---|---:|---:|---:|
| Generation, short prompt | 18.6 tok/s | 12.5 tok/s | **54–55 tok/s** |
| Generation after 12.6K tokens of context | 15.9 tok/s | 12.2 tok/s | **46.9 tok/s** |
| Generation after 32K tokens of context | — | — | **42.4 tok/s** |
| Generation after 46K tokens of context | — | 11.7 tok/s | — |
| Generation after 64K tokens of context | — | — | **37.1 tok/s** |
| Reading a 3.8K-token prompt † | 76 tok/s (51 s) | **509 tok/s (7.5 s)** | same path |
| Reading a 12.6K-token prompt | 70 tok/s (181 s) | **824 tok/s (15.3 s)** | **971 tok/s (13.0 s)** ‡ |
| Reading a 32K-token prompt | — | **835 tok/s (38.1 s)** | **964 tok/s (33.0 s)** ‡ |
| Reading a 46K-token prompt † | — | **500 tok/s (93 s)** | same path |
| Reading a 64K-token prompt | — | — | **773 tok/s (82.3 s)** ‡ |

† Measured before the expert stage (see [Reading prompts](#reading-prompts-on-the-cpu--gpu-path)), which reads prompts 1.3–1.8× faster in both modes. ‡ With `--mtp 7`; the drafter adds ~10% to prompt reading.

With CPU + GPU experts the short-prompt speed is ~2 tok/s lower at first than after a few minutes of steady load. The change follows the CPU's RAM bandwidth, which rises from ~48 to ~54 GB/s; the cause is unknown and is not temperature.

With GPU experts, generation is limited by PCIe: at 64K `fp8` or 128K `q4`, 42 of the 96 expert-bank visits per token are read from host RAM. Each bank that fits in VRAM adds about 0.5 tok/s, so a smaller context helps: `--ctx 32768` reaches 14.0 tok/s, and `--kv q4` reaches 13.6 tok/s at 64K. With CPU + GPU experts, the limits are the CPU's RAM bandwidth and the many small GPU kernels per layer. On this Ryzen 9 8945HS, RAM reads top out at 62.7 GB/s at FCLK 1960 MHz, and the path reaches ~54. Tool calls (plain and streamed) and the prefix cache work in both modes: the second turn of a 12.6K-token conversation starts in 0.8 s.

What didn't help on this machine:
- MTP drafting with GPU experts: 13.6 tok/s with it versus 14.6 without, at 8K context, because verifying drafts pulls in more experts over PCIe. With CPU + GPU experts drafting helps (see [Drafting](#drafting-on-the-cpu--gpu-path)).
- Write-combined host memory: no change.
- A 1024-token prefill chunk: generation gains ~1 tok/s, but prompts are read at only ~410 tok/s.
- Transparent huge pages for the host experts (`SQUID_HOST_THP=1`): no change.
- Keeping the decode cache from one request to the next instead of starting from the prior: ~3% slower when the topic changes.
- A second decode-cache bank (`SQUID_DECODE_CACHE_N2=128` with `SQUID_EXPERT_VRAM_MB=4380`): generation +1.4–1.9%, but short prompts take +130 ms. Left off.
- Demoting more VRAM-layer experts: 100, 200 and 300 give +2.0%, +4.5% and +6.5% on a short prompt; 384 is 1% slower than 300.

Only `--mode nvfp4` has been tested with the offload.

### Fork-only options

| | Default | Effect |
|---|---|---|
| `--uncensor PATH` | off | Projection directions to remove (`layer_dirs`, F32 `[24, 2304]`) |
| `SQUID_VRAM_MARGIN_MB` | `160` | VRAM left free after weights and runtime buffers (tuned from 192 so 18/48 banks fit at `128K q4 --mtp 7`) |
| `SQUID_EXPERT_VRAM_MB` | auto | Fixed VRAM budget for expert banks |
| `SQUID_DRAFT_VOCAB` | auto (`104k`) | Pruned DSpark draft vocab (indirect-indexed into `unembed`, 0 extra VRAM): auto-loads `draft_vocab_104k.bin` (then `64k`/`32k`/`49k`) from the model dir if present; accepts `full`, `104k`, `64k`, `49k`, `32k`, or an explicit path |
| `SQUID_PREFILL_CHUNK` | `2048` | Prefill batch size (32–2048, multiple of 8) |
| `SQUID_HOST_WC` | `0` | `1` = write-combined host expert buffer |
| `SQUID_LOAD_TRACE` | `0` | `1` = per-phase and per-bank load timings |
| `SQUID_CPU_MOE` | `0` | `1` = the CPU computes host-RAM experts in one-sequence decode |
| `SQUID_CPU_MOE_THREADS` | `8` | CPU worker threads, pinned to CPUs 0..n-1 (`SQUID_CPU_MOE_PIN=0` unpins, `SQUID_CPU_MOE_CPUS=a,b,...` picks CPUs) |
| `SQUID_CPU_MOE_GPU_SLOTS` | `0` | The GPU computes this many of a host visit's experts over PCIe while the CPU works (`1` is best here) |
| `SQUID_CPU_MOE_DOWN` | row order | `kouter` = down projection in k-outer order (faster here, bit-identical) |
| `SQUID_CPU_MOE_L2PF` | off | While the GPU waits for the CPU, read the next visit's dense weights (QKVRG + o_proj) into its L2: `1` plain loads, `2` evict-last priority |
| `SQUID_CPU_MOE_KEEPALIVE` | off | GB/s of background RAM reads while decoding, to hold the fabric clock up |
| `SQUID_MOE_UP_PERSIST`, `SQUID_MOE_DOWN_PERSIST` | `0` | `1` = persistent-grid GPU expert kernels (one wave of CTAs loops over the work) |
| `SQUID_CTRL_SPLIT` | `0` | `1` = split the controller kernel in two for one-sequence decode (more parallel) |
| `SQUID_DECODE_CACHE` | off | Routing prior (`[24][128]` u32 counts) that seeds the VRAM decode cache |
| `SQUID_DECODE_CACHE_LAYERS` | `loop` | Layers the cache may hold: `loop`, `host` (all CPU-served layers) or a hex mask |
| `SQUID_DECODE_CACHE_PCIE` | `-1` | On a visit with at most this many experts cached, the GPU also reads one uncached expert over PCIe |
| `SQUID_DECODE_CACHE_ADAPT` | off | `N,M,decay,W[,reset]`: every N tokens swap up to M experts by score W·prior + decayed session uses; `reset` starts each request from the prior |
| `SQUID_DECODE_CACHE_N`, `SQUID_DECODE_CACHE_N2` | all that fit, `0` | Cap on cached experts; extra slots in a dedicated VRAM bank |
| `SQUID_DECODE_CACHE_TAIL` | `0` | Up to this many more cached experts in the unused ends of the global-layer KV arrays (224 fit at `--ctx 131072 --kv q4` and `--ctx 65536 --kv fp8`). A slot is switched off 64 positions before the sequence reaches it |
| `SQUID_DECODE_CACHE_DEMOTE` | `0` | The CPU computes this many of the least-used VRAM-layer experts (by the prior) from pinned RAM copies, and their VRAM slots cache that many more host experts while generating |
| `SQUID_DECODE_CACHE_LAZY` | `0` | `1` = refill each request's cache slots in the background (chunks of 32 experts on a second stream) instead of before the second token; experts not landed yet run on the CPU |
| `SQUID_SPEC_ADAPT` | `1` | With CPU + GPU experts and `--mtp 7`: `0` = always check all 7 drafts instead of the adaptive 2 / 4 / 8 switch |
| `SQUID_SPEC_MULTI` | `1` | `0` = one CPU request per token in a batched pass instead of one for all the tokens |
| `SQUID_SPEC_MTK` | `1` | `0` = run the GPU's cached experts one token at a time in a batched pass |
| `SQUID_PREFILL_CPU_MAX` | `160` | With CPU + GPU experts: a prompt remainder of at most this many tokens runs on the generation path, 8 tokens per pass, instead of a batched chunk; `0` = upstream's passes |
| `SQUID_PREFILL_TM32_MAX` | `0` with host banks, else `512` | Prefill chunks of at most this many tokens use 32-token tiles in the expert GEMMs, larger ones 128 (bit-identical; at most 512) |
| `SQUID_PREFILL_STAGE_MB` | `128` | VRAM for the dedicated slots that prefill copies host-RAM experts into, a group at a time (auto-shrinks when free VRAM is tight — e.g. `48 MiB` at `128K q4` — and still works in borrow-only mode with `SQUID_PREFILL_STAGE_LEND=1`; bit-identical); `0` = read host RAM directly |
| `SQUID_PREFILL_STAGE_MIN_B` | `0` | Smallest prefill chunk that uses the stage |
| `SQUID_PREFILL_STAGE_LEND` | `1` | While a prompt is read, the stage also borrows the decode cache's usable KV-tail slots (`SQUID_DECODE_CACHE_TAIL`) per prefill chunk, which the decode cache refills before the reply (bit-identical); `0` = off |
| `SQUID_LOCAL_KV` | `bf16` | Sliding-window KV format for the 40 SWA visits: `bf16` \| `fp8` \| `q4` \| `wht_q4`. **`wht_q4` (recommended)** frees `~147 MiB` VRAM and beats `fp8` in teacher-forced NLL (`+0.00501` vs `+0.00676` vs `bf16`); avoid unrotated `q4` (`+0.03021`) |
| `SQUID_BASIN_KV` | `0` | `1` = enable BasinKV bounded-VRAM sparse bulk KV (same as `--kv-basin`; keeps cold global Q4 KV in mapped pinned host RAM, moving 20/48 expert banks into VRAM and unlocking 256K context on 8 GB) |
| `SQUID_BASIN_RESIDENT` | `2048` | BasinKV GPU hot-slab resident tokens per global visit (multiple of 16, up to 4096) |
| `SQUID_BASIN_CAP` | `8` | Max blocks admitted per Quest lookahead step per KV head (`<= 8`) |
| `SQUID_BASIN_ALPHA` | `0.25` | Quest INT8 min/max box blending factor (tuned for Inkling's pure NoPE global layers) |
| `SQUID_BASIN_COFETCH` | `1` | `1` = 1-hop `b+1` successor block co-fetch on admission (`0` disables) |
| `SQUID_DSPARK_RING` | `16384` | Static sink (64) + rolling window size for DSpark Layer 1 global KV (`DraftRing`; frees `118.9 MiB` at 128K and `254.9 MiB` at 256K; `0`/`off`/`full` restores full buffer) |
| `SQUID_VISION` | `1` | `0` = no image input (requests with images get an error) |
| `SQUID_IMAGE_MAX_TOKENS` | `1600` | Prompt tokens per image; larger images are downscaled |
| `SQUID_PREFIX_STORE` | `1` | `0` = disable the multi-slot RAM/disk `PrefixStore` (keeps single-session `PrefixCache`) |
| `SQUID_PREFIX_CACHE_DIR` | `$XDG_CACHE_HOME/squid5090/prefix-cache` | Directory for persisted `.sqkv` prefix snapshots (`none` or `0` = RAM-only; falls back to `~/.cache/squid5090/prefix-cache`) |
| `SQUID_PREFIX_CACHE_RAM_MB` | `4096` | Host-RAM LRU budget (MiB) for hot `PrefixStore` snapshots (`0` = disk-only) |
| `SQUID_PREFIX_CACHE_DISK_MB` | `16384` | Per-fingerprint disk LRU budget (MiB) for persisted `.sqkv` snapshots |
| `SQUID_PREFIX_CACHE_MIN_TOKENS` | `256` | Minimum prefix length (tokens) eligible to be saved in `PrefixStore` |
| `SQUID_ROUTE_TRACE` | off | Path: write every decode token's top-8 experts per layer visit at exit (input for `tools/decode-cache/route_prior.py`) |

The other `SQUID_CPU_MOE_*` variables and `SQUID_OPROJ_POST_FUSED` (on: o_proj runs inside the post-attention kernel for one token), `SQUID_DECODE_BANK`, `SQUID_DECODE_CACHE_TAIL_CHECK`, `SQUID_DECODE_CACHE_HOLE_CHECK`, `SQUID_E2M1_LUT`, `SQUID_HOST_THP`, `SQUID_BLOCKING_SYNC`, `SQUID_ENGINE_CPU`, `SQUID_ATTN_NO_PREFETCH` and `SQUID_SCORE_*` are experiment or diagnostic switches. Their defaults are the measured best.

---

## CLI subcommands & quick test

Besides `serve`, the same binary supports one-shot generation, benchmarking, long-context sweeps, and standalone vision tests:

```bash
# Test a running server on port 8080
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inkling-2-mini-uncensored",
    "messages": [{"role": "user", "content": "Write a 1-line Python function to reverse a string."}],
    "max_tokens": 256,
    "stream": true
  }'

# One-shot CLI generation
./zig-out/bin/squid5090 generate ~/Work/models/inkling-2-mini-uncensored-squid \
  --prompt "Write a Python LRU cache with tests." \
  --mode nvfp4 --embed-host --kv q4 --ctx 131072 --mtp 7 --max-tokens 1024

# Multi-iteration median decode benchmark
./zig-out/bin/squid5090 bench ~/Work/models/inkling-2-mini-uncensored-squid \
  --prompt "Write a Python LRU cache with tests." \
  --mode nvfp4 --embed-host --kv q4 --ctx 131072 --mtp 7 --max-tokens 1024 --runs 3

# Standalone vision encoder test
./zig-out/bin/squid5090 vision-test ~/Work/models/inkling-2-mini-uncensored-squid --image photo.jpg
```

### Key CLI flags

| Flag | Default | Description |
|---|---|---|
| `--mode` | `nvfp4` (`serve`) | Weight precision: `nvfp4` (tested with 8 GB offload) \| `fp8` \| `exact` |
| `--embed-host` | off | Keep embedding table in pinned host RAM (saves `0.86 GiB` VRAM) |
| `--kv` | `auto` | Global KV cache format: `bf16` \| `fp8` \| `q4` \| `wht_q4` (use `wht_q4` for dense 128K) |
| `--kv-basin` | off | Enable BasinKV bounded-VRAM sparse bulk KV (20/48 VRAM banks, up to 256K on 8 GB) |
| `--ctx` | `65536` (`serve`) | Context window size (`131072` daily, up to `262144` with `--kv-basin` on 8 GB) |
| `--mtp` | `7` (`serve`) | Built-in DSpark drafter (`0` = off, `7` = adaptive `{2,4,8}` CUDA Graph switch) |
| `--spec-threshold` | `0.80` | Markov confidence threshold for `{2,4,8}` verify width (`0.0` = fixed `B=8`) |
| `--no-prompt-lookup` | off | Disable hybrid O(1) prompt-lookup drafter (enabled by default) |
| `--uncensor` | none | AtomicChat rank-1 projection `.safetensors` (applied before short conv; see [`tools/uncensor-lora/`](tools/uncensor-lora/)) |
| `--ablation` | none | Optional upstream 1.8 MB runtime-gated Fisher-LDA `.safetensors` (see [`tools/ablate.py`](tools/ablate.py)) |
| `--api-key` | `$SQUID_API_KEY` | Optional `Authorization: Bearer <key>` auth for `serve` |
| `--cache-dir` | `$XDG_CACHE_HOME/squid5090/prefix-cache` | Override disk directory for `PrefixStore` `.sqkv` snapshots (`serve`) |
| `--no-prefix-disk` | off | Disable disk persistence in `PrefixStore` (keeps RAM multi-slot cache) |

---

## Documentation & Attribution

- **Upstream:** Forked from [`tensorfish/squid5090`](https://github.com/tensorfish/squid5090) (`3ee093c`).
- **[`USAGE_AND_RECOMMENDATIONS.txt`](USAGE_AND_RECOMMENDATIONS.txt)** — Recommended presets, env var reference, and Q4/WHT-Q4/FP8 quality notes for 8 GB laptops.
- **[`LITE.md`](LITE.md)** — Upstream plain-English guide to the base engine's optimizations and abliteration.
- **[`LEARNINGS.md`](LEARNINGS.md)** — Upstream technical reference and roofline audit.
- **[`NOTICE`](NOTICE)** — Open-source attributions (`satellitedown/inkling-2-mini-abliterated-ingine`, `AtomicBot-ai/atomic-engine`, `sybil-solutions/inference-optimisation-skill`, `zellige-ai/basinkv`, `thinkingmachines/Inkling-2-Mini`).
