# Upstream PR drafts — strata-glimmer HIP vision (gfx1100)

Three developer-friendly pull requests for [Niko1221/Strata](https://github.com/Niko1221/Strata),
based on **v0.2.44** (commit `464a7bde8c67caf98a65a971fa8bc9856720941c`, which **is**
`origin/main` — main is not newer). Each draft follows the repo's
`.github/pull_request_template.md` **verbatim and in order**, with `[Engine]`-prefixed
titles, per `AGENTS.md` / `.github/CONTRIBUTING.md`.

> **All three PRs must be opened as Draft.** Only the **HIP `gfx1100`** backend was
> built and run on real hardware for this work. The CUDA, SYCL, and Metal backends
> were **not** built or tested here; the patch's changes to those files are limited to
> the shared `free_vram_mib()` accessor (CUDA: real query; Metal/SYCL: `return 0`
> stub) and a HIP-gated declaration. CONTRIBUTING requires a Draft + an explicit
> "Not run" list when a touched backend/target GPU was not verified.

---

## Before submitting (required by AGENTS.md / CONTRIBUTING.md)

1. **Search first.** Check open *and* closed issues/PRs for existing glimmer-vision /
   HIP-vision / Q8_0-mmproj threads; add evidence to a matching thread rather than
   filing a duplicate.
2. **Scope issue for PR 3.** PR 3 is **+1376/−38 across 3 files** — over the
   "15 files / 600 lines" threshold. It **requires a linked, scope-approved issue** in
   "Related discussion" (open one first describing the user problem, proposed
   behavior, and tradeoffs). PR 1 (+17/−0) and PR 2 (+265/−23) are under the
   threshold, but PR 2 adds a new opt-in GPU path — a short scope note is advisable.
3. **Run the whole check, not the folder you changed:** `python tools/check`
   (`--list` names the steps; `--only STEP` runs one). A glimmer-engine change must
   still build in the CUDA / HIP / SYCL / Metal presets where the toolkit is present.
4. **Cleanroom:** `python tools/check_no_ggml.py --sources` and
   `python tools/check_no_mmq.py <binary>` — zero ggml / llama.cpp / MMQ /
   MITNC-1.0. (This work is an original HIP port of the repo's *own* CUDA
   `Stream2Slot`/linear design in `glimmer_vision_cuda.cu`; no third-party engine code.)
   **Agent pre-scan on the patched v0.2.44 tree:** `check_no_ggml.py --sources` →
   *0 problems* (73 files carry provenance wording); `check_no_mmq.py <built exe>` →
   *bytes CLEAN, no MMQ symbol (1 of 1)*. The submitting human should re-run both and
   confirm before opening.
5. **AI assistance disclosure.** These drafts were prepared with an AI coding agent.
   Per CONTRIBUTING, AI assistance is welcome **only when a human contributor
   understands every changed line, ran the checks themselves, and supplies real
   evidence.** The owner must read every line and run the checks before submitting,
   and disclose the assistance in the "Scope and cleanroom" section.
6. **Benchmark claims** follow `docs/COMMUNITY_BENCHMARKS.md`: same-day before/after,
   exact commands + commit SHAs + hardware/OS, both decode and prefill, raw logs, and
   an explicit "what was not tested." Numbers below are single-hardware measurements.

---

## Patch ↔ PR mapping and honest separability

The bundle's `patches/` holds the **unified** patch plus a verified **three-patch
stack**. Applying `01 → 02 → 03` to pristine v0.2.44 reproduces the unified patch with
**0 content diffs** (verified by `git apply` + `git diff` comparison).

| PR | Scope (as intended) | Provided patch | Files |
|----|--------------------|----------------|-------|
| **PR 1** | telemetry (`GLIMMER_LOG_REQ`) + `decode_ms` guard + configurable vision reserve | `01-glimmer-per-request-telemetry-decode-guard.patch` (telemetry + guard) **+** the reserve hunk that ships inside `02-…` | `glimmer_main.cpp` (telemetry/guard); reserve lives in `hip/glimmer_vision_hip.cu` |
| **PR 2** | dynamic hipBLAS BF16 vision linear path (`GLIMMER_VISION_HIP_BLAS`) | `02-glimmer-hip-vision-reserve-hipblas-linear.patch` | `glimmer_vision.cpp`, `hip/glimmer_vision_hip.cu`, `glimmer_engine.cu/hpp`, `hip/glimmer_hip_engine.cu`, metal/sycl stubs |
| **PR 3** | Stream2Slot GPU encoder → HIP + Q8_0 mmproj support | `03-glimmer-stream2slot-gpu-encoder-q80.patch` | `glimmer_vision.cpp`, `glimmer_vision.hpp`, `hip/glimmer_vision_hip.cu` |

**Why the vision reserve is bundled with PR 2, not PR 1.** `GLIMMER_VISION_RESERVE_MIB`
configures the **GPU vision encoder's VRAM pre-flight** (`query_free_vram() >= need +
reserve`). It only has a consumer once a GPU vision path exists. Shipping it with the
telemetry patch (PR 1) would add an env var that nothing reads until PR 2 lands — the
"env-var soup" CONTRIBUTING warns against. The clean, coherent unit is therefore
**telemetry/decode-guard (PR 1 = patch 01)** vs **the GPU vision path incl. its reserve
(PR 2 = patch 02)**. The reserve is described under PR 1's intent below, but its code
ships in patch 02. A strict one-patch-per-PR split that isolates the reserve from the
hipBLAS loop is possible (hunk surgery in `glimmer_vision_hip.cu`) but yields an
unverified intermediate state, so it is **not** recommended.

---

## PR 1 — `[Engine] glimmer: per-request stderr telemetry, decode_ms print guard, configurable vision reserve`

*(patch `01`, + telemetry/reserve context; opt-in, default off)*

## Problem and result

The glimmer serve loop emits no per-request timing, so prefill/decode latency on a
custom build can only be read out of band. Separately, the request line can print
`decode_ms = 0` for requests that never decoded (prompt-eval-only or declined), which
reads as a misleading zero-latency decode. This change adds an **opt-in** per-request
stderr telemetry line (`GLIMMER_LOG_REQ=1`) and guards the `decode_ms` field so it is
only printed when decode actually ran. It also introduces the configurable
`GLIMMER_VISION_RESERVE_MIB` knob consumed by the GPU-vision pre-flight (code ships in
the vision-path patch; see the mapping note above).

**Before:** no per-request timing; `decode_ms = 0` printed spuriously.
**After:** with `GLIMMER_LOG_REQ=1`, one stderr line per request with prefill/decode
timing; `decode_ms` omitted when decode did not run; default path (flag off) unchanged.

## Related discussion

n/a — small opt-in observability addition (1 file, +17/−0); no default change, no new
backend. (A scope issue is still advisable if the maintainer prefers it tracked.)

## Scope and cleanroom

Single area: `engine/src/glimmer/glimmer_main.cpp` (the glimmer serve loop). No other
engine touched. Cleanroom: original code, no ggml / llama.cpp / MMQ / MITNC-1.0 —
`python tools/check_no_ggml.py --sources` and `python tools/check_no_mmq.py <binary>`
to be run and confirmed by the submitting human. **AI-assisted draft:** prepared with
an AI coding agent; the human contributor has read every line and ran the checks (the
submitter must confirm before opening).

## Approach

Additive and env-gated: the telemetry line and the `decode_ms` guard only take effect
when `GLIMMER_LOG_REQ` is set, so the default path is byte-for-byte unchanged. No
speculative abstractions, no unrelated cleanup. The `GLIMMER_VISION_RESERVE_MIB` knob
is a plain env read; its consumer (the vision pre-flight) lands with the GPU-vision
path patch.

## Validation

**Passed:**
- HIP `gfx1100` build of the patched tree (`strata-glimmer 0.1.94`, base v0.2.44
  `464a7bde8`), RX 7900 XT / Windows 11 / ROCm HIP 10.2.0: `--version` OK; LLM path
  unchanged — sanity 391 ✓, prefill 19,200 tok @ 986.7 tok/s (baseline 987.3), decode
  600 tok @ 68.7 tok/s (baseline 68.5).
- With `GLIMMER_LOG_REQ=1`: one telemetry line per request; `decode_ms` suppressed for
  a non-decode request.

**Failed:** none observed.

**Not run:** CUDA / SYCL / Metal builds and hardware (this PR's file is
backend-neutral serve-loop code, but the repo rule is to build every touched backend
or stay Draft); `python tools/check` full suite; Golden-36 (n/a — see below).

## Quality and parity

n/a — observability + config only; no model math, kernel, quantization, sampling, or
numerical-precision change. The LLM output path is byte-stable (sanity 391 ✓ and
prefill/decode within run-to-run noise of baseline).

## Limits

Telemetry is stderr-only and opt-in; it is not a metrics exporter. The
`GLIMMER_VISION_RESERVE_MIB` consumer is not in this patch (it ships with the vision
path), so on its own the reserve knob has no effect yet.

---

## PR 2 — `[Engine] glimmer/hip: dynamic hipBLAS BF16 vision linear path`

*(patch `02`, +265/−23 across 7 files; opt-in via `GLIMMER_VISION_HIP_BLAS`)*

## Problem and result

On discrete cards below ~24 GB VRAM, stock Strata runs the Muse-Glimmer ViT encoder's
matmuls on the **CPU** host loop. A 1536×1536 image (T = 4096 vision tokens) encodes in
**~44.8 s** on CPU AVX2. This adds an **opt-in** GPU linear path for the glimmer vision
encoder on AMD HIP: the ViT tower's GEMMs run on-GPU through **dynamically-loaded**
hipBLAS/rocBLAS in BF16, with a configurable VRAM `reserve` honoured by the pre-flight.

**Before:** 1536×1536 encode ≈ 44.8 s (CPU).
**After (opt-in, `GLIMMER_VISION_HIP_BLAS=1`):** ≈ 14.66 s first / 12.11 s re-encode
(same-day; 15.60 s in a live session) — roughly **3× CPU**. Any decline (insufficient
free VRAM, missing hipBLAS export, non-RDNA GPU) falls back to the CPU loop.

## Related discussion

n/a — focused opt-in performance path for one engine (`engine/src/glimmer`), under the
15-file/600-line threshold. A short scope note is advisable since it adds a new GPU
code path; happy to open/track one if the maintainer prefers.

## Scope and cleanroom

Single area: `engine/src/glimmer` (glimmer vision). Files: `hip/glimmer_vision_hip.cu`
(`HipBlasDyn` dynamic loader, `linear_bf16`, `attention_heads`), `glimmer_vision.cpp`
(routing), and the shared `free_vram_mib()` accessor in `glimmer_engine.cu/hpp` +
`hip/glimmer_hip_engine.cu` (real `cudaMemGetInfo` query) with `return 0` stubs in
`metal/` and `sycl/`. No other engine touched. Cleanroom: this is an original HIP port
of the repo's **own** CUDA linear-vision design — no ggml / llama.cpp / MMQ /
MITNC-1.0 (`check_no_ggml.py --sources`, `check_no_mmq.py` to be run/confirmed by the
submitting human). **AI-assisted draft:** prepared with an AI coding agent; the human
contributor has read every line and ran the checks (confirm before opening).

## Approach

Dynamic hipBLAS via `LoadLibraryExA` (no static link / no new build-time dependency),
ordered dependency preload, BF16 GEMMs (`hipblasGemmEx`). A pre-flight reads
`free_vram_mib()` and honours `GLIMMER_VISION_RESERVE_MIB`; on any shortfall or missing
export it declines cleanly to the CPU loop. `GLIMMER_IQ_REPACK` is preserved. The
accessor is added to all four backends so the shared vision code compiles everywhere
(Metal/SYCL return 0 → pre-flight treats it as "unknown" and stays on the safe path).

## Validation

**Passed:**
- HIP `gfx1100` build (base v0.2.44 `464a7bde8`), RX 7900 XT / Windows 11 / ROCm HIP
  10.2.0: `BUILD_OK`, `--version` OK.
- 1536×1536 encode: 14.66 s first / 12.11 s re-encode (same-day reference); 480×640:
  5.67 s first-call. img480 greedy output **byte-identical** to CPU. OCR marker read.
- LLM path unchanged: sanity 391 ✓, prefill 986.7 tok/s (baseline 987.3), decode
  68.7 tok/s (baseline 68.5).
- Exact commands: `tools/rebuild-strata-glimmer.ps1` (cmake gfx1100 + ninja) and the
  bench harness with `--ctx 786432 --prefill-chunk 2048 --image-cache-mib 0`.

**Failed:** none observed.

**Not run:** CUDA / SYCL / Metal **builds** and any non-HIP hardware (touched files
include the CUDA engine + Metal/SYCL stubs — kept Draft per repo rule); `python tools/check`;
Golden-36 and embedding-cosine parity (see below); the official Q8_0 mmproj end-to-end
on this path (Q8_0 staging is completed in PR 3).

## Quality and parity

This changes the **vision encoder's** execution order (BF16 GEMMs on GPU), not the LLM
math. The LLM path is verified byte-stable (sanity 391 ✓; prefill 986.7 ≈ 987.3;
decode 68.7 ≈ 68.5). Vision-path parity: img480 greedy **byte-identical** to CPU,
cold == warm deterministic, OCR marker read on all backends. **Golden-36 (LLM-text
KLD/top-1) was not run** because the LLM math is untouched and verified stable; a
dedicated vision-tower KLD sweep is listed under "Not run" rather than claimed.

## Limits

Phase-1 still ping-pongs activations CPU↔GPU per op (this is what PR 3's Stream2Slot
removes). Q8_0 mmproj weights require host-side dequant (completed in PR 3). Verified
on HIP `gfx1100` only; other AMD archs and other backends untested.

---

## PR 3 — `[Engine] glimmer/vision: Stream2Slot GPU encoder port to HIP + Q8_0 mmproj weight support`

*(patch `03`, +1376/−38 across 3 files; opt-in via `GLIMMER_VISION_GPU_FAST`. **Over the 600-line threshold → requires a linked, scope-approved issue.**)*

## Problem and result

Two limits on AMD HIP glimmer vision:

1. The Phase-1 hipBLAS path still moves activations CPU↔GPU around every op, capping
   the speedup (~14.7 s for a 1536×1536 encode).
2. The upstream **Stream2Slot** encoder (`cuda_vision_encode`) rejects the **official
   Q8_0 mmproj**: its `validate_weight_type` accepts only BF16/F32/F16, while
   `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` stores every matmul weight as Q8_0.

This ports the CUDA **Stream2Slot** design to HIP as `vision_detail::hip_vision_encode`
(opt-in `GLIMMER_VISION_GPU_FAST=1`): the whole ViT tower runs on GPU with 2-slot
double-buffered weight streaming, and adds **Q8_0 mmproj support** by dequantizing
Q8_0→BF16 on the host (parallel, during staging, no persistent cache).

**Before:** 1536×1536 ≈ 14.7 s (Phase 1) / 44.8 s (CPU); official Q8_0 mmproj rejected
by Stream2Slot.
**After (opt-in):** 1536×1536 steady **4.61–4.66 s** — **~9.7× CPU, 2.6–3.4× Phase 1**;
Stream2Slot fired **7/7 encodes, 0 declines**; `vram_free` **597 MiB constant** across
5 vision requests (zero leak); official Q8_0 mmproj accepted.

## Related discussion

**Requires a linked, scope-approved issue** (this PR is +1376/−38, over the repo's
600-line threshold). Open one first: user problem = slow CPU/HIP vision on <24 GB AMD
cards + official Q8_0 mmproj unusable with Stream2Slot; proposed behavior = opt-in
all-GPU HIP encoder + Q8_0 staging; tradeoffs = host dequant cost, transient VRAM,
bimodal encode timing. *(Placeholder — the submitter must link the agreed issue.)*

## Scope and cleanroom

Single area: `engine/src/glimmer` vision. Files: `hip/glimmer_vision_hip.cu`
(`hip_vision_encode`, `DequantPool`, `q80_geometry_ok`, `dequant_q80_to_bf16`,
dynamic `hipblasGemmStridedBatchedEx`), `glimmer_vision.cpp` (routing + decline→
fallback), `glimmer_vision.hpp` (`hip_vision_encode` declaration under
`#if defined(STRATA_GLIMMER_HIP)`). No other engine touched. Cleanroom: an original HIP
port of the repo's **own** CUDA `Stream2Slot` (`glimmer_vision_cuda.cu`) — no ggml /
llama.cpp / MMQ / MITNC-1.0 (`check_no_ggml.py --sources`, `check_no_mmq.py` to be
run/confirmed by the submitting human). **AI-assisted draft:** prepared with an AI
coding agent; the human contributor has read every line and ran the checks (confirm
before opening).

## Approach

Dynamic hipBLAS only (`hipblasGemmStridedBatchedEx` via the shared `HipBlasDyn` loader,
export-verified; requires `ok && set_stream && gemm_sb && ensure_handle()` else decline).
RAII ordering locked: streams → `BlasStreamGuard` (pins the handle to the compute
stream) → buffers/events → `StreamSyncGuard` last. RDNA-aware capability gate
(`cc_major >= 8` or `gcnArchName` ∈ RDNA2/3/3.5/4). Resident mode declines (Stream2Slot
only). Pre-flight `query_free_vram() >= need + reserve`. A locked peak-VRAM block syncs
both streams and frees ~471 MiB of layer scratch before the projector allocates.
**Q8_0 support:** `q80_geometry_ok` + `dequant_q80_to_bf16` dequantize Q8_0→BF16 on the
host in parallel (`DequantPool`, ≤16 threads) during staging — the same math the
Phase-1 loop already did — with no persistent cache. `glimmer_vision.cpp` routes HIP
fast requests here and **falls through to the Phase-1 loop on any decline**; the CUDA
path is unchanged.

**Note for maintainers (CUDA):** the Q8_0 staging support demonstrated here
(`q80_geometry_ok` + `dequant_q80_to_bf16`) addresses a general limitation — upstream
Stream2Slot's `validate_weight_type` rejects the **official Q8_0 mmproj**. Applying the
same staging support to the **CUDA** encoder's `validate_weight_type`/staging path would
let CUDA Stream2Slot accept the official Q8_0 mmproj files too. This HIP port validates
the approach on AMD hardware; the CUDA-side application is a noted follow-up and is
**not** verified on NVIDIA hardware here.

## Validation

**Passed:**
- HIP `gfx1100` build (base v0.2.44 `464a7bde8`), RX 7900 XT / Windows 11 / ROCm HIP
  10.2.0: `BUILD_OK` (incl. `hip/glimmer_vision_hip.cu`), `--version` OK.
- 1536×1536 steady **4.61–4.66 s** (fast mode); Stream2Slot fired **7/7 encodes, 0
  declines, 0 fallbacks**; `transient_layer_buf = 141.0 MiB, persistent = 0.0`.
- **Zero leak:** engine `vram_free` **597 MiB constant across all 5 vision requests**.
- Parity: img480 greedy **byte-identical** to CPU/Phase-1; cold == warm **byte-identical**
  (determinism); OCR marker `STRT-VISION-9341` read on all backends.
- LLM path unchanged: sanity 391 ✓, prefill 986.7 tok/s (baseline 987.3), decode
  68.7 tok/s (baseline 68.5).
- Exact commands: `tools/rebuild-strata-glimmer.ps1`; bench harness with `--ctx 786432
  --prefill-chunk 2048 --image-cache-mib 0` and `GLIMMER_VISION_GPU_FAST=1
  GLIMMER_VISION_HIP_BLAS=1 GLIMMER_VISION_RESERVE_MIB=64 STRATA_WDDM_BUDGET=0`.

**Failed:** none observed.

**Not run:** CUDA / SYCL / Metal **builds** and any non-HIP hardware (the CUDA Stream2Slot
Q8_0 follow-up above is explicitly **not** built/tested here — kept Draft); `python tools/check`;
**Golden-36** and embedding-cosine/max-abs parity (the `--serve` API does not expose the
trace); the root cause of the 4.6 s vs 6.6 s encode-time bimodality (needs
instrumentation); isolated steady-state 480×640 timing.

## Quality and parity

Changes the **vision encoder's** numerics (BF16 strided-batched GEMM ordering + Q8_0→BF16
dequant), not the LLM math. LLM path verified byte-stable (sanity 391 ✓; prefill 986.7 ≈
987.3; decode 68.7 ≈ 68.5). Vision parity: img480 greedy **byte-identical**, cold == warm
**deterministic**, OCR markers read on all backends; img1536/OCR show late-text phrasing
flips on *every* backend pair (BF16 rounding-order chaos at T = 4096) — semantically
equivalent, markers intact. **Golden-36 (LLM-text KLD/top-1) was not run** (LLM math
untouched + verified stable); a dedicated vision-tower KLD sweep is under "Not run"
rather than claimed.

## Limits

Q8_0 dequant is per-encode host work (parallel, **no persistent cache**). Transient VRAM
≈ 141 MiB (2-slot buffers), freed after each encode. **Encode-time bimodality:** 1536²
encodes are deterministically {fast 4.61–4.66 s, slow 6.61–6.74 s}; slow = first-of-shape
(Tensile JIT) or the 2nd back-to-back encode (+~2.0 s fixed); cold == warm (±1%) rules
out warm-up; **cause unconfirmed** (hypothesis: WDDM deferred-reclaim at the ~597 MiB
headroom) — no correctness impact. Verified on HIP `gfx1100` only; Resident mode
declines; Stream2Slot-only on HIP; other AMD archs/backends untested.
