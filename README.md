# strata-glimmer — GPU vision on AMD RX 7900 XT (gfx1100), custom HIP engine build

A custom Windows build of the Strata **`strata-glimmer`** engine that moves the
Muse-Glimmer-1.5-30B **vision (ViT) encoder from CPU to GPU** on AMD RDNA3
(`gfx1100`), through the ROCm HIP backend.

This bundle is **source-only**: clean patches, documentation, and a helper build
script. It contains **no binaries, no `.rocm-win` toolchain, and no models**.

> **Status:** unofficial, community hardware build. Every number below was measured
> by the author on the single hardware setup described here; nothing is extrapolated.
> See [Limitations](#limitations--caveats-honest) for what was *not* tested.

---

## What this does

Stock Strata runs the glimmer vision encoder on **CPU** for discrete cards below
~24 GB VRAM (the encoder + mmproj working set does not fit beside the LLM's). This
build adds an **opt-in** GPU vision path in three layers, each gated by an
environment variable. The default path is unchanged, and any decline (not enough
free VRAM, a missing hipBLAS export, a non-RDNA GPU) falls back cleanly to the
previous layer.

| # | Feature | Env gate | What it does |
|---|---------|----------|--------------|
| 1 | Per-request telemetry + decode guard | `GLIMMER_LOG_REQ` | Optional per-request stderr timing line; guards against printing `decode_ms == 0` when decode did not actually run. |
| 2 | Dynamic hipBLAS BF16 vision linear path | `GLIMMER_VISION_HIP_BLAS` | Runs the ViT tower's matmuls on GPU via dynamically-loaded hipBLAS/rocBLAS (BF16) instead of the CPU host loop. Phase 1 still ping-pongs activations CPU↔GPU per op. Adds a configurable VRAM `reserve` (`GLIMMER_VISION_RESERVE_MIB`) honoured by the pre-flight. |
| 3 | **Stream2Slot** all-GPU BF16 encoder + Q8_0 mmproj support | `GLIMMER_VISION_GPU_FAST` | Ports the CUDA `Stream2Slot` design to HIP: the whole ViT tower runs on GPU with 2-slot double-buffered weight streaming, removing Phase-1's per-op ping-pong. Adds **Q8_0 mmproj** support (the official mmproj is Q8_0; Stream2Slot consumes BF16) via parallel host-side dequant during staging. |

A shared-engine `free_vram_mib()` accessor is added to all four backends (real
`cudaMemGetInfo` query on CUDA + HIP; `return 0` stubs on Metal/SYCL) so the vision
pre-flight can read free VRAM.

---

## Hardware & software context

- **GPU:** AMD Radeon **RX 7900 XT** (`gfx1100`, RDNA3), 20 GB VRAM — an **isolated
  compute GPU** dedicated to inference (no display workload sharing it).
- **OS:** Windows 11.
- **Backend:** ROCm HIP (TheRock wheels, ROCm `10.2.0a20260930`), compiled for
  **gfx1100 only** with dynamic hipBLAS/rocBLAS/hipBLASLt.
- **Model:** Muse-Glimmer-1.5-30B (GSQ-RCO-IQ3_S) + DFlash drafter + the official
  **Q8_0** mmproj (`mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`).
- **Serving flags:** `--ctx 786432 --prefill-chunk 2048 --kv q8_0 --kv-swa fp16
  --parallel 1 --fast-exp2 --draft-k 8 --vision-mode gpu --mmproj-ram 0 --cpu-ffn 0`.

---

## Benchmarks (measured, same-day, clean GPU window)

Image cache was disabled (`--image-cache-mib 0`) so cold/warm are genuine re-encodes
(0 cache hits observed). All numbers are from the RX 7900 XT above, engine
`0.1.94`, `ctx=786432`, `prefill-chunk=2048`.

### 1536×1536 image encode (T = 4096 vision tokens)

| Backend | Encode time | vs CPU |
|---|---|---|
| CPU AVX2 (stock default under ~24 GB) | 44.72 – 44.82 s | 1× |
| Phase 1 — hipBLAS linear loop | 14.66 s first / 12.11 s re-encode (same-day); 15.60 s in the owner's live session | ~3× |
| **Phase 2 — Stream2Slot (steady / fast mode)** | **4.61 – 4.66 s** | **~9.7×** (2.6–3.4× vs Phase 1) |
| Phase 2 — Stream2Slot (slow mode: first-of-shape, or 2nd back-to-back encode) | 6.61 – 6.74 s | ~6.7× |

### 480×640 image encode (T = 1564)

| Backend | Time |
|---|---|
| CPU AVX2 | 14.83 s |
| Phase 1 hipBLAS | 5.67 s (first call) |
| Phase 2 Stream2Slot | 8.93 s (first call, **includes one-time init**: 10 kernel modules + strided-batched Tensile JIT + pinned buffers) |

### VRAM, activation, correctness, and the untouched LLM path

- **Zero leak:** engine-reported `vram_free` stayed at **597 MiB constant across all
  5 consecutive vision requests** (every transient buffer is returned).
- **Transient footprint:** `transient_layer_buf = 141.0 MiB, persistent = 0.0` on all
  7 encodes (2-slot weight streaming).
- **Activation:** Stream2Slot fired on **7/7 encodes, 0 declines, 0 fallbacks**.
- **Parity:** img480 greedy output is **byte-identical** across CPU / Phase 1 /
  Phase 2. img1536 / OCR show late-text phrasing flips on *every* backend pair
  (BF16 rounding-order chaos at T = 4096) — all backends read the OCR marker
  `STRT-VISION-9341`. Cold == warm outputs are byte-identical (determinism).
- **LLM path unchanged:** sanity 391 ✓, prefill 19,200 tok @ **986.7 tok/s**
  (baseline 987.3), decode 600 tok @ **68.7 tok/s** (baseline 68.5).
- **OS VRAM peak** (3 s sampler): Dedicated 20,408 MiB / Shared 3,159 MiB. The
  ~+375–430 MiB Dedicated settle after big-image encodes appears on **both** GPU
  paths → pre-existing WDDM/driver behaviour, not a regression of this build.

---

## Limitations & caveats (honest)

- **Q8_0 mmproj needs host-side dequant.** The official mmproj stores every matmul
  weight as **Q8_0**; Stream2Slot consumes **BF16**. This build dequantizes
  Q8_0→BF16 on the **host, in parallel** (`DequantPool`, capped at 16 threads) inside
  the staging path, with **no persistent cache** — the same math the Phase-1 loop
  already performed before its GPU GEMMs. The dequant is per-encode (host CPU work +
  staging latency), not amortized.
- **Transient VRAM ≈ 141 MiB** (2-slot weight buffers), freed after each encode. A
  locked peak-VRAM reset block syncs both streams and frees ~471 MiB of layer scratch
  before the projector allocates (~190 MiB) → computed peak ≈ 487 MiB instead of
  ≈ 677 MiB overlapped.
- **4.6 s vs 6.6 s bimodality (cause UNCONFIRMED).** 1536×1536 encodes are
  deterministically bimodal: **fast 4.61–4.66 s** (steady state) vs **slow
  6.61–6.74 s**. Slow mode = the *first* encode of a given shape (Tensile JIT) or the
  *2nd back-to-back* encode within a request (+~2.0 s fixed). Cold vs warm are
  identical (±1%) → not a warm-up artifact. Hypothesis (unconfirmed, needs
  instrumentation): WDDM deferred-reclaim contention at the tight ~597 MiB headroom.
  **No correctness impact.** A single steady-state encode is 4.6 s.
- **`decode_ms` guard.** The telemetry prints `decode_ms` only when decode actually
  ran, so prompt-eval-only or declined requests never emit a misleading
  `decode_ms = 0` line.
- **Parity evidence is behavioural, not embedding-level.** Embedding cosine /
  max-abs-diff are **not computable via the `--serve` API** (the trace is not
  exposed). Parity rests on byte-identical greedy decoding (img480), cold == warm
  determinism, and OCR-marker reads across all backends.
- **OS VRAM counters sample at 3 s** → transient peaks are approximate. The
  engine-internal `vram_free` constancy (597 MiB × 5 requests) is the authoritative
  zero-leak evidence.
- **480×640 steady-state isolated timing was not captured** (it ran once as
  Phase-2's first call = 8.93 s including one-time init).
- **Benchmarks ran with the image cache disabled** per the testing guardrail; the
  live install config keeps the default 512 MiB cache.
- **Only HIP `gfx1100` was built and run on real hardware.** The CUDA, SYCL, and
  Metal backends were **not** built or tested here. The patch's changes to those
  files are limited to the `free_vram_mib()` accessor (CUDA: real query; Metal/SYCL:
  `return 0` stub) and a HIP-gated declaration, but those paths are unverified on
  other hardware/backends.
- **Custom, unsigned build.** Replacing the exe inside a Strata-managed engine dir
  trips the signed-manifest integrity check — see [Installing](#installing--the-integrity-check-caveat).

---

## Building from source

### Prerequisites
- Windows 11 + an AMD `gfx1100` card (RX 7900 XT) and the latest Adrenalin driver.
- Visual Studio 2022 with the MSVC C++ toolchain (`vcvars64.bat`).
- CMake + Ninja on `PATH`.
- A ROCm HIP SDK for Windows (TheRock wheels): the SDK root that contains
  `lib\llvm\bin\clang++.exe`.

### Steps
```sh
git clone https://github.com/Niko1221/Strata
cd Strata
git checkout v0.2.44          # glimmer sources are identical across v0.2.42..v0.44
git apply <bundle>/patches/glimmer-gfx1100-vision-log-v0.2.44.patch
# build + pack (auto-detects ROCm at .rocm-win\... , or pass -RocmRoot):
pwsh -NoProfile -ExecutionPolicy Bypass -File <bundle>/tools/rebuild-strata-glimmer.ps1
```

`tools/rebuild-strata-glimmer.ps1` configures + builds `strata-glimmer.exe` for
gfx1100, packs `dist\glimmer-gfx1100\` (exe + the ROCm runtime closure: hipBLAS /
rocBLAS / hipBLASLt DLLs, the gfx1100 kernel libraries, the kpack BLAS archive, and
the MSVC runtime), then verifies `--version`. It writes only inside the repo's
`build/` and `dist/` folders, needs no admin rights, and never touches a running
Strata install. See upstream `docs/AMD_HIP.md` for the full ROCm-on-Windows setup.

---

## Enabling the GPU vision path

The engine reads these environment variables (set them in the process environment,
or in the Strata run-config `"env"` block — a recognised, validated key):

| Variable | Effect |
|---|---|
| `GLIMMER_VISION_GPU_FAST=1` | Enable the Stream2Slot all-GPU encoder (Phase 2). Falls back to the Phase-1 loop on any decline. |
| `GLIMMER_VISION_HIP_BLAS=1` | Enable the dynamic hipBLAS BF16 linear path (Phase 1). |
| `GLIMMER_VISION_RESERVE_MIB=<n>` | VRAM (MiB) reserved before the vision pre-flight. |
| `GLIMMER_LOG_REQ=1` | Per-request stderr telemetry (+ the `decode_ms` guard). |
| `GLIMMER_IQ_REPACK=0` | IQ repack toggle (Phase-1 feature). |
| `STRATA_WDDM_BUDGET=0` | Report raw free VRAM (not WDDM-budget-clamped) — used for the benchmarks above. |

---

## Installing — the integrity-check caveat

Strata signs every managed engine with an `engine-component.json` **SHA-256 manifest
of its files**. Replacing `strata-glimmer.exe` inside
`…\components\shapes\glimmer\engine\0.1.94-windows-x86_64-hip\` therefore **fails
that manifest check**: the app flags the entry *"Some of this engine's files are
missing or changed, so it can't be started"* and offers **Update engine**, which
re-downloads the stock signed engine and would discard the custom build. (The
`rocm\bin` closure is *not* in the manifest, so it is never checked — only the
manifest-tracked files, chiefly the exe, matter.)

Two safe options:

1. **Leave the managed engine dir pristine; point the run-config at the custom
   build.** Set the model's run-config `"exe"` to the absolute path of your
   `dist\glimmer-gfx1100\strata-glimmer.exe`. Strata resolves a plain-path `exe`
   directly (only `component:` references are manifest-checked) and recognises it as
   glimmer by filename. The managed engine stays healthy and the custom build runs.
   *Caveat:* re-running the model's setup/launch regenerates the run-config and will
   reset a hand-edited `exe` back to `component:strata-glimmer` (the `"env"` block is
   merged/preserved, but `exe` is re-derived).
2. **Accept the integrity flag.** Keep the swapped exe in the engine dir. It works,
   but the app shows the entry as damaged and **Update engine** overwrites it with
   the stock build.

---

## Patch contents & verification

- `patches/glimmer-gfx1100-vision-log-v0.2.44.patch` — **unified** patch
  (9 files, +1651/−54). Verified: applies clean to pristine **v0.2.44** and
  **origin/main** (`git apply --check`, exit 0); reverse-check reproduces the built
  tree exactly.
- `patches/01-…`, `02-…`, `03-…` — the **three-patch stack** (telemetry+decode-guard
  / vision-reserve+hipBLAS / Stream2Slot+Q8_0). Verified: applying `01 → 02 → 03` to
  pristine v0.2.44 reproduces the unified patch with **0 content diffs**.

`engine/src/glimmer/` and `tools/packaging/glimmer/` are byte-identical between
v0.2.42 and v0.2.44, so the patch applies to either base without conflict.

See [`UPSTREAM_PR_DRAFTS.md`](UPSTREAM_PR_DRAFTS.md) for how these changes map to
three upstream pull requests, and the honest separability notes.

---

## License & attribution

Derivative work of [Strata](https://github.com/Niko1221/Strata) by Niko1221 and
contributors. Respect Strata's license and its `CONTRIBUTING.md` / `AGENTS.md` rules
(area-prefixed titles, the verbatim PR template, Draft status for backends not built
here, cleanroom checks) when submitting upstream. All benchmarks and numbers in this
bundle were produced by the author on the hardware described above.

## Third-party licenses

The unmodified bundled components' upstream notices (Strata, ROCm/LLVM/HIP, hipBLAS, rocBLAS, hipBLASLt, rocSOLAR, VC runtime, Zstandard) ship in [`THIRD_PARTY_LICENSES/`](THIRD_PARTY_LICENSES/) and in the release zip's `licenses/` folder.
