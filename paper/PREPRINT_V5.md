# TCPP: Exact Out-of-Core Inference for Large Dense LLMs — and Why Speculative Decoding Cannot Compensate a Slow Memory Hierarchy

**Preprint v5** — Cyril Garrot — 2026-08-27

## Abstract

We present TCPP, a runtime that executes a 27B-parameter dense language
model (Qwen3.8-27B, 52GB BF16, 64 hybrid Gated-DeltaNet/attention layers)
**bit-exactly** on a consumer laptop GPU with 8GB of VRAM, by streaming the
checkpoint layer-by-layer from NVMe. The runtime replicates the eager
attention algorithm op-for-op in a query-chunked form that never
materializes the [T, T] matrix, and is demonstrated hash-identical to the
in-VRAM eager forward at reference sizes; full-model determinism across
processes is proven by hashing every intermediate tensor in three fresh
processes. Batch verification reaches 172 positions/s at K=8192.
We then ask whether speculative decoding can turn this out-of-core runtime
into an interactive-rate system (40 tok/s), and answer experimentally in the
negative: after evaluating an external EAGLE-3 drafter (mean acceptance 2.9
tokens in-language) and a block-diffusion drafter (DFlash, 2.0), measuring
the depth-accuracy curve of intermediate hidden states (≤9% top-1 through
layer 52, 58% at layer 61), and simulating stage-stationary speculative
pipelining (0 committed tokens under realistic cascade), we find that every
drafter family yields 2–9 sequentially accepted tokens per sweep while the
sweep itself is bounded below by ~27.5s of SSD traffic. The resulting ceiling
(~0.3–0.5 tok/s) is a memory-hierarchy bound, not a compute bound: the same
GPU, given resident weights, sustains an estimated ~422 tok/s compute-only.
We conclude that interactive-rate *exact* inference of dense models far
larger than VRAM requires a resident substrate (≥64GB of fast memory), and
release the runtime, its validation harnesses, and the complete negative-
result analysis as open source.

## 1. Introduction

Large dense checkpoints do not fit in consumer VRAM, but they fit on
consumer SSDs. The engineering question this work answers is: **can a 52GB
BF16 model be executed exactly — same greedy argmax, bit for bit — on an
8GB GPU, and how fast can it go?**

The exactness contract is strict: quantization, draft models and rankers may
*propose*, but the final decision must come from the unmodified BF16
weights. We show the contract is satisfiable (§3–4) and then quantify,
with measurements rather than intuition, why the classical accelerant —
speculative decoding — cannot bridge the remaining speed gap on this
substrate (§6–8).

Contributions:
1. A zero-copy out-of-core runtime with bit-exact query-chunked attention
   and proven inter-process determinism for a 27B dense hybrid model on 8GB
   VRAM.
2. A self-contained measurement methodology ("golden harness": hidden
   states and argmax from the same pass) which uncovered a silent dataset
   misalignment that had inflated an entire family of local drafter results.
3. Clean cross-checkpoint, cross-language evaluations of two public
   state-of-the-art drafters (EAGLE-3, DFlash) against an exact BF16 target.
4. The depth–accuracy curve of argmax information in a hybrid 64-layer
   model (signal crystallizes in the last three layers).
5. A simulator-based refutation of speculative pipeline decoding on this
   substrate, and the resulting quantitative statement: the 40 tok/s
   target is bounded by sequential acceptance (≤ ~10 tokens/sweep for every
   family tested) times the sweep floor (~27.5s), i.e. by the memory
   hierarchy — while the GPU itself sustains an estimated ~422 tok/s
   compute-only with resident weights.

## 2. Setting and hardware

Target: Qwen3.8-27B (BF16, 52GB, hidden 5120, 64 layers laid out as 16
blocks of 3×Gated-DeltaNet + 1×full attention; attention layers sit at
i % 4 == 3). Host: RTX 3070 laptop 8GB (sm_86), 32GB RAM, NVMe ~1.6GiB/s
sustained read.

## 3. The runtime

**Zero-copy page index.** The safetensors headers are parsed into a
per-layer page table; weights are never rewritten or repacked. A pipelined
loader (dedicated SSD thread with preadv, dedicated H2D thread on a CUDA
copy stream, double-buffered pinned ring, per-layer CUDA events) overlaps
disk, PCIe and compute. An auto-budget keeps as many layers resident in
anonymous RAM as the host allows (~25 of 64 here), eliminating page-cache
thrash; the lm_head (2.5GB) stays hot in RAM.

**Bit-exact query-chunked attention.** The eager algorithm is replicated
exactly — matmul, scale, additive causal mask, softmax in fp32, cast to
BF16, matmul, transpose — but the *query* axis is chunked (default 1024), so
the [T, T] matrix never materializes. Flash/SDPA kernels are inadmissible:
we measured argmax divergence on 6/10 short prompts. Equivalence of the
chunked form was demonstrated hash-level (SHA256 of the final hidden state)
against eager at K = 2048/4096 for chunk sizes {512, 1024, 2048}; K = 8192
inherits the same code path by construction (an eager reference does not fit
in 8GB at that size).

**Race guards.** Every semaphore in the pipeline is load-bearing: omitting
the `comp_done[i-2]` acquire + `copy_stream.wait_event` pair lets the H2D
copy of layer i overwrite the buffer that layer i−2 is still reading — we
met this failure mode as a corrupted hand-rolled forward and document it as
a hazard.

## 4. Validation

**Determinism gate.** Three fresh processes each hash (SHA256): rotary
cos/sin and causal mask; every parameter of every bound layer (captured at
compute time on the cycling GPU buffers); the input and output hidden state
of each of the 64 layers; and the greedy argmax of 5 prompts. All hashes
identical across processes — no divergence exists to localize.

**Sanity oracle.** A fixed French prompt reproduces its reference argmax
(1725 " est") across every run configuration.

## 5. Performance

| K | wall | positions/s | VRAM peak |
|---|---|---|---|
| 2048 | 33.0s | 62.0 | 2.7GB |
| 4096 | 37.5s | 109.3 | 2.8GB |
| 8192 | 47.5s | 172.4 | 4.1GB |

A C++ variant with four zstd workers and no blocking synchronization
completes a sweep in 20.2s (single-layer-stream), bounding the I/O floor at
~20–27.5s depending on interface.

## 6. Drafter evaluations (exact verifier, honest protocol)

The **golden harness** collects hidden states and the target's argmax from
*the same forward pass* — removing all alignment ambiguity. It exposed that
our earlier local-drafter dataset was internally misaligned: a v5 drafter
scoring 58.8% top-1 on the old data scores 6.3% on freshly collected,
self-consistent data. All v1–v9 results and first-generation ranker numbers
are quarantined.

**EAGLE-3 (VirVen/Qwen3.5-27B-EAGLE3-v2, 1B).** Correct wiring recovered
from the SGLang implementation (aux layers [1, 31, 60] — config ids, not
the README's). Against our exact BF16 target: step-1 acceptance 51.7%
(Russian, in-language) / 12.8% (French); mean acceptance length 2.86 / 1.05.

**DFlash (modal-labs/Qwen3.5-27B-DFlash, 2B block diffusion).** Block of 16
drafted in one pass from 8 fused target layers, verified against the target
lm_head. Step-1 acceptance 58% RU / 39% FR — better than EAGLE-3
cross-language — but degrades faster in-block: mean acceptance 2.04 RU.

Both land 3–4× below their reported numbers (target-matched FP8,
in-language, generated text), and both are *drafter-side* effects: the
checkpoint (3.5-FP8 → 3.8-BF16) and language shifts do not break the
drafters, they depress acceptance.

## 7. Where the argmax signal lives

A zero-training probe (final-norm + target lm_head applied to intermediate
hidden states, freshly collected, self-consistent targets):

| depth | 1 | 10 | 18 | 27 | 35 | 44 | 52 | 61 |
|---|---|---|---|---|---|---|---|---|
| top-1 | 0.4% | 0.4% | 4.5% | 4.3% | 6.1% | 4.9% | 9.2% | **57.9%** |
| top-4 | 8.6% | 8.4% | 8.2% | 7.6% | 8.0% | 7.9% | 16.8% | **81.1%** |

The argmax decision crystallizes in the last three layers. Two consequences:
(i) mid-depth rankers cannot reach the ≥99.9% per-position fidelity that
1900-token sequential survival requires (0.88^1900 ≈ 10⁻⁹⁶); (ii) any
pipeline scheme that drafts from early-stage features drafts noise.

## 8. Speculative pipeline decoding: simulated refutation

A simulator (measured I/O and compute parameters, measured depth–accuracy
curve) evaluates stage-stationary speculative pipelining. Under honest
cascade modeling (a failed wave invalidates everything built on it), staged
admission commits **zero** tokens — early-stage drafts carry ≤9% signal.
Even an upper bound with cascade disabled reaches 2.9 tok/s, 14× below
target. The structural reason is independent of staging: committed tokens
per sweep are the *verified sequential prefix* of the provisional stream,
bounded by ≈ 1/(1−p) for every architecture, with p ≤ 0.9 for all families
measured here and in the literature.

## 9. The bound, stated honestly

40 tok/s requires ≥ 40 × sweep_time committed tokens per sweep. The sweep
is bounded below by the full 44–52GB weight read (~27.5s at 1.6GiB/s);
sequential acceptance is ≤ ~10 tokens/sweep for every family tested
(local, EAGLE-3, DFlash, trees, pipelines). Hence a ceiling of ~0.3–0.5
tok/s exact single-stream on this substrate. This is an empirical
convergence of all realistic families tested, not an impossibility theorem.

Conversely, the GPU is not the wall: with weights assumed resident, the
measured per-node compute implies an estimated compute-only ceiling of
~422 tok/s. Interactive-rate exact inference of a 52GB dense model is
therefore a **memory-placement problem**: it needs ~64GB+ of fast memory
(one large-VRAM accelerator, or multi-GPU with effective capacity and
runtime margin), at which point no speculation is required at all.

## 10. Related work

Speculative decoding (EAGLE-3, block-diffusion drafters, Medusa-family,
lookahead/Jacobi) accelerates compute-bound inference by trading drafts
against verification batches; its acceptance lengths (2–9 tokens) are
empirically incompatible with a ~27.5s sweep floor. Out-of-core and
heterogeneous LLM serving (e.g., KTransformers-style CPU/GPU split) targets
latency under partial residency; MoE serving reaches interactive rates on
small GPUs precisely because only hot experts must be resident — a different
regime from exact dense execution.

## 11. Conclusion

We release (i) a validated exact out-of-core runtime for a 27B dense BF16
model on 8GB VRAM, (ii) the measurement harnesses that make its exactness
claims reproducible, and (iii) a complete, quantified account of why
speculative decoding does not rescue slow memory hierarchies. The positive
framing: exact inference far beyond VRAM *works* — batch workloads at
172 pos/s today — and the path to interactive rates is a resident
substrate, not a better drafter.

## Reproducibility

All scripts (runtime, determinism gate, golden collector, depth probe,
drafter evaluations, SPD simulator), measured result files, and the
reports referenced above ship in the repository. Reference hardware:
RTX 3070 laptop 8GB, 32GB RAM, NVMe.
