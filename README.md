# bimetal

Formerly ParetoQuant-Metal. The Python package and CLI are still named `paretoquant`.

ParetoQuant chooses how many bits to spend on each pair of feed-forward projections,
then checks whether a fused Metal kernel actually beats stock MLX on that shape.
A separate runtime splits a 27B model between two 16 GB Macs over Thunderbolt.

| Experiment | Measured result | Tradeoff |
|---|---|---|
| [Multi-token prediction](results/qwen38-broad-v1/README.md) on Qwen3.8-27B | **1.429×** warm decode throughput and **1.128×** whole-request speed vs. native two-Mac decoding | Five of 18 cases finished more slowly because of prompt processing. |
| [Overlapping prompt processing](results/qwen38-prefill-overlap-v1/suite-noncritical-v1-1792272946165796000/README.md) on the same model | **34.1–39.5%** less time to first token across six long prompts vs. serialized prefill | Short requests took 0.05–0.60% longer. |
| [Mixed precision](#parameter-storage-and-held-out-quality) on Qwen2.5-0.5B and 1.5B | **6.27–6.34%** fewer parameter bytes vs. uniform 4-bit | Perplexity rose **8.9–11.1%** on the WikiText-2 test prefix. |

The two-Mac experiments used unchanged 4-bit weights and two measured pairs per
case. Generated token IDs matched the controls. Each row uses its own baseline.

### Try the allocator on a CPU

From a checkout with Python 3.11+, replay the saved M2 Pro profile using only the
standard library. This solves for precision and backend choices without loading a model.

```sh
python3 -S scripts/sweep_profile.py \
  --profile results/portfolio-sweep-0.5b-v1/source-profile.json \
  --memory-fractions .94 .97 1 --latency-factors 1 \
  --output artifacts/first-sweep
```

Expect four feasible plans and two infeasible budgets. Inspect the choices in
`sweep.json` and the tradeoffs in `frontier.svg`. Use a fresh output directory on reruns.

Run `python3 -S scripts/compare_sweeps.py` to replay both full archived grids.
Reserving space for remaining layers cut candidate counts by **37.43% on 0.5B**
and **22.60% on 1.5B** across feasible rows. All 60 feasibility decisions and
30 exact plans matched. These counts measure [allocator search work](docs/SWEEP.md#replay-both-archives).

[Allocator](src/paretoquant/allocator.py) · [Packed Metal kernel](src/paretoquant/kernels/gate_up_packed.metal) · [Two-Mac runtime and benchmark](benchmarks/qwen38/README.md) · [Apple Silicon setup](#quick-start)

## Two-Mac Qwen3.8-27B workload benchmark

The unchanged Qwen3.8-27B Q4 checkpoint now runs across a 16 GB M2 Pro and 16 GB M4
connected by Thunderbolt. A correctness-checked native-MTP path was compared with
native width-one phased decoding at the same layer placement and group size.

Across **18 authored cases and 84 requests** (72 measured, 12 explicit warmups),
the equal-case geometric-mean speedup was **1.429× warm post-first decode** and
**1.128× complete-request speed**, excluding loading and numerical admission.
Complete requests improved in 13 of 18 cases; five regressed because prefill
cost outweighed decode savings. MTP decode ranged **9.49–11.34 tok/s**; 11 of 36
measured MTP requests were below 10. This is not a universal 10 tok/s floor.

All observed native/MTP output IDs and stop reasons matched, target tensor hashes
were unchanged, and cleanup was verified. Original physical numerical evidence is
combined with a separate independently reviewed action audit; the original 023
transcript verifier itself was not approved. Two repeats per case are descriptive,
not tail-reliability or task-quality proof. A separate opt-in hidden-prefill
follow-up passed physical gates and improved whole-request throughput by 5.57%
on long code and 3.01% on long explanation versus its same-source after control;
short requests were effectively flat. That three-case screen does not replace
the original broad-suite numbers. [Follow-up evidence](results/qwen38-broad-v1/prefill-experiment/README.md).

[Full results and limitations](results/qwen38-broad-v1/README.md) ·
[Runnable benchmark and audit](benchmarks/qwen38/README.md) ·
[Upstream versus project contributions](benchmarks/qwen38/ATTRIBUTION.md)

### Overlapped two-Mac prefill

A bounded overlapped-prefill scheduler (≤2 chunks in flight, 256-token chunks) was
compared with the already-validated serialized hidden-only MTP prefill at the same
placement, weights and kernels. Across **18 cases / 84 requests** (12 warmups + 72
measured, two paired repeats per case), **all six ~1536-token cases met both preset
targets individually**: **34.1–39.5% lower time-to-first-token** and **16.4–20.1%
lower complete-request latency** (median paired ratio per case). 512-token cases
improved 22–26% TTFT; short prompts regressed by 0.05–0.60% in request latency, and
those results are retained. Output IDs/stop reasons matched exactly and strict
numerical/cache gates passed; a final independent audit passed 481/481 checks.
Loaded-model timings only — not cold start, vision or agent readiness.
[Full-suite report](results/qwen38-prefill-overlap-v1/suite-noncritical-v1-1792272946165796000/README.md) ·
[Protocol](results/qwen38-prefill-overlap-v1/PROTOCOL.md)

### Adaptive draft depth with a retuned width-3 verify kernel (opt-in)

A chained second MTP draft is accepted 79.5% of the time given the first (1098/1382),
but 0.81–0.97 on code, math and structured cases and 0.56–0.74 on prose, Spanish and
Chinese ([acceptance](results/qwen38-mtp-depth2-acceptance-v1/README.md)). Adaptive
depth 1/2 (draft the second token only when the head is confident) was first bit-exact
but only 1.015× faster, because width-3 verify cost 228.3 ms/round vs 163.3 ms
([030](results/qwen38-adaptive-mtp-v1/README.md)). Profiling traced most of the M4 cost
to the slot-QMV launch shape; a retuned launch, admitted only if bitwise equal to stock
QMV, cut width-3 verify to 194.4 ms. Across **18 cases × 2 samples**, adaptive vs
single-draft MTP is **1.105× warm decode / 1.059× whole request** (code 1.164×, math
1.210×, structured 1.185×; prose/Spanish/Chinese 1.00–1.05×), with all 72 accelerated
outputs identical to native. Median warm decode: native 7.2, MTP 10.4, adaptive
**11.2 tok/s** (code 12.7). Two samples per case; tau was not tuned on this suite.
[Report](results/qwen38-width3-kernel-v1/README.md)

Negative and comparison results from the same day:
[tensor parallelism rejected](results/tp-allreduce-screen-v1/README.md) (Thunderbolt
all-reduce ~1.0 ms vs ~0.4 ms break-even) ·
[mixed 3/4-bit 27B plan](results/qwen38-mixed-3-4-plan-v1/README.md) (≤1.27× predicted;
synthetic proxy cannot rank layers yet) ·
[same model on an RTX 4070 Laptop 8 GB](results/msi-27b-offload-v1/README.md)
(llama.cpp Q4_K_M with CPU offload: ~3.3 tok/s, ≤3.6 tuned) ·
[placement/group re-tune](results/qwen38-tune-20261105/README.md) (saved 28/36 group-32
profile already at plateau).

Raw rank receipts/logs over 50 MB are published as release assets
([2026-10-17](https://github.com/jjlien06/paretoquant-metal/releases/tag/evidence-raw-2026-10-17),
[2026-11-05](https://github.com/jjlien06/paretoquant-metal/releases/tag/evidence-raw-2026-11-05));
paths and SHA-256 are in the manifests
([1](results/LARGE-RAW-EVIDENCE-MANIFEST.json), [2](results/LARGE-RAW-EVIDENCE-MANIFEST-2026-11-05.json)).

## Single-Mac quantization and decoding

Measured on an Apple M2 Pro with 16 GB unified memory using Qwen2.5-0.5B-Instruct
and Qwen2.5-1.5B-Instruct. Precision allocation and custom-kernel dispatch are separate:
a larger model can benefit from reduced storage while correctly selecting stock execution.

### Parameter storage and held-out quality

| Model | Uniform affine4 MiB | Mixed MiB | Reduction | Mixed gate/up pairs |
|---|---:|---:|---:|---|
| Qwen2.5-0.5B | 265.12 | 248.49 | 6.27% | 16 three-bit, 8 four-bit |
| Qwen2.5-1.5B | 828.31 | 775.81 | 6.34% | 16 three-bit, 12 four-bit |

6-bit is supported and roundtrip-tested, but was not selected in these two plans.
Other eligible model weights remain 4-bit. Bytes include quantization metadata,
not activations, KV cache, or total process memory.

Actual stock-MLX likelihood on the first **16,384 next-token targets of the WikiText-2
raw test export**, window length 512, stride 256:

| Model | FP16 reference PPL | Uniform affine4 PPL | Mixed PPL |
|---|---:|---:|---:|
| Qwen2.5-0.5B | 13.9580 | 16.5769 | 18.4092 |
| Qwen2.5-1.5B | 9.2681 | 10.5778 | 11.5199 |

This is **noncanonical bounded-context test-prefix perplexity**, not full WikiText
benchmark equivalence or task accuracy. The extra storage reduction costs about
11.1% / 8.9% higher PPL versus uniform4; it is not lossless compression.
Dataset revision, exact corpus/token hashes, all 64 scoring-window audits per variant,
and model fingerprints are archived in [`results/quality-wikitext-prefix16384-v1/`](results/quality-wikitext-prefix16384-v1/).
Protocol: [`docs/QUALITY.md`](docs/QUALITY.md).

### Fusion: historical gain, parity rerun, and fresh retuning

The original same-weight replay used 21 paired trials per context and 64 cached decode
steps per trial. Only the gate/up execution backend changed:

| Context | Prompt tokens | Stock tok/s | Fused tok/s | Ratio | Paired bootstrap 95% interval |
|---|---:|---:|---:|---:|---|
| short | 35 | 212.74 | 221.73 | 1.042x | [1.036, 1.057] |
| medium | 109 | 209.88 | 220.22 | 1.049x | [1.039, 1.060] |
| long | 448 | 206.03 | 213.12 | 1.034x | [1.027, 1.048] |

The October 4 release rerun of the same saved weights and legacy dispatch observed
only **1.008–1.009x**, with all paired bootstrap intervals containing 1.0:
short [0.988, 1.024], medium [0.981, 1.022], long [0.994, 1.019].
It therefore **does not establish a reproducible end-to-end fusion speedup**.
Both runs remain visible; raw rerun: [`results/m2pro-paired-release-v4/`](results/m2pro-paired-release-v4/).
On the 1.5B shape, tuning selected zero custom fused pairs: a valid stock fallback,
not a claim that the kernel scales universally.

Fresh retuning on the **unchanged saved weights** checked all 64 captured inputs
per pair and selected 18 fused pairs, rejecting eight numerically invalid launches
across two layers. A subsequent 21-paired-trial replay measured:

| Context | Stock/fused latency ratio | Paired bootstrap 95% interval |
|---|---:|---|
| short | 1.037006x | [1.021699, 1.050716] |
| medium | 1.041444x | [0.999557, 1.054900] |
| long | 1.050541x | [1.034338, 1.065620] |

Short and long intervals exclude parity; medium does not. Retuning restored an
observed benefit on this workload, not a universal or fixed-dispatch guarantee.
[Retuning method](docs/RETUNING.md) · [Exact replay evidence](results/m2pro-paired-retuned-v5/)
· [Measurement ledger](docs/MEASUREMENTS.md).

These are synchronized teacher-forced wall-clock measurements, not GPU-only times or
general speedup guarantees. Token sampling and text rendering are excluded.
The intervals describe sampled trials on this machine, not other models or workloads.

### Compiled full-model decode (opt-in)

An explicit-state compiled decoder adds fixed-shape KV updates and dynamic RoPE
positions without changing the saved weights or precision map. Stock and custom
MLP paths receive identical cache/compilation treatment.

Two separately executed six-path experiments each retained 24 paired trials per
context and 64 teacher-forced decode steps. The later run measured:

| Context | Stock eager tok/s | Fused compiled tok/s | Combined ratio | Paired bootstrap 95% interval |
|---|---:|---:|---:|---|
| short | 207.99 | 267.28 | 1.285094x | [1.267641, 1.301666] |
| medium | 208.43 | 262.83 | 1.261018x | [1.238254, 1.286979] |
| long | 203.15 | 256.51 | 1.262617x | [1.249584, 1.275418] |

Combined throughput increased 26.1–28.5% versus eager stock in this run; versus
our existing retuned eager path, 21.2–22.8%. Custom fusion alone added 6.8–7.7%
over **equally compiled stock**, not the entire combined gain. Native/compiled
32-token autoregressive sequences matched within each backend in all three cases.
The first run's combined ratios were 1.274048x / 1.261557x / 1.236711x and remain
archived. These are warmed teacher-forced decode results: first compilation,
prefill/cache setup, sampling and rendering are excluded. They do not establish
cold-request acceleration or a new engine-comparison result.
[Method and controls](docs/COMPILED_DECODE.md) · [First run](results/m2pro-compiled-paired-v1/)
· [Second run](results/m2pro-compiled-paired-v2/).

A separate **actual autoregressive request** check against native MLX-LM (12 paired
requests/path/context, 64 generated tokens, prefill/sampling/text decoding included,
models already loaded and compiled decoder reused) found much smaller incremental
gains over our existing fused generator: short 1.021511x [1.014905,1.027051],
medium 1.007712x [1.004304,1.011335], long 1.003929x [0.998911,1.006193].
Long includes parity. Combined fused+compiled versus native stock was 1.094577x /
1.081632x / 1.059324x; **the 26–29% cached-decode gain is not real-request speed**.
Native MLX-LM already overlaps token work. Matching its separately processed final
prompt token was necessary to preserve native/compiled tokens within each backend.
[Practical evidence](results/m2pro-compiled-autoregressive-v2/).

### Practical engine comparison

Seven warm sequential-block trials per prompt, 64 actual generated tokens per trial.
Median client wall-clock tokens/second on the 0.5B checkpoint:

| Prompt tokens | ParetoQuant | Stock MLX | vLLM Metal | TensorFlow hybrid graph |
|---:|---:|---:|---:|---:|
| 48 | 295.78 | 261.98 | 232.46 | 10.81 |
| 99 | 278.04 | 257.28 | 217.55 | 10.67 |
| 209 | 257.71 | 236.12 | 194.52 | 10.52 |

Project and stock MLX used identical saved mixed weights; the vLLM server was launched
against that same local checkpoint and its API reported the expected root/context.
This is not an attestation of the server's loaded weight bytes. Serving overhead,
interpreter/library versions, and sequential-block drift differ; this is not isolated
kernel acceleration, CUDA vLLM, or a batching comparison. TensorFlow used native KerasHub
Qwen graph generation, nonquantized FP16, and CPU cache updates with Metal forwards:
not precision-matched and not a generic TensorFlow speedup claim. Earlier Ollama results
used different quantization. Full protocol: [`results/framework-head-to-head-v1/report.md`](results/framework-head-to-head-v1/report.md).

The original executed scripts are archived byte-exactly beside these historical results.
They predate strict manifest/server admission and are evidence only, not recommended
live entry points. Current `spikes/` runners require a bound checkpoint (`--model`)
and reject stale dispatch; server settings not observable through its API are labeled
unverified rather than asserted. See [`docs/MEASUREMENTS.md`](docs/MEASUREMENTS.md).

### Explore the precision/execution Pareto tradeoff

The exact CPU-only sweep evaluated 60 budget/strategy combinations across both sizes.
It distinguishes infeasibility from frontier-cap errors, includes fixed parameter bytes,
and retains every selected precision/backend. Surrogate loss and summed isolated latency
are explicitly not full-model quality and latency measurements.

![0.5B measured-profile budget optima](results/portfolio-sweep-0.5b-v1/frontier.svg)

Open the SVG directly for fraction toggles and per-point loss/selection tooltips.
[1.5B plot](results/portfolio-sweep-1.5b-v1/frontier.svg) · [Sweep protocol](docs/SWEEP.md).

Raw measurements and plans: [`results/`](results/).
The first scalar kernel's slower results are retained, rather than hidden.
The optimized kernel consumes entire packed words/bytes and amortizes scale/bias application.

### Full 32B generation across two 16 GB Macs

On October 5, 2026, pinned **Qwen2.5-32B-Instruct-4bit** completed a genuine
request across the M2 Pro MacBook Pro and an M4 Mac mini over Thunderbolt Bridge.
All 64 original layers ran: 26 on the MacBook and 38 on the mini. Both ranks
returned identical **41 token IDs including EOS**, with exact coverage of the
1,671 checkpoint tensors and agreement on all seven replicated tensor digests.
Owned workers and listeners were verified shut down afterward.

| One cold-process smoke request | Observed result |
|---|---:|
| First-token latency, rank 0 | 56.523 s |
| Full request wall time, rank 0 | 64.878 s |
| Whole-request throughput, including EOS | 0.632 token events/s |
| Remaining 40 token events after the first | 8.355 s; 4.788 events/s |
| Peak MLX allocation, MacBook / mini | 7.492 / 10.569 GiB |
| Supervised trial, including setup/loading/cleanup | 89.179 s |

This demonstrates one full-model completion, **not a distributed speedup, an
automatic 32 GB memory pool, or production reliability**. This standalone spike
uses stock MLX quantized operators with explicit synchronized layers and CPU
handoffs, not the project's custom fusion/compiled decoder. MLX peaks are not
OS residency; no standalone 32B numerical or task-quality control was run.
Earlier failed attempts and their limitations are retained.

[Read the 32B result and exact evidence](results/m2pro-m4-dual-host-phased-32b-v1/README.md)
· [Runner, controls and limitations](spikes/007-dual-host-pipeline/README.md)
· [Preserved failed attempts](results/m2pro-m4-dual-host-32b-attempts-v1/)

#### Warm reuse and opt-in grouped evaluation

Follow-up requests keep the same weights loaded but create fresh KV caches.
Eight-layer local evaluation blocks measured **6.270 post-first token events/s**
versus **5.573** for pooled bracketing per-layer controls: **12.5% observed higher
warmed decode throughput**. The identical 41-event response took **7.41–7.53 s**
in three warm group-8 samples; all 15 requests in the four follow-up full-model
trials matched the original tokens and unchanged tensor digests.

This is a **short-prompt, separate-process bracketed pilot**, not randomized paired
significance, a universal speedup, or a comparison with a single-host/native engine.
Use `--execution phased --eval-group-size 8`; default remains 1. Only scheduling
changes: the operators and packed weights stay stock. Cold first-use latency is
still large; reuse and grouping must not be conflated.

The existing custom fusion was also screened on real 32B layer-0 weights on both
GPUs. Gate/up latency improved only about 3%, below the preset 5% selection margin;
all full-MLP fused candidates failed the preset parity tolerance on two inputs.
They were rejected, not integrated or relabeled as a full-model win.

[Grouped 32B measurements and controls](results/m2pro-m4-dual-host-grouped-32b-v1/README.md)
· [Actual-weight negative kernel screen](results/m2pro-m4-32b-kernel-screen-v1/README.md)

## Quick start

Use native arm64 Python on an Apple Silicon Mac. Dependencies are locked in `uv.lock`.

```sh
uv sync --frozen --extra dev
uv run paretoquant doctor
uv run pytest -q
uv run ruff check src tests
```

`doctor` must show an Apple Silicon Metal device. Do not use an Intel/Rosetta interpreter.
CPU allocator/statistics tests can run without MLX; Metal-dependent tests skip when unavailable.
GitHub CPU CI is verified on Ubuntu with Python 3.11 and 3.13 (tests, lint, distribution build).
Metal execution and real-checkpoint inference are separately verified locally on the M2 Pro.

### Download a small full-precision reference

Check RAM, swap, and disk before downloading. The verified reference weight file is
988,097,824 bytes, plus tokenizer/configuration files. The pipeline currently needs the
unquantized reference to fit during calibration; it is not a layer-sharded converter.

```sh
uv run hf download Qwen/Qwen2.5-0.5B-Instruct \
  --local-dir models/qwen2.5-0.5b-instruct \
  --include '*.json' '*.safetensors' merges.txt vocab.json LICENSE README.md
```

Verified source weight SHA-256:
`fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`

The CLI accepts local directories only and does not enable remote model code.

### Reproduce mixed precision and ablations

```sh
uv run paretoquant run \
  --model models/qwen2.5-0.5b-instruct \
  --output artifacts/my-mixed-run \
  --memory-budget-mib 249.21 --latency-factor 1.15 \
  --profile-repeats 30 --decode-steps 48 --decode-repeats 7 \
  --max-states 20000
```

The output directory must be new or empty. The command writes:

- `profile.json`: actual parameter bytes, calibration error, raw kernel tuning/validation samples.
- `plans.json`: exact solutions to the supplied surrogate-cost allocation problem.
- `results.json` / `report.md`: held-out smoke NLL, model timings, environment, and limitations.
- `model/`: runnable packed weights, per-module precision config, tokenizer, and dispatch manifest.

A tight or impossible budget fails explicitly. Frontier overflow raises an error rather than
silently claiming an approximate solution is exact.
`--latency-factor` constrains the sum of isolated gate/up timings, not full-model latency.

### Generate from the saved model

```sh
uv run paretoquant generate --model artifacts/my-mixed-run/model \
  --prompt 'Explain why a mutex prevents a data race.' --max-tokens 64
uv run paretoquant generate --model artifacts/my-mixed-run/model \
  --prompt 'Explain why a mutex prevents a data race.' --max-tokens 64 --stock
# Optional full-model compiled decode; cold compilation is not a speed guarantee:
uv run paretoquant generate --model artifacts/my-mixed-run/model \
  --prompt 'Explain why a mutex prevents a data race.' --max-tokens 64 --compiled
```

The runtime falls back to stock execution for multi-token prefill and unsupported decode
input dtypes. Saved performance dispatch is used only when hardware/runtime metadata and SHA-256
bindings for every weight shard, configuration, and shipped kernel match. Invalid,
changed, or legacy-v1 manifests fall back explicitly to stock generation; replay
fails closed. Seals detect changes, not authorship or benchmark freshness.

Migrate an existing legacy saved model without modifying the original:

```sh
uv run paretoquant seal --model artifacts/m2pro-mixed-v2/model \
  --output artifacts/my-sealed-model
```

Sealing preserves the original profile metadata and records that no new profiling
was performed. The output must be a new directory outside the source.

### Run the larger-model experiment with bounded residency

After separately downloading the pinned Qwen2.5-1.5B reference (source revision and
weight hash are in `results/m2pro-1.5b-mixed-v2/`):

```sh
uv run python scripts/run_scaling.py profile \
  --model models/qwen2.5-1.5b-instruct --output artifacts/my-1.5b-profile \
  --profile-repeats 20
uv run python scripts/run_scaling.py evaluate \
  --model models/qwen2.5-1.5b-instruct --profile artifacts/my-1.5b-profile/profile.json \
  --output artifacts/my-1.5b-run --memory-fraction .94 --latency-factor 1.15 \
  --decode-steps 64 --repeats 15
```

The runner evaluates and releases one variant at a time, stores runnable uniform4
and mixed checkpoints, and verifies constructed storage against profiled byte costs.
Its variant timing blocks are not paired trials; zero selected fused pairs is valid.
This still requires the full unquantized reference to fit during calibration.

### Isolate the fusion contribution

```sh
uv run paretoquant replay --model artifacts/my-mixed-run/model \
  --output artifacts/my-paired-replay --decode-steps 64 --repeats 21
```

Replay loads two copies of the same saved precision map, alternates stock/fused timing,
checks real cached logits, retains every latency sample, and computes paired bootstrap intervals.

## Retune an existing precision map

```sh
uv run python scripts/retune_model.py --model artifacts/my-sealed-model \
  --output artifacts/my-retuned-model --repeats 20 --warmup 3 --min-improvement .05
uv run paretoquant replay --model artifacts/my-retuned-model/model \
  --output artifacts/my-retuned-replay --decode-steps 64 --repeats 21
```

Retuning copies payloads byte-for-byte, ignores stale dispatch, validates every launch
on all captured rows, and writes a fresh bound manifest. It changes execution choices,
not precision or weights. Pair-level wins still require the separate full-model replay.

## Implementation

- `allocator.py`: multiple-choice Pareto-frontier allocation under actual byte and latency budgets.
- `pipeline.py`: real layer-input capture, joint gate/up error estimation, measured candidate costs.
- `kernels/gate_up_packed.metal`: fused 3/4/6-bit affine decode with SIMD reductions and in-kernel activation.
- `metal.py`: validated packed-weight API; compiled stock and fused timing paths.
- `runtime.py`: named-module installation, prefill fallback, and execution counters.
- `evaluation.py` / `statistics.py`: held-out text NLL, fixed-token decode, and paired uncertainty estimates.
- `cli.py`: complete local-model experiment, serialization/reload, and replay commands.

Both isolated benchmark paths are compiled; the fused backend is admitted only after numerical
validation and a fresh timing split exceeds a 5% heuristic margin. That margin is not a
statistical significance test. End-to-end replay checks whether local gains survive integration.

[Design and interpretation](docs/DESIGN.md) · [Measurement ledger](docs/MEASUREMENTS.md)

## Scope and next experiments

This version demonstrates the complete path on two real Qwen2.5 model sizes. It does not yet:

- Calibrate a reference too large to fit by loading one layer/shard at a time.
- Allocate attention/down-projection precision or optimize KV-cache storage.
- Establish task accuracy on standard coding/reasoning benchmarks.
- Demonstrate 7B/14B/24B performance or beat llama.cpp.
- Provide GPU counter traces proving which part of the gain comes from kernel execution
  versus reduced host dispatch. The measured end-to-end backend gain includes both.

Those are explicit scaling/research milestones, not implied capabilities.
This code is a portfolio systems project, not a supported general-purpose inference framework.

## License and dependencies

Original project code is MIT licensed. MLX, MLX-LM, and pretrained model weights remain
under their upstream licenses; pretrained weights are not committed or included in the wheel.
