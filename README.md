# Basalt extreme compression research

Mechanical, weight-only compression experiments for DeepSeek-V4.1-Flash-1214. The current candidate is a deterministic **downstream-refined fixed-table PAIR1** codec with full/short trellis searches, variable per-tile rates, and losslessly compressed FP16 scales.

**Status: research code and partial measurements, not a finished model pack.** Four complete experts have been decoded and measured. The current codec has no full-model KLD, top-token agreement, perplexity, memory, or inference-speed result yet.

## Results at a glance

**Current research candidate:** deterministic fixed-table PAIR1 with full/short searches, variable tile rates, guarded downstream state selection, and losslessly compressed scales. Across four complete experts it averages **0.095346 relative MSE**, **0.951135 cosine**, and **1.760067 effective bpw**, including maps, scales, framing, and padding.

Relative MSE is `mean((W - W_hat)^2) / mean(W^2)` against the original weights; lower is better. Cosine is the original/reconstructed weight-vector cosine similarity; higher is better. These are weight metrics, distinct from token-level KLD below.

### Versions and compression levels

| Version | Weights evaluated | Expert bpw ↓ | Relative MSE ↓ | Cosine ↑ | Full-pack GiB |
|---|---|---:|---:|---:|---:|
| **Latest: downstream-refined PAIR1 + compressed scales** | 4 experts, 12 matrices | **1.7600669** | **0.095345901** | **0.951134675** | Not encoded |
| Previous: variable full/short PAIR1 + compressed scales | Same 4 experts | 1.7600669 | 0.095353035 | 0.951130826 | — |
| Previous: variable full/short PAIR1 + raw scales | Same 4 experts | 1.7600684 | 0.095747242 | 0.950923691 | — |
| Compact PAIR1 pack | All routed experts | 1.7600694 | 0.096950472 | 0.950292604 | 318.11 |
| Primary PAIR1 pack | All routed experts | 2.3850694 | 0.041637867 | 0.978960601 | 357.66 |
| FP4ECR fallback pack | All routed experts | 2.4336750 | 0.043132973 | 0.978195411 | 360.74 |

The first three rows are unweighted four-expert means; the full-pack rows measure all routed experts. Pack sizes include other model components and are not directly comparable with STQ packs using a different Engram representation. FP4ECR has only a 256-row quality smoke result, so it is omitted from the 25,600-row comparison below.

### Latest codec: four complete experts

The same fixed rule applies to every expert. Every stream was independently decoded and its exact scales recovered.

| Expert | Relative MSE ↓ | Cosine ↑ | Bytes, all 3 roles | Effective bpw |
|---|---:|---:|---:|---:|
| 12051 | 0.095326632 | 0.951145 | 7,785,975 | 1.7600674 |
| 8298 | 0.095346749 | 0.951135 | 7,785,975 | 1.7600674 |
| 1001 | 0.095310270 | 0.951154 | 7,785,970 | 1.7600663 |
| 7003 | 0.095399955 | 0.951105 | 7,785,971 | 1.7600665 |
| **Mean over four experts** | **0.095345901** | **0.951134675** | — | **1.7600669** |

The table shows downstream-refined whole-expert MSE and mean-role cosine. [The independent four-expert verification](results/datafree-downstream-four-experts.json) recovered exact scales and identical rate maps, representation maps, and byte counts in all twelve roles.

Lossless scale compression reduced MSE by **0.41785%** and **0.40617%** on the original two experts, and **0.39971%** and **0.42312%** on fresh experts 1001 and 7003, at equal or lower accounted size. This is a four-expert weight result, not model-wide quality evidence.

### Alternative algorithms tested

The evaluation scopes differ; each row links to its evidence and should not be read as a uniform full-model bake-off. Values are means over the stated matrices/regions, with rate ranges where configurations differ.

| Algorithm | Evaluation scope | Effective bpw ↓ | Relative MSE ↓ | Cosine ↑ |
|---|---|---:|---:|---:|
| [Custom PAIR1 tables + lossless scales](results/alternative-codec-v2-validation-summary.json) | 6 complete matrices, 2 experts | 1.757060 | 0.096305127 | 0.950630999 |
| [HIGGS-like Gaussian grid, p=3, n=32](results/higgs3-n32-group512.json) | 6 complete matrices, 2 experts | 1.697917 | 0.155054200 | 0.919209339 |
| [LLVQ shell 8, best bounded configurations](results/llvq-shell8-screen.json) | Sampled regions, 2 experts | 1.753125–1.756944 | 0.110873057 | 0.942935928 |
| [LLVQ shell 9 + rANS](results/llvq-shell9-rans-screen.json) | Sampled regions, 2 experts | 1.888867–1.892687 | 0.098587424 | 0.949428047 |
| [Higher-rate entropy trellis, best below cap](results/entropy-trellis-rates-summary.json) | Bounded blocks, 2 experts | 1.736145 | 0.193658138 | 0.898131784 |
| [ECASQ stochastic quantization](results/ecasq-weight-summary.json) | 32,768-weight regions, 2 experts | 1.711914–1.772705* | 0.376116922 | 0.852602121 |
| [zfp, regularized fixed-rate blocks](results/zfp-weight-screen.json) | 6 complete matrices, 2 experts | 1.760069 | 1.188930090 | 0.589579936 |

*The closest bounded ECASQ points include one configuration above the compact cap. Shell-9 rANS expanded its payload and exceeded the cap. Learned tables were rejected against fixed-table PAIR1 after complete accounting. Additional E8/lattice VQ, DCT, RVQ, VQ, and small-autoencoder screens remain in `research/`; none displaced the complete fixed-table leader.

### Existing full-model quality measurements

These are earlier complete packs, **not the latest four-expert candidate**. Each quality result covers 25,600 rows.

| Metric | Compact PAIR1 | Primary PAIR1 | Matched STQ |
|---|---:|---:|---:|
| KLD ↓ | 0.282489 | **0.110962** | 0.200651 |
| Top-1 token agreement ↑ | 84.242% | **90.367%** | 87.043% |
| Perplexity ratio ↓ | 1.144545 | **1.027275** | 1.148608 |
| Decode / prefill / overall, tok/s | 71.7 / 198.6 / 74.3 | 34.6 / 80.8 / 38.3 | 69.4 / 171.1 / 73.7 |
| SSD spill | 0 | 920 experts / 9.0 GiB | 0 |

Both compact packs had zero SSD spill in the 120 GiB test. Primary PAIR1 spilled under the requested RAM reserve. STQ leads the compact comparison on KLD and top-token agreement; compact PAIR1 has a slightly lower PPL ratio. Benchmark and fixed-placement conditions differ, so the speed rows are descriptive rather than a speed ranking. See the [compact evidence](results/compact-codec-comparison.json) and [paired quality results](results/kld-stq-1.75-vs-pair1-compact.json).

**The latest candidate has no full-model KLD, top-token agreement, perplexity, memory, or inference-speed measurement yet.** The requested 192 GB and 128 GB system tiers remain unfinished.

### Downstream weighting result

Downstream weighting is now a measured four-expert candidate. Gate/up channel importance is derived from the down matrix's normalized column mean-square, with a 0.1 floor; down uses the original-weight objective. A guarded full/short state pass improves the proxy only when original-weight MSE does not worsen and the serialized byte count stays identical. The guard compares both baseline and candidate in unweighted original-weight space; **9 focused tests pass**.

| Expert | Synthetic expert-output MSE change ↓ | Output cosine, baseline → candidate |
|---|---:|---:|
| 12051 | **−0.011237%** | 0.857661017 → 0.857678810 |
| 8298 | **−0.050283%** | 0.861900712 → 0.861977989 |
| 1001 | **−0.106874%** | 0.861061640 → 0.861222177 |
| 7003 | **−0.025355%** | 0.859199303 → 0.859238211 |
| **Mean** | **−0.048437%** | — |

Every expert improves output MSE and cosine; every role has non-worsening original-weight MSE and identical bytes. On expert 7003, the guard correctly retains the original gate/up streams. A gate/up-only variant had a smaller average gain on the original two experts, 0.0275% versus 0.0308% for all-role downstream selection.

This is a weight-derived linearized proxy. Generated inputs are used only for evaluation, not to choose states; no real activations or text are used. No model-wide KLD benefit has been measured yet.

The optional CUDA encoder refinement hook reproduces the validated expert-12051 gate stream **byte-for-byte**, including its exact scale payload. A one-byte reproduction difference was traced to the zlib representation of identical FP16 scales; preserving and validating that payload resolved it. See the [integration record](results/downstream-encoder-integration-cuda.json).

### Full-model MSE/cosine ablation

A separate full-model experiment uses the older fixed-**n=28 PAIR1** layout for faster encoding. Starting from the existing compact MSE-oriented pack, it chooses between full and shortened trellis states per tile using **normalized-tile relative MSE + 1.0 × (1 − cosine)**. Rates, raw FP16 scales, packing layout, Engram, and every other model component stay unchanged. The objective is fixed before KLD evaluation and uses no activation or text calibration.

| Pilot expert | MSE, baseline → cosine variant | Mean-role cosine, baseline → cosine variant |
|---|---:|---:|
| 0 | 0.096919033 → 0.096194421 | 0.950306679 → 0.950688188 |
| 1 | 0.096926694 → 0.096188065 | 0.950302234 → 0.950690703 |

The complete run covers all **15,360 experts**, with independently checked baseline states/scales, native bit packing, resume checkpoints, and final section-hash verification. Full and shortened GPU searches overlap each other, and the next expert's normalization/search is prefetched while the current expert is scored and packed. A real-expert comparison preserved the exact stream hash and reduced encoding time from **9.65s to 7.29s** with overlap (**1.32×**). The first 16-expert pipeline batches took **5.09s/expert with four workers** and **3.62s/expert with two workers**, including startup; the full run uses two. See the [overlap evidence](results/pair1-cosine-overlap-pilot.json), [next-expert pipeline check](results/pair1-cosine-pipeline-pilot.json), and [worker-scaling record](results/pair1-cosine-worker-scaling.json).

Normalized MSE/cosine selection also runs on CUDA, with exact selected states, reconstructed tiles, and normalized objective values on a real gate. Cached baseline metrics and the native inverse transform reduce selection and metric time from **1.358s to 0.142s** in the measured comparison. See the [GPU-scoring pilot](results/pair1-cosine-gpu-score-pilot.json).

**Encoding is currently running; full-model KLD, top-1, PPL, memory, and speed are not yet measured.** The quality run is chained to start after a valid complete pack exists. See the [normalized-objective pilot](results/pair1-normalized-cosine-pilot.json), [five-expert pilot](results/pair1-cosine-five-expert-pilot.json), and [full-model encoder](research/pair1_cosine_pack.py).

## How the codec works

- Normalize matrix rows and columns using FP16 row/column scales; the inverse transform uses two Hadamard transforms.
- Split each normalized matrix into 16 × 16 tiles. Fixed two-weight PAIR1 trellises encode each tile with two paired decisions per weight.
- Search both full and shortened encodings. Exact original-weight error guides per-tile rate selection from **24, 26, 28, 30, or 32 stored words per tile**, plus the full/short representation choice.
- Allocate those choices under a hard byte cap using original-weight MSE. Every expert follows the same deterministic rule: no text, activations, router data, Hessian/Fisher information, or task-loss calibration.
- Apply guarded downstream weighting to full/short state choices without changing rates, representation maps, scales, or bytes. Reject any selection that worsens original-weight MSE.
- Entropy-code the rate and representation maps. Losslessly compress the exact FP16 scales with zlib and charge every byte.
- Preserve native Engram and non-routed components. This work does not quantize Engram.

See [research status](docs/research-status.md) for rejected alternatives, decoder benchmarks, reproducibility, and open issues.

## Repository layout

- `research/`: codec implementations, synthetic and weight-only experiments, native-encoder tooling, and unit tests.
- `results/`: selected machine-readable evidence; binary streams are deliberately omitted.
- `basalt/`: Basalt source snapshot with the additive `VPAIR001` reader and variable-rate CPU row decoder. Upstream is [jesdga95/basalt](https://github.com/jesdga95/basalt), based on commit `dad7f0b964a892c54079ace1c47199533bf774bf`. Its license and third-party notices are preserved.
- `docs/research-status.md`: interpretation, limitations, and next measurements.

Source models:

- [Original DeepSeek-V4.1-Flash-1214-Basalt](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1214-Basalt)
- [STQ comparison model](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt)

The large model artifacts and compressed streams are not included. The original model is required to reproduce weight experiments; use `--model` to select its `.basalt` file in scripts that expose that argument. No activation-calibration dataset is needed by the selected codec.

## Verification and reproducibility

The staged source was configured and its two relevant Basalt targets were rebuilt and passed:

```sh
cmake --preset release --fresh -DBASALT_MODELS=deepseek41 -DBUILD_TESTING=ON
cmake --build --preset release --target vpair_rows_test stq_pair1_parity --parallel 16
ctest --test-dir build --output-on-failure --parallel 1 -R '^(vpair_rows_test|stq_pair1_parity)$'
```

Run those commands in `basalt/`. The separate working-source research suite previously reported 177 passed, one skipped, and 175 subtests passed. The newer focused checks reported **10 downstream-proxy tests, 2 combined-codec tests, 4 cosine-objective tests, 3 scheduler tests, and 2 CUDA-scorer tests passed** on the working source. The complete research suite has **not** been revalidated on this public snapshot: optional helper libraries and private model/stream fixtures are needed for all of its tests.

Core research helpers can be built with CMake:

```sh
cmake -S research -B build/research -DCMAKE_BUILD_TYPE=Release
cmake --build build/research --parallel 8
python3 -m unittest discover -s research -p 'test*.py'
```

These helpers require a C++17 compiler, CBLAS, and a CUDA compiler targeting sm_120. The CPU full-search helpers use x86 feature flags through `-march=native`. The upstream STQ helper additionally requires Zig and can be built from `research/stq_cpu/` using `zig build --release=fast`. One binary-fixture test skips when its private streams are absent; other exploratory scripts may require their generated artifacts or external zfp checkout. Basalt's Python dependencies are pinned in `basalt/pyproject.toml` and `basalt/uv.lock`.

A unit-test pass does not establish full-model quality or cross-environment encoder bit identity. The numerical-backend discrepancy is documented in [research status](docs/research-status.md#encoding-throughput-and-parity).

## License

Research code and documentation in this repository are MIT licensed; see [LICENSE](LICENSE). The bundled Basalt code remains under [basalt/LICENSE](basalt/LICENSE) and [basalt/THIRD_PARTY_LICENSES](basalt/THIRD_PARTY_LICENSES). Third-party source attributions under `research/stq_cpu/` are retained.
