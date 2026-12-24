# Basalt extreme compression research

Mechanical, weight-only compression experiments for DeepSeek-V4.1-Flash-1214. The current candidate is a deterministic **fixed-table PAIR1** codec with full/short trellis searches, variable per-tile rates, and losslessly compressed FP16 scales.

**Status: research code and partial measurements, not a finished model pack.** Four complete experts have been decoded and measured. The current codec has no full-model KLD, top-token agreement, perplexity, memory, or inference-speed result yet.

## Results at a glance

**Current research leader:** deterministic fixed-table PAIR1 with full/short searches, variable tile rates, and losslessly compressed scales. Across four complete experts it averages **0.095353 relative MSE**, **0.951131 cosine**, and **1.760067 effective bpw**, including maps, scales, framing, and padding.

Relative MSE is `mean((W - W_hat)^2) / mean(W^2)` against the original weights; lower is better. Cosine is the original/reconstructed weight-vector cosine similarity; higher is better. These are weight metrics, distinct from token-level KLD below.

### Versions and compression levels

| Version | Weights evaluated | Expert bpw ↓ | Relative MSE ↓ | Cosine ↑ | Full-pack GiB |
|---|---|---:|---:|---:|---:|
| **Latest: variable full/short PAIR1 + compressed scales** | 4 experts, 12 matrices | **1.7600669** | **0.095353035** | **0.951130826** | Not encoded |
| Previous: variable full/short PAIR1 + raw scales | Same 4 experts | 1.7600684 | 0.095747242 | 0.950923691 | — |
| Compact PAIR1 pack | All routed experts | 1.7600694 | 0.096950472 | 0.950292604 | 318.11 |
| Primary PAIR1 pack | All routed experts | 2.3850694 | 0.041637867 | 0.978960601 | 357.66 |
| FP4ECR fallback pack | All routed experts | 2.4336750 | 0.043132973 | 0.978195411 | 360.74 |

The first two rows are unweighted four-expert means; the full-pack rows measure all routed experts. Pack sizes include other model components and are not directly comparable with STQ packs using a different Engram representation. FP4ECR has only a 256-row quality smoke result, so it is omitted from the 25,600-row comparison below.

### Latest codec: four complete experts

The same fixed rule applies to every expert. Every stream was independently decoded and its exact scales recovered.

| Expert | Relative MSE ↓ | Cosine ↑ | Bytes, all 3 roles | Effective bpw |
|---|---:|---:|---:|---:|
| 12051 | 0.095331829 | 0.951141 | 7,785,975 | 1.7600674 |
| 8298 | 0.095353909 | 0.951131 | 7,785,975 | 1.7600674 |
| 1001 | 0.095326003 | 0.951146 | 7,785,970 | 1.7600663 |
| 7003 | 0.095400397 | 0.951105 | 7,785,971 | 1.7600665 |
| **Mean over four experts** | **0.095353035** | **0.951130826** | — | **1.7600669** |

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

### Downstream weighting status

Down-projection-derived weighting remains an ablation. It improved bounded **synthetic full-output MSE** by **0.0112%** and **0.0503%** on two experts, with mixed direct-output effects across roles. The guarded implementation requires proxy improvement without worsening original-weight MSE or increasing bytes; its focused test passes, but the complete guarded experiment has not been rerun. It is not integrated into the leader, and no KLD benefit has been measured.

## How the codec works

- Normalize matrix rows and columns using FP16 row/column scales; the inverse transform uses two Hadamard transforms.
- Split each normalized matrix into 16 × 16 tiles. Fixed two-weight PAIR1 trellises encode each tile with two paired decisions per weight.
- Search both full and shortened encodings. Exact original-weight error guides per-tile rate selection from **24, 26, 28, 30, or 32 stored words per tile**, plus the full/short representation choice.
- Allocate those choices under a hard byte cap using original-weight MSE. Every expert follows the same deterministic rule: no text, activations, router data, Hessian/Fisher information, or task-loss calibration.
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

Run those commands in `basalt/`. The separate working-source research suite previously reported 177 passed, one skipped, and 175 subtests passed. The complete research suite has **not** been revalidated on this public snapshot: optional helper libraries and private model/stream fixtures are needed for all of its tests.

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
