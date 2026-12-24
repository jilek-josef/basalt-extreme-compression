# Basalt extreme compression research

Mechanical, weight-only compression experiments for DeepSeek-V4.1-Flash-1214. The current candidate is a deterministic **fixed-table PAIR1** codec with full/short trellis searches, variable per-tile rates, and losslessly compressed FP16 scales.

**Status: research code and partial measurements, not a finished model pack.** Four complete experts have been decoded and measured. The current codec has no full-model KLD, top-token agreement, perplexity, memory, or inference-speed result yet.

## Headline results

The same fixed encoding rule was applied to each expert. Each stream includes its trellis states, entropy-coded rate and representation maps, compressed scales, framing, and padding. Relative MSE is `mean((W - W_hat)^2) / mean(W^2)`, measured against the original weights.

| Expert | Relative MSE | Cosine | Bytes, all 3 roles | Effective bpw |
|---|---:|---:|---:|---:|
| 12051 | 0.095331829 | 0.951141 | 7,785,975 | 1.7600674 |
| 8298 | 0.095353909 | 0.951131 | 7,785,975 | 1.7600674 |
| 1001 | 0.095326003 | 0.951146 | 7,785,970 | 1.7600663 |
| 7003 | 0.095400397 | 0.951105 | 7,785,971 | 1.7600665 |

These are four-expert weight results, not a model-wide distortion claim. Lossless scale compression recovered bytes for a modest reduction in MSE: 0.41785% and 0.40617% on the original two experts, and 0.39971% and 0.42312% on fresh experts 1001 and 7003. Every role improved over its raw-scale combined baseline at equal or lower accounted size.

### Existing full-model comparison

These measurements are from earlier complete packs, **not from the four-expert candidate above**.

| Metric | Compact PAIR1 | Matched STQ |
|---|---:|---:|
| KLD, lower is better | 0.282489 | **0.200651** |
| Top-1 token agreement, higher is better | 84.242% | **87.043%** |
| Perplexity ratio, lower is better | **1.144545** | 1.148608 |
| Decode / prefill / overall, tok/s | 71.7 / 198.6 / 74.3 | 69.4 / 171.1 / 73.7 |
| SSD spill in the 120 GiB test | 0 | 0 |

Compact PAIR1's full-model relative weight MSE was 0.09695. STQ leads KLD and top-token agreement. A separate higher-rate PAIR1 pack at 2.385069 effective bpw achieved KLD 0.110962, top-1 agreement 90.367%, and PPL ratio 1.027275, but spilled 920 experts / 9.0 GiB under the requested RAM reserve.

**There is not yet evidence that the new candidate beats STQ overall.** Its intended next evaluation is a same-native-engine comparison of KLD, top-token agreement, perplexity, resident RAM/VRAM, spill, and speed. The requested 192 GB and 128 GB system tiers remain unfinished.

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
