# Basalt extreme compression research

Mechanical, weight-only compression experiments for DeepSeek-V4.1-Flash-1214. **MORAX** is the selected original-MSE research direction: a deterministic multi-start direct-MSE/downstream-refined fixed-table PAIR1 codec with full/short trellis searches, variable per-tile rates, and losslessly compressed FP16 scales.

**Status: MORAX-2.25 full-model encoding is in progress.** Four-expert codec research and real pack-pilot checks have passed. Full-model KLD, top-token agreement, perplexity, memory, and inference-speed measurements are pending.

## Results at a glance

**Current research candidate:** deterministic fixed-table PAIR1 with full/short searches, variable tile rates, multi-start original-MSE/downstream state selection, and losslessly compressed scales. **The first full-release target is an exact accounted 2.25-bpw cap**; the existing 1.76 representation is used for algorithm ablations. Across four complete experts the latest lean screen averages **0.095339 relative MSE** and **0.951138 cosine**, at no more than **1.760067 effective bpw**, including maps, scales, framing, and padding.

Relative MSE is `mean((W - W_hat)^2) / mean(W^2)` against the original weights; lower is better. Cosine is the original/reconstructed weight-vector cosine similarity; higher is better. These are weight metrics, distinct from token-level KLD below.

## MORAX-2.25 production run

The full encode is running with an exact accounted cap: **3,317,756 payload bytes + 4 length-table bytes = 3,317,760 bytes per matrix**, using rates **32, 34, 36, 38, and 40**. Each expert has a **9,953,280-byte cap** across gate, up, and down. The writer checkpoints verified expert prefixes, reuses each loaded expert across all three roles, preserves non-expert sections byte-for-byte, and verifies all section hashes plus the final whole-file SHA-256.

A real lean gate is byte-identical to its independently encoded bounded reference: MSE **0.050180667**, cosine **0.974624833**, SHA-256 `ee01827b1d7ac023ee362e1c401be31a88118caba67ae47b09ebaaa619f3c6ef`. A separate complete-expert pilot independently decoded all three saved roles and improved MSE over the bounded baseline in every role; its accounted size was **9,953,279 bytes**. See the [native lean result](results/morax-2.25-native-lean-gpu-decode-12051-gate.json) and [pack-pilot verification](results/morax-2.25-pilot-verification.json).

The best measured queue uses ten persistent workers and reaches **8.9337s per role**, a **4.7646-day** projection at **400 W**, with **46.19% mean GPU utilization**, **22.58 effective CPU cores**, and **53.60 GiB sampled worker RAM**. A new CUDA gather/permutation decoder is **32.8× faster than the CPU lookup in the isolated full-geometry benchmark** and is bit-identical. See the [concurrency sweep](results/morax-2.25-concurrency.json) and [CUDA decode benchmark](results/morax-decode-native-bench.json).

The native compressed-stream reader reconstructs the real MORAX gate and exact FP16 scales bit-for-bit and executes rows with the 32–40 alphabet. Full-engine ingestion, full-model KLD/top-1/PPL, memory, and inference speed remain pending. See the [native reader verification](results/morax-native-reader-verification.json).

### Versions and compression levels

| Version | Weights evaluated | Expert bpw ↓ | Relative MSE ↓ | Cosine ↑ | Full-pack GiB |
|---|---|---:|---:|---:|---:|
| MORAX-2.25 lean gate pilot | 1 matrix | **2.250000 cap** | **0.050180667** | **0.974624833** | Encoding |
| **Experimental lean MORAX-MSE VPAIR** | 4 experts, 12 matrices | ≤1.7600669 | **0.095339144** | **0.951138212** | Not encoded |
| **MORAX: downstream-refined PAIR1 + compressed scales** | 4 experts, 12 matrices | **1.7600669** | **0.095345901** | **0.951134675** | Not encoded |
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

Downstream weighting is now a measured four-expert candidate. Gate/up channel importance is derived from the down matrix's normalized column mean-square, with a 0.1 floor; down uses the original-weight objective. A guarded full/short state pass improves the proxy only when original-weight MSE does not worsen and the serialized byte count stays identical. The guard compares both baseline and candidate in unweighted original-weight space; **12 focused tests pass**.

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

Full-matrix persistent encoding reproduces all six gate/up/down streams for experts 1001 and 7003 byte-for-byte. Eight parallel downstream block workers reduced the measured full-gate encode from **22.55s to 20.00s**; natural-layout input reduced it further to **19.23s**, with the same stream hash. The six-role queue improved from **60.35s to 58.52s** after natural input, full-search thread tuning, and packed backtracking, reaching **9.7525s/role** with every stream hash exact. Mean GPU utilization was **43.45%**, with **14.58 effective CPU cores**. The extrapolated **5.20-day** full-model encode remains above target. Four-tile execution, global codebook lookups, and one-tile execution were all slower and were reverted. See the [persistent validation summary](results/downstream-persistent-validation-summary.json) and [encoder optimization summary](results/pair1-encoder-optimization-summary.json).

### Fixed-n28 downstream ablation and stopped partial run

A faster fixed-n28 screen reused the older compact PAIR1 representation with one full/short search per role. Across the same four experts, strict and proxy-only refinement produced identical streams and improved synthetic expert-output MSE by **0.772645%** on average. Mean role-relative weight MSE improved from **0.096932737 to 0.096123108**. Every role had non-worsening original-weight MSE; no relaxed-guard trade was needed. See the [screen evidence](results/downstream-pair1-screen.json).

The full run emitted only the **proxy-only** model while recording whether the original-MSE guard would have rejected each candidate. After CPU-dominated selection caused low GPU occupancy, parallel cache construction and a faster native inverse reduced the four-expert wall time from **34.54s to 22.48s**, with every expert hash byte-identical. The run was stopped by request at **7,280 / 15,360 experts (47.40%)**, preserving the resumable checkpoint and partial pack; the last completed expert hash was verified. Across those **21,840 roles**, MSE improved from **0.096950753 to 0.096093644** (**0.884066%**), mean-role cosine rose from **0.950292431 to 0.950743320**, and there were zero original-MSE rejections, proxy-fallback restorations, or byte failures. Token evaluation was not started. See the [stopped-run record](results/downstream-proxy-stopped-7280.json) and [optimization evidence](results/downstream-proxy-optimization-summary.json).

Follow-up weight-only experiments selected a **lean MORAX-MSE candidate**: compare the baseline, direct-MSE forward, and downstream-forward states; reallocate rates from the downstream start using original-MSE error; apply direct-MSE post-refinement; and keep the best actual-MSE result under each original byte cap. Across the same four experts, MSE reached **0.095339144** and mean-role cosine **0.951138212**, with total stream bytes falling from **31,143,891 to 31,143,883**. All twelve roles improved over baseline and all best streams passed hash and byte-cap checks. The lean rule reproduced every full multi-start winner on all twelve roles; its independent execution was byte-identical on the first six. Direct original-MSE selection also beat diagonal downstream weighting on all four fixed-rate gate/up controls; full block-Gram weighting and reverse selection were rejected for the weight-MSE objective. These are weight-quality screens, not full-model token measurements. See the [four-expert lean result](results/downstream-lean-mse-four-experts.json), [identity control](results/downstream-identity-screen.json), and [correlation screen](results/downstream-correlation-screen.json).

### Full-model MSE/cosine ablation — rejected

A complete fixed-**n=28 PAIR1** experiment selected full or shortened trellis states per normalized tile using **relative MSE + 1.0 × (1 − cosine)**. The objective was fixed before evaluation and used no activation or text calibration. Rates, raw FP16 scales, packing layout, Engram, and total packed size stayed unchanged. The finalized model covers all **15,360 experts** and passed section-hash verification.

Weight metrics improved everywhere: all experts and all gate/up/down roles had lower MSE. Mean relative MSE fell from **0.096950461 to 0.096220303** (**0.753%**), and mean-role cosine rose from **0.950292604 to 0.950677090**. Full-model token metrics did not meet the acceptance gate:

| Metric, 25,600 rows | MSE-only PAIR1 | MSE+cosine | Matched STQ |
|---|---:|---:|---:|
| KLD ↓ | **0.282489** | 0.283721 | **0.200651** |
| Top-1 agreement ↑ | **84.2422%** | 84.1992% | **87.0430%** |
| PPL ratio ↓ | **1.144545** | 1.155362 | 1.148608 |

Relative to MSE-only PAIR1, the cosine variant changed paired KLD by **+0.001232** and top-1 agreement by **−0.0430 percentage points**. The paired 95% chunk-bootstrap intervals cross zero for both differences, so the differences are not statistically resolved; the variant still fails the predetermined requirement that both metrics improve. PPL ratio also rose from 1.144545 to 1.155362. **MSE+cosine is rejected for MORAX; the original-MSE candidate remains selected.**

The cosine model's measured engine residency was **111.55 GiB RSS** and **29.30 GiB VRAM**, with **zero SSD spill**. See the [complete result summary](results/pair1-cosine-full-summary.json), [paired MSE comparison](results/kld-pair1-mse-vs-cosine.json), and [paired STQ comparison](results/kld-stq-vs-pair1-mse-cosine.json). Encoding overlap, CUDA scoring parity, and worker measurements remain documented in [research status](docs/research-status.md).

## How the codec works

- Normalize matrix rows and columns using FP16 row/column scales; the inverse transform uses two Hadamard transforms.
- Split each normalized matrix into 16 × 16 tiles. Fixed two-weight PAIR1 trellises encode each tile with two paired decisions per weight.
- Search both full and shortened encodings. Exact original-weight error guides per-tile rate selection from **24, 26, 28, 30, or 32 stored words per tile**, plus the full/short representation choice.
- Allocate those choices under a hard byte cap using original-weight MSE. Every expert follows the same deterministic rule: no text, activations, router data, Hessian/Fisher information, or task-loss calibration.
- For the lean MORAX-MSE candidate, compare baseline, direct-MSE forward, and downstream-forward states; reallocate rates from the downstream start using original-MSE error; apply direct-MSE post-refinement; and keep the best actual-MSE result under each original byte cap. An explicit guard-free encoding mode is also available for the separate proxy-only variant.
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

Run those commands in `basalt/`. The separate working-source research suite previously reported 177 passed, one skipped, and 175 subtests passed. The newer focused checks reported **12 downstream-proxy, 5 full-pin CUDA, 4 STQ CPU/CUDA, 4 cosine-objective, 4 pack/scheduler, 2 CUDA-scorer, 3 source-semantics, and 1 scale-heldout tests passed** on the working source. The relevant public-snapshot checks also passed after building native helpers; the existing working-built Zig CPU library supplied the independent STQ reference. The complete research suite has **not** been revalidated on this public snapshot: optional helper libraries and private model/stream fixtures are needed for all of its tests. The latest focused run on this snapshot passed **19 downstream/objective tests, 6 native-kernel tests, 5 PAIR1 pack tests, 3 CUDA-decode tests, and 2 pack-writer tests**, including outer-evaluator guard-free regression, hard-cap, and full-real-matrix CUDA-parity coverage. Basalt `vpair_rows_test` also passes with the MORAX 32–40 alphabet.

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
