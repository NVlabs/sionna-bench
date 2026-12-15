# SDDE-GC — Shokri (2026)

**Publication:** Majdi Ahmad Shokri, *SDDE: Training-Free Joint Delay–Doppler–Spatial Channel Estimation for High-Mobility MIMO-OFDM With Supplementary Measured-Pilot Evaluation*, December 2026 preprint. DOI: [10.5281/zenodo.25159554](https://doi.org/10.5281/zenodo.25159554). [Author source and evidence](https://github.com/majdishokri/SANAD-Delay-Doppler-Estimator-SDDE-).

## Abstract

SDDE reconstructs the full MIMO-OFDM grid from two pilot epochs using fractional delay/Doppler pursuit, damped approximate variable-projection refinement, spatial shrinkage, residual processing and a robust fallback. The native full-grid reconstruction is part of the paper method. No training, offline fitted statistics or downloadable inference assets are required.

## Implemented class

`SDDEChannelEstimator` implements the paper's graph-pursuit and conditional-half-step candidate (SDDE-GC). The numerical delay–Doppler core, covariance, shrinkage, robust fallback and original estimation equations are unchanged. The Sionna adapter uses `BaseChannelEstimator` and the shared `_PilotGroupMixin` for grouping LS pilot observations by transmitter/stream and ordering them by symbol/subcarrier. The core still receives the same physical pilot locations, pilot values, noise variances and tensor layout. The robust fallback retains its original explicit linear interpolation.

### Supported system geometry

The evaluated system is normalized 3GPP UMi, single-polarized 4×4 receive UPA, orthogonal full uniform comb pilots with two equal-energy common pilot epochs, 624 FFT bins and four streams. Other geometries must satisfy the same two-epoch, uniform-periodic-comb, orthogonal-pilot, equal-energy, resolvable-delay and planar-array constraints; the batch's receive-antenna count must match the configured array. Arbitrary scattered/partial-band pilot patterns, one or more than two pilot epochs, and uncompensated extreme-Doppler satellite links are not claimed. The canonical runner keeps the author's four-by-four configuration.

### Author-selected settings

The contributed implementation uses the frozen publication-closure settings; no maintainer or canonical-test tuning was performed. The defaults are:

| Parameter | Value |
|---|---:|
| paths | 20 |
| oversample | 8 |
| margin | 12 |
| stop_scale | 3 |
| residual_scale | 3 |
| ridge | 1e-6 |
| refine_steps | 3 |
| doppler_limit (cycles/pilot-epoch gap) | 0.102 |
| spatial_scale | 0.125 |
| residual_time_shrink | 1.5 |
| pool_residual_power | True |
| adaptive_stop | True |
| riemannian_residual | True |
| karcher_steps | 3 |
| snr_pivot | 15 |
| var_floor | 0.35 |
| num_rows / num_cols | 4 / 4 |
| gate_limit | 2.5 |
| err_var_scale | None |
| huber_alpha | 0.75 |

The variance is the paper's conditional, fixed-support error-variance proxy (Eq. 17 and Sec. III-F), including residual cross terms, shrinkage retention and fallback blending. The default `err_var_scale=None` enables the original adaptive variance path; it is not a tuned empirical multiplier and is not a calibrated posterior. The independently investigated guarded-receiver calibration is not part of this estimator. No parameters are selected on canonical test outputs.

## Modifications and omissions

The integration-only adaptation uses the shared grouping, full-grid interface, typed constructor, private adapter state and shared result-store API. The numerical blocks of the author's implementation are retained. The legacy implementation of the core and the audit switches of the author's code, which this estimator does not use, are not part of this package; the outputs are bit-identical to those of the author's code. CUDA graph capture is restricted to fixed tensor shapes per instance. CPU uses the original conditional eager path. CPU `torch.compile(backend="eager", fullgraph=False)` compatibility is tested separately from CUDA graph capture. The adapted implementation has subsequently passed an author-run paired NVIDIA L4 GPU replay with exact channel, error-variance and decoded-bit parity against the frozen paper implementation, as well as execution of the shared canonical benchmark. These are author-side validation checks, not independent maintainer verification.

SDDE-C, legacy SDDE-F, the separate guarded-receiver variant, research baselines, measured-pilot acquisition/replay and extreme-Doppler experiments are not additional contributed estimator methods. The preprint's six-condition paired study and profiling protocol are distinct from the canonical NVIDIA leaderboard benchmark.

## Benchmark run

From the installed Sionna Bench repository containing this directory:

```bash
python -m sionna.bench.mimo_ofdm_chest.papers.shokri2026.run_benchmark --smoke --device cpu
python -m sionna.bench.mimo_ofdm_chest.papers.shokri2026.run_benchmark --device cuda:0
```

The shared evaluator and result store produce BER, BLER and NMSE using the standard configurations and record the full effective constructor settings. Smoke outputs use the smoke-only subtree and are not leaderboard records. Double precision is accepted, but is not claimed to reproduce single-precision paper numbers. No generated benchmark artifacts or copies of the paper are included in the contributed directory. Maintainer review and independent evaluation remain necessary.
