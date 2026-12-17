# Implementation of the Estimators from Neumann, Wiese, and Utschick, 2018

Publication: D. Neumann, T. Wiese, and W. Utschick,
“Learning the MMSE Channel Estimator,”
*IEEE Transactions on Signal Processing*, vol. 66, no. 11, pp. 2905–2917, June 2018, [DOI: 10.1109/TSP.2018.2799194](https://doi.org/10.1109/TSP.2018.2799194).
[[IEEE](https://ieeexplore.ieee.org/document/8319483)] [[arXiv](https://arxiv.org/abs/1707.05674)] [[Author Code](https://github.com/tum-msv/learning-mmse-est)]

## Abstract

Neumann, Wiese, and Utschick derive the structure of the Bayesian MMSE channel
estimator for conditionally Gaussian spatial channel models with random
propagation parameters and show that under structured Toeplitz or nested
circulant array covariances and shift-invariant angular power spectra, the
optimal filter reduces to a two-layer circular-convolution operator in the
transformed spatial-frequency domain with $\mathcal{O}(M \log M)$ complexity.
Replacing the analytic gridded weights by learned circular-convolution kernels
yields an extraordinarily compact learned MMSE filter (`4 K` trainable real
scalars per SNR checkpoint) that compensates for finite-aperture and multi-path
departures from shift invariance.

This package adapts the paper's structured learned MMSE filter
(`LearnedMMSEChannelEstimator`) and its closed-form circulant maximum-likelihood
baseline (`CirculantMLChannelEstimator`, Section VII-A) to Sionna's multi-user
MIMO-OFDM benchmark by applying the 2D uniform rectangular array (URA)
formulation of Appendix C to active LS pilot receive-array vectors, followed by
Sionna interpolation across the resource grid (default `lin_time_avg`).

## Implemented Classes

`LearnedMMSEChannelEstimator` in `estimator.py` is a Sionna
`BasePilotChannelEstimator` that uses `_PilotGroupMixin` to gather active
nonzero pilot observations into `[..., M_row * M_col]` receive-array snapshots.
Construction accepts prepared `CircularMMSEFilterNet` state dictionaries,
frozen training-population `channel_power`, physical `receive_array_shape`, and
optional per-SNR `model_noise_variances`; it performs no file I/O, asset
discovery, or training. Canonical benchmark outputs are recorded under
`LearnedMMSEChannelEstimator`.

Main components and methods:

- `CircularMMSEFilterNet`: implements the two-layer 2D circular-convolution
  filter network $\hat{\mathbf{w}}(\mathbf{s}) = \mathbf{a}^{(2)} \ast \phi(\mathbf{a}^{(1)} \ast \mathbf{s} + \mathbf{b}^{(1)}) + \mathbf{b}^{(2)}$
  from Section VI, Equations (27)–(28) and Algorithm 1, supporting both
  `activation="relu"` (ReLU-CNN, paper recommended variant) and
  `activation="softmax"` (Softmax-CNN, direct generalization of the fast
  estimator in Equation (26)). For the canonical `4×4` BS array with
  `transform_mode="toeplitz"`, the 2×-oversampled spectral grid is `8×8`
  ($K = 64$), so each SNR model has only **256 trainable float32 parameters**
  (`1,024 bytes`).
- `_forward_q_transform()` / `_adjoint_q_transform()`: restore physical
  `(rows, cols)` ordering from Sionna's `row + rows * col` convention and apply
  either the unitary 2D DFT $\mathbf{Q} = \mathbf{F}_{M_r} \otimes \mathbf{F}_{M_c}$
  (`transform_mode="circulant"`) or the 2×-oversampled partial unitary 2D DFT
  $\mathbf{Q} = \mathbf{F}_{2,M_r} \otimes \mathbf{F}_{2,M_c}$
  (`transform_mode="toeplitz"`, Section V-A and Appendix C) and its exact
  Hermitian adjoint $\mathbf{Q}^H$ ($\mathbf{Q}^H \mathbf{Q} = \mathbf{I}_M$).
- `estimate_at_pilot_locations()`: computes Sionna LS pilot estimates and their
  noise variances `no / abs(pilot)**2`, normalizes by frozen training
  `channel_power`, applies $\hat{\mathbf{h}} = \mathbf{Q}^H \operatorname{diag}(\hat{\mathbf{w}}(|\mathbf{Q}\mathbf{y}_{\mathrm{norm}}|^2)) \mathbf{Q}\mathbf{y}$,
  and returns denoised pilot estimates together with calibrated detector-facing
  error variances.
- `CirculantMLChannelEstimator`: implements the training-free $\mathcal{O}(M \log M)$
  circulant maximum-likelihood estimator from Section VII-A, Equations (35)–(37)
  ($\mathbf{c}^{\mathrm{ML}} = [|\mathbf{F}\mathbf{y}|^2 - \sigma^2 \mathbf{1}]_+$,
  $\hat{\mathbf{h}} = \mathbf{F}^H \operatorname{diag}(\mathbf{c}^{\mathrm{ML}} / (\mathbf{c}^{\mathrm{ML}} + \sigma^2 \mathbf{1})) \mathbf{F}\mathbf{y}$).

`asset.py` separates explicit external `generate_training_data()` and
`train_model()` (including Algorithm 2 hierarchical multi-resolution kernel
warm-starting and mean-squared kernel regularization `reg_coeff = 1e-6` matching
the authors' `ConvNN.jl`) from strict read-only `load_training_data()` and
`load_model()`. `tuning.py` exposes `run_tuning()` for the 10-trial 5-SNR
weighted-NMSE Optuna study and frozen-model 10 dB BLER detector-variance
calibration. `run_benchmark.py` strictly loads prepared assets, evaluates
through `evaluate_channel_estimator()`, and links Schema-2 asset manifests in
`results.json`.

Compilation tier:

- `CirculantMLChannelEstimator` and shared-SNR `LearnedMMSEChannelEstimator`
  (`model_noise_variances=None`) are **Tier A** (`torch.compile(..., fullgraph=True)`).
- Per-SNR `LearnedMMSEChannelEstimator` is **Tier B**: scalar SNR-index routing
  is isolated behind `@torch.compiler.disable`, while LS extraction, 2D FFT
  transforms, circular-convolution filtering, adjoint reconstruction, and Sionna
  interpolation execute inside `torch.compile(..., backend="eager", fullgraph=False)`
  with exact eager/compiled agreement across `single` and `double` precisions.

## Modifications and Omissions

- The paper's numerical simulations in Section VII evaluate 1D uniform linear
  arrays after unitary pilot decorrelation $\mathbf{y}_t = \mathbf{h}_t + \mathbf{z}_t$.
  Following Appendix C (Uniform Rectangular Array), this implementation adapts
  both the transform $\mathbf{Q}$ and the circular convolutions to 2D physical
  `(rows, cols)` receive-array snapshots at active sparse OFDM pilot locations
  ($T = 1$ single-snapshot regime per pilot resource element, matching Figs. 6–7
  of the paper). Users and pilot subcarriers are not treated as coherent array
  snapshots sharing a single spatial covariance realization.
- Following the authors' released `Figure7.jl` / `ConvNN.jl` code and the
  benchmark's neural-estimator protocol, the canonical asset bank trains one
  SNR-specific filter network at each of the eleven canonical `Eb/N0` points
  using actual pilot LS noise variance `no / abs(pilot)**2` normalized by frozen
  training-only population `channel_power` (no test-channel or per-observation
  power oracle is used). A single shared-SNR network mode
  (`--shared-snr-weights`) is also supported.
- The paper does not define sparse OFDM time-frequency interpolation or
  detector-facing posterior variances. Off-pilot resource elements are filled by
  `interpolation_type="lin_time_avg"` (overridable via `interpolator`), and
  pilot error variances use `err_var_scale * (no / abs(pilot)**2)` calibrated
  independently on 10 dB codeword BLER.
- Gridded (`O(M^2 N)`), unstructured structured-MMSE (`O(M^2)`), and genie-aided
  OMP / genie-covariance baselines from Section VII require either intractable
  dense grids or oracle test-time channel/covariance access and are intentionally
  omitted under the deployable estimator contract.

## Asset Generation and Optuna Selection

Public commits omit dataset and trained weight payloads. Preparation requires an
explicit external `--asset-root`:

```text
<asset_root>/3gpp-umi/neumann2018/learned-mmse-training-data/<id>/
  manifest.json, train.npy, validation.npy, normalization.npz
<asset_root>/3gpp-umi/neumann2018/learned-mmse-filter-bank/<id>/
  manifest.json, neumann2018_params.npz
```

1. **Immutable training bank:** Generated once on `umi_3gpp_config` with `6,400`
   independent training and `256` independent validation realizations
   (propagation seeds `18250000` and `18260000`), yielding `7,987,200` training
   and `319,488` validation pilot snapshots (`1,248` active pilot vectors per
   realization). Frozen training-population `channel_power` is
   `1.644109249269215`. Dataset manifest SHA-256:
   `3ee350166e6aa9d511206a7b7d69fa2a106edc1607c3967745f6bc499e84780a`.
2. **Algorithm Optuna study:** Ten complete serial TPE trials (`0` failed, `0`
   pruned, sampler seed `18300000`, startup `5`, cached probe seed `18310000`
   with `3×4` realizations at `{-10, -5, 0, 5, 10}` dB weighted by
   `10**(SNR/10)`) searched `learning_rate` logarithmically over `[1e-5, 3e-3]`
   and `optimizer_batch_size` over `{4096, 8192, 16384, 32768}` (20-epoch cap,
   `1,048,576` deterministic shuffled snapshots/epoch, patience 5, relative min
   delta `1e-4`, Algorithm 2 100-step `2×2 -> 4×4` hierarchical warm-start).
   Trial 9 won with raw `learning_rate = 0.00198470842390078` and
   `optimizer_batch_size = 4096` (probe weighted NMSE `0.0062932784`). On the
   independent `63×4` paired validation stream (seed `18320000`), the rounded
   recipe `(0.00198, 4096)` achieved paired weighted NMSE `0.0063592479` versus
   `0.0066458439` for the `(0.002, 16384)` incumbent and was strictly adopted.
3. **Canonical 11-SNR filter bank:** Trained with the selected default recipe
   (`learning_rate = 0.00198`, `optimizer_batch_size = 4096`) in `622.19 s` on
   one NVIDIA GeForce RTX 4070 Laptop GPU (CUDA 12.8, PyTorch `2.11.0+cu128`,
   Sionna `2.1.0`, Python `3.12.6`). Model manifest SHA-256:
   `b8fe7ae1be250480d2e23f6147ac1b2f0abb160a48d47acba2182966f827940c`; payload
   (`neumann2018_params.npz`, `11 × 256 = 2,816` float32 parameters total)
   SHA-256: `4dc16f4a20010082d42d66e2cceaba7a1ba0a9fc93b0801c34422fff6324c0b8`.
4. **Detector-facing variance calibration:** With the 11-SNR bank frozen, ten
   TPE trials searched `err_var_scale` logarithmically over `[1e-3, 1]` on 10 dB
   codeword BLER (`63×4` cached realizations, calibration seed `18330000`,
   sampler seed `18350000`). Trial 1 won at raw `0.3507041486827055` (BLER
   `0.0333994709`). Rounded candidate `0.351` beat uncalibrated incumbent `1.0`
   on the independent `63×4` paired validation cohort (seed `18340000`) with
   BLER `0.0191798942` versus `0.0214947090` and was adopted as the constructor
   default.

## Benchmark Run

Prepare canonical assets and run the canonical 3GPP UMi evaluation with:

```bash
python -m sionna.bench.mimo_ofdm_chest.papers.neumann2018.run_benchmark \
  --prepare-assets --asset-root "$ASSET_ROOT" --device cuda:0

python -m sionna.bench.mimo_ofdm_chest.papers.neumann2018.run_benchmark \
  --asset-root "$ASSET_ROOT" --device cuda:0
```

Smoke preparation and evaluation use `--smoke --prepare-assets --asset-root "$ASSET_ROOT"`
followed by `--smoke --asset-root "$ASSET_ROOT"`. The training-free circulant-ML
baseline can be evaluated directly via `--method circulant_ml`.

Canonical `umi_3gpp_config` results (`52` PRBs, `14` OFDM symbols, pilots
`(2, 11)`, `4×4` BS array, `4` UEs, `63×4 = 252` realizations per SNR, setup
seed `42`, evaluation seed `2026`, config fingerprint
`4f774132bba964e4d31fe64a10374b020db5abd5c13a5e564b4e62bf258a4efc`, result NPZ
SHA-256 `780ba28f14ca85bc43fd20e9b6c159dc04951a740eb95c409f2da6637368f660`):

| Eb/N0 (dB) | LearnedMMSE NMSE | LearnedMMSE BER | LearnedMMSE BLER | CirculantML NMSE |
| -: | -: | -: | -: | -: |
| -10.0 | 0.089777132 | 0.224742958 | 0.952050265 | 0.150610112 |
| -7.5 | 0.056135968 | 0.177842094 | 0.875992063 | 0.096525720 |
| -5.0 | 0.035090481 | 0.128950146 | 0.739087302 | 0.061291535 |
| -2.5 | 0.023395256 | 0.085521725 | 0.540013228 | 0.038483535 |
| 0.0 | 0.015126968 | 0.050627148 | 0.347222222 | 0.023893111 |
| 2.5 | 0.010167147 | 0.027577985 | 0.206679894 | 0.014662385 |
| 5.0 | 0.006643960 | 0.013903519 | 0.108465608 | 0.008898766 |
| 7.5 | 0.004278388 | 0.006184304 | 0.051256614 | 0.005358520 |
| 10.0 | 0.002977432 | 0.002625628 | 0.020833333 | 0.003219041 |
| 12.5 | 0.001830366 | 0.001114567 | 0.007936508 | 0.001952274 |
| 15.0 | 0.001143683 | 0.000561452 | 0.004960317 | 0.001217776 |

Despite requiring only **256 trainable scalars per SNR** (`1.0 KB`),
`LearnedMMSEChannelEstimator` reduces NMSE consistently across all 11 SNRs
relative to `CirculantMLChannelEstimator` (by `40.4%` at `-10 dB` and `36.7%`
at `0 dB`) and ranks **10th to 15th out of 22 entries** across `-10..15 dB`
(`[11, 11, 12, 15, 14, 13, 12, 12, 11, 10, 10]`), outperforming
`DiffusionChannelEstimator` (`fesl2024`, `55,025` parameters) at `-10` and
`-7.5 dB`, `ReEsNetChannelEstimator` (`li2020`) from `10` to `15 dB`,
`DeepPriorChannelEstimator` (`balevi2020`) at `12.5` and `15 dB`, and all LS /
Coleri baselines across the entire SNR sweep.

Detailed equation mapping, study records, and verification audits are documented
in [reports/paper_summary.md](reports/paper_summary.md),
[reports/plan.md](reports/plan.md), and
[reports/implementation_report.md](reports/implementation_report.md).
