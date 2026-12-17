# Implementation of the Estimators from Neumann, Wiese, and Utschick, 2018

Publication: D. Neumann, T. Wiese, and W. Utschick,
“Learning the MMSE Channel Estimator,”
*IEEE Transactions on Signal Processing*, vol. 66, no. 11, pp. 2905–2917, June 2018, [DOI: 10.1109/TSP.2018.2799164](https://doi.org/10.1109/TSP.2018.2799164).
[[arXiv](https://arxiv.org/abs/1707.05674)] [[Author Code](https://github.com/tum-msv/learning-mmse-est)]

## Abstract

Neumann, Wiese, and Utschick derive the structure of the Bayesian MMSE channel
estimator for conditionally Gaussian spatial channel models with random
propagation parameters and show that under structured Toeplitz or nested
circulant array covariances and shift-invariant angular power spectra, the
optimal filter reduces to a two-layer circular-convolution operator in the
transformed spatial-frequency domain with $\mathcal{O}(M \log M)$ complexity.
Replacing the analytic gridded weights by learned circular-convolution kernels
yields a compact learned MMSE filter (`4 K` trainable real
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
- Per-SNR `LearnedMMSEChannelEstimator` uses **Tier B** compilation with
  `fullgraph=False`. Checkpoint selection runs outside the compiled graph.
  Each pilot snapshot uses the nearest checkpoint in log noise variance.
  Mixed-SNR batches are grouped by checkpoint and restored to their original
  order. Noise variance must be equal across antennas within each snapshot.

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

The canonical recipe uses 6,400 training and 256 validation realizations.
Training uses a learning rate of `0.00198` and an optimizer batch size of
`4096`. See [the implementation report](reports/implementation_report.md)
for validation checks and [the plan](reports/plan.md) for seed assignments.

## Run the estimator

Install the benchmark dependencies from the repository root. Keep assets and
results outside the checkout. The following Bash example uses a CUDA device.

```bash
module=sionna.bench.mimo_ofdm_chest.papers.neumann2018.run_benchmark
root="$HOME/sionna-bench-data/neumann2018"
mkdir -p "$root"
python -m "$module" --device cuda:0 --smoke --asset-root "$root/smoke" --prepare-assets
python -m "$module" --device cuda:0 --smoke --asset-root "$root/smoke" --output-dir "$root/smoke-results"
```

For a full 3GPP UMi evaluation, prepare the filter bank once. Compare the
10 dB calibration with unscaled LS variance across the same SNR sweep.
Keep the assets and evaluation seed fixed and write each run separately.

```bash
python -m "$module" --device cuda:0 --asset-root "$root/assets" --prepare-assets
for scale in 1.0 0.351; do
  python -m "$module" --device cuda:0 --asset-root "$root/assets" \
    --err-var-scale "$scale" --output-dir "$root/scale-$scale"
done
python -m "$module" --device cuda:0 --method circulant_ml --output-dir "$root/circulant-ml"
```

Compare BLER at each SNR. The scale affects detector confidence, so channel
estimates and NMSE should agree within numerical tolerance. The 10 dB tuning
alone does not establish improvement at other SNRs.
