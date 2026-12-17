# Implementation Report

## Executed Pipeline and Hardware Environment

- **Paper ID:** `neumann2018`
- **Hardware:** NVIDIA GeForce RTX 4070 Laptop GPU (`8.59 GB` VRAM, driver `597.01`), Intel Core Ultra CPU (`22` logical CPUs), Windows 11 (`10.0.26300`)
- **Software Stack:** Python `3.12.6`, PyTorch `2.11.0+cu128` (CUDA `12.8`), Sionna `2.1.0`, NumPy `2.4.4`, SciPy `1.17.1`, Optuna `5.1.0`
- **Canonical Scenario Fingerprint (`umi_3gpp_config`):** `4f774132bba964e4d31fe64a10374b020db5abd5c13a5e564b4e62bf258a4efc`

## Preliminary Feasibility Probe

Before generating canonical assets, a dedicated 64-train / 16-validation feasibility probe (seeds `18240000` / `18241000` / `18242000`, `purpose="feasibility"`, discarded immediately after probing) compared `transform_mode="circulant"` ($\mathbf{Q} = \mathbf{F}$) against `transform_mode="toeplitz"` ($\mathbf{Q} = \mathbf{F}_2$) and matched-interpolation `LSChannelEstimator(interpolation_type="lin_time_avg")`:

- At `-10 dB`: `LS` NMSE `0.257884`, `CirculantML` `0.145528`, `LearnedMMSE (circulant)` `0.123837`, `LearnedMMSE (toeplitz)` **`0.088609`** (`2.91×` lower than LS).
- At `0 dB`: `LS` NMSE `0.025884`, `CirculantML` `0.022946`, `LearnedMMSE (circulant)` `0.023879`, `LearnedMMSE (toeplitz)` **`0.016474`** (`1.57×` lower than LS).

This confirmed Section VII of Neumann et al. (2018): the 2×-oversampled Toeplitz partial DFT $\mathbf{Q} = \mathbf{F}_2$ substantially reduces small-aperture (`4×4`) circulant edge error. Profiling on the `7,987,200`-snapshot bank also verified that `1,048,576` uniformly shuffled snapshots per epoch (`256` updates at `B=4096`, `174×` the paper's `120k`-sample training budget) keeps peak VRAM around `1.5 GB` and trains all 11 SNRs in ~10 minutes.

## Protected Canonical Asset Checksums

| Artifact | Size / Count | SHA-256 |
| :-- | :-- | :-- |
| Dataset `manifest.json` (`canonical-data`) | `6,400` train / `256` val realizations (`7,987,200` / `319,488` pilot vectors) | `3ee350166e6aa9d511206a7b7d69fa2a106edc1607c3967745f6bc499e84780a` |
| `train.npy` | `1,022,361,728` bytes (`[6400, 1248, 16]`, `complex64`) | `c654751604c92a609fc6c3f98422c93928ab513dab81dd3e420635ab1bd0bf29` |
| `validation.npy` | `40,894,592` bytes (`[256, 1248, 16]`, `complex64`) | `c44b30e83387664a7377f3587f3067732ac2654db4d88807ed8920e74faea19c` |
| `normalization.npz` | `channel_power = 1.644109249269215` (`float64`) | `e2a52b584c3be556db07143c6cf594ff2047186c357bd0400424a5526e5c6156` |
| Canonical 11-SNR `manifest.json` (`canonical`) | `11` models × `256` params = `2,816` `float32` scalars | `b8fe7ae1be250480d2e23f6147ac1b2f0abb160a48d47acba2182966f827940c` |
| `neumann2018_params.npz` | `11` SNR checkpoints (`[11, 2, 8, 8]` kernels & biases) | `4dc16f4a20010082d42d66e2cceaba7a1ba0a9fc93b0801c34422fff6324c0b8` |
| `LearnedMMSEChannelEstimator.npz` | Canonical 11-SNR evaluation (`err_var_scale = 0.351`) | `780ba28f14ca85bc43fd20e9b6c159dc04951a740eb95c409f2da6637368f660` |
| `CirculantMLChannelEstimator.npz` | Canonical 11-SNR training-free baseline | `58b1aee85f618dfff18f2b6110609e8892f593a8426bdc03358343f65b7b5780` |

## Optuna Algorithm Study (10 Completed Trials, 0 Failed, 0 Pruned)

Search space: `learning_rate` log-uniform `[1e-5, 3e-3]`, `optimizer_batch_size` categorical `{4096, 8192, 16384, 32768}`, TPE sampler seed `18300000` (`n_startup_trials = 5`), cached 5-SNR probe (`{-10, -5, 0, 5, 10}` dB, `3×4` realizations/SNR, seed `18310000`).

| Trial | Learning Rate | Batch Size | Probe Weighted NMSE |
| -: | -: | -: | -: |
| 0 (incumbent) | `0.002000000` | `16384` | `0.0065900551` |
| 1 | `0.000036697` | `4096` | `0.0078070130` |
| 2 | `0.000055610` | `4096` | `0.0074339038` |
| 3 | `0.000413310` | `32768` | `0.0074270393` |
| 4 | `0.002973397` | `32768` | `0.0067049706` |
| 5 | `0.001222678` | `16384` | `0.0066035896` |
| 6 | `0.000017111` | `16384` | `0.2272456490` |
| 7 | `0.000125402` | `16384` | `0.0078514437` |
| 8 | `0.000328240` | `8192` | `0.0069684293` |
| **9 (winner)** | **`0.001984708`** | **`4096`** | **`0.0062932784`** |

Independent `63×4` paired confirmation across `{-10, -5, 0, 5, 10}` dB (seed `18320000`):
- Incumbent `(0.002, 16384)`: **`0.0066458439`** (manifest `ebdd1e09b1be73e4b66a7981229292f76867d1fb2275fe6b640e97613719891c`)
- Rounded challenger `(0.00198, 4096)`: **`0.0063592479`** (manifest `0a358e5e30f24105c5b4bd8974742c911f05d453131aaa9477979f382d957938`)
- Outcome: **Challenger strictly lower (`-4.31%` relative weighted NMSE); adopted `(0.00198, 4096)` as canonical recipe.**

## Detector-Facing Variance Calibration (10 Completed Trials, 0 Failed)

With the 11-SNR canonical filter bank frozen (`b8fe7ae1...`), ten TPE trials (sampler seed `18350000`) searched `err_var_scale` log-uniform `[1e-3, 1.0]` on cached 10 dB codeword BLER (`63×4` realizations, seed `18330000`, runtime `115.51 s`). Trial 1 won at raw `0.3507041486827055` (calibration BLER `0.0333994709`, tied with Trials 4 and 6).

Independent `63×4` paired validation at 10 dB (seed `18340000`, runtime `53.56 s`):
- Uncalibrated incumbent `err_var_scale = 1.0`: BLER **`0.0214947090`**
- Rounded candidate `err_var_scale = 0.351`: BLER **`0.0191798942`** (`-10.77%` relative BLER reduction)
- Outcome: **Adopted `err_var_scale = 0.351` as constructor default.**

## Verification Summary

20 focused external pytest checks passed (`0` failures), verifying:
- Exact $\mathbf{Q}^H \mathbf{Q} = \mathbf{I}_M$ isometry and inner-product adjoint identity $\langle \mathbf{Q}\mathbf{x}, \mathbf{z}\rangle = \langle \mathbf{x}, \mathbf{Q}^H \mathbf{z}\rangle$ in float64 across `(1,2)`, `(2,2)`, `(2,6)`, and `(4,4)` arrays for both circulant and Toeplitz transforms.
- Exact agreement between FFT-based `_circular_conv2d` and explicit periodic modulo-indexed spatial convolution in float64 (`rtol = 1e-11`).
- Closed-form `CirculantMLChannelEstimator` zero-noise limit and full-graph Tier-A `torch.compile(..., fullgraph=True)` equivalence.
- Tier-A (shared-SNR) and Tier-B (per-SNR) `torch.compile` equivalence, ReLU/Softmax modes, and exact invariance of `h_hat` to `err_var_scale` for `LearnedMMSEChannelEstimator`.
- End-to-end training, Schema-2 manifest persistence, strict read-only reloading, purpose-mismatch rejection, and NMSE probes across `baseline`, `alternate`, and `wide` system variants, plus root `test_package_api.py` integrity.
