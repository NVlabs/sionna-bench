# Implementation Plan

## Applicable Contracts

- `CONTRIBUTING.md`: single-directory isolation under `src/sionna/bench/mimo_ofdm_chest/papers/neumann2018/`, original Apache-2.0 source code, DCO sign-off, zero committed weights, datasets, benchmark NPZs, Optuna databases, plots, or PDFs.
- `paper_architecture.md`: `BasePilotChannelEstimator` + `_PilotGroupMixin` pilot-domain adapter, explicit `lin_time_avg` interpolation, prepared-tensor construction with zero inference-time file I/O, and `torch.compile` Tier A / Tier B verification across geometry variants and `single`/`double` precisions.
- `asset_manifests.md`: Schema-2 external dataset and filter-bank manifests binding array geometry, active pilot coordinates/values/powers, transform mode, activation, training recipe, and SHA-256 payload checksums.
- `tuning_protocol.md`: immutable `6,400` train / `256` validation 3GPP UMi channel bank, disjoint deterministic seed streams, 10-trial 5-SNR weighted-NMSE Optuna TPE study with `63×4` independent paired confirmation, separate post-freeze 10-trial 10 dB BLER `err_var_scale` calibration with `63×4` independent paired confirmation, and single final evaluation on `umi_3gpp_config` (`evaluation_seed = 2026`).

## Adaptation to Sionna 3GPP UMi MIMO-OFDM

1. **2D URA Geometry (Appendix C):** Sionna indexes single-polarized rectangular receive antennas as `row + rows * col`. Reshaping `[..., M]` to `[..., cols, rows]` and transposing to `[..., rows, cols]` restores physical planar layout before applying `fft2(..., s=(K_r, K_c), norm="ortho")` with `K_d = 2 * M_d` (`M_d > 1`) in Toeplitz mode and `K_d = M_d` in circulant mode. Its exact Hermitian adjoint $\mathbf{Q}^H$ is `ifft2(..., s=(K_r, K_c), norm="ortho")[..., :rows, :cols]` followed by transpose and flatten.
2. **Observation & Normalization:** Each active pilot resource element provides an LS receive snapshot $\mathbf{y}_{\mathrm{LS}} = \mathbf{h} + \mathbf{z}$ with isotropic pilot noise variance $\sigma^2 = N_0 / |p|^2$. Clean training channels are normalized by $\sqrt{P_h}$ where $P_h = \mathbb{E}_{\mathrm{train}}[|h|^2]$ is frozen strictly from the `6,400`-channel training bank. Consistent with the authors' `Figure7.jl` / `ConvNN.jl`, an SNR-specific bank of 2-layer 2D circular-convolution networks (`256` parameters per SNR for `4×4` Toeplitz) is trained with Adam and kernel regularization `1e-6`.
3. **Seed Schedule:**
   - Feasibility probe: `18240000` (train), `18241000` (val), `18242000` (probe).
   - Canonical data bank: `18250000` (`6,400` train), `18260000` (`256` val).
   - Model training: `18270000` (init), `18280000` (epoch noise/permutation), `18290000` (fixed val noise).
   - Algorithm Optuna study: `18300000` (TPE sampler), `18310000` (`3×4` cached 5-SNR probe), `18320000` (`63×4` paired confirmation).
   - Variance calibration: `18330000` (`63×4` 10 dB BLER calibration), `18340000` (`63×4` paired confirmation), `18350000` (TPE sampler).
   - Canonical benchmark evaluation: `42` (setup), `2026` (evaluation).
