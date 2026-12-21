# SDDEChannelEstimator — Shokri (2026), V0.1 update

**Updated publication:** Majdi Ahmad Shokri, *SANAD Doppler–Delay Estimator (SDDE) V0.1: A Computationally Efficient Training-Free Channel Estimator for MIMO-OFDM Systems*.

- Author preprint (not peer reviewed): [10.5281/zenodo.25441340](https://doi.org/10.5281/zenodo.25441340).
- Published software and reproducibility archive: [10.5281/zenodo.25439718](https://doi.org/10.5281/zenodo.25439718).

The existing `shokri2026` estimator was integrated in [PR #4](https://github.com/NVlabs/sionna-bench/pull/4) as SDDE-GC, documented in the [original author preprint](https://doi.org/10.5281/zenodo.25159554). Following the maintainer's feedback on [PR #6](https://github.com/NVlabs/sionna-bench/pull/6), this is an in-place implementation update, not a second estimator or leaderboard entry. The public package, class, benchmark slug and NPZ stem stay `shokri2026` / `SDDEChannelEstimator`. The old numerical implementation and its result settings remain reproducible from upstream commit `2e923e9672f31ebfdd2eb192c54f0dadaea65090`.

## Method and supported geometry

The method combines the inherited training-free joint fractional delay–Doppler full-grid reconstruction, spatial shrinkage and robust fallback with bounded support-admission relaxation, path-reliability penalties, noise-adaptive ridge regularization and correlation-aware coefficient regularization. These mechanisms, selected using author-side development data, extend the previously merged SDDE-GC method; the paper's inherited V19-D development control is not identical to SDDE-GC. No downloaded weights, learned parameters, offline inference assets, or training are required.

The canonical configuration is NVIDIA's normalized 3GPP UMi uplink at 3 km/h, single polarization, 4×4 BS UPA, four UEs with one stream each, 52 PRBs / 624 subcarriers, 15 kHz spacing, 14 OFDM symbols, and orthogonal full uniform periodic comb pilots at two common epochs (symbols 2 and 11). The original geometry checks require equal-energy pilots per stream, the same full comb at both epochs, resolvable delay support and the configured 16 receive antennas. Arbitrary pilot patterns, other receive geometries, high-mobility generalization and measured-channel performance are not claimed. The nonnegative error variance is an estimator-specific uncertainty proxy, not a calibrated posterior.

## Implementation, frozen source and author-selected settings

The contributed class, `SDDEChannelEstimator`, inherits the archived `SSDEChannelEstimator` and its original full-grid `BaseChannelEstimator` implementation. It provides a typed, fixed-configuration Sionna Bench constructor and exports only the existing public estimator name. The archived source retains its historical classes, including the original `SDDEChannelEstimator` base used by the frozen implementation; the appended public adapter rebinds this name after the archived subclasses have been defined. The public class, runner result name and NPZ stem all match.

The first **73,397 bytes** of `estimator.py` are the original, unmodified source file (including all original classes and code). They have SHA-256:

```
c1a389037c910f358bde39984770c88aa4b5eede3707651718573104aaf15d45
```

Only an integration adapter is appended. The complete integrated file therefore has a different SHA-256:

```
d2737f8917a0e19110f042004f932e877e9525a97254f0fac26da1372a0056de
```

The public adapter accepts the 48 behavior-relevant values below only at the exact publication settings; all conflicting values are rejected. It delegates construction to the original class with only the standard runtime `precision` and `device` arguments. The archived constructors select the numerical settings as before. The typed signature exposes those effective values for `resolve_constructor_arguments()` and result-store replay without introducing another configuration or tuning path.

The five new V0.1 choices are author-selected: `nacr_strength=0.10`, `nacr_high=0.20`, `cacr_eta=0.125`, `nassr_relax=0.10`, `nassr_beta=0.75`. Every remaining value is an inherited or frozen effective default of the original implementation, not a setting reselected on canonical test results.

| Effective constructor argument | Value |
|---|---:|
| `paths` | `20` |
| `oversample` | `8` |
| `margin` | `12` |
| `stop_scale` | `4.0` |
| `residual_scale` | `3.6` |
| `ridge` | `0.002` |
| `refine_steps` | `3` |
| `doppler_limit` | `0.006` |
| `spatial_scale` | `0.3` |
| `residual_time_shrink` | `3.0` |
| `pool_residual_power` | `True` |
| `adaptive_stop` | `True` |
| `riemannian_residual` | `True` |
| `karcher_steps` | `3` |
| `snr_pivot` | `15.0` |
| `var_floor` | `0.35` |
| `num_rows` | `4` |
| `num_cols` | `4` |
| `gate_limit` | `2.0` |
| `err_var_scale` | `None` |
| `huber_alpha` | `0.75` |
| `snr_adaptive` | `True` |
| `snr_transition_db` | `3.0` |
| `snr_temperature_db` | `2.0` |
| `v5_adaptive_stop` | `True` |
| `v5_adaptive_ridge` | `True` |
| `ridge_transition_db` | `24.0` |
| `ridge_temperature_db` | `2.0` |
| `collect_diagnostics` | `False` |
| `path_adaptive_ridge` | `True` |
| `path_snr_pivot` | `10.0` |
| `projection_pursuit` | `True` |
| `complementary_adaptation` | `True` |
| `v8_transition_db` | `10.0` |
| `v8_temperature_db` | `2.0` |
| `napcs_beta` | `0.125` |
| `jnar_debias` | `True` |
| `ncrr_eta` | `0.25` |
| `carr_kappa` | `4.0` |
| `acarr_kappa_low` | `4.0` |
| `acarr_kappa_high` | `0.5` |
| `acarr_transition_db` | `20.0` |
| `acarr_temperature_db` | `3.0` |
| `nacr_strength` | `0.1` |
| `nacr_high` | `0.2` |
| `cacr_eta` | `0.125` |
| `nassr_relax` | `0.1` |
| `nassr_beta` | `0.75` |

The conditional half-step safeguard is enabled inside the original core; CUDA graph capture of the fixed-shape pursuit is selected by the device. Diagnostics are disabled. The adaptive variance path remains enabled via `err_var_scale=None`. No persistent assets are needed. The runner records all 48 effective algorithmic constructor values; the shared configuration already records runtime precision and device.

## Validation and compile compatibility

The original frozen code and runner were evaluated in the archived CPU/GPU smoke and author-side canonical NVIDIA L4 runs linked above. The previous PR #6 integration-only adapter (before the public-name change) was additionally checked on a small, deterministic synthetic CPU resource grid with PyTorch 2.11.0+cpu and Sionna 2.1.0: original, adapter, and replay from the complete effective settings produced bit-identical channel estimates and error variances, and eager versus `torch.compile(backend="eager", fullgraph=False)` produced zero difference in both outputs. Data-dependent residual acceptance and fallback can create graph breaks; the original numerical paths are deliberately preserved. This supports Tier B CPU compiled execution on the tested fixture, not full-graph compilation or GPU/Inductor certification. This update subsequently passed actual CPU inference on the integrated class: archived source, public adapter and replay of all 48 effective settings produce exactly equal channel estimates and error variances on a deterministic synthetic fixture. The CPU `torch.compile(backend="eager", fullgraph=False)` comparison also produced zero difference in both outputs. The real shared CPU smoke benchmark completed successfully at 5 dB (one batch of size two), including result-store validation. Source hashes, public exports, Python syntax and rejection of all 48 conflicting settings passed. These tests do not assert fresh CUDA/Inductor or canonical GPU performance. See [implementation report](reports/implementation.md) for details and a paired replay plan.

The archived canonical results used the historical class name and an empty map of external constructor overrides. Those archives are unchanged; the integration adapter and runner now record the complete effective settings. The archive is author-side evidence, not an official leaderboard result, and the independent preprint experiment uses a separate seed protocol. NVIDIA maintainers independently generate accepted canonical results. No new canonical GPU benchmark was rerun for this update; the actual CPU smoke was run. The PR description documents a descriptive SDDE-GC versus V0.1 comparison from two historical canonical records with identical configuration fingerprints and seed labels. This is not a new paired experiment, a timing comparison, or statistical-significance evidence. The archived RKHS comparison is separate. Historical result metadata must be replayed at the corresponding old commit, because V0.1 intentionally rejects different numerical settings. Existing upstream outputs and leaderboard data are not modified; maintainers will regenerate them if accepted.

## Running the shared benchmark

From the installed Sionna Bench repository:

```bash
python -m sionna.bench.mimo_ofdm_chest.papers.shokri2026.run_benchmark --smoke --device cpu
python -m sionna.bench.mimo_ofdm_chest.papers.shokri2026.run_benchmark --device cuda:0
```

The runner uses `smoke_config` only in smoke mode and `umi_3gpp_config` otherwise, selects the shared evaluator and writes through the shared result store. Smoke outputs are isolated from canonical outputs. The default inference parameters are fixed; no author-side tuning or regeneration of canonical outputs is required to submit the contribution.
