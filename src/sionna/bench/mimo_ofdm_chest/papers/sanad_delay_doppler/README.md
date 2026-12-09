# SANAD Delay–Doppler Estimator

Standalone fractional delay–Doppler channel estimation for the 3GPP UMi uplink. The measured settings are frozen in the benchmark runner. Each call estimates the channel from the received pilots, pilot geometry and noise variance. No fitted asset is required.

Archived experiments identify this standalone estimator as CGPE v5. The public class name is `SANADDelayDopplerEstimator`.

## Mathematical foundation and application

Sami Atif Shukri, *Fixed Point Theory of Nonexpansive Mappings in Hyperbolic Spaces*, PhD thesis in Mathematics, King Fahd University of Petroleum & Minerals, April 2016, §2.3 (metric segments and Definition 2.3.1).

SANAD applies a metric-segment construction in its final reliability gate. For each receive link and stream, let x be the local robust channel estimate, y the delay–Doppler estimate, and w the measured pilot-consistency weight in [0, 1]. In the complex channel grid with its Euclidean norm, the segment point is x + w(y − x). The implementation computes this expression in `SANADDelayDopplerEstimator.call` as `hc + weight * (h - hc)`. The weight is shared over the grid of a link and stream for finite estimates. Elementwise validity checks select the fallback at invalid entries.

The fractional-delay search, joint Doppler refinement, planar-array shrinkage, variance model and choice of gate weight are application-specific. The thesis supplies the mathematical background. A convergence claim for the full adaptive estimator would require a specified iteration map and verification of the relevant hypotheses. The Sionna measurements evaluate reconstruction and detection accuracy.

## Method and supported geometry

SANAD fits a shared fractional-delay and Doppler support across the receive antennas of each transmit stream. It refines the paths by variable projection, shrinks path coefficients on the rectangular array and interpolates the residual. A pilot-consistency gate blends in a local robust regression estimate. The returned variance approximates the channel uncertainty after adaptive support selection. This estimator uses two common pilot epochs, full periodic equal-power combs per stream, orthogonal active pilot positions and a rectangular receive array. The canonical setup has four transmitters and a 4-by-4 receive array. The implementation assumes row-major array indexing.

## Run

Use Python 3.12. The measured reference uses Sionna Bench revision `8d6fcf56f93aeaf06d50eac1eb84d8932e4d8d3a`, Sionna 2.1.0 and PyTorch 2.11.0. From the repository root with submodules initialized, run the following in a Python 3.12 virtual environment.

```bash
python -m pip install "sionna==2.1.0" -e .
python -m sionna.bench.mimo_ofdm_chest.papers.sanad_delay_doppler.run_benchmark --smoke
python -m sionna.bench.mimo_ofdm_chest.papers.sanad_delay_doppler.run_benchmark
```

Use `--device cpu` for CPU execution and `--output-dir` for an external result root. The runner saves the effective arguments with the shared result store. The canonical evaluation uses the upstream UMi configuration. The tuned 20-path settings are selected automatically. The class retains its original research defaults for callers constructing it directly.

## Development selection

The original development study searched 32 trials using a weighted relative NMSE objective over seven SNRs. Search, selection, detector calibration, detector selection and confirmation used separate evaluation seeds 91026 through 95026 in increments of 1000. Selection was relative to the untuned estimator. Detector calibration uses the decoded BER and BLER. This is a custom development objective. For a fresh tuning study install the repository tuning extra and run:

```bash
python -m pip install -e ".[tuning]"
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m sionna.bench.mimo_ofdm_chest.papers.sanad_delay_doppler.tuning --output-dir tuning/sanad_delay_doppler
```
