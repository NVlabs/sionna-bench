# SANAD Doppler–Delay Estimator (SDDE) V0.1 — Shokri (2026)

**Publication:** Majdi Ahmad Shokri, *SANAD Doppler–Delay Estimator (SDDE) V0.1: A Computationally Efficient Training-Free Channel Estimator for MIMO-OFDM Systems*.
Paper preprint: author manuscript prepared for arXiv submission; no public identifier yet. TechRxiv is temporarily closed to submissions. This is a draft contribution pending publication of the manuscript and software archive.
Software/reproducibility DOI reserved: 10.5281/zenodo.25439718 (not registered until published).

## Method and supported geometry

The frozen, training-free estimator reconstructs the full MIMO-OFDM channel using joint delay–Doppler processing, spatial covariance and support regularization. It requires no downloaded weights or training assets. The canonical supported configuration is NVIDIA's normalized 3GPP UMi uplink (3 km/h), single polarization, 4×4 BS UPA, four UEs with one stream each, 52 PRBs / 624 subcarriers, 15 kHz spacing, 14 OFDM symbols, and orthogonal uniform comb pilots in two epochs (symbols 2 and 11). No arbitrary-pilot or high-mobility leaderboard claim is made.

## Implementation and frozen settings

The exact paper archive source is included without modification. Its historical public Python class is `SSDEChannelEstimator`; its contribution result stem `SANADSDDEV01ChannelEstimator` is distinct from the earlier SDDE-GC contribution. SHA-256 of estimator.py:

```
c1a389037c910f358bde39984770c88aa4b5eede3707651718573104aaf15d45
```

The original constructor freezes these five settings:

| Parameter | Value |
|---|---:|
| nacr_strength | 0.10 |
| nacr_high | 0.20 |
| cacr_eta | 0.125 |
| nassr_relax | 0.10 |
| nassr_beta | 0.75 |

All other settings follow the immutable source and inherited defaults. The wrapper rejects attempts to override these five values, so the result store records an empty mapping of externally supplied constructor arguments. No tuning, numerical adaptation, version substitution, or modification of the frozen source is performed. Earlier development classes present in the archive are retained to preserve the exact bytes; only the final V0.1 class is exported and evaluated. No training or inference assets are required.

## Running the shared benchmark

From the installed Sionna Bench repository:

```bash
python -m sionna.bench.mimo_ofdm_chest.papers.shokri2026sddev01.run_benchmark --smoke --device cpu
python -m sionna.bench.mimo_ofdm_chest.papers.shokri2026sddev01.run_benchmark --device cuda:0
```

The default runner uses the shared canonical 3GPP UMi configuration and result-store API. CPU/GPU smoke results are not canonical leaderboard entries. Case-insensitive public naming is SDDE V0.1; internal historical spelling is unchanged solely for source integrity.

The contribution is distinct from the merged SDDE-GC method (PR #3). The archived IEEE paper's separately seeded experiments are not substituted for NVIDIA canonical evaluation. All public leaderboard generation and acceptance remain at the maintainers' discretion.
