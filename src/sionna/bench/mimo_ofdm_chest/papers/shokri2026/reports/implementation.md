# In-place SDDE V0.1 integration audit

## Scope and provenance

This update responds to [PR #6](https://github.com/NVlabs/sionna-bench/pull/6), retaining the existing class and paper slug integrated in [PR #4](https://github.com/NVlabs/sionna-bench/pull/4).

- Pinned upstream reference for SDDE-GC: `2e923e9672f31ebfdd2eb192c54f0dadaea65090`.
- Previous frozen V0.1 integration reference: `majdishokri/sionna-bench@941404c0e49554122d10dee758ff540ae7823560`.
- Frozen software/evidence: [Zenodo 10.5281/zenodo.25439718](https://doi.org/10.5281/zenodo.25439718).
- V0.1 author preprint: [Zenodo 10.5281/zenodo.25441340](https://doi.org/10.5281/zenodo.25441340).

The first 73,397 bytes of the submitted estimator are unchanged; SHA-256:
`c1a389037c910f358bde39984770c88aa4b5eede3707651718573104aaf15d45`.

The entire integrated file SHA-256:
`d2737f8917a0e19110f042004f932e877e9525a97254f0fac26da1372a0056de`.

The original archive and the closed PR branch remain unchanged. Only the appended integration adapter's public name/docstring and the accepted directory's runner/documentation are updated. The final public name is `SDDEChannelEstimator`, slug is `shokri2026`, and output stem is `SDDEChannelEstimator.npz`. The archived internal base class of the same name is deliberately preserved byte-for-byte; its subclasses were defined before the public adapter rebinds the name.

## Tests completed for this update

| Check | Status |
|---|---|
| Frozen-prefix SHA-256 and byte comparison against PR #6 | PASS |
| Python syntax compilation of estimator and runner | PASS |
| Public adapter signature (48 effective constructor arguments) and runner argument order | PASS |
| Isolated adapter exact-value replay and runtime precision/device forwarding, using a sentinel archived constructor | PASS |
| Individually reject each of 48 conflicting constructor values using a sentinel archived constructor | PASS |
| Isolated runner with sentinel shared evaluator/result-store functions: canonical/smoke selection, stable slug and result name, recorded 48 values, reject alternate result name | PASS |
| Actual CPU inference, archived source/adapter/metadata-replay parity; root and paper-local export identity | PASS |
| CPU `torch.compile(backend="eager", fullgraph=False)` parity | PASS |
| Official shared CPU smoke benchmark and real result-store metadata replay | PASS |
| Fresh paired canonical GPU comparison of SDDE-GC versus V0.1 | NOT RUN |

An initial offline check was followed by an actual CPU integration run on the candidate commit `88a74acc47bed725ffc3bef699b98b9fe42e2825` (Python 3.12.16, PyTorch 2.11.0+cpu, Sionna 2.1.0, NumPy 2.4.4, SciPy 1.17.1). The frozen source, public root export and paper-local class identity were verified. The 48 fixed arguments were replayed, and all 48 conflicting overrides were individually rejected. On a deterministic synthetic resource grid (seed 20261220, 128 FFT bins, 14 symbols, 4 streams, 16 receive antennas, single precision), both channel and error-variance outputs were exactly equal for the archived estimator, adapter and metadata replay; all were finite and the variance was nonnegative. CPU eager-backend compilation also produced zero maximum absolute differences on both outputs. This is not an Inductor or CUDA compilation claim.

The actual shared CPU smoke runner completed with the upstream default smoke configuration (5 dB, one Monte Carlo batch of size two, setup seed 42, evaluation seed 2026). The smoke-only result directory contained finite nonnegative metrics, the stable NPZ filename, the expected fingerprint `8da5b8deddff41f070bd2687602ad001ec24fcbdd532d31fc0670e52622907c6`, all 48 recorded constructor values, and no assets. NPZ contents matched the returned metrics. No source-code or numerical setting was changed for the test. Smoke outputs are not canonical performance evidence and are not included here.

 The previous PR #6 documented actual synthetic CPU inference equality and author-side historical CPU/GPU smoke and canonical comparisons; see [its pinned implementation report](https://github.com/majdishokri/sionna-bench/blob/941404c0e49554122d10dee758ff540ae7823560/src/sionna/bench/mimo_ofdm_chest/papers/shokri2026sddev01/reports/implementation.md). Those tests precede this public-name migration. The historical canonical V0.1 archive and the accepted SDDE-GC result now have a documented same-fingerprint descriptive comparison in the PR description. They are separate runs, not a freshly paired experiment or a timing comparison.

## Paired validation plan

Use independent clean environments/worktrees for the pinned old revision and this candidate. Install the same upstream dependency versions, use the same device/precision, canonical configuration and shared benchmark random seeds, with separate empty output roots. For any future strictly paired canonical comparison, run each revision's CPU smoke command and then its canonical GPU benchmark:

```bash
# In each installed worktree; set OUT to a distinct empty directory
python -m sionna.bench.mimo_ofdm_chest.papers.shokri2026.run_benchmark \
  --smoke --device cpu --output-dir "$OUT/smoke-check"
python -m sionna.bench.mimo_ofdm_chest.papers.shokri2026.run_benchmark \
  --device cuda:0 --output-dir "$OUT/canonical"
```

Compare configuration fingerprints, all Eb/N0 conditions, NMSE, BER and BLER under matched conditions. Record full-pipeline elapsed time separately from isolated estimator latency; repeat timing on the same hardware, and do not use old leaderboard timing as a matched measurement. Retain both result metadata and exact commits; the previous SDDE-GC parameter set is replayed at the pinned old revision, not silently substituted into V0.1. Confirm the root import and paper-local export resolve to the same class. Existing checked-in results and leaderboard data remain untouched. No new numerical superiority, official ranking or maintainer acceptance is asserted.
