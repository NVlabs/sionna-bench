# Implementation report

## From pilot observations to detector inputs

Each active pilot yields one spatial LS vector. The learned estimator uses
training-set channel power to normalize that vector, applies a 2D spatial
transform, predicts real filter weights from spectral power and reconstructs
the channel with the adjoint transform. Sionna interpolates between pilots.

The per-SNR bank uses the closest log-variance checkpoint for each vector.
A zero variance is clamped to the smallest positive normal value of its dtype
for the logarithm. Ties select the first checkpoint in bank order. A shared
model instead uses spectral power divided by one plus normalized noise
variance, matching the shared training path.

## Training and calibration

The optimizer search uses `learning_rate` log-uniform `[1e-5, 3e-3]`, `optimizer_batch_size` categorical `{4096, 8192, 16384, 32768}`, TPE sampler seed `18300000` (`n_startup_trials = 5`), cached 5-SNR probe (`{-10, -5, 0, 5, 10}` dB, `3×4` realizations/SNR, seed `18310000`).
Use seed 18320000 for paired confirmation with 63 batches of four per SNR.

Freeze the eleven checkpoints before calibrating the detector. The ten-trial
TPE study uses sampler seed 18350000 and a log-uniform scale from 0.001 to 1.
Calibration and confirmation use independent 10 dB samples with seeds
18330000 and 18340000. The rounded scale of 0.351 is a detector heuristic.
It does not estimate a posterior covariance. Follow the [paired sweep](../README.md#run-the-estimator)
to assess generalization without tuning on evaluation data.

## Regression checks

- Compare mixed-SNR output against concatenated single-snapshot calls using
  interleaved low, high and repeated noise levels. Permute rows and invert
  the permutation before comparing channel estimates and error variances.
- Test zero noise and verify that the bank rejects negative, nonfinite or
  antenna-dependent variances within a snapshot.
- Check the transform adjoint identity and reconstruction in double precision
  on rectangular and square arrays. Compare FFT convolution with a direct
  periodic sum and check the circulant ML zero-noise limit.
- Compare eager and compiled output for both precisions. Allow graph breaks
  for per-SNR routing. Check both ReLU and softmax networks.
- Reload the prepared assets read-only and verify that smoke assets cannot
  be used for canonical evaluation. Keep all generated files outside Git.
