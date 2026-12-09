# SPDX-FileCopyrightText: 2026 Majdi Shokri & Sami Shokri
# SPDX-License-Identifier: Apache-2.0
"""Run the standalone SANAD Delay–Doppler Estimator with the measured constructor settings."""
import argparse
import os
from dataclasses import replace
from pathlib import Path

import torch
from sionna.bench.mimo_ofdm_chest.benchmarking import evaluate_channel_estimator
from sionna.bench.mimo_ofdm_chest.benchmarking.result_store import (
    prepare_paper_result_dir,
    record_result,
    resolve_constructor_arguments,
)
from sionna.bench.mimo_ofdm_chest.configs import smoke_config, umi_3gpp_config

from .estimator import SANADDelayDopplerEstimator

PAPER_SLUG = "sanad-delay-doppler"
FROZEN = {
    "doppler_limit": 0.005,
    "err_var_scale": 0.5,
    "gate_limit": 2.5,
    "margin": 12,
    "num_cols": 4,
    "num_rows": 4,
    "oversample": 8,
    "paths": 20,
    "refine_steps": 3,
    "residual_scale": 3.0,
    "residual_time_shrink": 0.0,
    "ridge": 1e-06,
    "spatial_scale": 0.125,
    "stop_scale": 3.0
}


def run_benchmark(cfg=umi_3gpp_config, *, smoke=False):
    settings = dict(FROZEN, num_rows=cfg.bs_num_rows, num_cols=cfg.bs_num_cols)
    cls = SANADDelayDopplerEstimator
    args = resolve_constructor_arguments(cls, tuple(settings), settings)
    directory = Path(prepare_paper_result_dir(cfg, PAPER_SLUG, smoke=smoke))
    name = cls.__name__
    result = evaluate_channel_estimator(cls, cfg, directory / f"{name}.npz", estimator_kwargs=args)
    record_result(cfg, PAPER_SLUG, cls, result_name=name, constructor_arguments=args, smoke=smoke)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device")
    parser.add_argument("--output-dir")
    parser.add_argument("--smoke", action="store_true")
    options = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = smoke_config if options.smoke else umi_3gpp_config
    if options.device:
        cfg = replace(cfg, device=options.device)
    if options.output_dir:
        cfg = replace(cfg, output_dir=options.output_dir)
    return run_benchmark(cfg, smoke=options.smoke)


if __name__ == "__main__":
    main()
