# SPDX-FileCopyrightText: Copyright (c) 2026 Majdi Ahmad Shokri
# SPDX-License-Identifier: Apache-2.0
"""Run the exact frozen SANAD SDDE V0.1 source with Sionna Bench."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from sionna.bench.mimo_ofdm_chest.benchmarking import evaluate_channel_estimator
from sionna.bench.mimo_ofdm_chest.benchmarking.result_store import (
    prepare_paper_result_dir,
    record_result,
)
from sionna.bench.mimo_ofdm_chest.configs import SystemConfig, smoke_config, umi_3gpp_config
from .estimator import SSDEChannelEstimator

PAPER_SLUG = "shokri2026sddev01"
RESULT_NAME = "SANADSDDEV01ChannelEstimator"


def run_benchmark(
    cfg: SystemConfig = umi_3gpp_config, *, smoke: bool = False,
) -> dict[str, np.ndarray]:
    """Evaluate the publication's fixed constructor without parameter overrides."""
    # The frozen implementation rejects overrides of its five fixed parameters.
    # Empty kwargs precisely record the effective external constructor arguments;
    # the internal fixed values are documented in README.md.
    arguments = {}
    result_dir = Path(prepare_paper_result_dir(cfg, PAPER_SLUG, smoke=smoke))
    result = evaluate_channel_estimator(
        SSDEChannelEstimator, cfg, result_dir / f"{RESULT_NAME}.npz",
        estimator_kwargs=arguments,
    )
    record_result(
        cfg, PAPER_SLUG, SSDEChannelEstimator, result_name=RESULT_NAME,
        constructor_arguments=arguments, smoke=smoke,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    config = smoke_config if args.smoke else umi_3gpp_config
    overrides = {
        key: value for key, value in vars(args).items()
        if key != "smoke" and value is not None
    }
    run_benchmark(replace(config, **overrides), smoke=args.smoke)


if __name__ == "__main__":
    main()
