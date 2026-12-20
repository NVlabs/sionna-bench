# SPDX-FileCopyrightText: Copyright (c) 2026 Majdi Ahmad Shokri
# SPDX-License-Identifier: Apache-2.0
"""Run the exact frozen SANAD SDDE V0.1 source with Sionna Bench."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from sionna.bench.mimo_ofdm_chest.benchmarking import evaluate_channel_estimator
from sionna.bench.mimo_ofdm_chest.benchmarking.result_store import (
    prepare_paper_result_dir,
    record_result,
    resolve_constructor_arguments,
)
from sionna.bench.mimo_ofdm_chest.configs import SystemConfig, smoke_config, umi_3gpp_config
from .estimator import SANADSDDEV01ChannelEstimator

PAPER_SLUG = "shokri2026sddev01"
RESULT_NAME = SANADSDDEV01ChannelEstimator.__name__

# Record all behavior-relevant constructor values. Runtime precision/device
# are already recorded by the shared configuration. No defaults are mirrored.
_ARGUMENT_NAMES = (
    'paths', 'oversample', 'margin', 'stop_scale',
    'residual_scale', 'ridge', 'refine_steps', 'doppler_limit',
    'spatial_scale', 'residual_time_shrink', 'pool_residual_power', 'adaptive_stop',
    'riemannian_residual', 'karcher_steps', 'snr_pivot', 'var_floor',
    'num_rows', 'num_cols', 'gate_limit', 'err_var_scale',
    'huber_alpha', 'snr_adaptive', 'snr_transition_db', 'snr_temperature_db',
    'v5_adaptive_stop', 'v5_adaptive_ridge', 'ridge_transition_db', 'ridge_temperature_db',
    'collect_diagnostics', 'path_adaptive_ridge', 'path_snr_pivot', 'projection_pursuit',
    'complementary_adaptation', 'v8_transition_db', 'v8_temperature_db', 'napcs_beta',
    'jnar_debias', 'ncrr_eta', 'carr_kappa', 'acarr_kappa_low',
    'acarr_kappa_high', 'acarr_transition_db', 'acarr_temperature_db', 'nacr_strength',
    'nacr_high', 'cacr_eta', 'nassr_relax', 'nassr_beta',
)


def run_benchmark(
    cfg: Optional[SystemConfig] = None, *, smoke: bool = False,
) -> dict[str, np.ndarray]:
    """Evaluate the frozen estimator using the standard shared configuration."""
    if cfg is None:
        cfg = smoke_config if smoke else umi_3gpp_config

    effective_arguments = resolve_constructor_arguments(
        SANADSDDEV01ChannelEstimator, _ARGUMENT_NAMES, {},
    )
    result_dir = Path(prepare_paper_result_dir(cfg, PAPER_SLUG, smoke=smoke))
    result = evaluate_channel_estimator(
        SANADSDDEV01ChannelEstimator, cfg, result_dir / f"{RESULT_NAME}.npz",
        estimator_kwargs={},
    )
    record_result(
        cfg, PAPER_SLUG, SANADSDDEV01ChannelEstimator, result_name=RESULT_NAME,
        constructor_arguments=effective_arguments, smoke=smoke,
    )
    return result


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device")
    parser.add_argument("--output-dir")
    return parser.parse_args(argv)


def _system_config_from_args(args: argparse.Namespace) -> SystemConfig:
    cfg = smoke_config if args.smoke else umi_3gpp_config
    overrides = {
        key: value for key, value in vars(args).items()
        if key != "smoke" and value is not None
    }
    return replace(cfg, **overrides)


def main() -> None:
    args = _parse_args()
    run_benchmark(_system_config_from_args(args), smoke=args.smoke)


if __name__ == "__main__":
    main()
