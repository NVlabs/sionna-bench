# SPDX-FileCopyrightText: Copyright (c) 2026 Majdi Ahmad Shokri
# SPDX-License-Identifier: Apache-2.0
"""Run the frozen SDDE V0.1 upgrade using the shared Sionna benchmark."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Optional

import numpy as np

from sionna.bench.mimo_ofdm_chest.benchmarking import evaluate_channel_estimator
from sionna.bench.mimo_ofdm_chest.benchmarking.result_store import (
    prepare_paper_result_dir,
    record_result,
    resolve_constructor_arguments,
)
from sionna.bench.mimo_ofdm_chest.configs import SystemConfig, smoke_config, umi_3gpp_config

from .estimator import SDDEChannelEstimator

PAPER_SLUG = "shokri2026"

# Complete frozen publication settings; precision/device belong to SystemConfig.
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


def run_benchmark(cfg: Optional[SystemConfig] = None, *, result_name: str = SDDEChannelEstimator.__name__, smoke: bool = False) -> dict[str, np.ndarray]:
    """Evaluate and record the exact fixed inference parameters."""
    if cfg is None:
        cfg = smoke_config if smoke else umi_3gpp_config
    if result_name != SDDEChannelEstimator.__name__:
        raise ValueError("Result name must match the contributed estimator class.")
    effective = resolve_constructor_arguments(
        SDDEChannelEstimator,
        _ARGUMENT_NAMES,
        {},
    )
    output = Path(prepare_paper_result_dir(cfg, PAPER_SLUG, smoke=smoke))
    result = evaluate_channel_estimator(
        SDDEChannelEstimator, cfg, output / f"{result_name}.npz", estimator_kwargs=effective
    )
    record_result(
        cfg, PAPER_SLUG, SDDEChannelEstimator, result_name=result_name,
        constructor_arguments=effective, smoke=smoke,
    )
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device")
    parser.add_argument("--output-dir")
    parser.add_argument("--precision", choices=("single", "double"))
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-mc-batches", type=int)
    return parser.parse_args()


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
