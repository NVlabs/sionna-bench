# SPDX-FileCopyrightText: Copyright (c) 2026 Fidel Makatia
# SPDX-License-Identifier: Apache-2.0
"""Benchmark runner and separate explicit asset preparation for Neumann et al. (2018)."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

import torch

from sionna.bench.mimo_ofdm_chest.benchmarking import (
    build_resource_grid,
    evaluate_channel_estimator,
)
from sionna.bench.mimo_ofdm_chest.benchmarking.result_store import (
    prepare_paper_result_dir,
    record_result,
    resolve_constructor_arguments,
)
from sionna.bench.mimo_ofdm_chest.configs import (
    SystemConfig,
    smoke_config,
    umi_3gpp_config,
)

from .asset import (
    PAPER_SLUG,
    generate_training_data,
    load_model,
    load_training_data,
    train_model,
)
from .estimator import (
    ACTIVATION_MODES,
    ACTIVATION_RELU,
    TRANSFORM_MODES,
    TRANSFORM_TOEPLITZ,
    CirculantMLChannelEstimator,
    LearnedMMSEChannelEstimator,
)

__all__ = ["prepare_assets", "run_benchmark"]


def prepare_assets(
    cfg: SystemConfig,
    *,
    asset_root: str | Path,
    smoke: bool = False,
    artifact_id: Optional[str] = None,
    training_data_manifest: Optional[str | Path] = None,
    transform_mode: str = TRANSFORM_TOEPLITZ,
    activation: str = ACTIVATION_RELU,
    num_layers: int = 2,
    snr_specific_weights: bool = True,
    learning_rate: Optional[float] = None,
    optimizer_batch_size: Optional[int] = None,
    epochs: Optional[int] = None,
    overwrite: bool = False,
    training_device: Optional[str] = None,
) -> Path:
    """Explicitly generate clean data and train the Neumann2018 filter bank externally."""
    resource_grid = build_resource_grid(cfg)
    selected_id = artifact_id or ("smoke" if smoke else "canonical")
    expected_purpose = "smoke" if smoke else "canonical"

    if training_data_manifest is None:
        data_settings: dict[str, Any] = (
            {
                "num_train_channels": 2,
                "num_validation_channels": 2,
                "generation_batch_size": 1,
                "train_seed": 18100000,
                "validation_seed": 18110000,
                "purpose": "smoke",
            }
            if smoke
            else {"purpose": "canonical"}
        )
        training_data_manifest = generate_training_data(
            resource_grid,
            cfg,
            asset_root=asset_root,
            artifact_id=f"{selected_id}-data",
            overwrite=overwrite,
            **data_settings,
        )

    _, _, dataset_manifest = load_training_data(
        resource_grid,
        cfg,
        manifest_path=training_data_manifest,
    )
    if dataset_manifest["generation_recipe"].get("purpose") != expected_purpose:
        raise ValueError(
            f"Preparation requires {expected_purpose!r} data; refusing mismatched dataset."
        )

    train_settings: dict[str, Any] = (
        {
            "epochs": 1 if epochs is None else int(epochs),
            "optimizer_batch_size": (
                64 if optimizer_batch_size is None else int(optimizer_batch_size)
            ),
            "learning_rate": (
                5e-4 if learning_rate is None else float(learning_rate)
            ),
            "hier_steps": 0,
            "patience_epochs": 0,
            "initialization_seed": 18120000,
            "noise_seed": 18130000,
            "validation_noise_seed": 18140000,
        }
        if smoke
        else {
            **(
                {"epochs": int(epochs)}
                if epochs is not None
                else {}
            ),
            **(
                {"optimizer_batch_size": int(optimizer_batch_size)}
                if optimizer_batch_size is not None
                else {}
            ),
            **(
                {"learning_rate": float(learning_rate)}
                if learning_rate is not None
                else {}
            ),
        }
    )

    _, _, _, model_manifest = train_model(
        resource_grid,
        cfg,
        training_data_manifest=training_data_manifest,
        asset_root=asset_root,
        artifact_id=selected_id,
        transform_mode=transform_mode,
        activation=activation,
        num_layers=num_layers,
        snr_specific_weights=snr_specific_weights,
        training_device=training_device,
        overwrite=overwrite,
        **train_settings,
    )
    return model_manifest


def run_benchmark(
    cfg: SystemConfig,
    *,
    asset_root: Optional[str | Path] = None,
    artifact_id: Optional[str] = None,
    smoke: bool = False,
    method: str = "learned",
    transform_mode: Optional[str] = None,
    activation: Optional[str] = None,
    num_layers: Optional[int] = None,
    snr_specific_weights: bool = True,
    interpolation_type: Optional[str] = None,
    err_var_scale: Optional[float] = None,
) -> dict[str, Any]:
    """Strictly load prepared assets (when learned) and evaluate via the shared pipeline."""
    rx_shape = (int(cfg.bs_num_rows), int(cfg.bs_num_cols))
    output = Path(prepare_paper_result_dir(cfg, PAPER_SLUG, smoke=smoke))

    if method == "circulant_ml":
        ml_args: dict[str, Any] = {"receive_array_shape": rx_shape}
        if interpolation_type is not None:
            ml_args["interpolation_type"] = interpolation_type
        if err_var_scale is not None:
            ml_args["err_var_scale"] = err_var_scale
        name = CirculantMLChannelEstimator.__name__
        result = evaluate_channel_estimator(
            CirculantMLChannelEstimator,
            cfg,
            output / f"{name}.npz",
            estimator_kwargs=ml_args,
        )
        effective = resolve_constructor_arguments(
            CirculantMLChannelEstimator,
            ("receive_array_shape", "interpolation_type", "err_var_scale"),
            ml_args,
        )
        record_result(
            cfg,
            PAPER_SLUG,
            CirculantMLChannelEstimator,
            result_name=name,
            constructor_arguments=effective,
            asset_manifests=[],
            smoke=smoke,
        )
        return {name: result}

    if method != "learned":
        raise ValueError(
            f"Unknown method {method!r}; choose 'learned' or 'circulant_ml'."
        )

    resource_grid = build_resource_grid(cfg)
    ctor_overrides: dict[str, Any] = {"receive_array_shape": rx_shape}
    if transform_mode is not None:
        ctor_overrides["transform_mode"] = transform_mode
    if activation is not None:
        ctor_overrides["activation"] = activation
    if num_layers is not None:
        ctor_overrides["num_layers"] = num_layers
    if interpolation_type is not None:
        ctor_overrides["interpolation_type"] = interpolation_type
    if err_var_scale is not None:
        ctor_overrides["err_var_scale"] = err_var_scale

    effective = resolve_constructor_arguments(
        LearnedMMSEChannelEstimator,
        (
            "receive_array_shape",
            "transform_mode",
            "activation",
            "num_layers",
            "interpolation_type",
            "err_var_scale",
        ),
        ctor_overrides,
    )

    states, power, noise_vars, manifest = load_model(
        resource_grid,
        cfg,
        asset_root=asset_root,
        artifact_id=artifact_id or ("smoke" if smoke else "canonical"),
        transform_mode=str(effective["transform_mode"]),
        activation=str(effective["activation"]),
        num_layers=int(effective["num_layers"]),
        snr_specific_weights=snr_specific_weights,
        expected_purpose="smoke" if smoke else "canonical",
    )

    name = LearnedMMSEChannelEstimator.__name__
    result = evaluate_channel_estimator(
        LearnedMMSEChannelEstimator,
        cfg,
        output / f"{name}.npz",
        estimator_kwargs={
            "model_states": states,
            "channel_power": power,
            "model_noise_variances": noise_vars,
            **ctor_overrides,
        },
    )
    record_result(
        cfg,
        PAPER_SLUG,
        LearnedMMSEChannelEstimator,
        result_name=name,
        constructor_arguments=effective,
        asset_manifests=[manifest],
        smoke=smoke,
    )
    return {name: result}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-assets", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--asset-root", type=Path)
    parser.add_argument("--artifact-id")
    parser.add_argument("--training-data-manifest", type=Path)
    parser.add_argument("--overwrite-assets", action="store_true")
    parser.add_argument("--device")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--method",
        choices=("learned", "circulant_ml"),
        default="learned",
    )
    parser.add_argument("--transform-mode", choices=TRANSFORM_MODES)
    parser.add_argument("--activation", choices=ACTIVATION_MODES)
    parser.add_argument("--num-layers", type=int)
    parser.add_argument("--shared-snr-weights", action="store_true")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--optimizer-batch-size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument(
        "--interpolation-type",
        choices=("lin_time_avg", "lin", "nn"),
    )
    parser.add_argument("--err-var-scale", type=float)
    parser.add_argument("--torch-threads", type=int)
    parser.add_argument("--training-device")
    return parser.parse_args()


def _system_config_from_args(args: argparse.Namespace) -> SystemConfig:
    cfg = smoke_config if args.smoke else umi_3gpp_config
    overrides: dict[str, Any] = {}
    if args.device is not None:
        overrides["device"] = args.device
    if args.output_dir is not None:
        overrides["output_dir"] = str(args.output_dir)
    return replace(cfg, **overrides)


def main() -> None:
    args = _parse_args()
    if args.torch_threads is not None:
        torch.set_num_threads(args.torch_threads)
    cfg = _system_config_from_args(args)

    if args.prepare_assets:
        if args.asset_root is None:
            raise ValueError(
                "`--prepare-assets` requires an explicit external `--asset-root`."
            )
        print(
            prepare_assets(
                cfg,
                asset_root=args.asset_root,
                smoke=args.smoke,
                artifact_id=args.artifact_id,
                training_data_manifest=args.training_data_manifest,
                transform_mode=args.transform_mode or TRANSFORM_TOEPLITZ,
                activation=args.activation or ACTIVATION_RELU,
                num_layers=2 if args.num_layers is None else args.num_layers,
                snr_specific_weights=not args.shared_snr_weights,
                learning_rate=args.learning_rate,
                optimizer_batch_size=args.optimizer_batch_size,
                epochs=args.epochs,
                overwrite=args.overwrite_assets,
                training_device=args.training_device,
            )
        )
        return

    if (
        args.training_data_manifest is not None
        or args.overwrite_assets
        or args.training_device is not None
        or args.learning_rate is not None
        or args.optimizer_batch_size is not None
        or args.epochs is not None
    ):
        raise ValueError(
            "Training-data, optimizer, and overwrite options require `--prepare-assets`."
        )

    run_benchmark(
        cfg,
        asset_root=args.asset_root,
        artifact_id=args.artifact_id,
        smoke=args.smoke,
        method=args.method,
        transform_mode=args.transform_mode,
        activation=args.activation,
        num_layers=args.num_layers,
        snr_specific_weights=not args.shared_snr_weights,
        interpolation_type=args.interpolation_type,
        err_var_scale=args.err_var_scale,
    )


if __name__ == "__main__":
    main()
