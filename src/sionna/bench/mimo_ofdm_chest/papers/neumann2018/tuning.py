# SPDX-FileCopyrightText: Copyright (c) 2026 Fidel Makatia
# SPDX-License-Identifier: Apache-2.0
"""Optuna algorithm tuning, paired confirmation, and detector-variance calibration for Neumann et al. (2018)."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from typing import Any, Optional

import torch

from sionna.bench.mimo_ofdm_chest.benchmarking import (
    build_cached_detector_scale_objective,
    build_cached_nmse_objective,
    build_resource_grid,
    evaluate_weighted_nmse_probe,
    tune_channel_estimator,
)
from sionna.bench.mimo_ofdm_chest.configs import SystemConfig, umi_3gpp_config
from sionna.bench.mimo_ofdm_chest.persistence import sha256_file, write_json_atomic

from .asset import (
    _runtime,
    generate_training_data,
    load_model,
    load_training_data,
    train_model,
)
from .estimator import (
    ACTIVATION_RELU,
    TRANSFORM_TOEPLITZ,
    LearnedMMSEChannelEstimator,
)

__all__ = ["run_tuning"]

TUNING_SNR_DBS: tuple[float, ...] = (-10.0, -5.0, 0.0, 5.0, 10.0)
TUNING_SNR_WEIGHTS: tuple[float, ...] = tuple(
    10.0 ** (s / 10.0) for s in TUNING_SNR_DBS
)
BATCH_SIZE_CHOICES: tuple[int, ...] = (4096, 8192, 16384, 32768)


def _round_sig3(value: float) -> float:
    if value == 0.0:
        return 0.0
    digits = 3 - 1 - int(math.floor(math.log10(abs(value))))
    return float(round(value, digits))


def _study_context(
    cfg: SystemConfig,
    kind: str,
    inputs: dict[str, Any],
) -> dict[str, Any]:
    runtime = _runtime()
    return {
        "context_version": 1,
        "study": kind,
        "completed_trial_target": 10,
        "config_fingerprint": cfg.config_fingerprint(),
        "source_files_sha256": runtime["source_files_sha256"],
        "dependencies": {
            key: runtime[key] for key in ("python", "torch", "numpy", "sionna")
        }
        | {"optuna": version("optuna"), "scipy": version("scipy")},
        "inputs": inputs,
    }


def _run_algorithm_study(
    cfg: SystemConfig,
    *,
    training_data_manifest: Path,
    asset_root: Path,
    output_dir: Path,
    incumbent_lr: float = 2e-3,
    incumbent_batch_size: int = 16384,
    sampler_seed: int = 18300000,
    probe_seed: int = 18310000,
    validation_seed: int = 18320000,
) -> dict[str, Any]:
    """Run the 10-trial 5-SNR weighted-NMSE Optuna study and 63x4 paired validation."""
    import optuna

    output_dir.mkdir(parents=True, exist_ok=True)
    rg = build_resource_grid(cfg)
    _, _, data_manifest = load_training_data(
        rg,
        cfg,
        manifest_path=training_data_manifest,
        expected_purpose="canonical",
    )

    context = _study_context(
        cfg,
        "training",
        {
            "training_data_manifest_sha256": sha256_file(training_data_manifest),
            "incumbent_lr": incumbent_lr,
            "incumbent_batch_size": incumbent_batch_size,
            "sampler_seed": sampler_seed,
            "probe_seed": probe_seed,
            "validation_seed": validation_seed,
            "tuning_snr_dbs": list(TUNING_SNR_DBS),
        },
    )
    write_json_atomic(output_dir / "study_context.json", context)

    objective_eval = build_cached_nmse_objective(
        LearnedMMSEChannelEstimator,
        cfg,
        ebno_dbs=TUNING_SNR_DBS,
        snr_weights=TUNING_SNR_WEIGHTS,
        num_mc_batches=3,
        batch_size=4,
        resource_grid=rg,
        seed=probe_seed,
    )

    def _fit_and_kwargs(
        artifact_id: str,
        lr: float,
        bsz: int,
    ) -> tuple[dict[str, Any], Path]:
        states, power, noise_vars, m_path = train_model(
            rg,
            cfg,
            training_data_manifest=training_data_manifest,
            asset_root=asset_root,
            artifact_id=artifact_id,
            transform_mode=TRANSFORM_TOEPLITZ,
            activation=ACTIVATION_RELU,
            num_layers=2,
            snr_specific_weights=True,
            training_snr_dbs=TUNING_SNR_DBS,
            epochs=20,
            max_examples_per_epoch=1048576,
            optimizer_batch_size=bsz,
            learning_rate=lr,
            patience_epochs=5,
            relative_min_delta=1e-4,
            overwrite=True,
        )
        return (
            {
                "model_states": states,
                "receive_array_shape": (cfg.bs_num_rows, cfg.bs_num_cols),
                "channel_power": power,
                "model_noise_variances": noise_vars,
                "transform_mode": TRANSFORM_TOEPLITZ,
                "activation": ACTIVATION_RELU,
                "num_layers": 2,
            },
            m_path,
        )

    storage = f"sqlite:///{(output_dir / 'study.db').resolve()}"
    sampler = optuna.samplers.TPESampler(seed=sampler_seed, n_startup_trials=5)
    study = optuna.create_study(
        study_name="neumann2018-training",
        storage=storage,
        direction="minimize",
        sampler=sampler,
        load_if_exists=True,
    )
    if len(study.trials) == 0:
        study.enqueue_trial(
            {
                "learning_rate": incumbent_lr,
                "optimizer_batch_size": incumbent_batch_size,
            }
        )
    elif any(
        t.state != optuna.trial.TrialState.COMPLETE for t in study.trials
    ):
        # Rebuild clean study replaying completed prefix without training, so
        # TPESampler RNG draws match an uninterrupted 10-trial run bit-for-bit!
        completed_prefix = [
            t
            for t in study.trials
            if t.state == optuna.trial.TrialState.COMPLETE
        ]
        optuna.delete_study(
            study_name="neumann2018-training",
            storage=storage,
        )
        sampler = optuna.samplers.TPESampler(
            seed=sampler_seed,
            n_startup_trials=5,
        )
        study = optuna.create_study(
            study_name="neumann2018-training",
            storage=storage,
            direction="minimize",
            sampler=sampler,
        )
        study.enqueue_trial(
            {
                "learning_rate": incumbent_lr,
                "optimizer_batch_size": incumbent_batch_size,
            }
        )
        for old_t in completed_prefix:
            def _replay(trial: optuna.Trial, _val: float = float(old_t.value), _sha: Any = old_t.user_attrs.get("manifest_sha256")) -> float:
                _ = trial.suggest_float("learning_rate", 1e-5, 3e-3, log=True)
                _ = trial.suggest_categorical(
                    "optimizer_batch_size",
                    list(BATCH_SIZE_CHOICES),
                )
                if _sha is not None:
                    trial.set_user_attr("manifest_sha256", _sha)
                return _val

            study.optimize(_replay, n_trials=1)

    started = time.perf_counter()

    def _trial_fn(trial: optuna.Trial) -> float:
        lr = float(trial.suggest_float("learning_rate", 1e-5, 3e-3, log=True))
        bsz = int(
            trial.suggest_categorical(
                "optimizer_batch_size",
                list(BATCH_SIZE_CHOICES),
            )
        )
        kw, m_path = _fit_and_kwargs(f"trial-{trial.number:02d}", lr, bsz)
        trial.set_user_attr("manifest_sha256", sha256_file(m_path))
        val = float(objective_eval(kw))
        print(
            f"  [Trial {trial.number:02d}] lr={lr:.6e} bsz={bsz:5d} -> weighted_NMSE={val:.8e}",
            flush=True,
        )
        return val

    completed_now = sum(
        t.state == optuna.trial.TrialState.COMPLETE for t in study.trials
    )
    if completed_now < 10:
        study.optimize(_trial_fn, n_trials=10 - completed_now)

    study_seconds = time.perf_counter() - started
    best_trial = study.best_trial
    raw_lr = float(best_trial.params["learning_rate"])
    raw_bsz = int(best_trial.params["optimizer_batch_size"])
    rounded_lr = _round_sig3(raw_lr)

    # Independent paired confirmation on 63x4 realizations across the 5 tuning SNRs
    val_started = time.perf_counter()
    inc_kw, inc_manifest = _fit_and_kwargs(
        "paired-incumbent",
        incumbent_lr,
        incumbent_batch_size,
    )
    inc_nmse = evaluate_weighted_nmse_probe(
        LearnedMMSEChannelEstimator,
        cfg,
        inc_kw,
        ebno_dbs=TUNING_SNR_DBS,
        snr_weights=TUNING_SNR_WEIGHTS,
        num_mc_batches=63,
        batch_size=4,
        resource_grid=rg,
        seed=validation_seed,
    )

    if rounded_lr == incumbent_lr and raw_bsz == incumbent_batch_size:
        cand_nmse = inc_nmse
        cand_manifest = inc_manifest
        adopted = False
    else:
        cand_kw, cand_manifest = _fit_and_kwargs(
            "paired-challenger",
            rounded_lr,
            raw_bsz,
        )
        cand_nmse = evaluate_weighted_nmse_probe(
            LearnedMMSEChannelEstimator,
            cfg,
            cand_kw,
            ebno_dbs=TUNING_SNR_DBS,
            snr_weights=TUNING_SNR_WEIGHTS,
            num_mc_batches=63,
            batch_size=4,
            resource_grid=rg,
            seed=validation_seed,
        )
        adopted = bool(cand_nmse < inc_nmse)

    selected_lr = rounded_lr if adopted else incumbent_lr
    selected_bsz = raw_bsz if adopted else incumbent_batch_size
    summary = {
        "study": "training",
        "completed_trials": sum(
            t.state == optuna.trial.TrialState.COMPLETE for t in study.trials
        ),
        "failed_trials": sum(
            t.state == optuna.trial.TrialState.FAIL for t in study.trials
        ),
        "pruned_trials": sum(
            t.state == optuna.trial.TrialState.PRUNED for t in study.trials
        ),
        "data_manifest_sha256": sha256_file(training_data_manifest),
        "independent_train_channels": data_manifest["generation_recipe"][
            "num_train_channels"
        ],
        "independent_validation_channels": data_manifest["generation_recipe"][
            "num_validation_channels"
        ],
        "raw_winner": {
            "trial_number": best_trial.number,
            "learning_rate": raw_lr,
            "optimizer_batch_size": raw_bsz,
            "probe_weighted_nmse": float(best_trial.value),
        },
        "rounded_challenger": {
            "learning_rate": rounded_lr,
            "optimizer_batch_size": raw_bsz,
            "paired_weighted_nmse": float(cand_nmse),
            "manifest_sha256": sha256_file(cand_manifest),
        },
        "incumbent": {
            "learning_rate": incumbent_lr,
            "optimizer_batch_size": incumbent_batch_size,
            "paired_weighted_nmse": float(inc_nmse),
            "manifest_sha256": sha256_file(inc_manifest),
        },
        "adopted_challenger": adopted,
        "selected_recipe": {
            "learning_rate": selected_lr,
            "optimizer_batch_size": selected_bsz,
        },
        "study_seconds": study_seconds,
        "paired_validation_seconds": time.perf_counter() - val_started,
        "trials": [
            {
                "number": t.number,
                "state": str(t.state.name),
                "params": dict(t.params),
                "value": None if t.value is None else float(t.value),
            }
            for t in study.trials
        ],
    }
    write_json_atomic(output_dir / "training_study_summary.json", summary)
    return summary


def _run_variance_calibration(
    cfg: SystemConfig,
    *,
    asset_root: Path,
    artifact_id: str,
    output_dir: Path,
    incumbent_scale: float = 1.0,
    calibration_seed: int = 18330000,
    validation_seed: int = 18340000,
    sampler_seed: int = 18350000,
) -> dict[str, Any]:
    """Run the 10-trial 10 dB BLER detector-variance calibration and 63x4 paired validation."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rg = build_resource_grid(cfg)
    states, power, noise_vars, model_manifest = load_model(
        rg,
        cfg,
        asset_root=asset_root,
        artifact_id=artifact_id,
        expected_purpose="canonical",
    )
    base_kwargs = {
        "model_states": states,
        "receive_array_shape": (cfg.bs_num_rows, cfg.bs_num_cols),
        "channel_power": power,
        "model_noise_variances": noise_vars,
        "transform_mode": TRANSFORM_TOEPLITZ,
        "activation": ACTIVATION_RELU,
        "num_layers": 2,
    }

    cal_started = time.perf_counter()
    cal_objective = build_cached_detector_scale_objective(
        LearnedMMSEChannelEstimator,
        cfg,
        base_kwargs,
        scale_argument="err_var_scale",
        ebno_dbs=(10.0,),
        num_mc_batches=63,
        batch_size=4,
        resource_grid=rg,
        seed=calibration_seed,
        detector_metric="bler",
    )

    def _suggest_scale(
        trial: Any,
        _cfg: SystemConfig,
        _rg: Any,
    ) -> dict[str, Any]:
        return {
            "err_var_scale": float(
                trial.suggest_float("err_var_scale", 1e-3, 1.0, log=True)
            )
        }

    storage = f"sqlite:///{(output_dir / 'variance_study.db').resolve()}"
    study = tune_channel_estimator(
        LearnedMMSEChannelEstimator,
        cfg,
        _suggest_scale,
        output_dir=output_dir,
        ebno_dbs=(10.0,),
        objective_metric="detector",
        detector_metric="bler",
        n_trials=10,
        sampler_seed=sampler_seed,
        probe_seed=calibration_seed,
        study_name="neumann2018-variance",
        storage=storage,
        estimator_objective=cal_objective,
    )
    cal_seconds = time.perf_counter() - cal_started

    best_trial = study.best_trial
    raw_scale = float(best_trial.params["err_var_scale"])
    rounded_scale = _round_sig3(raw_scale)

    val_started = time.perf_counter()
    val_objective = build_cached_detector_scale_objective(
        LearnedMMSEChannelEstimator,
        cfg,
        base_kwargs,
        scale_argument="err_var_scale",
        ebno_dbs=(10.0,),
        num_mc_batches=63,
        batch_size=4,
        resource_grid=rg,
        seed=validation_seed,
        detector_metric="bler",
    )
    incumbent_bler = float(val_objective({"err_var_scale": incumbent_scale}))
    challenger_bler = float(val_objective({"err_var_scale": rounded_scale}))
    adopted = bool(challenger_bler < incumbent_bler)
    selected_scale = rounded_scale if adopted else incumbent_scale

    summary = {
        "study": "variance",
        "model_manifest_sha256": sha256_file(model_manifest),
        "completed_trials": len(study.trials),
        "calibration_ebno_db": 10.0,
        "calibration_mc_batches": 63,
        "calibration_batch_size": 4,
        "calibration_seed": calibration_seed,
        "validation_seed": validation_seed,
        "sampler_seed": sampler_seed,
        "raw_winner": {
            "trial_number": best_trial.number,
            "err_var_scale": raw_scale,
            "calibration_bler": float(best_trial.value),
        },
        "rounded_challenger": {
            "err_var_scale": rounded_scale,
            "paired_validation_bler": challenger_bler,
        },
        "incumbent": {
            "err_var_scale": incumbent_scale,
            "paired_validation_bler": incumbent_bler,
        },
        "adopted_challenger": adopted,
        "selected_err_var_scale": selected_scale,
        "calibration_seconds": cal_seconds,
        "validation_seconds": time.perf_counter() - val_started,
        "trials": [
            {
                "number": t.number,
                "err_var_scale": float(t.params["err_var_scale"]),
                "bler": float(t.value),
            }
            for t in study.trials
        ],
    }
    write_json_atomic(output_dir / "variance_study_summary.json", summary)
    return summary


def run_tuning(
    cfg: SystemConfig = umi_3gpp_config,
    *,
    study: str = "variance",
    asset_root: str | Path,
    output_dir: str | Path,
    training_data_manifest: Optional[str | Path] = None,
    artifact_id: str = "canonical",
) -> dict[str, Any]:
    """Entry point for algorithm hyperparameter tuning or detector-variance calibration."""
    asset_path = Path(asset_root)
    out_path = Path(output_dir)
    rg = build_resource_grid(cfg)
    if study == "training":
        if training_data_manifest is None:
            data_manifest = generate_training_data(
                rg,
                cfg,
                asset_root=asset_path,
                artifact_id="canonical-data",
                purpose="canonical",
            )
        else:
            data_manifest = Path(training_data_manifest)
        return _run_algorithm_study(
            cfg,
            training_data_manifest=data_manifest,
            asset_root=asset_path,
            output_dir=out_path,
        )
    if study == "variance":
        return _run_variance_calibration(
            cfg,
            asset_root=asset_path,
            artifact_id=artifact_id,
            output_dir=out_path,
        )
    raise ValueError(f"Unsupported study {study!r}; choose 'training' or 'variance'.")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--study",
        choices=("training", "variance"),
        default="variance",
    )
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--training-data-manifest", type=Path)
    parser.add_argument("--artifact-id", default="canonical")
    parser.add_argument("--device")
    parser.add_argument("--torch-threads", type=int)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.torch_threads is not None:
        torch.set_num_threads(args.torch_threads)
    cfg = (
        replace(umi_3gpp_config, device=args.device)
        if args.device is not None
        else umi_3gpp_config
    )
    result = run_tuning(
        cfg,
        study=args.study,
        asset_root=args.asset_root,
        output_dir=args.output_dir,
        training_data_manifest=args.training_data_manifest,
        artifact_id=args.artifact_id,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
