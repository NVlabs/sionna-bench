# SPDX-FileCopyrightText: Copyright (c) 2026 Fidel Makatia
# SPDX-License-Identifier: Apache-2.0
"""Dataset generation, training, and Schema-2 model assets for Neumann et al. (2018)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import shutil
import tempfile
import time
from collections.abc import Sequence
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from sionna.phy.channel import GenerateOFDMChannel
from sionna.phy.object import Object
from sionna.phy.ofdm import ResourceGrid
from sionna.phy.ofdm.channel_estimation import _PilotGroupMixin
from sionna.phy.utils import ebnodb2no

from sionna.bench.mimo_ofdm_chest.asset_store import (
    build_asset_manifest,
    external_asset_dir,
    load_asset_manifest,
    paper_asset_dir,
)
from sionna.bench.mimo_ofdm_chest.benchmarking import (
    build_channel_source,
    set_random_seed,
)
from sionna.bench.mimo_ofdm_chest.configs import SystemConfig
from sionna.bench.mimo_ofdm_chest.persistence import (
    sha256_file,
    write_json_atomic,
    write_npz_atomic,
)

from .estimator import (
    ACTIVATION_MODES,
    ACTIVATION_RELU,
    TRANSFORM_MODES,
    TRANSFORM_TOEPLITZ,
    CircularMMSEFilterNet,
    _adjoint_q_transform,
    _forward_q_transform,
    _transform_shape,
)

__all__ = [
    "generate_training_data",
    "load_model",
    "load_training_data",
    "train_model",
]

PAPER_SLUG = "neumann2018"
_DATA_ASSET_TYPE = "learned-mmse-training-data"
_MODEL_ASSET_TYPE = "learned-mmse-filter-bank"


class _PilotGroups(Object, _PilotGroupMixin):
    def __init__(self, resource_grid: ResourceGrid, cfg: SystemConfig) -> None:
        super().__init__(precision=cfg.precision, device=cfg.device)
        self._init_pilot_groups(resource_grid.pilot_pattern, group_over=())


def _tensor_identity(value: torch.Tensor) -> dict[str, Any]:
    array = value.detach().cpu().contiguous().numpy()
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "sha256": hashlib.sha256(array.tobytes(order="C")).hexdigest(),
    }


def _seed(role: str, base: int, index_a: int = 0, index_b: int = 0) -> int:
    """Stable SHA-256 RNG derivation independent of Python's randomized hash()."""
    key = json.dumps(
        ["neumann2018-rng-v1", role, int(base), int(index_a), int(index_b)],
        separators=(",", ":"),
    )
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little") % (
        2**63 - 1
    )


def _runtime() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "source_files_sha256": {
            name: sha256_file(Path(__file__).with_name(name))
            for name in ("estimator.py", "asset.py", "tuning.py", "run_benchmark.py")
            if Path(__file__).with_name(name).is_file()
        },
        "torch": str(torch.__version__),
        "numpy": str(np.__version__),
        "sionna": version("sionna"),
        "torch_threads": torch.get_num_threads(),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def _data_compatibility(
    resource_grid: ResourceGrid,
    cfg: SystemConfig,
) -> dict[str, Any]:
    if cfg.direction != "uplink" or cfg.bs_polarization != "single":
        raise ValueError(
            "Neumann2018 assets require an uplink single-polarized receive array."
        )
    if cfg.ue_polarization != "single" or cfg.num_streams_per_tx != 1:
        raise ValueError(
            "Neumann2018 data generation requires single-antenna, single-stream UEs."
        )
    groups = _PilotGroups(resource_grid, cfg)
    values = groups._gather_pilot_groups(resource_grid.pilot_pattern.pilots)
    pilot_powers = values.abs().square()
    if int(pilot_powers.numel()) < 1 or not bool(
        torch.allclose(pilot_powers, pilot_powers.reshape(-1)[0])
    ):
        raise ValueError(
            "Neumann2018 per-SNR filter banks require equal-power active pilots."
        )
    snapshot = cfg.config_snapshot()
    return {
        "data_version": "neumann2018-data-v1",
        "system": snapshot["system"],
        "channel_source": snapshot["channel_source"],
        "source_precision": cfg.precision,
        "receive_array_shape": [int(cfg.bs_num_rows), int(cfg.bs_num_cols)],
        "antenna_order": "row-plus-rows-times-column",
        "normalization": "pooled-training-only-mean-complex-entry-power",
        "pooling": "all-active-pilot-receive-vectors-equal-weight",
        "pilot_groups": {
            "coordinates": _tensor_identity(groups._pilot_group_coords),
            "values": _tensor_identity(values),
            "powers": _tensor_identity(pilot_powers),
        },
    }


def _model_compatibility(
    resource_grid: ResourceGrid,
    cfg: SystemConfig,
    *,
    transform_mode: str,
    activation: str,
    num_layers: int,
    snr_specific_weights: bool,
    training_snr_dbs: list[float],
) -> dict[str, Any]:
    base = _data_compatibility(resource_grid, cfg)
    shape = (int(cfg.bs_num_rows), int(cfg.bs_num_cols))
    spec_shape = _transform_shape(shape, transform_mode)
    return {
        **base,
        "model_version": "neumann2018-convnn-v1",
        "architecture": {
            "transform_mode": str(transform_mode),
            "activation": str(activation),
            "num_layers": int(num_layers),
            "spectral_shape": [int(spec_shape[0]), int(spec_shape[1])],
            "parameters_per_snr": int(2 * num_layers * spec_shape[0] * spec_shape[1]),
        },
        "snr_specific_weights": bool(snr_specific_weights),
        "training_snr_dbs": [float(s) for s in training_snr_dbs],
    }


def _asset_dir(
    cfg: SystemConfig,
    asset_type: str,
    artifact_id: str,
    asset_root: Optional[str | Path],
) -> Path:
    if asset_root is None:
        return paper_asset_dir(cfg, asset_type, artifact_id, __file__)
    return external_asset_dir(
        cfg,
        PAPER_SLUG,
        asset_type,
        artifact_id,
        asset_root=asset_root,
    )


def _temporary_destination(target: Path, overwrite: bool) -> Path:
    if target.exists() and not overwrite:
        raise FileExistsError(f"Asset destination already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=target.parent))


def _publish(temporary: Path, target: Path, overwrite: bool) -> None:
    if target.exists():
        if not overwrite:
            raise FileExistsError(target)
        backup = target.with_name(f".{target.name}-replaced-{time.time_ns()}")
        os.replace(target, backup)
        try:
            os.replace(temporary, target)
        except BaseException:
            os.replace(backup, target)
            raise
        shutil.rmtree(backup)
    else:
        os.replace(temporary, target)


def _resolve_snr_dbs(
    cfg: SystemConfig,
    training_snr_dbs: Optional[Sequence[float]],
) -> list[float]:
    if training_snr_dbs is not None:
        vals = [float(x) for x in training_snr_dbs]
        if not vals:
            raise ValueError("`training_snr_dbs` cannot be empty.")
        return vals
    return [float(x) for x in cfg.snr_db_range()]


def _pilot_power(resource_grid: ResourceGrid, cfg: SystemConfig) -> float:
    groups = _PilotGroups(resource_grid, cfg)
    values = groups._gather_pilot_groups(resource_grid.pilot_pattern.pilots)
    powers = values.abs().square().detach().cpu()
    return float(powers.reshape(-1)[0].item())


def _normalized_pilot_noise_variances(
    resource_grid: ResourceGrid,
    cfg: SystemConfig,
    snr_dbs: Sequence[float],
    channel_power: float,
) -> np.ndarray:
    p_pow = _pilot_power(resource_grid, cfg)
    out = []
    for ebno_db in snr_dbs:
        no = float(
            ebnodb2no(
                torch.tensor(float(ebno_db), dtype=torch.float32),
                cfg.num_bits_per_symbol,
                cfg.coderate,
                resource_grid,
                precision="single",
                device="cpu",
            ).item()
        )
        out.append((no / p_pow) / channel_power)
    return np.asarray(out, dtype=np.float64)


def _is_relative_loss_improvement(
    loss: float,
    best_loss: float,
    *,
    relative_min_delta: float,
) -> bool:
    if not math.isfinite(loss):
        return False
    if not math.isfinite(best_loss):
        return True
    threshold = best_loss - abs(best_loss) * float(relative_min_delta)
    return loss < threshold


def generate_training_data(
    resource_grid: ResourceGrid,
    cfg: SystemConfig,
    *,
    asset_root: str | Path,
    artifact_id: str = "canonical-data",
    num_train_channels: int = 6400,
    num_validation_channels: int = 256,
    generation_batch_size: int = 16,
    train_seed: int = 18250000,
    validation_seed: int = 18260000,
    purpose: str = "canonical",
    overwrite: bool = False,
) -> Path:
    """Generate and persist a deterministic bank of clean active-pilot receive vectors."""
    for name, count in (
        ("num_train_channels", num_train_channels),
        ("num_validation_channels", num_validation_channels),
        ("generation_batch_size", generation_batch_size),
    ):
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"`{name}` must be a positive integer.")
    train_batches = math.ceil(num_train_channels / generation_batch_size)
    val_batches = math.ceil(num_validation_channels / generation_batch_size)
    if max(train_seed, validation_seed) <= min(
        train_seed + train_batches - 1,
        validation_seed + val_batches - 1,
    ):
        raise ValueError("Training and validation propagation seed ranges overlap.")

    compatibility = _data_compatibility(resource_grid, cfg)
    target = _asset_dir(cfg, _DATA_ASSET_TYPE, artifact_id, asset_root)
    temporary = _temporary_destination(target, overwrite)
    started = time.perf_counter()

    groups = _PilotGroups(resource_grid, cfg)
    coords = groups._pilot_group_coords[:, 0]
    num_groups = int(coords.shape[0])
    recipe = {
        "num_train_channels": int(num_train_channels),
        "num_validation_channels": int(num_validation_channels),
        "generation_batch_size": int(generation_batch_size),
        "train_seed": int(train_seed),
        "validation_seed": int(validation_seed),
        "purpose": str(purpose),
        "seed_addressing": "split-base-plus-batch-index",
    }

    training_power_sum = 0.0
    training_sum = 0j
    try:
        for split, count, base in (
            ("train", num_train_channels, train_seed),
            ("validation", num_validation_channels, validation_seed),
        ):
            array = np.lib.format.open_memmap(
                temporary / f"{split}.npy",
                mode="w+",
                dtype=np.complex64,
                shape=(count, num_groups, cfg.num_rx_ant),
            )
            set_random_seed(base)
            source = build_channel_source(cfg, resource_grid)
            generator = GenerateOFDMChannel(
                source.channel_model,
                resource_grid,
                normalize_channel=False,
                precision=cfg.precision,
                device=cfg.device,
            )
            with torch.no_grad():
                for batch, offset in enumerate(range(0, count, generation_batch_size)):
                    size = min(generation_batch_size, count - offset)
                    set_random_seed(base + batch)
                    source.sample(size)
                    channels = generator(size)
                    vectors = channels[
                        :, :, :, coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3]
                    ]
                    vectors = vectors.movedim(-2, -1).reshape(
                        size,
                        num_groups,
                        cfg.num_rx_ant,
                    )
                    values = vectors.cpu().numpy().astype(np.complex64)
                    if not np.isfinite(values).all():
                        raise ValueError(
                            "Channel generation produced non-finite values."
                        )
                    array[offset : offset + size] = values
                    if split == "train":
                        training_power_sum += float(
                            np.square(np.abs(values).astype(np.float64)).sum()
                        )
                        training_sum += complex(values.astype(np.complex128).sum())
            array.flush()
            del array

        num_entries = num_train_channels * num_groups * cfg.num_rx_ant
        power = training_power_sum / num_entries
        if not math.isfinite(power) or power <= 0.0:
            raise ValueError("Training bank has invalid population channel power.")

        write_npz_atomic(
            temporary / "normalization.npz",
            channel_power=np.asarray(power, dtype=np.float64),
        )
        manifest = build_asset_manifest(
            cfg=cfg,
            asset_type=_DATA_ASSET_TYPE,
            artifact_id=artifact_id,
            compatibility=compatibility,
            generation_recipe=recipe,
            payload_paths=[
                temporary / "train.npy",
                temporary / "validation.npy",
                temporary / "normalization.npz",
            ],
            metadata={
                "groups_per_realization": num_groups,
                "derived_train_examples": int(num_train_channels * num_groups),
                "derived_validation_examples": int(
                    num_validation_channels * num_groups
                ),
                "training_complex_mean": [
                    training_sum.real / num_entries,
                    training_sum.imag / num_entries,
                ],
                "generation_seconds": time.perf_counter() - started,
                "runtime": _runtime(),
            },
        )
        write_json_atomic(temporary / "manifest.json", manifest)
        _load_data_internal(temporary / "manifest.json", compatibility)
        _publish(temporary, target, overwrite)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)

    load_training_data(resource_grid, cfg, manifest_path=target / "manifest.json")
    return target / "manifest.json"


def _load_data_internal(
    manifest_path: Path,
    compatibility: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, np.ndarray], float]:
    manifest = load_asset_manifest(
        manifest_path,
        asset_dir=manifest_path.parent,
        expected_asset_type=_DATA_ASSET_TYPE,
        expected_compatibility=compatibility,
    )
    train_arr = np.load(manifest_path.parent / "train.npy", mmap_mode="r")
    val_arr = np.load(manifest_path.parent / "validation.npy", mmap_mode="r")
    with np.load(manifest_path.parent / "normalization.npz") as norm:
        power = float(norm["channel_power"])
    if not math.isfinite(power) or power <= 0.0:
        raise ValueError("Loaded `channel_power` is non-finite or non-positive.")
    return manifest, {"train": train_arr, "validation": val_arr}, power


@lru_cache(maxsize=1)
def _cached_gpu_training_tensors(
    manifest_str: str,
    mtime_ns: int,
    device_str: str,
    num_rx_ant: int,
    channel_power: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cache validated normalized training/validation tensors in device memory across trials."""
    del mtime_ns
    base = Path(manifest_str).parent
    dev = torch.device(device_str)
    inv_sqrt_p = 1.0 / math.sqrt(channel_power)
    train_arr = np.load(base / "train.npy", mmap_mode="r")
    val_arr = np.load(base / "validation.npy", mmap_mode="r")
    h_train = (
        torch.as_tensor(
            np.array(train_arr, dtype=np.complex64, copy=True).reshape(
                -1,
                num_rx_ant,
            ),
            dtype=torch.complex64,
            device=dev,
        )
        * inv_sqrt_p
    )
    h_val = (
        torch.as_tensor(
            np.array(val_arr, dtype=np.complex64, copy=True).reshape(
                -1,
                num_rx_ant,
            ),
            dtype=torch.complex64,
            device=dev,
        )
        * inv_sqrt_p
    )
    return h_train, h_val


def load_training_data(
    resource_grid: ResourceGrid,
    cfg: SystemConfig,
    *,
    manifest_path: Optional[str | Path] = None,
    asset_root: Optional[str | Path] = None,
    artifact_id: str = "canonical-data",
    expected_purpose: Optional[str] = None,
) -> tuple[dict[str, np.ndarray], float, dict[str, Any]]:
    """Strictly validate and load a clean receive-array training bank."""
    compatibility = _data_compatibility(resource_grid, cfg)
    if manifest_path is None:
        manifest_file = (
            _asset_dir(cfg, _DATA_ASSET_TYPE, artifact_id, asset_root)
            / "manifest.json"
        )
    else:
        manifest_file = Path(manifest_path)
    if not manifest_file.is_file():
        raise FileNotFoundError(
            f"Missing Neumann2018 training-data manifest at {manifest_file}. "
            "Prepare assets explicitly with:\n"
            "  python -m sionna.bench.mimo_ofdm_chest.papers.neumann2018.run_benchmark "
            "--prepare-assets --asset-root <path>"
        )
    manifest, arrays, power = _load_data_internal(manifest_file, compatibility)
    if expected_purpose is not None:
        found = manifest["generation_recipe"].get("purpose")
        if found != expected_purpose:
            raise ValueError(
                f"Training-data purpose mismatch: expected {expected_purpose!r}, "
                f"found {found!r}."
            )
    return arrays, power, manifest


def _hierarchical_warmstart(
    h_q_train: torch.Tensor,
    receive_array_shape: tuple[int, int],
    spectral_shape: tuple[int, int],
    *,
    norm_noise_var: float,
    transform_mode: str,
    activation: str,
    num_layers: int,
    learning_rate: float,
    reg_coeff: float,
    optimizer_batch_size: int,
    hier_steps: int,
    seed_base: int,
    snr_index: int,
    device: torch.device,
) -> CircularMMSEFilterNet:
    """Algorithm 2 hierarchical initialization for larger receive arrays.

    When both spectral dimensions are >= 4 and ``hier_steps > 0``, initializes a
    half-resolution network on sub-arrays of shape
    ``(ceil(M_r/2), ceil(M_c/2))``, trains it for ``hier_steps`` mini-batches,
    bilinearly interpolates its circular kernels and biases to
    ``spectral_shape``, and normalizes each kernel by the area ratio
    ``(K_old_r * K_old_c) / (K_r * K_c)`` (matching ``ConvNN.jl`` line 119 and
    Algorithm 2 step 7). For small arrays or ``hier_steps == 0``, returns a
    freshly initialized target-size network directly.
    """
    gen = torch.Generator(device="cpu").manual_seed(
        _seed("init", seed_base, snr_index, 0)
    )
    rows, cols = receive_array_shape
    if hier_steps < 1 or (rows <= 2 and cols <= 2):
        net = CircularMMSEFilterNet(
            spectral_shape,
            num_layers=num_layers,
            activation=activation,
        )
        net.reset_parameters(generator=gen)
        return net.to(device)

    sub_rows = max(1, math.ceil(rows / 2))
    sub_cols = max(1, math.ceil(cols / 2))
    sub_shape = (sub_rows, sub_cols)
    sub_spec = _transform_shape(sub_shape, transform_mode)
    if sub_spec == spectral_shape:
        net = CircularMMSEFilterNet(
            spectral_shape,
            num_layers=num_layers,
            activation=activation,
        )
        net.reset_parameters(generator=gen)
        return net.to(device)

    sub_net = CircularMMSEFilterNet(
        sub_spec,
        num_layers=num_layers,
        activation=activation,
    )
    sub_net.reset_parameters(generator=gen)
    sub_net = sub_net.to(device)

    # Reconstruct spatial normalized subset from pre-transformed h_q_train
    total = int(h_q_train.shape[0])
    # Scale LR inversely with antenna ratio as in Figure7.jl line 60
    sub_lr = learning_rate * (rows * cols) / max(1, sub_rows * sub_cols)
    opt = torch.optim.Adam(sub_net.parameters(), lr=sub_lr)
    noise_std = math.sqrt(norm_noise_var / 2.0)

    noise_gen = torch.Generator(device=device).manual_seed(
        _seed("hier-noise", seed_base, snr_index, 0)
    )
    perm_gen = torch.Generator(device="cpu").manual_seed(
        _seed("hier-perm", seed_base, snr_index, 0)
    )

    for step in range(hier_steps):
        idx = torch.randint(
            0,
            total,
            (min(optimizer_batch_size, total),),
            generator=perm_gen,
        ).to(device)
        hq_batch = h_q_train.index_select(0, idx)
        h_spatial = _adjoint_q_transform(hq_batch, receive_array_shape, spectral_shape)
        h_grid = h_spatial.reshape(-1, cols, rows).transpose(-1, -2)
        h_sub = (
            h_grid[:, :sub_rows, :sub_cols]
            .transpose(-1, -2)
            .reshape(-1, sub_rows * sub_cols)
        )
        hq_sub = _forward_q_transform(h_sub, sub_shape, sub_spec)
        nr = torch.randn(
            hq_sub.shape,
            dtype=hq_sub.real.dtype,
            device=device,
            generator=noise_gen,
        )
        ni = torch.randn(
            hq_sub.shape,
            dtype=hq_sub.real.dtype,
            device=device,
            generator=noise_gen,
        )
        yq_sub = hq_sub + torch.complex(nr, ni) * noise_std
        stat = yq_sub.real.square() + yq_sub.imag.square()
        filt = sub_net(stat)
        est_q = yq_sub * filt
        est_sub = _adjoint_q_transform(est_q, sub_shape, sub_spec)
        diff = est_sub - h_sub
        mse = (diff.real.square() + diff.imag.square()).mean()
        loss = mse + reg_coeff * sub_net.regularization_loss()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    target_net = CircularMMSEFilterNet(
        spectral_shape,
        num_layers=num_layers,
        activation=activation,
    ).to(device)
    area_ratio = (sub_spec[0] * sub_spec[1]) / float(
        spectral_shape[0] * spectral_shape[1]
    )
    with torch.no_grad():
        for layer_idx in range(num_layers):
            k_old = sub_net.kernels[layer_idx].detach()[None, None, :, :]
            b_old = sub_net.biases[layer_idx].detach()[None, None, :, :]
            k_new = (
                torch.nn.functional.interpolate(
                    k_old,
                    size=spectral_shape,
                    mode="bilinear",
                    align_corners=False,
                )[0, 0]
                * area_ratio
            )
            b_new = torch.nn.functional.interpolate(
                b_old,
                size=spectral_shape,
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            target_net.kernels[layer_idx].copy_(k_new)
            target_net.biases[layer_idx].copy_(b_new)
    return target_net


def _train_single_model(
    h_train_norm: torch.Tensor,
    h_val_norm: torch.Tensor,
    receive_array_shape: tuple[int, int],
    spectral_shape: tuple[int, int],
    *,
    norm_noise_variances: Sequence[float],
    snr_specific: bool,
    snr_index: int,
    transform_mode: str,
    activation: str,
    num_layers: int,
    epochs: int,
    max_examples_per_epoch: int,
    optimizer_batch_size: int,
    learning_rate: float,
    reg_coeff: float,
    hier_steps: int,
    patience_epochs: int,
    relative_min_delta: float,
    initialization_seed: int,
    noise_seed: int,
    validation_noise_seed: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Train one CircularMMSEFilterNet using Algorithm 1 and restore best validation weights."""
    started = time.perf_counter()
    num_train = int(h_train_norm.shape[0])
    num_val = int(h_val_norm.shape[0])
    num_ant = int(h_train_norm.shape[1])

    # Keep only h_train_norm (1.02 GB for 7.99M x 16) in VRAM and compute Q on
    # mini-batches so peak RTX 4070 VRAM stays ~1.3 GB instead of >5 GB!
    hq_val = _forward_q_transform(h_val_norm, receive_array_shape, spectral_shape)

    ref_var = float(norm_noise_variances[0])
    # Warm-start on a deterministic prefix transformed in-place
    warm_subset = _forward_q_transform(
        h_train_norm[: min(num_train, max(16384, optimizer_batch_size * 4))],
        receive_array_shape,
        spectral_shape,
    )
    net = _hierarchical_warmstart(
        warm_subset,
        receive_array_shape,
        spectral_shape,
        norm_noise_var=ref_var,
        transform_mode=transform_mode,
        activation=activation,
        num_layers=num_layers,
        learning_rate=learning_rate,
        reg_coeff=reg_coeff,
        optimizer_batch_size=optimizer_batch_size,
        hier_steps=hier_steps if snr_specific else 0,
        seed_base=initialization_seed,
        snr_index=snr_index,
        device=device,
    )
    del warm_subset
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)

    # Pre-generate fixed deterministic validation observations
    val_gen = torch.Generator(device=device).manual_seed(
        _seed("val-noise", validation_noise_seed, snr_index, 0)
    )
    with torch.no_grad():
        val_nr = torch.randn(
            (num_val, num_ant),
            dtype=h_val_norm.real.dtype,
            device=device,
            generator=val_gen,
        )
        val_ni = torch.randn(
            (num_val, num_ant),
            dtype=h_val_norm.real.dtype,
            device=device,
            generator=val_gen,
        )
        if snr_specific:
            val_vars = torch.full(
                (num_val, 1),
                ref_var,
                dtype=h_val_norm.real.dtype,
                device=device,
            )
        else:
            var_tensor = torch.tensor(
                list(norm_noise_variances),
                dtype=h_val_norm.real.dtype,
                device=device,
            )
            val_idx = torch.arange(num_val, device=device) % int(var_tensor.numel())
            val_vars = var_tensor.index_select(0, val_idx).unsqueeze(-1)
        val_noise = torch.complex(val_nr, val_ni) * (val_vars * 0.5).sqrt()
        yq_val = hq_val + _forward_q_transform(
            val_noise,
            receive_array_shape,
            spectral_shape,
        )

    best_val_loss = float("inf")
    best_train_loss = float("inf")
    best_patience_anchor = float("inf")
    best_epoch = 0
    best_state: Optional[dict[str, torch.Tensor]] = None
    stale_epochs = 0
    completed_epochs = 0

    var_pool = torch.tensor(
        list(norm_noise_variances),
        dtype=h_train_norm.real.dtype,
        device=device,
    )

    for epoch in range(1, epochs + 1):
        net.train()
        perm_gen = torch.Generator(device=device).manual_seed(
            _seed("perm", noise_seed, snr_index, epoch)
        )
        noise_gen = torch.Generator(device=device).manual_seed(
            _seed("train-noise", noise_seed, snr_index, epoch)
        )
        perm = torch.randperm(num_train, generator=perm_gen, device=device)
        epoch_len = min(num_train, max_examples_per_epoch)

        train_mse_acc = torch.zeros((), dtype=h_train_norm.real.dtype, device=device)
        train_count = 0

        for offset in range(0, epoch_len, optimizer_batch_size):
            batch_idx = perm[offset : min(epoch_len, offset + optimizer_batch_size)]
            bsz = int(batch_idx.shape[0])
            h_b = h_train_norm.index_select(0, batch_idx)

            nr = torch.randn(
                (bsz, num_ant),
                dtype=h_b.real.dtype,
                device=device,
                generator=noise_gen,
            )
            ni = torch.randn(
                (bsz, num_ant),
                dtype=h_b.real.dtype,
                device=device,
                generator=noise_gen,
            )
            if snr_specific:
                z_b = torch.complex(nr, ni) * math.sqrt(ref_var * 0.5)
            else:
                v_idx = torch.randint(
                    0,
                    int(var_pool.numel()),
                    (bsz,),
                    generator=noise_gen,
                    device=device,
                )
                b_vars = var_pool.index_select(0, v_idx).unsqueeze(-1)
                z_b = torch.complex(nr, ni) * (b_vars * 0.5).sqrt()

            yq_b = _forward_q_transform(
                h_b + z_b,
                receive_array_shape,
                spectral_shape,
            )
            if snr_specific:
                stat = yq_b.real.square() + yq_b.imag.square()
            else:
                stat = (yq_b.real.square() + yq_b.imag.square()) / (
                    1.0 + b_vars.reshape(-1, 1, 1)
                )

            filt = net(stat)
            est_b = _adjoint_q_transform(
                yq_b * filt,
                receive_array_shape,
                spectral_shape,
            )
            diff = est_b - h_b
            mse = (diff.real.square() + diff.imag.square()).mean()
            loss = mse + reg_coeff * net.regularization_loss()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            train_mse_acc = train_mse_acc + mse.detach() * bsz
            train_count += bsz

        epoch_train_mse = float(train_mse_acc.item()) / max(1, train_count)
        if not math.isfinite(epoch_train_mse):
            raise FloatingPointError(
                f"Non-finite training MSE encountered at epoch {epoch}."
            )

        net.eval()
        val_mse_acc = torch.zeros((), dtype=h_val_norm.real.dtype, device=device)
        with torch.no_grad():
            for offset in range(0, num_val, optimizer_batch_size):
                end = min(num_val, offset + optimizer_batch_size)
                h_vb = h_val_norm[offset:end]
                yq_vb = yq_val[offset:end]
                if snr_specific:
                    stat_v = yq_vb.real.square() + yq_vb.imag.square()
                else:
                    v_vb = val_vars[offset:end]
                    stat_v = (yq_vb.real.square() + yq_vb.imag.square()) / (
                        1.0 + v_vb.reshape(-1, 1, 1)
                    )
                filt_v = net(stat_v)
                est_vb = _adjoint_q_transform(
                    yq_vb * filt_v,
                    receive_array_shape,
                    spectral_shape,
                )
                diff_v = est_vb - h_vb
                val_mse_acc = val_mse_acc + (
                    diff_v.real.square() + diff_v.imag.square()
                ).sum()
        epoch_val_mse = float(val_mse_acc.item()) / max(1, num_val * num_ant)
        if not math.isfinite(epoch_val_mse):
            raise FloatingPointError(
                f"Non-finite validation MSE encountered at epoch {epoch}."
            )

        completed_epochs = epoch
        if epoch_val_mse < best_val_loss:
            best_val_loss = epoch_val_mse
            best_train_loss = epoch_train_mse
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone() for k, v in net.state_dict().items()
            }

        if _is_relative_loss_improvement(
            epoch_val_mse,
            best_patience_anchor,
            relative_min_delta=relative_min_delta,
        ):
            best_patience_anchor = epoch_val_mse
            stale_epochs = 0
        else:
            stale_epochs += 1
            if patience_epochs > 0 and stale_epochs >= patience_epochs:
                break

    if best_state is None:
        raise RuntimeError("Training completed zero valid epochs.")

    history = {
        "best_epoch": int(best_epoch),
        "completed_epochs": int(completed_epochs),
        "best_train_nmse": float(best_train_loss),
        "best_validation_nmse": float(best_val_loss),
        "train_seconds": float(time.perf_counter() - started),
    }
    return best_state, history


def train_model(
    resource_grid: ResourceGrid,
    cfg: SystemConfig,
    *,
    training_data_manifest: str | Path,
    asset_root: str | Path,
    artifact_id: str = "canonical",
    transform_mode: str = TRANSFORM_TOEPLITZ,
    activation: str = ACTIVATION_RELU,
    num_layers: int = 2,
    snr_specific_weights: bool = True,
    training_snr_dbs: Optional[Sequence[float]] = None,
    epochs: int = 20,
    max_examples_per_epoch: int = 1048576,
    optimizer_batch_size: int = 4096,
    learning_rate: float = 0.00198,
    reg_coeff: float = 1e-6,
    hier_steps: int = 100,
    patience_epochs: int = 5,
    relative_min_delta: float = 1e-4,
    initialization_seed: int = 18270000,
    noise_seed: int = 18280000,
    validation_noise_seed: int = 18290000,
    training_device: Optional[str] = None,
    overwrite: bool = False,
) -> tuple[
    list[dict[str, torch.Tensor]],
    float,
    Optional[torch.Tensor],
    Path,
]:
    """Train and persist a Schema-2 Neumann2018 filter bank, then strictly reload it."""
    if transform_mode not in TRANSFORM_MODES:
        raise ValueError(f"`transform_mode` must be one of {TRANSFORM_MODES}.")
    if activation not in ACTIVATION_MODES:
        raise ValueError(f"`activation` must be one of {ACTIVATION_MODES}.")
    if int(num_layers) != num_layers or num_layers < 2:
        raise ValueError("`num_layers` must be an integer >= 2.")
    if int(epochs) != epochs or epochs < 1:
        raise ValueError("`epochs` must be a positive integer.")
    if int(optimizer_batch_size) != optimizer_batch_size or optimizer_batch_size < 1:
        raise ValueError("`optimizer_batch_size` must be a positive integer.")
    if not math.isfinite(learning_rate) or learning_rate <= 0.0:
        raise ValueError("`learning_rate` must be positive and finite.")
    if not math.isfinite(reg_coeff) or reg_coeff < 0.0:
        raise ValueError("`reg_coeff` must be finite and nonnegative.")

    arrays, channel_power, data_manifest = load_training_data(
        resource_grid,
        cfg,
        manifest_path=training_data_manifest,
    )
    snr_dbs = _resolve_snr_dbs(cfg, training_snr_dbs)
    norm_vars_np = _normalized_pilot_noise_variances(
        resource_grid,
        cfg,
        snr_dbs,
        channel_power,
    )
    compatibility = _model_compatibility(
        resource_grid,
        cfg,
        transform_mode=transform_mode,
        activation=activation,
        num_layers=num_layers,
        snr_specific_weights=snr_specific_weights,
        training_snr_dbs=snr_dbs,
    )

    target = _asset_dir(cfg, _MODEL_ASSET_TYPE, artifact_id, asset_root)
    temporary = _temporary_destination(target, overwrite)
    started = time.perf_counter()

    dev = torch.device(cfg.device if training_device is None else training_device)
    rx_shape = (int(cfg.bs_num_rows), int(cfg.bs_num_cols))
    spec_shape = _transform_shape(rx_shape, transform_mode)
    m_resolved = Path(training_data_manifest).resolve()
    h_train, h_val = _cached_gpu_training_tensors(
        str(m_resolved),
        m_resolved.stat().st_mtime_ns,
        str(dev),
        int(cfg.num_rx_ant),
        float(channel_power),
    )

    purpose = str(data_manifest["generation_recipe"].get("purpose", "canonical"))
    recipe = {
        "purpose": purpose,
        "training_data_artifact_id": data_manifest["artifact_id"],
        "training_data_manifest_sha256": sha256_file(Path(training_data_manifest)),
        "epochs": int(epochs),
        "max_examples_per_epoch": int(max_examples_per_epoch),
        "optimizer_batch_size": int(optimizer_batch_size),
        "learning_rate": float(learning_rate),
        "reg_coeff": float(reg_coeff),
        "hier_steps": int(hier_steps),
        "patience_epochs": int(patience_epochs),
        "relative_min_delta": float(relative_min_delta),
        "initialization_seed": int(initialization_seed),
        "noise_seed": int(noise_seed),
        "validation_noise_seed": int(validation_noise_seed),
    }

    try:
        states: list[dict[str, torch.Tensor]] = []
        histories: list[dict[str, Any]] = []
        if snr_specific_weights:
            for idx, (snr_db, nvar) in enumerate(zip(snr_dbs, norm_vars_np)):
                state, hist = _train_single_model(
                    h_train,
                    h_val,
                    rx_shape,
                    spec_shape,
                    norm_noise_variances=[float(nvar)],
                    snr_specific=True,
                    snr_index=idx,
                    transform_mode=transform_mode,
                    activation=activation,
                    num_layers=num_layers,
                    epochs=epochs,
                    max_examples_per_epoch=max_examples_per_epoch,
                    optimizer_batch_size=optimizer_batch_size,
                    learning_rate=learning_rate,
                    reg_coeff=reg_coeff,
                    hier_steps=hier_steps,
                    patience_epochs=patience_epochs,
                    relative_min_delta=relative_min_delta,
                    initialization_seed=initialization_seed,
                    noise_seed=noise_seed,
                    validation_noise_seed=validation_noise_seed,
                    device=dev,
                )
                states.append(state)
                histories.append({"snr_db": float(snr_db), **hist})
        else:
            state, hist = _train_single_model(
                h_train,
                h_val,
                rx_shape,
                spec_shape,
                norm_noise_variances=[float(v) for v in norm_vars_np],
                snr_specific=False,
                snr_index=0,
                transform_mode=transform_mode,
                activation=activation,
                num_layers=num_layers,
                epochs=epochs,
                max_examples_per_epoch=max_examples_per_epoch,
                optimizer_batch_size=optimizer_batch_size,
                learning_rate=learning_rate,
                reg_coeff=reg_coeff,
                hier_steps=0,
                patience_epochs=patience_epochs,
                relative_min_delta=relative_min_delta,
                initialization_seed=initialization_seed,
                noise_seed=noise_seed,
                validation_noise_seed=validation_noise_seed,
                device=dev,
            )
            states.append(state)
            histories.append({"snr_dbs": [float(s) for s in snr_dbs], **hist})

        # Stack into deterministic float32 arrays:
        # kernels: [num_models, num_layers, K_r, K_c]
        # biases:  [num_models, num_layers, K_r, K_c]
        num_models = len(states)
        kernels_np = np.zeros(
            (num_models, num_layers, spec_shape[0], spec_shape[1]),
            dtype=np.float32,
        )
        biases_np = np.zeros(
            (num_models, num_layers, spec_shape[0], spec_shape[1]),
            dtype=np.float32,
        )
        for m_idx, st in enumerate(states):
            for l_idx in range(num_layers):
                kernels_np[m_idx, l_idx] = (
                    st[f"kernels.{l_idx}"].numpy().astype(np.float32)
                )
                biases_np[m_idx, l_idx] = (
                    st[f"biases.{l_idx}"].numpy().astype(np.float32)
                )
        if not np.isfinite(kernels_np).all() or not np.isfinite(biases_np).all():
            raise ValueError("Trained filter bank contains non-finite weights.")

        payload_dict: dict[str, np.ndarray] = {
            "kernels": kernels_np,
            "biases": biases_np,
            "channel_power": np.asarray(channel_power, dtype=np.float64),
            "normalized_noise_variances": (
                norm_vars_np
                if snr_specific_weights
                else np.empty((0,), dtype=np.float64)
            ),
        }
        payload_path = temporary / "neumann2018_params.npz"
        write_npz_atomic(payload_path, **payload_dict)

        manifest = build_asset_manifest(
            cfg=cfg,
            asset_type=_MODEL_ASSET_TYPE,
            artifact_id=artifact_id,
            compatibility=compatibility,
            generation_recipe=recipe,
            payload_paths=[payload_path],
            metadata={
                "num_models": num_models,
                "independent_train_channels": int(
                    data_manifest["generation_recipe"]["num_train_channels"]
                ),
                "independent_validation_channels": int(
                    data_manifest["generation_recipe"]["num_validation_channels"]
                ),
                "derived_train_examples": int(h_train.shape[0]),
                "derived_validation_examples": int(h_val.shape[0]),
                "training_histories": histories,
                "total_training_seconds": float(time.perf_counter() - started),
                "runtime": _runtime(),
            },
        )
        write_json_atomic(temporary / "manifest.json", manifest)
        _load_model_internal(
            temporary / "manifest.json",
            compatibility,
            expected_purpose=purpose,
        )
        _publish(temporary, target, overwrite)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)

    return load_model(
        resource_grid,
        cfg,
        asset_root=asset_root,
        artifact_id=artifact_id,
        transform_mode=transform_mode,
        activation=activation,
        num_layers=num_layers,
        snr_specific_weights=snr_specific_weights,
        training_snr_dbs=snr_dbs,
        expected_purpose=purpose,
    )


def _load_model_internal(
    manifest_path: Path,
    compatibility: dict[str, Any],
    *,
    expected_purpose: Optional[str],
) -> tuple[
    list[dict[str, torch.Tensor]],
    float,
    Optional[torch.Tensor],
    dict[str, Any],
]:
    manifest = load_asset_manifest(
        manifest_path,
        asset_dir=manifest_path.parent,
        expected_asset_type=_MODEL_ASSET_TYPE,
        expected_compatibility=compatibility,
    )
    if expected_purpose is not None:
        found = manifest["generation_recipe"].get("purpose")
        if found != expected_purpose:
            raise ValueError(
                f"Model asset purpose mismatch: expected {expected_purpose!r}, "
                f"found {found!r}."
            )
    payload_path = manifest_path.parent / "neumann2018_params.npz"
    with np.load(payload_path) as data:
        required_keys = {
            "kernels",
            "biases",
            "channel_power",
            "normalized_noise_variances",
        }
        if set(data.files) != required_keys:
            raise ValueError(
                f"Unexpected payload keys in {payload_path}: {sorted(data.files)}."
            )
        kernels = np.asarray(data["kernels"], dtype=np.float32)
        biases = np.asarray(data["biases"], dtype=np.float32)
        power = float(data["channel_power"])
        norm_vars = np.asarray(data["normalized_noise_variances"], dtype=np.float64)

    if (
        not np.isfinite(kernels).all()
        or not np.isfinite(biases).all()
        or not math.isfinite(power)
        or power <= 0.0
    ):
        raise ValueError("Model payload contains non-finite or invalid values.")

    arch = compatibility["architecture"]
    num_layers = int(arch["num_layers"])
    spec_shape = tuple(int(x) for x in arch["spectral_shape"])
    snr_specific = bool(compatibility["snr_specific_weights"])
    expected_models = (
        len(compatibility["training_snr_dbs"]) if snr_specific else 1
    )
    expected_shape = (expected_models, num_layers, spec_shape[0], spec_shape[1])
    if kernels.shape != expected_shape or biases.shape != expected_shape:
        raise ValueError(
            f"Payload weight shape mismatch: expected {expected_shape}, "
            f"found kernels={kernels.shape}, biases={biases.shape}."
        )
    if snr_specific:
        if norm_vars.shape != (expected_models,) or not np.all(norm_vars > 0.0):
            raise ValueError("Invalid `normalized_noise_variances` in model payload.")
        noise_tensor: Optional[torch.Tensor] = torch.as_tensor(
            norm_vars,
            dtype=torch.float64,
        )
    else:
        if norm_vars.size != 0:
            raise ValueError(
                "Shared-SNR model payload must have empty `normalized_noise_variances`."
            )
        noise_tensor = None

    states: list[dict[str, torch.Tensor]] = []
    for m_idx in range(expected_models):
        state: dict[str, torch.Tensor] = {}
        for l_idx in range(num_layers):
            state[f"kernels.{l_idx}"] = torch.from_numpy(
                kernels[m_idx, l_idx].copy()
            )
            state[f"biases.{l_idx}"] = torch.from_numpy(
                biases[m_idx, l_idx].copy()
            )
        # Validate exact key compatibility against CircularMMSEFilterNet
        probe_net = CircularMMSEFilterNet(
            spec_shape,
            num_layers=num_layers,
            activation=str(arch["activation"]),
        )
        probe_net.load_state_dict(state, strict=True)
        states.append(state)

    return states, power, noise_tensor, manifest


def load_model(
    resource_grid: ResourceGrid,
    cfg: SystemConfig,
    *,
    asset_root: Optional[str | Path] = None,
    artifact_id: str = "canonical",
    manifest_path: Optional[str | Path] = None,
    transform_mode: str = TRANSFORM_TOEPLITZ,
    activation: str = ACTIVATION_RELU,
    num_layers: int = 2,
    snr_specific_weights: bool = True,
    training_snr_dbs: Optional[Sequence[float]] = None,
    expected_purpose: Optional[str] = "canonical",
) -> tuple[
    list[dict[str, torch.Tensor]],
    float,
    Optional[torch.Tensor],
    Path,
]:
    """Strictly load a validated Neumann2018 filter bank without training or file writes."""
    snr_dbs = _resolve_snr_dbs(cfg, training_snr_dbs)
    compatibility = _model_compatibility(
        resource_grid,
        cfg,
        transform_mode=transform_mode,
        activation=activation,
        num_layers=num_layers,
        snr_specific_weights=snr_specific_weights,
        training_snr_dbs=snr_dbs,
    )
    if manifest_path is None:
        manifest_file = (
            _asset_dir(cfg, _MODEL_ASSET_TYPE, artifact_id, asset_root)
            / "manifest.json"
        )
    else:
        manifest_file = Path(manifest_path)
    if not manifest_file.is_file():
        raise FileNotFoundError(
            f"Missing Neumann2018 model manifest at {manifest_file}. "
            "Prepare the asset bank first with:\n"
            "  python -m sionna.bench.mimo_ofdm_chest.papers.neumann2018.run_benchmark "
            "--prepare-assets --asset-root <path>\n"
            "and then evaluate it with:\n"
            "  python -m sionna.bench.mimo_ofdm_chest.papers.neumann2018.run_benchmark "
            "--asset-root <path>"
        )
    states, power, noise_tensor, _ = _load_model_internal(
        manifest_file,
        compatibility,
        expected_purpose=expected_purpose,
    )
    return states, power, noise_tensor, manifest_file
