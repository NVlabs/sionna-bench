# SPDX-FileCopyrightText: Copyright (c) 2026 Fidel Makatia
# SPDX-License-Identifier: Apache-2.0
"""Learned structured MMSE and circulant-ML channel estimators from Neumann et al. (2018)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Optional

import torch
from sionna.phy import Precision
from sionna.phy.ofdm import (
    BaseChannelInterpolator,
    BasePilotChannelEstimator,
    LSChannelEstimator,
    ResourceGrid,
)
from sionna.phy.ofdm.channel_estimation import _PilotGroupMixin

TRANSFORM_TOEPLITZ = "toeplitz"
TRANSFORM_CIRCULANT = "circulant"
TRANSFORM_MODES = (TRANSFORM_TOEPLITZ, TRANSFORM_CIRCULANT)

ACTIVATION_RELU = "relu"
ACTIVATION_SOFTMAX = "softmax"
ACTIVATION_MODES = (ACTIVATION_RELU, ACTIVATION_SOFTMAX)

__all__ = [
    "ACTIVATION_MODES",
    "ACTIVATION_RELU",
    "ACTIVATION_SOFTMAX",
    "TRANSFORM_CIRCULANT",
    "TRANSFORM_MODES",
    "TRANSFORM_TOEPLITZ",
    "CircularMMSEFilterNet",
    "CirculantMLChannelEstimator",
    "LearnedMMSEChannelEstimator",
]


def _validate_array_shape(receive_array_shape: Sequence[int]) -> tuple[int, int]:
    """Validate and normalize physical ``(rows, cols)`` receive-array geometry."""
    if len(receive_array_shape) != 2:
        raise ValueError("`receive_array_shape` must contain two positive integers.")
    rows, cols = receive_array_shape
    if (
        isinstance(rows, bool)
        or isinstance(cols, bool)
        or int(rows) != rows
        or int(cols) != cols
        or int(rows) < 1
        or int(cols) < 1
    ):
        raise ValueError("`receive_array_shape` must contain two positive integers.")
    return int(rows), int(cols)


def _transform_shape(
    receive_array_shape: tuple[int, int],
    transform_mode: str,
) -> tuple[int, int]:
    """Return spectral grid shape ``(K_rows, K_cols)`` for the chosen transform Q."""
    if transform_mode not in TRANSFORM_MODES:
        raise ValueError(f"`transform_mode` must be one of {TRANSFORM_MODES}.")
    rows, cols = receive_array_shape
    if transform_mode == TRANSFORM_CIRCULANT:
        return rows, cols
    # Paper Sec. V-A & Appendix C: Q = F_2 for an axis of length M>1 uses the
    # first M columns of a 2M-point unitary DFT; a singleton axis has no spatial
    # lag along that dimension so oversampling is redundant.
    k_rows = 2 * rows if rows > 1 else 1
    k_cols = 2 * cols if cols > 1 else 1
    return k_rows, k_cols


def _forward_q_transform(
    values: torch.Tensor,
    receive_array_shape: tuple[int, int],
    spectral_shape: tuple[int, int],
) -> torch.Tensor:
    """Apply ``Q y`` in physical ``(rows, cols)`` Sionna antenna order.

    Sionna indexes single-polarized planar array elements as
    ``antenna_index = row + rows * col``. Reshaping ``[..., M]`` to
    ``[..., cols, rows]`` and swapping the last two axes restores physical
    ``[..., rows, cols]`` layout before applying the orthonormal (or
    zero-padded Toeplitz partial-DFT) 2D Fourier transform.
    """
    rows, cols = receive_array_shape
    array = values.reshape(*values.shape[:-1], cols, rows).transpose(-1, -2)
    return torch.fft.fft2(array, s=spectral_shape, dim=(-2, -1), norm="ortho")


def _adjoint_q_transform(
    spectral: torch.Tensor,
    receive_array_shape: tuple[int, int],
    spectral_shape: tuple[int, int],
) -> torch.Tensor:
    """Apply ``Q^H z`` and restore flattened Sionna ``row + rows * col`` order.

    Because ``torch.fft.fft2(x, s=(K_r, K_c), norm='ortho')`` computes
    ``(K_r * K_c)**(-1/2) * sum_{m,p} x[m,p] exp(-j 2 pi (k_r m/K_r + k_c p/K_c))``,
    its exact Hermitian adjoint ``Q^H`` is the cropped orthonormal inverse FFT
    ``torch.fft.ifft2(z, s=(K_r, K_c), norm='ortho')[..., :rows, :cols]``.
    """
    rows, cols = receive_array_shape
    spatial = torch.fft.ifft2(spectral, s=spectral_shape, dim=(-2, -1), norm="ortho")
    cropped = spatial[..., :rows, :cols]
    return cropped.transpose(-1, -2).reshape(*spectral.shape[:-2], rows * cols)


def _circular_conv2d(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Exact real 2D circular convolution ``(a * x)[u, v] = sum_{m,n} a[m,n] x[(u-m)%K_r, (v-n)%K_c]``."""
    spec_x = torch.fft.rfft2(x, dim=(-2, -1))
    spec_k = torch.fft.rfft2(kernel, dim=(-2, -1))
    return torch.fft.irfft2(spec_x * spec_k, s=x.shape[-2:], dim=(-2, -1))


class CircularMMSEFilterNet(torch.nn.Module):
    r"""Two-layer circular-convolution diagonal MMSE filter network (Neumann et al., 2018).

    Implements the learned fast MMSE filter architecture in Section VI,
    Equations (27)--(28) and Algorithm 1, extended to 2D uniform rectangular
    arrays via Appendix C:

    .. math::

        \hat{\mathbf{w}}(\mathbf{s})
        = \mathbf{a}^{(2)} \ast \phi\!\left(\mathbf{a}^{(1)} \ast \mathbf{s} + \mathbf{b}^{(1)}\right)
        + \mathbf{b}^{(2)}

    where :math:`\ast` denotes full-period circular convolution over the
    spectral grid :math:`(K_{\mathrm{row}}, K_{\mathrm{col}})` and
    :math:`\phi(\cdot)` is either the element-wise ReLU nonlinearity
    :math:`[x]_+ = \max(x, 0)` (Section VI, ReLU-CNN) or the normalized
    softmax nonlinearity (Section VI, Softmax-CNN, direct generalization of the
    fast estimator in Equation (26)).
    """

    def __init__(
        self,
        spectral_shape: tuple[int, int],
        *,
        num_layers: int = 2,
        activation: str = ACTIVATION_RELU,
    ) -> None:
        super().__init__()
        if (
            len(spectral_shape) != 2
            or spectral_shape[0] < 1
            or spectral_shape[1] < 1
        ):
            raise ValueError("`spectral_shape` must contain two positive integers.")
        if int(num_layers) != num_layers or num_layers < 2:
            raise ValueError("`num_layers` must be an integer >= 2.")
        if activation not in ACTIVATION_MODES:
            raise ValueError(f"`activation` must be one of {ACTIVATION_MODES}.")

        self.spectral_shape = (int(spectral_shape[0]), int(spectral_shape[1]))
        self.num_layers = int(num_layers)
        self.activation = str(activation)

        self.kernels = torch.nn.ParameterList(
            [
                torch.nn.Parameter(torch.empty(self.spectral_shape))
                for _ in range(self.num_layers)
            ]
        )
        self.biases = torch.nn.ParameterList(
            [
                torch.nn.Parameter(torch.full(self.spectral_shape, 0.1))
                for _ in range(self.num_layers)
            ]
        )
        self.reset_parameters()

    def reset_parameters(
        self,
        generator: Optional[torch.Generator] = None,
    ) -> None:
        """Initialize kernels from ``TruncatedNormal(0, 0.1, [-0.3, 0.3])`` and biases to ``0.1``.

        Matches ``ConvNN.jl`` lines 33--34 in the authors' reference release
        ``tum-msv/learning-mmse-est``, scaled by ``1 / sqrt(K)`` for large 2D
        grids only via hierarchical resizing when requested; direct initialization
        preserves the authors' truncated-normal draw.
        """
        with torch.no_grad():
            for kernel in self.kernels:
                torch.nn.init.trunc_normal_(
                    kernel,
                    mean=0.0,
                    std=0.1,
                    a=-0.3,
                    b=0.3,
                    generator=generator,
                )
            for bias in self.biases:
                bias.fill_(0.1)

    def regularization_loss(self) -> torch.Tensor:
        """Mean-squared kernel penalty ``sum_l mean(a^{(l)2})`` from ``ConvNN.jl`` lines 83--87."""
        reg = self.kernels[0].square().mean()
        for layer_idx in range(1, self.num_layers):
            reg = reg + self.kernels[layer_idx].square().mean()
        return reg

    def forward(self, power_spectrum: torch.Tensor) -> torch.Tensor:
        """Map spectral power ``[..., K_row, K_col]`` to real filter gains ``[..., K_row, K_col]``."""
        hidden = power_spectrum
        for layer_idx in range(self.num_layers - 1):
            pre_act = _circular_conv2d(hidden, self.kernels[layer_idx]) + self.biases[layer_idx]
            if self.activation == ACTIVATION_RELU:
                hidden = torch.relu(pre_act)
            else:
                flat = torch.softmax(pre_act.flatten(start_dim=-2), dim=-1)
                hidden = flat.reshape_as(pre_act)
        return _circular_conv2d(hidden, self.kernels[-1]) + self.biases[-1]


class LearnedMMSEChannelEstimator(BasePilotChannelEstimator, _PilotGroupMixin):
    r"""Learned structured-MMSE CNN channel estimator (Neumann, Wiese, and Utschick, 2018).

    Implements the low-complexity learned MMSE channel estimator proposed in:

    .. container:: bibliography-box

        .. bibliography::
            :filter: key == "neumann2018learning"
            :list: bullet

    .. rubric:: TL;DR

    Under conditionally Gaussian spatial channel models, structured Toeplitz or
    nested-circulant MMSE filters factor as
    :math:`\mathbf{W}(\hat{\mathbf{c}}) = \mathbf{Q}^H \operatorname{diag}(\hat{\mathbf{w}}(\hat{\mathbf{c}})) \mathbf{Q}`,
    where :math:`\mathbf{Q}` is a unitary DFT (circulant approximation) or a
    2x-oversampled partial unitary DFT :math:`\mathbf{F}_2` (exact Toeplitz
    factorization, Section V-A and Appendix C). Replacing the gridded posterior
    weights with a two-layer circular-convolution neural network
    :math:`\hat{\mathbf{w}}(\cdot)` trained to minimize channel MSE yields an
    :math:`\mathcal{O}(M \log M)` spatial MMSE estimator with only
    :math:`4 K` trainable real scalars per SNR checkpoint (e.g., 256 parameters
    for a :math:`4 \times 4` array with :math:`\mathbf{Q} = \mathbf{F}_{2,4} \otimes \mathbf{F}_{2,4}`,
    :math:`K = 64`). Full-grid OFDM estimates are obtained via Sionna
    interpolation (default ``"lin_time_avg"``).

    .. rubric:: Supported System Geometry

    The estimator processes every active pilot resource element independently
    across subcarriers, OFDM symbols, and users while jointly filtering the
    :math:`M = M_{\mathrm{row}} M_{\mathrm{col}}` receive-array snapshot
    (single-snapshot regime :math:`T = 1` in Section VII, Figs. 6--7). It
    supports arbitrary PRB counts, OFDM symbol layouts, UE counts, and
    single-polarized rectangular receive arrays provided that:

    - The resource grid has at least one active nonzero pilot.
    - ``receive_array_shape`` matches ``num_rx_ant`` in Sionna's
      ``row + rows * col`` antenna index convention.
    - Noise variance is isotropic across the receive antennas of each pilot
      resource element.
    - Prepared ``model_states`` match ``receive_array_shape``,
      ``transform_mode``, ``activation``, and ``num_layers``.

    .. rubric:: Deviations from the Paper

    - The paper's simulations in Section VII evaluate narrowband SIMO ULAs
      after unitary pilot decorrelation :math:`\mathbf{y} = \mathbf{h} + \mathbf{z}`.
      Following Appendix C (Uniform Rectangular Array), this implementation
      uses the 2D Kronecker DFT / partial-DFT :math:`\mathbf{Q} = \mathbf{Q}_{\mathrm{row}} \otimes \mathbf{Q}_{\mathrm{col}}`
      and 2D circular convolutions on the LS pilot receive vector, with actual
      pilot noise variance :math:`\sigma^2 = N_0 / |p|^2`.
    - Consistent with the authors' released ``ConvNN.jl`` / ``Figure7.jl``
      implementation (which trains one SNR-specific ``ConvNN`` at each evaluated
      SNR) and the benchmark's neural-estimator protocol, ``model_states``
      supports an SNR-specific bank indexed by ``model_noise_variances`` as well
      as a single shared model when ``model_noise_variances=None`` (in which
      case the sufficient statistic is normalized by the training population
      channel power or pilot noise variance according to ``input_statistic``).
      In the default ``input_statistic="power"`` per-SNR mode matching
      ``ConvNN.jl`` line 72, each observation is normalized by frozen training
      ``channel_power`` so unit-power scaling holds across arbitrary path-loss
      normalizations without test-time oracle leakage.
    - The paper does not address sparse OFDM pilot interpolation or
      detector-facing posterior error variances. Off-pilot resource elements
      are reconstructed by ``interpolation_type`` (default ``"lin_time_avg"``),
      and pilot error variances use ``err_var_scale * (no / |pilot|**2)``
      calibrated independently on 10 dB codeword BLER.

    :param resource_grid: Sionna resource grid defining the pilot pattern.
    :param model_states: Sequence of prepared ``CircularMMSEFilterNet`` state
        dictionaries.
    :param receive_array_shape: Physical ``(rows, cols)`` of the receive array.
    :param channel_power: Frozen positive scalar mean complex entry power
        :math:`\mathbb{E}[|h|^2]` computed strictly on the training split.
    :param model_noise_variances: Positive pilot LS noise variances
        ``no / |pilot|**2`` normalized by ``channel_power`` (i.e., ``1 / SNR_pilot``)
        associated with each state in ``model_states``. Must be `None` when a
        single shared state is supplied without SNR selection.
    :param transform_mode: ``"toeplitz"`` for the 2x-oversampled partial unitary
        DFT :math:`\mathbf{Q} = \mathbf{F}_2` (paper default in Figs. 6--8) or
        ``"circulant"`` for the unitary DFT :math:`\mathbf{Q} = \mathbf{F}`.
    :param activation: Hidden-layer nonlinearity, ``"relu"`` (paper ReLU-CNN)
        or ``"softmax"`` (paper Softmax-CNN).
    :param num_layers: Number of circular-convolution layers (paper default 2).
    :param interpolation_type: Sionna interpolation policy (default
        ``"lin_time_avg"``). Ignored when ``interpolator`` is provided.
    :param interpolator: Optional custom Sionna channel interpolator.
    :param err_var_scale: Detector-facing multiplicative scale applied to the
        LS pilot error variance. Does not affect ``h_hat`` or NMSE.
    :param precision: Sionna precision (`None` uses global config).
    :param device: Sionna execution device (`None` uses global config).
    """

    def __init__(
        self,
        resource_grid: ResourceGrid,
        model_states: Sequence[Mapping[str, torch.Tensor]],
        receive_array_shape: tuple[int, int],
        channel_power: float | torch.Tensor = 1.0,
        model_noise_variances: Optional[torch.Tensor] = None,
        *,
        transform_mode: str = TRANSFORM_TOEPLITZ,
        activation: str = ACTIVATION_RELU,
        num_layers: int = 2,
        interpolation_type: str = "lin_time_avg",
        interpolator: Optional[BaseChannelInterpolator] = None,
        err_var_scale: float = 0.351,
        precision: Optional[Precision] = None,
        device: Optional[str] = None,
    ) -> None:
        super().__init__(
            resource_grid=resource_grid,
            interpolation_type=interpolation_type,
            interpolator=interpolator,
            precision=precision,
            device=device,
        )
        if len(model_states) < 1:
            raise ValueError("At least one prepared model state is required.")
        self._receive_array_shape = _validate_array_shape(receive_array_shape)
        self._num_rx_ant = math.prod(self._receive_array_shape)
        self._spectral_shape = _transform_shape(
            self._receive_array_shape,
            transform_mode,
        )
        if activation not in ACTIVATION_MODES:
            raise ValueError(f"`activation` must be one of {ACTIVATION_MODES}.")
        if int(num_layers) != num_layers or num_layers < 2:
            raise ValueError("`num_layers` must be an integer >= 2.")
        if not math.isfinite(err_var_scale) or err_var_scale < 0.0:
            raise ValueError("`err_var_scale` must be finite and nonnegative.")

        power = torch.as_tensor(channel_power, dtype=self.dtype, device=self.device)
        if (
            power.numel() != 1
            or not bool(torch.isfinite(power).all())
            or not bool((power > 0.0).all())
        ):
            raise ValueError("`channel_power` must be a finite positive scalar.")

        self._transform_mode = str(transform_mode)
        self._activation = str(activation)
        self._num_layers = int(num_layers)
        self._err_var_scale = float(err_var_scale)
        self.register_buffer("_channel_power", power.reshape(()), persistent=False)

        self._init_pilot_groups(self._pilot_pattern, group_over=())
        if int(self._pilot_group_coords.shape[0]) < 1:
            raise ValueError("Resource grid must contain at least one active pilot.")

        self._models = torch.nn.ModuleList(
            [self._build_net(state) for state in model_states]
        )

        if model_noise_variances is None:
            if len(model_states) != 1:
                raise ValueError(
                    "Multiple `model_states` require `model_noise_variances`."
                )
            norm_vars = torch.empty(0, dtype=self.dtype, device=self.device)
        else:
            norm_vars = torch.as_tensor(
                model_noise_variances,
                dtype=self.dtype,
                device=self.device,
            ).flatten()
            if int(norm_vars.numel()) != len(model_states):
                raise ValueError(
                    "`model_noise_variances` must have one entry per model state."
                )
            if not bool(torch.isfinite(norm_vars).all()) or not bool(
                (norm_vars > 0.0).all()
            ):
                raise ValueError(
                    "`model_noise_variances` must contain finite positive values."
                )
        self.register_buffer(
            "_model_norm_noise_variances",
            norm_vars,
            persistent=False,
        )

    def _build_net(
        self,
        state: Mapping[str, torch.Tensor],
    ) -> CircularMMSEFilterNet:
        net = CircularMMSEFilterNet(
            self._spectral_shape,
            num_layers=self._num_layers,
            activation=self._activation,
        )
        net.load_state_dict(state, strict=True)
        net.to(device=self.device, dtype=self.dtype).eval()
        net.requires_grad_(False)
        return net

    @torch.compiler.disable
    def _model_groups(
        self, norm_var: torch.Tensor
    ) -> list[tuple[int, torch.Tensor | None]]:
        """Group snapshots by nearest log-variance checkpoint, preserving row IDs."""
        if not bool(torch.isfinite(norm_var).all()) or bool((norm_var < 0).any()):
            raise ValueError("Pilot noise variances must be finite and nonnegative.")
        if not torch.equal(norm_var, norm_var[:, :1].expand_as(norm_var)):
            raise ValueError("Each pilot must have equal noise variance across antennas.")
        if norm_var.shape[0] == 0:
            return []
        noise = norm_var[:, 0].clamp_min(torch.finfo(norm_var.dtype).tiny)
        log_bank = torch.log(self._model_norm_noise_variances)
        # Avoid a snapshots-by-models allocation for the standard single-SNR run.
        if bool((noise == noise[0]).all()):
            index = torch.argmin(torch.abs(torch.log(noise[0]) - log_bank))
            return [(int(index.item()), None)]
        distances = torch.abs(torch.log(noise)[:, None] - log_bank)
        indices = torch.argmin(distances, dim=1)
        return [
            (i, torch.nonzero(indices == i, as_tuple=True)[0])
            for i in torch.unique(indices).tolist()
        ]

    def _apply_learned_filter(
        self,
        values: torch.Tensor,
        norm_noise_var: torch.Tensor,
        net: CircularMMSEFilterNet,
    ) -> torch.Tensor:
        """Apply ``Q^H diag(w_hat(|Q y_norm|^2)) Q y`` for a batch of pilot vectors."""
        scale = self._channel_power.sqrt()
        y_norm = values / scale
        y_q = _forward_q_transform(
            y_norm,
            self._receive_array_shape,
            self._spectral_shape,
        )
        if self._model_norm_noise_variances.numel() == 0:
            # Match the shared model's training normalization in asset.py.
            denom = (1.0 + norm_noise_var[:, 0]).reshape(-1, 1, 1)
            stat = (y_q.real.square() + y_q.imag.square()) / denom
        else:
            # Per-SNR ConvNN.jl line 72 sufficient statistic: |Q y_norm|^2
            stat = y_q.real.square() + y_q.imag.square()
        filt = net(stat)
        filtered_q = y_q * filt.to(dtype=y_q.real.dtype)
        h_norm = _adjoint_q_transform(
            filtered_q,
            self._receive_array_shape,
            self._spectral_shape,
        )
        return h_norm * scale

    def estimate_at_pilot_locations(
        self,
        y_pilots: torch.Tensor,
        no: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Estimate denoised channels at active OFDM pilot locations."""
        if y_pilots.shape[2] != self._num_rx_ant:
            raise ValueError(
                f"Received antenna count {y_pilots.shape[2]} does not match "
                f"`receive_array_shape` {self._receive_array_shape}."
            )
        h_ls, ls_err = LSChannelEstimator.estimate_at_pilot_locations(
            self,
            y_pilots,
            no,
        )
        ls_err_full = ls_err.expand_as(h_ls.real)

        grouped_h = self._gather_pilot_groups(h_ls)[..., 0].movedim(-2, -1)
        grouped_var = self._gather_pilot_groups(ls_err_full)[..., 0].movedim(-2, -1)

        flat_h = grouped_h.reshape(-1, self._num_rx_ant)
        flat_var = grouped_var.reshape(-1, self._num_rx_ant)
        norm_var = flat_var / self._channel_power

        if self._model_norm_noise_variances.numel() == 0:
            denoised = self._apply_learned_filter(flat_h, norm_var, self._models[0])
        else:
            denoised = torch.empty_like(flat_h)
            for index, rows in self._model_groups(norm_var):
                net = self._models[index]
                if rows is None:
                    denoised = self._apply_learned_filter(flat_h, norm_var, net)
                else:
                    filtered = self._apply_learned_filter(
                        flat_h.index_select(0, rows), norm_var.index_select(0, rows), net
                    )
                    denoised.index_copy_(0, rows, filtered)

        grouped_out = denoised.reshape_as(grouped_h).movedim(-1, -2).unsqueeze(-1)
        grouped_err_out = (
            self._err_var_scale * grouped_var.movedim(-1, -2).unsqueeze(-1)
        )

        return (
            self._scatter_pilot_groups(torch.zeros_like(h_ls), grouped_out),
            self._scatter_pilot_groups(torch.zeros_like(ls_err_full), grouped_err_out),
        )


class CirculantMLChannelEstimator(BasePilotChannelEstimator, _PilotGroupMixin):
    r"""Training-free circulant maximum-likelihood MMSE estimator (Neumann et al., 2018, Sec. VII-A).

    Implements the :math:`\mathcal{O}(M \log M)` closed-form circulant ML
    channel estimator from Section VII-A of:

    .. container:: bibliography-box

        .. bibliography::
            :filter: key == "neumann2018learning"
            :list: bullet

    The estimator applies Equations (35)--(37) of the paper, extended to 2D
    uniform rectangular arrays via Appendix C:

    .. math::

        \mathbf{s} = |\mathbf{F}\mathbf{y}|^2, \qquad
        \mathbf{c}_{\boldsymbol{\delta}}^{\mathrm{ML}} = [\mathbf{s} - \sigma^2 \mathbf{1}]_+, \qquad
        \hat{\mathbf{h}} = \mathbf{F}^H
        \operatorname{diag}\!\left(
            \frac{\mathbf{c}_{\boldsymbol{\delta}}^{\mathrm{ML}}}
                 {\mathbf{c}_{\boldsymbol{\delta}}^{\mathrm{ML}} + \sigma^2 \mathbf{1}}
        \right)
        \mathbf{F}\mathbf{y}.

    Here :math:`\mathbf{y}` is the LS estimate of one user's channel at one
    pilot resource element across the :math:`M` receive antennas,
    :math:`\sigma^2` is its noise variance ``no / |pilot|**2``, and
    :math:`\mathbf{F}` is the unitary 2D DFT over the rows and columns of the
    receive array.

    Because this method requires no offline training assets, it compiles as a
    single full-graph **Tier A** ``torch.compile`` module and provides the
    paper's closed-form structured-covariance baseline.

    .. rubric:: Supported System Geometry

    The estimator processes every active pilot resource element of every user
    independently, while jointly processing the corresponding receive-array
    vector. It therefore supports different resource-grid sizes, pilot layouts,
    UE counts, and OFDM-symbol counts, provided that the following hold:

    - The resource grid contains at least one active nonzero pilot.
    - The receive array is a single-polarized rectangular array whose
      ``receive_array_shape`` matches ``num_rx_ant`` in Sionna's
      ``row + rows * col`` antenna index convention.
    - The noise variance is identical across the receive antennas of each pilot
      resource element. The estimator uses the value of the first antenna.

    .. rubric:: Deviations from the Paper

    - The paper's simulations in Section VII evaluate uniform linear arrays
      after unitary pilot decorrelation
      :math:`\mathbf{y} = \mathbf{h} + \mathbf{z}`. Following Appendix C
      (Uniform Rectangular Array), this implementation applies the unitary 2D
      DFT to the LS estimate at each sparse OFDM pilot, with the noise variance
      ``no / |pilot|**2``. Each pilot resource element is one snapshot
      (:math:`T = 1`).
    - The paper does not address interpolation between sparse OFDM pilots.
      Off-pilot resource elements are reconstructed by ``interpolation_type``
      (default ``"lin_time_avg"``).
    - The paper does not specify detector-facing error variances. This
      implementation returns, for all antennas of a pilot resource element,
      ``err_var_scale`` times the mean over the DFT bins of
      :math:`c^{\mathrm{ML}} \sigma^2 / (c^{\mathrm{ML}} + \sigma^2)`, which
      is the posterior variance under the estimated circulant covariance.

    :param resource_grid: Sionna resource grid defining the pilot pattern.
    :param receive_array_shape: Physical ``(rows, cols)`` of the
        single-polarized receive array. Sionna's antenna index is
        ``row + rows * col``.
    :param interpolation_type: Sionna interpolation policy. This argument is
        ignored when ``interpolator`` is provided.
    :param interpolator: Custom Sionna channel interpolator. If `None`, the
        interpolator selected by ``interpolation_type`` is used.
    :param err_var_scale: Multiplicative scale applied to the returned pilot
        error variance. It does not affect ``h_hat`` or the NMSE.
    :param precision: Precision used for Sionna channel estimation. If `None`,
        :attr:`~sionna.phy.config.Config.precision` is used.
    :param device: Device for Sionna channel estimation. If `None`,
        :attr:`~sionna.phy.config.Config.device` is used.
    """

    def __init__(
        self,
        resource_grid: ResourceGrid,
        receive_array_shape: tuple[int, int],
        interpolation_type: str = "lin_time_avg",
        interpolator: Optional[BaseChannelInterpolator] = None,
        *,
        err_var_scale: float = 1.0,
        precision: Optional[Precision] = None,
        device: Optional[str] = None,
    ) -> None:
        super().__init__(
            resource_grid=resource_grid,
            interpolation_type=interpolation_type,
            interpolator=interpolator,
            precision=precision,
            device=device,
        )
        self._receive_array_shape = _validate_array_shape(receive_array_shape)
        self._num_rx_ant = math.prod(self._receive_array_shape)
        if not math.isfinite(err_var_scale) or err_var_scale < 0.0:
            raise ValueError("`err_var_scale` must be finite and nonnegative.")
        self._err_var_scale = float(err_var_scale)
        self._init_pilot_groups(self._pilot_pattern, group_over=())
        if int(self._pilot_group_coords.shape[0]) < 1:
            raise ValueError("Resource grid must contain at least one active pilot.")

    def estimate_at_pilot_locations(
        self,
        y_pilots: torch.Tensor,
        no: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply Equations (35)--(37) at every active pilot receive snapshot."""
        if y_pilots.shape[2] != self._num_rx_ant:
            raise ValueError(
                f"Received antenna count {y_pilots.shape[2]} does not match "
                f"`receive_array_shape` {self._receive_array_shape}."
            )
        h_ls, ls_err = LSChannelEstimator.estimate_at_pilot_locations(
            self,
            y_pilots,
            no,
        )
        ls_err_full = ls_err.expand_as(h_ls.real)
        grouped_h = self._gather_pilot_groups(h_ls)[..., 0].movedim(-2, -1)
        grouped_var = self._gather_pilot_groups(ls_err_full)[..., 0].movedim(-2, -1)

        flat_h = grouped_h.reshape(-1, self._num_rx_ant)
        flat_var = grouped_var.reshape(-1, self._num_rx_ant)
        sigma2 = flat_var[:, :1].unsqueeze(-1)

        z = _forward_q_transform(
            flat_h,
            self._receive_array_shape,
            self._receive_array_shape,
        )
        power_spec = z.real.square() + z.imag.square()
        c_ml = torch.relu(power_spec - sigma2)
        denom = (c_ml + sigma2).clamp_min(torch.finfo(power_spec.dtype).tiny)
        gain = torch.where(sigma2 == 0.0, torch.ones_like(c_ml), c_ml / denom)
        h_hat = _adjoint_q_transform(
            z * gain,
            self._receive_array_shape,
            self._receive_array_shape,
        )

        # Plug-in circulant posterior marginal variance: (1/M) sum_k (c_ml * sigma^2)/(c_ml + sigma^2)
        post_var_spec = torch.where(sigma2 == 0.0, torch.zeros_like(c_ml), gain * sigma2)
        post_var_ant = post_var_spec.mean(dim=(-2, -1), keepdim=False).unsqueeze(-1).expand_as(flat_var)

        grouped_out = h_hat.reshape_as(grouped_h).movedim(-1, -2).unsqueeze(-1)
        grouped_err = (
            self._err_var_scale
            * post_var_ant.reshape_as(grouped_var).movedim(-1, -2).unsqueeze(-1)
        )
        return (
            self._scatter_pilot_groups(torch.zeros_like(h_ls), grouped_out),
            self._scatter_pilot_groups(torch.zeros_like(ls_err_full), grouped_err),
        )
