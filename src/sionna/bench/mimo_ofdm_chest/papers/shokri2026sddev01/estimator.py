# SPDX-FileCopyrightText: Copyright (c) 2026 Majdi Ahmad Shokri
# SPDX-License-Identifier: Apache-2.0
"""SANAD Delay-Doppler Estimator (SDDE) - Accelerated Drop-In Implementation."""
import math
import torch
from torch import nn


def karcher_spd_mean(covs, *, steps=3, alpha=0.75, eps=1e-6, log_clamp=20.0):
    """Riemannian Karcher/Frechet mean on the CAT(0) SPD manifold P_A via Mann geodesic steps."""
    A = covs.shape[-1]
    eye = torch.eye(A, dtype=covs.dtype, device=covs.device)
    covs_reg = 0.5 * (covs + covs.mH) + eps * eye
    R = covs_reg.mean(dim=-3)
    for _ in range(steps):
        evals, evecs = torch.linalg.eigh(R)
        evals = evals.clamp_min(eps)
        inv_sqrt = evals.rsqrt()
        sqrt_evals = evals * inv_sqrt
        R_inv_sqrt = (evecs * inv_sqrt.unsqueeze(-2)) @ evecs.mH
        R_sqrt = (evecs * sqrt_evals.unsqueeze(-2)) @ evecs.mH
        M = R_inv_sqrt.unsqueeze(-3) @ covs_reg @ R_inv_sqrt.unsqueeze(-3)
        M = 0.5 * (M + M.mH)
        m_evals, m_evecs = torch.linalg.eigh(M)
        m_log = (m_evecs * m_evals.clamp_min(eps).log().unsqueeze(-2)) @ m_evecs.mH
        tangent = alpha * m_log.mean(dim=-3)
        t_evals, t_evecs = torch.linalg.eigh(tangent)
        step_exp = (t_evecs * t_evals.clamp(-log_clamp, log_clamp).exp().unsqueeze(-2)) @ t_evecs.mH
        R = R_sqrt @ step_exp @ R_sqrt
        R = 0.5 * (R + R.mH)
    return R


class RiemannianSpatialFilter(nn.Module):
    """CAT(0) Karcher-mean spatial covariance and Wiener MMSE projection."""
    def __init__(self, steps=3, alpha=0.75, subbands=8, snr_pivot=15.0, log_clamp=20.0):
        super().__init__()
        self.steps = int(steps)
        self.alpha = float(alpha)
        self.subbands = int(subbands)
        self.snr_pivot = float(snr_pivot)
        self.log_clamp = float(log_clamp)

    def estimate_filter(self, y, noise_var, eff_noise_var):
        L_total, A = y.shape[-2], y.shape[-1]
        tiny = torch.finfo(noise_var.dtype).tiny
        K = min(self.subbands, max(1, L_total // max(A, 4)))
        if K < 2 or A == 1:
            eye = torch.eye(A, dtype=y.dtype, device=y.device).expand(*y.shape[:-2], A, A)
            return eye, y.real.new_ones(*y.shape[:-2])
        L = L_total // K
        yk = y[..., :K * L, :].reshape(*y.shape[:-2], K, L, A)
        # Antenna observations are rows h^T, not h^H. Form E[h h^H].
        # The existing residual @ W_s.T applies the physical column filter.
        covs = (yk.transpose(-1, -2) @ yk.conj()) / float(L)
        R_karcher = karcher_spd_mean(covs, steps=self.steps, alpha=self.alpha, eps=1e-6, log_clamp=self.log_clamp)
        lam, U = torch.linalg.eigh(R_karcher)
        lam_sig = (lam - noise_var).clamp_min(0.0)
        w_eigs = lam_sig / (lam_sig + eff_noise_var.clamp_min(tiny))
        sig_pow = y.abs().square().mean(dim=(-2, -1))
        stream_snr = sig_pow / noise_var.squeeze(-1).clamp_min(tiny)
        alpha_r = (1.0 / (1.0 + stream_snr / self.snr_pivot)).unsqueeze(-1)
        w_eff = (1.0 - alpha_r) + alpha_r * w_eigs
        W_s = (U * w_eff.unsqueeze(-2)) @ U.mH
        ret_res = w_eff.square().mean(dim=-1)
        return W_s, ret_res


class DelayDopplerCore(nn.Module):
    """Inputs [B,R,G,2,A,M], output [B,R,G,T,A,N]."""
    def __init__(self, n, bins, cp, times, *, paths=20, oversample=8, margin=12,
                 stop_scale=3., residual_scale=3., ridge=1e-6, refine_steps=3,
                 doppler_limit=.005, spatial_scale=.125, residual_time_shrink=1.5,
                 pool_residual_power=True, adaptive_stop=True, adaptive_var=True,
                 riemannian_residual=True, karcher_steps=3, snr_pivot=15.0, var_floor=0.35,
                 num_rows=4, num_cols=4, dtype=torch.float32, device='cpu'):
        super().__init__()
        if not (isinstance(paths, int) and 1 <= paths <= 24 and oversample in (4, 8, 16)
                and isinstance(margin, int) and margin >= 0 and isinstance(refine_steps, int)
                and 0 <= refine_steps <= 4 and 0 < doppler_limit <= .15 and stop_scale > 0
                and residual_scale >= 0 and ridge > 0 and spatial_scale >= 0
                and residual_time_shrink >= 0 and num_rows >= 1 and num_cols >= 1
                and isinstance(karcher_steps, int) and 1 <= karcher_steps <= 10
                and snr_pivot > 0 and 0.0 <= var_floor <= 1.0
                and all(math.isfinite(x) for x in (stop_scale, residual_scale, ridge, doppler_limit, spatial_scale, residual_time_shrink, snr_pivot, var_floor))):
            raise ValueError('invalid estimator settings')
        bins = torch.as_tensor(bins, dtype=torch.long, device='cpu')
        if bins.ndim != 2 or bins.shape[-1] < 4:
            raise ValueError('expected uniform pilot comb')
        self.n = int(n)
        self.m = int(bins.shape[-1])
        self.paths = paths
        self.os = oversample
        self.rows = int(num_rows)
        self.cols = int(num_cols)
        self.a = self.rows * self.cols
        if adaptive_stop:
            doppler_factor = 1.0 + 0.10 * min(1.0, max(0.0, (float(doppler_limit) - 0.005) / 0.095))
            self.stop = float(stop_scale) * doppler_factor
        else:
            self.stop = float(stop_scale)
        self.residual = float(residual_scale)
        self.v5_adaptive_stop = False
        self.v5_adaptive_ridge = False
        self.ridge_transition_db = 18.0
        self.ridge_temperature_db = 2.0
        self.collect_diagnostics = False
        self.diagnostics = []
        self.snr_adaptive = False
        self.snr_transition_db = 3.0
        self.snr_temperature_db = 2.0
        self.ridge = float(ridge)
        self.refine_steps = refine_steps
        self.nu_limit = float(doppler_limit)
        self.spatial = float(spatial_scale)
        self.temporal = float(residual_time_shrink)
        self.pool_residual_power = bool(pool_residual_power)
        self.adaptive_var = bool(adaptive_var)
        self.var_floor = float(var_floor)
        self.riemannian_residual = bool(riemannian_residual)
        self.riemannian_filter = (
            RiemannianSpatialFilter(steps=karcher_steps, alpha=0.75, subbands=8, snr_pivot=snr_pivot)
            if self.riemannian_residual else None
        )
        spacing = bins.diff(dim=-1)
        if not (spacing == spacing[0, 0]).all() or spacing[0, 0] < 1 or self.m * int(spacing[0, 0]) != self.n or paths >= self.m:
            raise ValueError('full periodic uniform comb with fewer paths than tones required')
        self.lo = -margin
        self.hi = min(int(cp) + margin, self.m - margin - 1)
        if self.hi <= 0 or margin >= self.m // 2:
            raise ValueError('ambiguous delay support')
        self.negative = margin * oversample
        n_fft = self.m * oversample
        q = torch.arange(n_fft)
        search = (q <= self.hi * oversample) | (q >= (self.m - margin) * oversample)
        search_idx = torch.nonzero(search, as_tuple=True)[0]
        left_idx = (search_idx - 1) % n_fft
        right_idx = (search_idx + 1) % n_fft

        pilot = torch.arange(self.m, dtype=torch.float64) * int(spacing[0, 0])
        target = torch.arange(self.n, dtype=torch.float64)[None, :] - bins[:, 0, None]
        lags = torch.arange(self.lo, self.hi + 1, dtype=torch.float64)
        F = torch.exp((-2j * math.pi / self.n) * pilot[:, None] * lags[None, :])
        J = F.mH / self.m
        Fb = torch.exp((-2j * math.pi / self.n) * target[:, :, None] * lags[None, None, :])
        time = torch.as_tensor(times, dtype=torch.float64, device='cpu')
        if time.ndim != 1:
            raise ValueError('time axis must be one-dimensional')
        epoch = torch.tensor([-.5, .5], dtype=torch.float64)
        nu = torch.linspace(-doppler_limit, doppler_limit, 5, dtype=torch.float64)
        mix = torch.exp(-2j * math.pi * nu[:, None] * epoch[None, :]) / 2

        pf = (-2j * math.pi / self.n) * pilot.repeat(2)[:, None]
        pt = (2j * math.pi) * epoch.repeat_interleave(self.m)[:, None]
        ridge_eye = (self.ridge * 2 * self.m) * torch.eye(paths, dtype=torch.complex128)
        gn_damping = 1e-3 * torch.eye(2 * paths, dtype=torch.float64)

        cd = torch.complex128 if dtype == torch.float64 else torch.complex64

        def buf(name, x):
            self.register_buffer(
                name,
                x.to(device=device, dtype=cd if x.is_complex() else dtype if x.is_floating_point() else x.dtype),
                persistent=False,
            )

        for name, x in [
            ('search', search), ('search_idx', search_idx),
            ('left_idx', left_idx), ('right_idx', right_idx),
            ('pilot', pilot), ('target', target), ('time', time),
            ('epoch', epoch), ('mix', mix), ('J', J), ('Fb', Fb),
            ('ridge_eye', ridge_eye), ('gn_damping', gn_damping),
            ('pf', pf), ('pt', pt),
            ('row', torch.arange(self.rows, dtype=torch.float64)),
            ('col', torch.arange(self.cols, dtype=torch.float64)),
        ]:
            buf(name, x)

    def _atoms(self, tau, nu, mask=None):
        f = torch.exp((-2j * math.pi / self.n) * self.pilot[:, None] * tau[..., None, :])
        t = torch.exp(2j * math.pi * self.epoch[:, None] * nu[..., None, :])
        atoms = (t[..., :, None, :] * f[..., None, :, :]).flatten(-3, -2)
        return atoms if mask is None else atoms * mask[..., None, :]

    def _spatial(self, coef, noise):
        if self.spatial == 0 or self.a == 1:
            return coef, coef.real.new_ones(*coef.shape[:-1])
        c = coef.reshape(*coef.shape[:-1], self.rows, self.cols)
        tiny = torch.finfo(coef.real.dtype).tiny
        dr = torch.angle((c[..., 1:, :] * c[..., :-1, :].conj()).sum((-2, -1))) if self.rows > 1 else torch.zeros_like(c[..., 0, 0].real)
        dc = torch.angle((c[..., :, 1:] * c[..., :, :-1].conj()).sum((-2, -1))) if self.cols > 1 else torch.zeros_like(dr)
        for _ in range(2):
            if self.rows > 1:
                c_r = (c * torch.exp(-1j * dc[..., None, None] * self.col[None, :])).sum(-1)
                dr = torch.angle((c_r[..., 1:] * c_r[..., :-1].conj()).sum(-1))
            if self.cols > 1:
                c_c = (c * torch.exp(-1j * dr[..., None, None] * self.row[:, None])).sum(-2)
                dc = torch.angle((c_c[..., 1:] * c_c[..., :-1].conj()).sum(-1))
        u = torch.exp(1j * (dr[..., None, None] * self.row[:, None] + dc[..., None, None] * self.col[None, :])).flatten(-2) / math.sqrt(self.a)
        p = u * (u.conj() * coef).sum(-1, keepdim=True)
        d = coef - p
        innovation = d.abs().square().mean(-1, keepdim=True)
        g = (1 - self.spatial * noise.mean(-1, keepdim=True) * (1 - 1 / self.a) / innovation.clamp_min(tiny)).clamp(0, 1)
        ret = (1.0 / self.a) + (1.0 - 1.0 / self.a) * g.squeeze(-1).square()
        return p + g * d, ret

    def _pursuit(self, y, floor, weight=None):
        B, R, G, L, A = y.shape
        M = L // 2
        eps = torch.finfo(floor.dtype).eps
        tiny = torch.finfo(floor.dtype).tiny
        os_sq = float(self.os ** 2)
        n_fft = M * self.os
        q_valid = int(self.search_idx.numel())
        norm_thresh = math.sqrt(2 * M) * 1e-3
        n_lead = B * R * G
        scale_pilot = -2.0 * math.pi / self.n

        res = y.clone()
        basis = y.new_zeros(B, R, G, 2 * M, self.paths)
        delays, dopplers, alive = [], [], []
        initial_peak = None

        for step in range(self.paths):
            r = res.view(B, R, G, 2, M, A)
            r_ifft = torch.fft.ifft(r, n=n_fft, dim=-2)
            # Support-restricted Doppler beamforming via dense GEMM
            r_val = r_ifft.index_select(-2, self.search_idx)
            comb_val = torch.matmul(self.mix, r_val.reshape(n_lead, 2, q_valid * A)).view(B, R, G, 5, q_valid, A)
            power = (comb_val.real.square() + comb_val.imag.square()).mean(-1) * os_sq
            flat = power.flatten(-2)
            ix = flat.argmax(-1)
            di = ix // q_valid
            qi = ix % q_valid
            fi = self.search_idx[qi]
            pk = flat.gather(-1, ix[..., None]).squeeze(-1)

            # Evaluate parabolic neighbors ONLY at winning (di, fi)
            li = self.left_idx[qi]
            ri = self.right_idx[qi]
            mix_d = self.mix[di]
            r_left = r_ifft.gather(-2, li[..., None, None, None].expand(B, R, G, 2, 1, A)).squeeze(-2)
            r_right = r_ifft.gather(-2, ri[..., None, None, None].expand(B, R, G, 2, 1, A)).squeeze(-2)
            c_left = (mix_d[..., None] * r_left).sum(-2)
            c_right = (mix_d[..., None] * r_right).sum(-2)
            left = (c_left.real.square() + c_left.imag.square()).mean(-1) * os_sq
            right = (c_right.real.square() + c_right.imag.square()).mean(-1) * os_sq

            l = left.clamp_min(tiny).log()
            c = pk.clamp_min(tiny).log()
            rr = right.clamp_min(tiny).log()
            den = l - 2 * c + rr
            delta = torch.where((left > 0) & (right > 0) & (den < -eps), (.5 * (l - rr) / den.clamp_max(-eps)).clamp(-.5, .5), 0.)
            tau = (fi.to(floor.dtype) + delta) / self.os
            tau = torch.where(fi >= n_fft - self.negative, tau - M, tau).clamp(self.lo, self.hi)

            # Reuse frequency steering vector f for Doppler extraction and atom construction
            phase_f = (scale_pilot * self.pilot) * tau[..., None]
            f = torch.polar(torch.ones_like(phase_f), phase_f)
            epoch_coef = (f.conj()[..., None, None, :] @ r).squeeze(-2) / float(M)
            nu = (torch.angle((epoch_coef[..., 1, :] * epoch_coef[..., 0, :].conj()).sum(-1)) / (2 * math.pi)).clamp(-self.nu_limit, self.nu_limit)
            if initial_peak is None:
                initial_peak = pk.clamp_min(0)
            phase_t = (2.0 * math.pi * self.epoch) * nu[..., None]
            t_vec = torch.polar(torch.ones_like(phase_t), phase_t)
            q = (t_vec[..., :, None] * f[..., None, :]).flatten(-2)

            if step > 0:
                b_view = basis[..., :step]
                q = q - (b_view @ (b_view.mH @ q.unsqueeze(-1))).squeeze(-1)
                q = q - (b_view @ (b_view.mH @ q.unsqueeze(-1))).squeeze(-1)
            norm = (q.real.square() + q.imag.square()).sum(-1).sqrt()
            score = pk
            if getattr(self, "projection_pursuit", False):
                unit = q / norm.clamp_min(eps)[..., None]
                projection = unit.conj().unsqueeze(-2) @ res
                score = projection.abs().square().mean(dim=(-2, -1)) / (2 * M)
                if weight is not None:
                    score = torch.lerp(pk, score, weight)
            active = (score > torch.maximum(self.stop * floor, 1e-7 * initial_peak)) & (norm > norm_thresh) & torch.isfinite(score)
            q = q / norm.clamp_min(eps)[..., None] * active[..., None]
            if step < self.paths - 1:
                proj = q.conj().unsqueeze(-2) @ res
                res.sub_(q.unsqueeze(-1) @ proj)
                basis[..., step] = q
            delays.append(tau)
            dopplers.append(nu)
            alive.append(active)

        tau = torch.stack(delays, -1)
        nu = torch.stack(dopplers, -1)
        mask = torch.stack(alive, -1)
        return tau, nu, mask

    def _run_pursuit(self, y, floor, weight=None):
        # Opt-in, GPU only; never capture eigendecomposition, ridge solve or fallback.
        if not getattr(self, "graph_pursuit", False) or not y.is_cuda:
            return self._pursuit(y, floor, weight)
        if torch.is_grad_enabled():
            raise RuntimeError("Pursuit graph requires disabled gradients")
        # One graph per fixed estimator/input shape. Reinstantiate for new shape/device.
        key = (y.shape, y.stride(), y.dtype, y.device, floor.shape, floor.stride(), floor.dtype, weight is not None)
        if getattr(self, "_graph_key", None) is not None and self._graph_key != key:
            raise RuntimeError("Pursuit graph shape changed; instantiate a fresh estimator")
        if getattr(self, "_pursuit_graph", None) is None:
            # Warm up libraries outside capture. Fail loudly if capture is unsupported.
            # This path must be excluded from steady-state timing.
            self._graph_y = y.clone()
            self._graph_floor = floor.clone()
            self._graph_weight = None if weight is None else weight.clone()
            current = torch.cuda.current_stream(y.device)
            side = torch.cuda.Stream(device=y.device)
            side.wait_stream(current)
            with torch.cuda.stream(side):
                for _ in range(3):
                    self._pursuit(self._graph_y, self._graph_floor, self._graph_weight)
            current.wait_stream(side)
            torch.cuda.synchronize(y.device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                self._graph_outputs = self._pursuit(self._graph_y, self._graph_floor, self._graph_weight)
            self._pursuit_graph = graph
            self._graph_key = key
        self._graph_y.copy_(y)
        self._graph_floor.copy_(floor)
        if weight is not None:
            self._graph_weight.copy_(weight)
        self._pursuit_graph.replay()
        # Protect output lifetime against the next graph replay.
        return tuple(x.clone() for x in self._graph_outputs)

    def forward(self, z, v):
        B, R, G, K, A, M = z.shape
        if K != 2 or A != self.a or M != self.m:
            raise ValueError('unexpected pilot geometry')
        y = z.permute(0, 1, 2, 3, 5, 4).reshape(B, R, G, 2 * M, A)
        nv = v.mean(dim=(3, 5))
        floor = nv.mean(-1) / (2 * M)
        eps = torch.finfo(v.dtype).eps
        tiny = torch.finfo(v.dtype).tiny
        # Per batch, receiver and stream; no true channel or Eb/N0 required.
        ridge_eye = self.ridge_eye
        if self.snr_adaptive or self.v5_adaptive_stop or self.v5_adaptive_ridge:
            noise = nv.mean(-1)
            signal = (z.abs().square().mean(dim=(-3, -2, -1)) - noise).clamp_min(tiny)
            snr_db = 10.0 * (signal.log10() - noise.clamp_min(tiny).log10())
            alpha = torch.sigmoid((snr_db - self.snr_transition_db) / self.snr_temperature_db)
            # Scale the existing pursuit floor so CUDA graph inputs remain dynamic.
            if self.v5_adaptive_stop:
                pursuit_floor = floor * ((2.1875 + 1.8125 * alpha) / 4.0)
            elif self.snr_adaptive:
                pursuit_floor = floor * (0.875 + 0.125 * alpha)
            else:
                pursuit_floor = floor
            residual_scale = (self.residual * (5.0 / 6.0 + alpha / 6.0))[..., None, None] if self.snr_adaptive else self.residual
            if self.v5_adaptive_ridge:
                alpha_ridge = torch.sigmoid((snr_db - self.ridge_transition_db) / self.ridge_temperature_db)
                ridge_ratio = 1.0 - 0.95 * alpha_ridge
                ridge_eye = self.ridge_eye * ridge_ratio[..., None, None]
        else:
            pursuit_floor = floor
            residual_scale = self.residual
        if self.collect_diagnostics and (self.snr_adaptive or self.v5_adaptive_stop or self.v5_adaptive_ridge):
            with torch.no_grad():
                stop_ratio = pursuit_floor / floor.clamp_min(tiny)
                ridge_value = self.ridge * ridge_ratio if self.v5_adaptive_ridge else torch.full_like(snr_db, self.ridge)
                self.diagnostics.append(torch.stack((snr_db, self.stop * stop_ratio, ridge_value), dim=-1).detach().cpu())
        v8_alpha = None
        if getattr(self, "complementary_adaptation", False):
            noise = nv.mean(-1)
            signal = (z.abs().square().mean(dim=(-3, -2, -1)) - noise).clamp_min(tiny)
            pilot_snr = 10.0 * (signal.log10() - noise.clamp_min(tiny).log10())
            v8_alpha = torch.sigmoid((pilot_snr - self.v8_transition_db) / self.v8_temperature_db)
        # V25: noise-adaptive support threshold relaxation.
        relax = getattr(self, "nassr_relax", 0.)
        beta = getattr(self, "nassr_beta", 0.)
        if relax > 0 or beta > 0:
            noise = nv.mean(-1)
            signal = (y.abs().square().mean((-2, -1)) - noise).clamp_min(tiny)
            rho = 10. * (signal.log10() - noise.clamp_min(tiny).log10())
            support_weight = ((20. - rho) / 10.).clamp(0., 1.)
            support_weight = torch.where(torch.isfinite(support_weight), support_weight, 0.)
            pursuit_floor = pursuit_floor * (1. - relax * support_weight)
        tau, nu, mask = self._run_pursuit(y, pursuit_floor, None if v8_alpha is None else 1 - v8_alpha)

        D = self._atoms(tau, nu, mask)

        def fit(d):
            L, info = torch.linalg.cholesky_ex(d.mH @ d + ridge_eye, check_errors=False)
            tmp = torch.linalg.solve_triangular(L, d.mH, upper=False)
            inv = torch.linalg.solve_triangular(L.mH, tmp, upper=True)
            inv = torch.where((info == 0)[..., None, None] & torch.isfinite(inv), inv, 0.)
            c = inv @ y
            return inv, c, y - d @ c

        inv, coef, res = fit(D)
        # V25: soft reliability penalty on uncertain admitted paths.
        if beta > 0:
            uncertainty = inv.abs().square().sum(-1) * nv.sum(-1, keepdim=True)
            power = coef.abs().square().sum(-1)
            reliability = (1. - uncertainty / power.clamp_min(tiny)).clamp(0., 1.)
            penalty = beta * support_weight[..., None] * (1. - reliability).square()
            penalty = torch.where(mask & torch.isfinite(penalty), penalty, 0.)
            ridge_eye = ridge_eye + torch.diag_embed(penalty.to(D.dtype) * (2 * M))
            inv, coef, res = fit(D)
        res_energy = res.abs().square().sum((-2, -1))

        nv_sum = nv.sum(-1, keepdim=True)
        for _ in range(self.refine_steps):
            deriv = torch.cat((self.pf * D, self.pt * D), -1)
            jac = deriv - D @ (inv @ deriv)
            gc = coef.conj() @ coef.transpose(-1, -2)
            gram_c = gc.tile(2, 2)
            H = ((jac.mH @ jac) * gram_c).real
            j_res = jac.mH @ res
            rhs = torch.cat((
                (coef.conj() * j_res[..., :self.paths, :]).sum(-1).real,
                (coef.conj() * j_res[..., self.paths:, :]).sum(-1).real,
            ), -1)
            c_diag = inv.abs().square().sum(-1)
            path_noise = (c_diag * nv_sum).clamp_min(tiny)
            # V12: optional noise-debiased geometric reliability
            if getattr(self, "jnar_debias", False):
                path_snr = (
                    coef.abs().square().sum(-1) - path_noise
                ).clamp_min(0.0) / path_noise
            else:
                path_snr = coef.abs().square().sum(-1) / path_noise
            visc = (0.25 / (1.0 + path_snr)).tile(2)
            scale = H.diagonal(dim1=-2, dim2=-1).clamp_min(eps).sqrt()
            Hs = H / scale[..., None] / scale[..., None, :]
            damping = self.gn_damping + torch.diag_embed(visc)
            step_gn, info = torch.linalg.solve_ex(Hs + damping, (rhs / scale).unsqueeze(-1), check_errors=False)
            step_gn = step_gn.squeeze(-1) / scale
            step_gn = torch.where((info == 0)[..., None] & torch.isfinite(step_gn), step_gn, 0.)
            a, b = step_gn.split(self.paths, -1)
            da = a.clamp(-.35, .35) * mask
            db = b.clamp(-.04, .04) * mask

            tau2 = (tau + da).clamp(self.lo, self.hi)
            nu2 = (nu + db).clamp(-self.nu_limit, self.nu_limit)
            D2 = self._atoms(tau2, nu2, mask)
            iv, c, r = fit(D2)
            r_energy = r.abs().square().sum((-2, -1))
            accept = r_energy < res_energy

            # CUDA: avoid a host synchronization; accepted streams retain full steps.
            if (y.is_cuda and not getattr(self, "conditional_half_step", False)) or not accept.all():
                tau_h = (tau + 0.5 * da).clamp(self.lo, self.hi)
                nu_h = (nu + 0.5 * db).clamp(-self.nu_limit, self.nu_limit)
                D_h = self._atoms(tau_h, nu_h, mask)
                iv_h, c_h, r_h = fit(D_h)
                r_energy_h = r_h.abs().square().sum((-2, -1))
                accept_h = (~accept) & (r_energy_h < res_energy)
                accept = accept | accept_h
                tau2 = torch.where(accept_h[..., None], tau_h, tau2)
                nu2 = torch.where(accept_h[..., None], nu_h, nu2)
                D2 = torch.where(accept_h[..., None, None], D_h, D2)
                iv = torch.where(accept_h[..., None, None], iv_h, iv)
                c = torch.where(accept_h[..., None, None], c_h, c)
                r = torch.where(accept_h[..., None, None], r_h, r)
                r_energy = torch.where(accept_h, r_energy_h, r_energy)

            res_energy = torch.where(accept, r_energy, res_energy)
            tau = torch.where(accept[..., None], tau2, tau)
            nu = torch.where(accept[..., None], nu2, nu)
            D = torch.where(accept[..., None, None], D2, D)
            inv = torch.where(accept[..., None, None], iv, inv)
            coef = torch.where(accept[..., None, None], c, coef)
            res = torch.where(accept[..., None, None], r, res)

        # V7-A: one support-fixed refit after geometric refinement.
        # Estimate path power by subtracting the propagated noise power.
        if getattr(self, "path_adaptive_ridge", False):
            variance = inv.abs().square().sum(-1) * nv.sum(-1, keepdim=True)
            power = coef.abs().square().sum(-1)
            gamma = (power - variance).clamp_min(0) / variance.clamp_min(tiny)
            penalty = self.ridge * (0.05 + 0.95 / (1 + gamma / self.path_snr_pivot))
            penalty = torch.where(mask, penalty, torch.full_like(penalty, self.ridge))
            # V18-CARR:
            # Coherence-Aware Ridge Regularization.
            carr_kappa = getattr(
                self, "carr_kappa", 0.0
            )

            if carr_kappa > 0.0:

                gram = D.mH @ D

                atom_norm = (
                    gram.diagonal(
                        dim1=-2,
                        dim2=-1
                    ).real.clamp_min(tiny).sqrt()
                )

                coherence = (
                    gram.abs()
                    / atom_norm[..., :, None]
                    / atom_norm[..., None, :]
                ).clamp(0.0, 1.0)

                active_pairs = (
                    mask[..., :, None]
                    & mask[..., None, :]
                )

                diagonal = torch.eye(
                    self.paths,
                    dtype=torch.bool,
                    device=D.device
                )

                valid_pairs = (
                    active_pairs & (~diagonal)
                )

                coherence = torch.where(
                    valid_pairs,
                    coherence,
                    torch.zeros_like(coherence)
                )

                mu = coherence.amax(dim=-1)

                mu = torch.where(
                    torch.isfinite(mu),
                    mu,
                    torch.zeros_like(mu)
                )

                # V19-ACARR:
                # Local pilot-SNR adaptive kappa.

                kappa_low = getattr(
                    self, "acarr_kappa_low", carr_kappa
                )

                kappa_high = getattr(
                    self, "acarr_kappa_high", carr_kappa
                )

                # Constant references preserve the
                # original V18 scalar arithmetic.
                if kappa_low != kappa_high:

                    local_noise = nv.mean(-1)

                    local_signal = (
                        y.abs().square().mean((-2, -1))
                        - local_noise
                    ).clamp_min(tiny)

                    rho = 10.0 * (
                        local_signal.log10()
                        - local_noise.clamp_min(tiny).log10()
                    )

                    transition = getattr(
                        self, "acarr_transition_db", 20.0
                    )

                    temperature = getattr(
                        self, "acarr_temperature_db", 3.0
                    )

                    weight = torch.sigmoid(
                        (transition - rho) / temperature
                    )

                    adaptive_kappa = (
                        kappa_high
                        + (kappa_low - kappa_high) * weight
                    )

                    adaptive_kappa = torch.where(
                        torch.isfinite(adaptive_kappa),
                        adaptive_kappa,
                        torch.full_like(
                            adaptive_kappa, kappa_high
                        )
                    ).clamp(kappa_high, kappa_low)

                    carr_kappa = adaptive_kappa[..., None]

                multiplier = (
                    1.0
                    + carr_kappa * mu.square()
                )

                penalty = torch.where(
                    mask,
                    penalty * multiplier,
                    penalty
                )

            path_eye = torch.diag_embed(penalty.to(D.dtype) * (2 * M))
            if v8_alpha is None:
                ridge_eye = path_eye
            else:
                w = v8_alpha[..., None, None]
                ridge_eye = ridge_eye * (1 - w) + path_eye * w
            inv_new, coef_new, res_new = fit(D)
            good = (inv_new.abs().sum((-2, -1)) > 0) & torch.isfinite(coef_new).all((-2, -1))
            inv = torch.where(good[..., None, None], inv_new, inv)
            coef = torch.where(good[..., None, None], coef_new, coef)
            res = torch.where(good[..., None, None], res_new, res)

        # V23: uncertainty-weighted support-fixed ridge refit
        strength = getattr(self, "nacr_strength", 0.0)
        high = getattr(self, "nacr_high", strength)
        if strength > 0 or high > 0:
            uncertainty = inv.abs().square().sum(-1) * nv.sum(-1, keepdim=True)
            power = coef.abs().square().sum(-1)
            fraction = (uncertainty / power.clamp_min(tiny)).clamp(0., 1.)
            noise = nv.mean(-1)
            signal = (y.abs().square().mean((-2, -1)) - noise).clamp_min(tiny)
            rho = 10. * (signal.log10() - noise.clamp_min(tiny).log10())
            weight = ((20. - rho) / 10.).clamp(0., 1.)
            if high != strength:
                u = ((rho - 10.) / 10.).clamp(0., 1.)
                strength = (strength + (high - strength) * u)[..., None]
            extra = strength * weight[..., None] * fraction
            extra = torch.where(mask & torch.isfinite(extra), extra, 0.)
            ridge_eye = ridge_eye + torch.diag_embed(extra.to(D.dtype) * (2 * M))
            eta = getattr(self, "cacr_eta", 0.)
            if eta > 0:
                cov = inv @ inv.mH
                scale = cov.diagonal(dim1=-2, dim2=-1).real.clamp_min(tiny).sqrt()
                corr = cov / scale[..., :, None] / scale[..., None, :]
                corr = torch.where(torch.isfinite(corr), corr, 0.)
                q = extra.sqrt().to(D.dtype)
                joint = q[..., :, None] * corr * q[..., None, :]
                joint = (joint + joint.mH) * 0.5
                # Convex blend of diagonal and joint PSD penalties.
                ridge_eye = ridge_eye + eta * (joint - torch.diag_embed(extra.to(D.dtype))) * (2 * M)
            inv_new, coef_new, res_new = fit(D)
            good = (inv_new.abs().sum((-2, -1)) > 0) & torch.isfinite(coef_new).all((-2, -1)) & (extra.amax(-1) > 0)
            inv = torch.where(good[..., None, None], inv_new, inv)
            coef = torch.where(good[..., None, None], coef_new, coef)
            res = torch.where(good[..., None, None], res_new, res)

        # V11: Noise-Adaptive Path Coefficient Shrinkage
        beta = getattr(self, "napcs_beta", 0.0)

        if beta > 0:
            path_noise = (
                inv.abs().square().sum(-1)
                * nv.sum(-1, keepdim=True)
            )

            path_power = coef.abs().square().sum(-1)

            path_gain = (
                1.0 - beta * (
                    path_noise / path_power.clamp_min(tiny)
                )
            ).clamp(0.0, 1.0)

            path_gain = torch.where(
                torch.isfinite(path_gain),
                path_gain,
                torch.ones_like(path_gain)
            )

            path_gain = torch.where(
                mask,
                path_gain,
                torch.ones_like(path_gain)
            )

            # Consistent inverse, coefficients and residual
            inv = inv * path_gain[..., None]
            coef = coef * path_gain[..., None]
            res = y - D @ coef

        C = inv @ inv.mH
        coef_noise = C.diagonal(dim1=-2, dim2=-1).real[..., None] * nv[..., None, :]
        cs, ret = self._spatial(coef, coef_noise)

        F = torch.exp((-2j * math.pi / self.n) * self.target[None, None, :, :, None] * tau[..., None, :])
        T = torch.exp(2j * math.pi * self.time[:, None] * nu[..., None, :])
        full = T[..., :, None, :] * F[..., None, :, :]
        if torch.is_grad_enabled():
            full = full * mask[..., None, None, :]
        else:
            full.mul_(mask[..., None, None, :])

        r = res.reshape(B, R, G, 2, M, A)
        d = D.reshape(B, R, G, 2, M, self.paths)
        iv = inv.reshape(B, R, G, self.paths, 2, M).transpose(-3, -2)
        # Keep separate GEMMs to preserve accumulation order.
        tap = self.J @ r
        U = self.J @ d
        cross = iv @ self.J.mH
        residual_tap_norm = (1 / M + (U @ C.unsqueeze(-3) * U.conj()).sum(-1).real - 2 * (U * cross.transpose(-1, -2)).sum(-1).real).clamp_min(0)
        tapvar = residual_tap_norm[..., None] * nv[..., None, None, :]
        power = tap.abs().square().mean(-1)
        nf = tapvar.mean(-1)
        if self.pool_residual_power:
            power = power.mean(dim=-2, keepdim=True)
            nf_for_gain = nf.mean(dim=-2, keepdim=True)
        else:
            nf_for_gain = nf
        gain = (1 - residual_scale * nf_for_gain / power.clamp_min(tiny)).clamp(0, 1)
        # V15: Noise-Calibrated Residual Recovery
        eta = getattr(self, "ncrr_eta", 0.0)

        if eta > 0:

            residual_signal = (
                power - nf_for_gain
            ).clamp_min(0.0)

            recovery_gain = (
                residual_signal
                / (
                    residual_signal + nf_for_gain
                ).clamp_min(tiny)
            ).clamp(0.0, 1.0)

            recovery_gain = torch.where(
                torch.isfinite(recovery_gain),
                recovery_gain,
                gain
            )

            gain = (
                (1.0 - eta) * gain
                + eta * recovery_gain
            ).clamp(0.0, 1.0)

        gain = torch.where(nf == 0, 1., gain)
        Fb = self.Fb[None, None, :, None, :, :]
        residual = Fb @ (tap * gain[..., None])
        if self.riemannian_filter is not None and self.a > 1 and self.spatial > 0:
            nv_mean = nv.mean(-1, keepdim=True)
            W_s, ret_res = self.riemannian_filter.estimate_filter(y, nv_mean, nv_mean / M)
            # Contiguous batched GEMM (replaces slow 7D broadcast einsum)
            residual = residual @ W_s.transpose(-1, -2).unsqueeze(-3)
        else:
            ret_res = y.real.new_ones(B, R, G)
        diff = (residual[..., 1, :, :] - residual[..., 0, :, :]) * .5
        dp = diff.abs().square().mean((-2, -1))
        gain_sq = gain.square()
        dn = (gain_sq * nf).sum(-1).mean(-1) * .5 * ret_res
        tg = (1 - self.temporal * dn / dp.clamp_min(tiny)).clamp(0, 1)
        w1 = .5 + self.time.clamp(-.5, .5) * tg[..., None]
        w0 = 1 - w1
        h = full @ cs.unsqueeze(-3) + w0[..., None, None] * residual[..., 0:1, :, :] + w1[..., None, None] * residual[..., 1:2, :, :]

        if self.adaptive_var:
            path_energy = coef.abs().square().sum(-1) * mask
            total_path_energy = path_energy.sum(-1)
            mean_ret = (ret * path_energy).sum(-1) / total_path_energy.clamp_min(tiny)
            mean_ret = torch.where(total_path_energy > 0, mean_ret, 1.0 / max(1, self.a)).clamp_min(self.var_floor)
            ret_scale = mean_ret[..., None, None]
            ret_sqrt = ret_scale.sqrt()
        else:
            ret_scale = 1.0
            ret_sqrt = 1.0

        Jd = Fb @ (gain[..., None] * U)
        V = (cross * gain[..., None, :]) @ Fb.mH
        if torch.is_grad_enabled():
            eff = full - w0[..., None, None] * Jd[..., 0:1, :, :] - w1[..., None, None] * Jd[..., 1:2, :, :]
        else:
            eff = full
            eff.sub_(w0[..., None, None] * Jd[..., 0:1, :, :])
            eff.sub_(w1[..., None, None] * Jd[..., 1:2, :, :])
        ac = (eff @ C.unsqueeze(-3) * eff.conj()).sum(-1).real * ret_scale
        direct = gain_sq.sum(-1) / M
        ret_res_var = ret_res.clamp_min(self.var_floor)
        rv = (w0.square() * direct[..., 0, None] + w1.square() * direct[..., 1, None]) * ret_res_var[..., None]
        crossfull = w0[..., None, None] * V[..., 0:1, :, :].transpose(-1, -2) + w1[..., None, None] * V[..., 1:2, :, :].transpose(-1, -2)
        varnorm = (ac + rv[..., None] + 2 * ret_sqrt * ret_res_var.sqrt()[..., None, None] * (eff * crossfull).sum(-1).real).clamp_min(0)
        pilot_res_excess = (
            res.abs().square().mean(dim=(-2, -1)) - nv.mean(dim=-1)
        ).clamp_min(0.0)
        var = varnorm[..., None] * nv[..., None, None, :] + pilot_res_excess[..., None, None, None]
        return h.transpose(-1, -2), var.transpose(-1, -2).clamp_min(0)


from sionna.phy.ofdm import BasePilotChannelEstimator, LSChannelEstimator


class _CompactEstimator(BasePilotChannelEstimator):
    """Robust noise-weighted local affine regression at active pilot positions."""
    def __init__(self, resource_grid, interpolation_type="lin",
                 neighbors=7, max_span=32, huber_cutoff=2.5,
                 irls_steps=4, km_alpha=0.75, mismatch_limit=3.0, cross_epoch=False,
                 precision=None, device=None, **kwargs):
        super().__init__(resource_grid, interpolation_type=interpolation_type,
                         precision=precision, device=device, **kwargs)
        if not isinstance(neighbors, int) or neighbors < 3 or neighbors > 15:
            raise ValueError("neighbors must be an integer in [3,15]")
        if not isinstance(max_span, int) or max_span < 1:
            raise ValueError("max_span must be a positive integer")
        if not isinstance(irls_steps, int) or not 1 <= irls_steps <= 12:
            raise ValueError("irls_steps must be an integer in [1,12]")
        if not all(math.isfinite(x) and x > 0 for x in (huber_cutoff, mismatch_limit)):
            raise ValueError("invalid robust or mismatch thresholds")
        self.neighbors = neighbors
        self.max_span = max_span
        self.huber_cutoff = huber_cutoff
        self.irls_steps = irls_steps
        if not 0 < km_alpha <= 1: raise ValueError("invalid KM alpha")
        self.km_alpha = float(km_alpha)
        self.mismatch_limit = mismatch_limit
        self.cross_epoch = bool(cross_epoch)
        pilots = self._pilot_pattern.pilots.detach().cpu()
        coords = self._pilot_ind.detach().cpu()
        tx, streams, p = pilots.shape
        n_eff = int(resource_grid.num_effective_subcarriers)
        physical = torch.as_tensor(resource_grid.effective_subcarrier_ind).cpu()
        self._pilot_shape = (tx, streams, p)
        q = tx * streams * p
        idx = torch.arange(q, dtype=torch.long)[:, None].expand(q, neighbors).clone()
        dx = torch.zeros(q, neighbors, dtype=torch.float64)
        valid = torch.zeros(q, neighbors, dtype=torch.bool)
        for t in range(tx):
            for s in range(streams):
                row = coords[t, s]
                sy = row // n_eff
                sc = physical[row % n_eff]
                active = pilots[t, s].abs() > 0
                offset = (t * streams + s) * p
                for k in torch.nonzero(active, as_tuple=True)[0].tolist():
                    distance = (sc - sc[k]).abs()
                    if self.cross_epoch:
                        eligible = torch.nonzero(active & (distance <= max_span), as_tuple=True)[0]
                    else:
                        eligible = torch.nonzero(active & (sy == sy[k]) & (distance <= max_span), as_tuple=True)[0]
                    order = torch.argsort(distance[eligible], stable=True)
                    sel = eligible[order[:neighbors]]
                    n = sel.numel()
                    idx[offset + k, :n] = offset + sel
                    dx[offset + k, :n] = (sc[sel] - sc[k]).to(torch.float64) / max_span
                    valid[offset + k, :n] = True
        active_idx = torch.nonzero(pilots.abs().reshape(q) > 0, as_tuple=True)[0]
        self.register_buffer("_active_idx", active_idx.to(self.device), persistent=False)
        self.register_buffer("_neighbor_index", idx[active_idx].to(self.device), persistent=False)
        self.register_buffer("_neighbor_dx", dx[active_idx].to(self.device), persistent=False)
        self.register_buffer("_neighbor_valid", valid[active_idx].to(self.device), persistent=False)
        self.register_buffer("_neighbor_dx2", dx[active_idx].square().to(self.device), persistent=False)

    def estimate_at_pilot_locations(self, y_pilots, no):
        h_ls, var_ls = LSChannelEstimator.estimate_at_pilot_locations(self, y_pilots, no)
        var_ls = torch.broadcast_to(var_ls, h_ls.shape)
        shape = h_ls.shape
        z_full = h_ls.flatten(-3)
        v_full = var_ls.flatten(-3)
        local = z_full[..., self._neighbor_index]
        nv = v_full[..., self._neighbor_index]
        z = z_full.index_select(-1, self._active_idx)
        v = v_full.index_select(-1, self._active_idx)
        dx = self._neighbor_dx.to(dtype=v.dtype)
        dx2 = self._neighbor_dx2.to(dtype=v.dtype)
        valid = self._neighbor_valid
        tiny = torch.finfo(v.dtype).tiny
        var_floor = torch.maximum(nv, torch.finfo(v.dtype).eps * torch.amax(nv, dim=-1, keepdim=True)).clamp_min(tiny)
        ref = torch.where(valid, var_floor, torch.full_like(var_floor, float("inf"))).amin(-1, keepdim=True)
        ref = torch.where(torch.isfinite(ref), ref, torch.ones_like(ref))
        base = torch.where(valid, (ref / var_floor).clamp(max=1.0), 0.0)
        base = base * torch.exp(-2.0 * dx2)
        weights = base

        def fit(w):
            s0 = w.sum(-1)
            s1 = (w * dx).sum(-1)
            s2 = (w * dx2).sum(-1)
            det = s0 * s2 - s1.square()
            good = det > (1e-6 * s0 * s2).clamp_min(tiny)
            safe = torch.where(good, det, torch.ones_like(det))
            a = w * (s2[..., None] - s1[..., None] * dx) / safe[..., None]
            b = w * (s0[..., None] * dx - s1[..., None]) / safe[..., None]
            intercept = (a * local).sum(-1)
            slope = (b * local).sum(-1)
            return intercept, slope, a, good

        inv_std = var_floor.rsqrt()
        # Constant Krasnoselskii relaxation, inspired by S. A. Shukri (2016), Sec. 5.1, Eq. (5.1.2); hypotheses of a convergence theorem are not established here.
        km_alpha = self.km_alpha
        for _ in range(self.irls_steps):
            intercept, slope, _, _ = fit(weights)
            residual = (local - intercept[..., None] - slope[..., None] * dx).abs()
            standardized = residual * inv_std
            new_weights = base * (self.huber_cutoff / standardized.clamp_min(1e-8)).clamp(max=1.0)
            weights = (1.0 - km_alpha) * weights + km_alpha * new_weights
        intercept, slope, a, good = fit(weights)
        residual2 = (local - intercept[..., None] - slope[..., None] * dx).abs().square()
        count = valid.sum(-1)
        norm_res = torch.where(valid, residual2 / var_floor, 0.0)
        mismatch = norm_res.sum(-1) / (count - 2).clamp_min(1)
        noise_proxy = (a.square() * nv).sum(-1)
        excess = torch.where(valid, residual2 - nv, 0.0).sum(-1)
        excess = (excess / (count - 2).clamp_min(1)).clamp_min(0.0)
        proxy = noise_proxy + excess
        use = ((count >= 3) & good & (v > 0)
               & (mismatch <= self.mismatch_limit)
               & torch.isfinite(intercept) & torch.isfinite(proxy) & (proxy < v))
        h = torch.where(use, intercept, z)
        err = torch.where(use, proxy, v)
        idx = self._active_idx.expand_as(h)
        return (torch.zeros_like(z_full).scatter(-1, idx, h).reshape(shape),
                torch.zeros_like(v_full).scatter(-1, idx, err).reshape(shape))


# Sionna full-grid integration only; all preceding numerical blocks are frozen.
from typing import Optional
from sionna.phy import Precision
from sionna.phy.ofdm import BaseChannelEstimator, ResourceGrid
from sionna.phy.ofdm.channel_estimation import _PilotGroupMixin


class _SDDEFullGrid(BaseChannelEstimator, _PilotGroupMixin):
    """Joint fractional delay-Doppler pursuit with planar spatial shrinkage."""
    def __init__(self, resource_grid: ResourceGrid, *, paths: int = 20, oversample: int = 8, margin: int = 12,
                 stop_scale: float = 3., residual_scale: float = 3., ridge: float = 1e-6,
                 refine_steps: int = 3, doppler_limit: float = .006, spatial_scale: float = .125,
                 residual_time_shrink: float = 1.5, pool_residual_power: bool = True,
                 adaptive_stop: bool = True, riemannian_residual: bool = True, karcher_steps: int = 3,
                 snr_pivot: float = 15.0, var_floor: float = 0.35, num_rows: int = 4, num_cols: int = 4,
                 gate_limit: float = 2.0, err_var_scale: Optional[float] = None, huber_alpha: float = 0.75,
                 precision: Optional[Precision] = None, device: Optional[str] = None) -> None:
        super().__init__(resource_grid, precision=precision, device=device)
        if not math.isfinite(gate_limit) or gate_limit < 1:
            raise ValueError('invalid gate settings')
        if err_var_scale is not None and (not math.isfinite(err_var_scale) or err_var_scale <= 0):
            raise ValueError('invalid variance settings')
        self._gate_limit = float(gate_limit)
        # When err_var_scale is None, DelayDopplerCore uses adaptive spatial-shrinkage variance scaling.
        adaptive_var = err_var_scale is None
        self._err_var_scale = 1.0 if adaptive_var else float(err_var_scale)
        self._fft_size = int(resource_grid.fft_size)
        self._num_symbols = int(resource_grid.num_ofdm_symbols)
        pilots = self._pilot_pattern.pilots.detach().cpu()
        self._num_tx, self._num_streams, self._num_pilots = pilots.shape
        self._num_groups = self._num_tx * self._num_streams
        eff = torch.as_tensor(resource_grid.effective_subcarrier_ind, dtype=torch.long).cpu()

        # Shared Sionna pilot grouping: one group per (tx, stream), sorted
        # by (symbol, effective-subcarrier); physical subcarriers are mapped
        # through the resource grid. Preserve the original two-epoch order.
        self._init_pilot_groups(
            self._pilot_pattern, group_over=("symbol", "subcarrier"),
            active_only=True, persistent=False,
        )
        if self._pilot_group_num_groups != self._num_groups or self._pilot_group_len % 2:
            raise ValueError('two equal pilot epochs required for every stream')
        self._pilots_per_epoch = self._pilot_group_len // 2
        coords = self._pilot_group_coords.detach().cpu()
        ix = self._pilot_group_vector_indices.detach().cpu()
        t = coords[..., 2]
        f = eff[coords[..., 3]]
        ids = (t * self._fft_size + f).flatten()
        if ids.unique().numel() != ids.numel():
            raise ValueError('orthogonal pilots required')
        t = t.reshape(self._num_groups, 2, self._pilots_per_epoch)
        f = f.reshape(self._num_groups, 2, self._pilots_per_epoch)
        times = t[0, :, 0]
        if times[0] >= times[1] or not (t == times[None, :, None]).all() or not (f[:, 0] == f[:, 1]).all():
            raise ValueError('same uniform comb at two common epochs required')
        pp = pilots.reshape(self._num_groups, self._num_pilots).gather(1, ix).abs().square()
        if not torch.allclose(pp, pp[:, :1].expand_as(pp), rtol=1e-5, atol=1e-7):
            raise ValueError('constant pilot energy per stream required')
        self._core = DelayDopplerCore(
            self._fft_size, f[:, 0], int(resource_grid.cyclic_prefix_length),
            (torch.arange(self._num_symbols, dtype=torch.float64) - times.to(torch.float64).mean()) / float(times[1] - times[0]),
            paths=paths, oversample=oversample, margin=margin, stop_scale=stop_scale, residual_scale=residual_scale,
            ridge=ridge, refine_steps=refine_steps, doppler_limit=doppler_limit, spatial_scale=spatial_scale,
            residual_time_shrink=residual_time_shrink, pool_residual_power=pool_residual_power,
            adaptive_stop=adaptive_stop, adaptive_var=adaptive_var,
            riemannian_residual=riemannian_residual, karcher_steps=karcher_steps,
            snr_pivot=snr_pivot, var_floor=var_floor,
            num_rows=num_rows, num_cols=num_cols, dtype=self.dtype, device=self.device,
        )
        # Pool across the two pilot epochs in low-Doppler fallback regimes.
        low_doppler = float(doppler_limit) <= 0.02
        self._compact = _CompactEstimator(
            resource_grid,
            neighbors=12 if low_doppler else 7,
            cross_epoch=low_doppler,
            km_alpha=huber_alpha,
            precision=self.precision,
            device=self.device,
        )
        for name, value in (('_bins', f), ('_eff', eff), ('_epochs', times)):
            self.register_buffer(name, value.to(self.device), persistent=False)

    def call(self, y: torch.Tensor, no: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        yp = self._extract_pilots(y)
        ls, var = LSChannelEstimator.estimate_at_pilot_locations(self, yp, no)
        B, R, A = ls.shape[:3]
        # Same Sionna LS arithmetic and grouped [B,R,G,2,A,M] tensor
        # layout as the frozen author adapter, using the shared grouping helper.
        var = torch.broadcast_to(var, ls.shape)
        raw = self._gather_pilot_groups(ls).reshape(B, R, A, self._num_groups, 2, self._pilots_per_epoch).permute(0, 1, 3, 4, 2, 5)
        nv = self._gather_pilot_groups(var).reshape(B, R, A, self._num_groups, 2, self._pilots_per_epoch).permute(0, 1, 3, 4, 2, 5)
        h, e = self._core(raw, nv)

        bins = self._bins[None, None, :, :, None, :].expand(B, R, self._num_groups, 2, A, self._pilots_per_epoch)
        noise_floor = torch.maximum(nv.mean(dim=(3, 4, 5)), 1e-7 * raw.abs().square().mean(dim=(3, 4, 5))).clamp_min(torch.finfo(nv.dtype).tiny)
        ratio = (h.index_select(3, self._epochs).gather(-1, bins) - raw).abs().square().mean(dim=(3, 4, 5)) / noise_floor
        t = ((ratio - self._gate_limit) / self._gate_limit).clamp(0, 1)
        weight = 1 - t.square() * (3 - 2 * t)
        weight = torch.where(torch.isfinite(ratio), weight, 0.)

        h = h.index_select(-1, self._eff).permute(0, 1, 4, 2, 3, 5).reshape(B, R, A, self._num_tx, self._num_streams, self._num_symbols, -1)
        e = e.index_select(-1, self._eff).permute(0, 1, 4, 2, 3, 5).reshape_as(h.real)
        weight = weight.reshape(B, R, 1, self._num_tx, self._num_streams, 1, 1)
        valid = torch.isfinite(h) & torch.isfinite(e) & (e >= 0)
        if ((weight < 1).any() | (~valid).any()):
            hc, vc = self._compact(y, no)
            weight = torch.where(valid, weight, 0.)
            h = torch.where(valid, h, hc)
            e = torch.where(valid, e, vc)
            out = hc + weight * (h - hc)
            ev = ((1 - weight) * vc.clamp_min(0).sqrt() + weight * (e.clamp_min(0) * self._err_var_scale).sqrt()).square()
            ev = torch.where(weight == 0, vc, ev)
            return torch.where(weight == 0, hc, torch.where(weight == 1, h, out)), ev

        return h, e.clamp_min(0) * self._err_var_scale

class SDDEChannelEstimator(_SDDEFullGrid):
    r"""Channel estimator that fits off-grid delay-Doppler paths shared by all receive antennas.

    This estimator implements the method proposed in:

    .. container:: bibliography-box

        .. bibliography::
            :filter: key == "shokri2026sdde"
            :list: bullet

    .. rubric:: TL;DR

    The estimator models the channel of every transmit stream as a small
    number of paths. Each path has a delay and a Doppler shift, which are
    common to all receive antennas, and one complex coefficient per receive
    antenna. Delays and Doppler shifts are not restricted to a grid. The
    estimator requires no training and no stored assets. It is the variant
    that the paper calls SDDE-GC.

    The estimator processes the LS estimates at the pilots of the two
    pilot-carrying OFDM symbols in the following steps:

    1. Paths are found one after another. The residual of each pilot symbol
       is transformed to the delay domain by a zero-padded IFFT, the two pilot
       symbols are combined for five Doppler hypotheses, and the power is
       averaged over the receive antennas. The delay of the strongest peak is
       refined by parabolic interpolation, and the Doppler shift is computed
       from the phase difference between the two pilot symbols. A path is kept
       only if its peak exceeds a multiple of the noise floor.
    2. The path coefficients are computed by ridge-regularized least squares.
       The delays and Doppler shifts of all paths are then refined jointly by
       damped Gauss-Newton steps. A step is accepted only if it reduces the
       energy of the fit residual; otherwise half the step is tried.
    3. For every path, the part of the coefficient vector that a planar-wave
       steering vector of the receive array does not explain is shrunk.
    4. The paths are evaluated on all subcarriers and all OFDM symbols.
    5. The part of the LS estimates that the paths do not explain is
       transformed to integer delay taps. Each tap is scaled by
       :math:`\max(0, 1 - c\,\sigma^2/P)`, where :math:`P` is the tap power,
       :math:`\sigma^2` its noise variance, and :math:`c` is
       ``residual_scale``. The result is transformed back to all subcarriers,
       filtered across the receive antennas, interpolated between the two
       pilot symbols, and added to the result of step 4.
    6. If the estimate deviates from the LS estimates at the pilots by more
       than ``gate_limit`` times the noise variance, the estimate of this
       stream is blended with a fallback estimate. The fallback is a robust
       local linear regression over neighboring pilots, followed by linear
       interpolation.

    On CUDA devices, step 1 is recorded as a CUDA graph in the first call and
    replayed in later calls. This requires disabled gradients and the same
    input shape in all calls of one instance.

    .. rubric:: Supported System Geometry

    - Exactly two OFDM symbols carry pilots, and they are the same for all
      transmit streams.
    - Every transmit stream uses the same uniformly spaced subcarrier comb in
      both pilot symbols. The comb spacing times the number of pilots per
      pilot symbol equals the FFT size.
    - Pilots of different transmit streams occupy different resource elements.
    - All pilots of one transmit stream have the same energy.
    - ``paths`` is smaller than the number of pilots per pilot symbol.
    - The number of receive antennas equals ``num_rows * num_cols``.

    .. rubric:: Error Variance

    The returned error variance is the noise variance propagated through the
    linear fit for the estimated delays and Doppler shifts. It does not
    fully characterize path-model error; a nonnegative pilot residual excess
    is added as a mismatch proxy.

    :param resource_grid: Resource grid defining the OFDM dimensions and pilot
        pattern.
    :param paths: Maximum number of paths per transmit stream, between 1
        and 24.
    :param oversample: Zero-padding factor of the IFFT that forms the delay
        search grid. One of 4, 8, or 16.
    :param margin: Number of samples by which the delay window extends below
        zero and above the cyclic-prefix length. The window applies to the
        path search and to the delay taps of step 5.
    :param stop_scale: A path is kept only if its peak power exceeds
        ``stop_scale`` times the noise floor. See ``adaptive_stop``.
    :param residual_scale: Scale :math:`c` of the noise variance in the gain
        of the delay taps of step 5.
    :param ridge: Positive ridge regularization of the least-squares fit of
        the path coefficients, relative to the number of pilots of one
        transmit stream.
    :param refine_steps: Number of Gauss-Newton steps, between 0 and 4.
    :param doppler_limit: Largest magnitude of the Doppler shift of a path, in
        cycles per interval between the two pilot symbols. At most 0.15.
    :param spatial_scale: Scale of the noise variance in the shrinkage of
        step 3. If zero, step 3 and the filter across the receive antennas of
        step 5 are skipped.
    :param residual_time_shrink: Scale of the noise variance in the decision
        between interpolation and averaging in step 5. The residual part is
        averaged over the two pilot symbols if their difference does not
        exceed ``residual_time_shrink`` times the noise variance, and is
        interpolated linearly otherwise, with a continuous transition.
    :param pool_residual_power: If `True`, the tap power of step 5 is averaged
        over the two pilot symbols.
    :param adaptive_stop: If `True`, ``stop_scale`` is multiplied by a factor
        that grows linearly from 1 at ``doppler_limit`` 0.005 to 1.1 at
        ``doppler_limit`` 0.1.
    :param riemannian_residual: If `True`, the filter across the receive
        antennas of step 5 is applied. It is a Wiener filter computed from the
        Karcher mean of the spatial covariance matrices of up to eight blocks
        of pilots.
    :param karcher_steps: Number of iterations for the Karcher mean, between 1
        and 10.
    :param snr_pivot: The filter across the receive antennas is a weighted sum
        of the Wiener filter, with weight :math:`1/(1+\mathrm{SNR}/s)`, and
        the identity, with the remaining weight, where :math:`s` is
        ``snr_pivot``.
    :param var_floor: Lower bound, between 0 and 1, of the factors by which
        the shrinkage of steps 3 and 5 reduces the error variance.
    :param num_rows: Number of rows of the planar receive array.
    :param num_cols: Number of columns of the planar receive array. The
        antenna index is ``row * num_cols + column``.
    :param gate_limit: Threshold of step 6, at least 1. The fallback estimate
        is used alone from twice this value.
    :param err_var_scale: If `None`, the error variance of the paths is
        multiplied by the factor by which the shrinkage of step 3 reduces it.
        If a positive number, this factor is not applied and the complete
        error variance is multiplied by this number.
    :param v5_adaptive_stop: Enable experimental stop schedule, relative to
        stop_scale (use 4.0 for the proposed endpoints).
    :param v5_adaptive_ridge: Enable experimental ridge schedule from ridge
        to 0.05 * ridge (use 0.002 for the proposed endpoints).
    :param huber_alpha: Relaxation factor, larger than 0 and at most 1, of the
        iterative reweighting in the fallback estimator.
    :param precision: Precision used for internal calculations and outputs. If
        `None`, :attr:`~sionna.phy.config.Config.precision` is used.
    :param device: Device used for tensor operations. If `None`,
        :attr:`~sionna.phy.config.Config.device` is used.

    :input y: [batch_size, num_rx, num_rx_ant, num_ofdm_symbols, fft_size], `torch.complex`.
        Observed resource grid.
    :input no: [batch_size, num_rx, num_rx_ant] or only the first n>=0 dims, `torch.float`.
        Variance of the AWGN.

    :output h_hat: [batch_size, num_rx, num_rx_ant, num_tx, num_streams_per_tx, num_ofdm_symbols, num_effective_subcarriers], `torch.complex`.
        Channel estimates across the entire resource grid for all
        transmitters and streams.
    :output err_var: Same shape as ``h_hat``, `torch.float`.
        Channel estimation error variance across the entire resource grid
        for all transmitters and streams.
    """
    def __init__(self, resource_grid: ResourceGrid, *, paths: int = 20, oversample: int = 8, margin: int = 12,
                 stop_scale: float = 4.0, residual_scale: float = 3.6, ridge: float = 2e-3, refine_steps: int = 2,
                 doppler_limit: float = .006, spatial_scale: float = .30, residual_time_shrink: float = 3.0,
                 pool_residual_power: bool = True, adaptive_stop: bool = True,
                 riemannian_residual: bool = True, karcher_steps: int = 3, snr_pivot: float = 15.0,
                 var_floor: float = .35, num_rows: int = 4, num_cols: int = 4, gate_limit: float = 2.0,
                 err_var_scale: Optional[float] = None, huber_alpha: float = .75, precision: Optional[Precision] = None, device: Optional[str] = None,
                 snr_adaptive: bool = True, snr_transition_db: float = 3.0, snr_temperature_db: float = 2.0,
                 v5_adaptive_stop: bool = True, v5_adaptive_ridge: bool = True,
                 ridge_transition_db: float = 24.0, ridge_temperature_db: float = 2.0,
                 collect_diagnostics: bool = False) -> None:
        super().__init__(
            resource_grid, paths=paths, oversample=oversample, margin=margin,
            stop_scale=stop_scale, residual_scale=residual_scale, ridge=ridge,
            refine_steps=refine_steps, doppler_limit=doppler_limit,
            spatial_scale=spatial_scale, residual_time_shrink=residual_time_shrink,
            pool_residual_power=pool_residual_power, adaptive_stop=adaptive_stop,
            riemannian_residual=riemannian_residual, karcher_steps=karcher_steps,
            snr_pivot=snr_pivot, var_floor=var_floor, num_rows=num_rows,
            num_cols=num_cols, gate_limit=gate_limit, err_var_scale=err_var_scale,
            huber_alpha=huber_alpha, precision=precision,
            device=device,
        )
        if not math.isfinite(snr_transition_db) or not math.isfinite(snr_temperature_db) or snr_temperature_db <= 0:
            raise ValueError('invalid SNR adaptation settings')
        if not math.isfinite(ridge_transition_db) or not math.isfinite(ridge_temperature_db) or ridge_temperature_db <= 0:
            raise ValueError('invalid ridge adaptation settings')
        self._core.ridge_transition_db = float(ridge_transition_db)
        self._core.ridge_temperature_db = float(ridge_temperature_db)
        self._core.collect_diagnostics = bool(collect_diagnostics)
        self._core.v5_adaptive_stop = bool(v5_adaptive_stop)
        self._core.v5_adaptive_ridge = bool(v5_adaptive_ridge)
        self._core.snr_adaptive = bool(snr_adaptive)
        self._core.snr_transition_db = float(snr_transition_db)
        self._core.snr_temperature_db = float(snr_temperature_db)
        self._core.graph_pursuit = str(self.device).startswith("cuda")
        self._core.conditional_half_step = True


class SASDDEV6CChannelEstimator(SDDEChannelEstimator):
    """V6-C estimator with the benchmarked adaptive stop and ridge defaults."""
    pass

# Compatibility with the V6 benchmark runner.
SASDDEV6ChannelEstimator = SASDDEV6CChannelEstimator


class SASDDEV7ChannelEstimator(SASDDEV6CChannelEstimator):
    """Experimental path-specific final ridge refit; disabled for V6-C control."""
    def __init__(self, resource_grid, *, path_adaptive_ridge=False, path_snr_pivot=10.0, **kwargs):
        if not math.isfinite(path_snr_pivot) or path_snr_pivot <= 0:
            raise ValueError("path_snr_pivot must be finite and positive")
        super().__init__(resource_grid, **kwargs)
        self._core.path_adaptive_ridge = bool(path_adaptive_ridge)
        self._core.path_snr_pivot = float(path_snr_pivot)


class SASDDEV7BChannelEstimator(SASDDEV7ChannelEstimator):
    """Projection-normalized acceptance, independently switchable from V7-A."""
    def __init__(self, resource_grid, *, projection_pursuit=False, **kwargs):
        super().__init__(resource_grid, **kwargs)
        self._core.projection_pursuit = bool(projection_pursuit)


class SASDDEV8ChannelEstimator(SASDDEV7BChannelEstimator):
    """Complementary pilot-SNR adaptation; disabled by default for controls."""
    def __init__(self, resource_grid, *, complementary_adaptation=False,
                 v8_transition_db=7.3, v8_temperature_db=2.0, **kwargs):
        if not math.isfinite(v8_transition_db) or not math.isfinite(v8_temperature_db) or v8_temperature_db <= 0:
            raise ValueError("invalid V8 transition settings")
        if complementary_adaptation:
            kwargs["projection_pursuit"] = True
            kwargs["path_adaptive_ridge"] = True
        super().__init__(resource_grid, **kwargs)
        self._core.complementary_adaptation = bool(complementary_adaptation)
        self._core.v8_transition_db = float(v8_transition_db)
        self._core.v8_temperature_db = float(v8_temperature_db)


class SASDDEV8CChannelEstimator(SASDDEV8ChannelEstimator):
    """Standalone V8-C with the full-benchmark configuration as defaults."""
    def __init__(self, resource_grid, *, complementary_adaptation=True,
                 v8_transition_db=10.0, v8_temperature_db=2.0, **kwargs):
        super().__init__(resource_grid, complementary_adaptation=complementary_adaptation,
                         v8_transition_db=v8_transition_db,
                         v8_temperature_db=v8_temperature_db, **kwargs)


class SASDDEV11ChannelEstimator(SASDDEV8CChannelEstimator):
    """SANAD V11: Noise-Adaptive Path Coefficient Shrinkage."""

    def __init__(
        self,
        resource_grid,
        *,
        napcs_beta=0.5,
        **kwargs
    ):
        if (
            not math.isfinite(napcs_beta)
            or not 0.0 <= napcs_beta <= 1.0
        ):
            raise ValueError("Invalid NAPCS beta")

        super().__init__(resource_grid, **kwargs)

        self._core.napcs_beta = float(napcs_beta)


class SASDDEV12ChannelEstimator(SASDDEV11ChannelEstimator):
    """SANAD V12: Joint Noise-Adaptive Refinement
    and Coefficient Shrinkage (JNAR-CS).
    """

    def __init__(
        self,
        resource_grid,
        *,
        jnar_debias=True,
        napcs_beta=0.25,
        **kwargs
    ):
        super().__init__(
            resource_grid,
            napcs_beta=napcs_beta,
            **kwargs
        )

        self._core.jnar_debias = bool(jnar_debias)


class SASDDEV12AChannelEstimator(SASDDEV12ChannelEstimator):
    """SANAD V12-A standalone estimator.

    Joint Noise-Adaptive Refinement and
    Coefficient Shrinkage (JNAR-CS).

    Selected configuration:
        jnar_debias = True
        napcs_beta = 0.125
        refine_steps = 3
    """

    def __init__(self, resource_grid, **kwargs):

        kwargs.setdefault("jnar_debias", True)
        kwargs.setdefault("napcs_beta", 0.125)
        kwargs.setdefault("refine_steps", 3)

        super().__init__(resource_grid, **kwargs)


class SASDDEV15NCRRChannelEstimator(
    SASDDEV12AChannelEstimator
):
    """SANAD V15: Noise-Calibrated Residual Recovery."""

    def __init__(
        self,
        resource_grid,
        *,
        ncrr_eta=0.0,
        **kwargs
    ):

        if (
            not math.isfinite(ncrr_eta)
            or not 0.0 <= ncrr_eta <= 1.0
        ):
            raise ValueError("Invalid NCRR eta")

        super().__init__(resource_grid, **kwargs)

        self._core.ncrr_eta = float(ncrr_eta)



class SASDDEV15BChannelEstimator(
    SASDDEV15NCRRChannelEstimator
):
    """Frozen SANAD V15-B: NCRR eta = 0.25."""

    def __init__(self, resource_grid, **kwargs):

        if "ncrr_eta" in kwargs:
            raise ValueError(
                "V15-B recovery weight is frozen"
            )

        super().__init__(
            resource_grid,
            ncrr_eta=0.25,
            **kwargs
        )



class SASDDEV18CARRChannelEstimator(
    SASDDEV15BChannelEstimator
):
    """SANAD V18: Coherence-Aware Ridge."""

    def __init__(
        self,
        resource_grid,
        *,
        carr_kappa=0.0,
        **kwargs
    ):

        if (
            not math.isfinite(carr_kappa)
            or carr_kappa < 0.0
        ):
            raise ValueError("Invalid CARR kappa")

        super().__init__(
            resource_grid,
            **kwargs
        )

        self._core.carr_kappa = float(
            carr_kappa
        )



class SASDDEV19ACARRChannelEstimator(
    SASDDEV18CARRChannelEstimator
):
    """SANAD V19: Adaptive CARR."""

    def __init__(
        self,
        resource_grid,
        *,
        acarr_kappa_low=0.0,
        acarr_kappa_high=0.0,
        acarr_transition_db=20.0,
        acarr_temperature_db=3.0,
        **kwargs
    ):

        values = (
            acarr_kappa_low,
            acarr_kappa_high,
            acarr_transition_db,
            acarr_temperature_db
        )

        if not all(math.isfinite(v) for v in values):
            raise ValueError("Non-finite ACARR parameter")

        if not (
            0.0 <= acarr_kappa_high
            <= acarr_kappa_low
        ):
            raise ValueError("Invalid ACARR strengths")

        if acarr_temperature_db <= 0:
            raise ValueError("Invalid temperature")

        super().__init__(
            resource_grid,
            carr_kappa=acarr_kappa_low,
            **kwargs
        )

        self._core.acarr_kappa_low = float(
            acarr_kappa_low
        )

        self._core.acarr_kappa_high = float(
            acarr_kappa_high
        )

        self._core.acarr_transition_db = float(
            acarr_transition_db
        )

        self._core.acarr_temperature_db = float(
            acarr_temperature_db
        )



class SASDDEV19DChannelEstimator(
    SASDDEV19ACARRChannelEstimator
):
    """Frozen SANAD V19-D estimator."""

    def __init__(self, resource_grid, **kwargs):

        frozen_parameters = {
            "acarr_kappa_low",
            "acarr_kappa_high",
            "acarr_transition_db",
            "acarr_temperature_db",
            "carr_kappa",
            "ncrr_eta"
        }

        if frozen_parameters.intersection(kwargs):
            raise ValueError(
                "V19-D innovation parameters are frozen"
            )

        super().__init__(
            resource_grid,
            acarr_kappa_low=4.0,
            acarr_kappa_high=0.5,
            acarr_transition_db=20.0,
            acarr_temperature_db=3.0,
            **kwargs
        )



class SASDDEV24CACRChannelEstimator(SASDDEV19DChannelEstimator):
    def __init__(self, resource_grid, *, nacr_strength=0., nacr_high=0., cacr_eta=0., **kwargs):
        if not all(math.isfinite(v) and v >= 0 for v in (nacr_strength, nacr_high)):
            raise ValueError("Invalid NACR strength")
        if not 0 <= cacr_eta <= 1: raise ValueError("Invalid covariance blend")
        super().__init__(resource_grid, **kwargs)
        self._core.nacr_strength = nacr_strength
        self._core.nacr_high = nacr_high
        self._core.cacr_eta = cacr_eta


class SASDDEV251DNASSRChannelEstimator(SASDDEV24CACRChannelEstimator):
    def __init__(self, resource_grid, *, nassr_relax=0., nassr_beta=0., **kwargs):
        if not 0 <= nassr_relax < 1: raise ValueError("Invalid support relaxation")
        if not 0 <= nassr_beta < 1: raise ValueError("Invalid reliability penalty")
        super().__init__(resource_grid, **kwargs)
        self._core.nassr_beta = nassr_beta
        self._core.nassr_relax = nassr_relax


# ==========================================================
# SSDE v0.1 — Frozen Public Estimator
# Author: Majdi Ahmad Shokri
# Development reference: V25.2-E
# ==========================================================

class SSDEChannelEstimator(
    SASDDEV251DNASSRChannelEstimator
):
    """Training-free delay-Doppler channel estimator.

    SSDE version 0.1 uses frozen noise-adaptive covariance,
    support relaxation and path reliability regularization.

    The estimator implements the Sionna channel estimation
    interface and does not require offline training.
    """

    def __init__(self, resource_grid, **kwargs):

        frozen = {
            "nacr_strength": 0.10,
            "nacr_high": 0.20,
            "cacr_eta": 0.125,
            "nassr_relax": 0.10,
            "nassr_beta": 0.75,
        }

        conflicts = set(frozen).intersection(kwargs)

        if conflicts:
            raise ValueError(
                "SSDE v0.1 parameters are frozen: "
                + ", ".join(sorted(conflicts))
            )

        super().__init__(
            resource_grid,
            **frozen,
            **kwargs
        )


__version__ = "0.1"
__all__ = ["SSDEChannelEstimator"]


# ==========================================================
# Sionna Bench integration adapter (not part of frozen source).
# The first 73,397 bytes above are the exact archived V0.1
# implementation (see README.md for its SHA-256).
# ==========================================================
from inspect import signature as _signature


class SANADSDDEV01ChannelEstimator(SSDEChannelEstimator):
    """Typed, fixed-configuration adapter for the published SANAD SDDE V0.1.

    The original estimator owns all inference and algorithmic settings.
    The keyword arguments expose the effective publication values for the
    shared result store and allow those recorded values to be replayed.
    Different algorithmic values are rejected; there is no tuning path.
    Only the standard Sionna precision and device are forwarded.

    :param resource_grid: Sionna resource grid with two common orthogonal
        equal-energy uniform-comb pilot epochs and a configured 4x4 BS array.
    :param precision: Sionna numerical precision; defaults to global settings.
    :param device: Sionna device; defaults to global settings.

    :input y: [batch, rx, rx_ant, ofdm_symbol, fft_bin], complex tensor.
    :input no: AWGN variance broadcastable to the Sionna pilot estimator.
    :output h_hat: [batch, rx, rx_ant, tx, stream, ofdm_symbol, effective_bin],
        complex tensor.
    :output err_var: Same shape as h_hat, real nonnegative variance proxy.
    """

    def __init__(
        self,
        resource_grid: ResourceGrid,
        *,
        paths: int = 20,
        oversample: int = 8,
        margin: int = 12,
        stop_scale: float = 4.0,
        residual_scale: float = 3.6,
        ridge: float = 0.002,
        refine_steps: int = 3,
        doppler_limit: float = 0.006,
        spatial_scale: float = 0.3,
        residual_time_shrink: float = 3.0,
        pool_residual_power: bool = True,
        adaptive_stop: bool = True,
        riemannian_residual: bool = True,
        karcher_steps: int = 3,
        snr_pivot: float = 15.0,
        var_floor: float = 0.35,
        num_rows: int = 4,
        num_cols: int = 4,
        gate_limit: float = 2.0,
        err_var_scale: Optional[float] = None,
        huber_alpha: float = 0.75,
        snr_adaptive: bool = True,
        snr_transition_db: float = 3.0,
        snr_temperature_db: float = 2.0,
        v5_adaptive_stop: bool = True,
        v5_adaptive_ridge: bool = True,
        ridge_transition_db: float = 24.0,
        ridge_temperature_db: float = 2.0,
        collect_diagnostics: bool = False,
        path_adaptive_ridge: bool = True,
        path_snr_pivot: float = 10.0,
        projection_pursuit: bool = True,
        complementary_adaptation: bool = True,
        v8_transition_db: float = 10.0,
        v8_temperature_db: float = 2.0,
        napcs_beta: float = 0.125,
        jnar_debias: bool = True,
        ncrr_eta: float = 0.25,
        carr_kappa: float = 4.0,
        acarr_kappa_low: float = 4.0,
        acarr_kappa_high: float = 0.5,
        acarr_transition_db: float = 20.0,
        acarr_temperature_db: float = 3.0,
        nacr_strength: float = 0.1,
        nacr_high: float = 0.2,
        cacr_eta: float = 0.125,
        nassr_relax: float = 0.1,
        nassr_beta: float = 0.75,
        precision: Optional[Precision] = None,
        device: Optional[str] = None,
    ) -> None:
        # Reconstructible metadata is not a second configuration path.
        # The preserved original constructor selects all numerical values.
        supplied = locals()
        changed = [
            name for name, expected in _SDDE_V01_FIXED_ARGUMENTS.items()
            if supplied[name] != expected
        ]
        if changed:
            raise ValueError(
                "SANAD SDDE V0.1 settings are frozen: " + ", ".join(changed)
            )
        super().__init__(resource_grid, precision=precision, device=device)


_SDDE_V01_FIXED_ARGUMENTS = {
    name: parameter.default
    for name, parameter in _signature(SANADSDDEV01ChannelEstimator).parameters.items()
    if name not in ("resource_grid", "precision", "device")
}

__all__ = ["SANADSDDEV01ChannelEstimator"]
