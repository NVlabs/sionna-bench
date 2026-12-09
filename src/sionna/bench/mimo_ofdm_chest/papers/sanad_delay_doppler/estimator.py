# SPDX-FileCopyrightText: 2026 Majdi Shokri & Sami Shokri
# SPDX-License-Identifier: Apache-2.0
"""Joint delay-Doppler pursuit with geometry-only spatial shrinkage."""
import math
import torch
from torch import nn


class DelayDopplerCore(nn.Module):
    """Inputs [B,R,G,2,A,M], output [B,R,G,T,A,N].

    Each G is an independent TX/stream. Doppler is cycles per pilot epoch gap.
    Only full periodic uniform combs and common pilot epochs are supported.
    """
    def __init__(self,n,bins,cp,times,*,paths=16,oversample=8,margin=12,
                 stop_scale=2.,residual_scale=2.,ridge=1e-6,refine_steps=3,
                 doppler_limit=.15,spatial_scale=.5,residual_time_shrink=.5,
                 num_rows=4,num_cols=4,dtype=torch.float32,device='cpu'):
        super().__init__()
        if not (isinstance(paths,int) and 1<=paths<=24 and oversample in (4,8,16)
                and isinstance(margin,int) and margin>=0 and isinstance(refine_steps,int)
                and 0<=refine_steps<=4 and 0<doppler_limit<=.15 and stop_scale>0
                and residual_scale>=0 and ridge>0 and spatial_scale>=0
                and residual_time_shrink>=0 and num_rows>=1 and num_cols>=1
                and all(math.isfinite(x) for x in (stop_scale,residual_scale,ridge,doppler_limit,spatial_scale,residual_time_shrink))):
            raise ValueError('invalid estimator settings')
        bins=torch.as_tensor(bins,dtype=torch.long,device='cpu')
        if bins.ndim!=2 or bins.shape[-1]<4:raise ValueError('expected uniform pilot comb')
        self.n=int(n);self.m=int(bins.shape[-1]);self.paths=paths;self.os=oversample
        self.rows=int(num_rows);self.cols=int(num_cols);self.a=self.rows*self.cols
        self.stop=float(stop_scale);self.residual=float(residual_scale);self.ridge=float(ridge)
        self.refine_steps=refine_steps;self.nu_limit=float(doppler_limit)
        self.spatial=float(spatial_scale);self.temporal=float(residual_time_shrink)
        spacing=bins.diff(dim=-1)
        if not (spacing==spacing[0,0]).all() or spacing[0,0]<1 or self.m*int(spacing[0,0])!=self.n or paths>=self.m:
            raise ValueError('full periodic uniform comb with fewer paths than tones required')
        self.lo=-margin;self.hi=min(int(cp)+margin,self.m-margin-1)
        if self.hi<=0 or margin>=self.m//2:raise ValueError('ambiguous delay support')
        self.negative=margin*oversample
        q=torch.arange(self.m*oversample)
        search=(q<=self.hi*oversample)|(q>=(self.m-margin)*oversample)
        pilot=torch.arange(self.m,dtype=torch.float64)*int(spacing[0,0])
        target=torch.arange(self.n,dtype=torch.float64)[None,:]-bins[:,0,None]
        lags=torch.arange(self.lo,self.hi+1,dtype=torch.float64)
        F=torch.exp((-2j*math.pi/self.n)*pilot[:,None]*lags[None,:])
        # Integer-delay columns are orthogonal for a full uniform pilot comb.
        # No statistical covariance is stored: inverse depends only on geometry.
        J=F.mH/self.m
        Fb=torch.exp((-2j*math.pi/self.n)*target[:,:,None]*lags[None,None,:])
        time=torch.as_tensor(times,dtype=torch.float64,device='cpu')
        if time.ndim!=1:raise ValueError('time axis must be one-dimensional')
        epoch=torch.tensor([-.5,.5],dtype=torch.float64)
        nu=torch.linspace(-doppler_limit,doppler_limit,5,dtype=torch.float64)
        # Coherent combine convention: conjugate of temporal atom.
        mix=torch.exp(-2j*math.pi*nu[:,None]*epoch[None,:])/2
        cd=torch.complex128 if dtype==torch.float64 else torch.complex64
        def buf(name,x):self.register_buffer(name,x.to(device=device,dtype=cd if x.is_complex() else dtype if x.is_floating_point() else x.dtype),persistent=False)
        for name,x in [('search',search),('pilot',pilot),('target',target),('time',time),('epoch',epoch),('nu_grid',nu),('mix',mix),('J',J),('Fb',Fb),('eye',torch.eye(paths,dtype=torch.complex128)),('row',torch.arange(self.rows,dtype=torch.float64)),('col',torch.arange(self.cols,dtype=torch.float64))]:buf(name,x)

    def _atoms(self,tau,nu,mask):
        f=torch.exp((-2j*math.pi/self.n)*self.pilot[:,None]*tau[...,None,:])
        t=torch.exp(2j*math.pi*self.epoch[:,None]*nu[...,None,:])
        return (t[..., :,None,:]*f[...,None,:,:]).flatten(-3,-2)*mask[...,None,:]

    def _spatial(self,coef,noise):
        """Data-dependent phase-aligned separable UPA shrink; no learned basis.

        A single plane-wave component is preserved. Diffuse/nonseparable
        innovation is retained when its power exceeds propagated noise.
        """
        if self.spatial==0 or self.a==1:return coef
        c=coef.reshape(*coef.shape[:-1],self.rows,self.cols)
        tiny=torch.finfo(coef.real.dtype).tiny
        def phase(cross):
            return torch.angle(cross)
        dr=phase((c[...,1:,:]*c[...,:-1,:].conj()).sum((-2,-1))) if self.rows>1 else torch.zeros_like(c[...,0,0].real)
        dc=phase((c[...,:,1:]*c[...,:,:-1].conj()).sum((-2,-1))) if self.cols>1 else torch.zeros_like(dr)
        u=torch.exp(1j*(dr[...,None,None]*self.row[:,None]+dc[...,None,None]*self.col[None,:])).flatten(-2)/math.sqrt(self.a)
        p=u*(u.conj()*coef).sum(-1,keepdim=True)
        d=coef-p
        innovation=d.abs().square().mean(-1,keepdim=True)
        g=(1-self.spatial*noise.mean(-1,keepdim=True)*(1-1/self.a)/innovation.clamp_min(tiny)).clamp(0,1)
        return p+g*d

    def forward(self,z,v):
        B,R,G,K,A,M=z.shape
        if K!=2 or A!=self.a or M!=self.m:raise ValueError('unexpected pilot geometry')
        y=z.permute(0,1,2,3,5,4).reshape(B,R,G,2*M,A)
        # Canonical pilots have equal power across frequency and time, and
        # Sionna AWGN variance is constant across REs per receive antenna.
        nv=v.mean(dim=(3,5)); floor=nv.mean(-1)/(2*M)
        eps=torch.finfo(v.dtype).eps;tiny=torch.finfo(v.dtype).tiny
        res=y; Q=[]; delays=[]; dopplers=[]; alive=[]
        initial_peak=None
        for _ in range(self.paths):
            r=res.reshape(B,R,G,2,M,A)
            # Five coherent Doppler hypotheses, one batched oversampled delay IFFT.
            comb=torch.einsum('dk,...kma->...dma',self.mix,r)
            power=torch.fft.ifft(comb,n=M*self.os,dim=-2).abs().square().mean(-1)*self.os**2
            power=power.masked_fill(~self.search,-1.)
            flat=power.flatten(-2);ix=flat.argmax(-1);di=ix//(M*self.os);fi=ix%(M*self.os)
            pk=flat.gather(-1,ix[...,None]).squeeze(-1)
            spec=power.gather(-2,di[...,None,None].expand(*di.shape,1,M*self.os)).squeeze(-2)
            left=spec.gather(-1,((fi-1)%(M*self.os))[...,None]).squeeze(-1)
            right=spec.gather(-1,((fi+1)%(M*self.os))[...,None]).squeeze(-1)
            l=left.clamp_min(tiny).log();c=pk.clamp_min(tiny).log();rr=right.clamp_min(tiny).log();den=l-2*c+rr
            delta=torch.where((left>0)&(right>0)&(den<-eps),(.5*(l-rr)/den.clamp_max(-eps)).clamp(-.5,.5),0.)
            tau=(fi.to(v.dtype)+delta)/self.os
            tau=torch.where(fi>=M*self.os-self.negative,tau-M,tau).clamp(self.lo,self.hi)
            # Refine the two-epoch phase from the selected delay's matched
            # filter before orthogonalization. The coarse grid selects support.
            f=torch.exp((-2j*math.pi/self.n)*self.pilot*tau[...,None])
            epoch_coef=(f.conj()[...,None,:,None]*r).mean(-2)
            nu=(torch.angle((epoch_coef[...,1,:]*epoch_coef[...,0,:].conj()).sum(-1))/(2*math.pi)).clamp(-self.nu_limit,self.nu_limit)
            if initial_peak is None:initial_peak=pk.clamp_min(0)
            q=self._atoms(tau[...,None],nu[...,None],torch.ones_like(tau[...,None],dtype=torch.bool)).squeeze(-1)
            if Q:
                basis=torch.stack(Q,-1)
                q=q-(basis@(basis.mH@q.unsqueeze(-1))).squeeze(-1)
                q=q-(basis@(basis.mH@q.unsqueeze(-1))).squeeze(-1)
            norm=q.abs().square().sum(-1).sqrt()
            active=(pk>torch.maximum(self.stop*floor,1e-7*initial_peak))&(norm>math.sqrt(2*M)*1e-3)&torch.isfinite(pk)
            q=q/norm.clamp_min(eps)[...,None]*active[...,None]
            res=res-q[...,None]*(q.conj().unsqueeze(-2)@res)
            Q.append(q);delays.append(tau);dopplers.append(nu);alive.append(active)
        tau=torch.stack(delays,-1);nu=torch.stack(dopplers,-1);mask=torch.stack(alive,-1)
        D=self._atoms(tau,nu,mask)
        def fit(d):
            inv,info=torch.linalg.solve_ex(d.mH@d+self.ridge*2*M*self.eye,d.mH,check_errors=False)
            inv=torch.where((info==0)[...,None,None]&torch.isfinite(inv),inv,0.)
            c=inv@y
            return inv,c,y-d@c
        inv,coef,res=fit(D)
        # Joint variable-projection GN in real tau/nu; accept observed-residual descent only.
        pf=self.pilot.repeat(2); pt=self.epoch.repeat_interleave(M)
        eye2=torch.eye(2*self.paths,dtype=v.dtype,device=v.device)
        for _ in range(self.refine_steps):
            deriv=torch.cat(((-2j*math.pi/self.n)*pf[:,None]*D,2j*math.pi*pt[:,None]*D),-1)
            jac=deriv-D@(inv@deriv); c2=torch.cat((coef,coef),-2)
            H=((jac.mH@jac)*(c2.conj()@c2.transpose(-1,-2))).real
            rhs=(c2.conj()*(jac.mH@res)).sum(-1).real
            # Diagonal equilibration handles differing delay/Doppler units.
            scale=H.diagonal(dim1=-2,dim2=-1).clamp_min(eps).sqrt()
            Hs=H/scale[...,None]/scale[...,None,:]
            step,info=torch.linalg.solve_ex(Hs+1e-3*eye2,(rhs/scale).unsqueeze(-1),check_errors=False)
            step=step.squeeze(-1)/scale
            step=torch.where((info==0)[...,None]&torch.isfinite(step),step,0.)
            a,b=step.split(self.paths,-1)
            tau2=(tau+a.clamp(-.35,.35)*mask).clamp(self.lo,self.hi)
            nu2=(nu+b.clamp(-.04,.04)*mask).clamp(-self.nu_limit,self.nu_limit)
            D2=self._atoms(tau2,nu2,mask);iv,c,r=fit(D2)
            accept=r.abs().square().sum((-2,-1))<res.abs().square().sum((-2,-1))
            tau=torch.where(accept[...,None],tau2,tau);nu=torch.where(accept[...,None],nu2,nu)
            D=torch.where(accept[...,None,None],D2,D);inv=torch.where(accept[...,None,None],iv,inv)
            coef=torch.where(accept[...,None,None],c,coef);res=torch.where(accept[...,None,None],r,res)
        C=inv@inv.mH
        coef_noise=C.diagonal(dim1=-2,dim2=-1).real[...,None]*nv[...,None,:]
        cs=self._spatial(coef,coef_noise)
        # True temporal atom at every OFDM symbol, including outside pilot epochs.
        F=torch.exp((-2j*math.pi/self.n)*self.target[None,None,:,:,None]*tau[...,None,:])
        T=torch.exp(2j*math.pi*self.time[:,None]*nu[...,None,:])
        full=(T[..., :,None,:]*F[...,None,:,:])*mask[...,None,None,:]
        # Retain diffuse innovation through a single noise-adaptive residual pass.
        # Residual is from the unshrunk fit so spatially rejected noise is not restored.
        r=res.reshape(B,R,G,2,M,A); d=D.reshape(B,R,G,2,M,self.paths)
        iv=inv.reshape(B,R,G,self.paths,2,M).transpose(-3,-2)
        tap=self.J@r
        # Exact residual-tap conditional variance: J(I-D inv), including projection.
        U=self.J@d
        cross=iv@self.J.mH
        residual_tap_norm=(1/M+(U@C.unsqueeze(-3)*U.conj()).sum(-1).real-2*(U*cross.transpose(-1,-2)).sum(-1).real).clamp_min(0)
        tapvar=residual_tap_norm[...,None]*nv[...,None,None,:]
        power=tap.abs().square().mean(-1); nf=tapvar.mean(-1)
        gain=(1-self.residual*nf/power.clamp_min(tiny)).clamp(0,1)
        gain=torch.where(nf==0,1.,gain)
        Fb=self.Fb[None,None,:,None,:,:]
        residual=Fb@(tap*gain[...,None])
        diff=(residual[...,1,:,:]-residual[...,0,:,:])*.5
        dp=diff.abs().square().mean((-2,-1));dn=(gain.square()*nf).sum(-1).mean(-1)*.5
        tg=(1-self.temporal*dn/dp.clamp_min(tiny)).clamp(0,1)
        w1=.5+self.time.clamp(-.5,.5)*tg[...,None];w0=1-w1
        h=full@cs.unsqueeze(-3)+w0[...,None,None]*residual[...,0:1,:,:]+w1[...,None,None]*residual[...,1:2,:,:]
        # Exact row norm of the combined *unshrunk*, frozen linear operator
        # F inv + L_res (I-D inv), without constructing the dense T*N x 2*M map.
        # Cross terms are necessary because the same pilots feed both terms.
        Jd=Fb@(gain[...,None]*U)
        V=(cross*gain[...,None,:])@Fb.mH
        eff=full-w0[...,None,None]*Jd[...,0:1,:,:]-w1[...,None,None]*Jd[...,1:2,:,:]
        ac=(eff@C.unsqueeze(-3)*eff.conj()).sum(-1).real
        direct=(gain.square().sum(-1)/M)
        rv=w0.square()*direct[...,0,None]+w1.square()*direct[...,1,None]
        crossfull=w0[...,None,None]*V[...,0:1,:,:].transpose(-1,-2)+w1[...,None,None]*V[...,1:2,:,:].transpose(-1,-2)
        varnorm=(ac+rv[...,None]+2*(eff*crossfull).sum(-1).real).clamp_min(0)
        # Spatial shrink is nonlinear and mixes antennas; the unshrunk operator
        # variance is a proxy, not an exact posterior after selection/shrinkage.
        var=varnorm[...,None]*nv[...,None,None,:]
        return h.transpose(-1,-2),var.transpose(-1,-2).clamp_min(0)


from sionna.phy.ofdm import BasePilotChannelEstimator, LSChannelEstimator

class _CompactEstimator(BasePilotChannelEstimator):
    """Robust noise-weighted local affine regression at active pilot positions.

    Same TX, stream and OFDM symbol only. A fixed frequency neighborhood is
    built from the resource-grid geometry. A mismatch/uncertainty gate falls
    back to LS; the full grid is reconstructed by Sionna's interpolator.
    Returned variance is a conditional noise propagation + mismatch proxy,
    not an exact posterior variance after robust adaptive selection.
    """
    def __init__(self, resource_grid, interpolation_type="lin",
                 neighbors=7, max_span=32, huber_cutoff=2.5,
                 irls_steps=4, mismatch_limit=3.0,
                 precision=None, device=None, **kwargs):
        super().__init__(resource_grid, interpolation_type=interpolation_type,
                         precision=precision, device=device, **kwargs)
        if not isinstance(neighbors, int) or neighbors < 3 or neighbors > 15:
            raise ValueError("neighbors must be an integer in [3,15]")
        if not isinstance(max_span, int) or max_span < 1:
            raise ValueError("max_span must be a positive integer")
        if not isinstance(irls_steps, int) or not 1 <= irls_steps <= 12:
            raise ValueError("irls_steps must be an integer in [1,12]")
        if not all(math.isfinite(x) and x > 0 for x in
                   (huber_cutoff, mismatch_limit)):
            raise ValueError("invalid robust or mismatch thresholds")
        self.neighbors = neighbors
        self.max_span = max_span
        self.huber_cutoff = huber_cutoff
        self.irls_steps = irls_steps
        self.mismatch_limit = mismatch_limit
        pilots = self._pilot_pattern.pilots.detach().cpu()
        coords = self._pilot_ind.detach().cpu()
        tx, streams, p = pilots.shape
        n_eff = int(resource_grid.num_effective_subcarriers)
        # Map effective indices back to physical FFT bins, including a DC gap.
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
                    eligible = torch.nonzero(active & (sy == sy[k]) &
                                             (distance <= max_span), as_tuple=True)[0]
                    order = torch.argsort(distance[eligible], stable=True)
                    sel = eligible[order[:neighbors]]
                    n = sel.numel()
                    idx[offset+k, :n] = offset + sel
                    dx[offset+k, :n] = (sc[sel] - sc[k]).to(torch.float64)/max_span
                    valid[offset+k, :n] = True
        active_idx = torch.nonzero(pilots.abs().reshape(q)>0, as_tuple=True)[0]
        self.register_buffer("_active_idx", active_idx.to(self.device), persistent=False)
        self.register_buffer("_neighbor_index", idx[active_idx].to(self.device), persistent=False)
        self.register_buffer("_neighbor_dx", dx[active_idx].to(self.device), persistent=False)
        self.register_buffer("_neighbor_valid", valid[active_idx].to(self.device), persistent=False)
        self.register_buffer("_neighbor_dx2", dx[active_idx].square().to(self.device), persistent=False)

    def estimate_at_pilot_locations(self, y_pilots, no):
        h_ls, var_ls = LSChannelEstimator.estimate_at_pilot_locations(self, y_pilots, no)
        # LS variance can be broadcastable rather than fully expanded.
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
        # Normalize inverse-variance weights by their maximum to avoid overflow.
        # Spatial kernel is deterministic, not learned. Zero-noise rows use LS.
        var_floor = torch.maximum(nv, torch.finfo(v.dtype).eps *
                                  torch.amax(nv, dim=-1, keepdim=True)).clamp_min(tiny)
        ref = var_floor.amin(dim=-1, keepdim=True)
        # Padding entries must not influence normalization.
        ref = torch.where(valid, var_floor, torch.full_like(var_floor, float("inf"))).amin(-1, keepdim=True)
        ref = torch.where(torch.isfinite(ref), ref, torch.ones_like(ref))
        base = torch.where(valid, (ref/var_floor).clamp(max=1.0), 0.0)
        base = base * torch.exp(-2.0 * dx2)
        weights = base

        def fit(w):
            s0 = w.sum(-1)
            s1 = (w*dx).sum(-1)
            s2 = (w*dx2).sum(-1)
            det = s0*s2-s1.square()
            good = det > (1e-6*s0*s2).clamp_min(tiny)
            safe = torch.where(good, det, torch.ones_like(det))
            a = w*(s2[...,None]-s1[...,None]*dx)/safe[...,None]
            b = w*(s0[...,None]*dx-s1[...,None])/safe[...,None]
            intercept = (a*local).sum(-1)
            slope = (b*local).sum(-1)
            return intercept, slope, a, good

        for _ in range(self.irls_steps):
            intercept, slope, _, _ = fit(weights)
            residual = (local - intercept[...,None] - slope[...,None]*dx).abs()
            standardized = residual / var_floor.sqrt()
            weights = base * (self.huber_cutoff/standardized.clamp_min(1e-8)).clamp(max=1.0)
        intercept, slope, a, good = fit(weights)
        residual2 = (local-intercept[...,None]-slope[...,None]*dx).abs().square()
        count = valid.sum(-1)
        # Unweighted residual gate includes outliers rather than hiding them.
        # Robust fit still downweights contaminated observations.
        norm_res = torch.where(valid, residual2/var_floor, 0.0)
        mismatch = norm_res.sum(-1) / (count-2).clamp_min(1)
        noise_proxy = (a.square()*nv).sum(-1)
        excess = torch.where(valid, residual2-nv, 0.0).sum(-1)
        excess = (excess/(count-2).clamp_min(1)).clamp_min(0.0)
        proxy = noise_proxy+excess
        use = ((count>=3) & good & (v>0) &
               (mismatch<=self.mismatch_limit) &
               torch.isfinite(intercept) & torch.isfinite(proxy) & (proxy<v))
        h = torch.where(use, intercept, z)
        err = torch.where(use, proxy, v)
        # Preserve the reserved zero-pilot slots expected by the interpolator.
        idx=self._active_idx.expand_as(h)
        return (torch.zeros_like(z_full).scatter(-1,idx,h).reshape(shape),
                torch.zeros_like(v_full).scatter(-1,idx,err).reshape(shape))



class SANADDelayDopplerEstimator(BasePilotChannelEstimator):
    """Joint fractional delay-Doppler pursuit with planar spatial shrinkage.

    Supports orthogonal, full periodic pilot combs with two common pilot epochs
    and constant per-group pilot energy (canonical UMi). Other geometries fail
    explicitly. No training, covariance assets, or ground truth during inference.
    """
    def __init__(self, resource_grid, *, paths=16, oversample=8, margin=12,
                 stop_scale=2., residual_scale=2., ridge=1e-6,
                 refine_steps=3, doppler_limit=.15, spatial_scale=.5, residual_time_shrink=.5,
                 num_rows=4, num_cols=4, gate_limit=2.5, err_var_scale=1.,
                 precision=None, device=None):
        super().__init__(resource_grid,interpolation_type='lin',precision=precision,device=device)
        if not math.isfinite(gate_limit) or gate_limit<1 or not math.isfinite(err_var_scale) or err_var_scale<=0:
            raise ValueError('invalid variance/gate settings')
        self.gate_limit=float(gate_limit);self.err_var_scale=float(err_var_scale)
        self.n=int(resource_grid.fft_size);self.nt=int(resource_grid.num_ofdm_symbols)
        pilots=self._pilot_pattern.pilots.detach().cpu();self.tx,self.st,self.p=pilots.shape;self.g=self.tx*self.st
        eff=torch.as_tensor(resource_grid.effective_subcarrier_ind,dtype=torch.long).cpu()
        coords=self._pilot_ind.detach().cpu().reshape(self.g,self.p)
        t=coords//len(eff); f=eff[coords%len(eff)]
        active=pilots.abs().reshape(self.g,self.p)>0
        ids=(t*self.n+f)[active]
        if ids.unique().numel()!=ids.numel():raise ValueError('orthogonal pilots required')
        counts=active.sum(-1)
        if not (counts==counts[0]).all() or int(counts[0])%2:raise ValueError('two equal pilot epochs required')
        self.m=int(counts[0])//2
        ix=active.nonzero()[:,1].reshape(self.g,2*self.m)
        t=t.gather(1,ix);f=f.gather(1,ix)
        order=(t*self.n+f).argsort(dim=-1,stable=True);ix=ix.gather(1,order)
        t=t.gather(1,order).reshape(self.g,2,self.m); f=f.gather(1,order).reshape(self.g,2,self.m)
        times=t[0,:,0]
        if times[0]>=times[1] or not (t==times[None,:,None]).all() or not (f[:,0]==f[:,1]).all():
            raise ValueError('same uniform comb at two common epochs required')
        pp=pilots.reshape(self.g,self.p).gather(1,ix).abs().square()
        if not torch.allclose(pp,pp[:,:1].expand_as(pp),rtol=1e-5,atol=1e-7):raise ValueError('constant pilot energy per stream required')
        self.core=DelayDopplerCore(self.n,f[:,0],int(resource_grid.cyclic_prefix_length),
            (torch.arange(self.nt,dtype=torch.float64)-times.to(torch.float64).mean())/float(times[1]-times[0]),
            paths=paths,oversample=oversample,margin=margin,stop_scale=stop_scale,residual_scale=residual_scale,
            ridge=ridge,refine_steps=refine_steps,doppler_limit=doppler_limit,spatial_scale=spatial_scale,
            residual_time_shrink=residual_time_shrink,num_rows=num_rows,num_cols=num_cols,dtype=self.dtype,device=self.device)
        self.compact=_CompactEstimator(resource_grid,precision=self.precision,device=self.device)
        for name,value in (('_act',ix),('_bins',f),('_eff',eff),('_epochs',times)):
            self.register_buffer(name,value.to(self.device),persistent=False)

    def estimate_at_pilot_locations(self,y_pilots,no):
        # Required base interface. The full-grid path below uses raw pilot LS.
        return self.compact.estimate_at_pilot_locations(y_pilots,no)

    def call(self,y,no):
        yp=self._extract_pilots(y)
        ls,var=LSChannelEstimator.estimate_at_pilot_locations(self,yp,no)
        B,R,A=ls.shape[:3]
        z=ls.reshape(B,R,A,self.g,self.p);v=torch.broadcast_to(var,ls.shape).reshape_as(z.real)
        idx=self._act.expand(B,R,A,-1,-1)
        raw=z.gather(-1,idx).reshape(B,R,A,self.g,2,self.m).permute(0,1,3,4,2,5)
        nv=v.gather(-1,idx).reshape(B,R,A,self.g,2,self.m).permute(0,1,3,4,2,5)
        h,e=self.core(raw,nv)
        # Reliability gate uses only measured pilot consistency, not Eb/N0
        # crossover measured from the official test. Correlated branch errors
        # prohibit claiming independent inverse-variance fusion.
        bins=self._bins[None,None,:,:,None,:].expand(B,R,self.g,2,A,self.m)
        noise_floor=torch.maximum(nv.mean(dim=(3,4,5)),1e-7*raw.abs().square().mean(dim=(3,4,5))).clamp_min(torch.finfo(nv.dtype).tiny)
        ratio=(h.index_select(3,self._epochs).gather(-1,bins)-raw).abs().square().mean(dim=(3,4,5))/noise_floor
        t=((ratio-self.gate_limit)/(self.gate_limit)).clamp(0,1)
        weight=1-t.square()*(3-2*t)
        weight=torch.where(torch.isfinite(ratio),weight,0.)
        h=h.index_select(-1,self._eff).permute(0,1,4,2,3,5).reshape(B,R,A,self.tx,self.st,self.nt,-1)
        e=e.index_select(-1,self._eff).permute(0,1,4,2,3,5).reshape_as(h.real)
        hc,vc=self.compact(y,no)
        weight=weight.reshape(B,R,1,self.tx,self.st,1,1)
        valid=torch.isfinite(h)&torch.isfinite(e)&(e>=0)
        weight=torch.where(valid,weight,0.);h=torch.where(valid,h,hc);e=torch.where(valid,e,vc)
        out=hc+weight*(h-hc)
        ev=((1-weight)*vc.clamp_min(0).sqrt()+weight*(e.clamp_min(0)*self.err_var_scale).sqrt()).square()
        # Scale only new branch variance so full Compact fallback stays identical.
        ev=torch.where(weight==0,vc,ev)
        return torch.where(weight==0,hc,torch.where(weight==1,h,out)),ev
