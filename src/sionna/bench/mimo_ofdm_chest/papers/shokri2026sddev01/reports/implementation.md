# Implementation and integration validation

## Scope

This is a paper-derived, training-free estimator with no persistent assets.
The author-selected V0.1 choices and the inherited defaults are documented in
the paper README. The original 73,397-byte source is preserved byte-for-byte
at the beginning of `estimator.py`. The only added estimator code is the
typed, fixed-configuration Sionna Bench adapter. It inherits the original
inference implementation and invokes its constructor with only the standard
runtime precision/device settings; it neither overrides numerical parameters
nor provides a new numerical path. The historical estimator and all its
dependencies remain intact for archived reproducibility, but only the new
typed class is exported as the contribution.

The runner resolves all 48 effective algorithmic parameters from the typed
constructor signature, leaves inference kwargs empty to use the archived
defaults, and registers the concrete class name as the NPZ stem and metadata
key. The CLI follows the repository's split parsing/configuration pattern.
The original Zenodo artifacts and measured results are unmodified.

## Focused CPU verification

Environment: Python 3.12.16, PyTorch 2.11.0+cpu, Sionna 2.1.0,
NumPy 2.4.4, SciPy 1.17.1. The test uses one deterministic synthetic resource
grid (128 FFT bins, four streams, 14 symbols, 4x4 BS array), not the canonical
channel simulation, a Monte Carlo dataset, or an SNR sweep.

- Source integrity: the archived SHA-256 of the initial 73,397 bytes matches.
- 48 effective controls agree with the retained constructor/core settings;
  manifest replay succeeds, and each changed control is rejected.
- All original and adapter buffers match exactly.
- Original, typed adapter, and manifest-replay outputs are exactly equal on
  the fixture, for both complex channel estimate and real error variance.
- The CPU adapter executes through `torch.compile(backend="eager",
  fullgraph=False)`; both outputs match eager (maximum absolute difference
  0 for each; tested tolerances rtol 1e-5, atol 1e-6).
- Dynamo diagnostic reports 8 graphs and 7 graph breaks on this fixture,
  with tensor-dependent branching/generic jumps, including the original
  conditional refinement safeguard and residual-based fallback. The graph
  count is diagnostic and is not asserted. Rewriting these numerical
  branches just to remove graph breaks would violate the freeze.
- Tier B CPU compatibility is demonstrated on this fixture. No CUDA/Inductor
  compiled-equivalence claim is made. The prior GPU smoke and canonical
  results concern the archived estimator; they are not a fresh test of this
  integration adapter.

After installing the Sionna Bench repository with the test dependencies, run
the focused check below from its root. It imports the contributed module,
creates a synthetic received tensor, and never imports the benchmark runner
or channel simulation evaluator. It is shown in this implementation report
rather than adding a repository-level test file, because CONTRIBUTING.md
restricts contributions to their single paper directory and permits
implementation Markdown reports there. A maintainer can place the focused
test in the repository-level test tree if desired.

```python
"""Synthetic inference checks only; no channel simulation or benchmark evaluator."""
import hashlib
import inspect
import pathlib
import torch
import sionna
from sionna.phy.ofdm import ResourceGrid, BaseChannelEstimator
from sionna.bench.mimo_ofdm_chest.papers.shokri2026sddev01.estimator import (
    SSDEChannelEstimator,
    SANADSDDEV01ChannelEstimator,
    _SDDE_V01_FIXED_ARGUMENTS,
)

def check():
    torch.set_num_threads(1)
    torch.manual_seed(20261220)
    source=pathlib.Path(inspect.getfile(SSDEChannelEstimator)).read_bytes()
    assert hashlib.sha256(source[:73397]).hexdigest()=="c1a389037c910f358bde39984770c88aa4b5eede3707651718573104aaf15d45"
    assert issubclass(SANADSDDEV01ChannelEstimator, BaseChannelEstimator)
    sig = inspect.signature(SANADSDDEV01ChannelEstimator)
    assert all(p.annotation is not inspect.Parameter.empty for p in sig.parameters.values())
    assert list(_SDDE_V01_FIXED_ARGUMENTS)==[k for k in sig.parameters if k not in ("resource_grid","precision","device")]
    rg=ResourceGrid(
        num_ofdm_symbols=14, fft_size=128, subcarrier_spacing=15e3,
        num_tx=4, num_streams_per_tx=1, cyclic_prefix_length=8,
        pilot_pattern="kronecker", pilot_ofdm_symbol_indices=[2, 11],
        precision="single", device="cpu",
    )
    original=SSDEChannelEstimator(rg, precision="single", device="cpu")
    adapter=SANADSDDEV01ChannelEstimator(rg, precision="single", device="cpu")
    replay=SANADSDDEV01ChannelEstimator(rg, precision="single", device="cpu",**_SDDE_V01_FIXED_ARGUMENTS)
    for estimator in (adapter,replay):
        assert [(k,b.shape,b.dtype) for k,b in original.named_buffers()]==[(k,b.shape,b.dtype) for k,b in estimator.named_buffers()]
        for (k,a),(j,b) in zip(original.named_buffers(),estimator.named_buffers()):
            assert k==j
            torch.testing.assert_close(a,b,atol=0,rtol=0)
    # Cross-check the effective settings against the actual retained,
    # default-constructed core rather than trusting the adapter.
    core=original._core
    fixed=_SDDE_V01_FIXED_ARGUMENTS
    base_settings={
        "paths": "paths", "oversample": "os", "residual_scale": "residual",
        "ridge": "ridge", "refine_steps": "refine_steps", "doppler_limit": "nu_limit",
        "spatial_scale": "spatial", "residual_time_shrink": "temporal",
        "pool_residual_power": "pool_residual_power", "riemannian_residual": "riemannian_residual",
        "var_floor": "var_floor", "num_rows": "rows", "num_cols": "cols",
        "snr_adaptive": "snr_adaptive", "snr_transition_db": "snr_transition_db",
        "snr_temperature_db": "snr_temperature_db", "v5_adaptive_stop": "v5_adaptive_stop",
        "v5_adaptive_ridge": "v5_adaptive_ridge", "ridge_transition_db": "ridge_transition_db",
        "ridge_temperature_db": "ridge_temperature_db", "collect_diagnostics": "collect_diagnostics",
    }
    for name,attr in base_settings.items():
        assert getattr(core,attr)==fixed[name],name
    assert core.lo==-fixed["margin"]
    factor=1.0+0.10*min(1.0,max(0.0,(fixed["doppler_limit"]-0.005)/0.095))
    assert fixed["adaptive_stop"] and core.stop==fixed["stop_scale"]*factor
    assert core.riemannian_filter.steps==fixed["karcher_steps"]
    assert core.riemannian_filter.snr_pivot==fixed["snr_pivot"]
    assert original._gate_limit==fixed["gate_limit"]
    assert fixed["err_var_scale"] is None and original._err_var_scale==1.0 and core.adaptive_var
    assert original._compact.km_alpha==fixed["huber_alpha"]
    assert core.conditional_half_step and not core.graph_pursuit
    assert len(base_settings)+8+19==len(fixed)
    settings={
        "path_adaptive_ridge": "path_adaptive_ridge",
        "path_snr_pivot": "path_snr_pivot",
        "projection_pursuit": "projection_pursuit",
        "complementary_adaptation": "complementary_adaptation",
        "v8_transition_db": "v8_transition_db",
        "v8_temperature_db": "v8_temperature_db",
        "napcs_beta": "napcs_beta",
        "jnar_debias": "jnar_debias",
        "ncrr_eta": "ncrr_eta",
        "carr_kappa": "carr_kappa",
        "acarr_kappa_low": "acarr_kappa_low",
        "acarr_kappa_high": "acarr_kappa_high",
        "acarr_transition_db": "acarr_transition_db",
        "acarr_temperature_db": "acarr_temperature_db",
        "nacr_strength": "nacr_strength",
        "nacr_high": "nacr_high",
        "cacr_eta": "cacr_eta",
        "nassr_relax": "nassr_relax",
        "nassr_beta": "nassr_beta",
    }
    for name,attr in settings.items():
        assert getattr(original._core,attr)==_SDDE_V01_FIXED_ARGUMENTS[name], (name,getattr(original._core,attr),_SDDE_V01_FIXED_ARGUMENTS[name])
    # Confirm changes to even a legacy configurable control cannot alter the
    # canonical adapter, and that fixed metadata is reconstructible.
    for name in _SDDE_V01_FIXED_ARGUMENTS:
        value=_SDDE_V01_FIXED_ARGUMENTS[name]
        changed=(not value) if type(value) is bool else (1.0 if value is None else value+1)
        try:
            SANADSDDEV01ChannelEstimator(rg, **{name: changed})
        except ValueError as exc:
            assert name in str(exc),str(exc)
        else:
            raise AssertionError(f"changed setting {name} accepted")
    print("PASS: frozen prefix, typed interface, buffer parity and all 48 replay/override checks",flush=True)
    y=torch.randn((1,1,16,14,128),dtype=torch.complex64)
    no=torch.tensor(0.1,dtype=torch.float32)
    with torch.no_grad():
        ref=original(y,no)
        got=adapter(y,no)
        replay_result=replay(y,no)
        for k,(a,b,c) in enumerate(zip(ref,got,replay_result)):
            assert torch.isfinite(a).all() and torch.isfinite(b).all() and torch.isfinite(c).all()
            assert a.shape==(1,1,16,4,1,14,128)
            torch.testing.assert_close(a,b,atol=0,rtol=0)
            torch.testing.assert_close(a,c,atol=0,rtol=0)
        assert (ref[1]>=0).all()
        print("PASS: original vs typed adapter vs reconstructed metadata exact equality (h_hat, err_var)",flush=True)
        compiled=torch.compile(adapter,backend="eager",fullgraph=False)
        compiled_out=compiled(y,no)
        print("compiled outputs max absolute deltas:",[(a-b).abs().max().item() for a,b in zip(got,compiled_out)],flush=True)
        for a,b in zip(got,compiled_out):
            torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5)
        print("PASS: eager vs torch.compile(eager, fullgraph=False), atol=1e-6 rtol=1e-5",flush=True)
        # Diagnostic evidence, not a requirement for a fixed graph-break count.
        explanation=torch._dynamo.explain(adapter)(y,no)
        print("Dynamo diagnostic: graphs",explanation.graph_count,"graph breaks",explanation.graph_break_count,flush=True)
        print("Dynamo break reasons:",[str(r.reason) for r in explanation.break_reasons],flush=True)
    print("VERSIONS",torch.__version__,sionna.__version__,flush=True)

if __name__=="__main__":
    check()
```

## Runner and result-store contract verification

The following offline runner test uses the genuine shared configuration and
result-store implementation at the same upstream commit
`9aa9d0c72871f97840295ebaba28c8822897bf7e`. A temporary sentinel replaces the
evaluation function: no estimator performance measurement, channel simulator,
decoder, smoke benchmark, or canonical benchmark is executed. Both smoke and
canonical configuration fingerprints, the 48-value metadata mapping, the
concrete estimator class, the canonical result stem, and isolation of smoke
paths passed. Temporary test files are removed on exit.

```python
"""Actual repository result-store, with evaluation replaced by a sentinel."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import numpy as np
import sionna
from sionna.bench.mimo_ofdm_chest.configs import smoke_config, umi_3gpp_config
from sionna.bench.mimo_ofdm_chest.papers.shokri2026sddev01 import run_benchmark as runner
from sionna.bench.mimo_ofdm_chest.papers.shokri2026sddev01.estimator import _SDDE_V01_FIXED_ARGUMENTS

def check():
    assert runner.RESULT_NAME==runner.SANADSDDEV01ChannelEstimator.__name__
    assert set(runner._ARGUMENT_NAMES)==set(_SDDE_V01_FIXED_ARGUMENTS)
    assert len(runner._ARGUMENT_NAMES)==48
    assert runner.resolve_constructor_arguments(runner.SANADSDDEV01ChannelEstimator, runner._ARGUMENT_NAMES,{})==_SDDE_V01_FIXED_ARGUMENTS
    calls=[]
    def sentinel(estimator, cfg, path, *, estimator_kwargs):
        assert estimator is runner.SANADSDDEV01ChannelEstimator
        assert estimator_kwargs=={}  # frozen defaults, never retune
        assert path.name==runner.RESULT_NAME+".npz"
        np.savez(path, sentinel=np.array([1]))  # disposable test-only payload
        calls.append(cfg)
        return {"sentinel":np.array([1])}
    with TemporaryDirectory() as directory, patch.object(runner,"evaluate_channel_estimator",sentinel):
        for smoke, flag in [(True,["--smoke"]),(False,[])]:
            out=Path(directory)/("smoke" if smoke else "canonical")
            cfg=runner._system_config_from_args(runner._parse_args(flag+["--device","cpu","--output-dir",str(out)]))
            expected=smoke_config if smoke else umi_3gpp_config
            assert cfg.config_fingerprint()==expected.config_fingerprint()
            result=runner.run_benchmark(cfg,smoke=smoke)
            assert result["sentinel"][0]==1
            resultdir=out/runner.PAPER_SLUG
            if smoke:
                resultdir=resultdir/"smoke"
            resultdir=resultdir/expected.scenario_id
            data=json.loads((resultdir/"results.json").read_text())
            entry=data["results"][runner.RESULT_NAME]
            assert entry["constructor_arguments"]==_SDDE_V01_FIXED_ARGUMENTS
            assert entry["estimator_class"].endswith("estimator."+runner.RESULT_NAME)
            assert entry["file"]==runner.RESULT_NAME+".npz"
            assert entry["assets"]==[]
            assert data["config_fingerprint"]==expected.config_fingerprint()
        assert len(calls)==2
    print("PASS: 48 effective constructor settings; canonical/smoke CLI; exact upstream result-store paths and keys; correct fingerprints; no evaluator run.")

if __name__=="__main__":
    check()
```
