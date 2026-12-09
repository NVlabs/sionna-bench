# SPDX-FileCopyrightText: 2026 Majdi Shokri & Sami Shokri
# SPDX-License-Identifier: Apache-2.0
"""Separate-seed SANAD parameter selection, detector calibration, and accept/reject gate.
No archived results enter the objective. Only constructor parameters change.
"""
import argparse, json, math
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from sionna.bench.mimo_ofdm_chest.configs import umi_3gpp_config
from sionna.bench.mimo_ofdm_chest.benchmarking.hyperparameter_tuning import (
    tune_channel_estimator, evaluate_nmse_probe, evaluate_weighted_detector_probe)
from .estimator import SANADDelayDopplerEstimator

DEFAULTS=dict(paths=16,oversample=8,margin=12,stop_scale=2.,residual_scale=2.,ridge=1e-6,
              refine_steps=3,doppler_limit=.15,spatial_scale=.5,residual_time_shrink=.5,
              num_rows=4,num_cols=4,gate_limit=2.5,err_var_scale=1.)
SNR=(-10.,-5.,0.,2.5,5.,10.,15.)
# Emphasize the mid-SNR gap without allowing high-SNR deterioration.
WEIGHTS=np.array([1.,1.,2.,2.,2.,1.,1.])
DETECTOR_SNR=(0.,5.,10.,15.)
DETECTOR_WEIGHTS=(1.,1.,1.,1.)
SEARCH_SEED=91026;SELECT_SEED=92026;CAL_SEED=93026;CAL_SELECT_SEED=94026;CONFIRM_SEED=95026
SPACE=dict(paths=[12,16,20,24],stop_scale=[1.5,2.,3.],residual_scale=[.5,1.,2.,3.],
           doppler_limit=[.005,.01,.015,.03,.15],spatial_scale=[0.,.125,.25,.5],
           residual_time_shrink=[0.,.5,1.])
KEYS=tuple(SPACE)
SCALES=(.01,.03,.1,.25,.5,1.,2.)

def suggest(trial,cfg,rg):
    return {k:trial.suggest_categorical(k,v) for k,v in SPACE.items()}

def write(root,name,obj):
    p=root/name; tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));tmp.replace(p)

def ratio_score(a,b):
    return float(np.average(10*np.log10(np.maximum(a,1e-30)/np.maximum(b,1e-30)),weights=WEIGHTS))

def run_tuning(cfg,output_dir,*,n_trials=32,search_batches=4,selection_batches=12,calibration_batches=12,confirmation_batches=24):
    if n_trials<8 or min(search_batches,selection_batches,calibration_batches,confirmation_batches)<1:
        raise ValueError('need >=8 trials and positive probe budgets')
    root=Path(output_dir);root.mkdir(parents=True,exist_ok=True)
    cls=SANADDelayDopplerEstimator; defaults=dict(DEFAULTS,num_rows=cfg.bs_num_rows,num_cols=cfg.bs_num_cols)
    assert cfg.seed==42 and cfg.scenario_id=='3gpp-umi'
    def stage(seed,batches):return replace(cfg,evaluation_seed=seed,num_mc_batches=batches)
    def curve(kw,seed,batches):
        c=stage(seed,batches)
        with torch.no_grad():
            a=np.array([evaluate_nmse_probe(cls,c,kw,ebno_db=s,num_mc_batches=batches,batch_size=4,seed=seed,verbose=True) for s in SNR])
        if not np.isfinite(a).all() or np.any(a<=0):raise RuntimeError('invalid NMSE probe')
        return a
    def detector(kw,seed,batches):
        c=stage(seed,batches)
        # Call real detector twice on the same deterministic draws. The scale
        # acts only on the fractional branch, not on the final variance globally.
        with torch.no_grad():
            result={m:float(evaluate_weighted_detector_probe(cls,c,kw,ebno_dbs=DETECTOR_SNR,snr_weights=DETECTOR_WEIGHTS,num_mc_batches=batches,batch_size=4,seed=seed,detector_metric=m,verbose=True)) for m in ('ber','bler')}
        if not all(math.isfinite(v) and 0<=v<=1 for v in result.values()):raise RuntimeError('invalid detector probe')
        return result
    def detscore(d,b):return .5*sum(d[m]/max(b[m],1e-12) for m in ('ber','bler'))
    def detgate(d,b):return all(d[m]<=b[m]+1e-12 for m in ('ber','bler'))
    def nmgate(a,b):return bool(np.all(a[-2:]<=b[-2:]*10**(.1/10)) and np.all(a<=b*10**(.3/10)) and ratio_score(a,b)<-1e-6)
    # Probe normalization uses the original estimator on development samples only.
    base=curve(defaults,SEARCH_SEED,search_batches)
    write(root,'search_reference.json',dict(seed=SEARCH_SEED,snr_db=SNR,nmse=base.tolist(),settings=defaults))
    def objective(kw):return ratio_score(curve(kw,SEARCH_SEED,search_batches),base)
    control={k:defaults[k] for k in KEYS}
    enqueued=[control,*[dict(control,doppler_limit=x) for x in (.005,.01,.015,.03)],dict(control,doppler_limit=.005,spatial_scale=0.),dict(control,doppler_limit=.01,residual_time_shrink=1.),dict(control,doppler_limit=.01,paths=24)]
    with torch.no_grad():
        study=tune_channel_estimator(cls,stage(SEARCH_SEED,search_batches),suggest,root/'nmse_search',fixed_estimator_kwargs={k:v for k,v in defaults.items() if k not in KEYS},ebno_dbs=SNR,snr_weights=WEIGHTS.tolist(),n_trials=n_trials,num_mc_batches=search_batches,batch_size=4,sampler_seed=93123,probe_seed=SEARCH_SEED,enqueued_trials=enqueued,study_name='sanad-delay-doppler-normalized-nmse-db',load_if_exists=True,estimator_objective=objective,verbose=True)
    candidates=[defaults]
    for trial in sorted((t for t in study.trials if t.state.name=='COMPLETE' and t.value is not None and math.isfinite(t.value)),key=lambda t:t.value):
        kw=dict(defaults,**trial.params)
        if kw not in candidates:candidates.append(kw)
        if len(candidates)==6:break
    ref=curve(defaults,SELECT_SEED,selection_batches);rows=[]
    for kw in candidates:
        a=ref if kw==defaults else curve(kw,SELECT_SEED,selection_batches)
        rows.append(dict(settings=kw,nmse=a.tolist(),delta_db=ratio_score(a,ref),passes_guard=nmgate(a,ref)))
    write(root,'nmse_selection.json',dict(seed=SELECT_SEED,snr_db=SNR,reference=ref.tolist(),candidates=rows))
    eligible=sorted([r for r in rows if r['passes_guard']],key=lambda r:r['delta_db'])[:2]
    # Calibrate the best two eligible channel fits, or the original fit if none qualify.
    pool=[defaults]+[r['settings'] for r in eligible]
    calref=detector(defaults,CAL_SEED,calibration_batches);cal=[]
    for kw in pool:
        for s in SCALES:
            params=dict(kw,err_var_scale=s)
            d=calref if params==defaults else detector(params,CAL_SEED,calibration_batches)
            cal.append(dict(settings=params,**d,score=detscore(d,calref),passes_guard=detgate(d,calref)))
            write(root,'detector_search.json',dict(seed=CAL_SEED,reference=calref,candidates=cal))
    shortlist=sorted(cal,key=lambda r:(not r['passes_guard'],r['score']))[:3]
    valref=detector(defaults,CAL_SELECT_SEED,calibration_batches);validation=[]
    for r in shortlist:
        kw=r['settings'];d=valref if kw==defaults else detector(kw,CAL_SELECT_SEED,calibration_batches)
        validation.append(dict(settings=kw,**d,score=detscore(d,valref),passes_guard=detgate(d,valref)))
    write(root,'detector_selection.json',dict(seed=CAL_SELECT_SEED,reference=valref,candidates=validation))
    best=min([r for r in validation if r['passes_guard']],key=lambda r:r['score'],default=None)
    proposed=best['settings'] if best else defaults
    # Final fresh confirmation is an accept/reject test, not another search.
    chosen=defaults; confirmation=dict(seed=CONFIRM_SEED,accepted=False,reason='no eligible changed parameters')
    if proposed!=defaults:
        b=curve(defaults,CONFIRM_SEED,confirmation_batches)
        # Scaling never changes h_hat; a pure variance update need not repeat NMSE.
        scale_only=all(proposed[k]==defaults[k] for k in defaults if k!='err_var_scale')
        a=b.copy() if scale_only else curve(proposed,CONFIRM_SEED,confirmation_batches)
        bd=detector(defaults,CONFIRM_SEED,confirmation_batches);ad=detector(proposed,CONFIRM_SEED,confirmation_batches)
        accepted=bool((scale_only or nmgate(a,b)) and detgate(ad,bd) and (ratio_score(a,b)<-1e-6 or detscore(ad,bd)<1-1e-9))
        confirmation=dict(seed=CONFIRM_SEED,accepted=accepted,proposed=proposed,reference_nmse=b.tolist(),candidate_nmse=a.tolist(),weighted_delta_db=ratio_score(a,b),reference_detector=bd,candidate_detector=ad,scale_only=scale_only,reason='passed all empirical guards' if accepted else 'failed fresh-seed accuracy or detector guard')
        if accepted:chosen=proposed
    write(root,'confirmation.json',confirmation)
    out=dict(settings=chosen,original_settings=defaults,changed=chosen!=defaults,confirmation=confirmation,objective='weighted mean NMSE dB relative to untuned SANAD',search_seed=SEARCH_SEED,selection_seed=SELECT_SEED,calibration_seed=CAL_SEED,calibration_selection_seed=CAL_SELECT_SEED,confirmation_seed=CONFIRM_SEED,canonical_seed=2026,holdout_seed=72026,snr_db=SNR,search_batches=search_batches,selection_batches=selection_batches,calibration_batches=calibration_batches,confirmation_batches=confirmation_batches,n_trials_requested=n_trials,n_trials_completed=sum(t.state.name=='COMPLETE' for t in study.trials))
    write(root,'frozen_settings.json',out);return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:0');p.add_argument('--output-dir',required=True);p.add_argument('--trials',type=int,default=32);a=p.parse_args()
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    run_tuning(replace(umi_3gpp_config,device=a.device),a.output_dir,n_trials=a.trials)

if __name__=='__main__':main()
