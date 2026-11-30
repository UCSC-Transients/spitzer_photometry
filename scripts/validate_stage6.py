#!/usr/bin/env python3
"""Frozen blinded Stage 6 injections, scoring and Stage 1 artifact products."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import truncnorm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.stage4_validation import synthetic_host_context
from src.stage6_validation import CASES, DEVELOPMENT, HELDOUT, declared_plan, injection, source_checksum
from src.transient_campaign import infer_campaign
from src.validation_metrics import write_artifact_bundle


def wilson(successes: int, trials: int) -> list[float] | None:
    """Binomial 95% interval for independent seeds, never pooling SR repeats."""
    if not trials:
        return None
    z, p = 1.95996398454,successes/trials
    center = (p+z*z/(2*trials))/(1+z*z/trials)
    half = z*np.sqrt(p*(1-p)/trials+z*z/(4*trials*trials))/(1+z*z/trials)
    return [float(center-half),float(center+half)]


def summarize(records: list[dict]) -> dict:
    """Report independent-seed coverage, failure rates and paired refinements."""
    out = {}
    for case in CASES:
        group = [r for r in records if r['case']['name'] == case['name'] and r['sr'] == 1 and r['geometry_order'] == 3]
        good = [r for r in group if r['status'] == 'completed']
        errors = np.array([r['bias_jy'] for r in good])
        central = [r['central95_contains_truth'] for r in good if r['truth']['flux_jy'] > 0]
        upper = [r['upper95_contains_truth'] for r in good]
        out[case['name']] = dict(independent_trials=len(group),completed=len(good),failed=len(group)-len(good),
            failures_by_type=dict(Counter(r.get('error_type') for r in group if r['status'] != 'completed')),
            mean_bias_jy=float(errors.mean()) if len(errors) else None,
            scatter_jy=float(errors.std(ddof=1)) if len(errors)>1 else None,
            mean_attenuation_ratio=float(np.mean([r['mean_jy']/r['truth']['flux_jy'] for r in good])) if good and case['flux'] else None,
            central95_successes=sum(central),central95_trials=len(central),central95_binomial95=wilson(sum(central),len(central)),
            upper95_successes=sum(upper),upper95_trials=len(upper),upper95_binomial95=wilson(sum(upper),len(upper)),
            coverage_interpretation='inclusion frequency among completed independent trials; failures separately counted, zero excluded from central coverage',
            central_unconditional_success_fraction=sum(central)/len(group) if group and case['flux'] else None)
    paired = []
    for r in records:
        if r['sr'] == 1 and r['geometry_order'] == 3:
            continue
        base = next((v for v in records if v['seed'] == r['seed'] and v['case']['name'] == r['case']['name'] and v['sr'] == 1 and v['geometry_order'] == 3),None)
        paired.append(dict(seed=r['seed'],case=r['case']['name'],sr=r['sr'],geometry_order=r['geometry_order'],
                           status=r['status'],base_status=base['status'] if base else None,
                           flux_difference_jy=r['mean_jy']-base['mean_jy'] if base and r['status'] == base['status'] == 'completed' else None,
                           independent_coverage_trial=False))
    return dict(cases=out,paired_refinements=paired,science_promotion_approved=False)


def boundary_calibration(seed: int = 88001, trials: int = 2000) -> tuple[dict,dict]:
    """Independent analytic scalar prior-predictive check of boundary convention.

    This isolates the reporting rule. It does not validate host/model uncertainty;
    that is assessed by the native independent injections and joint CI oracle.
    """
    rng = np.random.default_rng(seed)
    prior_sd,noise_sd = .003,.0001
    records,arrays = {},{}
    for name,truth in [('prior-predictive',abs(rng.normal(size=trials))*prior_sd),('exact-zero',np.zeros(trials))]:
        y = truth+rng.normal(size=trials)*noise_sd
        variance = 1/(noise_sd**-2+prior_sd**-2); mu = variance*y/noise_sd**2
        q = truncnorm.ppf(np.array([.025,.975,.95])[:,None],-mu/np.sqrt(variance),np.inf,loc=mu,scale=np.sqrt(variance))
        central = (truth>=q[0])&(truth<=q[1]); upper = truth<=q[2]
        records[name] = dict(trials=trials,central95_inclusion=float(central.mean()),upper95_inclusion=float(upper.mean()),
                             central95_binomial95=wilson(int(central.sum()),trials),upper95_binomial95=wilson(int(upper.sum()),trials))
        arrays[name] = np.vstack([truth,y,q])
    return dict(seed=seed,interpretation='posterior probabilities, not clipped symmetric errors or detection confidence',
                limitation='known-static scalar check only',records=records),arrays


def diagnostic_plot(records: list[dict], output: Path) -> None:
    """Plot blinded recovery, held-out discrepancy and uncertainty decomposition."""
    good = [r for r in records if r['status'] == 'completed' and r['sr'] == 1 and r['geometry_order'] == 3]
    fig,axes = plt.subplots(1,3,figsize=(14,4))
    for i,r in enumerate(good):
        lo,hi = r['central95_jy']; mean = r['mean_jy']
        axes[0].plot([i,i],np.array([lo,hi])*1e6,color='tab:blue',alpha=.65)
        axes[0].plot(i,mean*1e6,'.',color='tab:blue'); axes[0].plot(i,r['truth']['flux_jy']*1e6,'x',color='black')
        axes[2].plot(r['truth']['flux_jy']*1e6,r['bias_jy']*1e6,'o',alpha=.6)
    tails = [r['heldout']['tail_fraction'] for r in good]
    axes[1].hist(tails,bins=np.linspace(0,1,11))
    axes[0].set(xlabel='independent injection (black × truth)',ylabel='flux / central 95% (microJy)')
    axes[1].set(xlabel='held-out predictive discrepancy tail',ylabel='completed trials')
    axes[2].axhline(0,color='black',lw=.5); axes[2].set(xlabel='injected flux (microJy)',ylabel='posterior mean bias (microJy)')
    fig.suptitle('Stage 6 synthetic calibration — measured results, science promotion unapproved')
    fig.tight_layout(); fig.savefig(output/'injection-diagnostics.png',dpi=160); plt.close(fig)
    observed,simulated = [],[]
    for directory in sorted(output.glob('case-*')):
        file = directory/'inference/heldout.npz'
        if file.is_file():
            with np.load(file) as p:
                observed.extend(p['whitened_residual'])
                if 'simulated_whitened_residual' in p:
                    simulated.extend(p['simulated_whitened_residual'].ravel())
    fig,axis = plt.subplots(figsize=(7,4))
    axis.hist(observed,bins=70,density=True,histtype='step',label='held-out observations')
    if simulated:
        axis.hist(simulated,bins=70,density=True,histtype='step',label='joint posterior predictive simulations')
    axis.set(xlabel='residual whitened by held-out predictive covariance',ylabel='density')
    axis.legend(); fig.tight_layout(); fig.savefig(output/'residual-distributions.png',dpi=160); plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--draws',type=int,default=8192)
    parser.add_argument('--quick',action='store_true')
    parser.add_argument('--freeze-plan',action='store_true')
    parser.add_argument('--heldout',action='store_true')
    parser.add_argument('--refinements-only',action='store_true',help='Post-unblinding SR units correction on reused development seeds; no new coverage claim')
    parser.add_argument('--frozen-plan',type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=False)
    if args.freeze_plan:
        (args.output_dir/'plan.json').write_text(json.dumps(declared_plan(ROOT,args.draws),indent=2)+'\n')
        return 0
    if args.heldout or args.refinements_only:
        if args.quick or not args.frozen_plan:
            raise ValueError('Held-out run requires its frozen plan and complete seed pool')
        if args.heldout and args.refinements_only:
            raise ValueError('Post-unblinding corrections are separate from the held-out experiment')
        plan = json.loads(args.frozen_plan.read_text())
        if plan != json.loads(json.dumps(declared_plan(ROOT,args.draws))):
            raise ValueError('Model/code/config changed after freeze; do not reuse held-out data')
    else:
        plan = declared_plan(ROOT,args.draws)
    (args.output_dir/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    seeds = (DEVELOPMENT[:2] if args.refinements_only else HELDOUT if args.heldout
             else DEVELOPMENT[:1] if args.quick else DEVELOPMENT)
    cases = CASES if not args.quick else (CASES[0],CASES[1],CASES[8],CASES[9])
    tasks = [(seed,case,1,3) for seed in seeds for case in cases]
    if args.refinements_only:
        tasks = [(seed,case,sr,3) for seed in DEVELOPMENT[:2] for case in (CASES[1],CASES[3]) for sr in (1,2,4)]
    elif not args.quick:
        tasks += [(seed,case,sr,3) for seed in seeds[:2] for case in (CASES[1],CASES[3]) for sr in (2,4)]
        tasks += [(seed,CASES[8],1,5) for seed in seeds[:2]]
    records = []
    for index,(seed,case,sr,order) in enumerate(tasks):
        start = time.perf_counter()
        directory = args.output_dir/f'case-{index:03d}'
        directory.mkdir()
        b,truth,arrays = injection(seed=seed,sr=sr,geometry_order=order,**case)
        np.savez_compressed(directory/'injections.npz',**arrays)
        entry = dict(seed=seed,case=case,sr=sr,geometry_order=order,truth=truth,status='failed')
        try:
            with synthetic_host_context():
                fit = infer_campaign(b.frames,b.reference,b.shape,b.host_xy,b.stars,b.nucleus,b.hypotheses,b.geometry,
                      heldout_ids=b.heldout_ids,flux_prior_sigma_jy=np.array([plan['flux_prior_sigma_jy']]),
                      output_dir=directory/'inference',seed=seed+100000,draws=args.draws,frozen_model_id=plan['source_sha256'])
            lo,hi,upper = (fit.quantile(q,0) for q in (.025,.975,.95))
            mean = float(fit.mean[0])
            entry.update(status='completed',mean_jy=mean,variance_jy2=float(fit.covariance[0,0]),central95_jy=[lo,hi],upper95_jy=upper,
                bias_jy=mean-truth['flux_jy'],central95_contains_truth=bool(lo<=truth['flux_jy']<=hi),upper95_contains_truth=bool(truth['flux_jy']<=upper),
                truth_to_posterior_sd=truth['flux_jy']/float(np.sqrt(fit.covariance[0,0])),
                minimum_ess=min(c['ess'] for c in fit.diagnostics['candidates']),
                heldout=fit.diagnostics['heldout'],data_identifiable=fit.diagnostics['data_identifiable'],
                uncertainty_variance=dict(conditional=fit.diagnostics['conditional_variance'],static_geometry_models=fit.diagnostics['static_geometry_model_variance']),
                leakage=fit.diagnostics['component_leakage'],model_weights=fit.diagnostics['candidate_weights'],
                position_mean_xy=fit.position_mean.tolist(),position_covariance=fit.position_covariance.tolist())
        except Exception as error:
            entry.update(error_type=type(error).__name__,error=str(error),diagnostics=getattr(error,'diagnostics',{}))
        entry['seconds'] = time.perf_counter()-start
        records.append(entry)
        (directory/'score.json').write_text(json.dumps(entry,indent=2,allow_nan=False)+'\n')
        (args.output_dir/'progress.json').write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(case=index,name=case['name'],sr=sr,seed=seed,status=entry['status'],seconds=entry['seconds'])),flush=True)
    boundary,arrays = boundary_calibration()
    metrics = dict(records=records,summary=summarize(records),boundary_calibration=boundary,
                   heldout=args.heldout,independent_seeds=list(seeds),science_promotion_approved=False,
                   post_unblinding_units_correction=args.refinements_only,
                   failures=sum(r['status'] != 'completed' for r in records),
                   runtime=dict(python=sys.version,platform=platform.platform(),source_sha256=source_checksum(ROOT),
                                head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)))
    write_artifact_bundle(args.output_dir/'summary',metrics=metrics,arrays=arrays,
                          labels=dict(calibration='synthetic',plot_title='Independent scalar boundary calibration arrays'))
    diagnostic_plot(records,args.output_dir)
    paths = sorted(p for p in args.output_dir.rglob('*') if p.is_file())
    (args.output_dir/'manifest.json').write_text(json.dumps(dict(files={str(p.relative_to(args.output_dir)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
          science_promotion_approved=False),indent=2)+'\n')
    # Expected/non-identifiable science failures remain measurements, not green
    # scientific acceptance. CI numerical regressions enforce API correctness.
    unexpected = [r for r in records if r['status'] != 'completed' and r['error_type'] not in ('NumericalFailure','MemoryError')]
    return int(bool(unexpected))


if __name__ == '__main__':
    raise SystemExit(main())
