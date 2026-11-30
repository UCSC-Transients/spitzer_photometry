#!/usr/bin/env python3
"""Stage 1 worker protocol for an identical Stage 6 consumer on base/head cores.

The base has no transient API. Both sides therefore load the same new consumer
and use the selected repository's existing native/static engine. This is an
end-to-end cost and dependency-regression comparison, not a speedup over a
previously available Stage 6 implementation. No existing production file is copied.
"""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
import traceback


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,required=True)
    parser.add_argument('--mode',choices=('cold','warm'),required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--arrays-output',type=Path,required=True)
    args = parser.parse_args()
    spec = json.loads((args.output.parent/'stage6-config.json').read_text())
    sys.path.insert(0,str(args.repo))
    import src
    src.__path__.append(str(Path(spec['consumer_repo'])/'src'))
    import numpy as np
    from src.stage4_validation import synthetic_host_context
    from src.stage6_validation import injection
    from src.transient_campaign import infer_campaign
    import src.scalable_gp as core
    def run(label: str):
        start = time.perf_counter()
        b,truth,images = injection(seed=61001,flux=.0003)
        with synthetic_host_context():
            fit = infer_campaign(b.frames,b.reference,b.shape,b.host_xy,b.stars,b.nucleus,b.hypotheses,b.geometry,
                                 heldout_ids=b.heldout_ids,flux_prior_sigma_jy=np.array([.003]),
                                 output_dir=args.output.parent/(args.output.stem+'-'+label),seed=161001,
                                 draws=spec['draws'],frozen_model_id=spec['consumer_sha256'],predictive_simulations=512)
        return time.perf_counter()-start,fit,images
    record = dict(mode=args.mode,config=spec,threads=1,calibration='synthetic only',
                  core_file=core.__file__,core_sha256=hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest(),
                  head=subprocess.check_output(['git','-C',str(args.repo),'rev-parse','HEAD'],text=True).strip(),
                  comparison='identical new consumer on base/head static engines; no previous transient baseline',
                  cache_protocol='warm imports/allocator after one complete discarded run; all data/operators/fits/products rebuilt')
    start = time.perf_counter()
    try:
        if args.mode == 'warm':
            run('warmup')
        seconds,fit,images = run('measured')
        arrays = dict(flux=fit.mean,covariance=fit.covariance,position=fit.position_mean,
                      position_covariance=fit.position_covariance,model_weights=np.array(fit.diagnostics['candidate_weights']),
                      upper95=np.array([fit.quantile(.95,0)]))
        with np.load(args.output.parent/(args.output.stem+'-measured')/'heldout.npz') as heldout:
            arrays.update(heldout_mean=heldout['mean'],heldout_covariance=heldout['covariance'])
        np.savez_compressed(args.arrays_output,**arrays)
        digest = hashlib.sha256()
        for name,value in sorted(images.items()):
            digest.update(name.encode()); digest.update(value.tobytes())
        record.update(status='completed',wall_seconds=seconds,input_sha256=digest.hexdigest(),
                      numerical=fit.mean.tolist(),numerical_arrays=dict(file=args.arrays_output.name,
                      sha256=hashlib.sha256(args.arrays_output.read_bytes()).hexdigest(),keys=list(arrays)),
                      minimum_ess=min(c['ess'] for c in fit.diagnostics['candidates']),
                      minimum_accepted=min(c['template_draws'] for c in fit.diagnostics['candidates']))
    except Exception as error:
        record.update(status='failed',wall_seconds=time.perf_counter()-start,error=str(error),traceback=traceback.format_exc(),
                      diagnostics=getattr(error,'diagnostics',{}))
    record['peak_memory_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform == 'darwin' else 1024)
    record['rss_budget_bytes'] = 2**30
    record['rss_within_budget'] = record['peak_memory_bytes'] <= 2**30
    args.output.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
