"""Exact Gaussian proposal for a positive sequential template/science update.

The original prior and each template/science likelihood appear once. A Gaussian
flux integral gives a useful proposal; its negative flux support is removed by
analytic orthant weights. This changes sampling efficiency, never the model.
"""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from .scalable_gp import GaussianPosterior, NumericalFailure, _mass_interval, estimate_memory
from .scalable_operators import BlockNoise, DenseNoise, Design
from .transient_inference import Candidate


def conditioned_candidate(candidate: Candidate, flux_sigma: np.ndarray, *, directory: Path,
                          seed: int, draws: int, minimum_accepted: int = 512,
                          other_retained_bytes: int = 0) -> Candidate:
    """Draw positive static parameters after integrating untruncated science flux.

    Proposal q(theta) is the Gaussian joint template/science posterior with
    f~N(0,sigma²) integrated out, rejected at theta<0. Remaining importance weight
    is product Phi(mu_f/sd_f). The evidence ratio includes Gaussian joint/template
    evidence, static orthant mass ratio and 2**epochs. Candidate weight already
    contains template evidence, so the ratio prevents double counting it.

    The proposal budget is fixed in advance; no retries, clipping or adaptation.
    Observation covariance storage follows Stage 5, never a dense host Hessian.
    """
    if candidate.static_chunks or not 512 <= draws <= 262144 or minimum_accepted < 512:
        raise ValueError('Fresh candidate, bounded proposals and >=512 static draws required')
    directory.mkdir(parents=True, exist_ok=False)
    t, s, prior = candidate.template.data, candidate.science, candidate.template.gaussian.prior
    sigma = np.asarray(flux_sigma)
    d = candidate.flux_columns
    if sigma.shape != (d.shape[1],) or not np.isfinite(sigma).all() or np.any(sigma <= 0):
        raise ValueError('One positive finite half-normal scale per epoch required')
    n, m = len(t.y),len(s.y)
    retained = other_retained_bytes+candidate.template.gaussian.memory['peak_bytes']
    prior.budget.guard(retained+8*8*m*m, 'Sequential noise proposal')
    if draws*prior.size*8 > prior.budget.disk_bytes:
        raise MemoryError('Sequential static draw disk budget exceeded')
    noise = DenseNoise(s.noise.action(np.eye(m))+(d*sigma**2)@d.T)
    design = Design((n+m, prior.size),lambda x:np.concatenate([t.design.forward(x),s.design.forward(x)]),
                    lambda x:t.design.adjoint(x[:n])+s.design.adjoint(x[n:]),
                    provenance='one template and one science likelihood; '+t.design.provenance+'; '+s.design.provenance,
                    storage_bytes=t.design.storage_bytes+s.design.storage_bytes)
    joint = replace(s,y=np.r_[t.y,s.y],noise=BlockNoise((t.noise,noise)),design=design,
                    exposure_ids=t.exposure_ids+s.exposure_ids,verified=False)
    prior.budget.guard(retained+estimate_memory(joint,prior)['peak_bytes'],
                       'Retained template and sequential proposal')
    proposal = GaussianPosterior(joint,prior)
    rng = np.random.default_rng(seed)
    paths, accepted = [],0
    for start in range(0,draws,prior.budget.batch_size):
        x = proposal.sample(rng,min(prior.budget.batch_size,draws-start))
        x = x[:,np.all(x >= 0,axis=0)]
        if x.shape[1]:
            path = directory/f'draws-{start:08d}.npy'
            np.save(path,x,allow_pickle=False); paths.append(path); accepted += x.shape[1]
    report = dict(seed=seed,proposals=draws,accepted=accepted,static_mass95=_mass_interval(accepted,draws),
                  gaussian_log_evidence_ratio=proposal.log_evidence-candidate.template.gaussian.log_evidence,
                  maximum_solve_residual=proposal.maximum_solve_residual,
                  solve_residual_history=proposal.residual_history,operator_counts=proposal.data.design.counts,
                  estimated_memory=proposal.memory,method='IID joint-Gaussian static proposal; exact positive flux orthant weights')
    (directory/'diagnostics.json').write_text(json.dumps(report,indent=2)+'\n')
    if accepted < minimum_accepted:
        raise NumericalFailure('Sequential static positive mass unresolved',report)
    template_mass = candidate.template.diagnostics['accepted']/candidate.template.diagnostics['proposals']
    offset = report['gaussian_log_evidence_ratio']+np.log(accepted/draws/template_mass)+d.shape[1]*np.log(2)
    return replace(candidate,static_chunks=tuple(paths),proposal_count=accepted,
                   proposal_log_evidence=float(offset),proposal_diagnostics=report)
