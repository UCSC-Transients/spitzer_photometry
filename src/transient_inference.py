"""Single-band positive transient inference conditional on positive templates.

For each saved static draw, integrate independent half-normal epoch flux priors
analytically. Importance weights update the *joint* static/flux posterior, retaining
static correlations and between-model/geometry uncertainty. The template density
is never counted a second time. An optional joint-Gaussian proposal avoids
template-only importance collapse without changing that posterior. Low ESS is a numerical failure, not a narrow
interval. All geometry/structural alternatives and priors must be frozen before
science fitting. This is an opt-in API; no production default is changed.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import brentq
from scipy.special import log_ndtr, logsumexp, ndtri_exp
from numpy.polynomial.hermite import hermgauss

from .isolated_astrometry import _freeze
from .scalable_gp import NumericalFailure, PositivePosterior
from .scalable_operators import OperatorData


@dataclass(frozen=True)
class Epochs:
    """One parameter per bounded-span epoch; templates map to -1 exactly."""
    exposure_ids: tuple[str, ...]
    index: np.ndarray
    spans_mjd: np.ndarray
    ambiguous_candidates: tuple[tuple[str, ...], ...]


def group_epochs(exposure_ids: tuple[str, ...], start_mjd: np.ndarray,
                 end_mjd: np.ndarray, templates: np.ndarray) -> Epochs:
    """Greedy chronological groups with total exposure span <=1 day.

    Input endpoints use one declared common time scale, normally UTC MJD. Include
    exposure durations. A candidate addition exceeding one and below two days is
    flagged and split, including chained exposures. Exactly two days is split
    without the ambiguous-span flag. No floating tolerance expands one day.
    """
    start, end = np.asarray(start_mjd, float), np.asarray(end_mjd, float)
    template = np.asarray(templates)
    n = len(exposure_ids)
    if (not n or len(set(exposure_ids)) != n or not all(exposure_ids)
            or start.shape != (n,) or end.shape != (n,) or template.shape != (n,)
            or template.dtype != np.dtype(bool) or not np.isfinite([start, end]).all()
            or np.any(end < start) or np.any(end-start > 1)):
        raise ValueError('Unique IDs, finite ordered <=1-day intervals and boolean template flags required')
    index = np.full(n, -1, dtype=np.int64)
    groups: list[list[int]] = []
    spans: list[list[float]] = []
    flags: list[tuple[str, ...]] = []
    for i in np.argsort(start, kind='stable'):
        if template[i]:
            continue
        if groups and max(spans[-1][1], end[i])-spans[-1][0] <= 1:
            groups[-1].append(int(i)); spans[-1][1] = max(spans[-1][1], float(end[i]))
        else:
            if groups and 1 < max(spans[-1][1], end[i])-spans[-1][0] < 2:
                flags.append(tuple(exposure_ids[j] for j in groups[-1]+[int(i)]))
            groups.append([int(i)]); spans.append([float(start[i]), float(end[i])])
        index[i] = len(groups)-1
    index.setflags(write=False)
    return Epochs(exposure_ids, index, _freeze(np.asarray(spans).reshape(-1, 2)), tuple(flags))


def gaussian_geometry_nodes(mean: np.ndarray, covariance: np.ndarray,
                            order: int = 3, *, maximum_nodes: int = 729) -> tuple[np.ndarray, np.ndarray]:
    """Positive Gauss-Hermite nodes for an externally calibrated Gaussian prior.

    Coordinates may combine shared sky position and independent registration
    modes in a fixed reference-frame gauge. Zero covariance is fixed geometry.
    Callers must compare orders and retain unresolved quadrature error. No tiny
    positive eigenvalue is discarded and no covariance jitter is added.
    """
    m, c = np.asarray(mean, float), np.asarray(covariance, float)
    if (m.ndim != 1 or not len(m) or c.shape != (len(m), len(m))
            or not np.isfinite(m).all() or not np.isfinite(c).all()
            or not np.allclose(c, c.T, rtol=1e-12, atol=0)
            or type(order) is not int or order < 2):
        raise ValueError('Finite geometry mean, symmetric covariance and order >=2 required')
    values, vectors = np.linalg.eigh(c)
    if np.any(values < 0):
        raise ValueError('Geometry covariance must be positive semidefinite')
    positive = values > 0
    rank = int(positive.sum())
    if order**rank > maximum_nodes:
        raise MemoryError('Geometry quadrature exceeds declared node budget')
    if not rank:
        return _freeze(m[None]), _freeze(np.ones(1))
    x, w = hermgauss(order)
    grid = np.indices((order,)*rank).reshape(rank, -1)
    root = vectors[:, positive]*np.sqrt(values[positive])
    points = m[:, None]+root@(np.sqrt(2)*x[grid])
    weights = np.prod(w[grid]/np.sqrt(np.pi), axis=0)
    return _freeze(points.T), _freeze(weights/weights.sum())


@dataclass(frozen=True)
class Candidate:
    """One template-conditioned structural/geometry hypothesis.

    ``weight`` is its probability *after templates*, including a proper prior on
    shared position/registration nodes. Never add template evidence again here.
    All candidates must use the same science likelihood pixels/noise/calibration.
    Flux columns are native Jy responses, disjoint by epoch; off-diagonal epoch
    precision from correlated cross-epoch noise is explicitly unsupported.
    """
    template: PositivePosterior
    science: OperatorData
    flux_columns: np.ndarray
    position_xy: np.ndarray
    weight: float
    label: str
    geometry_provenance: str
    static_chunks: tuple[Path, ...] = ()
    proposal_count: int = 0
    proposal_log_evidence: float | None = None
    proposal_diagnostics: dict | None = None

    def batches(self):
        """Static draws from the declared template or science-conditioned proposal."""
        if self.static_chunks:
            for path in self.static_chunks:
                yield np.load(path, allow_pickle=False)
        else:
            yield from self.template.batches()

    @property
    def count(self) -> int:
        return self.proposal_count if self.static_chunks else int(self.template.diagnostics['accepted'])

    def __post_init__(self) -> None:
        self.template.check_prediction(self.science)
        d, p = _freeze(self.flux_columns), _freeze(self.position_xy)
        if (self.science.partition != 'science' or d.ndim != 2
                or d.shape[0] != len(self.science.y) or not d.shape[1]
                or not np.isfinite(d).all() or np.any(d < 0) or np.any(d.sum(axis=0) <= 0)
                or np.any(np.count_nonzero(d, axis=1) > 1)
                or p.shape != (2,) or not np.isfinite(p).all()
                or not np.isfinite(self.weight) or self.weight <= 0
                or not self.label or not self.geometry_provenance):
            raise ValueError('Science-only pixels, physical epoch columns and proper geometry weights required')
        object.__setattr__(self, 'flux_columns', d)
        object.__setattr__(self, 'position_xy', p)


def _positive_moments(mu: np.ndarray, variance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Truncated-normal moments, with an explicit extreme-tail precision guard."""
    sd = np.sqrt(variance)
    z = mu/sd
    if np.any(z < -30) or not np.isfinite(z).all():
        raise NumericalFailure('Unresolved extreme negative flux tail', dict(minimum_z=float(np.min(z))))
    mills = np.exp(-.5*z*z-.5*np.log(2*np.pi)-log_ndtr(z))
    mean = mu+sd*mills
    var = variance*(1-mills*(mills+z))
    if not np.isfinite(mean).all() or np.any(mean <= 0) or np.any(var <= 0):
        raise NumericalFailure('Unresolved truncated flux moments; no clipping', {})
    return mean, var


@dataclass
class TransientPosterior:
    """Mixture of conditional truncated Gaussians and weighted static draws.

    Rows correspond to independent original template draws, not new independent
    trials. Quantiles integrate the conditional flux density without resampling.
    Covariance contains both conditional variance and covariance of conditional
    means, including correlations across epochs, shared position and models.
    """
    candidates: tuple[Candidate, ...]
    weights: tuple[np.ndarray, ...]
    mu: tuple[np.ndarray, ...]
    variance: tuple[np.ndarray, ...]
    conditional_mean: tuple[np.ndarray, ...]
    conditional_variance: tuple[np.ndarray, ...]
    mean: np.ndarray
    covariance: np.ndarray
    position_mean: np.ndarray
    position_covariance: np.ndarray
    diagnostics: dict[str, Any]

    def quantile(self, probability: float, epoch: int) -> float:
        """Marginal posterior flux quantile in Jy; exact boundary is zero."""
        if not 0 <= probability < 1 or not 0 <= epoch < len(self.mean):
            raise ValueError('Probability in [0,1) and existing epoch required')
        if probability == 0:
            return 0.
        def cdf(value: float) -> float:
            total = 0.
            for w, mu, v in zip(self.weights, self.mu, self.variance):
                z = mu[:, epoch]/np.sqrt(v[epoch])
                log_ratio = log_ndtr(z-value/np.sqrt(v[epoch]))-log_ndtr(z)
                total += float(w@(-np.expm1(log_ratio)))
            return total
        upper = max(float(np.max(m[:, epoch])+12*np.sqrt(v[epoch]))
                    for m, v in zip(self.mu, self.variance))
        upper = max(upper, float(self.mean[epoch]+12*np.sqrt(self.covariance[epoch, epoch])))
        for _ in range(20):
            if cdf(upper) >= probability:
                return float(brentq(lambda x: cdf(x)-probability, 0., upper,
                                    xtol=max(upper*1e-12, np.finfo(float).tiny), rtol=1e-12))
            upper *= 2
        raise NumericalFailure('Flux quantile could not be bracketed', {})

    def products(self, epochs: Epochs) -> dict[str, Any]:
        """Unique-epoch light curve and non-independent per-exposure references."""
        if len(epochs.spans_mjd) != len(self.mean):
            raise ValueError('Epoch layout does not match inferred flux vector')
        rows = [dict(epoch=i, start_mjd=float(span[0]), end_mjd=float(span[1]),
                     mean_jy=float(self.mean[i]), median_jy=self.quantile(.5, i),
                     central95_jy=[self.quantile(.025, i), self.quantile(.975, i)],
                     upper95_jy=self.quantile(.95, i)) for i, span in enumerate(epochs.spans_mjd)]
        bcd = [dict(exposure_id=name, epoch=int(e), flux_jy=0. if e < 0 else rows[e]['mean_jy'],
                    independent_measurement=False, template=bool(e < 0))
               for name, e in zip(epochs.exposure_ids, epochs.index)]
        return dict(epochs=rows, exposures=bcd, covariance_jy2=self.covariance.tolist(),
                    shared_position_xy=self.position_mean.tolist(), position_covariance=self.position_covariance.tolist(),
                    ambiguous_candidates=epochs.ambiguous_candidates,
                    interpretation='Bayesian continuous-positive prior; central credible intervals and one-sided 95% upper limits',
                    boundary='Central intervals exclude exact zero; zero is included in [0, upper95] with 100% frequency, not 95% detection coverage.',
                    science_promotion_approved=False, diagnostics=self.diagnostics)


def fit_transient(candidates: tuple[Candidate, ...], flux_prior_sigma: np.ndarray, *,
                  minimum_ess: int = 256, minimum_ess_fraction: float = .01,
                  memory_bytes: int = 256*2**20) -> TransientPosterior:
    """Sequential positive-template importance update with analytic flux integrals.

    ``flux_prior_sigma`` declares proper half-normal SDs (Jy) per epoch before
    looking at science. Counts/ESS thresholds are fixed before the run. Every
    candidate must meet the ESS bound; unresolved alternatives cannot be dropped
    to obtain a pass. This conservative rule includes low-probability candidates.
    The Gaussian integral requires diagonal epoch precision, checked explicitly.
    """
    if not candidates or minimum_ess < 2 or not 0 < minimum_ess_fraction <= 1:
        raise ValueError('Candidates and positive ESS bounds required')
    sigma = np.asarray(flux_prior_sigma, float)
    epochs = candidates[0].flux_columns.shape[1]
    if sigma.shape != (epochs,) or not np.isfinite(sigma).all() or np.any(sigma <= 0):
        raise ValueError('One proper positive half-normal scale per epoch required')
    reference = candidates[0].science.likelihood_digest()
    if (len({c.label for c in candidates}) != len(candidates)
            or any(c.template.data.likelihood_digest() != candidates[0].template.data.likelihood_digest()
                   for c in candidates)):
        raise ValueError('Unique candidate labels and identical template likelihoods required')
    if any(c.science.likelihood_digest() != reference or c.flux_columns.shape[1] != epochs for c in candidates):
        raise ValueError('Model comparison must use identical science pixels/noise/gauge and epochs')
    required = sum(8*c.count*(6*epochs+3) for c in candidates)
    required += max(8*len(c.science.y)*c.template.gaussian.prior.budget.batch_size*6 for c in candidates)
    if required > memory_bytes:
        raise MemoryError('Transient importance arrays exceed declared memory budget')
    logs, means, variances, positive_means, positive_vars, reports = [], [], [], [], [], []
    masses = np.array([c.weight for c in candidates]); masses /= masses.sum()
    for candidate, mass in zip(candidates, masses):
        data, d = candidate.science, candidate.flux_columns
        ni_d = data.noise.solve(d)
        gram = d.T@ni_d
        scaled = gram/np.sqrt(np.outer(np.diag(gram), np.diag(gram)))
        if np.max(np.abs(scaled-np.eye(epochs))) > 1e-12:
            raise ValueError('Correlated cross-epoch flux precision requires joint flux integration')
        variance = 1/(np.diag(gram)+1/sigma**2)
        local_mu, local_log = [], []
        for theta in candidate.batches():
            residual = data.y[:, None]-data.design.forward(theta)
            score = ni_d.T@residual
            mu = variance[:, None]*score
            log_likelihood = -.5*(np.sum(residual*data.noise.solve(residual), axis=0)
                                  +data.noise.logdet+len(data.y)*np.log(2*np.pi))
            log_integral = np.sum(np.log(2)+.5*np.log(variance[:, None]/sigma[:, None]**2)
                                  +.5*mu*score+log_ndtr(mu/np.sqrt(variance[:, None])), axis=0)
            local_mu.append(mu.T)
            local_log.append(log_likelihood+log_integral if candidate.proposal_log_evidence is None else
                             np.sum(log_ndtr(mu/np.sqrt(variance[:, None])), axis=0))
        mu, log = np.concatenate(local_mu), np.concatenate(local_log)
        if len(mu) != candidate.count or not np.isfinite(log).all():
            raise NumericalFailure('Template draw count or conditional likelihood invalid', {})
        local_weights = np.exp(log-logsumexp(log))
        ess = float(1/(local_weights@local_weights))
        report = dict(label=candidate.label, template_draws=len(log), ess=ess,
                      log_science_evidence=float(logsumexp(log)-np.log(len(log))),
                      relative_evidence_mc_se=float(np.sqrt(max(0., len(log)/ess-1)/len(log))),
                      maximum_template_weight=float(local_weights.max()))
        reports.append(report)
        report['proposal'] = candidate.proposal_diagnostics
        if ess < max(minimum_ess, minimum_ess_fraction*len(log)):
            raise NumericalFailure('Sequential posterior ESS unresolved; no flux interval emitted', dict(candidates=reports))
        pm, pv = _positive_moments(mu, variance)
        means.append(mu); variances.append(variance); positive_means.append(pm); positive_vars.append(pv)
        offset = candidate.proposal_log_evidence or 0.
        report['log_science_evidence'] += offset
        logs.append(log+offset+np.log(mass)-np.log(len(log)))
    normalization = logsumexp(np.concatenate(logs))
    weights = tuple(np.exp(log-normalization) for log in logs)
    mean = sum(w@m for w, m in zip(weights, positive_means))
    within = sum(np.diag(w@v) for w, v in zip(weights, positive_vars))
    between = sum((m-mean).T@(w[:, None]*(m-mean)) for w, m in zip(weights, positive_means))
    covariance = within+between
    mean_mc_se = np.sqrt(sum(np.sum(w[:,None]**2*(m-mean)**2,axis=0) for w,m in zip(weights,positive_means)))
    candidate_mass = np.array([w.sum() for w in weights])
    positions = np.array([c.position_xy for c in candidates])
    position_mean = candidate_mass@positions
    position_covariance = (positions-position_mean).T@(candidate_mass[:, None]*(positions-position_mean))
    flux_position_covariance = sum(np.outer(w@(m-mean),p-position_mean)
                                   for w,m,p in zip(weights,positive_means,positions))
    diagnostics = dict(candidates=reports, candidate_weights=candidate_mass.tolist(),
                       log_science_evidence=float(normalization), minimum_ess=minimum_ess,
                       minimum_ess_fraction=minimum_ess_fraction, estimated_arrays_bytes=required,
                       flux_prior_sigma_jy=sigma.tolist(), conditional_variance=within.tolist(),
                       static_geometry_model_variance=between.tolist(),
                       conditional_flux_mean_mc_se_jy=mean_mc_se.tolist(),
                       mc_se_scope='proposal integration only; template model-evidence bounds reported separately by campaign',
                       flux_position_covariance_jy_pixel=flux_position_covariance.tolist(),
                       geometry_provenance=[c.geometry_provenance for c in candidates],
                       template_exposure_ids=[c.template.data.exposure_ids for c in candidates],
                       science_exposure_ids=candidates[0].science.exposure_ids,
                       method='Rao-Blackwellized importance integration of positive template posterior; templates used once',
                       science_promotion_approved=False)
    return TransientPosterior(candidates, weights, tuple(means), tuple(variances),
                              tuple(positive_means), tuple(positive_vars), mean, covariance,
                              position_mean, position_covariance, diagnostics)


def heldout_predictive(posterior: TransientPosterior, data: tuple[OperatorData, ...],
                       columns: tuple[np.ndarray, ...], *, seed: int, simulations: int = 512,
                       memory_bytes: int = 256*2**20) -> dict[str, Any]:
    """Full held-out predictive covariance and non-Gaussian simulation diagnostics.

    Provide one matching geometry/model design per candidate and columns mapping
    held-out BCDs to existing epoch parameters. Whiten with measurement *plus*
    predictive covariance, and compare discrepancy to draws of that predictive
    distribution. Training residuals are never assumed to have unit variance.
    """
    if len(data) != len(posterior.candidates) or len(columns) != len(data) or simulations < 32:
        raise ValueError('One held-out design per candidate and >=32 simulations required')
    n = len(data[0].y)
    if 8*(6*n*n+3*n*simulations) > memory_bytes:
        raise MemoryError('Held-out covariance/simulation exceeds declared memory budget')
    if any(x.likelihood_digest() != data[0].likelihood_digest() for x in data):
        raise ValueError('Held-out likelihoods must use identical data and noise')
    means, second = np.zeros(n), np.zeros((n, n))
    rng = np.random.default_rng(seed)
    choices = rng.choice(len(data), size=simulations, p=np.array([w.sum() for w in posterior.weights]))
    simulated = np.empty((n, simulations))
    for k, (candidate, future, d) in enumerate(zip(posterior.candidates, data, columns)):
        candidate.template.check_prediction(future)
        if set(future.exposure_ids)&set(candidate.science.exposure_ids):
            raise ValueError('Held-out exposures overlap fitted science')
        d = np.asarray(d, float)
        if d.shape != (n, len(posterior.mean)) or not np.isfinite(d).all() or np.any(d < 0):
            raise ValueError('Invalid held-out epoch columns')
        # Save only n x samples, with an explicit cap; static host draws stay on disk.
        accepted = len(posterior.weights[k])
        if 8*(6*n*n+3*n*simulations+n*accepted) > memory_bytes:
            raise MemoryError('Held-out draw predictions exceed memory budget')
        prediction = np.concatenate([future.design.forward(theta) for theta in candidate.batches()], axis=1)
        conditional = prediction+d@posterior.conditional_mean[k].T
        w = posterior.weights[k]
        means += conditional@w
        second += (conditional*w)@conditional.T+d@np.diag(w@posterior.conditional_variance[k])@d.T
        slots = np.flatnonzero(choices == k)
        ids = rng.choice(accepted, size=len(slots), p=w/w.sum())
        mu, sd = posterior.mu[k][ids], np.sqrt(posterior.variance[k])
        flux = mu-sd*ndtri_exp(log_ndtr(mu/sd)+np.log1p(-rng.random(mu.shape)))
        simulated[:, slots] = prediction[:, ids]+d@flux.T+future.noise.sample(rng, len(slots))
    covariance = second-np.outer(means, means)+data[0].noise.action(np.eye(n))
    covariance = (covariance+covariance.T)/2
    try:
        root = np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as exc:
        raise NumericalFailure('Held-out predictive covariance unresolved; no jitter', {}) from exc
    whitened = solve_triangular(root, data[0].y-means, lower=True)
    simulated_whitened = solve_triangular(root, simulated-means[:, None], lower=True)
    discrepancy = float(whitened@whitened)
    reference = np.sum(simulated_whitened**2, axis=0)
    return dict(mean=means, covariance=covariance, residual=data[0].y-means,
                whitened_residual=whitened, predictive_discrepancies=reference,
                simulated_whitened_residual=simulated_whitened,
                observed_discrepancy=discrepancy, tail_fraction=float((1+np.sum(reference >= discrepancy))/(simulations+1)),
                simulation_seed=seed, simulations=simulations,
                interpretation='held-out posterior predictive discrepancy; not training reduced chi-square')


def save_products(directory: Path, posterior: TransientPosterior, epochs: Epochs,
                  provenance: dict[str, Any]) -> None:
    """Persist light curve, covariance, mixture arrays and checksummed run manifest."""
    directory.mkdir(parents=True, exist_ok=False)
    (directory/'light-curve.json').write_text(json.dumps(posterior.products(epochs), indent=2, allow_nan=False)+'\n')
    arrays: dict[str, np.ndarray] = dict(flux_mean=posterior.mean, flux_covariance=posterior.covariance)
    for i, (w, m, v) in enumerate(zip(posterior.weights, posterior.mu, posterior.variance)):
        arrays.update({f'weights_{i}':w, f'conditional_mu_{i}':m, f'conditional_variance_{i}':v})
    np.savez_compressed(directory/'posterior.npz', **arrays)
    manifest = dict(provenance=provenance, science_promotion_approved=False,
                    files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.iterdir() if p.is_file()})
    (directory/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
