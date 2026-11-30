"""Opt-in single-band campaign API: frozen static models and geometry mixtures."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import hashlib
import json
import time

import numpy as np
from astropy.wcs import WCS

from .isolated_astrometry import _frame_identity, _freeze, star_response
from .scalable_gp import Budget, GridPrior, NumericalFailure, estimate_memory, fit_positive, model_weights
from .transient_inference import Candidate, Epochs, TransientPosterior, fit_transient, group_epochs, heldout_predictive, save_products
from .transient_native import Exposure, likelihood_identifiability, native_data
from .transient_proposal import conditioned_candidate


@dataclass(frozen=True)
class StaticHypothesis:
    """A template-selected GP/nuclear hypothesis, fixed before held-out testing."""
    label: str
    scale_arcsec: float
    amplitude_jy: float
    host_mean_jy: float
    source_prior_sigma_jy: float
    weight: float = 1.
    nucleus_profile: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        values = [self.scale_arcsec, self.amplitude_jy, self.host_mean_jy,
                  self.source_prior_sigma_jy, self.weight]
        if not self.label or not np.isfinite(values).all() or np.any(np.array(values) <= 0):
            raise ValueError('Named static hypothesis with positive finite scales and mass required')


@dataclass(frozen=True)
class Geometry:
    """Joint sky-position/registration prior node from independent calibration.

    ``registration_xy`` maps every exposure ID to a native detector translation;
    the named ``gauge_exposure`` is fixed at zero. Include correlations through
    joint nodes, not independent per-exposure error-bar inflation. Weights refer
    to the joint prior before templates. Provenance must identify disjoint or
    external calibration pixels; a nuclear-residual recentering is not calibration.
    """
    position_xy: np.ndarray
    registration_xy: tuple[tuple[str, tuple[float, float]], ...]
    weight: float
    gauge_exposure: str
    provenance: str
    stars_xy: np.ndarray | None = None
    nucleus_xy: np.ndarray | None = None

    def __post_init__(self) -> None:
        shifts = dict(self.registration_xy)
        if (len(shifts) != len(self.registration_xy) or self.gauge_exposure not in shifts
                or np.any(shifts[self.gauge_exposure]) or not self.provenance
                or not np.isfinite(self.weight) or self.weight <= 0
                or np.shape(self.position_xy) != (2,) or not np.isfinite(self.position_xy).all()
                or any(np.shape(v) != (2,) or not np.isfinite(v).all() for v in shifts.values())):
            raise ValueError('Finite geometry, positive mass, unique exposure shifts and fixed zero gauge required')
        object.__setattr__(self, 'position_xy', _freeze(self.position_xy))
        for name in ('stars_xy','nucleus_xy'):
            value = getattr(self,name)
            if value is not None:
                if not np.isfinite(value).all() or (name == 'nucleus_xy' and np.shape(value) != (2,)):
                    raise ValueError('Finite conditional source centroids required')
                object.__setattr__(self,name,_freeze(value))


def _columns(frames: tuple[Exposure, ...], reference: WCS, position: np.ndarray, epochs: Epochs) -> np.ndarray:
    """Render native point flux once per exposure in its one-day parameter column."""
    lookup = dict(zip(epochs.exposure_ids, epochs.index))
    out = []
    for f in frames:
        d = np.zeros((int(f.image.valid.sum()), len(epochs.spans_mjd)))
        if not f.is_template:
            d[:, lookup[f.exposure_id]] = star_response(f.image, reference, position, f.registration_xy)[f.image.valid]
        out.append(d)
    return np.concatenate(out)


def component_moments(posterior: TransientPosterior, static_indices: np.ndarray) -> dict:
    """Joint selected static/epoch covariance, including host-to-transient leakage."""
    idx = np.asarray(static_indices, dtype=int)
    dimension = len(idx)+len(posterior.mean)
    mean, second = np.zeros(dimension), np.zeros((dimension, dimension))
    for k, candidate in enumerate(posterior.candidates):
        offset = 0
        for theta in candidate.batches():
            count = theta.shape[1]; sl = slice(offset, offset+count)
            x = np.column_stack([theta[idx].T, posterior.conditional_mean[k][sl]])
            w = posterior.weights[k][sl]
            mean += w@x; second += x.T@(w[:, None]*x)
            offset += count
        second[len(idx):,len(idx):] += np.diag(posterior.weights[k]@posterior.conditional_variance[k])
    covariance = second-np.outer(mean,mean)
    sd = np.sqrt(np.diag(covariance))
    return dict(static_indices=idx.tolist(), mean=mean.tolist(), covariance=covariance.tolist(),
                correlation=(covariance/np.outer(sd,sd)).tolist())


def infer_campaign(frames: tuple[Exposure, ...], reference: WCS, scene_shape: tuple[int,int],
                   host_xy_arcsec: np.ndarray, stars_xy: np.ndarray, nucleus_xy: np.ndarray,
                   hypotheses: tuple[StaticHypothesis, ...], geometry: tuple[Geometry, ...], *,
                   heldout_ids: tuple[str, ...], flux_prior_sigma_jy: np.ndarray,
                   output_dir: Path, seed: int, draws: int = 8192,
                   minimum_ess: int = 256, budget: Budget | None = None,
                   frozen_model_id: str, predictive_simulations: int = 512) -> TransientPosterior:
    """Infer a light curve and shared position using verified templates exactly once.

    ``frames`` contain calibrated native pixels (Jy/native pixel) and UTC MJD
    endpoints. ``hypotheses`` and ``geometry`` are a predeclared discrete model;
    continuous geometry accuracy must be assessed by refining its nodes. Real
    instrument calibration is required in real-data runs, with no synthetic
    fallback. All artifacts are written under a new caller-owned output directory.
    A failure record survives any inference failure. No failed posterior produces
    a light curve. Template-poor null modes and unavailable diagnostics are labeled.
    """
    output_dir.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    if not frozen_model_id or not hypotheses or not geometry:
        raise ValueError('Frozen model identity and nonempty model/geometry alternatives required')
    if len({h.label for h in hypotheses}) != len(hypotheses) or len({g.gauge_exposure for g in geometry}) != 1:
        raise ValueError('Unique model labels and one shared registration gauge required')
    budget = budget or Budget(batch_size=128)
    ids = tuple(f.exposure_id for f in frames)
    epoch = group_epochs(ids, np.array([f.start_mjd for f in frames]), np.array([f.end_mjd for f in frames]),
                         np.array([f.is_template for f in frames]))
    checksum = hashlib.sha256(repr((ids, frozen_model_id)).encode())
    for frame in frames:
        for a in (frame.image.data, frame.image.sigma, frame.image.valid):
            checksum.update(a.tobytes())
        checksum.update(repr(_frame_identity(frame.image)).encode())
        checksum.update(repr((frame.start_mjd, frame.end_mjd, frame.is_template,
                              frame.background, frame.background_sigma, frame.provenance)).encode())
    manifest = dict(seed=seed, proposals=draws, minimum_static_accepted=512, minimum_ess=minimum_ess,
                    frozen_model_id=frozen_model_id, inputs_sha256=checksum.hexdigest(),
                    exposure_ids=ids, heldout_ids=heldout_ids, hypotheses=[h.__dict__ for h in hypotheses],
                    frame_identities=[_frame_identity(f.image) for f in frames],
                    reference_wcs=reference.to_header(relax=True).tostring(), scene_shape=scene_shape,
                    host_xy_arcsec=np.asarray(host_xy_arcsec).tolist(), stars_xy=np.asarray(stars_xy).tolist(),
                    nucleus_xy=np.asarray(nucleus_xy).tolist(),
                    geometry=[dict(position_xy=g.position_xy.tolist(), registrations=g.registration_xy,
                                   weight=g.weight, gauge=g.gauge_exposure, provenance=g.provenance,
                                   stars_xy=None if g.stars_xy is None else g.stars_xy.tolist(),
                                   nucleus_xy=None if g.nucleus_xy is None else g.nucleus_xy.tolist()) for g in geometry],
                    prior=dict(flux_sigma_jy=np.asarray(flux_prior_sigma_jy).tolist()),
                    science_promotion_approved=False)
    (output_dir/'run-start.json').write_text(json.dumps(manifest, indent=2)+'\n')
    try:
        if not any(f.is_template for f in frames):
            raise NumericalFailure('Non-identifiable absolute transient flux without verified templates', dict(identifiable=False))
        if not set(heldout_ids) <= set(ids) or len(set(heldout_ids)) != len(heldout_ids):
            raise ValueError('Held-out IDs must be unique members of the campaign')
        if any(f.is_template and f.exposure_id in heldout_ids for f in frames):
            raise ValueError('Held-out science IDs cannot silently remove training templates')
        cached: dict = {}
        candidates, heldout_data, heldout_columns, priors, fits, diagnostics = [], [], [], [], [], []
        for model_index, hypothesis in enumerate(hypotheses):
            if not np.isfinite(hypothesis.weight) or hypothesis.weight <= 0:
                raise ValueError('Every frozen static candidate needs positive prior mass')
            for geometry_index, node in enumerate(geometry):
                shifts = dict(node.registration_xy)
                if set(shifts) != set(ids):
                    raise ValueError('Every geometry node must map all exposures in one gauge')
                registered = tuple(replace(f, registration_xy=np.array(shifts[f.exposure_id])) for f in frames)
                template_frames = tuple(f for f in registered if f.is_template)
                science_frames = tuple(f for f in registered if not f.is_template and f.exposure_id not in heldout_ids)
                future_frames = tuple(f for f in registered if f.exposure_id in heldout_ids)
                conditional_stars = stars_xy if node.stars_xy is None else node.stars_xy
                conditional_nucleus = nucleus_xy if node.nucleus_xy is None else node.nucleus_xy
                if np.shape(conditional_stars) != np.shape(stars_xy):
                    raise ValueError('Geometry node must preserve catalog star identity/layout')
                key = (model_index, repr(node.registration_xy),repr(conditional_stars),repr(conditional_nucleus))
                label = f'{hypothesis.label}-geometry{geometry_index}'
                args = (reference, scene_shape, host_xy_arcsec, conditional_stars, conditional_nucleus, node.position_xy, epoch)
                if key not in cached:
                    templates, _ = native_data(template_frames, *args, partition='train', nucleus_profile=hypothesis.nucleus_profile)
                    science, _ = native_data(science_frames, *args, partition='science', nucleus_profile=hypothesis.nucleus_profile)
                    prior = GridPrior(host_xy_arcsec, scene_shape, scale_arcsec=hypothesis.scale_arcsec,
                                      amplitude=hypothesis.amplitude_jy,
                                      host_mean=np.full(len(host_xy_arcsec), hypothesis.host_mean_jy),
                                      source_count=len(templates.source_names), source_prior_sigma=hypothesis.source_prior_sigma_jy,
                                      budget=budget)
                    budget.guard(sum(v[0].gaussian.memory['peak_bytes'] for v in cached.values())+
                                 estimate_memory(templates,prior)['peak_bytes'], 'Template model/geometry assembly')
                    fit = fit_positive(templates, prior, output_dir=output_dir, seed=seed+1009*model_index,
                                       draws=draws, minimum_accepted=512)
                    budget.guard(sum(v[0].gaussian.memory['peak_bytes'] for v in cached.values())+
                                 fit.gaussian.memory['peak_bytes'], 'Retained geometry/model template fits')
                    future = (native_data(future_frames, *args, partition='heldout', nucleus_profile=hypothesis.nucleus_profile)[0]
                              if future_frames else None)
                    cached[key] = fit, science, future
                fit, science, future = cached[key]
                columns = _columns(science_frames, reference, node.position_xy, epoch)
                diagnostic = likelihood_identifiability(fit.data, science, columns)
                diagnostics.append(dict(label=label, **diagnostic))
                priors.append(hypothesis.weight*node.weight); fits.append(fit)
                candidates.append(Candidate(fit, science, columns, node.position_xy, 1., label, node.provenance))
                if future is not None:
                    heldout_data.append(future); heldout_columns.append(_columns(future_frames, reference, node.position_xy, epoch))
        weighting = model_weights(tuple(fits), np.array(priors))
        candidates = tuple(replace(c, weight=float(w)) for c,w in zip(candidates, weighting['weights']))
        retained = sum(v[0].gaussian.memory['peak_bytes'] for v in cached.values())
        candidates = tuple(conditioned_candidate(c, np.asarray(flux_prior_sigma_jy),
                           directory=output_dir/f'proposal-{i}',seed=seed+7919*(i+1),draws=draws,
                           other_retained_bytes=retained-c.template.gaussian.memory['peak_bytes'])
                           for i,c in enumerate(candidates))
        posterior = fit_transient(candidates, np.asarray(flux_prior_sigma_jy), minimum_ess=minimum_ess,
                                  memory_bytes=budget.memory_bytes-retained)
        posterior.diagnostics.update(template_weight_bounds=weighting['orthant_mc_weight_bounds'].tolist(),
                                     template_model_status=weighting['status'], likelihood_identifiability=diagnostics,
                                     data_identifiable=all(d['identifiable'] is True for d in diagnostics),
                                     quadrature='explicit discrete support; refine nodes before continuous-geometry claims',
                                     template_cache_entries=len(cached), frozen_model_id=frozen_model_id)
        positions = np.array([c.position_xy for c in candidates])
        world = np.array(reference.pixel_to_world_values(*positions.T)).T
        world[:,0] = world[0,0]+(world[:,0]-world[0,0]+180)%360-180
        mass = np.array(posterior.diagnostics['candidate_weights'])
        center = mass@world
        posterior.diagnostics['shared_position_radec_deg'] = [float(center[0]%360),float(center[1])]
        posterior.diagnostics['position_covariance_deg2'] = ((world-center).T@(mass[:,None]*(world-center))).tolist()
        selected = np.unique([len(host_xy_arcsec)//2, len(host_xy_arcsec), len(host_xy_arcsec)+len(stars_xy)])
        posterior.diagnostics['component_leakage'] = component_moments(posterior, selected)
        if heldout_data:
            prediction = heldout_predictive(posterior, tuple(heldout_data), tuple(heldout_columns), seed=seed+17,
                                            simulations=predictive_simulations,
                                            memory_bytes=budget.memory_bytes-retained-posterior.diagnostics['estimated_arrays_bytes'])
            np.savez_compressed(output_dir/'heldout.npz', **{k:v for k,v in prediction.items() if isinstance(v,np.ndarray)})
            posterior.diagnostics['heldout'] = {k:v for k,v in prediction.items() if not isinstance(v,np.ndarray)}
        posterior.diagnostics['end_to_end_seconds'] = time.perf_counter()-start
        save_products(output_dir/'products', posterior, epoch, manifest)
        (output_dir/'completion.json').write_text(json.dumps(dict(status='completed', seconds=time.perf_counter()-start,
                                                                 data_identifiable=posterior.diagnostics['data_identifiable']), indent=2)+'\n')
        files = sorted(p for p in output_dir.rglob('*') if p.is_file())
        (output_dir/'manifest.json').write_text(json.dumps(dict(files={str(p.relative_to(output_dir)):hashlib.sha256(p.read_bytes()).hexdigest()
                                                                      for p in files}),indent=2)+'\n')
        return posterior
    except Exception as error:
        (output_dir/'failure.json').write_text(json.dumps(dict(status='failed', type=type(error).__name__,error=str(error),
                                                              diagnostics=getattr(error,'diagnostics',{}), seconds=time.perf_counter()-start),indent=2)+'\n')
        raise
