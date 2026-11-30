"""Native calibrated-PRF adapter for Stage 6, with explicit conditional geometry.

Use separate alternatives for uncertain registration and nuclear morphology.
Every alternative shifts the extended host and point components consistently;
the reference-frame gauge and calibration provenance belong to the run manifest.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from astropy.wcs import Sip, WCS
from scipy.linalg import block_diag, solve_triangular

from .isolated_astrometry import StarFrame, _freeze, star_response
from .nucleus import gaussian_response
from .scalable_operators import BackgroundNoise, Design, OperatorData, frozen_host_operator
from .transient_inference import Epochs


@dataclass(frozen=True)
class Exposure:
    """Native image with UTC MJD endpoints and independent calibration metadata.

    ``verified_template`` must be true to condition the static model on a template.
    Science/held-out data are never disguised as verified training templates.
    Background SD is an independent calibration uncertainty, not tuned noise.
    Registration is one conditional node in native pixels; include all uncertain
    nodes in posterior inference and record their independent calibration source.
    """
    image: StarFrame
    exposure_id: str
    start_mjd: float
    end_mjd: float
    is_template: bool
    verified_template: bool = False
    registration_xy: np.ndarray = field(default_factory=lambda: np.zeros(2))
    background: float = 0.
    background_sigma: float = 0.
    provenance: str = ''

    def __post_init__(self) -> None:
        registration = _freeze(self.registration_xy)
        if (not self.exposure_id or not self.provenance or type(self.is_template) is not bool
                or (self.is_template and self.verified_template is not True)
                or not np.isfinite([self.start_mjd, self.end_mjd, self.background, self.background_sigma]).all()
                or self.end_mjd < self.start_mjd or self.end_mjd-self.start_mjd > 1
                or self.background_sigma < 0 or registration.shape != (2,)
                or not np.isfinite(registration).all()):
            raise ValueError('Valid dates, independent calibration and verified templates required')
        object.__setattr__(self, 'registration_xy', registration)


def shifted_wcs(wcs: WCS, shift: np.ndarray) -> WCS:
    """Translate all pixel labels, including SIP origin, without changing sky."""
    out = wcs.deepcopy()
    out.wcs.crpix += shift
    if out.sip is not None:
        sip = out.sip
        out.sip = Sip(sip.a, sip.b, sip.ap, sip.bp, sip.crpix+shift)
    if getattr(wcs, '_detector_wcs', None) is not None:
        out._detector_wcs = shifted_wcs(wcs._detector_wcs, shift)
    return out


def native_data(frames: tuple[Exposure, ...], reference: WCS, scene_shape: tuple[int, int],
                host_xy_arcsec: np.ndarray, stars_xy: np.ndarray, nucleus_xy: np.ndarray,
                transient_xy: np.ndarray, epochs: Epochs, *, partition: str,
                nucleus_profile: np.ndarray | None = None,
                host_operators: tuple[Design, ...] | None = None) -> tuple[OperatorData, np.ndarray]:
    """Build masked static actions and exact-zero template transient columns.

    Supplied ``host_operators`` must already include each registration node and
    carry explicit provenance (useful for independent algebra fixtures). Otherwise
    use the established frozen native F at the shifted detector WCS. Resolved
    nuclear profiles use the existing native PRF source quadrature. Real resolved
    profile convergence remains a separate acceptance gate, not a Gaussian PRF.
    """
    if (not frames or partition not in ('train', 'science', 'heldout')
            or len({f.exposure_id for f in frames}) != len(frames)
            or (partition == 'train' and not all(f.is_template for f in frames))
            or (partition == 'science' and any(f.is_template for f in frames))):
        raise ValueError('Unique frames with explicit template/science partition required')
    gauges = {(f.image.response.channel, f.image.response.mission, f.image.response.convention,
               getattr(f.image.response, 'synthetic', False)) for f in frames}
    if len(gauges) != 1 or next(iter(gauges))[0] != 'ch2':
        raise ValueError('One ch2 calibration convention required')
    if nucleus_profile is not None and not all(getattr(f.image.response,'synthetic',False) for f in frames):
        raise ValueError('Real resolved-nucleus quadrature is not certified; supply an accepted point model or validate the extended renderer first')
    xy = np.asarray(host_xy_arcsec, float)
    h = int(np.prod(scene_shape))
    if xy.shape != (h, 2):
        raise ValueError('Scene shape and angular host grid disagree')
    stars = np.asarray(stars_xy, float).reshape(-1, 2)
    names = tuple(f'star_{i}' for i in range(len(stars)))+('nucleus',)
    lookup = dict(zip(epochs.exposure_ids, epochs.index))
    if not set(f.exposure_id for f in frames) <= set(lookup):
        raise ValueError('Epoch map must include every exposure')
    operators, masks, sources, columns, values, variances = [], [], [], [], [], []
    if host_operators is not None and len(host_operators) != len(frames):
        raise ValueError('One registered host operator per frame required')
    for i, f in enumerate(frames):
        image, shift = f.image, f.registration_xy
        op = (host_operators[i] if host_operators is not None else
              frozen_host_operator(reference, shifted_wcs(image.wcs, shift), scene_shape,
                                   image.data.shape, 'ch2', is_full_array=True))
        if op.shape != (image.data.size, h):
            raise ValueError('Registered host operator layout mismatch')
        mask = image.valid.ravel()
        source = [star_response(image, reference, p, shift).ravel()[mask] for p in stars]
        nucleus = (star_response(image, reference, nucleus_xy, shift) if nucleus_profile is None else
                   gaussian_response(image, reference, nucleus_xy, nucleus_profile, shift, order=21))
        source.append(nucleus.ravel()[mask])
        d = np.zeros((int(mask.sum()), len(epochs.spans_mjd)))
        e = int(lookup[f.exposure_id])
        if f.is_template != (e < 0):
            raise ValueError('Template flag and epoch map disagree')
        if not f.is_template:
            d[:, e] = star_response(image, reference, transient_xy, shift).ravel()[mask]
        operators.append(op); masks.append(mask); sources.append(_freeze(np.column_stack(source)))
        columns.append(d); values.append((image.data-f.background).ravel()[mask]); variances.append(image.sigma.ravel()[mask]**2)
    edges = np.r_[0, np.cumsum([len(y) for y in values])]
    def forward(x: np.ndarray) -> np.ndarray:
        return np.concatenate([op.forward(x[:h])[mask]+a@x[h:] for op, mask, a in zip(operators, masks, sources)])
    def adjoint(x: np.ndarray) -> np.ndarray:
        out = np.zeros((h+len(names),)+x.shape[1:])
        for i, (op, mask, a) in enumerate(zip(operators, masks, sources)):
            part = x[edges[i]:edges[i+1]]
            full = np.zeros((op.shape[0],)+x.shape[1:]); full[mask] = part
            out[:h] += op.adjoint(full); out[h:] += a.T@part
        return out
    provenance = repr([(f.exposure_id, f.provenance, op.provenance, f.registration_xy.tolist())
                       for f, op in zip(frames, operators)])
    design = Design((int(edges[-1]), h+len(names)), forward, adjoint,
                    provenance=provenance, storage_bytes=sum(op.storage_bytes for op in operators)+sum(a.nbytes for a in sources))
    noise = BackgroundNoise(tuple(variances), tuple(f.background_sigma for f in frames))
    data = OperatorData(np.concatenate(values), noise, design, xy, names,
                        tuple(f.exposure_id for f in frames), partition,
                        partition == 'train' and all(f.verified_template for f in frames), provenance, next(iter(gauges)))
    return data, _freeze(np.concatenate(columns))


def likelihood_identifiability(template: OperatorData, science: OperatorData,
                               columns: np.ndarray, *, memory_bytes: int = 64*2**20) -> dict:
    """Small likelihood-only transient null-mode diagnostic, without prior rescue.

    Project science flux columns off the joint template/science static design in
    whitened units. A proper GP prior can still regularize null modes, but the
    returned intervals must be labeled prior-dependent. Oversized diagnostics are
    explicitly unavailable; this routine does not allocate a large host Hessian.
    """
    p = template.design.shape[1]; n = len(template.y)+len(science.y)
    if 8*(5*n*n+4*n*p+2*p*p) > memory_bytes:
        return dict(status='unavailable_memory_budget', identifiable=None)
    a = np.vstack([template.design.forward(np.eye(p)), science.design.forward(np.eye(p))])
    d = np.vstack([np.zeros((len(template.y), columns.shape[1])), columns])
    noise = block_diag(template.noise.action(np.eye(len(template.y))), science.noise.action(np.eye(len(science.y))))
    root = np.linalg.cholesky(noise)
    aw, dw = solve_triangular(root, a, lower=True), solve_triangular(root, d, lower=True)
    u, singular, _ = np.linalg.svd(aw, full_matrices=False)
    rank = int(np.sum(singular > singular[0]*max(aw.shape)*np.finfo(float).eps))
    residual = dw-u[:, :rank]@(u[:, :rank].T@dw)
    scales = np.linalg.norm(dw, axis=0)
    values = np.linalg.svd(residual/scales, compute_uv=False)
    return dict(status='measured', identifiable=bool(values.min() > 1e-8),
                relative_flux_singular_values=values.tolist(), static_likelihood_rank=rank,
                note='Likelihood-only linear diagnostic; priors and positivity do not establish data identifiability')
