"""Blinded independent native-image injections for the opt-in transient API.

Truth uses continuous optical Gaussian integrals, not the fitted GP/grid or PRF
table renderer. Synthetic calibration is deliberately labeled. The fitter never
receives injected amplitudes or truth arrays. Seeds across SR are paired trials.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from .isolated_astrometry import StarFrame
from .stage2_validation import synthetic_integrated_prf, validation_wcs
from .stage3_validation import integrated_gaussian
from .transient_campaign import Geometry, StaticHypothesis
from .transient_inference import gaussian_geometry_nodes
from .transient_native import Exposure


DEVELOPMENT = (61001, 61027, 61031)
HELDOUT = (71011, 71023, 71039, 71059, 71069, 71081, 71089, 71119)
CASES = (
    dict(name='zero', flux=0.),
    dict(name='low', flux=5e-5),
    dict(name='bright', flux=.002),
    dict(name='complex-near', flux=.0003, complexity=2., separation=.15),
    dict(name='phase-roll-mask', flux=.0003, phase=.43, same_roll=True, masked=True),
    dict(name='one-template', flux=.0003, templates=1),
    dict(name='contaminated', flux=.0003, contaminated=True),
    dict(name='model-mismatch', flux=.0003, optical_width=.80, nucleus_width=.12),
    dict(name='geometry', flux=.0003, uncertain=True),
    dict(name='no-template', flux=.0003, templates=0),
)


@dataclass(frozen=True)
class BlindInput:
    frames: tuple[Exposure, ...]
    reference: object
    shape: tuple[int, int]
    host_xy: np.ndarray
    stars: np.ndarray
    nucleus: np.ndarray
    geometry: tuple[Geometry, ...]
    hypotheses: tuple[StaticHypothesis, ...]
    heldout_ids: tuple[str, ...]


def injection(*, seed: int, flux: float, templates: int = 3, complexity: float = .15,
              separation: float = 2., phase: float = .17, same_roll: bool = False,
              masked: bool = False, contaminated: bool = False, optical_width: float = .78,
              nucleus_width: float = 0., uncertain: bool = False, sr: int = 1,
              geometry_order: int = 3, name: str = '') -> tuple[BlindInput, dict, dict]:
    """Return estimator inputs separately from scoring truth and saved images.

    The 9 native-pixel footprint, fixed 15 microJy pixel noise, source strengths
    and held-out roll are unchanged across difficulties. SR changes the physical
    host grid (9*SR)^2; it never creates independent coverage trials. Geometry
    uncertainty is a one-dimensional correlated calibration mode in sky position
    and detector shifts, with the first template as a fixed gauge.
    """
    if seed not in DEVELOPMENT+HELDOUT or templates not in (0, 1, 3) or sr not in (1, 2, 4):
        raise ValueError('Declared independent seed, template quantity and SR required')
    rng = np.random.default_rng(seed)
    shape = (9*sr, 9*sr)
    reference = validation_wcs(sr=sr)
    reference.wcs.crpix = (np.array([5., 5.])-.5)*sr+.5
    ref = lambda x: (np.asarray(x)+.5)*sr-.5
    nucleus, star, transient = ref([4., 4.]), ref([1.4, 6.2]), ref([4.+separation, 4.2])
    yy, xx = np.indices(shape)
    xy = np.column_stack([xx.ravel()-(shape[1]-1)/2, yy.ravel()-(shape[0]-1)/2])*1.22/sr
    response = synthetic_integrated_prf()
    ids = tuple(f'stage6-{seed}-{i}' for i in range(6))
    # Independent astrometric measurement uncertainty, generated before pixels.
    latent = rng.normal() if uncertain else 0.
    truth_position = transient+np.array([.05*sr*latent, 0.])
    frames, arrays = [], {}
    for i in list(range(templates))+[3, 4, 5]:
        angle = 0 if same_roll else [0, 31, 79, 47, 137, 103][i]
        native = validation_wcs(angle, (phase+.11*i, -.13*i))
        native.wcs.crpix = [5.+phase+.11*i, 5.-.13*i]
        shift = np.array([.015*latent, -.01*latent]) if uncertain and i else np.zeros(2)
        def project(p: np.ndarray) -> np.ndarray:
            return np.asarray(native.world_to_pixel_values(*reference.pixel_to_world_values(*p)))+shift
        host = np.zeros((9, 9))
        for pos, intrinsic, amplitude in ((ref([3.6,4.4]), np.eye(2)*(25-.78**2)*sr**2, .025),
                                           (ref([5.7,2.5]), (np.diag([1.8,3.])**2-np.eye(2)*.78**2)*sr**2, .003*complexity)):
            step = .001*sr
            jac = np.column_stack([(project(pos+d)-project(pos-d))/(2*step) for d in np.eye(2)*step])
            host += integrated_gaussian((9,9), project(pos), jac@intrinsic@jac.T+np.eye(2)*optical_width**2, amplitude)
        nucleus_image = integrated_gaussian((9,9),project(nucleus+np.array([-.02*sr*latent,0.])),np.eye(2)*(optical_width**2+nucleus_width**2),.004)
        star_image = integrated_gaussian((9,9),project(star+np.array([.01*sr*latent,0.])),np.eye(2)*optical_width**2,.002)
        amplitude = flux if i >= 3 else (.0003 if contaminated and i == 0 else 0.)
        point = integrated_gaussian((9,9),project(truth_position),np.eye(2)*optical_width**2,amplitude)
        sigma = np.full((9,9),1.5e-5)
        background = (i-2)*1e-6
        image = host+nucleus_image+star_image+point+background+rng.normal()*2e-6+rng.normal(size=(9,9))*sigma
        mask = np.ones((9,9),bool)
        if masked:
            mask[3,5] = False; mask[6,3:5] = False
        stamp = StarFrame(image,sigma,native,response,mask)
        date = 55000.+i if i < 3 else 55010.+[0.,.5,.75][i-3]
        frames.append(Exposure(stamp,ids[i],date,date+.001,i < 3,i < 3,background=background,
                               background_sigma=2e-6,provenance='independent synthetic optical injection; truth hidden from estimator'))
        arrays.update({f'image_{i}':image,f'host_{i}':host,f'point_{i}':point,f'nucleus_{i}':nucleus_image,
                       f'star_{i}':star_image,f'mask_{i}':mask,f'sigma_{i}':sigma})
    nodes, weights = (gaussian_geometry_nodes(np.zeros(1),np.ones((1,1)),geometry_order) if uncertain
                      else (np.zeros((1,1)),np.ones(1)))
    geometry = tuple(Geometry(transient+np.array([.05*sr*z[0],0.]),
                     tuple((f.exposure_id,(.015*z[0],-.01*z[0]) if uncertain and f.exposure_id != frames[0].exposure_id else (0.,0.)) for f in frames),
                     float(w),frames[0].exposure_id,'synthetic independent calibrated correlated translation/position mode',
                     np.array([star+np.array([.01*sr*z[0],0.])]),nucleus+np.array([-.02*sr*z[0],0.]))
                     for z,w in zip(nodes,weights))
    # F interpolates native-equivalent surface brightness, not integrated fine
    # cell flux. GP mean/SD therefore stay fixed with SR. Only source-profile
    # widths expressed in reference pixels scale with SR (fixed angular width).
    models = (StaticHypothesis('gp3.66-point',3.66,5e-5,1.2e-4,.01,.5),
              StaticHypothesis('gp2.8-resolved',2.8,5e-5,1.2e-4,.01,.5,(.1*sr,.1*sr,0.)))
    blind = BlindInput(tuple(frames),reference,shape,xy,np.array([star]),nucleus,geometry,models,(ids[5],))
    truth = dict(seed=seed,name=name,flux_jy=flux,position_xy=truth_position.tolist(),sr=sr,
                 templates=templates,calibration='synthetic integrated PRF; independent continuous optical truth',
                 template_contamination_jy=.0003 if contaminated else 0.,pixel_noise_jy=1.5e-5)
    return blind,truth,arrays


def source_checksum(root: Path) -> str:
    """Freeze numerical/experiment code before the held-out seed pool is opened."""
    digest = hashlib.sha256()
    for path in sorted([*root.glob('src/*.py'), *root.glob('scripts/*stage6*.py')]):
        digest.update(path.relative_to(root).as_posix().encode()); digest.update(path.read_bytes())
    return digest.hexdigest()


def declared_plan(root: Path, draws: int) -> dict:
    """Predeclare all cases/seeds/gates; missing science tolerances stay missing."""
    return dict(source_sha256=source_checksum(root), cases=CASES, development_seeds=DEVELOPMENT,
                heldout_seeds=HELDOUT, draws=draws, minimum_ess=256, minimum_static_accepted=512,
                sr_pairs=[1,2,4], geometry_orders=[3,5], flux_prior_sigma_jy=.003,
                model_selection='fixed two GP/nuclear candidates, equal prior mass; template evidence then science update',
                host_units='Jy/native pixel surface brightness; mean=1.2e-4 and SD=5e-5 independent of SR',
                interval='95% central posterior credible interval; one-sided 95% posterior upper limit',
                fractional_bias_tolerance=None, coverage_tolerance=None, science_promotion_approved=False)
