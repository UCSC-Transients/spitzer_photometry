"""Independent joint-quadrature and native-contract Stage 6 regressions."""
from dataclasses import replace

import numpy as np
import pytest
from astropy.time import Time
from numpy.polynomial.legendre import leggauss
from scipy.special import ndtr
from scipy.stats import norm, truncnorm

from src.scalable_gp import Budget, GridPrior, NumericalFailure, fit_positive
from src.scalable_operators import BackgroundNoise, DenseNoise, Design, OperatorData
from src.transient_inference import (Candidate, _positive_moments, fit_transient,
                                     gaussian_geometry_nodes, group_epochs, heldout_predictive, save_products)
from src.transient_native import Exposure, likelihood_identifiability, native_data, shifted_wcs
from src.isolated_astrometry import StarFrame, star_response
from src.stage2_validation import synthetic_integrated_prf, validation_wcs


def scalar_data(y=.9, sigma=.3, *, name='template', partition='train'):
    return OperatorData(np.atleast_1d(y), DenseNoise(np.eye(np.size(y))*sigma**2),
                        Design.from_matrix(np.ones((np.size(y), 1))), np.zeros((1, 2)), (),
                        (name,), partition, partition == 'train', 'independent scalar algebra')


@pytest.fixture
def scalar_template(tmp_path):
    data = scalar_data()
    prior = GridPrior(data.host_xy_arcsec, (1, 1), scale_arcsec=1., amplitude=.4,
                      host_mean=np.array([1.]), source_count=0, source_prior_sigma=.7,
                      budget=Budget(batch_size=256))
    return fit_positive(data, prior, output_dir=tmp_path, seed=3749, draws=16384)


def candidate(template, y=1.1, columns=None, label='fixed', weight=1., position=(0., 0.)):
    science = scalar_data(y, .4, name='science', partition='science')
    d = np.ones((len(science.y), 1)) if columns is None else columns
    return Candidate(template, science, d, np.array(position), weight, label, 'independent fixed astrometric gauge')


def joint_oracle(order):
    """Direct positive 2D joint integral; no sequential inference routines used."""
    x, w = leggauss(order)
    theta, f = (x+1)*2, (x+1)*2.5
    wt, wf = w*2, w*2.5
    template = norm.pdf(theta, 1, .4)/ndtr(2.5)*norm.pdf(.9, theta, .3)
    joint = template[:, None]*2*norm.pdf(f[None], 0, .7)*norm.pdf(1.1, theta[:, None]+f[None], .4)
    marginal = (wt[:, None]*joint).sum(axis=0)*wf
    mass = marginal.sum(); probability = marginal/mass
    mean = probability@f; variance = probability@((f-mean)**2)
    return mean, variance, np.log(mass/(template@wt))


def test_sequential_equals_independent_small_joint_and_boundary(scalar_template):
    reference = joint_oracle(128)
    np.testing.assert_allclose(reference, joint_oracle(256), rtol=1e-10, atol=1e-12)
    result = fit_transient((candidate(scalar_template),), np.array([.7]))
    assert result.mean[0] == pytest.approx(reference[0], abs=.004)
    assert result.covariance[0, 0] == pytest.approx(reference[1], abs=.002)
    assert result.diagnostics['log_science_evidence'] == pytest.approx(reference[2], abs=.015)
    assert 0 < result.quantile(.025, 0) < result.quantile(.5, 0) < result.quantile(.95, 0)
    # Reusing the template likelihood changes the posterior; it is rejected.
    with pytest.raises(ValueError, match='twice'):
        replace(candidate(scalar_template), science=replace(scalar_template.data, partition='science'))


def test_conditioned_proposal_equals_joint_oracle_and_template_update(scalar_template,tmp_path):
    from src.transient_proposal import conditioned_candidate
    original = candidate(scalar_template)
    c = conditioned_candidate(original,np.array([.7]),directory=tmp_path/'proposal',seed=9817,draws=32768)
    fit = fit_transient((c,),np.array([.7]))
    oracle = joint_oracle(256)
    assert fit.mean[0] == pytest.approx(oracle[0],abs=.004)
    assert fit.covariance[0,0] == pytest.approx(oracle[1],abs=.002)
    assert fit.diagnostics['log_science_evidence'] == pytest.approx(oracle[2],abs=.015)
    direct = fit_transient((original,),np.array([.7]))
    assert fit.quantile(.95,0) == pytest.approx(direct.quantile(.95,0),abs=.01)


def test_two_epoch_conditioned_joint_integral_preserves_host_cross_term(scalar_template,tmp_path):
    from src.transient_proposal import conditioned_candidate
    x,w = leggauss(160)
    theta,f = (x+1)*2,(x+1)*2.5
    wt,wf = w*2,w*2.5
    static = norm.pdf(theta,1,.4)/ndtr(2.5)*norm.pdf(.9,theta,.3)*wt
    flux = 2*norm.pdf(f,0,.7)*wf
    likelihood = [norm.pdf(y,theta[:,None]+f[None],.4)*flux[None] for y in (1.1,1.3)]
    mass = [a.sum(axis=1) for a in likelihood]
    mean = [a@f/m for a,m in zip(likelihood,mass)]
    weight = static*mass[0]*mass[1]; weight /= weight.sum()
    expected_mean = np.array([weight@m for m in mean])
    expected_cross = weight@((mean[0]-expected_mean[0])*(mean[1]-expected_mean[1]))
    c = candidate(scalar_template,y=[1.1,1.3],columns=np.eye(2))
    c = conditioned_candidate(c,np.full(2,.7),directory=tmp_path/'joint2',seed=9917,draws=32768)
    result = fit_transient((c,),np.full(2,.7))
    np.testing.assert_allclose(result.mean,expected_mean,atol=.004,rtol=0)
    assert result.covariance[0,1] == pytest.approx(expected_cross,abs=.002)


def test_native_campaign_products_and_nonidentifiable_failure(tmp_path):
    from src.stage6_validation import injection
    from src.stage4_validation import synthetic_host_context
    from src.transient_campaign import infer_campaign
    for templates in (3,0):
        b,truth,_ = injection(seed=61001,flux=.0003,templates=templates)
        def run():
            with synthetic_host_context():
                return infer_campaign(b.frames,b.reference,b.shape,b.host_xy,b.stars,b.nucleus,
                    b.hypotheses,b.geometry,heldout_ids=b.heldout_ids,flux_prior_sigma_jy=np.array([.003]),
                    output_dir=tmp_path/f'campaign-{templates}',seed=61001,draws=2048,frozen_model_id='CI-development',
                    predictive_simulations=64)
        if templates:
            result = run()
            assert result.mean[0] > 0
            assert len(result.diagnostics['candidate_weights']) == 2
            assert result.diagnostics['heldout']['simulations'] == 64
            assert not result.diagnostics['science_promotion_approved']
            assert (tmp_path/f'campaign-{templates}/products/manifest.json').is_file()
        else:
            with pytest.raises(NumericalFailure,match='Non-identifiable'):
                run()
            assert (tmp_path/f'campaign-{templates}/failure.json').is_file()


@pytest.mark.parametrize('z', [-20., -8., -2., 0., 3., 15.])
def test_positive_boundary_moments_are_not_clipped_gaussian(z):
    mean, variance = _positive_moments(np.array([[z]]), np.ones(1))
    truth = truncnorm(-z, np.inf, loc=z)
    assert mean[0, 0] == pytest.approx(truth.mean(), rel=1e-9)
    assert variance[0, 0] == pytest.approx(truth.var(), rel=1e-8)
    if z < 0:
        assert mean[0, 0] > 0 and variance[0, 0] > 0


def test_epoch_cross_covariance_and_nonindependent_products(scalar_template, tmp_path):
    c = candidate(scalar_template, y=[1.1, 1.3], columns=np.eye(2))
    result = fit_transient((c,), np.array([.7, .7]))
    assert result.covariance[0, 1] > .005  # shared uncertain host, not independent fluxes
    epochs = group_epochs(('template', 's1', 's2', 's3'), np.array([0., 5., 5.5, 8.]),
                         np.array([0., 5., 5.5, 8.]), np.array([True, False, False, False]))
    products = result.products(epochs)
    assert len(products['epochs']) == 2
    assert products['exposures'][0]['flux_jy'] == 0
    assert products['exposures'][1]['flux_jy'] == products['exposures'][2]['flux_jy']
    assert not any(r['independent_measurement'] for r in products['exposures'])
    save_products(tmp_path/'products', result, epochs, {'seed':3749, 'calibration':'synthetic'})
    assert (tmp_path/'products/manifest.json').is_file()


def test_geometry_and_model_mixture_preserve_between_variance(scalar_template):
    a = candidate(scalar_template, label='point', position=(-.1, 0.), weight=.3)
    b = candidate(scalar_template, columns=np.array([[.5]]), label='resolved', position=(.1, 0.), weight=.7)
    fits = [fit_transient((c,), np.array([.7])) for c in (a, b)]
    mix = fit_transient((a, b), np.array([.7]))
    w = np.array(mix.diagnostics['candidate_weights'])
    expected_mean = w@np.array([f.mean[0] for f in fits])
    expected_var = w@np.array([f.covariance[0, 0]+(f.mean[0]-expected_mean)**2 for f in fits])
    assert mix.mean[0] == pytest.approx(expected_mean, abs=1e-13)
    assert mix.covariance[0, 0] == pytest.approx(expected_var, abs=1e-13)
    assert mix.position_covariance[0, 0] > 0
    assert not np.allclose(w, [.3, .7])  # science updates already-frozen candidates


def test_unresolved_importance_tail_memory_and_cross_epoch_noise_fail(scalar_template):
    c = candidate(scalar_template, y=[1.1, -8.], columns=np.array([[1.], [0.]]))
    with pytest.raises(NumericalFailure, match='ESS'):
        fit_transient((c,), np.array([.7]), minimum_ess=12000)
    with pytest.raises(MemoryError):
        fit_transient((candidate(scalar_template),), np.array([.7]), memory_bytes=10)
    with pytest.raises(NumericalFailure, match='extreme'):
        _positive_moments(np.array([[-31.]]), np.ones(1))
    c = candidate(scalar_template, y=[1., 1.], columns=np.eye(2))
    c = replace(c, science=replace(c.science, noise=DenseNoise(np.array([[1., .2], [.2, 1.]]))))
    with pytest.raises(ValueError, match='cross-epoch'):
        fit_transient((c,), np.ones(2))


def test_heldout_covariance_and_simulation_use_joint_uncertainty(scalar_template):
    fit = fit_transient((candidate(scalar_template),), np.array([.7]))
    future = scalar_data([1.1, 1.], .4, name='heldout', partition='heldout')
    prediction = heldout_predictive(fit, (future,), (np.ones((2, 1)),), seed=8101)
    assert prediction['covariance'][0, 1] > 0
    assert prediction['covariance'][0, 0] > .16
    assert np.isfinite(prediction['whitened_residual']).all()
    # Broad simulation check, not a unit-variance training-residual criterion.
    assert np.mean(prediction['predictive_discrepancies']) == pytest.approx(2, abs=.35)
    with pytest.raises(ValueError, match='overlap'):
        heldout_predictive(fit, (replace(future, exposure_ids=('science',)),), (np.ones((2, 1)),), seed=1)


@pytest.mark.parametrize('times,expected,flags', [([0., 1.], [0, 0], 0),
    ([0., np.nextafter(1., 2.)], [0, 1], 1), ([0., 2.], [0, 1], 0),
    ([0., .75, 1.5], [0, 0, 1], 1), ([2., 0., .5, 5.], [1, 0, 0, 2], 0)])
def test_epoch_boundaries_gaps_chains(times, expected, flags):
    t = np.array(times)
    result = group_epochs(tuple(map(str, range(len(t)))), t, t, np.zeros(len(t), bool))
    np.testing.assert_array_equal(result.index, expected)
    assert len(result.ambiguous_candidates) == flags
    assert np.all(np.diff(result.spans_mjd, axis=1) <= 1)


def test_boundary_dates_durations_templates_and_invalid_inputs():
    dates = Time(['2024-02-28T12:00:00', '2024-02-29T12:00:00', '2024-03-01T12:00:00'], scale='utc').mjd
    epochs = group_epochs(('a','template','c'), dates, dates, np.array([False, True, False]))
    np.testing.assert_array_equal(epochs.index, [0, -1, 1])
    with pytest.raises(ValueError):
        group_epochs(('a',), np.array([0.]), np.array([1.001]), np.array([False]))
    with pytest.raises(ValueError):
        group_epochs(('a','a'), np.zeros(2), np.zeros(2), np.zeros(2, bool))


def test_geometry_quadrature_moments_refinement_and_limits():
    mean, covariance = np.array([.2, -.3]), np.array([[.04,.01],[.01,.02]])
    for order in (3, 5):
        nodes, w = gaussian_geometry_nodes(mean, covariance, order)
        np.testing.assert_allclose(w@nodes, mean, atol=1e-14)
        np.testing.assert_allclose((nodes-mean).T@(w[:, None]*(nodes-mean)), covariance, atol=1e-14)
    with pytest.raises(MemoryError):
        gaussian_geometry_nodes(np.zeros(4), np.eye(4), order=9)
    with pytest.raises(ValueError):
        gaussian_geometry_nodes(np.zeros(2), np.diag([1., -1.]))


@pytest.mark.parametrize('sr', [1,2,4])
def test_native_template_zero_prf_registration_masks_sr(sr):
    wcs = validation_wcs(); wcs.wcs.crpix = [3.,3.]
    reference = validation_wcs(sr=sr); reference.wcs.crpix = (np.array([3.,3.])-.5)*sr+.5
    mask = np.ones((5,5), bool); mask[0,0] = False
    image = StarFrame(np.ones((5,5)), np.ones((5,5)), wcs, synthetic_integrated_prf(), mask)
    shift = np.array([.13,-.21])
    frames = (Exposure(image,'t',0.,0.,True,True,shift,provenance='synthetic'),
              Exposure(image,'s',5.,5.,False,False,shift,provenance='synthetic'))
    epochs = group_epochs(('t','s'), np.array([0.,5.]), np.array([0.,5.]), np.array([True,False]))
    point = (np.array([2.17,2.31])+.5)*sr-.5
    shape = (5*sr,5*sr); xy = np.indices(shape).reshape(2,-1).T*1.22/sr
    op = Design.from_matrix(np.ones((25,25*sr**2))*.01)
    args = (reference,shape,xy,np.array([point]),point,point,epochs)
    template, zero = native_data(frames[:1],*args,partition='train',host_operators=(op,))
    science, response = native_data(frames[1:],*args,partition='science',host_operators=(op,))
    assert np.count_nonzero(zero) == 0
    expected = star_response(image,reference,point,shift).ravel()[mask.ravel()]
    np.testing.assert_allclose(response[:,0],expected,atol=1e-14)
    assert 0 < response.sum() < 1  # finite stamp retains lost wings
    assert science.design.check_adjoint() < 1e-12
    sky = reference.pixel_to_world_values(*point)
    np.testing.assert_allclose(shifted_wcs(wcs,shift).world_to_pixel_values(*sky),
                               np.asarray(wcs.world_to_pixel_values(*sky))+shift,atol=1e-9)


def test_likelihood_nonidentifiability_does_not_get_rescued_by_prior():
    t = scalar_data(); s = scalar_data(1., name='science', partition='science')
    assert likelihood_identifiability(t,s,np.ones((1,1)))['identifiable']
    # Extra static component is absent in the template and identical to transient
    # in science: exact likelihood null despite any proper positive prior.
    t = replace(t,source_names=('static',),design=Design.from_matrix(np.array([[1.,0.]])))
    s = replace(s,source_names=('static',),design=Design.from_matrix(np.ones((1,2))))
    diagnostic = likelihood_identifiability(t,s,np.ones((1,1)))
    assert diagnostic['identifiable'] is False


@pytest.mark.parametrize('project_first',[False,True])
def test_native_registered_host_preserves_established_F(project_first,monkeypatch):
    from src import config
    from src.stage4_validation import synthetic_host_context
    from src.scalable_operators import frozen_host_operator
    monkeypatch.setattr(config,'PRF_OPERATOR_MODE','anchor')
    wcs = validation_wcs(); wcs.wcs.crpix = [3.,3.]
    image = StarFrame(np.ones((5,5)),np.ones((5,5)),wcs,synthetic_integrated_prf())
    shift = np.array([.19,-.23])
    frame = Exposure(image,'s',1.,1.,False,registration_xy=shift,provenance='synthetic F regression')
    epochs = group_epochs(('s',),np.array([1.]),np.array([1.]),np.array([False]))
    xy = np.indices((5,5)).reshape(2,-1).T*1.22
    with synthetic_host_context():
        config.PRF_ORDER_PROJECT_THEN_CONVOLVE = project_first
        expected = frozen_host_operator(wcs,shifted_wcs(wcs,shift),(5,5),(5,5),'ch2',is_full_array=True)
        data,_ = native_data((frame,),wcs,(5,5),xy,np.empty((0,2)),np.array([2.,2.]),np.array([3.,2.]),epochs,partition='science')
        x = np.arange(25,dtype=float)
        np.testing.assert_allclose(data.design.forward(np.r_[x,0.]),expected.forward(x),atol=1e-12)
        assert data.design.check_adjoint() < 1e-12


@pytest.mark.real_calibration
def test_real_native_transient_column_retains_calibration_and_crop():
    import os
    from pathlib import Path
    from src import config
    from src.point_response import _read_snapshot,file_identity
    path = Path(os.environ.get('SPITZER_STAGE2_PRF_DIR',config.PRF_DIR))/'apex_sh_IRACPC2_col129_row129_x100.fits'
    if not path.is_file():
        pytest.skip('Real warm native PRF unavailable; no synthetic calibration substitution')
    response = _read_snapshot(file_identity(path),'ch2','warm','legacy_integral')
    wcs = validation_wcs(); wcs.wcs.crpix = [4.,4.]
    image = StarFrame(np.ones((7,7)),np.ones((7,7)),wcs,response)
    f = Exposure(image,'real-column',5.,5.,False,provenance='real PRF table algebra only; no real BCD validation')
    epoch = group_epochs((f.exposure_id,),np.array([5.]),np.array([5.]),np.array([False]))
    p = np.array([3.17,3.33])
    _,d = native_data((f,),wcs,(1,1),np.zeros((1,2)),np.empty((0,2)),p,p,epoch,partition='science',
                      host_operators=(Design.from_matrix(np.ones((49,1))),))
    np.testing.assert_array_equal(d[:,0],star_response(image,wcs,p,np.zeros(2)).ravel())
    assert 0 < d.sum() < 1


def test_sr_prior_preserves_native_surface_brightness_contract():
    from src.stage6_validation import injection
    from src.stage4_validation import synthetic_host_context
    from src.scalable_operators import frozen_host_operator
    predictions = []
    native = validation_wcs(); native.wcs.crpix = [2.,2.]
    for sr in (1,2,4):
        b,_,_ = injection(seed=61001,flux=5e-5,sr=sr)
        for h in b.hypotheses:
            # Established Stage 4/5 units: interpolation must preserve surface
            # brightness, not divide the prior by fine-grid solid angle.
            assert h.amplitude_jy == 5e-5
            with synthetic_host_context():
                op = frozen_host_operator(b.reference,native,b.shape,(3,3),'ch2',is_full_array=True)
                predictions.append(op.forward(np.full(np.prod(b.shape),h.host_mean_jy)))
    for p in predictions[1:]:
        np.testing.assert_allclose(p,predictions[0],rtol=1e-12,atol=1e-15)
