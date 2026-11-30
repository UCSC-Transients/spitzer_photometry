# Stage 6: positive single-band transient inference

This opt-in API and acceptance experiment extend the integrated Stage 5 model.
They do not change production fitting defaults. Scientific promotion is **not
approved**: absolute bias/coverage tolerances have not been supplied, and the
independent injections expose residual-model and grid-convergence limitations.
Numerical implementation checks and performance checks are separate gates.

## Dependency and scope

- Approved dependency: merged PR #27, commit
  `cab35d00fc2e047d1108bb5e5a03b53c860a2d4a` on `main`. Its tree equals accepted
  Stage 5 author commit `f0b0a821b32d06f41cc45a67364bf7681ddc22f3`.
- Author branch: `codex/06-transient-20261126-06`; worktree:
  `/Users/rfoley/spitzer_photometry/.worktrees/author-06-transient-20261126-06`.
  The user's original `20261126-06` launch token supplies the run suffix; after
  the user's explicit merged-dependency instruction, the actual base is the
  verified merge SHA above. No replacement dependency was invented.
- RV27-01 and RV27-03–06 remain resolved. RV27-02's original blocker is resolved.
  Its residual covariance precision-bound P3 is deferred unchanged; the saved
  near-collinear/broad-kernel probes remain in
  `docs/stage5_evidence/rv27-p3-deferred.json`. A future fix must achieve error
  <=1e-8 against the independent high-precision oracle or fail explicitly.
  Stage 5 core files and gates are unchanged. Stage 6 proposal simulation does
  not call the deferred selected-covariance routine.

## Model and posterior

`transient_campaign.infer_campaign` accepts calibrated native `Exposure` objects,
an angular GP grid, catalog stars and a separately centered nucleus, frozen
`StaticHypothesis` alternatives, and a discrete `Geometry` distribution. Supply
independently calibrated joint position/registration nodes, including source
centroid alternatives as needed; one exposure's translation is the fixed gauge.
Leaving source-centroid nodes fixed declares conditional geometry, not measured
zero uncertainty. No nuclear-residual recentering estimates this calibration.

The static model remains a nonnegative Matérn 3/2 host plus nonnegative stellar
and nuclear amplitudes. Native PRF point responses retain the instrument's flux
normalization and finite-stamp wing loss. Registration translates both the host
operator and individual sources consistently. Templates have exactly zero
transient flux. Signed calibrated background offsets are marginalized with full
within-exposure covariance; native noise is never rescaled to fit residuals.

For each epoch, the declared prior is half-normal with finite scale `s`. For a
static draw theta, residual `r=y-A theta`, native epoch columns `D`, and full
noise `N`, define `v=(diag(D.T N^-1 D)+s^-2)^-1` and
`mu=v D.T N^-1 r`. Conditional epoch flux is `Normal(mu,v)` truncated below
zero. The analytic likelihood integral contains both its Gaussian normalization
and `Phi(mu/sqrt(v))`. Cross-epoch precision must be diagonal; correlated
cross-epoch measurement noise is explicitly refused pending joint integration.
Static/geometry uncertainty still creates nonzero posterior epoch correlations.

The direct template-draw importance implementation is retained as an independent
sequential route. Its first native trial failed the fixed ESS gate (9.07 versus
256), so the campaign predeclares an exact, more efficient proposal before the
held-out experiment. Integrating an **untruncated** Gaussian flux prior gives
science covariance `N+D diag(s²) D.T`. The original static prior and each
template/science likelihood condition this Gaussian **once**. Static-negative
proposals are rejected; remaining weights are the analytic positive-flux orthant
probabilities. The evidence ratio is

```
exp(logZ_joint_Gaussian - logZ_template_Gaussian)
  * (q_joint_static_positive / q_template_static_positive)
  * 2**number_of_epochs * mean(product(Phi(mu/sqrt(v))))
```

Multiplying this ratio by the template-conditioned candidate weight gives the
joint posterior without another template likelihood factor. Independent scalar
and two-epoch joint quadrature regressions check means, covariance/cross terms
and evidence. Both proposal routes preserve the same physical posterior.
No host covariance square is formed by the proposal; Stage 5 conditional
simulation and residual-checked observation-space solves are reused.

Retain >=512 positive static draws and ESS >=max(256,1% of accepted draws) for
every candidate, even candidates with tiny mass. No failed alternative is silently
dropped. Negative standardized conditional means below -30, unsupported precision,
or insufficient memory/mass produce explicit failures without clipping or jitter.
Proposal budgets are fixed before inference. The mean Monte Carlo diagnostic is
conditional on estimated template model weights; their orthant evidence bounds
are separately recorded. Neither is added to observational noise.

## Epochs, products and probability interpretation

Inputs use UTC MJD start/end dates including exposure durations. Chronological
groups have total span <=1 day, never single-link chains exceeding that span.
An attempted addition with span >1 and <2 days is flagged and split; longer spans
are split. Templates map to -1. Boundary dates, nextafter(1 day), gaps, chained
exposures and unsorted inputs have required CI regressions.

`products/light-curve.json` contains one row per independent epoch parameter,
posterior means/medians, central 95% credible intervals, one-sided 95% upper
limits, the full epoch covariance, shared position and its covariance. Per-BCD
rows reference the same epoch flux and explicitly are not independent
measurements. Position in RA/Dec, covariance in degrees², and flux/position cross
covariance are in diagnostics. `posterior.npz` retains weights and conditional
Gaussian parameters; all original static/proposal draws remain in the run tree.
Selected host, star and nucleus/flux correlations quantify leakage.

These are **Bayesian posterior** intervals under the declared positive prior.
Central continuous-positive intervals exclude exact zero; `[0,upper95]` includes
zero with 100% frequency. This is not a 95% detection statement. Scalar
prior-predictive calibration tests this reporting convention independently;
native injection frequencies test the harder imperfect static model. Failed
injections are counted separately and cannot disappear from coverage summaries.

Held-out BCDs are excluded from template/science fitting. Their native predictions
include measurement covariance, conditional flux variance and joint static,
geometry and model covariance. Residuals are whitened by this full predictive
covariance and compared with independent posterior-predictive simulations.
Training residuals are not assumed to have unit variance.

## Reproducing the experiment

Run from the author checkout using one BLAS thread and caller-owned cache/output
directories. No new package dependency is introduced. The local read-only Python
3.11 runtime has 45 compatible packages; exact versions, calibration checksum and
paths are saved in `.test-artifacts/stage6/environment.json`.

```
python scripts/validate_stage6.py --output-dir test-results/stage6-development
python scripts/validate_stage6.py --freeze-plan --output-dir test-results/stage6-freeze
python scripts/validate_stage6.py --heldout \
  --frozen-plan test-results/stage6-freeze/plan.json \
  --output-dir test-results/stage6-heldout
```

Every destination must be new. The frozen plan checksums numerical/experiment
source, all seeds, hypotheses, priors, counts and missing science tolerances.
The final eight-seed pool is disjoint from development and Stage 1 seeds. The
estimator never receives injected flux or truth arrays; the scorer receives them
after inference. Truth is an independent continuous optical integral, with
non-GP asymmetric hosts. This is **synthetic calibration**, not real IRAC data.
All native pixels keep 15 microJy noise and independently generated 2 microJy
background uncertainty. Tests include zero/low/high flux, complex hosts, close
nuclei, phase/roll/masks, one/three/zero templates, false template verification,
modest optical/morphological mismatch and correlated geometry uncertainty.

SR=1,2,4 uses a fixed sky footprint and actual finer host grids. Repeat seeds
across SR and geometry orders 3/5 are paired comparisons, never independent
coverage trials. No-template cases must fail as non-identifiable. Likelihood-only
SVD diagnostics label other null modes even when a proper prior yields intervals.
Each run retains images, masks, errors, truth arrays, light curves, covariance,
posterior draws, solve histories, seeds, failures, plots and recursive checksums.
These generated arrays are local or CI artifacts; no private FITS is committed.

## Performance and remaining acceptance

The unchanged Stage 1 interface runs alternating isolated base/head processes
with five cold and five warm repetitions per side, one thread, complete numerical
arrays, and the existing time/memory/dispersion gates. Stage 5 small/native9
consumers remain required. The added Stage 6 consumer runs identical new inference
code against the base and head static engines, because base has no transient API.
This measures end-to-end cost and dependency regression, not a historical Stage 6
speedup. Warm measurements rebuild the operators, priors, samples and products.
All worker records must complete, match inputs/arrays, meet sampling gates and
stay within the existing hard 1 GiB RSS cap. Only the existing suspected-regression
confirmation is allowed; persistent dispersion stays unmet.

Required PR CI includes the joint oracle, native contracts, boundary/epoch tests,
small development diagnostics, and all three paired benchmark consumers. Manual
extended CI exposes the complete frozen held-out experiment and real-calibration
checks. A completed diagnostic job is not a scientific acceptance pass.

Unmet science gates include agreed bias/coverage tolerances, held-out residual
adequacy, reliable attenuation/coverage under template contamination and modest
model mismatch, SR convergence, real-BCD validation, absolute real-PRF calibration,
and continuous high-dimensional geometry integration. Real resolved-nucleus
quadrature is explicitly refused because the existing calibration convergence
gate is not certified. Real point-PRF algebra remains tested without substituting
synthetic calibration. Large observation counts retain the Stage 5 observation
covariance scaling limit. Finite-grid positive-host prior dependence is reported.

See `docs/stage6_evidence/summary.json` for the frozen run's measured results,
test counts, paired timings and artifact paths. Reviewers should independently
review the exact PR head and these unresolved gates before any promotion.

## Recorded experiment and post-unblinding correction

The frozen eight-seed experiment completed 82/90 runs and explicitly refused all
eight no-template cases. The 72 primary SR=1 completions use eight independent
noise seeds per physical case; different cases reuse seeds as paired comparisons.
The two geometry-order refinements are also paired. Do not read the plots' term
"independent injection" as 72 independent noise trials: it denotes truth generated
independently of the fitted model. Coverage is reported separately per case.

Mean bias at SR=1 ranges from -107.03 microJy (contaminated templates) to +31.89
microJy (zero flux). At 2 mJy, mean bias is -15.55 microJy. Central 95% inclusion
is 2/8 with contaminated templates and 5/8 with one template; corresponding
one-sided upper-limit inclusion is 2/8 and 3/8. Binomial intervals and all other
cases are in the JSON evidence. No threshold was selected after seeing these
results. The known-static scalar prior-predictive experiment gives 95.05% central
and 95.10% upper-limit inclusion in 2,000 trials, while exact zero has 0% central
and 100% upper-limit inclusion. That reporting check does not establish native
model coverage.

All primary held-out predictive tails are at the simulation floor, 1/513. In a
representative development zero-flux case, the observed discrepancy is 282.11
versus simulated 95th percentile 105.52; edge residual RMS is 35.73 microJy versus
17.15 microJy in the inner 5×5 pixels. This supports a finite-footprint/static
model mismatch concern; its mechanism has not been uniquely isolated. The
independent joint-oracle tests instead evaluate the posterior under the declared
likelihood and agree. Their success is therefore consistent with this failed
predictive adequacy test. No noise inflation or calibration substitution follows.

Review identified a fixture error **after unblinding**: eight original SR=2/4
pairs divided host prior mean and SD by SR². Established F interpolates
native-equivalent surface brightness (see Stage 4's units contract), so those
original pairs are invalid convergence evidence. They remain archived. The
corrected fixture keeps mean 1.2e-4 and SD 5e-5 Jy/native pixel at all SR, with a
required flat-field interpolation regression. It leaves native noise unchanged.

A separately frozen correction reran 12 fits using two reused **development**
seeds, two cases and SR=1/2/4, with no new coverage claim. All completed. Corrected
SR=4 shifts are +4.70–16.66 microJy and SR=2 shifts +2.83–6.61 microJy. Four SR=1
posterior-array comparisons are bit-for-bit identical before/after correction.
The original held-out SR=1 science and SR=1 benchmark are unaffected. Source
checksums, both plans and a reversible source patch preserve the original run.
Neither the corrected refinement nor the small geometry-order differences
(+0.24 and -2.84 microJy on two held-out seeds) establish scientific acceptance.

Local verification: 553 fast tests passed, five skipped, before the fixture-only
correction; all 28 affected Stage 6 tests then passed. Eight legacy integration
tests and six real-PRF algebra tests passed. Legacy integration warnings about
the old diagonal-GP fallback are retained and do not certify this new path. The
six affected Stage 5 dense/scalable science comparisons passed. The earlier
template-importance ESS failure and initial test-configuration failure are saved.

One predeclared local paired suite produced 80 worker records without confirmation
sets or retries. All numerical/completion/RSS checks pass. Stage 6 base→head
medians are 1.634→1.649 s cold and 1.594→1.692 s warm; maximum head RSS is 246.13
MiB. Its gates pass. Required overall local performance remains **unmet** because
Stage 1 cold (15.62% head relative MAD), Stage 5 small/warm (17.68% base MAD), and
native9/cold (13.52% base, 10.27% head MAD) exceed the unchanged 10% limit. No local
rerun was attempted. The first automatic exact-head PR CI run is a separately
declared existing gate execution; it must retain any inconclusive outcome.
