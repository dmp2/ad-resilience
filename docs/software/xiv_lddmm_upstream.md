# xIV-LDDMM upstream: pin, known issues, contribution workflow

## Where the code lives

The hippocampal candidate pins the published QNP multi-term runtime from the dmp2
fork. See the [native draft PR](https://github.com/bcharlier/xIV-LDDMM-Particle/pull/3)
against upstream `unpack`. The parent gitlink and
`configs/xiv-lddmm-upstream-commit.txt` identify the exact tested revision.
Initialize it with `git submodule update --init vendor/xIV-LDDMM-Particle`.

The following upstream notes describe the underlying named-transform API and its migration.

`vendor/xIV-LDDMM-Particle` is a git submodule of
[bcharlier/xIV-LDDMM-Particle](https://github.com/bcharlier/xIV-LDDMM-Particle), branch
`unpack`. It is a strict fast-forward of the kstouff4 fork used until 2026-11 (47 commits
ahead, none behind). `software.xiv_lddmm_repository` in `configs/project_config.yaml`
points at it. All imports go through `src/preprocess/xmodmap_compat.py::load_xmodmap`.

Submodule remotes:

| remote | URL | role |
|---|---|---|
| `origin` | bcharlier/xIV-LDDMM-Particle | upstream of record |
| `fork` | git@github.com:dmp2/xIV-LDDMM-Particle.git | our fork: push branches here, PR to `bcharlier:unpack` |
| `kstouff4` | kstouff4/xIV-LDDMM-Particle | previous upstream (old pin `f4a071c`) |

In a fresh project checkout the submodule's `origin` is the dmp2 fork from `.gitmodules`. The table describes the development remote names used below.

`legacy/` (gitignored) is the colleague's copy of the old pin. It differs only by
removed prints, a per-instance `log`, and three extra classes
(`PiRegularizationSystemDummy`, `NoSupportRestriction`, `LossVarifoldNormBoundary_PartialNNet`).
To reproduce a pre-2026-11 run, point `software.xiv_lddmm_repository` at `legacy` and
also use the model settings of that time. The MERFISH records need both: see
"Reproducing the October 2026 MERFISH registrations" below.

## What changed upstream, and what it means here

- **Named deformation models.** `Hamiltonian(sigma, Stilde, ..., transform=NAME)` with
  NAME in `xmodmap.deformation.TRANSFORMS`: `translation`, `rotation`, `scale`, `rigid`,
  `affine` (rotation + translation + scale: one isotropic scale in 2-D, i.e. a
  similarity), `diffeo`, `rigid+diffeo`, `affine+diffeo`. `Shooting(hamiltonian, nt)` and
  `ShootingBackwards(hamiltonian, nt)` now take the Hamiltonian instead of rebuilding it.
- **`affine+diffeo` equals the old Hamiltonian.** On random 2-D and 3-D problems
  (float64, GPU), H, forward shooting and backward point/weight transport agree with
  `legacy/` to ≤ 2e-14. The new tree also fixes legacy's crash for `d = 3, dimEff = 2`.
- **`PiRegularizationSystem(zeta_S, zeta_T, w_T)`** (was `(zeta_S, nu_T)`), plus
  `Pi_ST_init(w_S)`. `PiRegularizationSystemDummy` is gone; the geometry-only fit now
  uses `PiRegularizationSystem` with weight 0.
- **Removed from `preprocess`**: `scaleDataByVolumes`, `combineFeatures`, `checkZ`,
  `findSymmetryPlane`, `makeWhole`. Nothing here used them. Added `centerData`.
- **Optimizer.** `sLBFGS` was rewritten (new line search, "safe backtrack"). The
  stopping rule now compares the losses at the start of consecutive L-BFGS steps.
  See the regression note below.
- **Plotting.** `xmodmap.plot.plot_registration_3d` (pyvista) and a VTP writer.

## Project code that uses the new API

- `src/scripts/framework_script_AtlasToSectionCrossModalBoundary.py`: `model.transform`
  (default `affine+diffeo`) and optional `model.stages: [{transform, steps}, ...]`. Each
  stage starts from the previous stage's deformed source and `pi_ST`, with fresh
  momenta, and the data loss, support and normalization stay the same. Target points are
  pulled back through the stages in reverse. A one-stage run keeps every historical
  output file and key.
  Each fit also writes `trajectory.pt`: the forward flow in mm through all stages.
- **Registration figure.** Every atlas → section fit writes `registration_t1.00.png`. It is
  upstream's `xmodmap.plot.plot_registration_2d` view (source | target | deformed, at the
  end of the flow) with labelled axes in mm, plain panel titles, a class legend, and the
  target's outline on the deformed panel. Particle area is proportional to mass, so
  expansion shows as larger discs. The 3-D fit (`framework_script_HighFieldToLowFieldIndividual.py`)
  writes upstream's pyvista `plot_registration_3d` view instead, rendered off-screen.
  pyvista 0.49.2 / vtk 9.7.2 are installed in `ad-resilience-xiv`. A rendering failure only warns.
- `python -m visualization.cli xiv-trajectory <init_dir>`: opens `trajectory.pt` interactively
  (default `--viewer 3d`, with time slider, target overlay and π_ST toggles; `--viewer 2d`
  for matplotlib). Add `--save DIR [--times ...] [--pi]` to write images instead.
- `src/scripts/framework_script_HighFieldToLowFieldIndividual.py`: `model.transform`. It
  also writes `trajectory.pt` and the same registration figure (3-D).
- `src/tests/test_xmodmap_stages.py`: stage-plan rules, and a real two-stage
  (rigid → affine+diffeo) fit with pull-back.

## Regression check: QNP H20.33.034 MTG, basin A, `r000_f0`

Same inputs, model and start as the stored legacy fit. Scores are the fixed-scale
`varifold_score_mm` (lower is better). Native loss is xmodmap's training loss.

| Run | dtype | closures | native loss | total-mass score | class score | mass-ratio p50 | hull ratio |
|---|---|---|---|---|---|---|---|
| legacy tree (stored result) | float32 | 112 | 5.316 | 0.0110 | 0.0274 | 1.033 | 1.062 |
| new tree | float32 | 98 | 7.656 | 0.0109 | 0.0405 | 1.033 | 1.060 |
| new tree + legacy `sLBFGS` | float32 | 98 | 7.656 | 0.0109 | 0.0405 | 1.033 | 1.060 |
| new tree, `quadratic_approx` line search | float32 | 48 | 17.013 | 0.0218 | 0.0943 | 1.001 | 1.001 |
| new tree, stages rigid → affine → affine+diffeo | float32 | 77 | 17.020 | 0.0217 | 0.0944 | 1.000 | 1.000 |
| new tree | float64 | 500 | 2.808 | 0.0097 | 0.0133 | 0.908 (p5 0.10, flagged) | 0.976 |

Reading:

- Up to closure 80, the legacy and new float32 trajectories agree to 4 decimals. Then
  both reach a plateau at loss 7.656, where every line-search trial differs from the
  start by about 3e-6 relative (float32 noise). The new tree takes no step there, and
  the stopping rule ends the fit. Legacy happened to find noise-level decreases and went
  on to 5.316. Swapping in the legacy optimizer does not change the new tree's result,
  so the cause is float32 roundoff (the new Hamiltonian sums the same terms in a
  different order), not the line-search rewrite.
- In float64 the new tree passes that plateau (7.656 → 5.316 → 2.808 after 500
  closures). Its scores are lower, but the mass-ratio tail is extreme (p5 0.10).
- Float64 is about 20× slower here: shooting takes 5.2 s per closure vs 0.25 s, because
  GeForce cards (RTX 2080 SUPER) run FP64 at 1/32 rate. The float64 fit took hours.
- **Decision (2026-11-12, user):** in the source | target | deformed figures, float32
  and float64 show no appreciable difference, and both fits are visibly poor.
  Precision is not the limiting factor; the model settings are (see "Tuning" below). Use float32.
- Staging works mechanically, but rigid → affine → affine+diffeo ended near-rigid: the
  deformable stage took no real step from the rigid end point. Until that is
  understood, keep the single `affine+diffeo` stage as the default.

## Tuning (QNP basin A, `r000_f0`, float32, 2026-11-12)

The question was whether the atlas needs ~0.83× scale and more deformation. Each run
changes one thing from the current model (`sigma_rkhs_mm` [2,1,0.5],
`sigma_var_mm` [2,1,0.5], `c_nonrigid` 10, `gamma` 0.1). "Global scale" is the
support-weighted least-squares similarity scale from source to deformed source.

| Run | change | total-mass | class | global scale | mass-ratio p50 |
|---|---|---|---|---|---|
| A | current model | 0.0109 | 0.0405 | 1.02 | 1.03 |
| B | kernels: RKHS [8,4,2] mm, varifold [8,4,2,1] mm | 0.0109 | 0.0616 | 1.03 | 1.02 |
| C | B + `c_nonrigid` 1 | 0.0102 | 0.0257 | 1.02 | 0.96 |
| D | C + `gamma` 0.01 | 0.0108 | 0.0261 | 1.03 | 0.98 |
| E | D, staged affine(50) → affine+diffeo(150) | 0.0159 | 0.0283 | 1.04 | 1.03 |
| F | C, atlas cropped to section footprint + 3 mm | 0.0103 | 0.0262 | 1.02 | 0.95 |
| G | C, atlas pre-shrunk to 0.85 about the section centroid | 0.0110 | 0.0232 | **1.21** (net 1.03) | 1.36 |
| H | C + `dens_sigma_mm` 1 → 0.5 (support resolves sulcal notches) | **0.0068** | **0.0201** | 1.03 | 1.02 |
| R | C with roles reversed: QNP = template, atlas (cropped to QNP footprint + 0.75 mm) = target | 0.0383* | 0.0569* | — | 0.97 |

\* R's scores are normalised by a different target, so they are not comparable with
the others. In R the section expands to cover atlas tissue that the block never
contained. Its particle masses grow with the local area, which is correct mass
bookkeeping, not invented tissue. But the distortion then sits on the data, and the
pull-back of the data is what we use. This is why the atlas stays the template.

Scores A–H above weight the deformed atlas by each run's own support (`dens_sigma_mm`),
so H's lower scores are partly a by-product of heavier censoring. Since 2026-11-13,
scores weight it by a fixed section footprint (0.5 mm, as in the rigid scan) and are
labelled "tissue mismatch" and "gray/white mismatch" (0 = identical, 1 = no overlap).

- No setting shrinks the atlas. When it starts shrunk (G), the fit re-expands it to
  ~1.03× its original size. The gray/white varifold under support censoring prefers the
  current size, as the rigid scan did (it enlarged the section 1.09×).
- In the 3-panel figure, the atlas looks too large partly because of unsupported
  overhang: the atlas window extends 3–5 mm past the section. Censoring leaves that
  overhang free, by design. `qc_warp.png` shades it out.
- `dens_sigma_mm` 0.5 (H) is the best setting so far. With the support at particle spacing, atlas tissue inside a sulcal notch is ignored rather than squeezed out. Two compression ridges remain.
- Lowering `c_nonrigid` (C) is the only weight change that helps both scores. Lowering `gamma`
  or staging adds nothing. The warps still show compression ridges, not a clean match:
  the section has deep sulcal notches that the smooth atlas plane lacks.
- Variant H is the default from 2026-11-13 (user's call). The fits remain visually poor. The remaining mismatch
  looks anatomical (plane choice, basin A vs B; atlas smoothness), not a
  weight-tuning problem.

## Reproducing the October 2026 MERFISH registrations

The tuning above was done on QNP sections, but its settings live in the YAML anchor
`&atlas_section_boundary_model`, which the MERFISH records also use. Three records in
`configs/project_config.yaml` therefore changed with it:

- `ahrav2_mtg_plane_to_strip_1194111462`
- `ahrav2_mtg_plane_to_strip_1194111462_geometry_only`
- `ahrav2_mtg_plane_to_fullsection_1194111462`

| Setting | Archived MERFISH runs (2026-10-16) | Current default |
|---|---|---|
| `software.xiv_lddmm_repository` | `legacy` | `vendor/xIV-LDDMM-Particle` |
| `sigma_rkhs_mm` | [2, 1, 0.5] | [8, 4, 2] |
| `sigma_var_mm` | [2, 1, 0.5] | [8, 4, 2, 1] |
| `dens_sigma_mm` | 1.0 | 0.5 |
| `c_nonrigid` | 10 | 1 |
| `transform` | not set (the legacy runtime has one model) | `affine+diffeo` |
| `score_footprint_sigma_mm` | not set | 0.5 |

**No saved MERFISH result uses the current defaults.** The strip and
geometry-only results in `results/registrations/` come from the October settings. The
full-section record has no saved result.

**Historical configuration: commit `2d61018efd5f4fade4bcbf5ec7d8356da72cfb66`
(2026-10-16).** Its `configs/project_config.yaml` equals the
`resolved_project_config.json` saved with both results, apart from the two path keys
added at load time. It was committed about four hours after the runs. The runs recorded
no code revision, so the configuration match is exact but the driver match is inferred.

To reproduce:

1. Check out `2d61018e` in a separate worktree, so that the configuration, driver and
   `src/preprocess/xmodmap_compat.py` come from the same revision.
2. Supply the `legacy/` runtime and the input data. Both are outside git. The `legacy/`
   copy used here has combined SHA-256 `9be6c8d8a00ea3a0cec31ec45399f01299c6eaf0589eb74b85ed179dc2076feb`, from
   `cd legacy && find xmodmap -type f -name '*.py' | LC_ALL=C sort | xargs sha256sum | sha256sum`.
   The submodule pinned at that commit (`f4a071c`) is the nearest published version. It
   lacks the three extra classes listed under "Where the code lives".
3. Write to a new `output_dir`. The record names and output paths did not change, so a
   rerun in the main checkout would overwrite the archived results.

Float32 fits can still differ in late iterations (see the regression check above).

## Pial correspondence (QNP basin A, H settings, 2026-11-13)

- The export crops the atlas plane to the section footprint (2 mm Gaussian, weight >
  0.05). Its outer edge is therefore mostly crop line, and the atlas pia is absent. With
  `support_sigma_mm` 6, the window holds 1,291 mm² of atlas (was 708), including real pia.
- At the rigid placement the white-matter bands already line up. The section's right
  edge is a block cut, where the atlas white matter continues.
- Censoring leaves atlas tissue beyond the section free, so only a wider support pulls the
  atlas pia onto the section's pia. Median distance from the section's pia (ribbon,
  depth ≤ 100 µm) to the nearest atlas pia:

| Fit (wide window) | median | 90th percentile | tissue / gray-white mismatch | mass-ratio p5 |
|---|---|---|---|---|
| rigid placement | 3.49 mm | 9.06 mm | — | — |
| support 0.5 mm (H) | 5.21 mm | 10.38 mm | 0.057 / 0.080 | 0.23 |
| support 2 mm | 3.02 mm | 9.18 mm | 0.067 / 0.088 | 0.15 |
| support 4 mm | 2.51 mm | 8.71 mm | 0.128 / 0.158 | 0.11 |

- With support 4 mm, the lateral surface and most of the gyral crown match, through
  expansion with mass increase. The section's sulci have no atlas pia within reach (the
  90th percentile stays ~9 mm): the population atlas lacks them, and a diffeomorphism
  cannot create a sulcus. Pial matching costs strong compression elsewhere (mass-ratio
  p5 0.11) and worse mismatch scores.

## Known upstream issues at `67a7538`

| # | Issue | Effect | Bridge here | Fix branch (submodule, local) |
|---|---|---|---|---|
| 1 | `sLBFGS` imports private `torch.optim.optimizer._to_scalar` (torch ≥ 2.8) | `import xmodmap` fails on our torch 2.7.1 | `xmodmap_compat._ensure_torch_to_scalar` | `fix/torch-to-scalar-fallback` |
| 2 | `CrossModalityBoundary.__init__` skips `Model.__init__` | first closure raises `AttributeError: ... 'logs'` | `xmodmap_compat.instantiate_model` | `fix/boundary-model-init` |
| 3 | `Model.precond = lambda *x: x` is bound on access | `init()` without `precond=` raises `TypeError` | none needed (we always pass `precond`) | `fix/model-default-precond` |
| 4 | `Model.resume` restores `log` but not `logs` | first convergence check after resume raises `IndexError` | `xmodmap_compat.resume_model` | not yet written |
| 5 | strong-Wolfe "safe backtrack" + start-of-step stopping rule | a float32 plateau can end a fit early; see the table above | none: float32 is the default, since float64 changed nothing visible | not yet written |
| 6 | 2-D support `LossVarifoldNormBoundary_Partial.densityWeight` min-max normalises over the current source | a pose with no target overlap gives 0/0, a NaN data loss; line-search trials there stall rigid fits (QNP insula start) | none | **fixed on `feat/multi-term-varifold`**: weights 0 at zero overlap (loss = target-self), 1 when all densities are equal and positive; the original expression otherwise (bitwise) |
| 7 | `Model.closure` replaces a NaN loss with the Python float `inf` | `Model.optimize` then fails on `loss_step.detach()` | none | **fixed on `feat/multi-term-varifold`** (a non-finite start loss stops with `nonfinite_loss`) |
| 8 | `Model.stoppingCondition` prints "Local minimum reached" whenever two start-of-step losses agree to 1e-5, including after a step whose line searches all returned zero length | every QNP fit so far (E1 λ 0 included) actually stopped on such a no-progress step, at max \|grad\| 28–243: the float32 stop of issue 5, mislabelled | none | **reporting fixed on `feat/multi-term-varifold`**: `sLBFGS.step_report` + `Model.stop_reason` (`line_search_no_decrease`, `line_search_nonfinite`, `loss_change_below_tolerance`, `max_iterations`, `nonfinite_loss`); stopping time and iterates unchanged |

Each bridge is a no-op once the upstream fix lands, so it can be deleted then.

## Multi-term varifold branch (`feat/multi-term-varifold`, 2026-11-17)

This branch is in the submodule, off the pin `67a7538`. It is checked out in `vendor/`
and its changes are **uncommitted**: not pushed, no PR, superproject pointer unchanged.
It adds extra image-varifold terms on the same deformed source, for the QNP anatomical
term (`docs/archive/section_mapping/qnp_anatomical_supervision.md`):

- `xmodmap/distance/LossVarifoldNormCensored.py`
  - `LossVarifoldNormCensored`: varifold norm with the source weights multiplied by fixed
    censor fields (no parameters).
  - `normalize_to_target()`: start-independent normalisation; a complete miss costs
    sum 0.6/sigma.
  - `SmoothedIndicatorField`: a Gaussian-smoothed indicator set built from particle masses.
- `xmodmap/model/CrossModalityBoundaryMultiTerm.py`
  - `CrossModalityBoundaryMultiTerm`: subclass of `CrossModalityBoundary`; extra
    `VarifoldTerm`s on the same shot `(qx1, qw1)`.
  - `loss` returns the 4 base terms followed by the extra terms. A weight-0 term adds an
    exact 0 and is not evaluated.
  - `components()` gives the unweighted data terms.
  - `CrossModalityBoundary` itself is untouched, so the branch does not conflict with
    `feat/landmark-varifold`. A model with landmarks *and* extra terms would need both on
    one class.
- Fixed feature maps: `CrossModalityBoundaryMultiTerm` does not evaluate a pi regulariser whose weight is 0 (exact
  0 instead). KL(pi) of an identity is 0 * log 0 = NaN, and a zero weight would not remove it. This lets a fixed
  identity map (`SingleModality`'s formulation) be used with the boundary support and extra terms.
- Zero-overlap support and stop reporting (issues 6–8): `LossVarifoldNormBoundary_Partial.densityWeight`,
  `optimizer/sLBFGS.py` (bookkeeping only), `model/Model.py`. Tests:
  `unittests/test_zero_overlap_support.py` (6; 5 fail on the pristine pin).
- `unittests/test_multi_term_varifold.py` (19 tests; the uncensored, censors=() form is covered too):
  - the field and the censored loss;
  - positive-only behaviour on a toy with three identical gyri;
  - float64 finite-difference gradients (rigid and similarity);
  - additivity of the term gradients;
  - a weight-0 fit bitwise equal to the base fit (fresh process).

## Contributing

1. Fork: `dmp2/xIV-LDDMM-Particle` (created 2026-11-09).
2. In the submodule: `git remote add fork git@github.com:dmp2/xIV-LDDMM-Particle.git`.
   Branch from `origin/unpack`, commit, then `git push -u fork <branch>`.
3. Open a PR: `gh pr create --repo bcharlier/xIV-LDDMM-Particle --base unpack --head dmp2:<branch>`.
   Fix branches already on the fork: `fix/torch-to-scalar-fallback`,
   `fix/boundary-model-init` and `fix/model-default-precond` (one commit each on `67a7538`).
4. Pull upstream: `git fetch origin && git switch unpack && git merge --ff-only origin/unpack`.
   Then commit the new submodule pointer in this repository.
5. Keep the superproject pinned to a commit that is reachable from a public remote.
   If we need an unmerged fix, push an integration branch to the fork, then switch
   `.gitmodules` to the fork with `git submodule sync`, with `origin` = fork and an
   `upstream` remote = bcharlier.
