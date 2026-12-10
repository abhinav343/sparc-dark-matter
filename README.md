# Dark-matter halos of 149 disk galaxies (SPARC)

![tests](https://github.com/abhinav343/sparc-dark-matter/actions/workflows/tests.yml/badge.svg)

Do galaxies live in the cuspy dark-matter halos predicted by cold-dark-matter simulations, or in
halos with constant-density cores? This project fits **every rotation curve in the SPARC database**
with three halo models in a fully Bayesian way, then looks at the population as a whole: the
cusp–core problem, halo scaling laws, the radial acceleration relation and the baryonic
Tully–Fisher relation.

![Rotation-curve decompositions](figures/rotation_curves.png)

## Key results

| Analysis | This work | Literature |
|---|---|---|
| Galaxies whose rotation curve prefers a **cored** (Burkert) over a **cuspy** (NFW) halo | **71%** (39% strongly, ΔBIC > 6) | cores common in dwarfs, e.g. de Blok 2010; Li et al. 2020 |
| Galaxies strongly preferring NFW (ΔBIC < −6) | 13% | |
| Median reduced χ²: NFW / Burkert / pseudo-isothermal | 1.55 / 0.73 / 0.70 | |
| Median ΔBIC (NFW − Burkert), dwarfs with V<sub>flat</sub> < 100 km/s vs. V<sub>flat</sub> > 150 km/s | **7.6 vs. 1.1** | the problem is concentrated in dwarfs |
| Burkert core surface density log(ρ₀r₀) [M☉ pc⁻²] | **2.21** (scatter 0.47 dex, 127 galaxies) | 2.15 ± 0.2 (Donato et al. 2009) |
| Radial acceleration relation, g† [10⁻¹⁰ m s⁻²] | **1.17 ± 0.02** | 1.20 ± 0.02 ± 0.24 (Lelli et al. 2017) |
| RAR observed / intrinsic scatter [dex] | 0.133 / 0.123 | 0.13 / ≲0.11 (Lelli et al. 2017) |
| Baryonic Tully–Fisher slope (orthogonal scatter) | **3.83 ± 0.08** | 3.85 ± 0.09 (Lelli et al. 2019) |

The headline numbers are reproduced to within the quoted uncertainties of the published analyses,
which validates the pipeline. The per-galaxy halo fits follow the approach of Li et al. (2020), who
compare a larger set of halo models on the same data.

**Robustness to the NFW prior.** In the main fits NFW carries a concentration prior that the cored halos
do not have. Refitting by penalised least squares with identical nuisance priors
(`scripts/check_concentration_prior.py`), cored halos are preferred in **69%** of galaxies when the NFW
concentration is free and in **77%** when it has the prior. With free concentration the preference
vanishes in massive galaxies (median Δ = 0.6 for V<sub>flat</sub> > 150 km/s) but not in dwarfs (8.5).

## What is done, and how

**Data.** SPARC (Lelli, McGaugh & Schombert 2016): 175 late-type galaxies with HI/Hα rotation curves
and Spitzer 3.6 μm photometry, which gives the velocity contributions of gas, stellar disk and bulge.
Standard quality cuts (quality flag Q < 3, inclination ≥ 30°) leave **149 galaxies and 3,152 points**.

**Mass model.** For every galaxy

V²<sub>model</sub>(R) = V²<sub>halo</sub>(R) + Υ<sub>d</sub> V<sub>d</sub>|V<sub>d</sub>| + Υ<sub>b</sub> V<sub>b</sub>|V<sub>b</sub>| + V<sub>g</sub>|V<sub>g</sub>|,

with three halo families:

* **NFW** (cuspy, ρ ∝ r⁻¹ at the centre; the ΛCDM prediction), parameterised by V₂₀₀ and c₂₀₀ with
  the Dutton & Macciò (2014) concentration–mass relation as a prior;
* **Burkert** (cored);
* **pseudo-isothermal** (cored).

**Nuisance parameters are marginalised, not fixed** (following Li et al. 2020): stellar
mass-to-light ratios (log-normal priors, 0.1 dex), the galaxy distance (Gaussian prior; radii scale
∝ D and baryonic velocities ∝ √D) and the inclination (observed velocities scale ∝ 1/sin i).

**Inference.** Maximum-a-posteriori starts from several points, then `emcee` (differential-evolution
moves) for each of the 447 galaxy–model combinations, run in parallel. All models have the same
number of parameters, so ΔBIC = Δχ²<sub>min</sub>.

**Scaling relations.** The radial acceleration relation (g<sub>obs</sub> against g<sub>bar</sub>) and
the baryonic Tully–Fisher relation are fitted with likelihoods that include measurement errors on
both axes and a free intrinsic scatter (Hogg, Bovy & Lang 2010). For the BTFR, the scatter is taken
orthogonal to the relation, as in the SPARC papers. With vertical scatter the slope drops to
3.62 ± 0.08: the choice of estimator matters at the 2σ level, and both numbers are reported.

## Figures

| | |
|---|---|
| ![](figures/cusp_core.png) | ![](figures/halo_scaling.png) |
| ![](figures/radial_acceleration_relation.png) | ![](figures/baryonic_tully_fisher.png) |

## Reproduce

```bash
pip install -r requirements-dev.txt
pytest -q                               # unit tests: halo profiles vs numerical integration, synthetic recovery
python scripts/run_analysis.py          # ~1 h on 4 cores; fits are cached in results/
python scripts/check_concentration_prior.py   # robustness of the cored-halo preference
```

The SPARC data files are included in `data/` (public, from astroweb.cwru.edu/SPARC).

## Repository layout

```
halos/
  data.py        SPARC table + rotation-curve readers, quality cuts
  profiles.py    NFW, Burkert, pseudo-isothermal; c–M relation; RAR function
  fitting.py     per-galaxy Bayesian model (nuisance parameters, priors, emcee)
  relations.py   RAR and BTFR fits with intrinsic scatter
scripts/run_analysis.py   full pipeline, figures and results/summary.json
tests/                    analytic and synthetic-data tests
```

## Limitations

* Halo models are fitted independently per galaxy. A hierarchical model would share information on
  Υ and c across the population.
* NFW fits use the ΛCDM concentration prior on purpose, because that is the cosmological prediction
  being tested. With free c, 43 of 149 galaxies prefer c < 2 (33 sit at the lower bound c = 1), far below
  what ΛCDM halos of these masses should have.
* Non-circular motions and pressure support are not modelled. These matter most in the inner regions
  of dwarfs, where the cusp–core difference is largest.

## References

Lelli, McGaugh & Schombert 2016, AJ 152, 157 · Lelli et al. 2017, ApJ 836, 152 · Lelli et al. 2019,
MNRAS 484, 3267 · Li, Lelli, McGaugh & Schombert 2020, ApJS 247, 31 · Navarro, Frenk & White 1996,
ApJ 462, 563 · Burkert 1995, ApJ 447, L25 · Donato et al. 2009, MNRAS 397, 1169 · de Blok 2010,
Adv. Astron. 789293 · Dutton & Macciò 2014, MNRAS 441, 3359 · McGaugh, Lelli & Schombert 2016,
PRL 117, 201101 · Foreman-Mackey et al. 2013, PASP 125, 306 · Hogg, Bovy & Lang 2010, arXiv:1008.4686

---
Abhinav Gupta · MIT licence
