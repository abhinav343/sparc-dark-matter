"""Does the preference for cored halos depend on the LCDM concentration prior placed on NFW?

In the main analysis NFW carries an informative c-M prior while the cored halos have flat priors. This check
refits every galaxy by penalised least squares with identical nuisance priors (mass-to-light ratios, distance,
inclination) for both halos, with and without the c-M prior, and compares the minimised objectives.

Usage:  python scripts/check_concentration_prior.py     (~1 min; writes results/concentration_prior_check.json)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from halos.data import load_galaxies  # noqa: E402
from halos.fitting import LOG_UPS_BUL, LOG_UPS_DISK, UPS_SCATTER, RotationCurveModel  # noqa: E402
from halos.profiles import concentration_dutton_maccio, m200_from_v200  # noqa: E402


def best_fit(gal, halo, use_cm_prior, n_starts=8):
    model = RotationCurveModel(gal, halo)
    rng = np.random.default_rng(1)

    def residuals(theta):
        v_mod, v_obs, e_v, _, _ = model.predict(theta)
        h1, h2, log_ud, log_ub, dist, inc = (float(a[0]) for a in model._unpack(theta))
        penalty = [(log_ud - LOG_UPS_DISK) / UPS_SCATTER, (dist - gal.distance) / model.e_d,
                   (inc - gal.inclination) / model.e_i]
        if gal.has_bulge:
            penalty.append((log_ub - LOG_UPS_BUL) / UPS_SCATTER)
        if use_cm_prior:
            penalty.append((h2 - np.log10(concentration_dutton_maccio(m200_from_v200(10**h1)))) / 0.11)
        r = np.concatenate([((v_obs - v_mod) / e_v)[0], penalty])
        return np.nan_to_num(r, nan=1e3, posinf=1e3, neginf=-1e3)

    n_ups = 1 + int(gal.has_bulge)
    lo = np.array([b[0] for b in model.halo_bounds] + [-1.5] * n_ups + [0.2 * gal.distance, 11.0])
    hi = np.array([b[1] for b in model.halo_bounds] + [0.8] * n_ups + [3.0 * gal.distance, 89.9])
    best = None
    for k in range(n_starts):
        x0 = model.initial_guess()
        if k:
            for j in (0, 1):
                x0[j] = rng.uniform(lo[j] + 0.1 * (hi[j] - lo[j]), hi[j] - 0.1 * (hi[j] - lo[j]))
        x0 = np.clip(x0, lo + 1e-6, hi - 1e-6)
        fit = least_squares(residuals, x0, bounds=(lo, hi), x_scale=np.maximum(np.abs(x0), 0.1), max_nfev=300)
        if best is None or fit.cost < best.cost:
            best = fit
    return 2 * best.cost, best.x


def main():
    galaxies = load_galaxies()
    vflat = np.array([g.Vflat for g in galaxies])
    burkert = np.array([best_fit(g, "Burkert", False)[0] for g in galaxies])
    out = {"n_galaxies": len(galaxies)}
    for label, use_prior in (("with_cm_prior", True), ("free_concentration", False)):
        fits = [best_fit(g, "NFW", use_prior) for g in galaxies]
        d = np.array([f[0] for f in fits]) - burkert          # > 0: the cored halo fits better
        c = 10 ** np.array([f[1][1] for f in fits])
        out[label] = {"frac_cored_preferred": float(np.mean(d > 0)), "frac_cored_strong_gt_6": float(np.mean(d > 6)),
                      "frac_nfw_strong_lt_-6": float(np.mean(d < -6)),
                      "median_delta_vflat_lt_100": float(np.median(d[(vflat > 0) & (vflat < 100)])),
                      "median_delta_vflat_gt_150": float(np.median(d[vflat > 150])),
                      "n_c_below_2": int(np.sum(c < 2)), "n_at_lower_bound_c_1": int(np.sum(c < 1.02))}
    (ROOT / "results" / "concentration_prior_check.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
