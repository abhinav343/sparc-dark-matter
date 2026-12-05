"""Bayesian rotation-curve decomposition for one galaxy.

V_model^2(R) = V_halo^2(R) + Ups_d (D/D0) Vd|Vd| + Ups_b (D/D0) Vb|Vb| + (D/D0) Vg|Vg|

Nuisance parameters follow Li, Lelli, McGaugh & Schombert (2020, ApJS 247, 31):
  * stellar mass-to-light ratios, log-normal priors around Ups_d = 0.5, Ups_b = 0.7 (0.1 dex);
  * distance D, Gaussian prior from the SPARC table (radii scale as D, baryonic velocities as sqrt D);
  * inclination i, Gaussian prior (observed velocities scale as sin i0 / sin i).
Halo priors: for NFW, log c follows the LCDM concentration-mass relation (Dutton & Maccio 2014,
0.11 dex scatter); cored halos have broad log-uniform priors on their density and radius.
"""
from __future__ import annotations

from dataclasses import dataclass

import emcee
import numpy as np
from scipy.optimize import minimize

from .data import Galaxy
from .profiles import concentration_dutton_maccio, m200_from_v200, v_burkert, v_isothermal, v_nfw

LOG_UPS_DISK, LOG_UPS_BUL, UPS_SCATTER = np.log10(0.5), np.log10(0.7), 0.1

HALOS = {
    # name: (parameter names, (low, high) uniform bounds for each halo parameter)
    "NFW": (["log_v200", "log_c"], [(1.0, 3.0), (0.0, 2.0)]),
    "Burkert": (["log_rho0", "log_r0"], [(4.0, 10.5), (-1.0, 2.5)]),
    "ISO": (["log_rho0", "log_rc"], [(4.0, 11.0), (-2.0, 2.0)]),
}


@dataclass
class FitResult:
    galaxy: str
    halo: str
    names: list
    samples: np.ndarray
    chi2_min: float
    n_points: int
    n_params: int
    best: np.ndarray
    acceptance: float

    @property
    def chi2_red(self) -> float:
        return self.chi2_min / max(self.n_points - self.n_params, 1)

    @property
    def bic(self) -> float:
        return self.chi2_min + self.n_params * np.log(self.n_points)

    def median(self, name: str) -> float:
        return float(np.median(self.samples[:, self.names.index(name)]))


class RotationCurveModel:
    def __init__(self, gal: Galaxy, halo: str):
        self.gal, self.halo = gal, halo
        halo_names, self.halo_bounds = HALOS[halo]
        self.names = halo_names + ["log_ups_disk"] + (["log_ups_bul"] if gal.has_bulge else []) + ["distance", "inclination"]
        self.ndim = len(self.names)
        self.sin_i0 = np.sin(np.radians(gal.inclination))
        self.e_d = max(gal.e_distance, 0.01 * gal.distance)
        self.e_i = max(gal.e_inclination, 1.0)

    def _unpack(self, theta):
        t = np.atleast_2d(theta)
        h1, h2, lud = t[:, 0], t[:, 1], t[:, 2]
        k = 3
        lub = t[:, k] if self.gal.has_bulge else np.full(len(t), LOG_UPS_BUL)
        k += int(self.gal.has_bulge)
        return h1, h2, lud, lub, t[:, k], t[:, k + 1]

    def v_halo(self, r, h1, h2):
        if self.halo == "NFW":
            return v_nfw(r, 10 ** h1, 10 ** h2)
        if self.halo == "Burkert":
            return v_burkert(r, 10 ** h1, 10 ** h2)
        return v_isothermal(r, 10 ** h1, 10 ** h2)

    def predict(self, theta, r_scale=True):
        """Model and observed velocities (both corrected to the sampled D and i), shape (k, n_points)."""
        g = self.gal
        h1, h2, lud, lub, dist, inc = (a[:, None] for a in self._unpack(theta))
        f_d = dist / g.distance
        r = g.r[None, :] * f_d
        v_bar2 = f_d * (10 ** lud * g.v_disk * np.abs(g.v_disk) + 10 ** lub * g.v_bul * np.abs(g.v_bul)
                        + g.v_gas * np.abs(g.v_gas))
        v_mod = np.sqrt(np.clip(self.v_halo(r, h1, h2) ** 2 + v_bar2, 0, None))
        scale = self.sin_i0 / np.sin(np.radians(inc))
        return v_mod, g.v_obs[None, :] * scale, g.e_v[None, :] * scale, v_bar2, r

    def chi2(self, theta):
        v_mod, v_obs, e_v, _, _ = self.predict(theta)
        return np.sum(((v_obs - v_mod) / e_v) ** 2, axis=1)

    def log_prior(self, theta):
        t = np.atleast_2d(theta)
        h1, h2, lud, lub, dist, inc = self._unpack(t)
        lp = np.zeros(len(t))
        for j, (lo, hi) in enumerate(self.halo_bounds):
            lp[(t[:, j] < lo) | (t[:, j] > hi)] = -np.inf
        lp += -0.5 * ((lud - LOG_UPS_DISK) / UPS_SCATTER) ** 2
        if self.gal.has_bulge:
            lp += -0.5 * ((lub - LOG_UPS_BUL) / UPS_SCATTER) ** 2
        lp += -0.5 * ((dist - self.gal.distance) / self.e_d) ** 2
        lp += -0.5 * ((inc - self.gal.inclination) / self.e_i) ** 2
        lp[(dist <= 0) | (inc <= 10) | (inc >= 90)] = -np.inf
        if self.halo == "NFW":
            v200 = 10 ** h1
            lp += -0.5 * ((h2 - np.log10(concentration_dutton_maccio(m200_from_v200(v200)))) / 0.11) ** 2
        return lp

    def log_prob(self, theta):
        lp = self.log_prior(theta)
        out = np.full(len(lp), -np.inf)
        ok = np.isfinite(lp)
        if ok.any():
            c2 = self.chi2(np.atleast_2d(theta)[ok])
            out[ok] = lp[ok] - 0.5 * np.where(np.isfinite(c2), c2, np.inf)
        return np.where(np.isfinite(out), out, -np.inf)

    def initial_guess(self):
        mid = [0.5 * (lo + hi) for lo, hi in self.halo_bounds]
        if self.halo == "NFW":
            mid = [np.log10(max(self.gal.Vflat, 30.0) / 0.9 if self.gal.Vflat > 0 else 100.0), 1.0]
        nuis = [LOG_UPS_DISK] + ([LOG_UPS_BUL] if self.gal.has_bulge else []) + [self.gal.distance, self.gal.inclination]
        return np.array(mid + nuis)


def fit_galaxy(gal: Galaxy, halo: str, n_walkers: int = 32, n_steps: int = 3000, seed: int = 0) -> FitResult:
    model = RotationCurveModel(gal, halo)
    rng = np.random.default_rng(seed)

    # maximum a posteriori from a handful of starts (halo parameters drawn from the prior box)
    best_x, best_f = None, np.inf
    base = model.initial_guess()
    for k in range(6):
        x0 = base.copy()
        if k > 0:
            for j, (lo, hi) in enumerate(model.halo_bounds):
                x0[j] = rng.uniform(lo + 0.1 * (hi - lo), hi - 0.1 * (hi - lo))
        r = minimize(lambda t: -model.log_prob(t)[0] if np.all(np.isfinite(t)) else np.inf, x0, method="Nelder-Mead",
                     options={"maxiter": 6000, "xatol": 1e-5, "fatol": 1e-5})
        if np.isfinite(r.fun) and np.all(np.isfinite(r.x)) and r.fun < best_f:
            best_x, best_f = r.x, r.fun
    if best_x is None:
        best_x = base

    scales = np.array([0.02] * 2 + [0.02] * (model.ndim - 4) + [0.01 * gal.distance + 1e-3, 0.5])
    p0 = best_x + scales * rng.standard_normal((n_walkers, model.ndim))
    bad = ~np.all(np.isfinite(p0), axis=1)
    p0[bad] = best_x
    bad = ~np.isfinite(model.log_prob(p0))
    p0[bad] = best_x + 1e-4 * rng.standard_normal((bad.sum(), model.ndim))
    sampler = emcee.EnsembleSampler(n_walkers, model.ndim, model.log_prob, vectorize=True,
                                    moves=[(emcee.moves.DEMove(), 0.8), (emcee.moves.StretchMove(), 0.2)])
    sampler.run_mcmc(p0, n_steps, progress=False)
    flat = sampler.get_chain(discard=n_steps // 3, thin=10, flat=True)
    chi2_samples = model.chi2(flat)
    chi2_min = float(min(np.min(chi2_samples), model.chi2(best_x[None])[0]))
    best = best_x if model.chi2(best_x[None])[0] <= np.min(chi2_samples) else flat[np.argmin(chi2_samples)]
    return FitResult(gal.name, halo, model.names, flat, chi2_min, len(gal.r), model.ndim, best,
                     float(np.mean(sampler.acceptance_fraction)))
