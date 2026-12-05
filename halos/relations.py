"""Population-level scaling relations: the radial acceleration relation and baryonic Tully-Fisher.

Both are fitted with a Gaussian likelihood that includes the measurement errors and a free intrinsic
scatter, sampled with emcee.
"""
from __future__ import annotations

import emcee
import numpy as np

from .data import Galaxy
from .profiles import accel_si, rar_mcgaugh

LN10 = np.log(10)


def rar_points(galaxies: list[Galaxy], ups_disk=0.5, ups_bul=0.7, max_rel_err=0.1):
    """Acceleration pairs (g_bar, g_obs) and the error on log g_obs, using the SPARC cuts of
    Lelli et al. (2017): points with relative velocity error below 10%."""
    gb, go, e, gal_id, rad = [], [], [], [], []
    for k, g in enumerate(galaxies):
        vb2 = g.v_bar_sq(ups_disk, ups_bul)
        ok = (g.v_obs > 0) & (g.e_v / g.v_obs < max_rel_err) & (vb2 > 0)
        gb.append(accel_si(np.sqrt(vb2[ok]), g.r[ok]))
        go.append(accel_si(g.v_obs[ok], g.r[ok]))
        e.append(2 * g.e_v[ok] / g.v_obs[ok] / LN10)    # sigma(log g) = 2 sigma_V / (V ln 10)
        gal_id.append(np.full(ok.sum(), k)); rad.append(g.r[ok])
    return (np.concatenate(gb), np.concatenate(go), np.concatenate(e), np.concatenate(gal_id), np.concatenate(rad))


def fit_rar(g_bar, g_obs, e_log, n_steps=3000, seed=1):
    """Fit log g_dagger and the intrinsic scatter (dex) of the McGaugh et al. (2016) relation."""
    x, y = np.log10(g_bar), np.log10(g_obs)

    def log_prob(t):
        t = np.atleast_2d(t)
        lg, s = t[:, 0:1], t[:, 1:2]
        pred = np.log10(rar_mcgaugh(10 ** x[None, :], 10 ** lg))
        var = e_log[None, :] ** 2 + s**2
        lp = -0.5 * np.sum((y[None, :] - pred) ** 2 / var + np.log(var), axis=1)
        lp[(t[:, 1] <= 0) | (t[:, 1] > 1) | (t[:, 0] < -12) | (t[:, 0] > -8)] = -np.inf
        return lp

    rng = np.random.default_rng(seed)
    p0 = np.column_stack([-9.92 + 0.01 * rng.standard_normal(24), 0.1 + 0.005 * rng.standard_normal(24)])
    s = emcee.EnsembleSampler(24, 2, log_prob, vectorize=True)
    s.run_mcmc(p0, n_steps, progress=False)
    return s.get_chain(discard=n_steps // 3, flat=True, thin=5)


def btfr_data(galaxies: list[Galaxy], ups_disk=0.5, helium=1.33):
    """Baryonic mass M_b = Ups_d L[3.6] + 1.33 M_HI and flat velocity, with log-space errors."""
    rows = []
    for g in galaxies:
        if g.Vflat <= 0 or g.e_Vflat <= 0:
            continue
        m_star, m_gas = ups_disk * g.L36 * 1e9, helium * g.MHI * 1e9
        mb = m_star + m_gas
        # 0.1 dex on Ups (stellar part) and the distance error (M ~ D^2), added in quadrature
        e_star = m_star * 0.1 * LN10
        e_dist = mb * 2 * g.e_distance / g.distance
        e_logm = np.hypot(e_star, e_dist) / (mb * LN10)
        rows.append((np.log10(g.Vflat), g.e_Vflat / (g.Vflat * LN10), np.log10(mb), e_logm, g.name))
    a = np.array([r[:4] for r in rows], float)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3], [r[4] for r in rows]


def fit_line_with_scatter(x, ex, y, ey, x0=2.0, n_steps=4000, seed=2, orthogonal=True):
    """Fit y = a (x - x0) + b with intrinsic scatter and errors on both axes.

    With ``orthogonal=True`` the intrinsic scatter is perpendicular to the line (Hogg, Bovy & Lang 2010,
    sec. 7), the convention used for the SPARC BTFR (Lelli et al. 2019); otherwise it is vertical.
    Returns posterior samples of (a, b, sigma_int).
    """
    def log_prob(t):
        t = np.atleast_2d(t)
        a, b, s = t[:, 0:1], t[:, 1:2], t[:, 2:3]
        resid2 = (y[None, :] - a * (x[None, :] - x0) - b) ** 2
        if orthogonal:
            norm = 1 + a**2
            var = (ey[None, :] ** 2 + (a * ex[None, :]) ** 2) / norm + s**2
            resid2 = resid2 / norm
        else:
            var = ey[None, :] ** 2 + (a * ex[None, :]) ** 2 + s**2
        lp = -0.5 * np.sum(resid2 / var + np.log(var), axis=1)
        lp[(t[:, 2] <= 0) | (t[:, 2] > 2)] = -np.inf
        return lp

    rng = np.random.default_rng(seed)
    p0 = np.column_stack([3.8 + 0.05 * rng.standard_normal(24), 10.0 + 0.05 * rng.standard_normal(24),
                          0.05 + 0.01 * rng.random(24)])
    s = emcee.EnsembleSampler(24, 3, log_prob, vectorize=True)
    s.run_mcmc(p0, n_steps, progress=False)
    return s.get_chain(discard=n_steps // 3, flat=True, thin=5)
