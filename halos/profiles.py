"""Dark-matter halo rotation curves and the radial acceleration relation.

Units: kpc, km/s, solar masses. G = 4.30091e-6 kpc (km/s)^2 / Msun.
"""
from __future__ import annotations

import numpy as np

G = 4.30091e-6          # kpc (km/s)^2 / Msun
H0 = 73.0 / 1000.0      # km/s/kpc, consistent with the SPARC Hubble-flow distances
KPC_M = 3.0856775814913673e19
KMS_M = 1.0e3


# ------------------------------------------------------------------ NFW (cuspy, LCDM)
def r200_from_v200(v200):
    """R200 such that the mean density inside is 200 x critical: V200 = 10 H0 R200."""
    return np.asarray(v200) / (10.0 * H0)


def v_nfw(r, v200, c):
    """NFW circular velocity (Navarro, Frenk & White 1996); inner density rho ~ r^-1."""
    x = np.asarray(r) / r200_from_v200(v200)
    m = lambda y: np.log1p(y) - y / (1.0 + y)  # noqa: E731
    return v200 * np.sqrt(m(c * x) / (x * m(c)))


def concentration_dutton_maccio(m200):
    """Median c200(M200) at z = 0 for Planck cosmology (Dutton & Maccio 2014), scatter ~0.11 dex."""
    return 10 ** (0.905 - 0.101 * np.log10(np.asarray(m200) / (1e12 / 0.7)))


def m200_from_v200(v200):
    return np.asarray(v200) ** 2 * r200_from_v200(v200) / G


# ------------------------------------------------------------------ cored profiles
def v_burkert(r, rho0, r0):
    """Burkert (1995) halo, rho = rho0 r0^3 / ((r + r0)(r^2 + r0^2)): constant-density core."""
    x = np.asarray(r) / r0
    mass = np.pi * rho0 * r0**3 * (np.log1p(x**2) + 2 * np.log1p(x) - 2 * np.arctan(x))
    return np.sqrt(G * mass / np.asarray(r))


def v_isothermal(r, rho0, rc):
    """Pseudo-isothermal sphere, rho = rho0 / (1 + (r/rc)^2)."""
    r = np.asarray(r)
    return np.sqrt(4 * np.pi * G * rho0 * rc**2 * (1.0 - rc / r * np.arctan(r / rc)))


# ------------------------------------------------------------------ radial acceleration relation
def accel_si(v_kms, r_kpc):
    """Centripetal acceleration V^2 / R in m s^-2 (signed by V^2 for baryons)."""
    return (np.asarray(v_kms) * KMS_M) ** 2 / (np.asarray(r_kpc) * KPC_M)


def rar_mcgaugh(g_bar, g_dagger=1.2e-10):
    """g_obs = g_bar / (1 - exp(-sqrt(g_bar / g_dagger)))  (McGaugh, Lelli & Schombert 2016)."""
    g_bar = np.asarray(g_bar)
    return g_bar / (-np.expm1(-np.sqrt(g_bar / g_dagger)))
