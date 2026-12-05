from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad

from halos import profiles as pr

DATA = Path(__file__).resolve().parents[1] / "data" / "rotmod"


def enclosed_mass(rho, r):
    return quad(lambda s: 4 * np.pi * s**2 * rho(s), 0, r, limit=200)[0]


def test_burkert_velocity_matches_density_integral():
    rho0, r0 = 3e7, 4.0   # Msun/kpc^3, kpc
    rho = lambda s: rho0 * r0**3 / ((s + r0) * (s**2 + r0**2))  # noqa: E731
    for r in (0.5, 4.0, 20.0):
        assert pr.v_burkert(r, rho0, r0) == pytest.approx(np.sqrt(pr.G * enclosed_mass(rho, r) / r), rel=1e-6)


def test_isothermal_velocity_matches_density_integral():
    rho0, rc = 1e8, 1.5
    rho = lambda s: rho0 / (1 + (s / rc) ** 2)  # noqa: E731
    for r in (0.3, 3.0, 30.0):
        assert pr.v_isothermal(r, rho0, rc) == pytest.approx(np.sqrt(pr.G * enclosed_mass(rho, r) / r), rel=1e-6)


def test_nfw_velocity_equals_v200_at_r200_and_matches_density():
    v200, c = 150.0, 10.0
    r200 = pr.r200_from_v200(v200)
    assert pr.v_nfw(r200, v200, c) == pytest.approx(v200, rel=1e-12)
    # mean density inside R200 is 200 x critical (rho_c = 3 H0^2 / (8 pi G))
    rho_c = 3 * pr.H0**2 / (8 * np.pi * pr.G)
    m200 = pr.m200_from_v200(v200)
    assert m200 / (4 / 3 * np.pi * r200**3) == pytest.approx(200 * rho_c, rel=1e-10)
    rs = r200 / c
    rho_s = m200 / (4 * np.pi * rs**3 * (np.log(1 + c) - c / (1 + c)))
    rho = lambda s: rho_s / ((s / rs) * (1 + s / rs) ** 2)  # noqa: E731
    r = 0.3 * r200
    assert pr.v_nfw(r, v200, c) == pytest.approx(np.sqrt(pr.G * enclosed_mass(rho, r) / r), rel=1e-5)


def test_rar_limits():
    gd = 1.2e-10
    assert pr.rar_mcgaugh(1e-8, gd) == pytest.approx(1e-8, rel=1e-3)               # Newtonian regime
    assert pr.rar_mcgaugh(1e-13, gd) == pytest.approx(np.sqrt(1e-13 * gd), rel=0.02)  # deep-MOND regime


def test_acceleration_units():
    # 200 km/s at 8 kpc (roughly the Sun) -> ~1.6e-10 m/s^2
    assert pr.accel_si(200.0, 8.0) == pytest.approx(1.62e-10, rel=0.01)


@pytest.mark.skipif(not DATA.exists(), reason="SPARC data not downloaded")
def test_sample_selection_and_synthetic_recovery():
    from halos.data import load_galaxies
    from halos.fitting import fit_galaxy

    gals = load_galaxies()
    assert 140 <= len(gals) <= 160        # Q < 3 and i >= 30 deg leaves ~150 galaxies
    g = next(x for x in gals if x.name == "NGC3198")
    # replace the observed curve by an exact Burkert + baryons model with known parameters
    true = dict(log_rho0=7.2, log_r0=1.0, log_ups_disk=np.log10(0.5))
    vb2 = 0.5 * g.v_disk * np.abs(g.v_disk) + g.v_gas * np.abs(g.v_gas)
    g.v_obs = np.sqrt(pr.v_burkert(g.r, 10 ** true["log_rho0"], 10 ** true["log_r0"]) ** 2 + vb2)
    g.e_v = np.full_like(g.v_obs, 2.0)
    res = fit_galaxy(g, "Burkert", n_steps=1500, seed=1)
    assert res.median("log_r0") == pytest.approx(true["log_r0"], abs=0.1)
    assert res.median("log_rho0") == pytest.approx(true["log_rho0"], abs=0.15)
    assert res.chi2_red < 0.5
