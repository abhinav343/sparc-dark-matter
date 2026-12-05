"""SPARC dark-matter analysis.

1. Bayesian fits of NFW, Burkert and pseudo-isothermal halos to every rotation curve (parallel)
2. The cusp-core comparison: which halo shape do real galaxies prefer, and does it depend on mass?
3. Halo scaling: NFW concentration-mass relation and the Burkert "constant surface density" rho0 * r0
4. The radial acceleration relation (g_dagger and intrinsic scatter)
5. The baryonic Tully-Fisher relation (slope and intrinsic scatter)

Usage:  python scripts/run_analysis.py [--steps 2500] [--workers 6]
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import zlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from halos.data import load_galaxies  # noqa: E402
from halos.fitting import HALOS, RotationCurveModel, fit_galaxy  # noqa: E402
from halos.profiles import concentration_dutton_maccio, m200_from_v200, rar_mcgaugh  # noqa: E402
from halos.relations import btfr_data, fit_line_with_scatter, fit_rar, rar_points  # noqa: E402

FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})
COL = {"NFW": "#c05621", "Burkert": "#2b6cb0", "ISO": "#2f855a", "gas": "#38a169", "disk": "#d69e2e", "bul": "#9b2c2c"}
SHOWCASE = ["DDO154", "NGC3198", "NGC2403", "UGC00128", "NGC6503", "IC2574"]


def _fit_one(args):
    gal, halo, steps = args
    r = fit_galaxy(gal, halo, n_steps=steps, seed=zlib.crc32(f"{gal.name}|{halo}".encode()))
    pct = {n: np.percentile(r.samples[:, i], [16, 50, 84]).tolist() for i, n in enumerate(r.names)}
    rng = np.random.default_rng(0)
    keep = r.samples[rng.choice(len(r.samples), min(200, len(r.samples)), replace=False)]
    return {"galaxy": gal.name, "halo": halo, "chi2_min": r.chi2_min, "n_points": r.n_points, "n_params": r.n_params,
            "chi2_red": r.chi2_red, "bic": r.bic, "acceptance": r.acceptance, "percentiles": pct,
            "names": r.names, "best": r.best.tolist(), "draws": keep}


def main(steps: int, workers: int):
    t0 = time.time()
    gals = load_galaxies()
    by_name = {g.name: g for g in gals}
    print(f"{len(gals)} galaxies, {sum(len(g.r) for g in gals)} rotation-curve points", flush=True)

    cache = RES / f"fits_cache_{steps}.pkl"
    if cache.exists():
        results = pickle.loads(cache.read_bytes())
        print(f"  loaded {len(results)} cached fits", flush=True)
    else:
        jobs = [(g, h, steps) for g in gals for h in HALOS]
        results = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for k, res in enumerate(ex.map(_fit_one, jobs, chunksize=2)):
                results.append(res)
                if (k + 1) % 45 == 0:
                    print(f"  {k + 1}/{len(jobs)} fits ({time.time() - t0:.0f}s)", flush=True)
        cache.write_bytes(pickle.dumps(results))

    rows = []
    draws = {}
    for r in results:
        row = {"galaxy": r["galaxy"], "halo": r["halo"], "chi2_min": r["chi2_min"], "chi2_red": r["chi2_red"],
               "n_points": r["n_points"], "bic": r["bic"], "acceptance": r["acceptance"]}
        for n, (lo, med, hi) in r["percentiles"].items():
            row[n] = med; row[n + "_lo"] = lo; row[n + "_hi"] = hi
        rows.append(row)
        draws[f"{r['galaxy']}|{r['halo']}"] = r["draws"]
    fits = pd.DataFrame(rows)
    fits.to_csv(RES / "halo_fits.csv", index=False, float_format="%.5g")
    np.savez_compressed(RES / "posterior_draws.npz", **{k.replace("|", "__"): v for k, v in draws.items()})

    summary = {"n_galaxies": len(gals), "n_points": int(sum(len(g.r) for g in gals)), "mcmc_steps": steps}
    summary.update(cusp_core(fits, by_name))
    summary.update(halo_scaling(fits))
    summary.update(rar(gals))
    summary.update(btfr(gals))
    plot_showcase(by_name, results)
    summary["runtime_s"] = time.time() - t0
    (RES / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, dict)}, indent=1))
    print(f"done in {time.time() - t0:.0f}s")


# --------------------------------------------------------------------------- cusp vs core
def cusp_core(fits: pd.DataFrame, by_name) -> dict:
    piv = fits.pivot(index="galaxy", columns="halo", values="chi2_min")
    red = fits.pivot(index="galaxy", columns="halo", values="chi2_red")
    d_bur = piv["NFW"] - piv["Burkert"]     # > 0: data prefer the cored Burkert halo
    d_iso = piv["NFW"] - piv["ISO"]
    best = piv[["NFW", "Burkert", "ISO"]].idxmin(axis=1)
    vflat = np.array([by_name[g].Vflat for g in piv.index])
    sb = np.array([by_name[g].SBdisk for g in piv.index])

    # Equal numbers of parameters in every model, so Delta BIC = Delta chi2.
    out = {"cusp_core": {
        "best_model_counts": best.value_counts().to_dict(),
        "frac_prefer_burkert_over_nfw": float(np.mean(d_bur > 0)),
        "frac_strongly_prefer_burkert_dbic_gt_6": float(np.mean(d_bur > 6)),
        "frac_strongly_prefer_nfw_dbic_lt_-6": float(np.mean(d_bur < -6)),
        "frac_strongly_prefer_iso_over_nfw": float(np.mean(d_iso > 6)),
        "median_chi2_red": red.median().to_dict(),
        "frac_chi2_red_lt_2": (red < 2).mean().to_dict(),
        "median_delta_bic_nfw_minus_burkert_vflat_lt_100": float(np.median(d_bur[(vflat > 0) & (vflat < 100)])),
        "median_delta_bic_nfw_minus_burkert_vflat_gt_150": float(np.median(d_bur[vflat > 150])),
    }}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    ok = vflat > 0
    sc = ax.scatter(vflat[ok], d_bur[ok], c=np.log10(sb[ok]), cmap="viridis", s=18)
    ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=6)
    ax.set_yticks([-100, -10, 0, 10, 100, 1000], ["−100", "−10", "0", "10", "100", "1000"])
    ax.set_xticks([20, 50, 100, 200, 300], ["20", "50", "100", "200", "300"])
    ax.minorticks_off()
    ax.axhline(0, color="k", lw=0.8); ax.axhspan(-6, 6, color="0.85", zorder=0)
    ax.text(0.02, 0.95, "prefers cored (Burkert)", transform=ax.transAxes, va="top", fontsize=9, color=COL["Burkert"])
    ax.text(0.02, 0.05, "prefers cuspy (NFW)", transform=ax.transAxes, fontsize=9, color=COL["NFW"])
    ax.set_xlabel(r"$V_{flat}$ [km/s]"); ax.set_ylabel(r"$\Delta$BIC = BIC$_{NFW}$ − BIC$_{Burkert}$")
    plt.colorbar(sc, ax=ax, label=r"log central surface brightness [L$_\odot$/pc$^2$]")
    ax.set_title("The cusp–core problem across 149 galaxies")
    ax = axes[1]
    bins = np.linspace(0, 8, 33)
    for h in ("NFW", "Burkert", "ISO"):
        ax.hist(np.clip(red[h], 0, 7.99), bins=bins, histtype="step", lw=1.6, color=COL[h], label=f"{h} (median {red[h].median():.2f})")
    ax.set_xlabel(r"reduced $\chi^2$ (last bin: ≥ 8)"); ax.set_ylabel("galaxies"); ax.legend()
    ax.set_title("Goodness of fit")
    fig.tight_layout(); fig.savefig(FIG / "cusp_core.png"); plt.close(fig)
    return out


# --------------------------------------------------------------------------- halo scaling relations
def halo_scaling(fits: pd.DataFrame) -> dict:
    nfw = fits[fits.halo == "NFW"]
    bur = fits[(fits.halo == "Burkert") & (fits.chi2_red < 3)]
    m200 = m200_from_v200(10 ** nfw.log_v200)
    # Burkert: rho0 [Msun/kpc^3] * r0 [kpc] -> Msun/pc^2
    log_surf = bur.log_rho0 + bur.log_r0 - 6.0
    out = {"halo_scaling": {
        "burkert_log_rho0_r0_Msun_pc2_median": float(np.median(log_surf)),
        "burkert_log_rho0_r0_scatter_dex": float(np.std(log_surf)),
        "burkert_n_galaxies_chi2red_lt_3": int(len(bur)),
        "donato2009_reference": "log(rho0 r0) = 2.15 +/- 0.2 Msun/pc^2",
    }}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    ax.errorbar(np.log10(m200), nfw.log_c, yerr=[nfw.log_c - nfw.log_c_lo, nfw.log_c_hi - nfw.log_c], fmt="o", ms=3,
                color=COL["NFW"], alpha=0.6, elinewidth=0.6)
    mm = np.logspace(9, 13.5, 50)
    cm = np.log10(concentration_dutton_maccio(mm))
    ax.plot(np.log10(mm), cm, "k-", label="ΛCDM prior: Dutton & Macciò (2014)")
    ax.fill_between(np.log10(mm), cm - 0.11, cm + 0.11, color="0.8", alpha=0.6)
    ax.set_xlabel(r"log $M_{200}$ [M$_\odot$]"); ax.set_ylabel(r"log $c_{200}$"); ax.legend()
    ax.set_title("NFW fits: concentration–mass")
    ax = axes[1]
    ax.scatter(bur.log_r0, bur.log_rho0 - 9, s=14, color=COL["Burkert"])
    rr = np.linspace(-0.6, 2.2, 10)
    ax.plot(rr, 2.15 - rr - 3, "k--", label=r"$\rho_0 r_0$ = 10$^{2.15}$ M$_\odot$/pc$^2$ (Donato+ 2009)")
    ax.set_xlabel(r"log $r_0$ [kpc]"); ax.set_ylabel(r"log $\rho_0$ [M$_\odot$/pc$^3$]"); ax.legend()
    ax.set_title(fr"Burkert cores: median log $\rho_0 r_0$ = {np.median(log_surf):.2f} ± {np.std(log_surf):.2f}")
    fig.tight_layout(); fig.savefig(FIG / "halo_scaling.png"); plt.close(fig)
    return out


# --------------------------------------------------------------------------- RAR
def rar(gals) -> dict:
    gb, go, e, gid, rad = rar_points(gals)
    chain = fit_rar(gb, go, e)
    lg, sint = np.median(chain, axis=0)
    resid = np.log10(go) - np.log10(rar_mcgaugh(gb, 10 ** lg))
    out = {"rar": {
        "n_points": int(len(gb)), "n_galaxies": int(len(np.unique(gid))),
        "g_dagger_1e-10_m_s2": float(np.median(10 ** chain[:, 0]) / 1e-10),
        "g_dagger_err": float(np.std(10 ** chain[:, 0]) / 1e-10),
        "intrinsic_scatter_dex": float(sint), "intrinsic_scatter_err": float(np.std(chain[:, 1])),
        "observed_rms_scatter_dex": float(np.std(resid)),
        "reference_lelli2017": "g_dagger = 1.20 +/- 0.02 (stat) +/- 0.24 (sys) e-10 m/s^2; observed scatter 0.13 dex",
    }}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    h = ax.hexbin(np.log10(gb), np.log10(go), gridsize=70, bins="log", cmap="Blues", mincnt=1)
    xx = np.linspace(-12.5, -8.3, 200)
    ax.plot(xx, xx, "k:", lw=1, label="1:1 (no dark matter)")
    ax.plot(xx, np.log10(rar_mcgaugh(10 ** xx, 10 ** lg)), color="#9b2c2c", lw=2,
            label=fr"fit: $g_\dagger$ = {10 ** lg / 1e-10:.2f}$\times10^{{-10}}$ m s$^{{-2}}$")
    bins = np.linspace(-12.2, -8.6, 19)
    idx = np.digitize(np.log10(gb), bins)
    bm = [(0.5 * (bins[i - 1] + bins[i]), np.mean(np.log10(go)[idx == i])) for i in range(1, len(bins)) if np.sum(idx == i) > 10]
    ax.plot(*zip(*bm), "o", color="#c05621", ms=5, label="binned mean")
    ax.set_xlabel(r"log $g_{bar}$ [m s$^{-2}$]"); ax.set_ylabel(r"log $g_{obs}$ [m s$^{-2}$]")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.set_title(f"Radial acceleration relation: {len(gb)} points, {len(np.unique(gid))} galaxies")
    plt.colorbar(h, ax=ax, label="points")
    ax = axes[1]
    ax.hexbin(np.log10(rad), resid, gridsize=50, bins="log", cmap="Greys", mincnt=1)
    ax.axhline(0, color="#9b2c2c")
    ax.set_ylim(-0.8, 0.8)
    ax.set_xlabel(r"log radius [kpc]"); ax.set_ylabel("residual [dex]")
    ax.set_title(fr"Residuals: rms {np.std(resid):.3f} dex, intrinsic {sint:.3f} dex")
    fig.tight_layout(); fig.savefig(FIG / "radial_acceleration_relation.png"); plt.close(fig)
    return out


# --------------------------------------------------------------------------- BTFR
def btfr(gals) -> dict:
    x, ex, y, ey, names = btfr_data(gals)
    chain = fit_line_with_scatter(x, ex, y, ey, orthogonal=True)
    chain_v = fit_line_with_scatter(x, ex, y, ey, orthogonal=False)
    a, b, s = np.median(chain, axis=0)
    out = {"btfr": {
        "n_galaxies": int(len(x)), "slope": float(a), "slope_err": float(np.std(chain[:, 0])),
        "log_mass_at_100_kms": float(b), "log_mass_at_100_kms_err": float(np.std(chain[:, 1])),
        "orthogonal_intrinsic_scatter_dex": float(s), "orthogonal_scatter_err": float(np.std(chain[:, 2])),
        "vertical_scatter_fit_slope": float(np.median(chain_v[:, 0])), "vertical_scatter_fit_slope_err": float(np.std(chain_v[:, 0])),
        "reference_lelli2019": "slope 3.85 +/- 0.09 with V_flat (SPARC), orthogonal intrinsic scatter ~0.03 dex",
    }}
    fig, ax = plt.subplots(figsize=(6, 4.6))
    ax.errorbar(x, y, xerr=ex, yerr=ey, fmt="o", ms=3.5, color="#2b6cb0", alpha=0.7, elinewidth=0.6)
    xx = np.linspace(1.3, 2.6, 50)
    ax.plot(xx, a * (xx - 2) + b, color="#9b2c2c", lw=2,
            label=fr"slope {a:.2f} ± {np.std(chain[:, 0]):.2f}, $\sigma_\perp$ = {s:.3f} dex")
    ax.plot(xx, 4 * (xx - 2) + b, color="0.5", ls=":", label="slope 4 (MOND expectation)")
    ax.set_xlabel(r"log $V_{flat}$ [km/s]"); ax.set_ylabel(r"log $M_{bar}$ [M$_\odot$]")
    ax.set_title(f"Baryonic Tully–Fisher relation ({len(x)} galaxies)")
    ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "baryonic_tully_fisher.png"); plt.close(fig)
    return out


# --------------------------------------------------------------------------- decomposition figure
def plot_showcase(by_name, results):
    lookup = {(r["galaxy"], r["halo"]): r for r in results}
    names = [n for n in SHOWCASE if n in by_name]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6))
    for ax, name in zip(axes.ravel(), names):
        g = by_name[name]
        ax.errorbar(g.r, g.v_obs, g.e_v, fmt="o", ms=3.5, color="k", label="observed", zorder=5)
        rr = np.linspace(g.r.min() * 0.5, g.r.max() * 1.05, 200)
        for halo in ("NFW", "Burkert"):
            r = lookup[(name, halo)]
            model = RotationCurveModel(g, halo)
            # posterior band of the total model, evaluated at the tabulated radii
            v_tot = np.array([model.predict(d[None])[0][0] for d in r["draws"]])
            lo, med, hi = np.percentile(v_tot, [16, 50, 84], axis=0)
            ax.fill_between(g.r, lo, hi, color=COL[halo], alpha=0.25)
            ax.plot(g.r, med, color=COL[halo], lw=1.8, label=fr"{halo}: $\chi^2_\nu$ = {r['chi2_red']:.2f}")
        best = lookup[(name, "Burkert")]["best"]
        ud = 10 ** best[2]
        ax.plot(g.r, np.sqrt(np.clip(ud, 0, None)) * g.v_disk, ls="--", color=COL["disk"], lw=1, label=fr"disk ($\Upsilon$={ud:.2f})")
        ax.plot(g.r, g.v_gas, ls=":", color=COL["gas"], lw=1.2, label="gas")
        if g.has_bulge:
            ax.plot(g.r, np.sqrt(0.7) * g.v_bul, ls="-.", color=COL["bul"], lw=1, label="bulge")
        ax.set_title(f"{name}  (D = {g.distance:.1f} Mpc)")
        ax.set_xlabel("R [kpc]"); ax.set_ylabel("V [km/s]")
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=7.5, loc="lower right")
    fig.suptitle("Rotation-curve decompositions: cuspy NFW vs cored Burkert halos (68% posterior bands)")
    fig.tight_layout(); fig.savefig(FIG / "rotation_curves.png"); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    main(a.steps, a.workers)
