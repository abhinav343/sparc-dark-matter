"""SPARC: Spitzer Photometry and Accurate Rotation Curves (Lelli, McGaugh & Schombert 2016, AJ 152, 157).

175 disk galaxies with HI/Halpha rotation curves and the contributions of gas, stellar disk and bulge
to the circular velocity, computed from Spitzer 3.6 micron photometry for a mass-to-light ratio of
1 Msun/Lsun. The data are public at http://astroweb.cwru.edu/SPARC/.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# (name, start byte, end byte) from the machine-readable table header (1-indexed, inclusive)
_COLUMNS = [
    ("Galaxy", 1, 11), ("T", 12, 13), ("D", 14, 19), ("e_D", 20, 24), ("f_D", 25, 26), ("Inc", 27, 30),
    ("e_Inc", 31, 34), ("L36", 35, 41), ("e_L36", 42, 48), ("Reff", 49, 53), ("SBeff", 54, 61),
    ("Rdisk", 62, 66), ("SBdisk", 67, 74), ("MHI", 75, 81), ("RHI", 82, 86), ("Vflat", 87, 91),
    ("e_Vflat", 92, 96), ("Q", 97, 99), ("Ref", 100, 113),
]


@dataclass
class Galaxy:
    name: str
    distance: float        # Mpc
    e_distance: float
    inclination: float     # deg
    e_inclination: float
    hubble_type: int
    quality: int
    L36: float             # 1e9 Lsun
    MHI: float             # 1e9 Msun
    Vflat: float
    e_Vflat: float
    SBdisk: float          # central disk surface brightness, Lsun/pc^2
    r: np.ndarray          # kpc
    v_obs: np.ndarray      # km/s
    e_v: np.ndarray
    v_gas: np.ndarray
    v_disk: np.ndarray     # for Upsilon = 1
    v_bul: np.ndarray

    @property
    def has_bulge(self) -> bool:
        return bool(np.any(self.v_bul > 0))

    def v_bar_sq(self, ups_disk=0.5, ups_bul=0.7) -> np.ndarray:
        """Baryonic V^2 = Ups_d Vd|Vd| + Ups_b Vb|Vb| + Vg|Vg|  (signed: gas can contribute negatively near holes)."""
        return (ups_disk * self.v_disk * np.abs(self.v_disk) + ups_bul * self.v_bul * np.abs(self.v_bul)
                + self.v_gas * np.abs(self.v_gas))


def read_table(path: Path | str = DATA_DIR / "SPARC_Lelli2016c.mrt") -> pd.DataFrame:
    """Parse Table 1 of Lelli et al. (2016). Fields are whitespace-separated (galaxy names contain no
    spaces); the free-text reference column is re-joined."""
    lines = Path(path).read_text(encoding="latin-1").splitlines()
    start = max(i for i, l in enumerate(lines) if l.startswith("-----")) + 1
    names = [n for n, _, _ in _COLUMNS]
    rows = []
    for line in lines[start:]:
        parts = line.split()
        if len(parts) < len(names) - 1:
            continue
        rows.append(parts[: len(names) - 1] + [" ".join(parts[len(names) - 1:])])
    df = pd.DataFrame(rows, columns=names)
    for c in names:
        if c not in ("Galaxy", "Ref"):
            df[c] = pd.to_numeric(df[c])
    return df


def read_rotmod(name: str, data_dir: Path | str = DATA_DIR / "rotmod") -> np.ndarray:
    return np.loadtxt(Path(data_dir) / f"{name}_rotmod.dat", comments="#")


def load_galaxies(min_quality: int = 2, min_inclination: float = 30.0, min_points: int = 5) -> list[Galaxy]:
    """Load the sample with the standard SPARC quality cuts (Lelli et al. 2016, 2017):
    quality flag Q <= ``min_quality`` (drops Q = 3) and inclination >= 30 degrees."""
    table = read_table()
    galaxies = []
    for _, row in table.iterrows():
        if row.Q > min_quality or row.Inc < min_inclination:
            continue
        rc = read_rotmod(row.Galaxy)
        if len(rc) < min_points:
            continue
        galaxies.append(Galaxy(
            name=row.Galaxy, distance=row.D, e_distance=row.e_D, inclination=row.Inc, e_inclination=row.e_Inc,
            hubble_type=int(row["T"]), quality=int(row.Q), L36=row.L36, MHI=row.MHI, Vflat=row.Vflat,
            e_Vflat=row.e_Vflat, SBdisk=row.SBdisk, r=rc[:, 0], v_obs=rc[:, 1], e_v=rc[:, 2], v_gas=rc[:, 3],
            v_disk=rc[:, 4], v_bul=rc[:, 5],
        ))
    return galaxies
