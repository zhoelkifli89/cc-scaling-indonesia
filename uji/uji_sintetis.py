"""Uji alur dengan data sintetis yang laju scaling-nya diketahui (BUKAN data penelitian).
Hujan per jam dibangkitkan dengan intensitas puncak badai ~ exp(0.0677*(Td-Td0)),
yaitu 7 %/degC pada semua kuantil; Td mengikuti siklus musiman + AR(1).
Membuat masukan/hadisd/*.nc dan masukan/gee/*.csv dengan format yang sama dengan data asli."""
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))
import konfigurasi as K

LAJU = np.log(1.07)
rng = np.random.default_rng(1)
akar = sys.argv[1] if len(sys.argv) > 1 else "uji_data"
os.makedirs(f"{akar}/masukan/hadisd", exist_ok=True)
os.makedirs(f"{akar}/masukan/gee", exist_ok=True)

jam = pd.date_range("2001-01-01", "2024-12-31 23:00", freq="h")
n = jam.size
kota_uji = [(0, "96745"), (6, "96035"), (13, "97724")]
kolom = {}
for kode, wmo in kota_uji:
    # Td: musiman + AR(1) dengan simpangan 1 derajat
    doy = jam.dayofyear.values
    e = np.zeros(n)
    z = rng.normal(0, 0.15, n)
    for t in range(1, n):
        e[t] = 0.985 * e[t - 1] + z[t]
    td = 23.5 + 1.0 * np.cos(2 * np.pi * (doy - 20) / 365) + e
    # laporan HadISD tiap 3 jam, sebagian hilang
    obs = (jam.hour % 3 == 0) & (rng.uniform(size=n) > 0.05)
    ds = xr.Dataset({"dewpoints": ("time", np.where(obs, td, np.nan).astype("float32"))},
                    coords={"time": jam})
    ds = ds.isel(time=np.flatnonzero(obs))
    ds.to_netcdf(f"{akar}/masukan/hadisd/{wmo}0-99999_HadISD_HadOBS_uji.nc")
    for jenis, dasar, efek in (("urban", 100, 1.0), ("rural", 200, 0.9)):
        mulai = rng.uniform(size=n) < 0.03          # peluang badai mulai per jam
        p = np.zeros(n)
        for t in np.flatnonzero(mulai):
            if t < 12:
                continue
            tdpre = td[t - 12:t].mean()
            puncak = np.exp(0.5 + LAJU * efek * (tdpre - 23.5) + rng.normal(0, 0.9))
            L = rng.geometric(0.35)
            profil = puncak * np.exp(-0.7 * np.abs(np.arange(L) - L // 2))
            p[t:t + L] = np.maximum(p[t:t + L], profil[: max(0, min(L, n - t))])
        for produk, bias in (("imerg", 1.0), ("mvk", 0.7), ("gc", 0.85)):
            kolom[f"{produk}_{dasar + kode}"] = p * bias
hujan = pd.DataFrame(kolom, index=jam)
# tulis seperti ekspor GEE, dalam blok 6 tahun
for y0 in range(2001, 2025, 6):
    blok = hujan[(hujan.index.year >= y0) & (hujan.index.year <= y0 + 5)]
    for nama, pref in (("imerg", ["imerg"]), ("gsmap", ["mvk", "gc"])):
        cols = [c for c in blok if c.split("_")[0] in pref]
        out = blok[cols].copy()
        out.insert(0, "waktu_utc", out.index.strftime("%Y-%m-%d %H:%M"))
        out.to_csv(f"{akar}/masukan/gee/{nama}_{y0}_{y0 + 5}.csv", index=False)
print("data uji dibuat di", akar)
