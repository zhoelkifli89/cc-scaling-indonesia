"""Menyiapkan data masukan.

1) Td HadISD: membaca file netCDF per stasiun (boleh .nc atau .nc.gz) dari folder
   `masukan/hadisd/`, memilih stasiun per kota, menghitung kelengkapan Td 2001-2024,
   dan menyimpan `antara/td_<kode kota>.parquet` serta `hasil/tabel1_kelengkapan_td.csv`.
2) Hujan satelit: menggabungkan CSV ekspor GEE (imerg_*.csv, gsmap_*.csv) dari folder
   `masukan/gee/` menjadi `antara/hujan.parquet` (indeks waktu UTC per jam, kolom
   <produk>_<zona>).

Pemakaian:  python siapkan_data.py --masukan masukan --antara antara --hasil hasil
"""
import argparse
import glob
import gzip
import os
import shutil
import tempfile

import numpy as np
import pandas as pd
import xarray as xr

import konfigurasi as K


def buka_hadisd(path):
    if path.endswith(".gz"):
        tmp = tempfile.NamedTemporaryFile(suffix=".nc", delete=False)
        with gzip.open(path, "rb") as fi, open(tmp.name, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        path = tmp.name
    ds = xr.open_dataset(path, decode_times=True)
    td = ds["dewpoints"].to_series()
    td = td[(td > -60) & (td < 40)].dropna()
    td.index = pd.DatetimeIndex(td.index).tz_localize(None)
    return td.sort_index()


def kelengkapan(td):
    s = td[(td.index.year >= K.TAHUN_AWAL) & (td.index.year <= K.TAHUN_AKHIR)]
    hari = pd.date_range(f"{K.TAHUN_AWAL}-01-01", f"{K.TAHUN_AKHIR}-12-31", freq="D")
    per_hari = s.groupby(s.index.floor("D")).size().reindex(hari, fill_value=0)
    return (per_hari >= 4).mean(), s.groupby(s.index.floor("h")).size().size / (len(hari) * 24)


def siapkan_td(folder, antara, hasil):
    berkas = glob.glob(os.path.join(folder, "*.nc*"))
    rows = []
    for kode, kota, rezim, lat, lon, wmo_list in K.KOTA:
        dipilih = None
        for wmo in wmo_list:
            cocok = [f for f in berkas if f"_{wmo}0-" in os.path.basename(f) or os.path.basename(f).startswith(wmo + "0-")]
            if not cocok:
                rows.append({"kode": kode, "kota": kota, "wmo": wmo, "berkas": "", "lengkap_hari": np.nan,
                             "frac_jam": np.nan, "dipakai": False, "catatan": "file tidak ditemukan"})
                continue
            td = buka_hadisd(cocok[0])
            lh, fj = kelengkapan(td)
            ok = lh >= K.MIN_LENGKAP_TD
            rows.append({"kode": kode, "kota": kota, "wmo": wmo, "berkas": os.path.basename(cocok[0]),
                         "lengkap_hari": lh, "frac_jam": fj, "dipakai": ok and dipilih is None,
                         "catatan": "" if ok else "kelengkapan < 80%"})
            if ok and dipilih is None:
                dipilih = td
        if dipilih is not None:
            dipilih.rename("td").to_frame().to_parquet(os.path.join(antara, f"td_{kode}.parquet"))
    tb = pd.DataFrame(rows)
    tb.to_csv(os.path.join(hasil, "tabel1_kelengkapan_td.csv"), index=False)
    print(tb.to_string(index=False))


def siapkan_hujan(folder, antara):
    potong = []
    for pola in ("imerg_*.csv", "gsmap_*.csv"):
        bag = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(folder, pola)))]
        if bag:
            d = pd.concat(bag, ignore_index=True).replace(-999, np.nan)
            d["waktu_utc"] = pd.to_datetime(d["waktu_utc"])
            potong.append(d.drop_duplicates("waktu_utc").set_index("waktu_utc").sort_index())
    if not potong:
        raise SystemExit("Tidak ada CSV imerg_* atau gsmap_* di " + folder)
    hujan = pd.concat(potong, axis=1)
    jam = pd.date_range(f"{K.TAHUN_AWAL}-01-01 00:00", f"{K.TAHUN_AKHIR}-12-31 23:00", freq="h")
    hujan = hujan.reindex(jam)
    hujan.index.name = "waktu_utc"
    hujan.to_parquet(os.path.join(antara, "hujan.parquet"))
    hilang = hujan.isna().mean().sort_values(ascending=False)
    print("Proporsi jam hilang per kolom (5 terbesar):\n", hilang.head())
    meta = glob.glob(os.path.join(folder, "zona_kota*.csv"))
    if meta:
        shutil.copy(meta[0], os.path.join(antara, "zona_kota.csv"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--masukan", default="masukan")
    ap.add_argument("--antara", default="antara")
    ap.add_argument("--hasil", default="hasil")
    a = ap.parse_args()
    os.makedirs(a.antara, exist_ok=True)
    os.makedirs(a.hasil, exist_ok=True)
    siapkan_td(os.path.join(a.masukan, "hadisd"), a.antara, a.hasil)
    siapkan_hujan(os.path.join(a.masukan, "gee"), a.antara)
