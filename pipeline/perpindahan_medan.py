"""Cek pengaruh perpindahan stasiun Medan (Polonia -> Kualanamu, 25 Juli 2013).

python perpindahan_medan.py <antara> <hasil_gabung>

Menulis:
  medan_perpindahan_stasiun.csv       laju Medan (urban): penuh, dengan dummy pasca-2013 (+ CI bootstrap),
                                      2001-2013 saja, 2013-2024 saja
  meta_rezim_sensitivitas_medan.csv   meta-regresi rezim: semua kota, tanpa Medan, Medan terkoreksi
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

import inti
import konfigurasi as K

antara, hasil = sys.argv[1:3]
rng = np.random.default_rng(K.SEED)
TGL = pd.Timestamp("2013-07-25")

k = pd.concat([pd.read_parquet(os.path.join(antara, f))
               for f in ("kejadian_imerg.parquet", "kejadian_mvk_gc.parquet")])
k = k[(k.kota == "Medan") & (k.jenis == "urban")].dropna(subset=["td"])

rows = []
for p in K.PRODUK:
    for D in (1, 24):
        e = k[k.produk == p].copy()
        e["i"] = e[f"i{D}"]
        e = e[e.i > 0]
        e["pasca"] = (e.t0 >= TGL).astype(float)
        for tau in K.TAU:
            def fit(ev):
                X = np.column_stack([inti.desain(ev.td.values, ev.bulan.values), ev.pasca.values])
                b, _ = inti.regresi_kuantil(X, np.log(ev.i.values), tau)
                return 100 * (np.exp(b[1]) - 1)
            bs = [fit(inti.ambil_tahun(e, s))
                  for s in inti.sampel_tahun(np.unique(e.tahun.values), 200, rng)]
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            rows.append(dict(produk=p, D=D, tau=tau, laju_penuh=inti.laju_qr(e, tau), laju_dummy=fit(e),
                             lo=lo, hi=hi, laju_2001_2013=inti.laju_qr(e[e.pasca == 0], tau),
                             laju_2013_2024=inti.laju_qr(e[e.pasca == 1], tau),
                             n_pre=int((e.pasca == 0).sum()), n_post=int((e.pasca == 1).sum())))
m = pd.DataFrame(rows)
m.round(2).to_csv(os.path.join(hasil, "medan_perpindahan_stasiun.csv"), index=False)

laju = pd.read_csv(os.path.join(hasil, "tabel4_laju_scaling.csv"))
meta = []
for (p, D, tau), g in laju[laju.jenis == "urban"].groupby(["produk", "D", "tau"]):
    for var in ("semua", "tanpa_medan", "medan_terkoreksi"):
        h = g.dropna(subset=["laju_qr", "se_boot"]).copy()
        if var == "tanpa_medan":
            h = h[h.kota != "Medan"]
        if var == "medan_terkoreksi":
            r = m[(m.produk == p) & (m.D == D) & np.isclose(m.tau, tau)]
            if r.empty:
                continue
            i = h.kota == "Medan"
            h.loc[i, "laju_qr"] = r.laju_dummy.values[0]
            h.loc[i, "se_boot"] = (r.hi.values[0] - r.lo.values[0]) / 3.92
        lv = ["monsoonal", "equatorial", "local"]
        X = np.column_stack([np.ones(len(h))] + [(h.rezim == r).astype(float) for r in lv[1:]])
        b, se, _ = inti.meta_reml(h.laju_qr.values, h.se_boot.values ** 2, X)
        meta.append(dict(produk=p, D=D, tau=tau, varian=var, monsoonal=b[0],
                         beda_eq=b[1], p_eq=2 * stats.norm.sf(abs(b[1] / se[1])),
                         beda_local=b[2], p_local=2 * stats.norm.sf(abs(b[2] / se[2]))))
pd.DataFrame(meta).round(3).to_csv(os.path.join(hasil, "meta_rezim_sensitivitas_medan.csv"), index=False)
print(m.round(1).to_string(index=False))
