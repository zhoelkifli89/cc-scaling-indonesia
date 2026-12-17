"""Faktor kenaikan U_T dari kejadian dengan Td >= titik patah kota (rezim Td tinggi),
dibandingkan dengan model linear semua kejadian. Bootstrap blok-tahun B = 100."""
import sys, os
import numpy as np, pandas as pd
from joblib import Parallel, delayed
import inti, analisis, konfigurasi as K

antara, hasil, produk = sys.argv[1], sys.argv[2], sys.argv[3]
ev = pd.read_parquet(os.path.join(antara, f"kejadian_{produk}.parquet"))
hk = pd.read_csv(os.path.join(hasil, "hook.csv"))

def tugas(kode, D, pr, seed):
    e = analisis.subset(ev[(ev.kode == kode) & (ev.jenis == "urban") & (ev.produk == pr)], D)
    c = hk[(hk.kode == kode) & (hk.D == D) & (hk.tau == 0.95) & (hk.produk == pr)]["c_td"].iloc[0]
    ea = e[e.td >= c].reset_index(drop=True)
    ny = e.tahun.nunique()
    r = inti.analisis_gpd(ea, ny)
    rng = np.random.default_rng(seed)
    bs = []
    for p in inti.sampel_tahun(np.sort(ea.tahun.unique()), 100, rng):
        try:
            bs.append(inti.analisis_gpd(inti.ambil_tahun(ea, p), ny)["U5_d1"])
        except Exception:
            pass
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return {"kode": kode, "kota": K.KOTA[kode][1], "rezim": K.KOTA[kode][2], "produk": pr, "D": D,
            "c_td": c, "n_atas": len(ea), "frac_atas": len(ea) / len(e),
            "laju_ambang_atas": r["laju_ambang"], "laju_skala_atas": 100 * (np.exp(r["b1"]) - 1),
            "U5_d1_atas": r["U5_d1"], "U5_d1_atas_lo": lo, "U5_d1_atas_hi": hi, "U5_d2_atas": r["U5_d2"]}

job = [(k, D, pr) for k in sorted(ev.kode.unique()) for D in (1, 24) for pr in sorted(ev.produk.unique())]
out = Parallel(n_jobs=2)(delayed(tugas)(k, D, pr, 7 + i) for i, (k, D, pr) in enumerate(job))
df = pd.DataFrame(out)
df.to_csv(os.path.join(hasil, f"kenaikan_atas_patah_{produk}.csv"), index=False)
print(df.round(3).to_string(index=False))
print(df.groupby("D")[["frac_atas", "laju_skala_atas", "U5_d1_atas", "U5_d2_atas"]].median().round(3))
