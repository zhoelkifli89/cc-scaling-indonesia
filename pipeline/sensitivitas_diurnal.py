"""Uji ketahanan: laju scaling dengan efek bulan saja vs efek bulan + jam lokal (8 blok 3 jam),
dan selisih Td sebelum kejadian antara hujan siang (12-18) dan dini hari (0-6)."""
import sys, os
import numpy as np, pandas as pd
import inti, analisis, konfigurasi as K

antara, hasil, produk = sys.argv[1], sys.argv[2], sys.argv[3]
ev = pd.read_parquet(os.path.join(antara, f"kejadian_{produk}.parquet"))
lon = {k: l for k, _, _, _, l, _ in K.KOTA}
rows = []
for kode in sorted(ev.kode.unique()):
    for D in (1, 24):
        e = analisis.subset(ev[(ev.kode == kode) & (ev.jenis == "urban")], D)
        jl = ((e.t0.dt.hour + round(lon[kode] / 15)) % 24).values
        X0 = inti.desain(e.td.values, e.bulan.values)
        X1 = np.column_stack([X0] + [(jl // 3 == h).astype(float) for h in range(1, 8)])
        y = np.log(e.i.values)
        r = {"kode": kode, "kota": K.KOTA[kode][1], "D": D,
             "td_siang_minus_dinihari": e.td[(jl >= 12) & (jl < 18)].mean() - e.td[jl < 6].mean()}
        for tau in K.TAU:
            r[f"laju_bulan_{tau}"] = 100 * (np.exp(inti.regresi_kuantil(X0, y, tau)[0][1]) - 1)
            r[f"laju_bulan_jam_{tau}"] = 100 * (np.exp(inti.regresi_kuantil(X1, y, tau)[0][1]) - 1)
        rows.append(r)
pd.DataFrame(rows).to_csv(os.path.join(hasil, f"sensitivitas_diurnal_{produk}.csv"), index=False)
print(pd.DataFrame(rows).groupby("D").median(numeric_only=True).round(2).T)
