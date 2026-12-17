"""Gambar naskah (Figure 1-6) untuk artikel CC scaling hujan ekstrem perkotaan.

python gambar_naskah.py <antara> <hasil_gabung> <hadisd> <geojson_dir> <keluaran>

Figure 1  Peta 14 kota, stasiun HadISD, dan zoom Medan (radius zona, Polonia vs Kualanamu)
Figure 2  Td dan T tahunan stasiun Medan 960350, 2001-2024 (perpindahan stasiun Juli 2013)
Figure 3  Kuantil intensitas 1 jam per bin Td (IMERG, urban) dengan garis CC dan 2CC
Figure 4  Laju kuantil 0,99 terhadap durasi per rezim (IMERG, urban)
Figure 5  Sebaran antarproduk (salinan gambar3_konsistensi.png)
Figure 6  Faktor kenaikan U5(+1 derajat C) per kota dan produk (salinan gambar4_kenaikan.png)
"""
import gzip
import json
import os
import shutil
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
import numpy as np
import pandas as pd
import xarray as xr

import inti
import konfigurasi as K

antara, hasil, hadisd, geo, out = sys.argv[1:6]
os.makedirs(out, exist_ok=True)
WARNA = {"monsoonal": "#1f77b4", "equatorial": "#2ca02c", "local": "#d62728"}
plt.rcParams.update({"font.size": 8})

# Polonia (bekas bandara Medan, kini Lanud Soewondo), koordinat perkiraan
POLONIA = (3.559, 98.672)
TGL_PINDAH = pd.Timestamp("2013-07-25")


def baca_nc(path):
    tmp = tempfile.NamedTemporaryFile(suffix=".nc", delete=False)
    tmp.write(gzip.open(path).read())
    tmp.close()
    ds = xr.open_dataset(tmp.name)
    return ds, tmp.name


def stasiun():
    rows = {}
    for kode, nama, rezim, lat, lon, wmo in K.KOTA:
        f = [x for x in os.listdir(hadisd) if f"_{wmo[0]}0-" in x][0]
        ds, tmp = baca_nc(os.path.join(hadisd, f))
        rows[kode] = (float(ds.latitude[0]), float(ds.longitude[0]))
        ds.close()
        os.remove(tmp)
    return rows


def gambar_poligon(ax, gj, **kw):
    for ft in gj["features"]:
        g = ft["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        for p in polys:
            ax.add_patch(Polygon(np.array(p[0]), closed=True, **kw))


def lingkaran(lat, lon, r_km, n=200):
    a = np.linspace(0, 2 * np.pi, n)
    dlat = r_km / 111.0
    dlon = r_km / (111.0 * np.cos(np.radians(lat)))
    return lon + dlon * np.cos(a), lat + dlat * np.sin(a)


def jarak_km(a, b):
    la = np.radians((a[0] + b[0]) / 2)
    return 111.0 * np.hypot(a[0] - b[0], (a[1] - b[1]) * np.cos(la))


# ---------------------------------------------------------------- Figure 1
st = stasiun()
negara = json.load(open(os.path.join(geo, "countries-50m.geojson")))
darat = json.load(open(os.path.join(geo, "land-10m.geojson")))
fig = plt.figure(figsize=(7.2, 5.6))
ax = fig.add_axes([0.07, 0.40, 0.91, 0.58])
ax.set_facecolor("#eef3f7")
for ft in negara["features"]:
    nm = ft["properties"].get("name", "")
    gambar_poligon(ax, {"features": [ft]}, facecolor="#d9d9d9" if nm == "Indonesia" else "#f2f2f2",
                   edgecolor="#9e9e9e", lw=0.3)
geser = {"Jakarta": (-1.2, -1.3), "Semarang": (-1.3, 0.6), "Surabaya": (0.3, -1.2), "Denpasar": (-0.6, -1.1),
         "Makassar": (0.4, 0.1), "Kupang": (0.4, -0.8), "Medan": (0.5, 0.3), "Padang": (-3.5, -0.4),
         "Pekanbaru": (0.4, 0.3), "Palembang": (0.4, 0.2), "Pontianak": (-3.2, 0.3), "Balikpapan": (0.4, 0.2),
         "Manado": (0.4, 0.3), "Ambon": (0.4, 0.2)}
for kode, nama, rezim, lat, lon, _ in K.KOTA:
    ax.plot(lon, lat, "o", ms=6.5, mfc=WARNA[rezim], mec="k", mew=0.5, zorder=4)
    sl = st[kode]
    ax.plot(sl[1], sl[0], "^", ms=3.2, mfc="k", mec="k", zorder=5)
    dx, dy = geser[nama]
    ax.text(lon + dx, lat + dy, nama, fontsize=7, zorder=6)
ax.set_xlim(94, 142)
ax.set_ylim(-12, 7.5)
ax.set_aspect("equal")
ax.set_xticks(range(95, 145, 5))
ax.set_xticklabels([f"{x}°E" for x in range(95, 145, 5)])
ax.set_yticks(range(-10, 10, 5))
ax.set_yticklabels([f"{abs(y)}°{'S' if y < 0 else ('N' if y > 0 else '')}" for y in range(-10, 10, 5)])
ax.text(94.4, 6.6, "(a)", fontsize=9, weight="bold")
h = [Line2D([], [], marker="o", ls="", mfc=WARNA[r], mec="k", mew=0.5, ms=6, label=f"{r.capitalize()} regime")
     for r in ("monsoonal", "equatorial", "local")]
h.append(Line2D([], [], marker="^", ls="", mfc="k", mec="k", ms=4, label="HadISD station"))
ax.legend(handles=h, loc="lower left", fontsize=7, framealpha=0.9)
ax.add_patch(plt.Rectangle((97.9, 2.8), 1.7, 1.6, fill=False, ec="k", lw=0.8, zorder=7))

# panel (b): Medan
bx = fig.add_axes([0.08, 0.05, 0.33, 0.29])
bx.set_facecolor("#eef3f7")
gambar_poligon(bx, darat, facecolor="#e6e6e6", edgecolor="#9e9e9e", lw=0.4)
c = (3.59, 98.67)
for r, ls, lab in ((10, "-", "Urban radius 10 km"), (30, "--", "Rural search ring 30-80 km"), (80, "--", None)):
    x, y = lingkaran(*c, r)
    bx.plot(x, y, "k", ls=ls, lw=0.7)
bx.plot(c[1], c[0], "o", ms=6, mfc=WARNA["equatorial"], mec="k", mew=0.5, zorder=5)
bx.plot(POLONIA[1], POLONIA[0], "s", ms=4.5, mfc="w", mec="k", zorder=5)
bx.plot(st[6][1], st[6][0], "^", ms=5, mfc="k", mec="k", zorder=5)
bx.annotate("", xy=(st[6][1], st[6][0]), xytext=(POLONIA[1], POLONIA[0]),
            arrowprops=dict(arrowstyle="->", lw=0.8))
d = jarak_km(POLONIA, st[6])
bx.text(98.66, 3.74, f"{d:.0f} km", fontsize=6.5)
bx.set_xlim(97.9, 99.6)
bx.set_ylim(2.8, 4.4)
bx.set_aspect("equal")
bx.tick_params(labelsize=6)
bx.set_xticks([98.0, 98.5, 99.0, 99.5])
bx.set_xticklabels(["98.0°E", "98.5°E", "99.0°E", "99.5°E"])
bx.set_yticks([3.0, 3.5, 4.0])
bx.set_yticklabels(["3.0°N", "3.5°N", "4.0°N"])
bx.text(97.93, 4.28, "(b) Medan", fontsize=8, weight="bold")
h2 = [Line2D([], [], marker="o", ls="", mfc=WARNA["equatorial"], mec="k", ms=5, label="City centre"),
      Line2D([], [], marker="s", ls="", mfc="w", mec="k", ms=4, label="Polonia (until Jul 2013)"),
      Line2D([], [], marker="^", ls="", mfc="k", mec="k", ms=5, label="Kualanamu (HadISD 960350)"),
      Line2D([], [], color="k", lw=0.7, label="Urban radius 10 km"),
      Line2D([], [], color="k", lw=0.7, ls="--", label="Rural ring 30-80 km")]
fig.legend(handles=h2, loc="lower left", bbox_to_anchor=(0.46, 0.08), fontsize=7, frameon=False)
fig.savefig(os.path.join(out, "Figure1_study_area.png"), dpi=300)
plt.close(fig)
print("Polonia-Kualanamu", round(d, 1), "km; centre-Kualanamu", round(jarak_km(c, st[6]), 1), "km")

# ---------------------------------------------------------------- Figure 2
f = [x for x in os.listdir(hadisd) if "_960350-" in x][0]
ds, tmp = baca_nc(os.path.join(hadisd, f))
t = pd.to_datetime(ds.time.values)
td = pd.Series(ds.dewpoints.values.ravel(), index=t).where(lambda s: s > -50)["2001":"2024"]
ta = pd.Series(ds.temperatures.values.ravel(), index=t).where(lambda s: s > -50)["2001":"2024"]
ds.close()
os.remove(tmp)
mt = td.resample("MS").mean()
mta = ta.resample("MS").mean()
# anomali terhadap klimatologi bulanan, rata-rata 12 bulan berjalan
an_td = (mt - mt.groupby(mt.index.month).transform("mean")).rolling(12, center=True, min_periods=9).mean()
an_t = (mta - mta.groupby(mta.index.month).transform("mean")).rolling(12, center=True, min_periods=9).mean()
sebelum = (mt.index < TGL_PINDAH)
lompat_td = mt[~sebelum].mean() - mt[sebelum].mean()
lompat_t = mta[~sebelum].mean() - mta[sebelum].mean()
fig, ax = plt.subplots(figsize=(6.0, 2.8))
ax.plot(an_td.index, an_td, color="#1f77b4", lw=1.3, label="Dew point")
ax.plot(an_t.index, an_t, color="#7f7f7f", lw=1.0, label="Air temperature")
for per, warna in ((sebelum, "#1f77b4"), (~sebelum, "#1f77b4")):
    m = (mt - mt.groupby(mt.index.month).transform("mean"))[per].mean()
    ax.hlines(m, mt.index[per][0], mt.index[per][-1], color=warna, ls="--", lw=0.8)
ax.axvline(TGL_PINDAH, color="k", lw=0.8)
ax.text(TGL_PINDAH + pd.Timedelta(days=60), ax.get_ylim()[0] if False else -1.05,
        "Kualanamu opens\n25 Jul 2013", fontsize=7, va="bottom")
ax.axhline(0, color="k", lw=0.4, alpha=0.5)
ax.set_ylabel("Anomaly (°C), 12-month mean")
ax.set_ylim(-1.2, 1.2)
ax.legend(fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(out, "Figure2_medan_station.png"), dpi=300)
plt.close(fig)
print("Medan step Td", round(lompat_td, 2), "T", round(lompat_t, 2))

# ---------------------------------------------------------------- Figure 3
ev = pd.read_parquet(os.path.join(antara, "kejadian_imerg.parquet"))
nama_kota = {k: n for k, n, *_ in K.KOTA}
fig, axs = plt.subplots(4, 4, figsize=(7.2, 7.6), sharey=True)
for ax, (kode, *_r) in zip(np.ravel(axs), K.KOTA):
    e = ev[(ev.kode == kode) & (ev.jenis == "urban")].dropna(subset=["td"]).copy()
    e["i"] = e["i1"]
    e = e[e.i > 0]
    for tau, mk, w in zip(K.TAU, ["o", "s", "^"], ["#9ecae1", "#4292c6", "#08306b"]):
        _, tb = inti.laju_binning(e, tau)
        if not tb.empty:
            ax.plot(tb["td_med"], tb["q"], mk + "-", color=w, ms=2.2, lw=0.8)
    tt = np.linspace(e["td"].quantile(0.02), e["td"].quantile(0.98), 10)
    q0, tm = np.quantile(e["i"], 0.99), e["td"].median()
    for fct, ls in ((1, ":"), (2, "--")):
        ax.plot(tt, q0 * np.exp(fct * 0.06 * (tt - tm)), "k", ls=ls, lw=0.7)
    ax.set_yscale("log")
    ax.set_title(nama_kota[kode], fontsize=7.5, pad=2)
    ax.tick_params(labelsize=6)
leg = np.ravel(axs)[14]
leg.axis("off")
np.ravel(axs)[15].axis("off")
hh = [Line2D([], [], color=w, marker=mk, ms=3, lw=0.8, label=f"{q:.2f} quantile")
      for q, mk, w in zip(K.TAU, ["o", "s", "^"], ["#9ecae1", "#4292c6", "#08306b"])]
hh += [Line2D([], [], color="k", ls=":", lw=0.8, label="CC (6% °C$^{-1}$)"),
       Line2D([], [], color="k", ls="--", lw=0.8, label="2CC (12% °C$^{-1}$)")]
leg.legend(handles=hh, loc="center left", fontsize=7, frameon=False, bbox_to_anchor=(0.1, 0.5))
fig.supxlabel("Pre-event dew point (°C)", fontsize=8)
fig.supylabel("1-h intensity (mm h$^{-1}$)", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(out, "Figure3_binned_scaling.png"), dpi=300)
plt.close(fig)

# ---------------------------------------------------------------- Figure 4
laju = pd.read_csv(os.path.join(hasil, "tabel4_laju_scaling.csv"))
sub = laju[(laju.tau == 0.99) & (laju.jenis == "urban") & (laju.produk == "imerg")]
fig, ax = plt.subplots(figsize=(4.6, 3.3))
for r in ("monsoonal", "equatorial", "local"):
    g = sub[sub.rezim == r]
    for _, gk in g.groupby("kode"):
        ax.plot(gk["D"], gk["laju_qr"], color=WARNA[r], alpha=0.25, lw=0.7)
    m = g.groupby("D")["laju_qr"].median()
    ax.plot(m.index, m.values, "o-", color=WARNA[r], ms=4, label=f"{r.capitalize()} (median)")
ax.axhline(6.0, color="k", ls=":", lw=0.8, label="CC")
ax.axhline(12.0, color="k", ls="--", lw=0.8, label="2CC")
ax.set_xscale("log")
ax.set_xticks(K.DURASI, [str(d) for d in K.DURASI])
ax.minorticks_off()
ax.set_xlabel("Duration (h)")
ax.set_ylabel("Scaling rate, 0.99 quantile (% °C$^{-1}$)")
ax.legend(fontsize=6.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(out, "Figure4_rate_duration.png"), dpi=300)
plt.close(fig)

# ---------------------------------------------------------------- Figure 5, 6
shutil.copy(os.path.join(hasil, "gambar3_konsistensi.png"), os.path.join(out, "Figure5_product_spread.png"))
shutil.copy(os.path.join(hasil, "gambar4_kenaikan.png"), os.path.join(out, "Figure6_uplift.png"))
print("selesai:", sorted(os.listdir(out)))
