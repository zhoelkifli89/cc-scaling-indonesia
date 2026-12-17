"""Analisis utama: laju scaling, hook, beda urban-rural, GPD berkovariat,
faktor kenaikan, konsistensi produk dan meta-regresi per rezim.

Pemakaian:  python analisis.py --antara antara --hasil hasil [--B 500] [--B_gpd 200] [--cepat]
--cepat  : B = 50 dan B_gpd = 20, untuk uji coba alur.
"""
import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

import inti
import konfigurasi as K

warnings.filterwarnings("ignore")


# ----------------------------------------------------------------------------
def muat(antara):
    hujan = pd.read_parquet(os.path.join(antara, "hujan.parquet"))
    td = {}
    for kode, *_ in K.KOTA:
        f = os.path.join(antara, f"td_{kode}.parquet")
        if os.path.exists(f):
            td[kode] = pd.read_parquet(f)["td"]
    return hujan, td


def bangun_kejadian(hujan, td):
    """Kejadian badai per (kota, jenis, produk) dengan Td sebelum kejadian."""
    semua = []
    for kode, kota, rezim, *_ in K.KOTA:
        if kode not in td:
            continue
        for jenis, dasar in K.JENIS.items():
            for produk in K.PRODUK:
                kol = f"{produk}_{dasar + kode}"
                if kol not in hujan:
                    continue
                ev = inti.ekstrak_badai(hujan.index, hujan[kol].values)
                if ev.empty:
                    continue
                ev["td"] = inti.pasang_td(ev["t0"], td[kode].index, td[kode].values)
                ev = ev.dropna(subset=["td"])
                ev["kode"], ev["kota"], ev["rezim"], ev["jenis"], ev["produk"] = kode, kota, rezim, jenis, produk
                semua.append(ev)
    ev = pd.concat(semua, ignore_index=True)
    ev["tahun"] = ev["t0"].dt.year
    ev["bulan"] = ev["t0"].dt.month
    return ev


def subset(ev, D):
    e = ev[["t0", "tahun", "bulan", "td", f"i{D}"]].rename(columns={f"i{D}": "i"})
    return e[e["i"] > 0].reset_index(drop=True)


# ----------------------------------------------------------------------------
# Laju scaling + bootstrap berpasangan urban-rural
# ----------------------------------------------------------------------------
class _Seri:
    """Array numpy kejadian dan indeks per tahun, agar bootstrap tidak memakai pandas."""
    def __init__(self, ev):
        self.td = ev["td"].values.astype(float)
        self.bulan = ev["bulan"].values
        self.logi = np.log(ev["i"].values)
        self.n = len(ev)
        th = ev["tahun"].values
        self.per_tahun = {t: np.flatnonzero(th == t) for t in np.unique(th)}

    def indeks(self, pilihan):
        return np.concatenate([self.per_tahun[t] for t in pilihan if t in self.per_tahun])


def _laju(td, bulan, logi, tau, segmen=None):
    X = inti.desain(td, bulan, segmen=segmen)
    b, _ = inti.regresi_kuantil(X, logi, tau)
    return b


def tugas_laju(kode, produk, D, ev_u, ev_r, B, seed):
    rng = np.random.default_rng(seed)
    hasil, beda, hk = [], [], []
    seri = {"urban": _Seri(ev_u)}
    if ev_r is not None and len(ev_r) >= 200:
        seri["rural"] = _Seri(ev_r)
    if seri["urban"].n < 200:
        return hasil, beda, hk
    tahun = np.sort(ev_u["tahun"].unique())
    if "rural" in seri:
        tahun = np.intersect1d(tahun, np.sort(ev_r["tahun"].unique()))
    pilihan = inti.sampel_tahun(tahun, B, rng)
    # titik estimasi dan breakpoint hook
    est, c_hook = {}, {}
    for jenis, sr in seri.items():
        for tau in K.TAU:
            est[(jenis, tau)] = 100 * (np.exp(_laju(sr.td, sr.bulan, sr.logi, tau)[1]) - 1)
    ev_hook = ev_u
    for tau in K.TAU:
        c_hook[tau] = inti.hook(ev_hook, tau)
    # bootstrap: satu set tahun dipakai bersama untuk urban, rural dan semua tau
    boot = {(j, t): np.full(B, np.nan) for j in seri for t in K.TAU}
    boot_atas = {t: np.full(B, np.nan) for t in K.TAU}
    for r, p in enumerate(pilihan):
        for jenis, sr in seri.items():
            ix = sr.indeks(p)
            td, bl, li = sr.td[ix], sr.bulan[ix], sr.logi[ix]
            X = inti.desain(td, bl)
            for tau in K.TAU:
                b, _ = inti.regresi_kuantil(X, li, tau)
                boot[(jenis, tau)][r] = 100 * (np.exp(b[1]) - 1)
                if jenis == "urban" and np.isfinite(c_hook[tau][0]):
                    bs = _laju(td, bl, li, tau, segmen=c_hook[tau][0])
                    boot_atas[tau][r] = 100 * (np.exp(bs[1] + bs[2]) - 1)
    for tau in K.TAU:
        for jenis, sr in seri.items():
            ev = ev_u if jenis == "urban" else ev_r
            l = est[(jenis, tau)]
            lb, _ = inti.laju_binning(ev, tau)
            tdm = float(np.median(sr.td))
            lo, hi = np.nanpercentile(boot[(jenis, tau)], [2.5, 97.5])
            hasil.append({"kode": kode, "produk": produk, "D": D, "tau": tau, "jenis": jenis,
                          "n": sr.n, "laju_qr": l, "ci_lo": lo, "ci_hi": hi,
                          "se_boot": np.nanstd(boot[(jenis, tau)], ddof=1), "laju_bin": lb,
                          "td_median": tdm, "laju_cc": inti.laju_cc(tdm),
                          "rasio_cc": l / inti.laju_cc(tdm)})
        c, s_bawah, s_atas = c_hook[tau]
        lo2, hi2 = (np.nanpercentile(boot_atas[tau], [2.5, 97.5]) if np.isfinite(c) else (np.nan, np.nan))
        hk.append({"kode": kode, "produk": produk, "D": D, "tau": tau, "c_td": c,
                   "laju_bawah": s_bawah, "laju_atas": s_atas, "atas_lo": lo2, "atas_hi": hi2,
                   "hook": bool(hi2 < 0)})
        if "rural" in seri:
            d = boot[("urban", tau)] - boot[("rural", tau)]
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            beda.append({"kode": kode, "produk": produk, "D": D, "tau": tau,
                         "beda": est[("urban", tau)] - est[("rural", tau)], "ci_lo": lo, "ci_hi": hi,
                         "signifikan": bool(lo > 0 or hi < 0)})
    return hasil, beda, hk


# ----------------------------------------------------------------------------
# GPD berkovariat + faktor kenaikan
# ----------------------------------------------------------------------------
def tugas_gpd(kode, jenis, produk, D, ev, B_gpd, seed, gof=True):
    rng = np.random.default_rng(seed)
    n_tahun = ev["tahun"].nunique()
    baris = {"kode": kode, "jenis": jenis, "produk": produk, "D": D, "n": len(ev)}
    mle = inti.analisis_gpd(ev, n_tahun, "mle")
    y, tdx, lebih, off = mle.pop("_y"), mle.pop("_td"), mle.pop("_lebih"), mle.pop("_off")
    for k, v in mle.items():
        baris[f"mle_{k}"] = v
    baris["mle_laju_skala"] = 100 * (np.exp(mle["b1"]) - 1)
    # uji rasio kemungkinan b1 = 0
    nll0 = inti.fit_gpd_xi_tetap0(y, tdx, off)
    lr = 2 * (nll0 - mle["obj"])
    baris["lr_stat"], baris["lr_p"] = lr, stats.chi2.sf(max(lr, 0), 1)
    # MDPDE
    for al in K.ALPHA_MDPDE:
        m = inti.analisis_gpd(ev, n_tahun, "mdpde", alpha=al)
        m.pop("_y"), m.pop("_td"), m.pop("_lebih"), m.pop("_off")
        baris[f"mdpde{al:g}_b1"] = m["b1"]
        baris[f"mdpde{al:g}_xi"] = m["xi"]
        baris[f"mdpde{al:g}_laju_skala"] = 100 * (np.exp(m["b1"]) - 1)
        for T in K.KALA_ULANG:
            for d in K.DELTA_TD:
                baris[f"mdpde{al:g}_U{T}_d{d:g}"] = m[f"U{T}_d{d:g}"]
    # indeks ekstremal pada urutan maksimum badai
    urut = np.argsort(ev["t0"].values)
    baris["theta"] = inti.indeks_ekstremal(lebih[urut])
    # uji kecocokan: CvM pada residu eksponensial, p-value bootstrap parametrik
    if gof:
        E = inti.residu_eksponensial(y, tdx, mle, off)
        w = inti.cvm_eksponensial(E)
        sig = np.exp(mle["b0"] + mle["b1"] * tdx + off)
        wb = []
        for _ in range(100):
            U = rng.uniform(size=y.size)
            ys = sig * ((1 - U) ** (-mle["xi"]) - 1) / mle["xi"] if abs(mle["xi"]) > 1e-6 else -sig * np.log(1 - U)
            pb = inti.fit_gpd(ys, tdx, "mle", off=off)
            wb.append(inti.cvm_eksponensial(inti.residu_eksponensial(ys, tdx, pb, off)))
        baris["cvm"], baris["cvm_p"] = w, np.mean(np.array(wb) >= w)
    # bootstrap blok-tahun untuk faktor kenaikan (MLE dan MDPDE alpha 0,2)
    if B_gpd > 0:
        tahun = np.sort(ev["tahun"].unique())
        kump = {"mle": [], "mdpde": []}
        for p in inti.sampel_tahun(tahun, B_gpd, rng):
            e2 = inti.ambil_tahun(ev, p)
            for met, kunci in (("mle", "mle"), ("mdpde", "mdpde")):
                try:
                    r = inti.analisis_gpd(e2, n_tahun, met, alpha=0.2)
                    kump[kunci].append([r["b1"]] + [r[f"U{T}_d{d:g}"] for T in K.KALA_ULANG for d in K.DELTA_TD])
                except Exception:
                    pass
        nama = ["b1"] + [f"U{T}_d{d:g}" for T in K.KALA_ULANG for d in K.DELTA_TD]
        for met in kump:
            arr = np.array(kump[met], float)
            if arr.size:
                for j, nm in enumerate(nama):
                    lo, hi = np.nanpercentile(arr[:, j], [2.5, 97.5])
                    awalan = "mle" if met == "mle" else "mdpde0.2"
                    baris[f"{awalan}_{nm}_lo"], baris[f"{awalan}_{nm}_hi"] = lo, hi
    return baris


# ----------------------------------------------------------------------------
def gambar(ev, laju, gpd, hasil):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nama_kota = {k: n for k, n, *_ in K.KOTA}
    rezim = {k: r for k, _, r, *_ in K.KOTA}
    warna_r = {"monsoonal": "#1f77b4", "equatorial": "#2ca02c", "local": "#d62728"}

    # Gambar 1: kuantil per bin Td, IMERG, urban, D = 1 jam
    kode_ada = sorted(ev["kode"].unique())
    ncol = 4
    nrow = int(np.ceil(len(kode_ada) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(12, 2.8 * nrow), sharey=True)
    for ax, kode in zip(np.ravel(axs), kode_ada):
        e = subset(ev[(ev.kode == kode) & (ev.jenis == "urban") & (ev.produk == "imerg")], 1)
        for tau, mk in zip(K.TAU, ["o", "s", "^"]):
            _, tb = inti.laju_binning(e, tau)
            if not tb.empty:
                ax.plot(tb["td_med"], tb["q"], mk + "-", ms=3, lw=1, label=f"p{int(tau * 100)}")
        if len(e):
            t = np.linspace(e["td"].quantile(0.02), e["td"].quantile(0.98), 10)
            q0 = np.quantile(e["i"], 0.99)
            tm = e["td"].median()
            for f, ls in ((1, ":"), (2, "--")):
                ax.plot(t, q0 * np.exp(f * 0.06 * (t - tm)), "k", ls=ls, lw=0.8)
        ax.set_yscale("log")
        ax.set_title(nama_kota[kode], fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in np.ravel(axs)[len(kode_ada):]:
        ax.axis("off")
    np.ravel(axs)[0].legend(fontsize=6)
    fig.supxlabel("Pre-event dew point (°C)")
    fig.supylabel("1-h intensity (mm h$^{-1}$)")
    fig.tight_layout()
    fig.savefig(os.path.join(hasil, "gambar1_scaling_bin.png"), dpi=200)
    plt.close(fig)

    # Gambar 2: laju p99 terhadap durasi per rezim (IMERG, urban)
    sub = laju[(laju.tau == 0.99) & (laju.jenis == "urban") & (laju.produk == "imerg")]
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for r, g in sub.groupby("rezim"):
        m = g.groupby("D")["laju_qr"].median()
        ax.plot(m.index, m.values, "o-", color=warna_r[r], label=r)
        for kode, gk in g.groupby("kode"):
            ax.plot(gk["D"], gk["laju_qr"], color=warna_r[r], alpha=0.25, lw=0.7)
    ax.axhline(6.0, color="k", ls=":", lw=0.8)
    ax.axhline(12.0, color="k", ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks(K.DURASI, [str(d) for d in K.DURASI])
    ax.set_xlabel("Duration (h)")
    ax.set_ylabel("Scaling rate, 0.99 quantile (% °C$^{-1}$)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(hasil, "gambar2_laju_durasi.png"), dpi=200)
    plt.close(fig)

    # Gambar 3: sebaran tingkat absolut vs sebaran laju antar produk
    try:
        kons = pd.read_csv(os.path.join(hasil, "konsistensi_produk.csv"))
    except pd.errors.EmptyDataError:
        kons = pd.DataFrame()
    if kons.empty:
        kons = None
    fig, ax = plt.subplots(figsize=(4.6, 4))
    if kons is None:
        plt.close(fig)
        fig = None
    if fig is not None:
        for r, g in kons.merge(pd.DataFrame([(k, rr) for k, _, rr, *_ in K.KOTA], columns=["kode", "rezim"])).groupby("rezim"):
            ax.scatter(g["cv_tingkat_q99"] * 100, g["sd_laju_q99"], color=warna_r[r], s=14, label=r)
        ax.set_xlabel("Spread of 0.99 quantile across products (CV, %)")
        ax.set_ylabel("Spread of scaling rate across products (SD, % °C$^{-1}$)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(hasil, "gambar3_konsistensi.png"), dpi=200)
        plt.close(fig)

    # Gambar 4: faktor kenaikan U5 (+1 °C) per kota, D = 1 dan 24 jam, tiga produk
    g = gpd[(gpd.jenis == "urban") & (gpd.D.isin([1, 24]))].copy()
    g["kota"] = g["kode"].map(nama_kota)
    urut = [nama_kota[k] for k in sorted(g["kode"].unique(), key=lambda k: (rezim[k], k))]
    fig, axs = plt.subplots(1, 2, figsize=(9, 0.32 * len(urut) + 1.2), sharey=True)
    for ax, D in zip(axs, [1, 24]):
        for j, (pr, mk) in enumerate(zip(K.PRODUK, ["o", "s", "^"])):
            gg = g[(g.D == D) & (g.produk == pr)].set_index("kota").reindex(urut)
            ypos = np.arange(len(urut)) + (j - 1) * 0.22
            x = gg["mle_U5_d1"]
            ax.plot(x, ypos, mk, ms=4, label=K.NAMA_PRODUK[pr])
            if "mle_U5_d1_lo" in gg:
                ax.hlines(ypos, gg["mle_U5_d1_lo"], gg["mle_U5_d1_hi"], lw=0.8, color=ax.lines[-1].get_color())
        ax.axvline(1.0, color="k", lw=0.6)
        ax.set_title(f"D = {D} h", fontsize=9)
        ax.set_xlabel("Uplift factor U$_5$(+1 °C)")
    axs[0].set_yticks(np.arange(len(urut)), urut, fontsize=8)
    axs[0].invert_yaxis()
    axs[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(hasil, "gambar4_kenaikan.png"), dpi=200)
    plt.close(fig)


def ringkasan(ev, laju, gpd, hasil):
    class _A: pass
    a = _A(); a.hasil = hasil
    # --- konsistensi produk
    kons = []
    for (kode, jenis, D), g in laju[laju.tau == 0.99].groupby(["kode", "jenis", "D"]):
        lev = []
        for pr in K.PRODUK:
            e = ev[(ev.kode == kode) & (ev.jenis == jenis) & (ev.produk == pr)]
            if len(e):
                lev.append(np.quantile(e[f"i{D}"], 0.99))
        if len(lev) >= 2 and len(g) >= 2:
            kons.append({"kode": kode, "jenis": jenis, "D": D,
                         "cv_tingkat_q99": np.std(lev, ddof=1) / np.mean(lev),
                         "sd_laju_q99": g["laju_qr"].std(ddof=1),
                         "laju_min": g["laju_qr"].min(), "laju_maks": g["laju_qr"].max()})
    (pd.DataFrame(kons) if kons else pd.DataFrame(columns=["kode", "jenis", "D", "cv_tingkat_q99", "sd_laju_q99"]))\
        .to_csv(os.path.join(a.hasil, "konsistensi_produk.csv"), index=False)

    # --- meta-regresi per rezim (urban, tiap produk, D, tau)
    meta = []
    for (pr, D, tau), g in laju[laju.jenis == "urban"].groupby(["produk", "D", "tau"]):
        g = g.dropna(subset=["laju_qr", "se_boot"])
        if g["rezim"].nunique() < 2 or len(g) < 4:
            continue
        lv = sorted(g["rezim"].unique())
        X = np.column_stack([np.ones(len(g))] + [(g["rezim"] == r).astype(float) for r in lv[1:]])
        beta, se, t2 = inti.meta_reml(g["laju_qr"].values, g["se_boot"].values ** 2, X)
        rec = {"produk": pr, "D": D, "tau": tau, "rezim_acuan": lv[0], "tau2": t2,
               "acuan_est": beta[0], "acuan_se": se[0]}
        for j, r in enumerate(lv[1:], start=1):
            rec[f"beda_{r}"], rec[f"se_{r}"] = beta[j], se[j]
            rec[f"p_{r}"] = 2 * stats.norm.sf(abs(beta[j] / se[j]))
        meta.append(rec)
    (pd.DataFrame(meta) if meta else pd.DataFrame(columns=["produk", "D", "tau", "catatan"]))\
        .to_csv(os.path.join(a.hasil, "meta_rezim.csv"), index=False)
    pass

    gambar(ev, laju, gpd, hasil)


def gabung(a):
    """Gabungkan hasil beberapa run (mis. IMERG dan GSMaP) lalu buat ringkasan dan gambar."""
    import glob
    os.makedirs(a.hasil, exist_ok=True)
    dirs = [d for d in a.gabung.split(",") if d]
    for nama in ["tabel3_kejadian.csv", "tabel4_laju_scaling.csv", "tabel5_beda_urban_rural.csv",
                 "hook.csv", "tabel6_gpd_kenaikan.csv"]:
        bag = [pd.read_csv(os.path.join(d, nama)) for d in dirs if os.path.exists(os.path.join(d, nama))]
        pd.concat(bag, ignore_index=True).to_csv(os.path.join(a.hasil, nama), index=False)
    ev = pd.concat([pd.read_parquet(f) for f in glob.glob(os.path.join(a.antara, "kejadian_*.parquet"))], ignore_index=True)
    laju = pd.read_csv(os.path.join(a.hasil, "tabel4_laju_scaling.csv"))
    gpd = pd.read_csv(os.path.join(a.hasil, "tabel6_gpd_kenaikan.csv"))
    ringkasan(ev, laju, gpd, a.hasil)


def hitung_laju(ev, a, info, t_mulai):
    tugas = []
    for kode in sorted(ev["kode"].unique()):
        for produk in K.PRODUK:
            for D in K.DURASI:
                eu = ev[(ev.kode == kode) & (ev.produk == produk) & (ev.jenis == "urban")]
                er = ev[(ev.kode == kode) & (ev.produk == produk) & (ev.jenis == "rural")]
                if len(eu) == 0:
                    continue
                tugas.append((kode, produk, D, subset(eu, D), subset(er, D) if len(er) else None))
    out = Parallel(n_jobs=a.jobs, verbose=5)(
        delayed(tugas_laju)(k, p, D, eu, er, a.B, K.SEED + i) for i, (k, p, D, eu, er) in enumerate(tugas))
    laju = pd.DataFrame([r for o in out for r in o[0]])
    beda = pd.DataFrame([r for o in out for r in o[1]])
    hk = pd.DataFrame([r for o in out for r in o[2]])
    for df in (laju, beda, hk):
        if len(df):
            df.insert(1, "kota", df["kode"].map(lambda k: info[k][0]))
            df.insert(2, "rezim", df["kode"].map(lambda k: info[k][1]))
    laju.to_csv(os.path.join(a.hasil, "tabel4_laju_scaling.csv"), index=False)
    beda.to_csv(os.path.join(a.hasil, "tabel5_beda_urban_rural.csv"), index=False)
    hk.to_csv(os.path.join(a.hasil, "hook.csv"), index=False)
    print(f"[{time.time() - t_mulai:.0f}s] laju selesai")

    # --- ringkasan kejadian (Tabel 3)
    ring = (ev.groupby(["kode", "kota", "rezim", "jenis", "produk"])
              .agg(n_kejadian=("i1", "size"), td_median=("td", "median"),
                   i1_q99=("i1", lambda x: np.quantile(x, 0.99)))
              .reset_index())
    ring.to_csv(os.path.join(a.hasil, "tabel3_kejadian.csv"), index=False)

    return laju


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--antara", default="antara")
    ap.add_argument("--hasil", default="hasil")
    ap.add_argument("--B", type=int, default=K.B_BOOT)
    ap.add_argument("--B_gpd", type=int, default=K.B_BOOT_GPD)
    ap.add_argument("--gpd_durasi", default="1,24", help="durasi yang diberi bootstrap faktor kenaikan")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--cepat", action="store_true")
    ap.add_argument("--produk", default=",".join(K.PRODUK), help="mis. imerg atau mvk,gc")
    ap.add_argument("--gabung", default="", help="folder hasil yang digabung, dipisah koma; hanya langkah ringkasan dan gambar")
    ap.add_argument("--hanya_gpd", action="store_true", help="pakai tabel laju yang sudah ada; jalankan GPD dan ringkasan saja")
    a = ap.parse_args()
    if a.gabung:
        gabung(a)
        return
    K.PRODUK = [p for p in a.produk.split(",") if p]
    if a.cepat:
        a.B, a.B_gpd = 50, 20
    os.makedirs(a.hasil, exist_ok=True)
    t_mulai = time.time()

    hujan, td = muat(a.antara)
    ev = bangun_kejadian(hujan, td)
    ev.to_parquet(os.path.join(a.antara, f"kejadian_{'_'.join(K.PRODUK)}.parquet"))
    info = {k: (n, r) for k, n, r, *_ in K.KOTA}
    print(f"[{time.time() - t_mulai:.0f}s] kejadian: {len(ev)} baris")

    if a.hanya_gpd:
        laju = pd.read_csv(os.path.join(a.hasil, "tabel4_laju_scaling.csv"))
    else:
        laju = hitung_laju(ev, a, info, t_mulai)
    # --- GPD
    dur_boot = [int(x) for x in a.gpd_durasi.split(",")]
    tugas = []
    for (kode, jenis, produk), g in ev.groupby(["kode", "jenis", "produk"]):
        for D in K.DURASI:
            e = subset(g, D)
            if len(e) < 300:
                continue
            Bg = a.B_gpd if (D in dur_boot and jenis == "urban") else 0
            tugas.append((kode, jenis, produk, D, e, Bg, jenis == "urban"))
    out = Parallel(n_jobs=a.jobs, verbose=5)(
        delayed(tugas_gpd)(k, j, p, D, e, Bg, K.SEED + 7 * i, gof)
        for i, (k, j, p, D, e, Bg, gof) in enumerate(tugas))
    gpd = pd.DataFrame(out)
    gpd.insert(1, "kota", gpd["kode"].map(lambda k: info[k][0]))
    gpd.insert(2, "rezim", gpd["kode"].map(lambda k: info[k][1]))
    gpd.to_csv(os.path.join(a.hasil, "tabel6_gpd_kenaikan.csv"), index=False)
    print(f"[{time.time() - t_mulai:.0f}s] GPD selesai")

    ringkasan(ev, laju, gpd, a.hasil)
    print(f"[{time.time() - t_mulai:.0f}s] selesai; hasil di {a.hasil}/")


if __name__ == "__main__":
    main()
