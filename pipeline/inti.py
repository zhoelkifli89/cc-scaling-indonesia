"""Fungsi inti: ekstraksi badai, pemasangan Td, regresi kuantil, hook,
GPD berkovariat (MLE dan MDPDE), indeks ekstremal, faktor kenaikan,
bootstrap blok-tahun dan meta-regresi efek acak."""
import numpy as np
import pandas as pd
from scipy import optimize, sparse
from scipy.optimize import linprog

import fnm
import konfigurasi as K


# ----------------------------------------------------------------------------
# 1. Badai dan intensitas kejadian
# ----------------------------------------------------------------------------
def ekstrak_badai(waktu, hujan, durasi=K.DURASI, ambang=K.AMBANG_BASAH, jeda=K.JEDA_BADAI):
    """waktu: DatetimeIndex per jam (berurutan, lengkap); hujan: array mm/jam (NaN = hilang).
    Badai = jam basah yang dipisahkan < `jeda` jam kering. Untuk tiap durasi D,
    intensitas = total D-jam bergerak terbesar di dalam badai / D (mm/jam).
    Badai yang memuat jam hilang dibuang."""
    p = np.asarray(hujan, float)
    basah = np.nan_to_num(p, nan=0.0) > ambang
    idx = np.flatnonzero(basah)
    if idx.size == 0:
        return pd.DataFrame()
    putus = np.flatnonzero(np.diff(idx) > jeda)          # selisih > jeda berarti >= jeda jam kering
    mulai = np.r_[idx[0], idx[putus + 1]]
    akhir = np.r_[idx[putus], idx[-1]]
    baris = []
    for s, e in zip(mulai, akhir):
        seg = p[s:e + 1]
        if np.isnan(seg).any():
            continue
        rek = {"t0": waktu[s], "durasi_badai": e - s + 1, "total": seg.sum()}
        cs = np.r_[0.0, np.cumsum(seg)]
        for D in durasi:
            if D >= seg.size:
                rek[f"i{D}"] = seg.sum() / D             # jendela D jam mencakup seluruh badai
            else:
                rek[f"i{D}"] = (cs[D:] - cs[:-D]).max() / D
        baris.append(rek)
    return pd.DataFrame(baris)


# ----------------------------------------------------------------------------
# 2. Td sebelum kejadian
# ----------------------------------------------------------------------------
def pasang_td(t0, td_waktu, td_nilai, jendela=K.JENDELA_TD, min_obs=K.MIN_OBS_TD):
    """Rata-rata Td pada [t0 - jendela[0] jam, t0 - jendela[1] jam] (inklusif)."""
    tw = td_waktu.values.astype("datetime64[m]").astype(np.int64)
    tv = np.asarray(td_nilai, float)
    cs = np.r_[0.0, np.cumsum(tv)]
    t = pd.DatetimeIndex(t0).values.astype("datetime64[m]").astype(np.int64)
    a = np.searchsorted(tw, t - jendela[0] * 60, side="left")
    b = np.searchsorted(tw, t - jendela[1] * 60, side="right")
    n = b - a
    rata = np.where(n >= min_obs, (cs[b] - cs[a]) / np.maximum(n, 1), np.nan)
    return rata


# ----------------------------------------------------------------------------
# 3. Regresi kuantil (LP eksak dengan HiGHS)
# ----------------------------------------------------------------------------
def regresi_kuantil(X, y, tau):
    """min sum rho_tau(y - Xb) dengan Frisch-Newton; HiGHS sebagai cadangan.
    Mengembalikan (b, loss)."""
    try:
        bb = fnm.rq_fnm(X, y, tau)
        if np.all(np.isfinite(bb)):
            r = y - X @ bb
            return bb, float(np.sum(r * (tau - (r < 0))))
    except np.linalg.LinAlgError:
        pass
    return regresi_kuantil_lp(X, y, tau)


def regresi_kuantil_lp(X, y, tau):
    """Versi LP eksak (HiGHS)."""
    n, p = X.shape
    # variabel: b+ (p), b- (p), u+ (n), u- (n)
    c = np.r_[np.zeros(2 * p), tau * np.ones(n), (1 - tau) * np.ones(n)]
    Xs = sparse.csr_matrix(X)
    I = sparse.identity(n, format="csr")
    A = sparse.hstack([Xs, -Xs, I, -I], format="csr")
    res = linprog(c, A_eq=A, b_eq=y, bounds=(0, None), method="highs")
    if not res.success:
        return np.full(p, np.nan), np.nan
    b = res.x[:p] - res.x[p:2 * p]
    return b, res.fun


def desain(td, bulan, segmen=None):
    """Matriks [1, Td, (Td-c)+, dummy bulan (11)]."""
    kol = [np.ones_like(td), td]
    if segmen is not None:
        kol.append(np.maximum(td - segmen, 0.0))
    for m in range(2, 13):
        kol.append((bulan == m).astype(float))
    X = np.column_stack(kol)
    # buang dummy bulan tanpa kejadian agar LP tidak singular
    ada = X.any(axis=0) | (np.arange(X.shape[1]) < (3 if segmen is not None else 2))
    return X[:, ada]


def laju_qr(ev, tau):
    """Laju scaling (% per derajat) dari regresi kuantil log-intensitas dengan efek bulan."""
    X = desain(ev["td"].values, ev["bulan"].values)
    b, _ = regresi_kuantil(X, np.log(ev["i"].values), tau)
    return 100 * (np.exp(b[1]) - 1)


def laju_cc(td):
    """Laju CC lokal (% per derajat) dari pendekatan Magnus."""
    return 100 * 17.625 * 243.04 / (243.04 + td) ** 2


def laju_binning(ev, tau, min_per_bin=150, maks_bin=20):
    """Laju dari bin Td berukuran sama; kembalikan (laju, tabel bin)."""
    n = len(ev)
    nb = int(min(maks_bin, n // min_per_bin))
    if nb < 3:
        return np.nan, pd.DataFrame()
    e = ev.sort_values("td")
    kelompok = np.array_split(np.arange(n), nb)
    rows = []
    for g in kelompok:
        sub = e.iloc[g]
        rows.append({"td_med": sub["td"].median(), "q": np.quantile(sub["i"], tau), "n": len(sub)})
    tb = pd.DataFrame(rows)
    w = tb["n"].values
    A = np.column_stack([np.ones(nb), tb["td_med"].values])
    W = np.diag(w)
    coef = np.linalg.solve(A.T @ W @ A, A.T @ W @ np.log(tb["q"].values))
    return 100 * (np.exp(coef[1]) - 1), tb


def hook(ev, tau, persentil=range(20, 91, 5)):
    """Regresi kuantil tersegmentasi; kembalikan (c, kemiringan bawah, kemiringan atas) dalam %/derajat."""
    y = np.log(ev["i"].values)
    td = ev["td"].values
    terbaik = (np.inf, None, None)
    for q in persentil:
        c = np.percentile(td, q)
        X = desain(td, ev["bulan"].values, segmen=c)
        b, loss = regresi_kuantil(X, y, tau)
        if np.isfinite(loss) and loss < terbaik[0]:
            terbaik = (loss, c, b)
    _, c, b = terbaik
    if b is None:
        return np.nan, np.nan, np.nan
    return c, 100 * (np.exp(b[1]) - 1), 100 * (np.exp(b[1] + b[2]) - 1)


# ----------------------------------------------------------------------------
# 4. Bootstrap blok-tahun
# ----------------------------------------------------------------------------
def sampel_tahun(tahun_unik, B, rng):
    return [rng.choice(tahun_unik, size=tahun_unik.size, replace=True) for _ in range(B)]


def ambil_tahun(ev, pilihan):
    th = ev["tahun"].values
    per = {t: np.flatnonzero(th == t) for t in np.unique(th)}
    ix = np.concatenate([per[t] for t in pilihan if t in per])
    return ev.iloc[ix].reset_index(drop=True)


# ----------------------------------------------------------------------------
# 5. GPD berkovariat
# ----------------------------------------------------------------------------
def _gpd_logpdf(y, sigma, xi):
    z = 1 + xi * y / sigma
    if np.any(z <= 0):
        return None
    if abs(xi) < 1e-6:
        return -np.log(sigma) - y / sigma
    return -np.log(sigma) - (1 / xi + 1) * np.log(z)


def nll_gpd(theta, y, td, off=0.0):
    b0, b1, xi = theta
    sigma = np.exp(b0 + b1 * td + off)
    lp = _gpd_logpdf(y, sigma, xi)
    if lp is None or xi <= -0.5 or xi >= 1:
        return 1e12
    return -lp.sum()


def h_mdpde(theta, y, td, alpha, off=0.0):
    b0, b1, xi = theta
    sigma = np.exp(b0 + b1 * td + off)
    lp = _gpd_logpdf(y, sigma, xi)
    if lp is None or xi <= -0.5 or xi >= 1:
        return 1e12
    integral = sigma ** (-alpha) / (1 + alpha + alpha * xi)
    return np.mean(integral - (1 + 1 / alpha) * np.exp(alpha * lp))


def fit_gpd(y, td, metode="mle", alpha=0.2, awal=None, off=0.0):
    """log sigma = b0 + b1 Td + off; off = efek bulan dari regresi ambang (offset)."""
    tdc = td - td.mean()
    if awal is None:
        awal = np.array([np.log(np.mean(y / np.exp(off))), 0.0, 0.1])
    f = (lambda th: nll_gpd(th, y, tdc, off)) if metode == "mle" else (lambda th: h_mdpde(th, y, tdc, alpha, off))
    terbaik = None
    for xi0 in (awal[2], 0.0, 0.2):
        r = optimize.minimize(f, np.r_[awal[:2], xi0], method="Nelder-Mead",
                              options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 4000})
        if terbaik is None or r.fun < terbaik.fun:
            terbaik = r
    b0c, b1, xi = terbaik.x
    b0 = b0c - b1 * td.mean()          # kembali ke Td tak terpusat
    return {"b0": b0, "b1": b1, "xi": xi, "obj": terbaik.fun, "ok": terbaik.success}


def fit_gpd_xi_tetap0(y, td, off=0.0):
    """Model nol b1 = 0 untuk uji rasio kemungkinan."""
    f = lambda th: nll_gpd(np.r_[th[0], 0.0, th[1]], y, td * 0, off)
    r = optimize.minimize(f, np.r_[np.log(np.mean(y / np.exp(off))), 0.1], method="Nelder-Mead",
                          options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 4000})
    return r.fun


def fit_logistik(lebih, td):
    """logit p = a0 + a1 Td (MLE)."""
    tdc = td - td.mean()
    def nll(a):
        eta = a[0] + a[1] * tdc
        return np.sum(np.logaddexp(0, eta)) - np.sum(lebih * eta)
    r = optimize.minimize(nll, np.r_[np.log(lebih.mean() / (1 - lebih.mean())), 0.0], method="BFGS")
    a0c, a1 = r.x
    return a0c - a1 * td.mean(), a1


def residu_eksponensial(y, td, par, off=0.0):
    sigma = np.exp(par["b0"] + par["b1"] * td + off)
    xi = par["xi"]
    if abs(xi) < 1e-6:
        return y / sigma
    return np.log1p(xi * y / sigma) / xi


def cvm_eksponensial(E):
    """Statistik Cramer-von Mises terhadap Exp(1)."""
    E = np.sort(E)
    n = E.size
    F = 1 - np.exp(-E)
    return 1 / (12 * n) + np.sum((F - (2 * np.arange(1, n + 1) - 1) / (2 * n)) ** 2)


# ----------------------------------------------------------------------------
# 6. Indeks ekstremal (penaksir intervals Ferro-Segers) pada urutan maksimum badai
# ----------------------------------------------------------------------------
def indeks_ekstremal(lebih):
    pos = np.flatnonzero(lebih)
    if pos.size < 3:
        return np.nan
    T = np.diff(pos).astype(float)
    N = pos.size
    if T.max() <= 2:
        th = 2 * T.sum() ** 2 / ((N - 1) * np.sum(T ** 2))
    else:
        th = 2 * np.sum(T - 1) ** 2 / ((N - 1) * np.sum((T - 1) * (T - 2)))
    return min(1.0, th)


# ----------------------------------------------------------------------------
# 7. Faktor kenaikan tingkat kala ulang
# ----------------------------------------------------------------------------
def tingkat_kala_ulang(ev, par, n_tahun, T, delta=0.0):
    """Tingkat kala ulang T tahun bila Td semua kejadian digeser sebesar delta.
    Ambang u_e = exp(X_e q) bergantung Td dan bulan; peluang lewat ambang = 1 - q_u."""
    td = ev["td"].values + delta
    u = np.exp(par["q0"] + par["q1"] * delta + par["_logu_tanpa_geser"])
    sigma = np.exp(par["b0"] + par["b1"] * td + par["_off_semua"])
    xi = par["xi"]
    p_lewat = 1 - par["q_u"]

    def laju(x):
        y = x - u
        if abs(xi) < 1e-6:
            s = np.exp(-np.maximum(y, 0) / sigma)
        else:
            z = np.maximum(1 + xi * np.maximum(y, 0) / sigma, 0)
            s = np.where(z > 0, z ** (-1 / xi), 0.0)
        return np.sum(p_lewat * s) / n_tahun

    target = 1 / T
    lo = np.quantile(u, 0.99)
    if laju(lo) < target:
        return np.nan
    hi = lo + 10 * sigma.max()
    while laju(hi) > target:
        hi = lo + 2 * (hi - lo)
        if hi > 1e5:
            return np.nan
    try:
        return optimize.brentq(lambda x: laju(x) - target, lo, hi, xtol=1e-6, maxiter=500)
    except (RuntimeError, ValueError):
        return np.nan   # tidak konvergen (mis. ekor sangat berat); dicatat sebagai hilang


def analisis_gpd(ev, n_tahun, metode="mle", alpha=0.2, q=K.KUANTIL_AMBANG_GPD):
    """POT dengan ambang berkovariat: log u(Td, bulan) dari regresi kuantil tau = q;
    lebihan di atas ambang ~ GPD(sigma = exp(b0 + b1 Td), xi)."""
    X = desain(ev["td"].values, ev["bulan"].values)
    bq, _ = regresi_kuantil(X, np.log(ev["i"].values), q)
    logu = X @ bq
    u = np.exp(logu)
    off_semua = logu - bq[0] - bq[1] * ev["td"].values       # efek bulan dari regresi ambang
    m = ev["i"].values > u
    y = ev["i"].values[m] - u[m]
    tdx = ev["td"].values[m]
    par = fit_gpd(y, tdx, metode=metode, alpha=alpha, off=off_semua[m])
    par.update({"q0": 0.0, "q1": bq[1], "q_u": q, "_logu_tanpa_geser": logu, "_off_semua": off_semua})
    keluar = {"laju_ambang": 100 * (np.exp(bq[1]) - 1), "n_lebih": int(m.sum()),
              "b0": par["b0"], "b1": par["b1"], "xi": par["xi"], "obj": par["obj"], "ok": par["ok"]}
    for T in K.KALA_ULANG:
        x0 = tingkat_kala_ulang(ev, par, n_tahun, T, 0.0)
        keluar[f"x{T}"] = x0
        for d in K.DELTA_TD:
            xd = tingkat_kala_ulang(ev, par, n_tahun, T, d)
            keluar[f"U{T}_d{d:g}"] = xd / x0 if np.isfinite(x0) and x0 > 0 else np.nan
    keluar["_y"], keluar["_td"], keluar["_lebih"], keluar["_off"] = y, tdx, m, off_semua[m]
    return keluar


# ----------------------------------------------------------------------------
# 8. Meta-regresi efek acak (REML)
# ----------------------------------------------------------------------------
def meta_reml(yi, vi, X):
    yi, vi, X = map(np.asarray, (yi, vi, X))

    def negll(log_tau2):
        t2 = np.exp(log_tau2)
        w = 1 / (vi + t2)
        XtW = X.T * w
        A = XtW @ X
        beta = np.linalg.solve(A, XtW @ yi)
        r = yi - X @ beta
        return 0.5 * (np.sum(np.log(vi + t2)) + np.linalg.slogdet(A)[1] + np.sum(w * r ** 2))

    r = optimize.minimize_scalar(negll, bounds=(-20, 10), method="bounded")
    t2 = np.exp(r.x)
    w = 1 / (vi + t2)
    A = (X.T * w) @ X
    beta = np.linalg.solve(A, (X.T * w) @ yi)
    se = np.sqrt(np.diag(np.linalg.inv(A)))
    return beta, se, t2
