"""Regresi kuantil dengan metode titik-interior Frisch-Newton (Portnoy dan Koenker 1997),
terjemahan numpy dari lp_fnm (Morillo dan Koenker; versi Matlab Eilers 2004)."""
import numpy as np


def _batas(x, dx):
    b = np.full(x.shape, 1e20)
    f = dx < 0
    b[f] = -x[f] / dx[f]
    return b


def rq_fnm(X, y, tau, beta=0.9995, kecil=1e-6, maks_iter=100):
    n, p = X.shape
    A = X.T                       # p x n
    c = -y                        # n
    u = np.ones(n)
    x = (1 - tau) * u             # titik awal layak
    b = A @ x
    s = u - x
    yd = np.linalg.lstsq(A.T, c, rcond=None)[0]   # p
    r = c - A.T @ yd
    r = r + 0.001 * (r == 0)
    z = np.where(r > 0, r, 0.0)
    w = z - r
    gap = c @ x - yd @ b + w @ u
    it = 0
    while gap > kecil and it < maks_iter:
        it += 1
        q = 1.0 / (z / x + w / s)
        r = z - w
        AQ = A * q
        M = AQ @ A.T
        rhs = q * r
        dy = np.linalg.solve(M, A @ rhs)
        dx = q * (A.T @ dy - r)
        ds = -dx
        dz = -z * (dx / x + 1)
        dw = -w * (ds / s + 1)
        fp = min(beta * min(_batas(x, dx).min(), _batas(s, ds).min()), 1.0)
        fd = min(beta * min(_batas(w, dw).min(), _batas(z, dz).min()), 1.0)
        if min(fp, fd) < 1:
            mu = z @ x + w @ s
            g = (z + fd * dz) @ (x + fp * dx) + (w + fd * dw) @ (s + fp * ds)
            mu = mu * (g / mu) ** 3 / (2 * n)
            dxdz = dx * dz
            dsdw = ds * dw
            xinv = 1 / x
            sinv = 1 / s
            xi = mu * (xinv - sinv)
            rhs = rhs + q * (dxdz - dsdw - xi)
            dy = np.linalg.solve(M, A @ rhs)
            dx = q * (A.T @ dy + xi - r - dxdz + dsdw)
            ds = -dx
            dz = mu * xinv - z - xinv * z * dx - dxdz
            dw = mu * sinv - w - sinv * w * ds - dsdw
            fp = min(beta * min(_batas(x, dx).min(), _batas(s, ds).min()), 1.0)
            fd = min(beta * min(_batas(w, dw).min(), _batas(z, dz).min()), 1.0)
        x = x + fp * dx
        s = s + fp * ds
        yd = yd + fd * dy
        w = w + fd * dw
        z = z + fd * dz
        gap = c @ x - yd @ b + w @ u
    return -yd
