"""Certificate matrix and optimiser written from the paper's equations.

Nothing here uses the certificate or the solver of poly_certificate; only the
problem data (anchors, squared distances, sigmas) are read from a Problem.
"""

import numpy as np
from scipy.linalg import eigvalsh, solveh_banded


class Data:
    def __init__(self, prob, prior):
        self.Y, self.D2, self.prior = prob.anchors, prob.D_noisy.T, prior
        self.N, self.M = self.D2.shape
        self.d = self.Y.shape[1]
        self.k = 2 * self.d if prior == "constant-velocity" else self.d
        self.w = prob.Sig_inv[0, 0] / self.D2.size  # Sigma^-1 / E
        self.gt = prob.trajectory
        self.R = self._prior_matrix(1.0 / prob.Q[0, 0]) / self.N

    def _prior_matrix(self, qinv):
        """Eqs. (21)-(26), unit time steps: sum of e'Q^-1 e over neighbours."""
        N, d, k = self.N, self.d, self.k
        R = np.zeros((N * k, N * k))
        if self.prior == "no":
            return R
        if self.prior == "zero-velocity":
            phi, Qi = np.eye(d), qinv * np.eye(d)
        else:
            phi = np.kron([[1.0, 1.0], [0.0, 1.0]], np.eye(d))
            Qi = qinv * np.kron(np.linalg.inv([[1 / 3, 1 / 2], [1 / 2, 1.0]]), np.eye(d))
        E = np.hstack([phi, -np.eye(k)])
        block = E.T @ Qi @ E
        for n in range(N - 1):
            s = slice(n * k, (n + 2) * k)
            R[s, s] += block
        return R

    def err(self, X):
        return self.D2 - ((X[:, None, :] - self.Y[None]) ** 2).sum(2)

    def cost(self, th):
        e, t = self.err(th[:, : self.d]), th.ravel()
        return self.w * (e**2).sum() + t @ self.R @ t


def lift(D, th):
    z = (th[:, : D.d] ** 2).sum(1)
    return np.append(np.c_[th, z].ravel(), 1.0)


def certificate_matrix(D, th, centred=False):
    """Dense H of eq. (28) with the multipliers of eqs. (14) and (30).

    centred=True gives the leading block after the change of variables
    x = xhat + x', z = |xhat|^2 + 2 xhat'x' + z' (a congruence, so H is p.s.d. iff
    this block is, once H ghat = 0). It avoids the cancellation in H at low noise.
    """
    N, d, k = D.N, D.d, D.k
    K = k + 1
    X = th[:, :d]
    e = D.err(X)
    lam = -2 * D.w * e.sum(1)
    H = np.zeros((N * K + 1, N * K + 1))
    keep = np.concatenate([np.arange(k) + n * K for n in range(N)])
    H[np.ix_(keep, keep)] = D.R
    for n in range(N):
        ix = np.r_[n * K : n * K + d, n * K + k]
        A = D.Y - X[n] if centred else D.Y
        Q = np.c_[2 * A, -np.ones(D.M)]
        H[np.ix_(ix, ix)] += D.w * Q.T @ Q
        H[ix[:-1], ix[:-1]] += lam[n]
        if not centred:
            b = D.D2[n] - (D.Y**2).sum(1)
            q = D.w * Q.T @ b
            q[-1] -= 0.5 * lam[n]
            H[ix, -1] += q
            H[-1, ix] += q
            H[-1, -1] += D.w * b @ b
    H[-1, -1] += -D.cost(th)
    return H[:-1, :-1] if centred else H


def scaled_min_eig(D, th):
    """Smallest eigenvalue of the centred matrix, scaled to unit diagonal."""
    H = certificate_matrix(D, th, centred=True)
    s = 1 / np.sqrt(np.abs(np.diag(H)) + 1e-300)
    return eigvalsh(H * s[:, None] * s[None], subset_by_index=[0, 0])[0]


def lm(D, th, iters=300):
    """Levenberg-Marquardt on the original (quartic) cost, banded solves."""
    N, d, k = D.N, D.d, D.k
    bw = 2 * k
    Rb = np.array([np.r_[np.diagonal(D.R, -j), np.zeros(j)] for j in range(bw)])
    c, mu = D.cost(th), 1e-3
    for _ in range(iters):
        X = th[:, :d]
        A = 2 * (D.Y[None] - X[:, None])
        e = D.err(X)
        g = D.R @ th.ravel()
        g.reshape(N, k)[:, :d] += D.w * np.einsum("nmi,nm->ni", A, e)
        G = D.w * np.einsum("nmi,nmj->nij", A, A)
        B = Rb.copy()
        for i in range(d):
            for j in range(i + 1):
                B[i - j, np.arange(N) * k + j] += G[:, i, j]
        for _ in range(30):
            C = B.copy()
            C[0] += mu * B[0]
            try:
                new = th - solveh_banded(C, g, lower=True, check_finite=False).reshape(N, k)
                cn = D.cost(new)
            except np.linalg.LinAlgError:
                cn = np.inf
            if cn <= c:
                break
            mu *= 4
        else:
            return th, c
        done = c - cn <= 1e-13 * c
        th, c, mu = new, cn, max(mu / 5, 1e-12)
        if done:
            break
    return th, c


def lm_points(D, X, iters=200):
    """No prior: every position is its own small problem; returns cost per position."""
    mu = np.full(D.N, 1e-3)
    c = D.w * (D.err(X) ** 2).sum(1)
    for _ in range(iters):
        A = 2 * (D.Y[None] - X[:, None])
        g = np.einsum("nmi,nm->ni", A, D.err(X))
        G = np.einsum("nmi,nmj->nij", A, A)
        tr = np.trace(G, axis1=1, axis2=2)
        G = G + (mu * tr)[:, None, None] * np.eye(D.d)
        new = X - np.linalg.solve(G, g[..., None])[..., 0]
        cn = D.w * (D.err(new) ** 2).sum(1)
        ok = cn <= c
        X = np.where(ok[:, None], new, X)
        c = np.where(ok, cn, c)
        mu = np.clip(np.where(ok, mu / 5, mu * 4), 1e-12, 1e12)
    return X, c


def start(D, s, rng):
    """Start number s: truth, mirrored truth, partly mirrored, smooth or scattered."""
    c = D.Y.mean(0)
    nrm = np.linalg.svd(D.Y - c)[2][-1]
    mirror = D.gt - 2 * ((D.gt - c) @ nrm)[:, None] * nrm
    lo, hi = D.Y.min(0), D.Y.max(0)
    size = hi - lo
    if s == 0:
        X = D.gt.copy()
    elif s == 1:
        X = mirror
    elif s % 3 == 0:
        a, b = np.sort(rng.integers(0, D.N + 1, 2))
        X = D.gt.copy()
        X[a:b] = mirror[a:b]
    elif s % 3 == 1:
        p, q = lo - size / 2 + 2 * size * rng.random((2, D.d))
        X = p + np.linspace(0, 1, D.N)[:, None] * (q - p)
    else:
        X = lo - size / 2 + 2 * size * rng.random((D.N, D.d))
    if D.prior == "constant-velocity":
        return np.c_[X, np.gradient(X, axis=0)]
    return X


def best_of(D, n_starts, seed=0):
    """Smallest cost found from n_starts own starts."""
    rng = np.random.default_rng(seed)
    if D.prior == "no":
        costs = [lm_points(D, start(D, s, rng))[1] for s in range(n_starts)]
        return float(np.min(costs, axis=0).sum())
    return float(min(lm(D, start(D, s, rng))[1] for s in range(n_starts)))
