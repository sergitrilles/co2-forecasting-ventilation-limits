"""Output-error (OE) estimator, v7 implementation (second internal review; reports/23_chatgpt_review_v6.md).

Model, exact discretisation with inputs held constant over each step:
    x_{t+1} = e_t x_t + a N_t (1 - e_t) / lam_t - dCe_t,   e_t = exp(-lam_t dt),   lam_t = lam0 + sum_j beta_j z_j(t)
    dCe_t = Ce_{t+1} - Ce_t is zero for a baseline that is constant within the segment (daily percentile) and non-zero
    for a time-varying measured supply concentration (equivalent to writing the balance in absolute concentration).
Changes with respect to 45_output_error.py:
  * the initial state of every segment is a free parameter, profiled out analytically (the trajectory is linear in it);
  * the input alignment is explicit: `shift` = 0 uses (N_t, z_t) for the step t -> t+1, +1 uses (N_{t+1}, z_{t+1});
  * the lower bound on a can be removed (a_lb = -inf) to compare with the unconstrained OLS estimator E1;
  * the optimiser status, number of evaluations and active bounds are returned.
Bounds: a >= a_lb (default 0), lam0 in [-5, 50] h-1, beta in [-50, 50] h-1, lam_t floored at 1e-4 h-1.
Optimiser: scipy.optimize.least_squares (trust-region reflective), default tolerances (1e-8), max 300 evaluations."""
import numpy as np
from scipy.optimize import least_squares

LAM_FLOOR = 1e-4


def pad(x, N, Z, seg, dce=None):
    ids = np.unique(seg); L = max((seg == s).sum() for s in ids); S = len(ids)
    X = np.full((S, L), np.nan); NN = np.zeros((S, L)); ZZ = np.zeros((Z.shape[1], S, L)); DC = np.zeros((S, L))
    for i, s in enumerate(ids):
        m = np.flatnonzero(seg == s); n = len(m)
        X[i, :n] = x[m]; NN[i, :n] = N[m]; ZZ[:, i, :n] = Z[m].T
        if dce is not None: DC[i, :n - 1] = np.diff(dce[m])
    return X, NN, ZZ, DC


def shift_inputs(NN, ZZ, X, k):
    """k = +1: the step t -> t+1 uses the inputs stored at t+1; k = -1: those stored at t-1 (edge values repeated)."""
    if k == 0: return NN, ZZ
    if k > 0:
        N2 = np.concatenate([NN[:, k:], NN[:, -1:].repeat(k, 1)], 1); Z2 = np.concatenate([ZZ[:, :, k:], ZZ[:, :, -1:].repeat(k, 2)], 2)
    else:
        k = -k; N2 = np.concatenate([NN[:, :1].repeat(k, 1), NN[:, :-k]], 1); Z2 = np.concatenate([ZZ[:, :, :1].repeat(k, 2), ZZ[:, :, :-k]], 2)
    return N2, Z2


def responses(a, lam0, beta, NN, ZZ, DC, dt):
    """Forced response F (zero initial state) and homogeneous response H (unit initial state)."""
    S, L = NN.shape; F = np.zeros((S, L)); H = np.ones((S, L)); f = np.zeros(S); h = np.ones(S)
    for t in range(L):
        F[:, t] = f; H[:, t] = h
        lam = np.maximum(lam0 + np.tensordot(beta, ZZ[:, :, t], axes=1), LAM_FLOOR); e = np.exp(-lam * dt)
        f = e * f + a * NN[:, t] / lam * (1 - e) - DC[:, t]; h = e * h
    return F, H


def trajectory(p, X, NN, ZZ, DC, dt, useN=True, x0=None):
    a = p[0] if useN else 0.0; lam0 = p[1 if useN else 0]; beta = np.asarray(p[2 if useN else 1:])
    F, H = responses(a, lam0, beta, NN, ZZ, DC, dt); obs = np.isfinite(X)
    if x0 is None:
        num = np.where(obs, H * (np.nan_to_num(X) - F), 0).sum(1); den = np.where(obs, H * H, 0).sum(1)
        x0 = num / np.maximum(den, 1e-12)
    return F + H * x0[:, None], x0


def fit(X, NN, ZZ, DC, dt, useN, p0, a_lb=0.0, full=False):
    obs = np.isfinite(X)
    r = lambda p: (trajectory(p, X, NN, ZZ, DC, dt, useN)[0] - X)[obs]
    nb = ZZ.shape[0]
    lb = np.array(([a_lb] if useN else []) + [-5.0] + [-50.0] * nb); ub = np.array(([np.inf] if useN else []) + [50.0] + [50.0] * nb)
    p0 = np.clip(np.asarray(p0, float), np.where(np.isfinite(lb), lb + 1e-9, -1e12), ub - 1e-9)
    f = least_squares(r, p0, bounds=(lb, ub), max_nfev=300)
    if not full: return f.x
    at_bound = bool(np.any(np.abs(f.x - lb) < 1e-6) or np.any(np.abs(f.x - ub) < 1e-6))
    return f.x, dict(status=int(f.status), nfev=int(f.nfev), at_bound=at_bound, rmse=float(np.sqrt(np.mean(f.fun ** 2))), n=int(obs.sum()))


def fit_e1(x, N, Z, seg, dt, useN):
    """E1: centred differences + OLS, unconstrained."""
    rows = []
    for s in np.unique(seg):
        m = np.flatnonzero(seg == s)
        if len(m) < 3: continue
        i = m[1:-1]; rows.append(np.c_[(x[i + 1] - x[i - 1]) / (2 * dt), N[i], -x[i][:, None] * np.c_[np.ones(len(i)), Z[i]]])
    A = np.vstack(rows); cols = A[:, 1:] if useN else A[:, 2:]
    return np.linalg.lstsq(cols, A[:, 0], rcond=None)[0]
