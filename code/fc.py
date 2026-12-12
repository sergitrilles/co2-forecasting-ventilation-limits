"""Forecasting utilities: sample construction, surrogates, models, metrics."""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

L = 12  # lags (1 h of history)
HORIZONS = [1, 3, 6, 12, 24]  # x 5 min


def samples(c, index, h, room, L=L):
    """Windows with complete history and target. Returns dict of arrays.
    c: 1-D float array on regular 5-min grid (NaN = missing)."""
    n = len(c)
    if n < L + h + 1:
        return None
    W = sliding_window_view(c, L + h)          # rows: c[i : i+L+h]
    X = W[:, :L]
    y = W[:, -1]
    ok = ~np.isnan(X).any(1) & ~np.isnan(y)
    t0 = index[L - 1: n - h]                    # time of last observed value
    tt = index[L - 1 + h:]                      # target time
    mod = (tt.hour * 60 + tt.minute).values
    clock = np.c_[np.sin(2 * np.pi * mod / 1440), np.cos(2 * np.pi * mod / 1440),
                  np.sin(4 * np.pi * mod / 1440), np.cos(4 * np.pi * mod / 1440),
                  (tt.dayofweek.values >= 5).astype(float), tt.dayofweek.values.astype(float), mod.astype(float)]
    return dict(X=X[ok], y=y[ok], last=X[ok, -1], clock=clock[ok], t=t0[ok], pos=np.flatnonzero(ok),
                room=np.full(ok.sum(), room))


def stack(parts):
    parts = [p for p in parts if p is not None and len(p["y"])]
    return {k: (np.concatenate([p[k] for p in parts]) if k != "t" else np.concatenate([p[k].values for p in parts]))
            for k in parts[0]}


def feats(S, kind):
    """kind: 'lags' (history relative to last value), 'clock', 'lags+clock'."""
    rel = S["X"] - S["last"][:, None]
    lag = np.c_[rel[:, :-1], S["last"]]
    if kind == "lags":
        return lag
    if kind == "clock":
        return S["clock"]
    return np.c_[lag, S["clock"]]


def fit_predict(model, Str, Ste, kind, seed=0):
    """All models predict the increment y - last (persistence is the zero model)."""
    Xtr, Xte = feats(Str, kind), feats(Ste, kind)
    ytr = Str["y"] - Str["last"] if kind != "clock" else Str["y"]
    if model == "hgb":
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=seed)
    elif model == "ridge":
        m = Ridge(alpha=1.0)
    else:
        raise ValueError(model)
    m.fit(Xtr, ytr)
    p = m.predict(Xte)
    return p + (Ste["last"] if kind != "clock" else 0.0)


def metrics(y, p, last):
    e = y - p
    e0 = y - last
    return dict(rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(np.abs(e))),
                r2=float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)),
                skill=float(1 - np.mean(e ** 2) / np.mean(e0 ** 2)), rmse_pers=float(np.sqrt(np.mean(e0 ** 2))), n=int(len(y)))


# ---------------------------------------------------------------- surrogates
def _fill(c):
    s = pd.Series(c).interpolate(limit_direction="both")
    return s.values


def phase_randomized(c, rng):
    """Fourier-transform surrogate: same power spectrum (hence same linear autocorrelation),
    random phases -> stationary linear Gaussian process. NaN pattern of the original is re-imposed."""
    x = _fill(c)
    mu = x.mean()
    F = np.fft.rfft(x - mu)
    ph = rng.uniform(0, 2 * np.pi, len(F))
    ph[0] = 0
    if len(x) % 2 == 0:
        ph[-1] = 0
    s = np.fft.irfft(np.abs(F) * np.exp(1j * ph), n=len(x)) + mu
    s[np.isnan(c)] = np.nan
    return s


def iaaft(c, rng, n_iter=50):
    """Iterative amplitude-adjusted FT surrogate: same marginal distribution and (approximately)
    same spectrum; temporal asymmetry and timing destroyed."""
    x = _fill(c)
    amp = np.abs(np.fft.rfft(x))
    srt = np.sort(x)
    s = rng.permutation(x)
    for _ in range(n_iter):
        F = np.fft.rfft(s)
        s = np.fft.irfft(amp * np.exp(1j * np.angle(F)), n=len(x))
        s = srt[np.argsort(np.argsort(s))]
    s = s.astype(float)
    s[np.isnan(c)] = np.nan
    return s


def time_reversed(c, rng=None):
    return c[::-1].copy()
