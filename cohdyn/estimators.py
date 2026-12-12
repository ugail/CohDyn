"""Estimators of the relaxation time from a training log: lag-one
autocorrelation, detrended fluctuation analysis, the channel-independent
transition matrix and the two-candidate assignment score."""
import numpy as np
import pandas as pd

DFA_CONSTANT = 5.40   # crossover scale = DFA_CONSTANT * relaxation time (calibrated at T = 262144)


def dfa_scales(T, scale_min=4, scales_per_octave=4):
    k = np.arange(0, 1 + int(np.floor(scales_per_octave * np.log2((T / 8) / scale_min))))
    return np.unique(np.round(scale_min * 2.0 ** (k / scales_per_octave)).astype(int))


def dfa_f2(x, scales):
    """x[T, R] -> F^2[len(scales), R] for DFA-1 with windows taken from both ends."""
    T = x.shape[0]
    Y = np.cumsum(x - x.mean(0), axis=0)
    out = np.empty((len(scales), x.shape[1]))
    for i, s in enumerate(scales):
        nw = T // s
        t = np.arange(s) - (s - 1) / 2.0
        den = (t ** 2).sum()
        acc = 0.0
        for seg in (Y[:nw * s], Y[T - nw * s:]):
            Wd = seg.reshape(nw, s, -1)
            b = np.einsum("wsr,s->wr", Wd, t) / den
            res = Wd - Wd.mean(1, keepdims=True) - b[:, None, :] * t[None, :, None]
            acc = acc + (res ** 2).mean(axis=(0, 1))
        out[i] = acc / 2.0
    return out


def local_slopes(scales, F2):
    a = np.gradient(0.5 * np.log(F2), np.log(scales))
    sm = a.copy()
    sm[1:-1] = (a[:-2] + a[1:-1] + a[2:]) / 3.0
    return sm


def crossover_scale(scales, F2, level=1.0):
    """First downward crossing of the local slope through `level`; NaN if none."""
    a = local_slopes(scales, F2)
    ls = np.log(scales)
    for j in range(len(a) - 1):
        if a[j] >= level > a[j + 1]:
            w = (a[j] - level) / (a[j] - a[j + 1])
            return float(np.exp(ls[j] + w * (ls[j + 1] - ls[j])))
    return float("nan")


def fit_slope(scales, F2, lo=None, hi=None):
    m = np.ones(len(scales), bool)
    if lo is not None:
        m &= scales >= lo
    if hi is not None:
        m &= scales <= hi
    if m.sum() < 4:
        return float("nan")
    return float(np.polyfit(np.log(scales[m]), 0.5 * np.log(F2[m]), 1)[0])


def acf_tau(x):
    """Relaxation time from the lag-one autocorrelation, one value per replicate."""
    z = x - x.mean(0)
    phi = (z[1:] * z[:-1]).sum(0) / (z ** 2).sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((phi > 0) & (phi < 1), -1.0 / np.log(phi), np.nan)


def transition_tau(u):
    """u[T, R, d] -> relaxation times [R, d] from the eigenvalues of Gamma_1 Gamma_0^{-1}, stiffest first."""
    out = np.full((u.shape[1], u.shape[2]), np.nan)
    ncomplex = 0
    for r in range(u.shape[1]):
        x = u[:, r] - u[:, r].mean(0)
        A = (x[1:].T @ x[:-1]) @ np.linalg.inv(x[:-1].T @ x[:-1])
        lam = np.linalg.eigvals(A)
        ncomplex += int((np.abs(lam.imag) > 1e-9).sum())
        lam = np.sort(lam.real)
        good = (lam > 0) & (lam < 1)
        out[r, good] = -1.0 / np.log(lam[good])
    return out, ncomplex


def assignment_scores(u, candidates, lengths, max_segments):
    """u[T, R, d]; candidates = [A_first, A_second]. Returns one row per segment with
    D = score(first) - score(second). D < 0 assigns the segment to the first candidate."""
    T, R, d = u.shape
    rows = []
    for N in lengths:
        nseg = min(T // N, max_segments)
        if nseg < 1:
            continue
        h = N // 2
        X = u[:nseg * N].reshape(nseg, N, R, d).transpose(0, 2, 1, 3).reshape(nseg * R, N, d)
        tr = X[:, :h] - X[:, :h].mean(1, keepdims=True)
        G0 = np.einsum("snd,sne->sde", tr[:, :-1], tr[:, :-1])
        G1 = np.einsum("snd,sne->sde", tr[:, 1:], tr[:, :-1])
        Ah = G1 @ np.linalg.inv(G0)
        E = tr[:, 1:] - tr[:, :-1] @ Ah.transpose(0, 2, 1)
        Si = np.linalg.inv(np.einsum("snd,sne->sde", E, E) / (h - 1))
        te = X[:, h:]
        sc = []
        for A in candidates:
            r = te[:, 1:] - te[:, :-1] @ A.T
            r = r - r.mean(1, keepdims=True)
            sc.append(np.einsum("snd,sde,sne->s", r, Si, r))
        D = sc[0] - sc[1]
        rep = np.tile(np.arange(R), nseg)
        rows += [{"length": int(N), "replicate": int(a), "D": float(b)} for a, b in zip(rep, D)]
    return pd.DataFrame(rows)
