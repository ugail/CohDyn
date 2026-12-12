"""Circuit model, dephasing channels, exact outputs, curvature and the
finite-shot training rule. The functions are those of the reproduction
notebook, with the circuit settings passed as arguments."""
import itertools
from fractions import Fraction

import numpy as np

NOISELESS = {"family": "none", "p": 0.0}
PAIR_ALIGNED = {"family": "dimer", "p": 0.08, "dimers": [[0, 1], [2, 3], [4, 5]]}
PAIR_SHIFTED = {"family": "dimer", "p": 0.08, "dimers": [[1, 2], [3, 4], [5, 0]]}
INSTANCES = {"A": {"teacher_seed": 20261207, "background_seed": 20261208},
             "B": {"teacher_seed": 20261217, "background_seed": 20261218}}


def local_dephasing(p):
    return {"family": "local", "p": p}


def graded_dephasing(p):
    return {"family": "graded", "p": p}


def collective_flip(p):
    return {"family": "correlated", "p": p}


def paper_instance(name):
    """Instance 'A' or 'B' of the paper (six qubits, six layers, readout on sites 0 to 2)."""
    return Model(**INSTANCES[name])


class Model:
    """Number-conserving brickwork circuit in its single-excitation sector.

    Each layer applies a trainable phase to every site, fixed hopping gates
    exp[-i beta (XX + YY) / 2] on alternating neighbouring pairs, and one use
    of the noise channel. The teacher phases and the hopping angles are drawn
    from the two seeds."""

    def __init__(self, teacher_seed, background_seed, n=6, L=6, readout_sites=(0, 1, 2),
                 input_sites=None, hop_angle_range=(0.5, 1.1)):
        cfg = {"hop_angle_range": hop_angle_range}
        self.n, self.L = n, L
        self.P = self.n * self.L
        self.readout = list(readout_sites)
        self.inputs = list(range(n)) if input_sites is None else list(input_sites)
        self.K, self.M = len(self.inputs), len(self.readout)
        rng = np.random.default_rng(background_seed)
        self.W, self.gates = [], []
        for l in range(self.L):
            W = np.eye(self.n, dtype=complex)
            layer = []
            for a in range(l % 2, self.n - 1, 2):
                beta = rng.uniform(*cfg["hop_angle_range"])
                W[a, a] = W[a + 1, a + 1] = np.cos(beta)
                W[a, a + 1] = W[a + 1, a] = -1j * np.sin(beta)
                layer.append((a, a + 1, beta))
            self.W.append(W)
            self.gates.append(layer)
        self.rho0 = np.zeros((self.K, self.n, self.n), dtype=complex)
        for k, s in enumerate(self.inputs):
            self.rho0[k, s, s] = 1.0
        self.teacher_seed = teacher_seed
        self.theta_star = np.random.default_rng(teacher_seed).uniform(
            -np.pi, np.pi, (self.L, self.n))
        P = self.P
        self.shifts = np.zeros((2 * P + 1, P))
        self.shifts[1 + np.arange(P), np.arange(P)] = np.pi / 2
        self.shifts[1 + P + np.arange(P), np.arange(P)] = -np.pi / 2


def site_flip_probabilities(model, cond):
    fam, p = cond["family"], cond["p"]
    if fam == "local":
        return np.full(model.n, p)
    if fam == "graded":
        return p * (np.arange(model.n) + 1) / model.n
    return np.zeros(model.n)


def coherence_factors(model, cond):
    """Elementwise sector action of one channel use, one matrix per layer."""
    if cond["family"] == "dimer":
        C = np.ones((model.n, model.n))
        for a, b in cond["dimers"]:
            sgn = np.ones(model.n)
            sgn[[a, b]] = -1.0
            C = C * ((1.0 - cond["p"]) + cond["p"] * np.outer(sgn, sgn))
    else:
        q = 1.0 - 2.0 * site_flip_probabilities(model, cond)
        C = np.outer(q, q)
        np.fill_diagonal(C, 1.0)
    return np.repeat(C[None], model.L, axis=0)


def layer_superoperators(model, C):
    """Row-major superoperator of hopping followed by the channel, one per layer."""
    return [(np.kron(model.W[l], model.W[l].conj()) * C[l].reshape(-1)[:, None]).T.copy()
            for l in range(model.L)]


def forward(theta, model, C):
    """theta[..., L, n] -> f[..., K, M], exact populations on the readout sites."""
    n, K = model.n, model.K
    lead = theta.shape[:-2]
    th = theta.reshape(-1, model.L, n)
    S = layer_superoperators(model, C)
    X = np.broadcast_to(model.rho0.reshape(1, K, n * n), (th.shape[0], K, n * n)).astype(complex)
    for l in range(model.L):
        ph = np.exp(1j * (th[:, l, :, None] - th[:, l, None, :])).reshape(-1, 1, n * n)
        X = ((X * ph).reshape(-1, n * n) @ S[l]).reshape(-1, K, n * n)
    f = np.real(X[:, :, [m * (n + 1) for m in model.readout]])
    return f.reshape(lead + (K, model.M))


def jacobian(theta, model, C):
    """Exact parameter-shift Jacobian, shape (K*M, P)."""
    P = model.P
    th = (theta.reshape(-1)[None, :] + model.shifts[1:]).reshape(2 * P, model.L, model.n)
    f = forward(th, model, C)
    return (0.5 * (f[:P] - f[P:])).reshape(P, -1).T


def curvature(theta, model, C):
    """Gauss-Newton curvature of L = sum (f - y)^2 / (2 K M) at a zero-residual point."""
    J = jacobian(theta, model, C)
    H = J.T @ J / J.shape[0]
    kappa, V = np.linalg.eigh(H)
    return kappa[::-1].copy(), V[:, ::-1].copy(), H


def relaxation_times(kappa, eta, floor_rel=1e-9):
    """tau_i = -1 / ln(1 - eta kappa_i) for the modes above the numerical floor."""
    k = kappa[(kappa > floor_rel * kappa[0]) & (eta * kappa < 1.0)]
    return -1.0 / np.log(1.0 - eta * k)


def sample_outputs(f, shots, rng):
    """One multinomial draw of `shots` shots per circuit evaluation, by conditional binomials."""
    out = np.empty_like(f)
    left = np.full(f.shape[:-1], shots, dtype=np.int64)
    mass = np.ones(f.shape[:-1])
    for j in range(f.shape[-1]):
        pj = np.clip(f[..., j] / np.maximum(mass, 1e-300), 0.0, 1.0)
        draw = rng.binomial(left, pj)
        out[..., j] = draw / shots
        left = left - draw
        mass = np.clip(mass - f[..., j], 0.0, 1.0)
    return out


def shifted_outputs(theta, model, S):
    """theta[R, P] -> exact outputs at theta and at all 2P shifted points, shape (R, 2P+1, K, M).

    One forward pass stores the state after each phase layer and one backward pass stores
    the readout pulled back to the same cut. A shift of one phase by +-pi/2 multiplies a
    single row and column of the state by -+i and +-i, so every shifted output follows
    from the base output and one row sum."""
    n, L, K, M = model.n, model.L, model.K, model.M
    R = theta.shape[0]
    th = theta.reshape(R, L, n)
    ph = np.exp(1j * (th[:, :, :, None] - th[:, :, None, :])).reshape(R, L, 1, n * n)
    X = np.broadcast_to(model.rho0.reshape(1, K, n * n), (R, K, n * n)).astype(complex)
    Xt = np.empty((R, L, K, n * n), dtype=complex)
    for l in range(L):
        Xt[:, l] = X * ph[:, l]
        X = (Xt[:, l].reshape(-1, n * n) @ S[l]).reshape(R, K, n * n)
    O = np.zeros((R, M, n * n), dtype=complex)
    for j, m in enumerate(model.readout):
        O[:, j, m * (n + 1)] = 1.0
    Ot = np.empty((R, L, M, n * n), dtype=complex)
    for l in range(L - 1, -1, -1):
        Ot[:, l] = (O.reshape(-1, n * n) @ S[l].T).reshape(R, M, n * n)
        O = Ot[:, l] * ph[:, l]
    G = (Xt[:, :, :, None, :] * Ot[:, :, None, :, :]).reshape(R, L, K, M, n, n)
    f0 = np.real(G[:, 0].sum(axis=(-1, -2)))
    row = G.sum(-1) - np.einsum("rlkmaa->rlkma", G)
    row = np.moveaxis(row, -1, 2).reshape(R, L * n, K, M)
    out = np.empty((R, 2 * L * n + 1, K, M))
    out[:, 0] = f0
    out[:, 1:L * n + 1] = f0[:, None] + 2.0 * np.real((1j - 1.0) * row)
    out[:, L * n + 1:] = f0[:, None] + 2.0 * np.real((-1j - 1.0) * row)
    return out


def gradient_estimate(theta, y, model, S, shots, rng):
    """theta[R, P] -> unbiased finite-shot loss gradient [R, P]."""
    P = model.P
    fh = sample_outputs(shifted_outputs(theta, model, S), shots, rng)
    res = fh[:, 0] - y
    d = 0.5 * (fh[:, 1:P + 1] - fh[:, P + 1:])
    return np.einsum("rkm,rpkm->rp", res, d) / y.size


def run_sgd(model, C, eta, T, R, burn, shots, seed, start=None, loss_points=0, y=None):
    """Finite-shot SGD. Returns the recorded parameters (T, R, P) and, if asked, the exact
    loss of every replicate at `loss_points` steps spread over the record.

    The run starts at the teacher unless `start` is given, and `burn` steps are discarded.
    The targets are those of the teacher under the same channel unless `y` is given."""
    rng = np.random.default_rng(seed)
    y = forward(model.theta_star, model, C) if y is None else y
    S = layer_superoperators(model, C)
    theta = np.tile(model.theta_star.reshape(-1) if start is None else start, (R, 1))
    traj = np.empty((T, R, model.P))
    marks = set(np.unique(np.round(np.geomspace(1, T, loss_points)).astype(int) - 1)) if loss_points else set()
    losses = []
    for t in range(-burn, T):
        if t in marks:
            losses.append((t, exact_loss(theta, y, model, C)))
        theta -= eta * gradient_estimate(theta, y, model, S, shots, rng)
        if t >= 0:
            traj[t] = theta
    return traj, losses


def exact_loss(theta, y, model, C):
    """theta[R, P] -> exact loss of each replicate."""
    f = forward(theta.reshape(-1, model.L, model.n), model, C)
    return 0.5 * ((f - y) ** 2).mean(axis=(1, 2))


def exact_gradient(theta, y, model, C):
    th = theta.reshape(model.L, model.n)
    return jacobian(th, model, C).T @ (forward(th, model, C) - y).reshape(-1) / y.size


def exact_hessian(theta, y, model, C, h):
    """Full Hessian of the exact loss by central differences of the exact gradient.

    Away from a zero-residual point the Hessian differs from the Gauss-Newton curvature."""
    P = model.P
    H = np.empty((P, P))
    for i in range(P):
        d = np.zeros(P)
        d[i] = h
        H[:, i] = (exact_gradient(theta + d, y, model, C) - exact_gradient(theta - d, y, model, C)) / (2 * h)
    H = 0.5 * (H + H.T)
    kappa, V = np.linalg.eigh(H)
    return kappa[::-1].copy(), V[:, ::-1].copy(), H


def phase_difference_space(model):
    """Distinct phase-difference vectors of all path pairs, their exact rank and a float basis."""
    n, L = model.n, model.L
    partner = [{} for _ in range(L)]
    for l in range(L):
        for a, b, _ in model.gates[l]:
            partner[l][a], partner[l][b] = b, a
    vecs = set()
    for k in range(model.K):
        paths = [[k]]
        for l in range(L):
            paths = [p + [q] for p in paths for q in ([p[-1], partner[l][p[-1]]] if p[-1] in partner[l] else [p[-1]])]
        for m in model.readout:
            ending = [p for p in paths if p[L] == m]
            for p, q in itertools.combinations(ending, 2):
                v = np.zeros(L * n, int)
                for l in range(L):
                    v[l * n + p[l]] += 1
                    v[l * n + q[l]] -= 1
                if v.any():
                    vecs.add(tuple(v))
    basis = []                                   # reduced row echelon form in exact arithmetic
    for row in sorted(vecs):
        r = [Fraction(int(x)) for x in row]
        for piv, b in basis:
            if r[piv] != 0:
                f = r[piv]
                r = [x - f * y for x, y in zip(r, b)]
        nz = [i for i, x in enumerate(r) if x != 0]
        if nz:
            piv = nz[0]
            r = [x / r[piv] for x in r]
            basis = [(p, [x - b[piv] * y for x, y in zip(b, r)]) for p, b in basis] + [(piv, r)]
    W = np.array([[float(x) for x in b] for _, b in basis])
    return len(vecs), len(basis), np.linalg.svd(W, full_matrices=False)[2].T


def identifiable_basis(model, seed=0, draws=6, rank_tol=1e-9):
    """Orthonormal basis Q of the row space of the Jacobian, from Jacobians at random
    points under four channels. Returns Q and the singular values."""
    rng = np.random.default_rng(seed)
    Js = []
    for _ in range(draws):
        th = rng.uniform(-np.pi, np.pi, (model.L, model.n))
        for cond in (NOISELESS, local_dephasing(0.03), PAIR_ALIGNED, PAIR_SHIFTED):
            Js.append(jacobian(th, model, coherence_factors(model, cond)))
    _, s, Vt = np.linalg.svd(np.vstack(Js), full_matrices=False)
    rank = int((s > rank_tol * s[0]).sum())
    return Vt[:rank].T.copy(), s


def transition_matrix(H, Q, eta):
    """A = I - eta Q^T H Q, the local transition matrix in the identifiable subspace."""
    return np.eye(Q.shape[1]) - eta * (Q.T @ H @ Q)
