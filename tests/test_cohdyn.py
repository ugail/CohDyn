"""Structural checks of the CohDyn package. They run in well under a minute
and do not need the archived results, except for the last test, which is
skipped when Results/ is absent."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import lfilter

sys.path.insert(0, str(Path(__file__).parent.parent))
import cohdyn as cd  # noqa: E402


@pytest.fixture(scope="module")
def model():
    return cd.paper_instance("A")


def test_parameter_shift_matches_central_difference(model):
    C = cd.coherence_factors(model, cd.local_dephasing(0.02))
    th = np.random.default_rng(0).uniform(-np.pi, np.pi, (model.L, model.n))
    J = cd.jacobian(th, model, C)
    h, fd = 1e-6, np.empty_like(J)
    for i in range(model.P):
        d = np.zeros(model.P)
        d[i] = h
        fp = cd.forward((th.reshape(-1) + d).reshape(model.L, model.n), model, C)
        fm = cd.forward((th.reshape(-1) - d).reshape(model.L, model.n), model, C)
        fd[:, i] = ((fp - fm) / (2 * h)).reshape(-1)
    assert np.abs(J - fd).max() < 1e-8


def test_outputs_are_probabilities_that_sum_to_one_over_inputs(model):
    C = cd.coherence_factors(model, cd.PAIR_SHIFTED)
    f = cd.forward(model.theta_star, model, C)
    assert f.min() >= -1e-12 and np.allclose(f.sum(0), 1.0)


def test_collective_flip_is_the_identity_on_the_sector(model):
    f0 = cd.forward(model.theta_star, model, cd.coherence_factors(model, cd.NOISELESS))
    f1 = cd.forward(model.theta_star, model, cd.coherence_factors(model, cd.collective_flip(0.04)))
    assert np.abs(f0 - f1).max() < 1e-12


def test_pair_channels_share_every_sorted_coherence_factor(model):
    a = cd.coherence_factors(model, cd.PAIR_ALIGNED)[0]
    s = cd.coherence_factors(model, cd.PAIR_SHIFTED)[0]
    assert np.allclose(np.sort(a.ravel()), np.sort(s.ravel()))
    assert a[0, 1] == 1.0 and abs(s[0, 1] - (1 - 2 * 0.08) ** 2) < 1e-15


def test_pair_channels_have_different_curvature_spectra(model):
    ka = cd.curvature(model.theta_star, model, cd.coherence_factors(model, cd.PAIR_ALIGNED))[0]
    ks = cd.curvature(model.theta_star, model, cd.coherence_factors(model, cd.PAIR_SHIFTED))[0]
    assert ka[0] / ks[0] > 3.0


def test_teacher_is_a_zero_gradient_minimum(model):
    C = cd.coherence_factors(model, cd.local_dephasing(0.02))
    y = cd.forward(model.theta_star, model, C)
    g = cd.exact_gradient(model.theta_star.reshape(-1), y, model, C)
    kappa = cd.curvature(model.theta_star, model, C)[0]
    assert np.abs(g).max() < 1e-14 and kappa.min() > -1e-14


def test_full_hessian_equals_gauss_newton_at_the_teacher(model):
    C = cd.coherence_factors(model, cd.PAIR_ALIGNED)
    y = cd.forward(model.theta_star, model, C)
    k_full = cd.exact_hessian(model.theta_star.reshape(-1), y, model, C, 1e-4)[0]
    k_gn = cd.curvature(model.theta_star, model, C)[0]
    assert np.abs(k_full[:8] - k_gn[:8]).max() < 1e-7


def test_identifiable_subspace_has_exact_rank_eight(model):
    nvec, rank, QW = cd.phase_difference_space(model)
    Q, s = cd.identifiable_basis(model)
    assert (nvec, rank, Q.shape[1]) == (112, 8, 8)
    assert np.linalg.svd(QW.T @ Q, compute_uv=False).min() > 1 - 1e-9
    assert s[8] / s[7] < 1e-9


def test_one_pass_shifted_outputs_match_brute_force(model):
    C = cd.coherence_factors(model, cd.local_dephasing(0.04))
    S = cd.layer_superoperators(model, C)
    th = np.random.default_rng(1).uniform(-np.pi, np.pi, (2, model.P))
    fast = cd.shifted_outputs(th, model, S)
    slow = cd.forward((th[:, None, :] + model.shifts[None]).reshape(2, -1, model.L, model.n), model, C)
    assert np.abs(fast - slow).max() < 1e-12


def test_gradient_estimator_is_unbiased(model):
    C = cd.coherence_factors(model, cd.local_dephasing(0.02))
    S = cd.layer_superoperators(model, C)
    y = cd.forward(model.theta_star, model, C)
    th = model.theta_star.reshape(-1) + 0.05 * np.random.default_rng(2).standard_normal(model.P)
    g = cd.exact_gradient(th, y, model, C)
    est = cd.gradient_estimate(np.tile(th, (4000, 1)), y, model, S, 256, np.random.default_rng(3))
    z = (est.mean(0) - g) / (est.std(0, ddof=1) / np.sqrt(len(est)))
    assert np.abs(z).max() < 4.5


def test_estimators_recover_a_known_relaxation_time():
    rng, tau = np.random.default_rng(4), 40.0
    x = lfilter([1.0], [1.0, -np.exp(-1 / tau)], rng.standard_normal((2 ** 17, 4)), axis=0)[2000:]
    assert abs(cd.acf_tau(x).mean() / tau - 1) < 0.05
    scales = cd.dfa_scales(len(x))
    sx = cd.crossover_scale(scales, cd.dfa_f2(x, scales).mean(1))
    assert abs(sx / (cd.DFA_CONSTANT * tau) - 1) < 0.15


def test_transition_matrix_estimate_recovers_two_relaxation_times():
    rng = np.random.default_rng(5)
    lam = np.array([0.80, 0.97])
    u = np.zeros((2 ** 16, 2, 2))
    e = rng.standard_normal(u.shape)
    for t in range(1, len(u)):
        u[t] = lam * u[t - 1] + e[t]
    mix = np.array([[1.0, 0.6], [-0.4, 1.0]])
    tau, _ = cd.transition_tau(u @ mix.T)
    assert np.allclose(tau.mean(0), -1 / np.log(lam), rtol=0.08)


def test_package_reproduces_the_archived_predictions(model):
    pd = pytest.importorskip("pandas")
    path = Path(__file__).parent.parent / "Results" / "paper" / "phaseB_predictions.csv"
    if not path.exists():
        pytest.skip("Results/ not extracted")
    p = pd.read_csv(path)
    for name, cond in (("noiseless", cd.NOISELESS), ("dephasing_p020", cd.local_dephasing(0.02)),
                       ("pair_aligned_p080", cd.PAIR_ALIGNED), ("pair_shifted_p080", cd.PAIR_SHIFTED)):
        q = p[(p.instance == "A") & (p.condition == name)]
        kappa = cd.curvature(model.theta_star, model, cd.coherence_factors(model, cond))[0]
        assert np.abs(kappa[:len(q)] - q.kappa.values).max() < 1e-12
        assert np.allclose(cd.relaxation_times(kappa, q.eta.iloc[0])[:len(q)], q.tau_pred.values, rtol=1e-9)
