"""Minimal worked example: predict the relaxation spectrum of a noisy
circuit from its channel description, train with a finite number of shots,
and read the spectrum back from the training log.

Run from the repository root:  python scripts/quick_relaxation.py
Takes about two minutes on a laptop (six qubits, six layers, 40000 steps
under each of the two pair channels).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
import cohdyn as cd  # noqa: E402

model = cd.paper_instance("A")
eta, shots, T, R, burn = 3.0964, 4096, 40000, 4, 2000
Q, _ = cd.identifiable_basis(model)
print(f"{model.P} phases, of which the outputs depend on {Q.shape[1]} combinations")

# ---- predictions, from the channel description alone ----------------------
channels = {"aligned": cd.PAIR_ALIGNED, "shifted": cd.PAIR_SHIFTED}
pred, cand = {}, {}
for name, cond in channels.items():
    C = cd.coherence_factors(model, cond)
    kappa, V, H = cd.curvature(model.theta_star, model, C)
    pred[name] = (C, V, cd.relaxation_times(kappa, eta))
    cand[name] = cd.transition_matrix(H, Q, eta)
print("the two channels share every sorted coherence factor:",
      np.allclose(*[np.sort(pred[k][0][0].ravel()) for k in channels]))
print("predicted relaxation times of the four stiffest modes (steps)")
for name in channels:
    print(f"  {name:8s}", np.round(pred[name][2][:4], 1))

# ---- finite-shot training and measurement ---------------------------------
for k, name in enumerate(channels):
    C, V, tau = pred[name]
    traj, _ = cd.run_sgd(model, C, eta, T, R, burn, shots, seed=100 + k)
    dev = traj - model.theta_star.reshape(-1)
    acf = [np.nanmean(cd.acf_tau(dev @ V[:, i])) for i in range(4)]
    free = np.nanmean(cd.transition_tau(dev @ Q)[0], axis=0)[:4]
    scores = cd.assignment_scores(dev @ Q, [cand["aligned"], cand["shifted"]], [2048], 16)
    correct = ((scores.D < 0) == (name == "aligned")).mean()
    print(f"trained under the {name} channel")
    print("  measured, projected on the predicted modes ", np.round(acf, 1))
    print("  measured, channel-independent estimate     ", np.round(free, 1))
    print(f"  segments of 2048 steps assigned to the correct channel: {100 * correct:.0f}%"
          f" of {len(scores)}")
