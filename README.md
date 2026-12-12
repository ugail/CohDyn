# CohDyn: Relaxation Spectra of Finite-Shot Training Reveal Hardware Noise in Quantum Neural Networks

*Ugail H, Howard N (2026) Relaxation spectra of finite-shot training reveal hardware noise in quantum neural networks. Under Review.*

A quantum neural network trained with a finite number of shots never comes to rest. Near a minimum of the loss its parameters keep fluctuating, and each direction of parameter space relaxes at a rate set by the local curvature. **CohDyn is an open-source toolkit that predicts this relaxation spectrum from a description of the noise channel and the circuit, and then reads it back from the training log.** The training log is the record of parameter values that every training run already produces. The toolkit computes the curvature of the noisy loss exactly, turns it into predicted relaxation times, simulates finite-shot gradient descent, and measures the relaxation times with three estimators, one of which needs no knowledge of the noise at all.

![The circuit and the two pair channels](figures/fig1_circuit.png)

## What does this show?

The headline findings, established in exact simulation of a six-qubit, six-layer number-conserving circuit in its single-excitation sector under dephasing channels, with every prediction sealed behind a hash before the corresponding training runs, are:

1. **The relaxation spectrum of the training log follows the prediction.** Across 88 combinations of mode and noise channel in two independent circuit instances, with predicted relaxation times from 6 to 1326 training steps, the relaxation times measured from the autocorrelation deviate from the predictions by 0.7% in the median. The crossover scales of detrended fluctuation analysis fall on the predicted line with a fitted slope of 0.998 (95% interval 0.988 to 1.005).

2. **Noise changes the curvature, and the change must be computed exactly.** Under local dephasing the curvatures of the stiff modes fall to between 83% and 93% of their noiseless values at p = 0.005 and to between 22% and 48% at p = 0.04, which lengthens relaxation times by factors of up to 11.7. A first-order approximation holds only at the weakest strength. Contraction is not a general rule. In a survey of 3000 random teachers, 66 had one of the two softest modes stiffened by the noise.

3. **Two channels that every label-blind summary cannot tell apart leave different signatures.** The aligned and the shifted pair channels are related by a relabelling of the qubits and share every sorted coherence factor. For the stiffest mode, the shifted channel is predicted to be slower by a factor of 3.2 in the first instance and 5.5 in the second, and the measured factors are 3.2 and 5.6.

4. **The rule holds away from the teacher and for a fixed task.** Training from random starting points settles at three distinct minima with non-zero loss, and the spectrum there follows the same rule once the full Hessian is used (median deviation 1.0%). With targets held fixed across channels, so that each channel has its own minimum, the median deviation over 64 modes at eight minima is 0.6%.

5. **The spectrum can be recovered with no knowledge of the channel.** The outputs depend on the 36 phases through exactly eight combinations, found by enumerating 112 path phase differences in exact arithmetic. In that fixed basis, the transition matrix estimated from lag covariances of the log gives relaxation times within 1.0% of the predictions in the median.

6. **Short unlabelled records can be assigned to the correct channel.** A rule that scores two candidate transition matrices on a held-out half of a segment assigned every one of the 7936 segments of 4096 steps or more correctly, and at least 97% of segments of 1024 steps. At 256 steps it fails for the shifted channel under common targets (52%), and the test is a choice between two given candidates, not a reconstruction of an unknown channel.

7. **Built-in controls behave as expected.** A collective phase flip, which acts trivially on the sector, leaves outputs and curvatures unchanged. The 13 parameters that cannot influence any output drift as pure random walks, with fluctuation slopes between 1.487 and 1.514. Halving and doubling the learning rate changes the relaxation times by factors of 1.98 and 0.49, and changing the shot count changes the amplitude of the fluctuations but not their time scale.

All results are from simulation, with sector-preserving dephasing noise only. Nothing here was run on quantum hardware.

## Contents

- **`CohDyn_paper_notebook.ipynb`** is the full reproduction notebook. It contains the sector simulator, the finite-shot sampler, the estimators, twelve self-tests, the two stages of the study, the supporting checks and the code for Figures 1 to 9. It runs in two modes, a smoke mode that exercises every step at reduced size in about ten minutes and a paper mode that reproduces the full study. Every training run is cached as its own unit and bound to a fingerprint of the configuration, so an interrupted run resumes where it stopped. All random seeds are fixed in the configuration.

- **`cohdyn/`** is the Python package. It contains the circuit model, the dephasing channels, the exact outputs, curvature and Hessian, the finite-shot training rule and the identifiable parameter subspace (`core.py`), and the estimators and the assignment rule (`estimators.py`). The functions are those of the notebook, with the circuit settings passed as arguments, and a test confirms that the package reproduces the archived predictions.

- **`scripts/quick_relaxation.py`** is a minimal worked example. It predicts the relaxation spectra of the two pair channels from their descriptions, trains under each with a finite number of shots, reads the spectra back from the training log and assigns segments to the correct channel.

- **`tests/`** is a pytest suite verifying the parameter-shift derivatives, the normalisation of the outputs, the trivial action of the collective flip, the permutation equivalence of the pair channels, the teacher as a zero-gradient minimum, the full Hessian against its Gauss-Newton part, the exact rank of the identifiable subspace, the one-pass evaluation of shifted outputs, the unbiasedness of the gradient estimator and the recovery of known relaxation times by the estimators.

- **`Results.zip`** is the archived paper run. Unzipped, `Results/paper/` holds every table as CSV, the nine figures, the two sealed prediction hashes (`stage1_predictions.sha256`, `stage2_predictions.sha256`) and `manifest.json`, which records the configuration, the environment, the time of every unit and a SHA-256 hash of every table and figure. The outcome of every criterion fixed in advance is in `stage1_verdicts.csv` and `stage2_verdicts.csv`. The raw trajectories are not stored. The notebook regenerates them exactly from the recorded seeds.

- **`figures/`** holds Figures 1 to 9 of the paper as produced by the archived run.

- **`requirements.txt`** lists the dependencies (NumPy, SciPy, pandas, matplotlib).

## Quick start

```
git clone https://github.com/ugail/CohDyn.git
cd CohDyn
pip install -r requirements.txt
python scripts/quick_relaxation.py
```

The script prints the predicted relaxation times of the four stiffest modes under each pair channel, the times measured from a short finite-shot training run by two estimators, and the fraction of segments assigned to the correct channel. It takes a couple of minutes on a laptop.

To inspect the archived results:

```
unzip Results.zip
```

## Reproducing the full pipeline

Re-running the full pipeline requires Python 3.10 or later. No GPU is needed. The simulation is pure NumPy and runs on a standard CPU.

```
jupyter notebook CohDyn_paper_notebook.ipynb
```

Set the environment variable `PIPELINE_MODE` to `smoke` (the default) or `paper`, and `PIPELINE_RESULTS_DIR` to the output folder (default `results`). Tables and figures are written to a subfolder named after the mode. On Google Colab, the commented first cell shows how to keep the output folder on Drive so that an interrupted session resumes. A paper-mode run reproduces the archived `Results/paper/` from an empty output folder, including the manifest. The archived run took 7.9 hours on a cloud CPU, almost all of it in the finite-shot training runs.

The study has two stages. Each stage writes its predictions to disk and seals them behind a SHA-256 hash before any of its training runs, and the runs refuse to start if the sealed tables have changed.

| Stage | Content | Criteria |
|---|---|---|
| 1 | Estimator calibration, predicted spectra for nine channels and two instances, stationary runs, inactive parameters, the two pair channels, random starts | P1 to P9 |
| 2 | Common-target minima, channel-independent transition matrix, assignment of unlabelled records, learning-rate and shot-count sweeps | P10 to P14 |

Supporting checks that carry no criterion fixed in advance are the exact enumeration of the identifiable subspace, the curvature survey over random teachers, an exact-gradient check of the random-start minima and a calibration of the interval estimates on synthetic signals.

## Tests

```
pip install pytest
pytest tests
```

The tests run in a few seconds. One of them compares the package against the archived predictions and is skipped unless `Results.zip` has been unzipped.

## What CohDyn reports

For a chosen circuit instance, readout and dephasing channel, the package provides:

- **`Model` / `paper_instance`**, the number-conserving brickwork circuit in its single-excitation sector, with the two instances of the paper.
- **`coherence_factors`**, the elementwise action of a channel on the coherences, for local, graded, collective and pair dephasing (`local_dephasing`, `graded_dephasing`, `collective_flip`, `PAIR_ALIGNED`, `PAIR_SHIFTED`).
- **`forward` / `jacobian` / `curvature` / `exact_hessian`**, the exact outputs, their parameter-shift derivatives, the Gauss-Newton curvature at a zero-residual minimum and the full Hessian elsewhere.
- **`relaxation_times`**, the predicted relaxation spectrum for a given learning rate.
- **`gradient_estimate` / `run_sgd`**, the unbiased finite-shot gradient estimator and plain gradient descent, returning the training log.
- **`phase_difference_space` / `identifiable_basis` / `transition_matrix`**, the eight parameter combinations on which the outputs depend, by exact enumeration and by singular value decomposition, and the predicted transition matrix in that basis.
- **`acf_tau` / `dfa_f2` / `crossover_scale` / `transition_tau`**, the three estimators of relaxation time, from the autocorrelation, from detrended fluctuation analysis and from the channel-independent transition matrix.
- **`assignment_scores`**, the rule that assigns segments of an unlabelled record to one of two candidate channels.

## Who is this for?

- **Researchers in quantum machine learning** who want to know what the parameters of a variational circuit do after training has converged, and how hardware noise shapes it.
- **Researchers in noise characterisation and noise-aware circuit design** who want a worked, reproducible example in which a proposed noise model is tested against the behaviour of a trained circuit.
- **Reviewers** who want to inspect every table behind the paper, check the sealed predictions against the results, and re-run any part of the study from fixed seeds.

## Citation

If you use this toolkit or the precomputed result tables, please cite:

> Ugail H, Howard N (2026) Relaxation spectra of finite-shot training reveal hardware noise in quantum neural networks. Under Review.

## License

Released under the MIT License. See `LICENSE` for the full text.
