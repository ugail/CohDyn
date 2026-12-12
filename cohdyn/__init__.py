"""CohDyn: relaxation spectra of finite-shot training in noisy quantum neural networks."""
from .core import (  # noqa: F401
    NOISELESS, PAIR_ALIGNED, PAIR_SHIFTED, INSTANCES, Model, paper_instance,
    local_dephasing, graded_dephasing, collective_flip, coherence_factors,
    layer_superoperators, forward, jacobian, curvature, relaxation_times,
    sample_outputs, shifted_outputs, gradient_estimate, run_sgd, exact_loss,
    exact_gradient, exact_hessian, phase_difference_space, identifiable_basis,
    transition_matrix,
)
from .estimators import (  # noqa: F401
    DFA_CONSTANT, dfa_scales, dfa_f2, local_slopes, crossover_scale, fit_slope,
    acf_tau, transition_tau, assignment_scores,
)

__version__ = "1.0.0"
