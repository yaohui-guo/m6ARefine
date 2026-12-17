"""Detector features derived from site-level read counts."""

import numpy as np
from scipy.stats import beta


def detector_dynamic_features(
    coverage: np.ndarray, modified: np.ndarray,
) -> dict[str, np.ndarray]:
    coverage = coverage.astype(float, copy=False)
    modified = modified.astype(float, copy=False)
    ratio = modified / coverage
    unmodified = coverage - modified
    z95 = 1.959963984540054
    z2 = z95**2
    denominator = 1.0 + z2 / coverage
    centre = ratio + z2 / (2.0 * coverage)
    adjustment = z95 * np.sqrt(
        ratio * (1.0 - ratio) / coverage + z2 / (4.0 * coverage**2)
    )
    alpha = modified + 0.5
    beta_shape = unmodified + 0.5
    beta_sum = alpha + beta_shape
    null_se = np.sqrt(0.1 * 0.9 / coverage)
    return {
        "ratio": ratio,
        "wilson_lcb95": (centre - adjustment) / denominator,
        "beta_lcb95": beta.ppf(0.05, alpha, beta_shape),
        "beta_posterior_mean": alpha / beta_sum,
        "beta_posterior_variance": (
            alpha * beta_shape / (beta_sum**2 * (beta_sum + 1.0))
        ),
        "ratio_standard_error": np.sqrt(
            np.clip(ratio * (1.0 - ratio) / coverage, 0.0, None)
        ),
        "ratio_margin_z": (ratio - 0.1) / null_se,
    }
