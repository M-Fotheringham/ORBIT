"""Fit a marker-intensity mixture and identify confident training examples."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit
from sklearn.mixture import GaussianMixture


DEFAULT_MIXTURE_CONFIDENCE = 95
DEFAULT_MIXTURE_CELLS_PER_CLASS = 35
MIXTURE_SAMPLE_SEED = 42


@dataclass(frozen=True)
class MarkerMixture:
    values: np.ndarray
    positive_probability: np.ndarray
    means: np.ndarray | None = None
    weights: np.ndarray | None = None
    variance: float | None = None
    reason: str = ""

    def component_densities(self, values):
        offsets = np.asarray(values)[:, None] - self.means
        normalizer = np.sqrt(2 * np.pi * self.variance)
        return self.weights * np.exp(-0.5 * offsets**2 / self.variance) / normalizer

    def label_cutoffs(self, confidence):
        """Return the highest negative and lowest positive log intensities."""
        center, scale = self._posterior_parameters()
        margin = scale * logit(confidence)
        return center - margin, center + margin

    def _posterior_parameters(self):
        # A shared variance makes the posterior increase with intensity. The
        # higher component cannot pick up cells in the far-left tail.
        scale = self.variance / (self.means[1] - self.means[0])
        center = self.means.mean() + scale * np.log(self.weights[0] / self.weights[1])
        return center, scale

    def label_masks(self, confidence):
        positive = self.positive_probability
        return positive <= 1 - confidence, positive >= confidence


def sample_mixture_labels(negative_pool, positive_pool, cells_per_class):
    """Sample up to the limit from each pool, without replacement."""
    rng = np.random.default_rng(MIXTURE_SAMPLE_SEED)
    selections = []
    for pool in (negative_pool, positive_pool):
        # A fixed order keeps the smaller selection when the limit increases.
        rows = rng.permutation(np.flatnonzero(pool))[:cells_per_class]
        selected = np.zeros_like(pool, dtype=bool)
        selected[rows] = True
        selections.append(selected)
    return tuple(selections)


def fit_marker_mixture(mean_intensities):
    """Fit the pooled cells, keeping posterior indices aligned to the input."""
    intensities = np.asarray(mean_intensities, dtype=float)
    valid = np.isfinite(intensities)
    # Preserve the order of signed values in background-subtracted images.
    values = np.sign(intensities[valid]) * np.log1p(np.abs(intensities[valid])) / np.log(2)
    probabilities = np.full(intensities.shape, np.nan, dtype=float)
    if len(values) < 4 or np.ptp(values) == 0:
        return MarkerMixture(
            values, probabilities, reason="Too little intensity variation to fit two groups."
        )

    samples = values.reshape(-1, 1)
    single = GaussianMixture(n_components=1, random_state=42).fit(samples)
    mixture = GaussianMixture(
        n_components=2, covariance_type="tied", n_init=3, random_state=42
    ).fit(samples)
    if not mixture.converged_ or single.bic(samples) <= mixture.bic(samples):
        return MarkerMixture(
            values, probabilities, reason="The distribution does not support two groups."
        )

    order = np.argsort(mixture.means_[:, 0])
    means = mixture.means_[order, 0]
    variance = float(mixture.covariances_[0, 0])
    reason = ""
    if means[1] - means[0] < 2 * np.sqrt(variance):
        reason = "The fitted groups overlap too much to seed training labels."
    result = MarkerMixture(values, probabilities, means, mixture.weights_[order], variance, reason)
    if not reason:
        center, scale = result._posterior_parameters()
        probabilities[valid] = expit((values - center) / scale)
    return result
