import unittest

import numpy as np
import pandas as pd
from scipy.stats import norm

from orbit.gui.mixture_phenotyping import MixtureFitWorker
from orbit.models.mixture import fit_marker_mixture, sample_mixture_labels


def intensities(log_values):
    return np.expm1(np.asarray(log_values) * np.log(2))


class MarkerMixtureTests(unittest.TestCase):
    def test_sample_limit_is_reproducible_per_class_without_replacement(self):
        negative_pool = np.arange(20) < 12
        positive_pool = np.arange(20) >= 17
        negative, positive = sample_mixture_labels(negative_pool, positive_pool, 5)
        np.testing.assert_array_equal(positive, positive_pool)
        self.assertEqual(negative.sum(), 5)
        self.assertFalse(np.any(negative & ~negative_pool))

        repeated = sample_mixture_labels(negative_pool, positive_pool, 5)
        np.testing.assert_array_equal(repeated, [negative, positive])
        smaller = sample_mixture_labels(negative_pool, positive_pool, 2)
        self.assertFalse(np.any(smaller[0] & ~negative))
        self.assertFalse(np.any(smaller[1] & ~positive))
        self.assertEqual([mask.sum() for mask in smaller], [2, 2])
        all_cells = sample_mixture_labels(negative_pool, positive_pool, 20)
        np.testing.assert_array_equal(all_cells, [negative_pool, positive_pool])

    def test_confidence_selects_both_classes_and_keeps_missing_cells_unlabeled(self):
        rng = np.random.default_rng(82)
        background = rng.normal(2, 0.4, 900)
        signal = rng.normal(4, 0.4, 100)
        values = np.r_[background, signal, 3.18, np.nan]
        fit = fit_marker_mixture(intensities(values))

        self.assertFalse(fit.reason)
        self.assertEqual(fit.values.size, len(values) - 1)
        negative, positive = fit.label_masks(0.95)
        self.assertGreater(negative[:900].sum(), 850)
        self.assertGreater(positive[900:1000].sum(), 80)
        self.assertFalse(np.any(negative & positive))
        self.assertFalse(negative[-2:].any())
        self.assertFalse(positive[-2:].any())
        low, high = fit.label_cutoffs(0.95)
        np.testing.assert_array_equal(negative[:-1], fit.values <= low)
        np.testing.assert_array_equal(positive[:-1], fit.values >= high)
        tighter_negative, tighter_positive = fit.label_masks(0.99)
        self.assertLess(tighter_negative.sum(), negative.sum())
        self.assertLess(tighter_positive.sum(), positive.sum())

    def test_unimodal_distribution_does_not_force_labels(self):
        quantiles = (np.arange(1000) + 0.5) / 1000
        fit = fit_marker_mixture(intensities(4 + norm.ppf(quantiles)))
        self.assertTrue(fit.reason)
        self.assertEqual(fit.values.size, len(quantiles))
        self.assertFalse(np.any(fit.label_masks(0.51)))

    def test_worker_pools_images_and_respects_segmented_compartments(self):
        class Image:
            def __init__(self, marker):
                self.marker = marker

            def get_channel_names(self):
                return ("CD8",)

            def get_channel(self, index):
                return self.marker

        mask = np.repeat(np.arange(1, 41).reshape(1, 40), 2, axis=0)
        nuclei = mask.copy()
        nuclei[1, :] = 0
        nuclei[0, 0] = 0
        table = pd.DataFrame({"Cell ID": np.arange(1, 41)})
        centroids = {"x": np.arange(40), "y": np.ones(40)}
        states = []
        for offset in (0, 1):
            nuclear = np.repeat([1 + offset, 100 + offset], 20)
            membrane = np.repeat([80 + offset, 7 + offset], 20)
            states.append({
                "img": Image(np.vstack([nuclear, membrane])),
                "cell_data": table,
                "segmentation_masks": mask,
                "nuclear_masks": nuclei,
                "centroid_cache": centroids,
            })

        for compartment in ("nucleus", "cytoplasm_membrane", "all"):
            with self.subTest(compartment=compartment):
                worker = MixtureFitWorker(states, "CD8", compartment, 0)
                results, errors = [], []
                worker.signals.finished.connect(results.append)
                worker.signals.error.connect(errors.append)
                worker.run()
                self.assertEqual(errors, [])
                result, = results
                self.assertEqual(result["images"][1]["slice"], slice(40, 80))
                fit = result["fit"]
                if compartment == "nucleus":
                    self.assertTrue(np.isnan(fit.positive_probability[[0, 40]]).all())
                    self.assertEqual(fit.values.size, 78)
                    self.assertTrue(fit.label_masks(0.95)[1][20:40].all())
                elif compartment == "cytoplasm_membrane":
                    self.assertEqual(fit.values.size, 80)
                    self.assertTrue(fit.label_masks(0.95)[1][1:20].all())
                else:
                    np.testing.assert_allclose(fit.values[[1, 20]], np.log2([41.5, 54.5]))


if __name__ == "__main__":
    unittest.main()
