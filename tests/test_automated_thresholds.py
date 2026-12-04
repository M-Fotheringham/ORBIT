from __future__ import annotations

import unittest
from types import MethodType
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from orbit.gui.fov_viewer import (
    AutomatedPhenotypeWorker,
    AutomatedThresholdCalibrationWorker,
    OrbitFOVViewer,
)
from orbit.threshold import (
    intensity_threshold_from_range,
    intensity_at_percentile,
    intensity_threshold_from_slider,
    percentile_at_intensity,
    pooled_image_intensity_range,
)


class _Image:
    def __init__(self, channels):
        self.channels = channels
        self.get_channel = Mock(side_effect=lambda index: list(channels.values())[index])

    def get_channel_names(self):
        return list(self.channels)

    def get_shape(self):
        return (len(self.channels), *next(iter(self.channels.values())).shape)


class _LazyChannel:
    def __init__(self, shape):
        self.shape = shape
        self.sample_sizes = []

    def __array__(self, *args, **kwargs):
        raise AssertionError("The complete source image must not be materialized.")

    def __getitem__(self, selection):
        rows, columns = selection
        height = len(range(*rows.indices(self.shape[0])))
        width = len(range(*columns.indices(self.shape[1])))
        self.sample_sizes.append(height * width)
        return np.arange(height * width, dtype=float).reshape(height, width)


class _Viewer:
    _automated_threshold_key = OrbitFOVViewer._automated_threshold_key
    _request_automated_threshold_calibration = OrbitFOVViewer._request_automated_threshold_calibration
    _update_threshold_value = OrbitFOVViewer._update_threshold_value
    _sync_intensity_inputs = OrbitFOVViewer._sync_intensity_inputs
    on_automated_threshold_calibration_ready = OrbitFOVViewer.on_automated_threshold_calibration_ready
    on_automated_threshold_calibration_error = OrbitFOVViewer.on_automated_threshold_calibration_error

    def __init__(self, images):
        self.loaded_images = [{"img": image} for image in images]
        self.active_tool = "automated"
        self.is_loading = False
        self.current_fov = np.full((4, 4), 99_999.0)
        self.channel_dropdown = Mock()
        self.channel_dropdown.currentText.return_value = "CD8"
        self.threshold_intensity_slider = Mock()
        self.threshold_intensity_slider.value.return_value = 660
        self.threshold_intensity_slider.maximum.return_value = 1000
        self.exact_intensity_percentiles = {}
        self._threshold_sampled_fov = None
        self._threshold_fov_samples = None
        self.threshold_intensity_input = Mock()
        self.automated_intensity_input = Mock()
        self.threshold_intensity_input.hasFocus.return_value = False
        self.automated_intensity_input.hasFocus.return_value = False
        self.automated_intensity_slider = Mock()
        self.automated_preview = None
        self.threshold_intensity_label = Mock()
        self.automated_intensity_label = Mock()
        self.automated_status_label = Mock()
        self.threshold_intensity_value = None
        self.threshold_channel_name = None
        self.automated_threshold_calibrations = {}
        self.automated_threshold_errors = {}
        self.automated_threshold_calibration_worker = None
        self.thread_pool = Mock()
        self.status_label = Mock()
        self._invalidate_threshold_predictions = Mock()
        self.update_automated_controls = Mock()
        self.update_display = Mock()


class AutomatedThresholdTests(unittest.TestCase):
    def setUp(self):
        self.images = [
            _Image({"DAPI": np.zeros((10, 10)), "CD8": np.arange(100).reshape(10, 10)}),
            _Image({"CD8": np.arange(100, 200).reshape(10, 10)}),
        ]

    def test_small_project_matches_exact_pooled_pixel_percentiles(self):
        expected = np.percentile(np.arange(200), [1, 99])
        np.testing.assert_allclose(pooled_image_intensity_range(self.images, "CD8"), expected)
        self.assertAlmostEqual(
            intensity_threshold_from_range(tuple(expected), 660),
            expected[0] + 0.66 * (expected[1] - expected[0]),
        )

    def test_intensity_percentile_matches_calibration_and_handles_ties(self):
        samples = np.array([0, 10, 20, 40], dtype=np.uint16)
        for percentile in (0.0, 12.5, 66.67, 100.0):
            with self.subTest(percentile=percentile):
                intensity = intensity_at_percentile(samples, percentile)
                self.assertAlmostEqual(percentile_at_intensity(samples, intensity), percentile)
        self.assertEqual(percentile_at_intensity(samples, -1), 0)
        self.assertEqual(percentile_at_intensity(samples, 41), 100)
        self.assertEqual(percentile_at_intensity(np.array([0, 0, 0, 10, 20]), 0), 25)
        self.assertEqual(percentile_at_intensity(np.array([5]), 5), 50)

    def test_image_order_does_not_change_calibration(self):
        np.testing.assert_array_equal(
            pooled_image_intensity_range(self.images, "CD8"),
            pooled_image_intensity_range(self.images[::-1], "CD8"),
        )

    def test_large_lazy_images_are_sampled_before_materialization(self):
        channels = [_LazyChannel((10_000, 10_000)), _LazyChannel((5000, 5000))]
        images = [_Image({"CD8": channel}) for channel in channels]
        first = pooled_image_intensity_range(images, "CD8", max_samples=1000)
        second = pooled_image_intensity_range(images, "CD8", max_samples=1000)
        self.assertEqual(first, second)
        self.assertLessEqual(sum(channel.sample_sizes[0] for channel in channels), 1000)
        self.assertTrue(all(channel.sample_sizes[0] > 0 for channel in channels))
        self.assertGreater(channels[0].sample_sizes[0], channels[1].sample_sizes[0])

    def test_nonfinite_pixels_are_excluded_from_the_pooled_range(self):
        images = [
            _Image({"CD8": np.array([[np.nan, np.inf]])}),
            _Image({"CD8": np.array([[1.0, 5.0, 9.0, -np.inf]])}),
        ]
        np.testing.assert_allclose(
            pooled_image_intensity_range(images, "CD8"), np.percentile([1, 5, 9], [1, 99])
        )
        with self.assertRaisesRegex(ValueError, "no finite"):
            pooled_image_intensity_range(images[:1], "CD8")

    def test_narrow_images_respect_the_sample_budget(self):
        for shape in ((10_000, 1), (1, 10_000)):
            with self.subTest(shape=shape):
                channel = _LazyChannel(shape)
                pooled_image_intensity_range([_Image({"CD8": channel})], "CD8", 3)
                self.assertGreater(channel.sample_sizes[0], 0)
                self.assertLessEqual(channel.sample_sizes[0], 3)

    def test_missing_marker_empty_project_and_invalid_budget_fail(self):
        for images, channel, budget in (
            (self.images, "missing", 1000), ([], "CD8", 1000), (self.images, "CD8", 0)
        ):
            with self.subTest(channel=channel, budget=budget), self.assertRaises(ValueError):
                pooled_image_intensity_range(images, channel, budget)

    def test_background_calibration_and_fov_navigation_use_the_same_threshold(self):
        viewer = _Viewer(self.images)
        viewer._update_threshold_value(invalidate=False)
        self.assertIsNone(viewer.threshold_intensity_value)
        worker = viewer.thread_pool.start.call_args.args[0]
        self.assertIsInstance(worker, AutomatedThresholdCalibrationWorker)
        worker.run()
        expected = np.percentile(np.arange(200), 66)
        self.assertAlmostEqual(viewer.threshold_intensity_value, expected)
        for fov in (np.zeros((2, 2)), np.full((8, 8), 1e6)):
            viewer.current_fov = fov
            viewer._update_threshold_value(invalidate=False)
            self.assertAlmostEqual(viewer.threshold_intensity_value, expected)
        for image in self.images:
            image.get_channel.assert_called_once()
        self.assertIn("all loaded images", viewer.automated_intensity_label.setText.call_args.args[0])

    def test_adding_an_image_discards_the_previous_threshold_until_recalibrated(self):
        viewer = _Viewer(self.images[:1])
        viewer._update_threshold_value(invalidate=False)
        viewer.automated_threshold_calibration_worker.run()
        old_threshold = viewer.threshold_intensity_value
        viewer.loaded_images.append({"img": self.images[1]})
        viewer._update_threshold_value(invalidate=False)
        self.assertIsNone(viewer.threshold_intensity_value)
        viewer.automated_threshold_calibration_worker.run()
        self.assertGreater(viewer.threshold_intensity_value, old_threshold)

    def test_training_controls_wait_for_project_calibration(self):
        viewer = _Viewer(self.images)
        viewer.automated_edit_mode = True
        for state in viewer.loaded_images:
            state.update(cell_data=object(), segmentation_masks=object(), annotations={})
        for name in (
            "auto_phenotype_button", "automated_edit_button", "automated_intensity_slider",
            "automated_percent_slider", "automated_nucleus_checkbox", "automated_cytoplasm_checkbox",
            "automated_threshold_mask_button", "automated_positive_checkbox", "automated_negative_checkbox",
            "automated_phenotype_name", "automated_feature_selection_button", "automated_edit_probability_slider",
            "automated_probability_slider", "automated_default_feature_selection_button", "automated_buffer_slider",
            "rephenotype_button", "automated_modelled_checkbox", "automated_edit_modelled_checkbox",
            "automated_export_button", "automated_preview_button", "automated_edit_preview_button",
            "automated_review_checkbox", "automated_edit_review_checkbox",
        ):
            setattr(viewer, name, Mock())
        viewer.automated_nucleus_checkbox.isChecked.return_value = True
        viewer.automated_cytoplasm_checkbox.isChecked.return_value = True
        viewer.model_bundle = None
        viewer.update_automated_controls = MethodType(OrbitFOVViewer.update_automated_controls, viewer)
        viewer.update_automated_controls()
        viewer.auto_phenotype_button.setEnabled.assert_called_with(False)
        viewer.rephenotype_button.setEnabled.assert_called_with(False)
        viewer.automated_threshold_calibration_worker.run()
        viewer.auto_phenotype_button.setEnabled.assert_called_with(True)
        viewer.rephenotype_button.setEnabled.assert_called_with(True)

    def test_threshold_overlay_uses_the_calibrated_project_value(self):
        viewer = _Viewer(self.images)
        viewer.automated_edit_mode = True
        viewer.automated_threshold_mask_button = Mock()
        viewer.automated_threshold_mask_button.isChecked.return_value = True
        viewer.current_fov = np.array([[0.0, 75.0], [150.0, 200.0]])
        self.assertIsNone(OrbitFOVViewer.current_threshold_highlight(viewer))
        viewer.automated_threshold_calibration_worker.run()
        np.testing.assert_array_equal(
            OrbitFOVViewer.current_threshold_highlight(viewer),
            viewer.current_fov > viewer.threshold_intensity_value,
        )

    def test_stale_background_results_do_not_replace_current_project_calibration(self):
        viewer = _Viewer(self.images[:1])
        viewer._update_threshold_value(invalidate=False)
        worker = viewer.automated_threshold_calibration_worker
        old_key = worker.key
        viewer.loaded_images.append({"img": self.images[1]})
        worker.run()
        self.assertNotIn(old_key, viewer.automated_threshold_calibrations)
        self.assertIsNone(viewer.threshold_intensity_value)
        self.assertEqual(len(viewer.automated_threshold_calibration_worker.images), 2)

    def test_changing_marker_uses_its_own_project_range(self):
        image = _Image({"CD8": np.arange(100).reshape(10, 10), "DAPI": np.full((10, 10), 200)})
        viewer = _Viewer([image])
        viewer._update_threshold_value(invalidate=False)
        viewer.automated_threshold_calibration_worker.run()
        viewer.channel_dropdown.currentText.return_value = "DAPI"
        viewer._update_threshold_value(invalidate=False)
        self.assertIsNone(viewer.threshold_intensity_value)
        viewer.automated_threshold_calibration_worker.run()
        self.assertEqual(viewer.threshold_intensity_value, 200.0)

    def test_worker_errors_leave_no_fov_threshold_fallback(self):
        viewer = _Viewer(self.images)
        viewer.channel_dropdown.currentText.return_value = "missing"
        viewer._update_threshold_value(invalidate=False)
        viewer.automated_threshold_calibration_worker.run()
        self.assertIsNone(viewer.threshold_intensity_value)
        self.assertIn(viewer._automated_threshold_key(), viewer.automated_threshold_errors)
        self.assertIsNone(viewer.automated_threshold_calibration_worker)

    def test_exact_value_survives_slider_quantization_and_field_changes(self):
        viewer = _Viewer(self.images)
        samples = np.array([0, 1, 2, 200])
        viewer.automated_threshold_calibrations[viewer._automated_threshold_key()] = samples
        exact = 61.72839450617284
        viewer.exact_intensity_percentiles["CD8"] = exact
        viewer._update_threshold_value()
        self.assertAlmostEqual(viewer.threshold_intensity_value, np.percentile(samples, exact))
        viewer.threshold_intensity_slider.setValue.assert_called_with(617)
        viewer.automated_intensity_input.setText.assert_called_with(repr(exact))

        viewer.active_tool = "threshold"
        viewer.current_fov = np.arange(25).reshape(5, 5)
        viewer._update_threshold_value()
        self.assertAlmostEqual(
            viewer.threshold_intensity_value, np.percentile(viewer.current_fov, exact)
        )
        viewer.threshold_intensity_slider.setValue.assert_called_with(617)
        viewer.threshold_intensity_input.setText.assert_called_with(repr(exact))

    def test_manual_threshold_slider_keeps_its_existing_fov_behavior(self):
        viewer = _Viewer(self.images)
        viewer.active_tool = "threshold"
        viewer.current_fov = np.arange(25).reshape(5, 5)
        viewer._update_threshold_value(invalidate=False)
        self.assertEqual(
            viewer.threshold_intensity_value, intensity_threshold_from_slider(viewer.current_fov, 660)
        )
        viewer.thread_pool.start.assert_not_called()


class AutomatedWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.image_states = []
        for image_index in range(2):
            intensity = np.arange(600, dtype=float).reshape(20, 30)
            masks = np.arange(1, 601).reshape(intensity.shape)
            y, x = np.indices(intensity.shape)
            self.image_states.append({
                "img": _Image({"CD8": intensity}),
                "image_path": f"image_{image_index}.tif",
                "segmentation_masks": masks,
                "cell_data": pd.DataFrame({
                    "Cell ID": masks.ravel(),
                    "feature": (intensity.ravel() + 600 * image_index) / 1200,
                }),
                "centroid_cache": {"x": x.ravel(), "y": y.ravel()},
            })

    def _run_worker(
        self, preview_field=None, review=None, manual_training=(), confident_calls=False
    ):
        fitted = []
        scored = []

        def fit(training_data, targets, feature_columns, random_seed):
            fitted.append((training_data["feature"].tolist(), list(targets)))
            return len(fitted), feature_columns

        def score(pipeline, measurements, positive_probability_threshold):
            scored.append((pipeline, len(measurements)))
            feature = measurements["feature"].to_numpy()
            is_positive = np.rint(feature * 1200) % 2 == 1
            margin = 0.25 if confident_calls else 0.01
            probabilities = np.where(is_positive, 0.5 + margin, 0.5 - margin)
            return probabilities >= positive_probability_threshold, probabilities

        worker = AutomatedPhenotypeWorker(
            self.image_states, "CD8", 300, 0.15, "all", 0, ["feature"], "CD8",
            manual_training=manual_training, excluded_rows=[], random_seed=42,
            preview_field=preview_field, review_training_labels=review is not None,
        )
        output = []
        errors = []
        requests = []
        worker.signals.review_requested.connect(requests.append)
        worker.signals.finished.connect(output.append)
        worker.signals.error.connect(errors.append)
        with (
            patch("orbit.gui.fov_viewer.fit_random_forest", side_effect=fit),
            patch("orbit.gui.fov_viewer.model_calls_and_positive_probabilities", side_effect=score),
        ):
            worker.run()
            for request in requests:
                self.assertEqual(len(fitted), request["stage"])
                self.assertFalse(output)
                labels = review(request)
                if labels is None:
                    worker.cancel_review()
                    break
                worker.run(labels)
        self.assertFalse(errors, errors)
        return output, fitted, scored, requests

    def test_preview_uses_identical_three_training_passes_and_scores_only_current_field(self):
        (full,), full_training, full_scoring, _ = self._run_worker()
        (preview,), preview_training, preview_scoring, _ = self._run_worker((1, (1, 2, 3, 4)))
        self.assertEqual([len(targets) for _, targets in preview_training], [50, 60, 70])
        self.assertEqual(preview_training, full_training)
        self.assertEqual(preview_scoring, full_scoring[:-2] + [(3, 12)])
        self.assertEqual(preview["training_samples"], 70)
        rows = np.asarray([y * 30 + x for y in range(2, 6) for x in range(1, 4)])
        predictions = preview["predictions"]
        np.testing.assert_array_equal(predictions["row_indices"], rows)
        for key in ("x", "y", "positive", "positive_probability"):
            np.testing.assert_array_equal(predictions[key], full["model_predictions"][1][key][rows])


    def test_review_edits_fit_labels_and_excludes_removed_cells_from_later_batches(self):
        removed = []
        corrected = []

        def review(request):
            cells = request["cells"]
            labels = [cell["label"] for cell in cells]
            if request["stage"] == 0:
                self.assertEqual(cells[0]["cell_id"], "16")
                removed.append(cells[0])
                labels[0] = None
                index = labels.index("positive")
                corrected.append(cells[index])
                labels[index] = "negative"
            elif request["stage"] == 1:
                removed.append(cells[0])
                labels[0] = None
            return labels

        (result,), fitted, _, requests = self._run_worker(
            review=review,
            manual_training=[{"image_index": 0, "row_index": 15, "cell_id": "16", "label": "positive"}],
        )
        self.assertEqual([len(request["cells"]) for request in requests], [50, 10, 10])
        self.assertEqual([len(targets) for _, targets in fitted], [49, 58, 68])
        for candidate in removed:
            image_index = candidate["image_index"]
            cell_id = candidate["cell_id"]
            row_index = candidate["row_index"]
            self.assertEqual(result["review_removals"][image_index][cell_id], row_index)
            feature = (row_index + image_index * 600) / 1200
            self.assertNotIn(feature, fitted[-1][0])
            self.assertNotIn(cell_id, result["auto_annotations"][image_index])
        edited = corrected[0]
        feature = (edited["row_index"] + edited["image_index"] * 600) / 1200
        for features, targets in fitted:
            self.assertEqual(targets[features.index(feature)], 0)
        self.assertEqual(result["auto_annotations"][edited["image_index"]][edited["cell_id"]]["source"], "manual")

    def test_review_can_finish_when_no_refinement_candidates_are_available(self):
        (result,), fitted, _, requests = self._run_worker(
            review=lambda request: [cell["label"] for cell in request["cells"]],
            confident_calls=True,
        )
        self.assertEqual(len(requests), 1)
        self.assertEqual(result["model_bundle"]["training_samples"], 50)

    def test_cancelling_initial_review_never_fits_or_emits_predictions(self):
        output, fitted, scored, requests = self._run_worker(review=lambda _request: None)
        self.assertFalse(output)
        self.assertFalse(fitted)
        self.assertFalse(scored)
        self.assertEqual(len(requests), 1)


if __name__ == "__main__":
    unittest.main()
