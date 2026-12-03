from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from orbit.models.cellpose_segmentation import (
    assign_nuclei_to_cells,
    measure_segmented_cells,
    merge_fov_segmentation,
    read_nuclear_mask,
    save_segmentation_outputs,
)
from orbit.threshold import LEGACY_NUCLEUS_LABEL, cell_statistics_by_threshold


class _MeasurementImage:
    def __init__(self, channel_names, channels):
        self._channel_names = list(channel_names)
        self._channels = list(channels)

    def get_channel_names(self):
        return list(self._channel_names)

    def get_channel(self, index):
        return self._channels[index]


class CellposeCompartmentMeasurementTests(unittest.TestCase):
    def test_measured_and_threshold_compartments_use_the_segmented_pixels(self):
        masks = np.zeros((5, 7), dtype=np.uint32)
        masks[1:4, :4] = 1
        masks[1:4, 4:] = 2
        raw_nuclei = np.zeros_like(masks)
        raw_nuclei[1:3, 2:5] = 7
        nuclei = assign_nuclei_to_cells(masks, raw_nuclei)
        self.assertEqual(np.count_nonzero(nuclei), 4)
        self.assertEqual(set(np.unique(nuclei)), {0, 1})
        fluorescence = np.where(nuclei > 0, 100.0, 5.0)
        image = _MeasurementImage(["CD8"], [fluorescence])
        cells = measure_segmented_cells(masks, image, nuclear_masks=nuclei)
        self.assertEqual(cells["Nucleus Area px"].tolist(), [4, 0])
        self.assertEqual(cells["Membrane Area px"].tolist(), [8, 9])
        self.assertEqual(cells["CD8: Nucleus Mean"].iloc[0], 100)
        self.assertEqual(cells["CD8: Membrane Mean"].tolist(), [5, 5])
        for compartment, denominator, fractions in (
            ("nucleus", [4, 0], [1, 0]),
            ("cytoplasm_membrane", [8, 9], [0, 0]),
        ):
            stats = cell_statistics_by_threshold(
                fluorescence, masks, cells, cells["Centroid X px"],
                cells["Centroid Y px"], intensity_threshold=50,
                compartment=compartment, chunk_rows=2, nuclear_masks=nuclei,
            )
            np.testing.assert_array_equal(stats["denominator_pixels"], denominator)
            np.testing.assert_array_equal(stats["positive_fraction"], fractions)

    def test_accepted_preview_persists_nuclei_and_preserves_legacy_cells(self):
        existing = np.array([[1, 1, 0, 2, 2], [1, 1, 0, 2, 2]], dtype=np.uint32)
        local = np.array([[5, 5], [5, 5]], dtype=np.uint32)
        preview = {
            "x0": 3, "y0": 0, "masks": local,
            "nuclear_masks": np.array([[0, 5], [0, 0]], dtype=np.uint32),
            "cell_data": pd.DataFrame({"Cell ID": [5]}),
        }
        cells = pd.DataFrame({"Cell ID": [1, 2]})
        merged, measurements, nuclei = merge_fov_segmentation(
            preview=preview, image_shape=existing.shape,
            existing_masks=existing, existing_cell_data=cells,
        )
        self.assertTrue(np.all(nuclei[:, :2] == LEGACY_NUCLEUS_LABEL))
        self.assertEqual(nuclei[0, 4], merged[0, 4])
        self.assertEqual(np.count_nonzero(nuclei[:, 3:]), 1)
        self.assertEqual(measurements["Cell ID"].tolist(), [1, int(merged[0, 4])])
        with tempfile.TemporaryDirectory() as directory:
            _cell_path, mask_path = save_segmentation_outputs(
                Path(directory) / "test.tif", merged, measurements, ["CD8"],
                "DAPI", nuclear_masks=nuclei,
            )
            np.testing.assert_array_equal(tifffile.imread(mask_path), merged)
            reopened = read_nuclear_mask(mask_path, merged.shape)
            try:
                np.testing.assert_array_equal(reopened, nuclei)
            finally:
                if isinstance(reopened, np.memmap):
                    reopened._mmap.close()

    def test_exports_cell_nucleus_and_membrane_intensities(self):
        masks = np.zeros((9, 9), dtype=np.uint32)
        masks[1:8, 1:8] = 1

        # A one-pixel inward buffer leaves a 3x3 nucleus under ORBIT's
        # boundary-distance convention. Give each compartment a distinct
        # intensity so accidental whole-cell reuse is detected.
        channel = np.zeros(masks.shape, dtype=np.float32)
        channel[masks == 1] = 2.0
        channel[3:6, 3:6] = 10.0
        image = _MeasurementImage(["CD8"], [channel])

        cells = measure_segmented_cells(
            masks,
            image,
            pixel_size_um=1.0,
            membrane_width_um=1.0,
        )

        cell = cells.iloc[0]
        self.assertEqual(cell["Nucleus Area px"], 9)
        self.assertEqual(cell["Membrane Area px"], 40)
        self.assertEqual(
            cell["Nucleus Area px"] + cell["Membrane Area px"],
            cell["Area px"],
        )
        self.assertEqual(cell["CD8: Nucleus Mean"], 10.0)
        self.assertEqual(cell["CD8: Membrane Mean"], 2.0)
        self.assertAlmostEqual(
            cell["CD8: Cell Mean"],
            (9 * 10.0 + 40 * 2.0) / 49,
        )
        for compartment in ("Cell", "Nucleus", "Membrane"):
            for statistic in ("Mean", "Std Dev", "Min", "Max"):
                self.assertIn(f"CD8: {compartment} {statistic}", cells.columns)

    def test_small_cell_has_nan_nucleus_statistics_and_valid_membrane(self):
        masks = np.zeros((5, 5), dtype=np.uint32)
        masks[2, 2] = 1
        image = _MeasurementImage(
            ["DAPI"],
            [np.arange(25, dtype=np.float32).reshape(5, 5)],
        )

        cells = measure_segmented_cells(
            masks,
            image,
            pixel_size_um=1.0,
            membrane_width_um=2.0,
        )

        cell = cells.iloc[0]
        self.assertEqual(cell["Nucleus Area px"], 0)
        self.assertEqual(cell["Membrane Area px"], 1)
        self.assertTrue(np.isnan(cell["DAPI: Nucleus Mean"]))
        self.assertEqual(cell["DAPI: Membrane Mean"], 12.0)
        self.assertEqual(cell["DAPI: Cell Mean"], 12.0)

    def test_zero_width_uses_only_the_cell_boundary_as_membrane(self):
        masks = np.ones((5, 5), dtype=np.uint32)
        channel = np.arange(25, dtype=np.float32).reshape(5, 5)
        image = _MeasurementImage(["CD8"], [channel])

        cells = measure_segmented_cells(
            masks,
            image,
            pixel_size_um=1.0,
            membrane_width_um=0.0,
        )

        cell = cells.iloc[0]
        self.assertEqual(cell["Nucleus Area px"], 9)
        self.assertEqual(cell["Membrane Area px"], 16)
        self.assertEqual(
            cell["Nucleus Area px"] + cell["Membrane Area px"],
            cell["Area px"],
        )

    def test_rejects_invalid_physical_scale(self):
        masks = np.ones((3, 3), dtype=np.uint32)
        image = _MeasurementImage(["CD8"], [np.ones((3, 3))])

        with self.assertRaisesRegex(ValueError, "pixel size"):
            measure_segmented_cells(masks, image, pixel_size_um=0)
        with self.assertRaisesRegex(ValueError, "membrane-compartment width"):
            measure_segmented_cells(masks, image, membrane_width_um=-0.1)


if __name__ == "__main__":
    unittest.main()
