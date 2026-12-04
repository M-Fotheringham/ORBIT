"""Controls and distribution plot for marker-mixture training labels."""

import numpy as np

from PySide6.QtCore import QObject, QPointF, QRectF, QRunnable, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QGroupBox, QHBoxLayout, QLabel, QPushButton, QSlider,
    QSpinBox, QVBoxLayout, QWidget,
)

from orbit.models.mixture import (
    DEFAULT_MIXTURE_CELLS_PER_CLASS, DEFAULT_MIXTURE_CONFIDENCE, fit_marker_mixture,
)
from orbit.threshold import cell_statistics_by_threshold


MIXTURE_COMPARTMENTS = (
    ("Whole cell", "all"),
    ("Membrane", "cytoplasm_membrane"),
    ("Nucleus", "nucleus"),
)
NEGATIVE_COLOR = "#e02020"
POSITIVE_COLOR = "#007f99"


class MixtureDistribution(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(174)
        self._histogram = None
        self._curves = None
        self._fit = None
        self._confidence = DEFAULT_MIXTURE_CONFIDENCE / 100

    def set_fit(self, fit):
        self._fit = fit
        self._histogram = None
        self._curves = None
        if fit is not None and fit.values.size:
            left, right = fit.values.min(), fit.values.max()
            if right - left < 0.01:
                left, right = left - 0.005, right + 0.005
            self._histogram = np.histogram(
                fit.values, bins=36, range=(left, right), density=True
            )
            _, edges = self._histogram
            if fit.means is not None:
                grid = np.linspace(edges[0], edges[-1], 256)
                self._curves = grid, fit.component_densities(grid)
        self.update()

    def set_confidence(self, confidence):
        self._confidence = confidence
        self.update()

    def paintEvent(self, event):
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.Antialiasing)
            painter.fillRect(self.rect(), self.palette().base())
            plot = QRectF(28, 8, max(self.width() - 49, 1), self.height() - 52)
            if self._histogram is None:
                painter.setPen(self.palette().text().color())
                message = "Fit a distribution to show it here."
                if self._fit is not None:
                    message = "No measurable cells in this compartment."
                painter.drawText(self.rect(), Qt.AlignCenter, message)
                return

            counts, edges = self._histogram
            left, right = edges[0], edges[-1]
            maximum = counts.max()
            if self._curves is not None:
                maximum = max(maximum, self._curves[1].max())

            def x_at(value):
                return plot.left() + (value - left) * plot.width() / (right - left)

            def y_at(density):
                return plot.bottom() - density * plot.height() / (1.08 * maximum)

            painter.save()
            painter.setClipRect(plot)
            if not self._fit.reason:
                low, high = self._fit.label_cutoffs(self._confidence)
                for start, stop, color in (
                    (left, np.clip(low, left, right), NEGATIVE_COLOR),
                    (np.clip(high, left, right), right, POSITIVE_COLOR),
                ):
                    shade = QColor(color)
                    shade.setAlpha(38)
                    width = x_at(stop) - x_at(start)
                    painter.fillRect(QRectF(x_at(start), plot.top(), width, plot.height()), shade)

            bar_color = self.palette().text().color()
            bar_color.setAlpha(65)
            for start, stop, count in zip(edges[:-1], edges[1:], counts):
                width = max(x_at(stop) - x_at(start) - 1, 0)
                painter.fillRect(
                    QRectF(x_at(start), y_at(count), width, plot.bottom() - y_at(count)),
                    bar_color,
                )

            if self._curves is not None:
                grid, densities = self._curves
                for density, color in zip(densities.T, (NEGATIVE_COLOR, POSITIVE_COLOR)):
                    path = QPainterPath(QPointF(x_at(grid[0]), y_at(density[0])))
                    for value, height in zip(grid[1:], density[1:]):
                        path.lineTo(x_at(value), y_at(height))
                    painter.setPen(QPen(QColor(color), 2))
                    painter.drawPath(path)
            painter.restore()

            painter.setPen(self.palette().text().color())
            painter.drawLine(plot.bottomLeft(), plot.bottomRight())
            for value in np.linspace(left, right, 5):
                x = x_at(value)
                painter.drawLine(QPointF(x, plot.bottom()), QPointF(x, plot.bottom() + 4))
                painter.drawText(
                    QRectF(x - 25, plot.bottom() + 5, 50, 20), Qt.AlignCenter, f"{value:.3g}"
                )
            painter.drawText(
                QRectF(0, self.height() - 23, self.width(), 20),
                Qt.AlignCenter, "Log₂-scaled mean fluorescence",
            )


class MixturePhenotypingPanel(QWidget):
    def __init__(self):
        super().__init__()
        group = QGroupBox("Mixture Model Phenotyping")
        layout = QVBoxLayout(group)

        self.marker = QLabel()
        self.marker.setTextFormat(Qt.PlainText)
        self.marker.setWordWrap(True)
        self.compartment = QComboBox()
        for label, value in MIXTURE_COMPARTMENTS:
            self.compartment.addItem(label, value)
        self.compartment.setToolTip(
            "Membrane uses the segmented cell outside its nucleus. "
            "Legacy masks use ORBIT’s existing 1 µm inward boundary."
        )
        compartment_row = QHBoxLayout()
        compartment_row.addWidget(QLabel("Compartment"))
        compartment_row.addWidget(self.compartment, 1)
        self.fit_button = QPushButton("Fit Distribution")

        self.distribution = MixtureDistribution()
        legend = QLabel(
            f'Observed cells · <span style="color:{NEGATIVE_COLOR}">Lower component</span>'
            f' · <span style="color:{POSITIVE_COLOR}">Higher component</span>'
        )
        legend.setToolTip("Shading shows the fluorescence ranges eligible for training labels.")
        legend.setWordWrap(True)

        self.confidence_label = QLabel()
        self.confidence = QSlider(Qt.Horizontal)
        self.confidence.setAccessibleName("Minimum label probability")
        self.confidence.setRange(51, 99)
        self.confidence.setValue(DEFAULT_MIXTURE_CONFIDENCE)
        self.confidence.setToolTip(
            "A cell must meet this probability for the higher component to be positive "
            "or for the lower component to be negative. Other cells stay unlabeled."
        )
        self.sample_size_slider = QSlider(Qt.Horizontal)
        self.sample_size_slider.setTracking(False)
        self.sample_size_input = QSpinBox()
        self.sample_size_input.setKeyboardTracking(False)
        for control in (self.sample_size_slider, self.sample_size_input):
            control.setRange(1, DEFAULT_MIXTURE_CELLS_PER_CLASS)
            control.setValue(DEFAULT_MIXTURE_CELLS_PER_CLASS)
            control.setAccessibleName("Training cells per class")
            control.setToolTip(
                "Maximum random training cells from each class across all images. "
                "ORBIT uses a fixed seed and takes the whole pool when it is smaller."
            )
        self.sample_size_slider.valueChanged.connect(self.sample_size_input.setValue)
        self.sample_size_input.valueChanged.connect(self.sample_size_slider.setValue)
        sample_row = QHBoxLayout()
        sample_row.addWidget(self.sample_size_slider, 1)
        sample_row.addWidget(self.sample_size_input)

        self.counts = QLabel()
        self.counts.setWordWrap(True)
        self.preview = QCheckBox("Show sampled labels on the image")
        self.preview.setChecked(True)
        self.status = QLabel()
        self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True)
        self.apply_button = QPushButton("Use as Random Forest Training Labels")
        self.apply_button.setToolTip("Replaces generated labels and retains manually labeled cells.")

        layout.addWidget(self.marker)
        layout.addLayout(compartment_row)
        layout.addWidget(self.fit_button)
        layout.addWidget(self.distribution)
        layout.addWidget(legend)
        layout.addWidget(self.confidence_label)
        layout.addWidget(self.confidence)
        layout.addWidget(QLabel("Training cells per class"))
        layout.addLayout(sample_row)
        layout.addWidget(self.counts)
        layout.addWidget(self.preview)
        layout.addWidget(self.status)
        layout.addWidget(self.apply_button)
        layout.addStretch()
        page_layout = QVBoxLayout(self)
        page_layout.setContentsMargins(0, 0, 0, 0)
        page_layout.addWidget(group)

    def update_sample_controls(self, largest_pool, enabled):
        maximum = max(
            DEFAULT_MIXTURE_CELLS_PER_CLASS, self.sample_size_input.value(), largest_pool
        )
        for control in (self.sample_size_slider, self.sample_size_input):
            control.setMaximum(maximum)
            control.setEnabled(enabled)

    def restore_settings(self, settings):
        index = self.compartment.findData(settings.get("compartment"))
        self.compartment.setCurrentIndex(max(index, 0))
        self.confidence.setValue(int(settings.get("confidence", DEFAULT_MIXTURE_CONFIDENCE)))
        limit = settings.get("cells_per_class", DEFAULT_MIXTURE_CELLS_PER_CLASS)
        self.update_sample_controls(limit, self.sample_size_input.isEnabled())
        self.sample_size_input.setValue(limit)

    def settings(self):
        return {
            "compartment": self.compartment.currentData(),
            "confidence": self.confidence.value(),
            "cells_per_class": self.sample_size_input.value(),
        }


class MixtureFitSignals(QObject):
    finished = Signal(object)
    error = Signal(str)


class MixtureFitWorker(QRunnable):
    def __init__(self, image_states, channel_name, compartment, inward_buffer_pixels):
        super().__init__()
        self.image_states = image_states
        self.channel_name = channel_name
        self.compartment = compartment
        self.inward_buffer_pixels = inward_buffer_pixels
        self.signals = MixtureFitSignals()

    def run(self):
        try:
            images = []
            means = []
            offset = 0
            for state in self.image_states:
                image = state["img"]
                channel_index = list(image.get_channel_names()).index(self.channel_name)
                centroids = state["centroid_cache"]
                stats = cell_statistics_by_threshold(
                    channel=image.get_channel(channel_index),
                    masks=state["segmentation_masks"],
                    nuclear_masks=state.get("nuclear_masks"),
                    cell_data=state["cell_data"],
                    centroid_x=centroids["x"],
                    centroid_y=centroids["y"],
                    intensity_threshold=np.inf,
                    compartment=self.compartment,
                    inward_buffer_pixels=self.inward_buffer_pixels,
                )
                mean = stats["mean_intensity"]
                # Imported tables can contain multiple rows for a cell or a
                # valid mask ID without a usable position for the label.
                rows = np.flatnonzero(np.isfinite(centroids["x"]) & np.isfinite(centroids["y"]))
                _, first = np.unique(stats["mask_label"][rows], return_index=True)
                eligible = np.zeros(len(mean), dtype=bool)
                eligible[rows[first]] = True
                mean[~eligible] = np.nan
                images.append({
                    **centroids,
                    "cell_ids": stats["mask_label"],
                    "slice": slice(offset, offset + len(mean)),
                })
                means.append(mean)
                offset += len(mean)

            self.signals.finished.emit({
                "fit": fit_marker_mixture(np.concatenate(means)),
                "images": images,
            })
        except Exception as error:
            self.signals.error.emit(str(error))
