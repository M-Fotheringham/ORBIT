"""Review candidate cells while an automated phenotype training run is paused."""

from pathlib import Path

import numpy as np
from skimage.segmentation import find_boundaries
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout,
)


class TrainingLabelReviewDialog(QDialog):
    def __init__(self, image_states, channel_name, request, display_range, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Quality control training labels")
        self.image_states = image_states
        self.channel_name = channel_name
        self.display_range = display_range
        self.intensity_threshold = request["intensity_threshold"]
        self.cells = request["cells"]
        self.labels = [cell["label"] for cell in self.cells]
        self.reviewed = set()
        self.pixmaps = {}
        self.index = 0
        self.previous_positives = request["previous_positives"]
        self.previous_total = request["previous_total"]

        stage_name = ("Initial training", "First refinement", "Second refinement")
        heading = QLabel(stage_name[request["stage"]])
        self.position = QLabel()
        self.cell_details = QLabel()
        self.cell_details.setWordWrap(True)
        self.cell_label = QLabel()
        self.preview = QLabel()
        self.preview.setFixedSize(360, 360)
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setStyleSheet("background-color: #181818; color: #f0f0f0;")
        self.preview.setWordWrap(True)
        self.summary = QLabel()
        self.summary.setWordWrap(True)

        previous = QPushButton("Previous")
        previous.clicked.connect(lambda: self._step(-1))
        following = QPushButton("Next")
        following.clicked.connect(lambda: self._step(1))
        previous.setEnabled(len(self.cells) > 1)
        following.setEnabled(len(self.cells) > 1)
        navigation = QHBoxLayout()
        navigation.addWidget(previous)
        navigation.addWidget(self.position, stretch=1, alignment=Qt.AlignCenter)
        navigation.addWidget(following)

        self.approve = QPushButton("Approve")
        self.approve.clicked.connect(self._approve)
        edits = QHBoxLayout()
        edits.addWidget(self.approve)
        for text, label in (
            ("Mark Positive", "positive"),
            ("Mark Negative", "negative"),
            ("Remove", None),
        ):
            button = QPushButton(text)
            button.clicked.connect(lambda checked=False, label=label: self._set_label(label))
            edits.addWidget(button)

        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.proceed = buttons.addButton("Proceed", QDialogButtonBox.AcceptRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(heading)
        layout.addLayout(navigation)
        layout.addWidget(self.cell_details)
        layout.addWidget(self.preview, alignment=Qt.AlignCenter)
        layout.addWidget(self.cell_label)
        layout.addLayout(edits)
        layout.addWidget(self.summary)
        layout.addWidget(buttons)
        self.setMinimumWidth(460)
        self._show_cell()

    def _step(self, direction):
        self.index = (self.index + direction) % len(self.cells)
        self._show_cell()

    def _approve(self):
        self.reviewed.add(self.index)
        self._step(1)

    def _set_label(self, label):
        self.labels[self.index] = label
        self.reviewed.add(self.index)
        self._show_cell()

    def _show_cell(self):
        cell = self.cells[self.index]
        state = self.image_states[cell["image_index"]]
        label = self.labels[self.index]
        self.position.setText(f"{self.index + 1} / {len(self.cells)}")
        self.cell_details.setText(
            f"{Path(state['image_path']).name} · Cell {cell['cell_id']} · {self.channel_name}\n"
            f"Mean intensity {cell['mean_intensity']:.4g} · "
            f"{cell['positive_fraction']:.1%} of pixels above {self.intensity_threshold:.4g}"
        )
        status = "Reviewed" if self.index in self.reviewed else "Pending review"
        self.cell_label.setText(
            f"Suggested: {cell['label'].title()} · "
            f"Current: {label.title() if label else 'Removed'} · {status}"
        )
        self.approve.setEnabled(label is not None)
        positives = self.previous_positives + self.labels.count("positive")
        negatives = (
            self.previous_total - self.previous_positives + self.labels.count("negative")
        )
        self.proceed.setEnabled(positives > 0 and negatives > 0)
        instruction = (
            "Proceed keeps unchanged labels."
            if self.proceed.isEnabled()
            else "Keep at least one positive and one negative cell to proceed."
        )
        self.summary.setText(
            f"{positives} positive · {negatives} negative for training. {instruction}"
        )

        try:
            if self.index not in self.pixmaps:
                self.pixmaps[self.index] = self._cell_pixmap(state, cell)
            self.preview.setPixmap(self.pixmaps[self.index])
        except Exception as error:
            self.preview.setText(f"Cell image unavailable\n{error}")

    def _cell_pixmap(self, state, cell):
        image = state["img"]
        _, image_height, image_width = image.get_shape()
        x, y = cell["centroid_x"], cell["centroid_y"]
        if not (0 <= x < image_width and 0 <= y < image_height):
            raise ValueError("The cell has no valid image coordinates.")
        width, height = min(128, image_width), min(128, image_height)
        x0 = min(max(round(x - width / 2), 0), image_width - width)
        y0 = min(max(round(y - height / 2), 0), image_height - height)
        channel = list(image.get_channel_names()).index(self.channel_name)
        region = np.asarray(image.get_region(channel, y0, x0, height, width), dtype=float)
        finite = np.isfinite(region)
        grayscale = np.zeros(region.shape, dtype=np.uint8)
        low, high = self.display_range
        if high > low:
            scaled = (region[finite] - low) * (255 / (high - low))
            grayscale[finite] = np.clip(scaled, 0, 255).astype(np.uint8)
        rgb = np.repeat(grayscale[..., None], 3, axis=2)
        mask_label = cell["mask_label"]
        if mask_label > 0:
            local_mask = state["segmentation_masks"][y0:y0 + height, x0:x0 + width]
            outline = find_boundaries(local_mask == mask_label, mode="outer")
            rgb[outline] = (0, 223, 255)
        thumbnail = QImage(
            rgb.data, width, height, rgb.strides[0], QImage.Format_RGB888
        ).copy()
        return QPixmap.fromImage(thumbnail).scaled(
            self.preview.size(), Qt.KeepAspectRatio, Qt.FastTransformation
        )
