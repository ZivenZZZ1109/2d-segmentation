"""Paste one preselected instance and its class ID at a supplied location."""

from numbers import Integral

import numpy as np

from .images import require_rgb


def paste_instance(
    donor_rgb: np.ndarray, instance: np.ndarray, target_rgb: np.ndarray,
    target_labels: np.ndarray, *, class_id: int, top: int, left: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Anchor the instance's tight bounding box at (top, left). Label 0 is background."""
    donor, target = require_rgb(donor_rgb), require_rgb(target_rgb)
    instance, labels = np.asarray(instance), np.asarray(target_labels)
    if instance.dtype != bool or instance.shape != donor.shape[:2]:
        raise ValueError("Expected a boolean instance mask aligned with the donor image.")
    if labels.dtype != np.uint8 or labels.shape != target.shape[:2]:
        raise ValueError("Expected a uint8 class-index mask aligned with the target image.")
    for value in (class_id, top, left):
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError("Class ID and coordinates must be integers.")
    top, left, class_id = int(top), int(left), int(class_id)
    if not 1 <= class_id <= 255:
        raise ValueError("Foreground class ID must be between 1 and 255.")
    ys, xs = np.nonzero(instance)
    if not ys.size:
        raise ValueError("Cannot paste an empty instance.")
    source = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    stencil = instance[source]
    h, w = stencil.shape
    if top < 0 or left < 0 or top + h > labels.shape[0] or left + w > labels.shape[1]:
        raise ValueError("The full instance must fit inside the target.")
    dest = np.s_[top:top + h, left:left + w]
    if np.any(labels[dest][stencil] != 0):
        raise ValueError("Paste would overwrite a labeled target pixel.")

    composite, updated = target.copy(), labels.copy()
    composite[dest][stencil] = donor[source][stencil]
    updated[dest][stencil] = class_id
    return composite, updated, int(ys.size)
