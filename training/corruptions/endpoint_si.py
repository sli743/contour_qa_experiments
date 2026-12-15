#!/usr/bin/env python3
"""Superior/inferior endpoint corruption: crop or extend one end of a structure.

The generic NSR-QA sampler (stochastic_region_dropout_corruption) uses this as the
``endpoint_si`` branch. Four events, each with its own probability and length
range, fitted per direction by the severity fit from the real endpoint errors:

  inferior_missing   cut the inferior end segment off (autoseg stops early)
  superior_missing   cut the superior end segment off
  inferior_excess    extend the inferior end (autoseg runs on)
  superior_excess    extend the superior end

Cropping removes whole axial slices from one end. Extension copies the terminal
axial cross-section into the adjacent empty slices (the structure continues with
its end shape). Lengths are physical mm along array axis 0, which every NSR-QA crop
keeps as the S/I axis; the anatomical side comes from ``inferior_is_low_z`` (from
the image direction), never from array order.

Kept free of the other corruption modules so both the sampler and the earlier
SpinalCord candidate distribution can import it.
"""
from __future__ import annotations

import random
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np

EVENTS = ("inferior_missing", "superior_missing", "inferior_excess", "superior_excess")


def event_side_operation(event: str) -> Tuple[str, str]:
    side, operation = event.split("_", 1)
    if event not in EVENTS:
        raise ValueError(f"Unknown endpoint event: {event}")
    return side, operation


def inferior_is_low_z_from_direction(direction: Sequence[float]) -> bool:
    """SimpleITK direction (row-major 3x3) -> True when array-z index 0 is inferior.

    Direction columns map increasing image-index axes to LPS. NumPy array-z is the
    image z index; positive LPS z is superior. Same rule as the trainer's loader.
    """
    d = np.asarray(direction, dtype=float).reshape(3, 3)
    return bool(float(d[2, 2]) >= 0.0)


def _support(mask: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.asarray(mask, dtype=bool).any(axis=(1, 2)))


def max_endpoint_slices(mask: np.ndarray, event: str, *, inferior_is_low_z: bool,
                        max_fraction_of_length: float = 0.5) -> int:
    """Largest number of slices ``event`` can change on this mask.

    Cropping keeps at least (1 - max_fraction_of_length) of the S/I extent and at
    least one slice; extension stops at the array edge. The severity fit uses this
    to predict realized lengths without running the corruption.
    """
    z = _support(mask)
    if not len(z):
        return 0
    side, operation = event_side_operation(event)
    if operation == "missing":
        cap = int(np.floor(float(max_fraction_of_length) * len(z)))
        return max(0, min(cap, len(z) - 1))
    at_low = (side == "inferior") == bool(inferior_is_low_z)
    return int(z.min()) if at_low else int(mask.shape[0] - 1 - z.max())


def apply_endpoint_event(mask: np.ndarray, spacing_z_mm: float, event: str, length_mm: float, *,
                         inferior_is_low_z: bool,
                         max_fraction_of_length: float = 0.5) -> Tuple[np.ndarray, int, float]:
    """Apply one event of ``length_mm``. Returns (mask, slices changed, mm changed)."""
    mask = np.asarray(mask, dtype=bool)
    z = _support(mask)
    if not len(z):
        return mask.copy(), 0, 0.0
    side, operation = event_side_operation(event)
    requested = max(1, int(round(float(length_mm) / max(float(spacing_z_mm), 1e-6))))
    n = min(requested, max_endpoint_slices(mask, event, inferior_is_low_z=inferior_is_low_z,
                                           max_fraction_of_length=max_fraction_of_length))
    out = mask.copy()
    if n <= 0:
        return out, 0, 0.0
    at_low = (side == "inferior") == bool(inferior_is_low_z)
    lo, hi = int(z.min()), int(z.max())
    if operation == "missing":
        if at_low:
            out[lo:lo + n] = False
        else:
            out[hi - n + 1:hi + 1] = False
    else:
        if at_low:
            out[lo - n:lo] = mask[lo]
        else:
            out[hi + 1:hi + n + 1] = mask[hi]
    return out, int(n), float(n * float(spacing_z_mm))


def choose_event(rng: random.Random, probabilities: Mapping[str, float]) -> str:
    names = [e for e in EVENTS if float(probabilities.get(e, 0.0)) > 0]
    if not names:
        raise ValueError("endpoint.event_probabilities has no positive event")
    weights = [float(probabilities[e]) for e in names]
    draw = rng.random() * sum(weights)
    acc = 0.0
    for name, w in zip(names, weights):
        acc += w
        if draw <= acc:
            return name
    return names[-1]


def endpoint_si(mask: np.ndarray, spacing_zyx: Sequence[float], spec: Mapping, rng: random.Random, *,
                inferior_is_low_z: bool | None, event: str | None = None,
                length_mm: float | None = None) -> Tuple[np.ndarray, Dict[str, object]]:
    """One ``endpoint_si`` draw. ``event`` / ``length_mm`` force them (example bank)."""
    if inferior_is_low_z is None:
        raise ValueError("endpoint_si needs inferior_is_low_z (image orientation); "
                         "pass it to stochastic_region_dropout_corruption")
    if event is None:
        event = choose_event(rng, spec.get("event_probabilities", {}))
    lo, hi = [float(v) for v in spec.get("length_mm", {}).get(event, [6.0, 30.0])]
    if length_mm is None:
        length_mm = rng.uniform(lo, hi)
    out, n, applied = apply_endpoint_event(
        mask, float(spacing_zyx[0]), event, float(length_mm), inferior_is_low_z=bool(inferior_is_low_z),
        max_fraction_of_length=float(spec.get("max_fraction_of_length", 0.5)))
    meta: Dict[str, object] = {
        "endpoint_event": event,
        "endpoint_requested_length_mm": float(length_mm),
        "endpoint_applied_slices": int(n),
        "endpoint_applied_length_mm": float(applied),
        "inferior_is_low_z": int(bool(inferior_is_low_z)),
    }
    if n <= 0 or not out.any():
        meta["endpoint_rejected_to_clean"] = 1
        return np.asarray(mask, dtype=bool).copy(), meta
    return out, meta
