"""The waveform blend and vocal distance used in the comparison.

The caller supplies aligned stereo stems cropped to the same scoring interval.
PQ values come from the full mixes. Average variants within each song and
then songs before calling matched_vocal_distance on the aggregate curves.
"""

import math
from dataclasses import dataclass

import numpy as np

BLEND_RATIOS = (0., .05, .10, .15, .20, .25, .30, .35, .40, .45, .50, .60, .70, .80, .90, 1.)


def blend(degraded, restored, ratio):
    """ratio is the fraction of degraded input in the output."""
    degraded = np.asarray(degraded, dtype=np.float64)
    restored = np.asarray(restored, dtype=np.float64)
    if degraded.shape != restored.shape or not 0 <= ratio <= 1:
        raise ValueError("Use aligned, equally shaped waves and a ratio in [0, 1]")
    if ratio == 0:
        return restored.astype(np.float32)
    if ratio == 1:
        return degraded.astype(np.float32)
    return ((1 - ratio) * restored + ratio * degraded).astype(np.float32)


def _aligned_energies(candidate, reference):
    a, b = np.asarray(candidate, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    if a.shape != b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Use two finite, nonempty, aligned stems of the same shape")
    return a, b, np.mean(a * a), np.mean(b * b)


def vocal_distance(candidate, reference):
    """Symmetric normalized RMSE. Zero means the two waveforms coincide."""
    a, b, ea, eb = _aligned_energies(candidate, reference)
    if ea < 1e-10 and eb < 1e-10:
        return None
    return float(np.sqrt(np.mean((a - b) ** 2) / (0.5 * (ea + eb) + 1e-12)))


@dataclass(frozen=True)
class VocalDistanceComponents:
    level_squared: float
    shape_squared: float
    level_db: float
    unit_distance: float


def vocal_distance_components(candidate, reference):
    """Split squared vocal distance into contributions from RMS level and waveform shape.

    level_squared + shape_squared equals vocal_distance(candidate, reference) ** 2.
    level_db measures candidate RMS relative to reference RMS. unit_distance is
    the RMSE after dividing each waveform by its own RMS. Both channels share
    one RMS per stem. The split requires both mean energies to reach 1e-10.
    """
    a, b, ea, eb = _aligned_energies(candidate, reference)
    if min(ea, eb) < 1e-10:
        return None
    rms_a, rms_b = math.sqrt(ea), math.sqrt(eb)
    denominator = 0.5 * (ea + eb) + 1e-12
    unit_mse = float(np.mean((a / rms_a - b / rms_b) ** 2))
    return VocalDistanceComponents(
        level_squared=float((rms_a - rms_b) ** 2 / denominator),
        shape_squared=float(rms_a * rms_b * unit_mse / denominator),
        level_db=20 * math.log10(rms_a / rms_b),
        unit_distance=math.sqrt(unit_mse),
    )


def matched_vocal_distance(target_pq, blend_pq, distances):
    """Best interpolated blend distance at the target PQ, or None if unreachable."""
    pq = np.asarray(blend_pq, dtype=float)
    d = np.asarray(distances, dtype=float)
    if pq.shape != (len(BLEND_RATIOS),) or d.shape != pq.shape:
        raise ValueError("Supply one PQ and one vocal distance per ordered blend ratio")
    if not math.isfinite(target_pq) or not np.isfinite(pq).all() or not np.isfinite(d).all():
        raise ValueError("A complete curve requires finite scores at every blend ratio")
    candidates = d[pq == target_pq].tolist()
    for i, (left, right) in enumerate(zip(pq[:-1], pq[1:])):
        if min(left, right) < target_pq < max(left, right):
            fraction = (target_pq - left) / (right - left)
            candidates.append(d[i] + fraction * (d[i + 1] - d[i]))
    return float(min(candidates)) if candidates else None
