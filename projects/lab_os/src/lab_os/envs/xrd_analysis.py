"""CPU phase analysis of a measured trace, independent of instrument state."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.optimize import nnls


@dataclass(frozen=True)
class PhaseMatch:
    """Phase IDs in descending weight order, relative weights, and fit quality in [0, 1].

    Weights sum to one when phases are reported. They are profile intensities, not mass fractions.
    An empty phases/weights pair is allowed when no credible match is found.
    """

    phases: tuple[str, ...]
    weights: tuple[float, ...]
    match_score: float


class PhaseIdentifier(Protocol):
    """Plug-in contract: only trace coordinates, measured intensity, and optional candidate IDs."""

    def identify_phases(self, two_theta: Sequence[float], intensity: Sequence[float],
                        candidates: Sequence[str] | None = None) -> PhaseMatch: ...


class BraggPhaseIdentifier:
    """Fit nonnegative combinations of the public Bragg line profiles on CPU."""

    def __init__(self, reference: Mapping[str, Sequence[tuple[float, float]]]):
        self._lines = {name: np.asarray(lines, dtype=float).T for name, lines in reference.items()}

    def identify_phases(self, two_theta: Sequence[float], intensity: Sequence[float],
                        candidates: Sequence[str] | None = None) -> PhaseMatch:
        phases = sorted(candidates if candidates is not None else self._lines)
        axis = np.asarray(two_theta, dtype=float)
        values = np.asarray(intensity, dtype=float)
        signal = values - np.quantile(values, 0.2)
        power = float(signal @ signal)
        if not power:
            return PhaseMatch((), (), 0.0)
        lines = [self._lines[phase] for phase in phases]
        best_residual, best_weights = float("inf"), None
        for shift in np.linspace(-0.24, 0.24, 25):
            distances = [(axis[:, None] - (centers + shift))**2 for centers, _ in lines]
            for sigma in (0.080, 0.105, 0.140):
                profiles = np.column_stack([
                    np.exp(d2 * (-0.5 / sigma**2)) @ heights
                    for d2, (_, heights) in zip(distances, lines, strict=True)
                ])
                weights, residual = nnls(profiles, signal)
                if residual < best_residual:
                    best_residual, best_weights = residual, weights
        quality = max(0.0, min(1.0, 1 - best_residual**2 / power))
        if best_weights is None or quality < 0.15 or best_weights.max() <= 0:
            return PhaseMatch((), (), quality)
        chosen = sorted(((phase, float(weight)) for phase, weight in zip(phases, best_weights, strict=True)
                         if weight >= 0.15 * best_weights.max()), key=lambda item: (-item[1], item[0]))
        total = sum(weight for _, weight in chosen)
        return PhaseMatch(tuple(phase for phase, _ in chosen), tuple(weight / total for _, weight in chosen), quality)
