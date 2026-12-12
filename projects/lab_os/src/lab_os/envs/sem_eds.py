"""Seeded EDS forward model and measured-spectrum-only template inversion."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import log, sqrt

import numpy as np
from scipy.optimize import nnls


# XrayDB/Bearden energies in keV, as listed in the simulator manual. Relative
# family efficiencies below are model calibration constants, not tabulated yields.
# Lines are (designation, emission, parent edge, calibrated relative area).
@dataclass(frozen=True)
class Element:
    z: int
    mass: float
    density: float
    lines: tuple[tuple[str, float, float, float], ...]


ELEMENTS = {
    "C": Element(6, 12.011, 2.20, (("Ka", .2770, .2842, .42),)),
    "O": Element(8, 15.999, 1.43, (("Ka", .5249, .5431, .58),)),
    "Al": Element(13, 26.982, 2.70, (("Ka", 1.4865, 1.5596, .84), ("Kb", 1.5570, 1.5596, .025))),
    "Si": Element(14, 28.085, 2.33, (("Ka", 1.7398, 1.839, .86), ("Kb", 1.8370, 1.839, .038))),
    "S": Element(16, 32.06, 2.07, (("Ka", 2.3095, 2.472, .89), ("Kb", 2.4650, 2.472, .066))),
    "Fe": Element(26, 55.845, 7.87, (("Ka", 6.4052, 7.112, .88), ("Kb", 7.0593, 7.112, .12),
                                     ("La", .7048, .7068, .39))),
    "Cu": Element(29, 63.546, 8.96, (("Ka", 8.0463, 8.979, .87), ("Kb", 8.9039, 8.979, .13),
                                     ("La", .9277, .9327, .38))),
    "Mo": Element(42, 95.95, 10.28, (("Ka1", 17.480, 20.000, .53), ("Ka2", 17.375, 20.000, .27),
                                      ("Kb1", 19.606, 20.000, .12), ("La", 2.2921, 2.520, .53),
                                      ("Lb1", 2.3939, 2.625, .22), ("Lb3", 2.4720, 2.866, .12),
                                      ("Lb4", 2.4544, 2.866, .08))),
    "Pb": Element(82, 207.2, 11.34, (("La1", 10.551, 13.035, .63), ("La2", 10.449, 13.035, .07),
                                     ("Lb1", 12.614, 15.200, .26), ("Lb2", 12.601, 13.035, .13),
                                     ("Ma", 2.3423, 2.484, .65), ("Mb", 2.4443, 2.586, .30),
                                     ("Mg", 2.6538, 3.066, .08))),
}
@dataclass(eq=False, frozen=True)
class Calibration:
    elements: dict[str, Element]
    symbols: tuple[str, ...]
    z: np.ndarray
    mass: np.ndarray
    density: np.ndarray

    @classmethod
    def from_elements(cls, elements):
        return cls(elements, tuple(elements), np.array([e.z for e in elements.values()]),
                   np.array([e.mass for e in elements.values()]), np.array([e.density for e in elements.values()]))


STANDARD = Calibration.from_elements(ELEMENTS)
SYMBOLS = STANDARD.symbols
_START, _STEP = .025, .05
_ENERGY = _START + _STEP * np.arange(600)
_RATE = 75000.0
_DEAD_S = 4.0e-6
MAX_DEAD = .32


def fractions(composition, calibration=STANDARD):
    return np.array([composition.get(element, 0.0) for element in calibration.symbols], dtype=float)


def atom_percent(fraction, calibration=STANDARD):
    return [{"element": symbol, "at_pct": float(100 * amount)}
            for symbol, amount in zip(calibration.symbols, fraction, strict=True) if amount > 0]


def line_reference(calibration=STANDARD):
    return {symbol: [list(line[:3]) for line in el.lines] for symbol, el in calibration.elements.items()}


def interaction_range(kv, fraction, calibration=STANDARD):
    """Kanaya–Okayama range (µm); use mass-weighted additive specific volume."""
    a = float(fraction @ calibration.mass)
    z = float(fraction @ calibration.z)
    rho = a / float(fraction @ (calibration.mass / calibration.density))
    return 0.0276 * a * kv**1.67 / (rho * z**.89)


@lru_cache(maxsize=4)
def _range_floor(calibration):
    # The tangent to Z**.89 at Z=42 lies above the concave power for every Z.
    # A linear bound on pure elements therefore also holds for all mixtures.
    tangent = 42**.89 * (.11 + .89 * calibration.z / 42)
    return .0276 * float(np.min(calibration.mass / (calibration.density * tangent)))


def conservative_range(kv, calibration=STANDARD):
    return _range_floor(calibration) * kv**1.67


def _pileup(dead):
    return min(.24, .018 * dead + .19 * dead**3)


def detector_fwhm(energy_kev):
    """SDD electronic noise plus Fano broadening, normalized to 130 eV at Mn Kα."""
    return sqrt(.075**2 + (.130**2 - .075**2) * energy_kev / 5.899)


@lru_cache(maxsize=48)
def _line_profiles(kv, calibration):
    profiles, strengths, energies, elements = [], [], [], []
    for i, el in enumerate(calibration.elements.values()):
        for _, energy, edge, strength in el.lines:
            if kv <= edge or energy >= _ENERGY[-1]:
                continue
            u = kv / edge
            sigma = detector_fwhm(energy) / 2.35482
            profile = np.exp(-0.5 * ((_ENERGY - energy) / sigma)**2)
            profiles.append(profile / profile.sum())
            strengths.append(strength * log(u) * (1 - 1 / u) * np.exp(-.11 / energy**2.15))
            energies.append(energy)
            elements.append(i)
    return np.array(profiles), np.array(strengths), np.array(energies), np.array(elements)


def _templates(kv, wd, fraction, calibration):
    profiles, strengths, energies, elements = _line_profiles(kv, calibration)
    zbar = float(fraction @ calibration.z)
    takeoff = max(.24, .63 - .021 * abs(wd - 10))
    # Reduced ZAF: differential stopping/backscatter, low-energy absorption,
    # and a weak integral secondary fluorescence correction. Not a standards fit.
    z = (calibration.z[elements] / zbar)**.14
    a = np.exp(-.085 * (zbar / 16)**.42 / (takeoff * energies**1.48))
    f = 1 + .035 * (zbar / 20) * (energies / (energies + 2))
    design = np.zeros((_ENERGY.size, len(calibration.symbols)))
    for i, weighted in zip(elements, profiles * (strengths * z * a * f)[:, None], strict=True):
        design[:, i] += weighted
    return design


def _diagnostic_matches(spectrum, report, measured):
    """Compare observable line shapes without requiring the same elemental identifiability."""
    expected = _templates(spectrum.kv, spectrum.wd, report, spectrum.calibration) @ report
    fitted = _templates(spectrum.kv, spectrum.wd, measured, spectrum.calibration) @ measured
    expected_total, fitted_total = float(expected.sum()), float(fitted.sum())
    if min(expected_total, fitted_total) <= 0:
        return False
    expected *= spectrum.total_counts / expected_total
    fitted *= spectrum.total_counts / fitted_total
    # Bound the line counts by total counts and use a conservative aggregate
    # discrepancy cutoff rather than assign a confidence level to the two fits.
    return float((((expected-fitted)**2) / np.maximum(expected+fitted, 1.)).sum()) <= 25.


def _continuum(kv):
    # Kramers photon-number spectrum multiplied by the simulated SDD window.
    shape = np.maximum(0, kv - _ENERGY) / _ENERGY * np.exp(-.11 / _ENERGY**2.15)
    return shape / shape.sum()


@dataclass(frozen=True)
class Spectrum:
    counts: np.ndarray
    kv: float
    wd: float
    seconds: float
    total_counts: int
    calibration: Calibration = STANDARD

    @property
    def dead(self):
        # Apparent dead time from detected rate and the nominal electronics.
        # Unobserved off-window events are intentionally not corrected here.
        observed = self.total_counts * _DEAD_S / self.seconds
        return min(.99, observed / (1 - .5 * _pileup(observed)))

    def diagnostics(self):
        dead = self.dead
        live = self.seconds * (1 - dead)
        return {"total_counts": self.total_counts, "live_time_s": live,
                "input_cps": dead / (_DEAD_S * (1 - dead)), "output_cps": self.total_counts / self.seconds,
                "dead_time_fraction": dead, "pileup_fraction": _pileup(dead),
                "interaction_range_um": conservative_range(self.kv, self.calibration)}

    def data(self):
        return {"energy_start_kev": _START, "energy_step_kev": _STEP, "counts": self.counts.tolist(),
                "detector_fwhm_ev_at_mn_ka": 130, **self.diagnostics()}


def acquire(rng, *, kv, wd, current_na, seconds, fraction, gain=0, calibration=STANDARD):
    continuum = _continuum(kv)
    photons = (_templates(kv, wd, fraction, calibration) @ fraction
               + .13 * (kv / 10)**.68 * (float(fraction @ calibration.z) / 15)**.68 * continuum)
    # Solid angle peaks at the analytically calibrated working distance.
    rate = photons.sum() * _RATE * current_na / (1 + ((wd - 10) / 7)**2)
    dead = rate * _DEAD_S / (1 + rate * _DEAD_S)
    pileup = _pileup(dead)
    photons /= photons.sum()
    # For channel centers at a half-bin offset, interpolate a two-photon sum
    # between adjacent output channels. Off-range sums are not returned.
    sums = np.convolve(photons, photons)[:_ENERGY.size]
    pile = .5 * sums
    pile[1:] += .5 * sums[:-1]
    photons = (1 - pileup) * photons + pileup * pile
    if gain:
        photons = np.interp(_ENERGY / (1 + .035 * gain), _ENERGY, photons, left=0, right=0)
    counts = rng.poisson(photons * rate * seconds * (1 - dead) * (1 - .5 * pileup))
    return Spectrum(counts, kv, wd, seconds, int(counts.sum()), calibration)


def adequate_overvoltage(symbol, kv, calibration=STANDARD):
    return any(kv >= 2 * edge for _, _, edge, _ in calibration.elements[symbol].lines)


def quantify(spectrum, *, quantify_limit=()):
    """Joint nonnegative whole-spectrum fit; no stage coordinate or composition input."""
    observed = spectrum.counts.astype(float)
    continuum = _continuum(spectrum.kv)
    calibration = spectrum.calibration
    fractions_estimate = np.full(len(calibration.symbols), 1 / len(calibration.symbols))
    pileup = _pileup(spectrum.dead)
    if pileup:
        normalized = observed / max(observed.sum(), 1)
        sums = np.convolve(normalized, normalized)[:observed.size]
        observed -= .5 * pileup * spectrum.total_counts * (sums + np.r_[0, sums[:-1]])
    weights = 1 / np.sqrt(np.maximum(spectrum.counts, 12))
    limits = {}
    for _ in range(4):
        design = np.column_stack((_templates(spectrum.kv, spectrum.wd, fractions_estimate, calibration), continuum))
        weighted = design * weights[:, None]
        norms = np.maximum(np.linalg.norm(weighted, axis=0), 1e-12)
        solution = nnls(weighted / norms, observed * weights)[0] / norms
        amount = solution[:-1].sum()
        if amount <= 0:
            return {"composition": [], "adequate_overvoltage": [], "fit_residual": 1.0}
        fractions_estimate = solution[:-1] / amount
    # Project a line onto the complement of the nuisance columns to estimate a
    # count-statistics-only quantitation limit at ten standard deviations.
    floors = np.full(len(calibration.symbols), .016)
    for symbol in quantify_limit:
        idx = calibration.symbols.index(symbol)
        column = weighted[:, idx]
        nuisance = np.delete(weighted / norms, idx, axis=1)
        independent = column - nuisance @ np.linalg.lstsq(nuisance, column, rcond=1e-8)[0]
        sensitivity = np.linalg.norm(independent) * amount
        floors[idx] = min(1., max(.016, 10 / max(10., sensitivity)))
        limits[symbol] = float(100 * floors[idx])
    fractions_estimate[fractions_estimate < floors] = 0
    if fractions_estimate.sum():
        fractions_estimate /= fractions_estimate.sum()
    fitted = design @ solution
    rows = atom_percent(fractions_estimate, calibration)
    return {"composition": rows,
            "adequate_overvoltage": [r["element"] for r in rows
                                    if adequate_overvoltage(r["element"], spectrum.kv, calibration)],
            "fit_residual": float(np.linalg.norm(observed - fitted) / max(np.linalg.norm(observed), 1)),
            **({"quantitation_limit_at_pct": limits} if limits else {})}
