"""Procedural SEM raster, calibrated image diagnostics, and pixel metrology."""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from math import hypot, sqrt

import numpy as np
from scipy.ndimage import find_objects, label, map_coordinates

from .sem_eds import ELEMENTS, SYMBOLS, interaction_range


PIXELS = 128
FOCUS_SCALE_UM = .32
STIG_SCALE_UM = .27
_P = (np.arange(PIXELS) + .5) / PIXELS - .5
_Z = np.array([ELEMENTS[symbol].z for symbol in SYMBOLS])


@dataclass(frozen=True)
class Settings:
    kv: float = 5.0
    current_na: float = .12
    wd_mm: float = 10.0
    focus: float = 0.0
    stig_x: float = 0.0
    stig_y: float = 0.0
    aperture_um: int = 30
    dwell_us: float = 1.0
    frames: int = 1
    detector: str = "se"
    brightness: float = .5
    contrast: float = 1.0
    fov_um: float = 96.0


@dataclass(frozen=True)
class Specimen:
    family: str
    x: float
    y: float
    radius: float
    left: np.ndarray
    right: np.ndarray
    particles: tuple[tuple[float, float, float], ...]
    focus_bias: float
    stig_x_bias: float
    stig_y_bias: float
    phase: float


def psf(settings, sample, low_vac):
    s = settings
    # RMS diameter contributions approximating source/current, diffraction,
    # spherical aberration and low-energy chromatic aberration.
    aperture = s.aperture_um / 30
    probe = hypot(.016 * sqrt(s.current_na / .12), .011 / (sqrt(s.kv / 5) * aperture),
                  .010 * aperture**3 * (s.wd_mm / 10), .022 * aperture * (5 / s.kv), .065 * low_vac)
    focus = FOCUS_SCALE_UM * (s.focus - sample.focus_bias - .23 * (s.wd_mm - 10))
    x = STIG_SCALE_UM * (s.stig_x - sample.stig_x_bias)
    y = STIG_SCALE_UM * (s.stig_y - sample.stig_y_bias)
    # The squared symmetric defocus tensor plus an isotropic probe variance.
    diagonal = probe**2 + (focus**2 + x*x + y*y)
    return diagonal + 2 * focus * x, diagonal - 2 * focus * x, 2 * focus * y, diagonal, probe


def _gaussian_blur(image, vx, vy, cov, pixel):
    pad = min(PIXELS, max(4, int(4 * sqrt(max(vx, vy)) / pixel) + 1))
    canvas = np.pad(image, pad, mode="edge")
    size = canvas.shape[0]
    kx = 2 * np.pi * np.fft.rfftfreq(size, pixel)[None, :]
    ky = 2 * np.pi * np.fft.fftfreq(size, pixel)[:, None]
    transfer = np.exp(-.5 * (vx*kx*kx + vy*ky*ky + 2*cov*kx*ky))
    filtered = np.fft.irfft2(np.fft.rfft2(canvas) * transfer, s=canvas.shape, axes=(0, 1))
    return filtered[pad:-pad, pad:-pad]


def image(rng, sample, s, center, *, low_vac, charge, damage_fraction, gain, drift_velocity=(0., 0.)):
    pixel = s.fov_um / PIXELS
    x = center[0] + s.fov_um * _P[None, :]
    y = center[1] + s.fov_um * _P[:, None]
    vx_drift, vy_drift = drift_velocity
    frame_seconds = PIXELS**2 * s.dwell_us * 1e-6
    if vx_drift or vy_drift:
        elapsed = frame_seconds * (_P[:, None] + s.frames / 2)
        x = x - vx_drift * elapsed
        y = y - vy_drift * elapsed
    if sample.family == "particle_size":
        distance = np.full((PIXELS, PIXELS), s.fov_um, dtype=float)
        for px, py, radius in sample.particles:
            np.minimum(distance, np.hypot(x - px, y - py) - radius, out=distance)
    elif sample.family == "eds_line_scan":
        distance = np.broadcast_to(sample.x - x, (PIXELS, PIXELS))
    else:
        distance = np.hypot(x - sample.x, (y - sample.y) / .82) - sample.radius
    inside = np.clip(.5 - distance / pixel, 0, 1)
    vx, vy, cov, diag, probe = psf(s, sample, low_vac)
    if s.detector == "bse":
        z0, z1 = float(sample.left @ _Z), float(sample.right @ _Z)
        bse = lambda z: -.0254 + .016 * z - .000186 * z*z + 8.3e-7 * z**3
        contrast = bse(z1) - bse(z0)
        scene = .20 + bse(z0) + contrast * inside
        spread = .21 * interaction_range(s.kv, .5 * (sample.left + sample.right))
        vx, vy = vx + spread**2, vy + spread**2
    else:
        texture = (.028 * np.cos(2 * np.pi * x / .91 + sample.phase)
                   + .026 * np.cos(2 * np.pi * y / 1.07 - sample.phase)
                   + .019 * np.cos(2 * np.pi * (x+y) / 1.41))
        edge = np.exp(-.5 * (distance / max(.055, pixel))**2)
        scene = .25 + .24 * inside + .14 * edge + texture * (.4 + .6 * inside)
    if s.frames > 1 and (vx_drift or vy_drift):
        variance = frame_seconds**2 * (s.frames**2 - 1) / 12
        vx += variance * vx_drift**2
        vy += variance * vy_drift**2
        cov += variance * vx_drift * vy_drift
    scene = _gaussian_blur(scene, vx, vy, cov, pixel)
    drift = charge * (.022 * s.fov_um + .27)
    if charge > .005:
        rows, cols = np.indices(scene.shape, dtype=float)
        line_shift = (((rows / PIXELS) - .4) * drift / pixel
                      + (.10 + .45 * charge) * np.sin(rows * .63 + sample.phase))
        scene = map_coordinates(scene, (rows, cols + line_shift), order=1, mode="nearest")
        scene += charge * (.090 * np.cos(.31 * rows + sample.phase) + .034 * rng.normal(size=(PIXELS, 1)))
    scene *= 1 - min(.24, damage_fraction * .22) * inside
    # Electron counts scale with current, dwell and frame average. The
    # conversion includes a fixed effective collection/detection efficiency.
    counts = 1200 * s.current_na * s.dwell_us * s.frames * (.75 if low_vac else 1)
    analog = rng.poisson(np.maximum(scene, 0) * counts) / counts
    displayed = .5 + s.contrast * ((1 + .45 * gain) * analog - .5) + s.brightness - .5
    raster = np.rint(255 * displayed.clip(0, 1)).astype(np.uint8)
    widths = {"optical_rms_um": sqrt(diag), "detector_rms_x_um": sqrt(vx), "detector_rms_y_um": sqrt(vy),
              "detector_rms_45_um": sqrt((vx+vy)/2 + cov), "probe_rms_um": probe}
    metrics = {**widths, "pixel_um": pixel, "charge_index": charge, "line_drift_um": drift,
               "shot_noise_rms": sqrt(max(float(scene.mean()), 0) / counts),
               "clipped_fraction": float(np.mean((raster == 0) | (raster == 255))),
               "displayed_percentiles": np.percentile(raster, (5, 50, 95)).tolist()}
    return raster, metrics


def _components(raster, pixel, *, particles):
    # Largest high-contrast component, or isolated areas above the common
    # calibrated midpoint for a BSE field of elevated-Z particles.
    low, high = np.percentile(raster, (45, 99 if particles else 98))
    if high - low < 9:
        return []
    labels, _ = label(raster > .5 * (low + high))
    counts = np.bincount(labels.ravel())
    result = []
    for index, box in enumerate(find_objects(labels), 1):
        if counts[index] < (max(6, 1.1 / pixel**2) if particles else 20):
            continue
        if any(axis.start == 0 or axis.stop == PIXELS for axis in box):
            continue
        yy, xx = np.nonzero(labels[box] == index)
        result.append((int(counts[index]), float(xx.mean() + box[1].start), float(yy.mean() + box[0].start)))
    return result


def locate(raster, s, center):
    found = _components(raster, s.fov_um / PIXELS, particles=False)
    if not found:
        return None
    _, x, y = max(found)
    return {"x_um": center[0] + ((x + .5) / PIXELS - .5) * s.fov_um,
            "y_um": center[1] + ((y + .5) / PIXELS - .5) * s.fov_um}


def particle_sizes(raster, pixel):
    return [2 * sqrt(area / np.pi) * pixel for area, _, _ in _components(raster, pixel, particles=True)]


def png(raster):
    """Encode a grayscale PNG from the same 8-bit pixels used by metrology."""
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data)))

    h, w = raster.shape
    header = struct.pack(">2I5B", w, h, 8, 0, 0, 0, 0)
    scanlines = np.zeros((h, w + 1), dtype=np.uint8)
    scanlines[:, 1:] = raster
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(scanlines.tobytes())) + chunk(b"IEND", b""))


def spectrum_png(counts, kv):
    """Peak-preserving grayscale plot of the measured positive-energy bins."""
    width, height = 224, 112
    plot = np.full((height, width), 246, np.uint8)
    plot[8:104, 8] = 80
    plot[103, 8:217] = 80
    # Include detector broadening and measured pile-up above the beam endpoint.
    last_kev = (int(np.flatnonzero(counts)[-1]) + 1) / 20 if counts.any() else kv
    top_kev = 2 * int(np.ceil(max(kv, last_kev) / 2))
    for tick in range(2, top_kev + 1, 2):
        px = 8 + round(tick / top_kev * 208)
        plot[103:108, px] = 80
        plot[8:103:4, px] = 205
    peak = np.zeros(208, dtype=counts.dtype)
    visible = counts[:20 * top_kev]
    px = np.minimum(207, ((np.arange(len(visible)) + .5) * 208 / (20 * top_kev)).astype(int))
    np.maximum.at(peak, px, visible)
    heights = np.rint(93 * np.sqrt(peak / max(1, visible.max()))).astype(int)
    for col, bar in enumerate(heights, 9):
        plot[103-bar:103, col] = 30
    return png(plot)
