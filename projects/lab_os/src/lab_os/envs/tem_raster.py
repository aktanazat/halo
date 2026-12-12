"""Native grayscale TEM observation frames. No simulator RNG is consumed here."""
from io import BytesIO

import numpy as np
from PIL import Image


DIFFRACTION_SIZE = 192
_COORD = np.arange(DIFFRACTION_SIZE) - DIFFRACTION_SIZE // 2
_RADIUS = np.hypot(_COORD[:, None], _COORD)
_CENTER = np.exp(-0.5 * (_RADIUS / 1.7)**2)


def png(level):
    """Encode normalized scalar intensities as an 8-bit grayscale PNG."""
    pixels = np.rint(np.clip(level, 0, 1) * 255).astype(np.uint8)
    with BytesIO() as buffer:
        Image.fromarray(pixels).save(buffer, format="PNG")
        return buffer.getvalue()


def diffraction(packet, radius_mm):
    """Rasterize measured detector coordinates preserving geometry and display scale."""
    scale = (DIFFRACTION_SIZE // 2 - 3) * packet["detector_mm_per_px"] / radius_mm
    frame = np.zeros_like(_RADIUS)
    if "ring_radii_px" in packet:
        for i, radius in enumerate(packet["ring_radii_px"]):
            frame += (0.74 / (1 + 0.11*i)) * np.exp(-0.5 * ((_RADIUS - scale*radius) / 0.75)**2)
    else:
        for x, y in packet["spot_offsets_px"][1:]:
            r2 = (_COORD[None, :] - scale*x)**2 + (_COORD[:, None] - scale*y)**2
            frame += 0.73 * np.exp(-r2 / (2 * 1.15**2))
    return png(np.minimum(1, 0.025 + frame + _CENTER)), scale


def spectrum(power):
    """Shift dc to the center and compress the power-spectrum display dynamic range."""
    shifted = np.log1p(np.fft.fftshift(power) / max(1e-30, np.median(power)))
    return png(shifted / max(1, float(shifted.max())))
