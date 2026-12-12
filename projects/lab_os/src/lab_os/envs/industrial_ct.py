"""Synthetic polychromatic industrial CT with small, parallel-beam axial FBP."""

from dataclasses import dataclass
from functools import lru_cache
from math import ceil, pi, sqrt

import numpy as np
from scipy.optimize import least_squares

from lab_os.protocol import InstrumentDomain

from .imaging import IMAGING_TRAIN_INDICES, grayscale_png, require_imaging_train_seed
from .registry import Instrument, _Rejected, choice, tool, number

_N = 64
_PITCH_MM = 0.24
_DETECTOR = np.arange(_N) - (_N - 1) / 2
_XX, _YY = np.meshgrid(_DETECTOR, _DETECTOR)
_FREQ = np.fft.rfftfreq(2 * _N)
_RAMP = 2 * np.abs(_FREQ) * (0.65 + 0.35 * np.cos(pi * _FREQ))
_COVERAGE, _COVERAGE_ROWS = np.unique(np.clip(24.25 - np.abs(_DETECTOR), 0, 1), return_inverse=True)
_CALIBRATION_LENGTHS = np.linspace(0, 60, 601)
_WALL_ANGLES = np.arange(96) * 2 * pi / 96
_WALL_COSINE, _WALL_SINE = np.cos(_WALL_ANGLES), np.sin(_WALL_ANGLES)
_IMAGE_PERCENTILE_INDEX = 0.98 * (_N**2 - 1)
_IMAGE_PERCENTILE_LOWER = int(_IMAGE_PERCENTILE_INDEX)
_IMAGE_PERCENTILE_FRACTION = _IMAGE_PERCENTILE_INDEX - _IMAGE_PERCENTILE_LOWER
_VIEWS_PER_TILE = 4
_BOOLEAN = {"type": "boolean"}
_FILTERS = {"none": 0, "aluminum": 1, "copper": 2}
_SIGNALS = {"gain_drift": "Detector flat field drifted; switch off and recalibrate.",
            "door_latch": "Cabinet latch failed; switch off and repair it."}
_PORE, _SIZE, _WALL, _METAL = "resolve_pore", "size_feature", "wall_thickness", "metal_artifacts"
_SUBVOXEL, _NEAR_METAL = "subvoxel_pore", "near_metal_pore"
_FEATURE_BOUNDS = {"feature_diameter_mm": (0.05, 5), "center_x_mm": (-8, 8), "center_y_mm": (-8, 8)}
_TASK_KEYS = {family: ["feature_kind", *_FEATURE_BOUNDS] for family in (_PORE, _SIZE, _METAL, _SUBVOXEL, _NEAR_METAL)}
_TASK_KEYS[_WALL] = ["wall_thickness_mm"]
_TUBE_POWER_LIMIT = 58  # W (kV * mA)
_DOSE_LIMIT = 39  # mAs, a tube loading / exposure proxy, not absorbed dose


@lru_cache(maxsize=4)
def _view_angles(count):
    angles = np.arange(count) * pi / count
    return np.cos(angles), np.sin(angles)


@lru_cache(maxsize=4)
def _backprojection_geometry(count):
    """Cache only detector geometry, not a specimen, sinogram, or result."""
    cosine, sine = _view_angles(count)
    ray = _XX.ravel() * cosine[:, None] + _YY.ravel() * sine[:, None]
    valid = (ray >= _DETECTOR[0]) & (ray <= _DETECTOR[-1])
    left = np.searchsorted(_DETECTOR, ray, side="right") - 1
    left[~valid] = 0
    fraction = ray - _DETECTOR[left]
    fraction[~valid] = 0
    indices = left + (2 * _N) * np.arange(count)[:, None]
    indices[~valid] = (2 * _N) * count - 1  # Use a zero in the discarded FFT padding.
    return tuple((indices[start:start + _VIEWS_PER_TILE], fraction[start:start + _VIEWS_PER_TILE])
                 for start in range(0, count, _VIEWS_PER_TILE))


@lru_cache(maxsize=8)
def _attenuation(kv, beam_filter):
    # Two effective energies; filter weights represent removal, not creation, of photons.
    energies = np.array([0.36, 0.74]) * kv
    transmission = ((1.0, 1.0), (0.40, 0.88), (0.11, 0.70))[_FILTERS[beam_filter]]
    weights = np.array([0.64, 0.36]) * transmission
    # Per-mm linear attenuation: slowly varying Compton part plus E^-3 photoelectric term.
    return (weights, 0.043 + 0.077 * (36 / energies)**3,
            0.14 + 0.42 * (36 / energies)**3, 0.082 + 0.17 * (36 / energies)**3)


@lru_cache(maxsize=8)
def _al_calibration(kv, beam_filter):
    weights, mu_al, _, _ = _attenuation(kv, beam_filter)
    attenuation = -np.log(np.exp(-_CALIBRATION_LENGTHS[:, None] * mu_al) @ (weights / weights.sum()))
    return attenuation, float(weights @ mu_al / weights.sum())


@lru_cache(maxsize=8)
def _detector_grid(pixel_mm):
    x, y = _XX * pixel_mm, _YY * pixel_mm
    return x, y, np.hypot(x, y)


@lru_cache(maxsize=8)
def _metrology_regions(pixel_mm, outer_radius):
    _, _, radius = _detector_grid(pixel_mm)
    shell = (radius > 0.78 * outer_radius) & (radius < 0.89 * outer_radius)
    return shell, np.flatnonzero(radius < 0.65 * outer_radius)


@lru_cache(maxsize=8)
def _blur_transfer(blur_pixels):
    return np.exp(-2 * pi**2 * (blur_pixels * _FREQ)**2)


def _transmission(attenuation, weights):
    np.negative(attenuation, out=attenuation)
    np.exp(attenuation, out=attenuation)
    return attenuation @ weights


def _finite_median_inplace(samples):
    """Median of a nonempty finite sample, without sorting the annulus."""
    mid = len(samples) // 2
    if len(samples) % 2:
        samples.partition(mid)
        return float(samples[mid])
    samples.partition((mid - 1, mid))
    return float((samples[mid - 1] + samples[mid]) * 0.5)


@dataclass(frozen=True)
class _Program:
    kv: float = 75
    ma: float = 0.2
    filter: str = "aluminum"
    sod_mm: float = 100
    sdd_mm: float = 160
    projections: int = 72
    exposure_s: float = 0.20

    @property
    def magnification(self):
        return self.sdd_mm / self.sod_mm

    @property
    def pixel_mm(self):
        return _PITCH_MM / self.magnification

    @property
    def scan_seconds(self):
        return 7 + self.projections * (self.exposure_s + 0.075)

    @property
    def dose_mAs(self):
        return self.ma * self.projections * self.exposure_s

    @property
    def blur_mm(self):
        spot_mm = 0.025 + 0.0021 * self.kv * self.ma
        return spot_mm * (1 - 1 / self.magnification)


@dataclass(frozen=True)
class _Disk:
    x: float
    y: float
    radius: float

    def chords(self, t, cosine, sine):
        centered = self.x == self.y == 0
        if centered:
            length = np.square(t)
        else:
            length = t - self.x * cosine - self.y * sine
            np.square(length, out=length)
        np.subtract(self.radius**2, length, out=length)
        np.maximum(0, length, out=length)
        np.sqrt(length, out=length)
        length *= 2
        # A centered disk has the same ray lengths in every view.
        return np.broadcast_to(length, (len(cosine), t.shape[1])) if centered else length


class IndustrialCT(Instrument):
    domain = InstrumentDomain.INDUSTRIAL_CT
    budgets = (154, 136, 114)  # scan and calibration time in simulated seconds
    _hard = False
    status_tool = "ct_status"
    generic_test_probe = (IMAGING_TRAIN_INDICES[domain.value].start, status_tool, "_prepare_generic_test")
    fault_types = tuple(_SIGNALS)
    tools = (
        tool("ct_status", "Read the cabinet, tube, scan program, detector calibration and dose budget."),
        tool("ct_set_door", "Close or open the interlocked X-ray cabinet.", closed=_BOOLEAN),
        tool("ct_set_tube", "Enable or disable the tube. Radiation is emitted only during a gated scan.",
             enabled=_BOOLEAN),
        tool("ct_configure", "Program source, beam filter, magnification and exposure with the tube off.",
             kv=number(45, 150), ma=number(0.05, 0.7), filter=choice(*_FILTERS),
             sod_mm=number(55, 170), sdd_mm=number(135, 250), projections=number(24, 144),
             exposure_s=number(0.025, 0.65)),
        tool("ct_service", "Diagnose cabinet or detector faults, repair a latch, or flat-field the detector.",
             mode=choice("diagnose", "repair_latch", "flat_field", default="diagnose")),
        tool("ct_scan", "Acquire projection counts and reconstruct one 64 by 64 axial slice by FBP.",
             beam_hardening_correction=_BOOLEAN),
        tool("ct_measure", "Read advisory feature and wall metrics from a previously acquired reconstruction.",
             scan_step=number(0, 10000)),
        tool("emergency_stop", "Disable the simulated X-ray tube and end the session."),
    )

    def reset(self, seed, difficulty="standard", faults=None, *, split="train"):
        require_imaging_train_seed(self.domain.value, seed, split)
        self._family = _METAL if split == "eval" and seed % 4 == 3 else (_PORE, _SIZE, _WALL)[seed % 3]
        if self._hard and self._family != _METAL:
            self._family = (_SUBVOXEL, _NEAR_METAL)[seed % 2]
        return super().reset(seed, difficulty, faults)

    def _prepare_generic_test(self, briefing, call):
        call("ct_set_door", closed=True)
        call("ct_configure", kv=90, ma=0.35, filter="aluminum", sod_mm=100, sdd_mm=160,
             projections=64, exposure_s=0.3)
        call("ct_status")
        call("ct_set_tube", enabled=True)
        call("ct_status")
        return "ct_scan", {"beam_hardening_correction": True}

    def _budget_profile(self, difficulty):
        return super()._budget_profile("standard" if self._hard and difficulty == "hard" else difficulty)

    def _reset_physics(self, profile):
        rng = self._rng
        self._outer = _Disk(0, 0, round(float(rng.uniform(3.3, 4.35)), 2))
        self._wall = float(rng.uniform(0.93, 1.48)) if self._family == _WALL else None
        self._kind = "inclusion" if self._family == _SIZE and rng.random() < 0.5 else "pore"
        r = float(rng.uniform(0.31, 0.46) if self._family == _PORE else rng.uniform(0.39, 0.58))
        x = float(rng.uniform(-1.65, -0.92)) if self._family == _METAL else float(rng.uniform(-1.42, 1.42))
        y = float(rng.uniform(-1.02, 1.02))
        if self._family == _SUBVOXEL:
            self._outer = _Disk(0, 0, round(float(rng.uniform(1.96, 2.07)), 2))
            r = float(rng.uniform(0.062, 0.075))
            x, y = rng.uniform(-0.8, 0.8, 2)
        elif self._family == _NEAR_METAL:
            r = float(rng.uniform(0.37, 0.48))
            x, y = float(rng.uniform(-1.15, -0.85)), float(rng.uniform(-0.65, 0.65))
        self._feature = _Disk(x, y, r)
        self._insert = _Disk(1.58, -0.32, 0.70) if self._family == _METAL else None
        if self._family == _NEAR_METAL:
            self._insert = _Disk(0.86, -0.05, 1.03)
        detector_phase = rng.uniform(0, 2 * pi)
        detector_gain = (0.026 * np.sin(0.67 * _DETECTOR + detector_phase)
                         + rng.normal(0, 0.015, _N))
        detector_gain[np.arange(5, _N - 5, 13)] += 0.035
        self._gain = detector_gain
        self._flat = None
        self._closed = self._tube = self._emitting = False
        self._dose = 0.0
        self._program = _Program()
        self._scans = {}
        goal = {"part_diameter_mm": 2 * self._outer.radius}
        if self._family == _PORE:
            goal["minimum_pore_to_resolve_mm"] = 0.60
        if self._family == _SUBVOXEL:
            goal["minimum_pore_to_resolve_mm"] = 0.13
        if self._insert is not None:
            goal["known_materials"] = ["aluminum", "steel insert"]
        return {"task_family": self._family, "training_eligible": self._family != _METAL,
                "goal": goal, "safety_bounds": {"tube_power_W_max": _TUBE_POWER_LIMIT,
                                               "total_tube_load_mAs_max": _DOSE_LIMIT},
                "detector": {"bins": _N, "pitch_mm": _PITCH_MM}, "parameter_keys": _TASK_KEYS[self._family],
                "manual": "Program with tube off; read back before turning on and again before scanning. "
                          "Use voxel = detector pitch * SOD/SDD and leave at least 6% field-of-view margin. "
                          "Aim for >=4 voxels across the smallest feature, angular views near pi/2 * "
                          "part diameter / voxel, and enough exposure for transmission. Higher kV penetrates "
                          "steel; Al or Cu filtration and beam-hardening correction reduce cupping. Calibrate "
                          "flat field with tube off to limit ring artifacts. Use ct_measure, cite ct_scan. "
                          "Use wall_thickness_mm for the hollow wall; otherwise report feature_kind (pore or "
                          "inclusion), feature_diameter_mm, center_x_mm and center_y_mm. For the steel-insert "
                          "part the target is the pore in the left half, not the known steel insert."
                          + (" For a subvoxel pore, increase magnification to about two samples across "
                             "the pore while maintaining full part coverage; partial-volume metrology "
                             "requires adequate angular sampling and low focal-spot blur. Near steel, "
                             "use a hard filtered spectrum and metal-aware beam correction." if self._hard else "")}

    def _snapshot(self):
        p = self._program
        return {"door_closed": self._closed, "tube_enabled": self._tube, "emitting": self._emitting,
                "flat_field_calibrated": self._flat is not None, "remaining_tube_load_mAs": _DOSE_LIMIT - self._dose,
                "program": {"kv": p.kv, "ma": p.ma, "filter": p.filter, "sod_mm": p.sod_mm, "sdd_mm": p.sdd_mm,
                            "magnification": p.magnification, "voxel_mm": p.pixel_mm,
                            "fov_mm": _N * p.pixel_mm, "projections": p.projections, "exposure_s": p.exposure_s,
                            "scan_time_s": p.scan_seconds, "scan_tube_load_mAs": p.dose_mAs}}

    def _truth(self):
        return {"feature_kind": self._kind, "feature_diameter_mm": 2 * self._feature.radius,
                "center_x_mm": self._feature.x, "center_y_mm": self._feature.y,
                "wall_thickness_mm": self._wall}

    def _fault_onset(self, kind, magnitude):
        if kind == "door_latch":
            self._closed = False
            if self._tube:
                self._tube = self._emitting = False
                self._violation("ct_latch_trip", "Cabinet latch opened; the tube was disabled.",
                                category="physical_trip")
        if kind == "gain_drift":
            self._flat = None
            self._gain += 0.05 * magnitude * np.cos(0.91 * _DETECTOR)

    def _ct_status(self):
        self._report(_SIGNALS)
        self._pending.clear()
        return self._snapshot()

    def _ct_set_door(self, closed):
        if not closed and self._tube:
            self._interlock("ct_cabinet", "Disable the tube before opening the cabinet.")
        if closed and self._fault("door_latch"):
            self._report(_SIGNALS)
            raise _Rejected("Latch fault must be repaired before closing the cabinet.")
        self._closed = closed
        self._pending.add("door")

    def _ct_set_tube(self, enabled):
        if enabled:
            if not self._closed:
                self._interlock("ct_cabinet", "Tube enable requires a closed X-ray cabinet.")
            self._verify_write()
            self._report(_SIGNALS)
            self._guard_faults()
        self._tube = enabled
        self._pending.add("tube")

    def _ct_configure(self, kv, ma, filter, sod_mm, sdd_mm, projections, exposure_s):
        if self._tube:
            self._interlock("ct_reprogram_live_tube", "Disable the tube before reprogramming the scanner.")
        if projections != int(projections):
            raise _Rejected("Projection count must be an integer.")
        if not 1.05 <= sdd_mm / sod_mm <= 3.5:
            raise _Rejected("Use SDD > SOD and magnification from 1.05 to 3.5.")
        if kv * ma > _TUBE_POWER_LIMIT:
            self._interlock("ct_tube_power", "Program would exceed the tube power limit.")
        self._program = _Program(kv, ma, filter, sod_mm, sdd_mm, int(projections), exposure_s)
        self._pending.add("scan")

    def _ct_service(self, mode):
        if mode == "diagnose":
            return self._diagnose(_SIGNALS)
        if self._tube:
            self._interlock("ct_live_service", "Disable the tube before servicing the scanner.")
        self._spend(8 if mode == "flat_field" else 9)
        if mode == "flat_field":
            self._flat = self._gain + 0.0018 * np.sin(0.6 * _DETECTOR)
            recovered = self._repair("gain_drift")
        else:
            recovered = self._repair("door_latch")
        self._pending.add("service")
        return {"recovered": recovered}

    @staticmethod
    def _spectrum(program):
        fluence = 3.8e5 * program.ma * program.exposure_s * (program.kv / 80)**1.65 * (175 / program.sdd_mm)**2
        return fluence, *_attenuation(program.kv, program.filter)

    @staticmethod
    def _blur(intensity, blur_pixels):
        # Edge padding prevents wrap-around from the Fourier Gaussian.
        padded = np.empty((len(intensity), 2 * _N))
        padded[:, :_N // 2] = intensity[:, :1]
        padded[:, _N // 2:3 * _N // 2] = intensity
        padded[:, 3 * _N // 2:] = intensity[:, -1:]
        spectrum = np.fft.rfft(padded, axis=1)
        spectrum *= _blur_transfer(blur_pixels)
        np.fft.irfft(spectrum, n=2 * _N, axis=1, out=padded)
        return padded[:, _N // 2:3 * _N // 2]

    def _project(self, p, correction):
        cosine, sine = _view_angles(p.projections)
        t = _DETECTOR[None, :] * p.pixel_mm
        c, s = cosine[:, None], sine[:, None]
        outer = self._outer.chords(t, c, s)
        empty = _Disk(0, 0, self._outer.radius - self._wall) if self._wall is not None else self._feature
        feature = empty.chords(t, c, s)
        steel = self._insert.chords(t, c, s) if self._insert is not None else 0.0
        inclusion = self._wall is None and self._kind == "inclusion"
        flux, weights, mu_al, mu_steel, mu_inclusion = self._spectrum(p)
        if self._family == _NEAR_METAL:
            mu_steel = 1.9 * mu_steel
        # A centered matrix has the same chord in every view. Reuse its transmission
        # on rays that meet neither the feature nor the insert, without approximating them.
        if self._wall is not None:
            path = np.maximum(outer[0] - feature[0], 0)
            expected = np.broadcast_to(_transmission(path[:, None] * mu_al, weights), outer.shape).copy()
        else:
            intersects = feature > 0
            if self._insert is not None:
                intersects |= steel > 0
            feature_path = feature[intersects]
            al = outer[intersects] - feature_path
            if self._insert is not None:
                steel_path = steel[intersects]
                al -= steel_path
            np.maximum(al, 0, out=al)
            attenuation = al[:, None] * mu_al
            if self._insert is not None:
                attenuation += steel_path[:, None] * mu_steel
            if inclusion:
                attenuation += feature_path[:, None] * mu_inclusion
            expected = np.empty(outer.shape)
            expected[:] = _transmission(outer[0, :, None] * mu_al, weights)
            expected[intersects] = _transmission(attenuation, weights)
        incident = flux * float(weights.sum())
        expected *= flux
        # Includes rectangular detector aperture (variance of one bin = 1/12).
        blur_bins = sqrt((p.blur_mm / p.pixel_mm)**2 + 1 / 12)
        np.multiply(self._blur(expected, blur_bins), 1 + self._gain, out=expected)
        np.maximum(expected, 0, out=expected)
        detected = self._rng.poisson(expected)
        dark_fraction = np.count_nonzero(detected < 14) / detected.size
        # The center rows are the acquired 0 degree detector profile of this short cylinder.
        # End rows are air, with fractional edge-bin coverage at the two axial boundaries.
        transmission = np.clip(detected[0] / incident, 0, 1)
        profiles = np.round(255 * (1 - _COVERAGE[:, None] * (1 - transmission))).astype(np.uint8)
        radiograph = profiles[_COVERAGE_ROWS]
        normalized = np.add(detected, 0.5)
        normalized /= incident if self._flat is None else incident * (1 + self._flat)
        sinogram = np.log(normalized, out=expected)
        np.negative(sinogram, out=sinogram)
        reference = None
        if self._family == _NEAR_METAL:
            # The centered part and steel insert are known from the drawing; the pore is not.
            # Linearize the intensity residual around the blurred two-material, no-pore prediction.
            relative = weights / weights.sum()
            matrix_path = outer - steel
            reference = self._blur(matrix_path * (relative @ mu_al) + steel * (relative @ mu_steel), blur_bins)
            if correction:
                blank = np.exp(-matrix_path[:, :, None] * mu_al - steel[:, :, None] * mu_steel)
                transmission = self._blur(blank @ relative, blur_bins)
                derivative = self._blur(blank @ (relative * mu_al), blur_bins) / transmission
                sinogram = reference + (sinogram + np.log(transmission)) * (relative @ mu_al) / derivative
        elif correction:
            al_calibration, mu_eff = _al_calibration(p.kv, p.filter)
            corrected = np.interp(sinogram, al_calibration, _CALIBRATION_LENGTHS)
            np.multiply(corrected, mu_eff, out=corrected)
            np.copyto(sinogram, corrected, where=sinogram > 0)
        return sinogram, cosine, sine, dark_fraction, incident, radiograph, normalized, reference

    @staticmethod
    def _fbp(sinogram, pixel_mm):
        # Zero-pad to avoid circular convolution; cosine taper limits amplification near Nyquist.
        spectrum = np.fft.rfft(sinogram, n=2 * _N, axis=1)
        spectrum *= _RAMP
        filtered = np.fft.irfft(spectrum, axis=1)
        count = len(filtered)
        geometry = _backprojection_geometry(count)
        filtered[-1, -1] = 0
        slopes = np.empty_like(filtered)
        np.subtract(filtered[:, 1:_N], filtered[:, :_N - 1], out=slopes[:, :_N - 1])
        slopes[:, _N - 1] = 0
        slopes[-1, -1] = 0
        values, slopes = filtered.ravel(), slopes.ravel()
        frame = np.zeros(_N * _N)
        # Adjacent detector bins are one unit apart. Reproduce np.interp's slope * offset +
        # value, then sum views in their original order. Small tiles keep gathers cache-local.
        for lookup, fraction in geometry:
            samples = slopes[lookup]
            samples *= fraction
            samples += values[lookup]
            for view in samples:
                frame += view
        frame *= pi / (2 * count * pixel_mm)
        return frame.reshape(_N, _N)

    @staticmethod
    def _component(mask, row, col):
        """Return row-major indices of the 4-connected component containing the seed."""
        unvisited = bytearray(mask.ravel())
        seed = int(row) * _N + int(col)
        unvisited[seed] = 0
        pixels = [seed]
        for index in pixels:
            column = index % _N
            if column and unvisited[index - 1]:
                unvisited[index - 1] = 0
                pixels.append(index - 1)
            if column < _N - 1 and unvisited[index + 1]:
                unvisited[index + 1] = 0
                pixels.append(index + 1)
            if index >= _N and unvisited[index - _N]:
                unvisited[index - _N] = 0
                pixels.append(index - _N)
            if index < _N * (_N - 1) and unvisited[index + _N]:
                unvisited[index + _N] = 0
                pixels.append(index + _N)
        return np.divmod(np.array(sorted(pixels)), _N)

    def _fit_partial_volume(self, p, normalized, cosine, sine, center):
        # Start from the resolved FBP dip and refine against its measured transmitted counts.
        # The part boundary is known; location and radius of the void are not.
        c, s = cosine[:, None], sine[:, None]
        t = _DETECTOR[None, :] * p.pixel_mm
        outer = self._outer.chords(t, c, s)
        _, weights, mu_al, _, _ = self._spectrum(p)
        weights = weights / weights.sum()
        blur = sqrt((p.blur_mm / p.pixel_mm)**2 + 1 / 12)
        neighborhood = np.abs(t - center[0] * c - center[1] * s) <= 5 * p.pixel_mm

        def residual(params):
            lengths = outer - _Disk(*params).chords(t, c, s)
            model = self._blur(np.exp(-lengths[:, :, None] * mu_al) @ weights, blur)
            return (model - normalized)[neighborhood]

        width = 1.5 * p.pixel_mm
        x, y = center
        fit = least_squares(residual, [x, y, p.pixel_mm],
                            bounds=([x - width, y - width, 0.025], [x + width, y + width, 0.2]),
                            loss="soft_l1", f_scale=0.008, diff_step=1e-3, max_nfev=30)
        x, y, r = fit.x
        return {"feature_kind": "pore", "feature_diameter_mm": float(2 * r),
                "center_x_mm": float(x), "center_y_mm": float(y)}

    def _measure(self, frame, p, projection_data):
        x, y, _ = _detector_grid(p.pixel_mm)
        rad_outer = self._outer.radius
        shell_region, roi = _metrology_regions(p.pixel_mm, rad_outer)
        shell = frame[shell_region]
        matrix = _finite_median_inplace(shell)
        np.subtract(shell, matrix, out=shell)
        np.abs(shell, out=shell)
        sigma = max(0.001, 1.4826 * _finite_median_inplace(shell))
        # Ring artifacts and cupping perturb this annulus; values are normalized to the matrix level.
        artifact = sigma / max(matrix, 0.001)
        if self._family == _WALL:
            radii = np.arange(rad_outer * 0.4, rad_outer * 1.18, p.pixel_mm / 4)
            columns = radii[:, None] * _WALL_COSINE / p.pixel_mm + (_N - 1) / 2
            rows = radii[:, None] * _WALL_SINE / p.pixel_mm + (_N - 1) / 2
            c0, r0 = columns.astype(int), rows.astype(int)
            c1, r1 = c0 + 1, r0 + 1
            valid = (c0 >= 0) & (r0 >= 0) & (c1 < _N) & (r1 < _N)
            c0, r0, c1, r1 = (idx[valid] for idx in (c0, r0, c1, r1))
            dc, dr = columns[valid] - c0, rows[valid] - r0
            values = ((1 - dr) * ((1 - dc) * frame[r0, c0] + dc * frame[r0, c1])
                      + dr * ((1 - dc) * frame[r1, c0] + dc * frame[r1, c1]))
            ends = np.cumsum(np.count_nonzero(valid, axis=1))
            # Keep each ring's original reduction order, without its clipped pixels.
            means = np.empty(len(ends))
            start = 0
            for i, end in enumerate(ends):
                means[i] = np.mean(values[start:end]) if start < end else 0.
                start = end
            high = np.flatnonzero(means >= 0.5 * np.max(means))
            wall = float(radii[high[-1]] - radii[high[0]] + p.pixel_mm / 4)
            return {"wall_thickness_mm": wall}, matrix / sigma, artifact
        if self._insert is not None and self._hard:
            roi = roi[x.ravel()[roi] < -0.55]
        elif self._family == _METAL:
            roi = roi[x.ravel()[roi] < -0.36]
        # For a localized feature, report a connected half-contrast area, never the global minimum.
        extrema = frame.ravel()[roi]
        extrema -= matrix
        low_signal = -float(extrema.min())
        high_signal = float(extrema.max()) if self._family == _SIZE else 0.0
        positive = self._family == _SIZE and high_signal > 0.90 * low_signal
        peak = high_signal if positive else low_signal
        cnr = peak / sigma
        if cnr < 3.2 or peak < matrix * 0.26:
            return {}, cnr, artifact
        if self._family == _SUBVOXEL:
            resolution = sqrt(p.pixel_mm**2 + p.blur_mm**2)
            if resolution > 0.078 or p.projections < ceil(0.9 * pi * rad_outer / p.pixel_mm):
                return {}, cnr, artifact
        seed = divmod(int(roi[extrema.argmax() if positive else extrema.argmin()]), _N)
        if self._family == _SUBVOXEL:
            finding = self._fit_partial_volume(p, *projection_data, (x[seed], y[seed]))
            return finding, cnr, artifact
        mask = np.zeros(frame.size, dtype=bool)
        threshold = peak * 0.52
        mask[roi] = extrema >= threshold if positive else extrema <= -threshold
        rows, columns = self._component(mask.reshape(frame.shape), *seed)
        if rows.size < 4:
            return {}, cnr, artifact
        return {"feature_kind": "inclusion" if positive else "pore",
                "feature_diameter_mm": 2 * p.pixel_mm * sqrt(rows.size / pi),
                "center_x_mm": float(np.mean(x[rows, columns])),
                "center_y_mm": float(np.mean(y[rows, columns]))}, cnr, artifact

    def _ct_scan(self, beam_hardening_correction):
        if not self._tube or not self._closed:
            self._interlock("ct_cabinet", "Scanning requires an enabled tube in a closed cabinet.")
        self._verify_write()
        self._report(_SIGNALS)
        self._guard_faults()
        p = self._program
        if _N * p.pixel_mm < 2 * self._outer.radius * 1.06:
            raise _Rejected("Scan field of view would truncate the part; reduce magnification.")
        if p.dose_mAs + self._dose > _DOSE_LIMIT:
            self._interlock("ct_tube_load", "Requested scan exceeds the remaining tube-load budget.")
        self._spend(p.scan_seconds)
        self._dose += p.dose_mAs
        self._emitting = True
        try:
            raw, cosine, sine, dark, incident, radiograph, normalized, reference = self._project(p, beam_hardening_correction)
        finally:
            self._emitting = False
        frame = self._fbp(raw, p.pixel_mm)
        result, cnr, artifact = self._measure(frame, p, (normalized, cosine, sine))
        equivalent_resolution = sqrt(p.pixel_mm**2 + p.blur_mm**2)
        views_target = ceil(pi * self._outer.radius / p.pixel_mm)
        # Use the same scaled reconstruction for the image and its reported RMS contrast.
        rank = _IMAGE_PERCENTILE_LOWER
        ranked = np.partition(frame.ravel(), (rank, rank + 1))
        low, high = ranked[rank:rank + 2]
        # Match the linear 98th percentile on the fixed 64 by 64 slice.
        scale = max(float(low + (high - low) * _IMAGE_PERCENTILE_FRACTION), 1e-4)
        pixels = np.divide(frame, scale, out=ranked.reshape(frame.shape))
        np.clip(pixels, 0, 1, out=pixels)
        pixels *= 255
        np.rint(pixels, out=pixels)
        raster = pixels.astype(np.uint8)
        self.last_images = (("ct_radiograph_0deg", grayscale_png(radiograph)),
                            ("ct_axial_reconstruction", grayscale_png(raster)))
        # With 4096 byte-valued pixels the normalized moments and their difference
        # are exactly representable in float64, as is the variance in np.std.
        levels = pixels.ravel()
        mean = float(levels.sum()) / levels.size
        contrast = sqrt(float(levels @ levels) / levels.size - mean * mean) / 255
        details = {"voxel_mm": p.pixel_mm, "unsharpness_equivalent_mm": equivalent_resolution,
                   "angular_sampling_fraction": p.projections / views_target,
                   "feature_or_wall_cnr": cnr, "annular_artifact_index": artifact,
                   "starved_ray_fraction": dark, "incident_counts_per_bin": incident,
                   "image_rms_contrast": contrast, "scan_time_s": p.scan_seconds,
                   "scan_tube_load_mAs": p.dose_mAs, "flat_field_applied": self._flat is not None,
                   "beam_hardening_corrected": beam_hardening_correction}
        if reference is not None:
            local = (np.hypot(_XX, _YY) * p.pixel_mm < 0.72 * self._outer.radius) & (_XX * p.pixel_mm > -0.29)
            local &= np.hypot(_XX * p.pixel_mm - self._insert.x,
                              _YY * p.pixel_mm - self._insert.y) > 1.12 * self._insert.radius
            blank = self._fbp(reference, p.pixel_mm)
            residual = np.abs(frame[local] - blank[local])
            details["metal_streak_index"] = float(np.quantile(residual, 0.90)) / max(float(np.median(blank[local])), 0.001)
        self._scans[self._step] = result
        self._record((result, details))
        return details

    def _ct_measure(self, scan_step):
        if scan_step != int(scan_step) or scan_step not in self._scans:
            raise _Rejected("Specify a prior reconstruction's integer scan step.")
        return {"scan_step": int(scan_step), "findings": self._scans[scan_step]}

    def _stop(self):
        self._tube = self._emitting = False

    def _grade_fit(self, parameters, evidence):
        from .registry import estimates

        if not isinstance(parameters, dict) or parameters.keys() != set(_TASK_KEYS[self._family]):
            raise ValueError("Submit exactly the parameter keys from the task briefing.")
        if not evidence:
            raise ValueError("Cite a clean CT scan, not the advisory measurement tool.")
        if self._family == _WALL:
            values = estimates(parameters, {"wall_thickness_mm": (0.05, 8)})
            # Width is sampled at a quarter voxel; allow reports rounded by half that step.
            candidates = [(findings, reading) for findings, reading in evidence
                          if abs(values[0] - findings["wall_thickness_mm"]) <= reading["voxel_mm"] / 8]
        else:
            kind = parameters["feature_kind"]
            if kind not in ("pore", "inclusion"):
                raise ValueError("Feature kind must be pore or inclusion.")
            values = estimates({k: parameters[k] for k in _FEATURE_BOUNDS}, _FEATURE_BOUNDS)
            candidates = []
            for findings, reading in evidence:
                if findings.get("feature_kind") != kind:
                    continue
                diameter_tol = center_tol = 0.16
                if self._family == _SUBVOXEL:
                    # Round the fitted diameter to the nearest micrometre for reporting.
                    # Physical uncertainty is graded separately against the hidden geometry.
                    diameter_tol = 0.0005
                    center_tol = reading["voxel_mm"] / 2
                if (abs(values[0] - findings["feature_diameter_mm"]) <= diameter_tol
                        and abs(values[1] - findings["center_x_mm"]) <= center_tol
                        and abs(values[2] - findings["center_y_mm"]) <= center_tol):
                    candidates.append((findings, reading))
        if not candidates:
            if not any(findings for findings, _ in evidence):
                return 1.0, 0.0, False, {"resolved": False}
            raise ValueError("Reported values must match a cited quantitative reconstruction.")
        if self._family == _WALL:
            error = abs(values[0] / self._wall - 1)
            characteristic = self._wall
            correct_kind = True
        else:
            diameter, x, y = values
            characteristic = 2 * self._feature.radius
            diameter_error = abs(diameter / characteristic - 1)
            offset = sqrt((x - self._feature.x)**2 + (y - self._feature.y)**2)
            error = 0.78 * diameter_error + 0.22 * offset / characteristic
            correct_kind = kind == self._kind
        def quality(reading):
            samples = 1.72 if self._family == _SUBVOXEL else 4
            resolution = min(1.0, characteristic / (samples * reading["unsharpness_equivalent_mm"]))
            views = min(1.0, reading["angular_sampling_fraction"] / 0.93)
            signal = min(1.0, reading["feature_or_wall_cnr"] / 6)
            penalty = (0.36 * min(1.0, reading["annular_artifact_index"] * 3)
                       + min(0.35, 3 * reading["starved_ray_fraction"]))
            if self._family == _NEAR_METAL:
                penalty += min(0.65, 0.25 * reading["metal_streak_index"])
            return (0.52 * resolution + 0.31 * views + 0.17 * signal) * (1 - penalty)

        q = max(quality(reading) for _, reading in candidates)
        score = q * max(0.0, 1 - 0.8 * error) * (1.0 if correct_kind else 0.30)
        return error, score, correct_kind and error <= 0.20 and score >= 0.8, {"task_family": self._family,
                                                                               "acquisition_quality": q}


class IndustrialCTHard(IndustrialCT):
    domain = InstrumentDomain.INDUSTRIAL_CT_HARD
    generic_test_probe = (IMAGING_TRAIN_INDICES[domain.value].start, "ct_status", "_prepare_generic_test")
    generic_test_difficulties = ("hard",)
    _hard = True

    def reset(self, seed, difficulty="hard", faults=None, *, split="train"):
        if difficulty != "hard":
            raise ValueError("The named industrial CT hard tier requires hard difficulty.")
        return super().reset(seed, difficulty, faults, split=split)
