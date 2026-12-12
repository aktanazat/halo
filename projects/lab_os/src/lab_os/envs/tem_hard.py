"""Hard TEM tasks: mixed diffraction, lamella selection, stigmation and dose."""
from itertools import combinations
from math import atan, cos, hypot, pi, sin, sqrt

import numpy as np

from lab_os.protocol import InstrumentDomain

from .registry import _Rejected, _finite, choice, number, tool
from .tem import (
    PHASES, WAVELENGTH_NM, TEM, _DETECTOR_MM_PER_PX, _MAX_RADIUS_MM, _ctf_zeros,
    _SAED_SPACING_TOLERANCE, _rings, _saed_spacing_quality, _scattering_radius_mm, _unit,
)

HARD_FAMILIES = ("mixed_saed", "thickness_limited_fft", "astigmatic_thon", "dose_budget")
_SITES = ("edge", "middle", "core")
_MERGE_MM = 0.40
_SHELLS = 6
_THIN_LIMIT = 0.55
_ASTIG_LIMIT = 2.0
_ANGLES = (0, 45, 90, 135)


def _merge_close_radii(radii, resolution_mm):
    """Merge unresolved adjacent centroids with equal component weight."""
    groups = []
    for radius in sorted(radii):
        if not groups or radius - groups[-1][-1] >= resolution_mm:
            groups.append([])
        groups[-1].append(radius)
    return tuple(sum(g)/len(g) for g in groups)


class TEMHard(TEM):
    domain = InstrumentDomain.TEM_HARD
    image_observations = True
    generic_test_probe = (6521500, "tem_status", "_prepare_generic_test")
    generic_test_difficulties = ("standard",)
    train_families = HARD_FAMILIES
    briefing_families = dict(zip(HARD_FAMILIES, ("saed_rings", "lattice_fft", "hrtem_alignment", "low_dose"), strict=True))
    dose_target_snr = 4.7
    dose_target_fraction = 0.42
    tools = (*TEM.tools,
             tool("tem_survey_thickness", "Read low-loss log-ratio t/lambda at the three lamella sites, with target blanked."),
             tool("tem_select_site", "Select a lamella site while blanked. Verify the selected site before exposure.",
                  site=choice(*_SITES)),
             tool("tem_set_stigmator", "Set absolute stigmator corrections while blanked, in focus-equivalent nm.",
                  stigmator_x_nm=number(-36, 36), stigmator_y_nm=number(-36, 36)))

    def _reset_physics(self, profile):
        briefing = super()._reset_physics(profile)
        rng = self._rng
        self._site = self._site_thickness = None
        self._site_selected_at = None
        self._astig_bias = self._stig = (0.0, 0.0)
        if self._family == "mixed_saed":
            self._phases = tuple(combinations(PHASES, 2))[int(rng.integers(3))]
            briefing.update(
                goal="Identify both cubic phases in an overlapping SAED ring pattern.",
                submission="Submit phase_ids (two IDs) and mixed_ring_spacings_nm in increasing radius order. "
                           "Cite the resolved mixed ring acquisition.",
                analysis="The phases share a simulated isotropic lattice strain. Fit the allowed common scale along "
                         "with the phase pair. Model the six innermost allowed shells of each phase and project "
                         "R=L tan(2 asin(lambda/(2d))). Merge adjacent radii closer than the reported detector "
                         "resolution into their mean. Report each observed centroid as an effective d-spacing, "
                         "not a separate unresolved peak or a nominal catalog value.",
            )
        elif self._family == "thickness_limited_fft":
            self._site_thickness = dict(zip(_SITES, map(float, rng.uniform((24, 112, 200), (45, 160, 255))), strict=True))
            self._site = "core"
            self._thickness_nm = self._site_thickness[self._site]
            briefing.update(
                goal="Choose a sufficiently thin lamella site and measure lattice spacing from a bright-field FFT.",
                submission="Submit fringe_spacing_nm. Cite the blanked lamella survey taken before selecting "
                           "the imaged site and the clean bright-field acquisition.",
                analysis=f"Use tem_survey_thickness before selecting a site with t/lambda ≤ {_THIN_LIMIT:g}. "
                         "Check selection with tem_status. Estimate d = 1 / fft_peak_inv_nm from the clean image.",
            )
        elif self._family == "astigmatic_thon":
            angle, amplitude = rng.uniform(0, 2*pi), rng.uniform(13, 27)
            self._astig_bias = (float(amplitude*cos(angle)), float(amplitude*sin(angle)))
            briefing.update(
                goal="Correct twofold objective astigmatism from the Thon readout and confirm clean bright-field imaging.",
                submission="Submit defocus_nm and residual_astigmatism_nm (half the peak-to-peak directional defocus); "
                           "cite the corrected tem_ctf and matching bright-field steps.",
                analysis="The directional focus fit at angle phi is mean + X cos(2 phi) + Y sin(2 phi). "
                         "Estimate X=(f0-f90)/2 and Y=(f45-f135)/2. Subtract them from the current stigmator settings. "
                         f"Target residual hypot(X,Y) ≤ {_ASTIG_LIMIT:g} nm, near Scherzer. Re-run tem_ctf after readback.",
            )
        elif self._family == "dose_budget":
            self._dose_limit = float(rng.uniform(2.95, 3.30))
            briefing.update(
                goal="Preserve the sensitive specimen while collecting a qualifying bright-field image.",
                dose_damage_limit_e_per_A2=self._dose_limit,
                analysis=f"Target measured SNR ≥ {self.dose_target_snr:g} and total dose ≤ "
                         f"{100*self.dose_target_fraction:g}% of the damage limit. Use a matching blanked preview. "
                         "SNR scales with sqrt(exposure) at fixed current. Avoid spending dose on setup frames.",
                target_detector_snr=self.dose_target_snr,
                target_dose_limit_fraction=self.dose_target_fraction,
            )
        return briefing

    @property
    def _astig(self):
        return self._astig_bias[0] + self._stig[0], self._astig_bias[1] + self._stig[1]

    def _directional_defocus(self, cos2, sin2):
        x, y = self._astig
        return self._defocus + x*cos2 + y*sin2

    def _snapshot(self):
        result = super()._snapshot()
        if self._site is not None:
            result["site"] = self._site
        if self._family == "astigmatic_thon":
            result["stigmator_nm"] = self._stig
        return result

    def _tem_survey_thickness(self):
        if self._site_thickness is None:
            raise _Rejected("This holder does not expose a lamella site survey.")
        self._require_blanked()
        self._verify_write()
        self._guard_faults()
        self._spend(4)
        # Log-ratio of total to zero-loss intensity from the off-target survey calibration.
        self._record(("thickness_survey", self._step))
        return {"sites_t_over_lambda": {site: t/self._mfp_nm for site, t in self._site_thickness.items()}}

    def _tem_select_site(self, site):
        if self._site_thickness is None:
            raise _Rejected("This holder does not have selectable lamella sites.")
        self._require_blanked()
        self._verify_write()
        self._guard_faults()
        self._spend(3)
        self._site = site
        self._site_selected_at = self._step
        self._thickness_nm = self._site_thickness[site]
        self._pending.add("site")

    def _tem_set_stigmator(self, stigmator_x_nm, stigmator_y_nm):
        if self._family != "astigmatic_thon":
            raise _Rejected("Objective stigmation is not part of this work order.")
        self._require_blanked()
        self._verify_write()
        self._guard_faults()
        self._spend(4)
        self._stig = (stigmator_x_nm, stigmator_y_nm)
        self._pending.add("stigmator")

    def _tem_ctf(self):
        packet = super()._tem_ctf()
        if self._family == "astigmatic_thon":
            x, y = self._astig
            focuses = [self._defocus + delta for delta in (x, y, -x, -y)]
            packet["thon_fit_angles_deg"] = _ANGLES
            packet["thon_fit_defocus_nm"] = focuses
            packet["directional_first_zeros_inv_nm"] = [
                next(iter(_ctf_zeros(df, self._cs_mm*1e6)), None) for df in focuses]
            self._record(("thon", (self._trim, self._optics, self._stig)))
        return packet

    def _image_metrics(self, mode, dose):
        packet, evidence = super()._image_metrics(mode, dose)
        if self._family == "astigmatic_thon":
            evidence["state"] = (self._trim, self._optics, self._stig)
            evidence["astig_nm"] = hypot(*self._astig)
        elif self._family == "thickness_limited_fft":
            evidence["site_selected_at"] = self._site_selected_at
        return packet, evidence

    def _diffraction(self, mode, dose):
        if mode != "rings" or self._family != "mixed_saed":
            return super()._diffraction(mode, dose)
        length = self._camera_length
        radii = (_scattering_radius_mm(length, d*self._saed_scale)
                 for phase in self._phases for _, d in _rings(phase)[:_SHELLS])
        merged = _merge_close_radii((r for r in radii if r < _MAX_RADIUS_MM), _MERGE_MM)
        sigma_px = min(3.0, 0.25 / sqrt(dose))
        values = np.array(merged) / _DETECTOR_MM_PER_PX + self._rng.normal(0, sigma_px, len(merged))
        snr = self._snr(dose)
        packet = {"camera_constant_mm_nm": length * WAVELENGTH_NM, "camera_length_mm": length,
                  "detector_mm_per_px": _DETECTOR_MM_PER_PX, "detector_radius_limit_mm": _MAX_RADIUS_MM,
                  "merge_resolution_mm": _MERGE_MM, "shells_per_phase": _SHELLS, "detector_snr": snr,
                  "ring_radii_px": np.round(values, 2).tolist()}
        measured = tuple(WAVELENGTH_NM / (2*sin(0.5*atan(radius*_DETECTOR_MM_PER_PX/length)))
                         for radius in packet["ring_radii_px"])
        return packet, {"usable": len(measured) >= 7 and snr >= 3, "spacings": measured}

    def _thickness_quality(self, item):
        return _unit(1 - max(0, item["t_over_lambda"] - _THIN_LIMIT) / 0.70)

    def _grade_fit(self, parameters, evidence):
        if self._family == "mixed_saed":
            return self._grade_mixture(parameters, evidence)
        if self._family == "astigmatic_thon":
            return self._grade_stigmation(parameters, evidence)
        if self._family == "thickness_limited_fft":
            survey = next((step for mode, step in evidence if mode == "thickness_survey"), None)
            if survey is not None:
                qualified = [(mode, item) for mode, item in evidence if mode == "bright_field"
                             and item["site_selected_at"] is not None and survey < item["site_selected_at"]]
                if qualified:
                    return super()._grade_fit(parameters, qualified)
            error, score, _, details = super()._grade_fit(parameters, evidence)
            return error, min(score, 0.20), False, {**details, "missing_preselection_thickness_survey": True}
        return super()._grade_fit(parameters, evidence)

    def _grade_mixture(self, parameters, evidence):
        self._parameter_keys(parameters, "phase_ids", "mixed_ring_spacings_nm")
        ids, spacings = parameters["phase_ids"], parameters["mixed_ring_spacings_nm"]
        if (not isinstance(ids, list) or len(ids) != 2 or any(type(v) is not str or v not in PHASES for v in ids)
                or ids[0] == ids[1]):
            raise ValueError("Submit two distinct phase IDs from the cubic reference table.")
        if (not isinstance(spacings, list) or not 1 <= len(spacings) <= 12
                or any(not _finite(x) or not 0.02 <= x <= 1 for x in spacings)):
            raise ValueError("Submit finite effective d-spacings in increasing radius order.")
        lines = [v["spacings"] for mode, v in evidence if mode == "rings" and v["usable"]]
        if not lines:
            raise ValueError("Cite a clean, resolved mixed SAED acquisition.")
        matched = len(set(ids).intersection(self._phases))
        error = min((max(abs(d/d0 - 1) for d, d0 in zip(spacings, expected, strict=True))
                     for expected in lines if len(spacings) == len(expected)), default=float("inf"))
        quality = _saed_spacing_quality(error)
        accurate = error <= _SAED_SPACING_TOLERANCE
        score = quality * (0.55*matched/2 + 0.45)
        return sqrt(1-score), score, matched == 2 and accurate, {"matched_phases": matched}

    def _grade_stigmation(self, parameters, evidence):
        self._parameter_keys(parameters, "defocus_nm", "residual_astigmatism_nm")
        focus = self._parameter(parameters, "defocus_nm", -15000, 15000)
        residual = self._parameter(parameters, "residual_astigmatism_nm", 0, 120)
        readouts = {value for mode, value in evidence if mode == "thon"}
        frames = [v for mode, v in evidence if mode == "bright_field" and v["state"] in readouts]
        if not frames:
            raise ValueError("Cite both a clean Thon readout and a bright-field acquisition at matching settings.")
        results = []
        for frame in frames:
            astig = frame["astig_nm"]
            df_error = abs(frame["defocus"] - self._scherzer)
            report_error = max(abs(focus - frame["defocus"]), abs(residual - astig))
            image_quality = _unit(frame["detector_snr"]/4) * _unit(frame["coherent_transfer"]/0.33)
            report = _unit(1-max(0, report_error-2)/14)
            optics_score = (0.50*_unit(1-max(0, astig-_ASTIG_LIMIT)/24)
                            + 0.15*_unit(1-max(0, df_error-8)/25) + 0.15*image_quality)
            score = optics_score * (0.25 + 0.75 * report) + 0.20 * report
            converged = astig <= _ASTIG_LIMIT and df_error <= 8 and report_error <= 2 and image_quality >= 0.9
            results.append((score, converged, astig))
        score, converged, astig = max(results)
        return sqrt(1-score), score, converged, {"residual_astigmatism_nm": astig}
