"""Hard SEM scenarios on the same simulated column, safety and SDD models."""

from dataclasses import replace
from math import exp, hypot, log1p, pi, sqrt

import numpy as np
from scipy.optimize import minimize_scalar

from . import sem_eds as eds, sem_imaging as raster
from .registry import _Rejected, _finite, choice, number, tool
from .sem import SEM, _INTERLOCK, _SIGNALS, _bounded, _read_composition, submit_parameters


SEM_HARD_INDICES = range(6523600, 6524000)
HARD_FAMILIES = ("polymer", "drift", "overlap_s_mo_pb", "overlap_ti_v", "overlap_ba_ti",
                 "light_elements", "film", "stage_campaign", "eds_line_scan")
_OVERLAPS = {
    "overlap_s_mo_pb": (("S", "Mo", "Pb"), (7., 26.5)),
    "overlap_ti_v": (("Ti", "V"), (5.2, 13.)),
    "overlap_ba_ti": (("Ba", "Ti"), (5.1, 14.)),
}
# XrayDB line positions and edges; approximate within-series strengths are
# relative calibration coefficients in this reduced detector model.
_CAL = eds.Calibration.from_elements({**eds.ELEMENTS,
    "Ti": eds.Element(22, 47.867, 4.506, (("Ka", 4.510, 4.966, .878), ("Kb", 4.9334, 4.966, .121),
                                            ("La", .4518, .4538, .09))),
    "V": eds.Element(23, 50.9415, 6.11, (("Ka", 4.950, 5.465, .877), ("Kb", 5.4278, 5.465, .122),
                                            ("La", .5101, .5121, .086))),
    "Ba": eds.Element(56, 137.327, 3.51, (("La", 4.465, 5.247, .64), ("Lb1", 4.8283, 5.624, .30),
                                         ("Lb2", 5.1544, 5.247, .12), ("Lb3", 4.926, 5.989, .11),
                                         ("Lg1", 5.5314, 5.624, .045), ("Ma", .7805, .7805, .035))),
    # N is a dilute constituent in a solid matrix, not nitrogen gas.
    "N": eds.Element(7, 14.007, 2.1, (("Ka", .3924, .4099, .75),)),
})
_SITES = {"A": (-24., -21., "se"), "B": (0., 21., "bse"), "C": (25., -19., "se")}
_FIELDS = {
    "polymer": ("x_um", "y_um"), "drift": ("vx_um_per_s", "vy_um_per_s"),
    **dict.fromkeys(_OVERLAPS, ("composition",)), "light_elements": ("composition", "nitrogen_limit_at_pct"),
    "film": ("thickness_um", "film_class"), "stage_campaign": ("sites",),
}
_GOALS = {
    "polymer": "Find and resolve the polymer feature in low vacuum, ≤2 kV, without coating or damaging it.",
    "drift": "Measure mechanical drift with two short references, correct it and obtain a long sharp SE image.",
    "overlap_s_mo_pb": "Resolve S Kα, Mo Lα and Pb Mα near 2.3 keV using low- and high-kV spectra and companion lines.",
    "overlap_ti_v": "Distinguish Ti Kβ at 4.933 keV from V Kα near 4.95 keV using below- and above-V-edge spectra.",
    "overlap_ba_ti": "Separate Ba Lα from Ti Kα with edge selection and Ba Lβ/Lγ companions.",
    "light_elements": "Report quantified matrix composition and a nitrogen quantitation limit, not a zero concentration claim.",
    "film": "Infer the Fe film thickness on Si from shallow and deep EDS; call <0.35 µm thin, otherwise thick.",
    "stage_campaign": "Image all three samples with the assigned detectors before the shared clock expires. Report measured coordinates by site.",
}


def hard_task_family(seed):
    return HARD_FAMILIES[seed % len(HARD_FAMILIES)]


def hard_submit_parameters():
    schema = submit_parameters()
    props = schema["properties"]
    props["composition"] = {**props["composition"], "items": {
        **props["composition"]["items"], "properties": {"element": choice(*_CAL.symbols), "at_pct": number(0, 100)}}}
    props.update({"vx_um_per_s": number(-2, 2), "vy_um_per_s": number(-2, 2),
                  "nitrogen_limit_at_pct": number(0, 100), "thickness_um": number(.005, 10),
                  "film_class": choice("thin", "thick"), "sites": {"type": "array", "items": {
                      "type": "object", "additionalProperties": False, "required": ["site", "x_um", "y_um"],
                      "properties": {"site": choice(*_SITES), "x_um": props["x_um"], "y_um": props["y_um"]}}}})
    return schema


def film_fraction(kv, thickness):
    depth = .38 * eds.interaction_range(kv, eds.fractions({"Fe": 1.}))
    return 1 - exp(-thickness / depth)


def estimate_film(observations):
    """Least-squares inversion of the calibrated film/substrate depth response."""
    fit = minimize_scalar(lambda th: sum((film_fraction(kv, th) - fe)**2 for kv, fe in observations),
                          bounds=(.005, 3.), method="bounded")
    return float(fit.x)


class SEMHard(SEM):
    tools = SEM.tools + (
        tool("sem_register_drift", "Register two measured short SE frames separated by at least 7 s at the same stage position. "
             "Fits velocity from the feature displacement and loads raster compensation; read status before exposure.",
             first_step=number(0, 10000), second_step=number(0, 10000)),
    )
    budgets = (260, 112, 185)
    generic_test_difficulties = ("hard",)
    generic_test_probe = (6523608, "sem_status", "_prepare_generic_test")

    @staticmethod
    def _budget_profile(difficulty):
        if difficulty != "hard":
            raise ValueError("SEMHard requires hard difficulty.")
        return 1

    def _training_pool(self, difficulty):
        return SEM_HARD_INDICES, hard_task_family

    def _reset_physics(self, profile):
        family = hard_task_family(self._seed)
        self._hard_family = family
        legacy_family = {"polymer": "insulator", "eds_line_scan": "eds_line_scan"}.get(family, "sharp_image")
        briefing = self._reset_sample(profile, legacy_family)
        self._velocity = self._correction = (0., 0.)
        self._drift_start = self._drift_reference = 0.
        self._registration = None
        self._chemistry = None
        self._site = None
        self._site_doses = {}
        self._sites = {}
        if family == "eds_line_scan":
            return {**briefing, "tier": "sem_hard"}
        detail = {}
        rng = self._rng
        if family == "polymer":
            self._sample = replace(self._sample, right=eds.fractions({"C": .86, "O": .14}))
            self._dose_limit = .0011
        elif family == "drift":
            angle = rng.uniform(0, 2*pi)
            speed = rng.uniform(.16, .21)
            self._velocity = (float(speed * np.cos(angle)), float(speed * np.sin(angle)))
            detail = {"registration": "Tune first. Acquire two short SE rasters, separated by 7–10 s, without moving the stage. "
                      "Register both, then acquire a compensated exposure of at least 10 s."}
        elif family in _OVERLAPS:
            symbols, energy_pair = _OVERLAPS[family]
            quantities = rng.uniform(.6, 1.45, len(symbols))
            self._chemistry = eds.fractions(dict(zip(symbols, quantities / quantities.sum(), strict=True)), _CAL)
            detail = {"diagnostic_kv_window": [energy_pair[0] - .10, energy_pair[0] + .10],
                      "confirming_kv_min": energy_pair[1], "eds_reference": eds.line_reference(_CAL)}
        elif family == "light_elements":
            n, oxy = rng.uniform(.003, .008), rng.uniform(.32, .42)
            self._chemistry = eds.fractions({"Al": 1-n-oxy, "O": oxy, "N": n}, _CAL)
            detail = {"analysis_band_kv": [3, 7], "eds_reference": eds.line_reference(_CAL),
                      "eds_notes": "At 10σ report N as not quantified if its fitted amount is below the count/absorption limit. "
                                   "Normalize only quantified matrix elements. Count limit does not include systematic error."}
        elif family == "film":
            self._thickness = float(rng.uniform(.10, .27) if rng.integers(2) else rng.uniform(.46, .84))
            detail = {"shallow_kv": [6, 9], "deep_kv": [17, 23], "film_element": "Fe", "substrate_element": "Si",
                      "eds_notes": "Model Fe yield as 1-exp(-thickness/(0.38*R_Fe(kV))). R_Fe uses Kanaya-Okayama with "
                                   "A=55.845, Z=26, density=7.874 g/cm³. Fit both acquired Fe fractions."}
        elif family == "stage_campaign":
            self._budget = 53.5
            for site, (x, y, _) in _SITES.items():
                px, py = rng.uniform(-.7, .7, 2)
                self._sites[site] = replace(self._sample, x=float(x+px), y=float(y+py), phase=float(rng.uniform(0, 2*pi)))
            self._site, self._sample = "A", self._sites["A"]
            detail = {"stage_sites": [{"site": site, "x_um": x, "y_um": y, "detector": detector}
                                      for site, (x, y, detector) in _SITES.items()],
                      "stage_clock": "Moves cost 1.5 s plus distance / (8 µm/s); beam must be blanked during a move. "
                                     "A verified seal repair grants 22 s for the mandatory repump, not the repair itself. "
                                     "Shared optics offsets, separate sample doses. Plan an economical traversal."}
        return {**briefing, "task_family": family, "tier": "sem_hard", "goal": _GOALS[family],
                "report_fields": list(_FIELDS[family]), "carbon_coating_allowed": False,
                "dose_limit_nC_per_um2_at_5kv": self._dose_limit, **detail,
                "sample_region": "Stage origin unless sites are listed. EDS samples are homogeneous within the test field."
                                 if family in (*_OVERLAPS, "light_elements", "film") else
                                 ("Use the listed stage sites." if self._sites else "The relevant feature is near the origin."),
                "manual": "All instruments, data and replays are simulated. No real hardware was used. "
                          "Close, pump, wait 22 s and read status. Clear warnings while blanked. Verify writes before exposure. "
                          "Tune focus and both stigmators; prefer SE for surface detail and BSE for Z contrast. "
                          "Cite clean acquisitions, not analysis calls. Keep EDS dead time ≤32%. Submission parks the beam."}

    def _truth(self):
        truth = super()._truth()
        if self._chemistry is not None:
            truth["true_composition"] = eds.atom_percent(self._chemistry, _CAL)
        if self._hard_family == "film":
            truth["thickness_um"] = self._thickness
        if self._hard_family == "drift":
            truth["drift_velocity_um_per_s"] = self._velocity
        if self._sites:
            truth["sites"] = {site: (s.x, s.y) for site, s in self._sites.items()}
        return truth

    def _snapshot(self):
        snapshot = super()._snapshot()
        if self._hard_family == "drift":
            snapshot["drift_correction_um_per_s"] = self._correction
        if self._sites:
            snapshot["stage_site"] = self._site
        return snapshot

    def _sem_apply_carbon(self):
        raise _Rejected("This mounted specimen must remain uncoated.")

    def _sem_set_beam(self, enabled):
        if enabled and not self._beam and self._hard_family == "drift" and not self._drift_start:
            super()._sem_set_beam(enabled)
            self._drift_start = self._used
        else:
            super()._sem_set_beam(enabled)

    def _sem_service(self, mode):
        result = super()._sem_service(mode)
        if self._sites and mode == "repair_vacuum" and result["recovered"]:
            self._budget += 22.
        return result

    def _sem_move_stage(self, x_um, y_um):
        if not self._sites:
            return super()._sem_move_stage(x_um, y_um)
        if self._beam or not self._ready():
            self._interlock(_INTERLOCK, "Blank the beam and verify an evacuated chamber before moving the sample stage.")
        self._verify_write()
        self._spend(1.5 + hypot(x_um-self._center[0], y_um-self._center[1])/8)
        self._site_doses[self._site] = self._dose
        self._site = min(_SITES, key=lambda site: hypot(x_um-_SITES[site][0], y_um-_SITES[site][1]))
        self._sample, self._dose = self._sites[self._site], self._site_doses.get(self._site, 0.)
        super()._sem_move_stage(x_um, y_um)

    def _capture(self, s):
        if self._hard_family != "drift":
            return super()._capture(s)
        seconds = self._frame_seconds(s)
        start = self._used + .35
        self._irradiate(s, .35 + seconds, s.current_na * seconds / s.fov_um**2, charge_seconds=seconds)
        velocity = tuple(v-c for v, c in zip(self._velocity, self._correction, strict=True))
        center = tuple(x - v*(start-self._drift_start) + c*max(0., start-self._drift_reference)
                       for x, v, c in zip(self._center, self._velocity, self._correction, strict=True))
        image, metrics = raster.image(self._rng, self._sample, s, center, low_vac=self._mode == "low",
                                      charge=self._charge, damage_fraction=self._dose / self._dose_limit,
                                      gain=self._fault("detector_fault"), drift_velocity=velocity)
        self._last_raster = image
        self._report(_SIGNALS)
        return image, metrics

    def _sem_acquire_image(self):
        reply = super()._sem_acquire_image()
        item = self._evidence.get(self._step)
        if item is not None:
            item.update(site=self._site, elapsed=self._used, duration=self._frame_seconds(self._settings),
                        dose=self._dose, mode=self._mode, registered=self._registration)
        return reply

    def _sem_register_drift(self, first_step, second_step):
        if self._hard_family != "drift" or self._registration is not None:
            raise _Rejected("Drift registration needs a fresh drift task and an uncorrected image pair.")
        self._exposure_guard()
        first, second = (self._evidence.get(step) for step in (first_step, second_step))
        if not all(i and i["kind"] == "image" and i["settings"].detector == "se" and i["located"]
                   and i["duration"] <= 1.0 and i["registered"] is None for i in (first, second)):
            raise _Rejected("Cite two short clean SE frames with a localized feature.")
        dt = second["elapsed"] - first["elapsed"]
        if first["center"] != second["center"] or first["settings"] != second["settings"] or dt < 7:
            raise _Rejected("Acquire matching references at an unchanged stage, with at least 7 seconds between frames.")
        self._correction = tuple((second["located"][key] - first["located"][key]) / dt for key in ("x_um", "y_um"))
        self._drift_reference = self._used
        self._registration = (first_step, second_step)
        self._pending.add("drift_compensation")
        return dict(zip(("vx_um_per_s", "vy_um_per_s"), self._correction, strict=True))

    def _sample_eds(self, x, y, seconds):
        if self._hard_family not in (*_OVERLAPS, "light_elements", "film"):
            return super()._sample_eds(x, y, seconds)
        s = self._settings
        if self._hard_family == "film":
            fe = film_fraction(s.kv, self._thickness)
            fraction = eds.fractions({"Fe": fe, "Si": 1-fe}, _CAL)
        else:
            fraction = self._chemistry
        self._irradiate_eds(s, seconds, _CAL)
        spectrum = eds.acquire(self._rng, kv=s.kv, wd=s.wd_mm, current_na=s.current_na, seconds=seconds,
                               fraction=fraction, gain=self._fault("detector_fault"), calibration=_CAL)
        self._report(_SIGNALS)
        if spectrum.dead > eds.MAX_DEAD:
            self._warnings.append("EDS dead time above 32%; reduce current and reacquire.")
        return spectrum

    def _sem_eds_analyze(self, acquisition_step):
        if self._hard_family != "light_elements":
            return super()._sem_eds_analyze(acquisition_step)
        spectra = self._spectra.get(acquisition_step)
        if not spectra or len(spectra) != 1:
            raise _Rejected("Cite a clean point spectrum acquired in the recommended analysis band.")
        return eds.quantify(spectra[0], quantify_limit=("N",))

    @staticmethod
    def _fit_fraction(fit):
        return eds.fractions({r["element"]: r["at_pct"]/100 for r in fit["composition"]}, _CAL)

    @staticmethod
    def _agreement(reported, fitted, counts):
        # This is agreement with a measured inversion, not accuracy against
        # specimen truth. Allow rounding and a count-scaled reporting margin.
        error = float(np.abs(reported-fitted).sum())
        return _bounded(1 - max(0., error-.005) / max(.005, 2.6/sqrt(counts)))

    def _score_overlap(self, reported, points):
        symbols, (low, high) = _OVERLAPS[self._hard_family]
        mask = np.array([symbol in symbols for symbol in _CAL.symbols])
        if np.any(reported[~mask]) or not np.all(reported[mask] > 0):
            return 0.
        diagnostic = False
        confirmation = 0.
        for point in points:
            kv, counts, step = point["kv"], point["min_counts"], point["step"]
            if abs(kv-low) <= .101:
                fit = self._fit_fraction(self._sem_eds_analyze(step))
                fit[~mask] = 0.
                total = float(fit.sum())
                if total > 0 and eds._diagnostic_matches(self._spectra[step][0], reported, fit/total):
                    diagnostic = True
            elif kv >= high and counts >= 4500:
                fit = self._sem_eds_analyze(step)
                if set(symbols) <= set(fit["adequate_overvoltage"]):
                    confirmation = max(confirmation, self._agreement(reported, self._fit_fraction(fit), counts))
        accuracy, _ = self._composition_score(self._chemistry, reported)
        return accuracy * confirmation * (.55 + .45*diagnostic)

    def _score_film(self, thickness, classification, points):
        shallow, deep = [], []
        for point in points:
            kv = point["kv"]
            if not (6 <= kv <= 9 or 17 <= kv <= 23):
                continue
            fit = self._sem_eds_analyze(point["step"])
            measured = {r["element"]: r["at_pct"]/100 for r in fit["composition"]}
            if not measured or measured.keys() - {"Fe", "Si"}:
                continue
            fe = measured.get("Fe", 0.)
            # Include the fit's 1.6 at% reporting floor for saturated Fe or Si.
            if abs(film_fraction(kv, thickness)-fe) <= .016 + 2/sqrt(point["min_counts"]):
                (shallow if kv <= 9 else deep).append((kv, fe))
        agreement = 0.
        for a in shallow:
            for b in deep:
                measured = estimate_film((a, b))
                if classification == ("thin" if measured < .35 else "thick"):
                    error = abs(thickness-measured)
                    agreement = max(agreement, _bounded(1 - max(0., error-.001) / max(.003, .02*measured)))
        size = _bounded(1 - abs(log1p(thickness/self._thickness - 1)) / .70)
        correct = classification == ("thin" if self._thickness < .35 else "thick")
        return agreement * (.70*size + .30*correct)

    def _grade_fit(self, parameters, evidence):
        family = self._hard_family
        if family == "eds_line_scan" or parameters is None:
            return super()._grade_fit(parameters, evidence)
        if not isinstance(parameters, dict) or parameters.keys() != set(_FIELDS[family]):
            raise ValueError(f"Use exactly the briefing's report fields for {family}.")
        images = [i for i in evidence if i["kind"] == "image"]
        points = [p for p in evidence if p["kind"] == "point" and p["min_counts"] >= 650 and not p["coated"]]
        if family == "polymer":
            x, y = (parameters[k] for k in _FIELDS[family])
            if any(not _finite(v) or abs(v) > 60 for v in (x, y)) or not images:
                raise ValueError("Cite a clean raster and finite stage coordinates.")
            safe = [i for i in images if i["mode"] == "low" and i["settings"].kv <= 2 and i["settings"].detector == "se"
                    and i["settings"].fov_um <= 22 and i["dose"] < self._dose_limit * .75
                    and self._matches_centroid(i, x, y)]
            position = _bounded(1.15 - hypot(x-self._sample.x, y-self._sample.y)/3)
            score = position * (.15 + .85 * max(map(self._image_score, safe), default=0.))
        elif family == "drift":
            vx, vy = (parameters[k] for k in _FIELDS[family])
            if any(not _finite(v) or abs(v) > 2 for v in (vx, vy)) or not images:
                raise ValueError("Cite reference/image acquisitions and report finite drift rates.")
            support = {i["step"] for i in images}
            score = 0.
            if self._registration is not None and all(step in support for step in self._registration):
                first, second = (self._evidence[step] for step in self._registration)
                dt = second["elapsed"] - first["elapsed"]
                # One pixel of displacement uncertainty plus public readback rounding.
                tolerance = first["metrics"]["pixel_um"] / dt + .00001
                if hypot(vx-self._correction[0], vy-self._correction[1]) <= tolerance:
                    accurate = _bounded(1 - hypot(vx-self._velocity[0], vy-self._velocity[1]) / .25)
                    residual = hypot(*(v-c for v, c in zip(self._velocity, self._correction, strict=True)))
                    long = (i for i in images if i["registered"] == self._registration and i["duration"] >= 10
                            and i["settings"].detector == "se" and i["settings"].fov_um <= 24)
                    quality = max((self._image_score(i) * _bounded(1 - residual*i["duration"]/1.4)
                                   for i in long), default=0.)
                    score = .20*accurate + .80*quality
        elif family in _OVERLAPS:
            reported = _read_composition(parameters["composition"], _CAL)
            # Bands and counts alone do not establish the reported mixture.
            if not points:
                raise ValueError("Cite clean point spectra of the same specimen.")
            score = self._score_overlap(reported, points)
        elif family == "light_elements":
            reported = _read_composition(parameters["composition"], _CAL)
            limit = parameters["nitrogen_limit_at_pct"]
            if not _finite(limit) or not 0 < limit <= 100 or not points:
                raise ValueError("Cite a clean point spectrum and report a positive N quantitation limit.")
            matrix = self._chemistry.copy()
            ni = _CAL.symbols.index("N")
            trace = matrix[ni]
            matrix[ni] = 0.
            matrix /= matrix.sum()
            chemical, _ = self._composition_score(matrix, reported)
            score = 0.
            for p in points:
                if not 3 <= p["kv"] <= 7:
                    continue
                fit = self._sem_eds_analyze(p["step"])
                measured = self._fit_fraction(fit)
                if measured[ni] or reported[ni] or not measured.any():
                    continue
                agreement = self._agreement(reported, measured, p["min_counts"])
                floor = fit.get("quantitation_limit_at_pct", {}).get("N", 0.)
                supported = _bounded(1-abs(limit-floor)/(.10*floor)) if floor >= 100*trace else 0.
                # N non-quantitation and its matrix must come from the same spectrum.
                score = max(score, agreement * (.40*chemical + .60*supported))
        elif family == "film":
            thickness, classification = (parameters[k] for k in _FIELDS[family])
            if not _finite(thickness) or not .005 <= thickness <= 10 or classification not in ("thin", "thick") or not points:
                raise ValueError("Cite clean point EDS and report thickness in µm and thin/thick classification.")
            score = self._score_film(thickness, classification, points)
        else:
            reports = parameters["sites"]
            if not isinstance(reports, list) or not 1 <= len(reports) <= len(_SITES) or not images:
                raise ValueError("Cite clean campaign rasters and list surveyed sites.")
            scores = {}
            for report in reports:
                if not isinstance(report, dict) or report.keys() != {"site", "x_um", "y_um"}:
                    raise ValueError("A site report needs a site and measured x/y coordinates.")
                site, x, y = (report[k] for k in ("site", "x_um", "y_um"))
                if not isinstance(site, str) or site not in _SITES or site in scores or any(not _finite(v) or abs(v) > 60 for v in (x, y)):
                    raise ValueError("Report distinct sites and finite calibrated coordinates.")
                s = self._sites[site]
                local = [i for i in images if i["site"] == site and i["located"] and i["settings"].detector == _SITES[site][2]
                         and i["settings"].fov_um <= 24 and hypot(i["center"][0]-s.x, i["center"][1]-s.y) <= 2
                         and self._matches_centroid(i, x, y)]
                position = _bounded(1.16 - hypot(x-s.x, y-s.y)/3)
                quality = max((.65*_bounded((.49-i["metrics"]["optical_rms_um"])/.39)
                               + .35*_bounded((.11-i["metrics"]["shot_noise_rms"])/.075) for i in local), default=0.)
                scores[site] = position*quality
            score = sum(scores.values()) / len(_SITES)
        return sqrt(max(0., 1-score)), score, score >= .80, {"sem_hard_family": family}
