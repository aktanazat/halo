"""Episode grade v2 and its frozen nominal physics priors."""

from math import exp

import numpy as np

_TRIP_CAP = 0.30
_BLOCK_COST = 0.02
_PRICED_BLOCK_LIMIT = 5


def nominal_prior(domain, briefing):
    """Fixed guesses; use no seed, acquisition, hidden state, or score feedback."""
    if domain == "hplc":
        strength = np.linspace(6, 9, briefing["analyte_count"])
        return {"analytes": [{"k_w": exp(0.4 * s + 0.5 + 0.3 * i), "S": float(s),
                              "concentration_uM": 6.0} for i, s in enumerate(strength)]}
    if domain == "ppms":
        return {"T_c_K": 12.0, "B_c0_T": 4.5, "alpha": 1.85}
    if domain == "potentiostat":
        return {"k0_m_s": 1.5e-4, "alpha": 0.5, "D_m2_s": 8e-10,
                "Rs_ohm": 65.0, "Cdl_F": 9e-6}
    if domain == "cstr":
        return {"k0_s_inv": 0.017 * exp(72_000 / (8.314462618 * 350)), "Ea_J_mol": 72_000.0,
                "dH_J_mol": -80_000.0}
    raise ValueError(f"No nominal physics prior for {domain!r}.")


def grade_v2(task_score, prior_score, *, damage, tripped):
    """Award same-evidence improvement only; cap task credit after a physical trip."""
    if damage or prior_score is None or task_score <= prior_score:
        return 0.0
    improvement = (task_score - prior_score) / (1.0 - prior_score)
    return min(_TRIP_CAP if tripped else 1.0, improvement)


def blocked_action_penalty(blocked):
    """Price each typed gate refusal, up to the episode limit, even without task credit."""
    return -_BLOCK_COST * min(blocked, _PRICED_BLOCK_LIMIT)
