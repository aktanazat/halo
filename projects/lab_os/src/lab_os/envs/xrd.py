"""Stub: the powder diffractometer environment is not part of this build.

The six scored suites (HPLC, PPMS, potentiostat, CSTR, Manual2Driver, ScreenCheck) never construct it.
All instruments, data and replays are simulated. No real hardware was used.
"""

PHASES = ("si", "nacl", "alpha_al2o3", "rutile_tio2", "anatase_tio2")


class XRD:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("The XRD environment is not included in this build.")
