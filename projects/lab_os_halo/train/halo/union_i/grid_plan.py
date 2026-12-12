"""Single-cell replacement for the earlier cloud grid controller.

All instruments, data and replays are simulated. No real hardware was used.
"""

from exposures import wire

GPU_NAME = 'A100'
LABEL = 'A100'
V126 = dict(max_length=40960)
