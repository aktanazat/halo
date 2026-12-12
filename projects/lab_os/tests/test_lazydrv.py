"""The ten public simulator suites work without the optional M2D package."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

PUBLIC_FILES = (
    '__init__.py', 'halo_env.py', 'protocol.py', 'rewards.py',
    'envs/__init__.py', 'envs/registry.py', 'envs/campaign.py', 'envs/cstr.py',
    'envs/fib_sem.py', 'envs/imaging.py',
    'envs/hplc.py', 'envs/liquid_handler.py', 'envs/potentiostat.py', 'envs/ppms.py',
    'envs/sem.py', 'envs/sem_eds.py', 'envs/sem_hard.py', 'envs/sem_imaging.py',
    'envs/tem.py', 'envs/tem_hard.py', 'envs/tem_raster.py',
    'envs/xrd.py', 'envs/xrd_analysis.py', 
    'screencheck/__init__.py', 'screencheck/dataset.py', 'screencheck/env.py', 'screencheck/gui_renderer.py',
)

PROBE = r"""
from importlib.abc import MetaPathFinder
from pathlib import Path
import math
import sys

root = Path(sys.argv[1])
source = root / 'lab_os'
assert not (source / 'drivers').exists()
sys.path.insert(0, str(root))

class DenyDrivers(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'lab_os.drivers' or fullname.startswith('lab_os.drivers.'):
            raise AssertionError(f'unexpected optional driver import: {fullname}')

sys.meta_path.insert(0, DenyDrivers())
from lab_os import halo_env as lab

assert Path(lab.__file__).resolve() == source / 'halo_env.py'
suites = ('hplc', 'ppms', 'potentiostat', 'screencheck', 'cstr', 'xrd',
          'liquid_handler', 'campaign', 'sem', 'tem')
for suite in suites:
    index = {
        'campaign': next(iter(lab.SFT_INDICES)),
        'sem': min(lab.SEM_TRAIN_INDICES),
        'tem': lab.TEM_TRAIN_SEEDS.start,
    }.get(suite, 0)
    seed = lab.split_seed('train', index)
    assert 0 <= seed < 10_000_000 and not 6_520_000 <= seed < 6_520_300
    # CSTR has no training corpus; use its eval selector on a numeric TRAIN seed.
    selector = 'eval' if suite == 'cstr' else 'train'
    task = lab.LabTask(suite, seed, difficulty='standard', split=selector, faults=None, tem_images=False)
    assert task.domain == suite and task.briefing, suite
    action, args = ('abort_with_reason', {'reason': 'model-free import test'}) if suite == 'screencheck' else ('submit_result', {})
    assert action in task.tool_names, suite
    step = task.call(action, args)
    assert isinstance(step, dict) and task.done, suite
    assert math.isfinite(task.finish()['task_score']), suite
assert not any(n == 'lab_os.drivers' or n.startswith('lab_os.drivers.') for n in sys.modules)
assert not (source / 'drivers').exists()
"""


def test_public_suites_without_drivers(tmp_path):
    source = Path(__file__).resolve().parents[1] / 'src' / 'lab_os'
    root = tmp_path.resolve() / 'src'
    for relative in PUBLIC_FILES:
        dest = root / 'lab_os' / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, dest)
    proc = subprocess.run(
        [sys.executable, '-I', '-B', '-c', PROBE, str(root)], cwd=tmp_path,
        env={**os.environ, 'LAB_OS_XRD_BACKEND': 'bragg'}, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
