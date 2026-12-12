"""Optional probe failures must not affect completed training or its artifacts."""

import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups and shell")
def test_probe_timeout_and_exception_leave_smoke_success_and_adapter(tmp_path):
    halo = Path(__file__).resolve().parents[1]
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    scripts = tmp_path / "train/halo"
    scripts.mkdir(parents=True)
    (scripts / "launch.sh").write_text(
        "#!/bin/sh\necho training-finished\necho training-cpath=$CPATH\n"
    )
    (fake_bin / "nvidia-smi").write_text("#!/bin/sh\nexec sleep 30\n")
    (fake_bin / "date").write_text(
        "#!/bin/sh\n"
        f"if [ -f {shlex.quote(str(tmp_path / 'clock'))} ]; then echo 2939; "
        f"else touch {shlex.quote(str(tmp_path / 'clock'))}; echo 0; fi\n"
    )
    fake_python = fake_bin / "python"
    python = shlex.quote(sys.executable)
    wrapper = shlex.quote(str(halo / "bounded_probe.py"))
    exception = shlex.quote(
        "import os; print('probe-cpath=' + os.environ['CPATH']); "
        "raise RuntimeError('uncaught probe exception')"
    )
    fake_python.write_text(
        "#!/bin/sh\n"
        'case "$1" in\n'
        "  -c) exit 0 ;;\n"
        "  */halo_source.py) echo /verified/halo-src ;;\n"
        '  */preflight.py) export CPATH=/verified/cuda/include; shift 2; exec "$@" ;;\n'
        "  */publish_adapter.py)\n"
        "    mkdir -p runpod-output/adapter &&\n"
        "    printf 'completed adapter' >runpod-output/adapter/adapter_model.safetensors ;;\n"
        "  */bounded_probe.py)\n"
        "    shift\n"
        '    [ "$1 $2 $3" = "--max-seconds 1 --" ] || exit 2\n'
        '    if [ "$5" = train/halo/expert_merge_probe.py ]; then\n'
        '      shift 2; set -- --max-seconds 0.12 "$@"\n'
        "    fi\n"
        f'    exec {python} {wrapper} "$@" ;;\n'
        f"  */smoke_export.py) exec {python} -c {exception} ;;\n"
        "  */expert_merge_probe.py) sleep 30 & echo 'expert descendant started'; wait ;;\n"
        "  *) exit 1 ;;\n"
        "esac\n"
    )
    for path in fake_bin.iterdir():
        path.chmod(0o755)
    env = {**os.environ, "PATH": str(fake_bin) + os.pathsep + os.environ["PATH"]}
    result = subprocess.run(
        ["sh", str(halo / "smoke.sh"), "--image-env-ready"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=12,
        check=False,
    )
    assert result.returncode == 0
    assert "training-finished" in result.stdout
    assert "training-cpath=/verified/cuda/include" in result.stdout
    assert "probe-cpath=/verified/cuda/include" in result.stdout
    assert "uncaught probe exception" in result.stderr
    assert "expert descendant started" in result.stdout
    assert "external deadline expired" in result.stdout
    adapter = tmp_path / "runpod-output/adapter/adapter_model.safetensors"
    assert adapter.read_bytes() == b"completed adapter"
