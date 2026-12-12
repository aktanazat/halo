import datetime as dt
import importlib.util
import sys
import types
from pathlib import Path

import pytest

HALO = Path(__file__).resolve().parents[1]


def load_live_loss():
    # live_loss imports its sibling halo_source by name, as it does when launched as a script.
    sys.path.insert(0, str(HALO))
    try:
        spec = importlib.util.spec_from_file_location("live_loss_under_test", HALO / "live_loss.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(HALO))
    return module


live_loss = load_live_loss()


@pytest.fixture
def fake_transformers(monkeypatch):
    transformers = types.ModuleType("transformers")
    trainer = types.ModuleType("transformers.trainer")

    class TrainerCallback:
        pass

    transformers.TrainerCallback = TrainerCallback
    transformers.trainer = trainer
    trainer.DEFAULT_CALLBACKS = []
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "transformers.trainer", trainer)
    return trainer


def state(step, *, main=True):
    return types.SimpleNamespace(global_step=step, is_world_process_zero=main)


def test_timestamp_is_utc_with_milliseconds():
    moment = dt.datetime(2026, 12, 2, 18, 30, 1, 123000, tzinfo=dt.UTC)
    assert live_loss.timestamp(moment) == "2026-12-02T18:30:01.123Z"


def test_loss_log_exists_with_header_and_grows_atomically(tmp_path):
    path = tmp_path / "out" / "loss.csv"
    log = live_loss.LossLog(path)
    assert path.read_text() == "step,loss,lr,time\n"
    log.append(1, 2.5, 5e-05, "2026-12-02T18:30:01.123Z")
    log.append(1, 2.0, 5e-05, "2026-12-02T18:30:02.000Z")
    log.append(2, float("nan"), 0.0, "2026-12-02T18:30:03.000Z")
    assert path.read_text().splitlines() == [
        "step,loss,lr,time",
        "1,2.5,5e-05,2026-12-02T18:30:01.123Z",
        "1,2.0,5e-05,2026-12-02T18:30:02.000Z",
        "2,nan,0.0,2026-12-02T18:30:03.000Z",
    ]
    assert not path.with_name("loss.csv.tmp").exists()
    with pytest.raises(ValueError):
        log.append(1, 1.0, 1.0, "2026-12-02T18:30:04.000Z")
    with pytest.raises(FileExistsError):
        live_loss.LossLog(path)


def test_callback_records_train_logs_on_rank_zero_only(tmp_path, fake_transformers):
    path = tmp_path / "loss.csv"
    live_loss.install(live_loss.LossLog(path))
    (callback_class,) = fake_transformers.DEFAULT_CALLBACKS
    callback = callback_class()
    train = {"loss": 1.5, "learning_rate": 1e-4, "epoch": 0.1}
    callback.on_log(None, state(3), None, logs=train)
    callback.on_log(None, state(3), None, logs={"eval_loss": 2.0})
    callback.on_log(None, state(141), None, logs={"train_loss": 1.0, "train_runtime": 9.0})
    callback.on_log(None, state(4, main=False), None, logs=train)
    callback.on_log(None, state(4), None, logs=None)
    lines = path.read_text().splitlines()
    assert len(lines) == 2
    step, loss, lr, when = lines[1].split(",")
    assert (step, loss, lr) == ("3", "1.5", "0.0001")
    assert when.endswith("Z") and len(when) == len("2026-12-02T18:30:01.123Z")


def test_callback_failure_stops_rows_without_raising(tmp_path, monkeypatch, fake_transformers):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "loss.csv"
    live_loss.install(live_loss.LossLog(path))
    callback = fake_transformers.DEFAULT_CALLBACKS[0]()
    callback.on_log(None, state(1), None, logs={"loss": 1.0})  # no learning_rate: never invented
    callback.on_log(None, state(2), None, logs={"loss": 1.0, "learning_rate": 1e-4})
    assert path.read_text() == "step,loss,lr,time\n"
    assert "KeyError" in (tmp_path / live_loss.FAILURE_PATH).read_text()


def test_main_fails_closed_before_creating_a_log_when_source_does_not_match(
    tmp_path, monkeypatch, fake_transformers
):
    def mismatch(root):
        raise RuntimeError("pinned source mismatch")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HALO_SOURCE_ROOT", str(tmp_path / "source"))
    monkeypatch.setattr(live_loss.halo_source, "verify_source", mismatch)
    with pytest.raises(RuntimeError):
        live_loss.main(["live_loss.py", "config.yaml"])
    assert not (tmp_path / live_loss.LOSS_PATH).exists()
    assert fake_transformers.DEFAULT_CALLBACKS == []


@pytest.mark.parametrize(("rank", "creates_log"), [("0", True), ("1", False)])
def test_main_runs_the_pinned_script_as_main(
    tmp_path, monkeypatch, fake_transformers, rank, creates_log
):
    script = tmp_path / "source" / "scripts" / "training" / "sft.py"
    script.parent.mkdir(parents=True)
    script.write_text(
        "import pathlib, sys\n"
        "pathlib.Path(sys.argv[1] + '.ran').write_text(__name__ + '|' + sys.path[0] + '|' +"
        " str(len(sys.argv)))\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HALO_SOURCE_ROOT", str(tmp_path / "source"))
    monkeypatch.setenv("RANK", rank)
    monkeypatch.setattr(live_loss.halo_source, "verify_source", lambda root: None)
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    monkeypatch.setattr(sys, "path", list(sys.path))
    config = str(tmp_path / "config.yaml")
    live_loss.main(["live_loss.py", config])
    assert Path(config + ".ran").read_text() == f"__main__|{script.resolve().parent}|2"
    assert (tmp_path / live_loss.LOSS_PATH).is_file() is creates_log
    assert len(fake_transformers.DEFAULT_CALLBACKS) == int(creates_log)


def test_main_requires_exactly_one_config_argument():
    with pytest.raises(SystemExit):
        live_loss.main(["live_loss.py"])
