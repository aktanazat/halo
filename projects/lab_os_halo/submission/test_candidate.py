"""Guard the private submission draft without claiming final readiness."""

from pathlib import Path

import yaml


CANDIDATE = Path(__file__).parent / "candidate"
DISCLOSURES = (
    "All instruments, data and replays are simulated. No real hardware was used.",
    "CSTR episodes were excluded from the audited training datasets.",
)


def load_candidate():
    manifest_text = (CANDIDATE / "submission.yaml").read_text(encoding="utf-8")
    writeup = (CANDIDATE / "SUBMISSION.md").read_text(encoding="utf-8")
    return yaml.safe_load(manifest_text), manifest_text, writeup


def test_draft_retains_required_disclosures_and_avoids_prohibited_language():
    _, manifest_text, writeup = load_candidate()
    banned = ("fir" + "st", "beats " + "frontier", "general" + "izes", chr(0x2014))
    for document in (manifest_text, writeup):
        assert all(line in document for line in DISCLOSURES)
        assert all(phrase not in document.casefold() for phrase in banned)


def test_unverified_final_values_are_null_and_review_is_not_asserted():
    manifest, _, _ = load_candidate()
    assert manifest["final_review"] is False
    for key in ("command", "gpus", "hardware", "minutes"):
        assert manifest["run"][key] is None
    for key in ("baseline", "value", "repeats", "seed"):
        assert manifest["result"][key] is None
    for key in ("checkpoint", "dataset", "post"):
        assert manifest["finetune"][key] is None
    assert manifest["writeup"] is None


def test_teacher_declarations_do_not_name_prohibited_model_sources():
    manifest, _, _ = load_candidate()
    teachers = manifest["finetune"]["generated_with"]
    assert isinstance(teachers, list)
    assert all(isinstance(teacher, str) for teacher in teachers)
    assert not any(
        forbidden in teacher.casefold()
        for teacher in teachers
        for forbidden in ("openai", "gpt", "gemini", "grok")
    )


def test_base_rerun_is_not_presented_as_verified():
    manifest, _, writeup = load_candidate()
    assert manifest["base_commit"] == "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
    assert manifest["run"]["command"] is None
    assert "organizer" in writeup and "confirmation" in writeup
