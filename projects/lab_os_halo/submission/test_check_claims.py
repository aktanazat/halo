from check_claims import DISCLOSURE, EXHIBIT, check

EXHIBIT_PATH = EXHIBIT.as_posix()


def write(root, name, text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_claims_scan_reports_each_hit_with_its_source_line(tmp_path, capsys):
    write(tmp_path, "competition/SUBMISSION.md", f"{DISCLOSURE}\nFiRsT \u2014 APPLE.\n")
    write(tmp_path, "competition/submission.yaml", "# Generalization\n# vErUlAm\n")
    write(tmp_path, EXHIBIT / "index.html", f"<p>{DISCLOSURE}</p>")
    write(tmp_path, EXHIBIT / "nested/demo.JS", "// BeAtS\nfrontier\n// AnDuRiL\n")
    write(tmp_path, EXHIBIT / "data.json", '{"label": "general' 'izes"}')
    write(tmp_path, EXHIBIT / "design.css", "/* apple */")
    write(tmp_path, EXHIBIT / "caption.md", "# First")

    assert check(tmp_path) == 1
    assert capsys.readouterr().err.splitlines() == [
        "competition/SUBMISSION.md:2: prohibited wording 'FiRsT'",
        "competition/SUBMISSION.md:2: em dash (U+2014)",
        "competition/SUBMISSION.md:2: prohibited wording 'APPLE'",
        "competition/submission.yaml:1: prohibited wording 'Generalization'",
        "competition/submission.yaml:2: prohibited wording 'vErUlAm'",
        f"{EXHIBIT_PATH}/caption.md:1: prohibited wording 'First'",
        f"{EXHIBIT_PATH}/data.json:1: prohibited wording 'general" "izes'",
        f"{EXHIBIT_PATH}/design.css:1: prohibited wording 'apple'",
        f"{EXHIBIT_PATH}/nested/demo.JS:1: prohibited wording 'BeAtS\\nfrontier'",
        f"{EXHIBIT_PATH}/nested/demo.JS:3: prohibited wording 'AnDuRiL'",
    ]


def test_disclosure_is_exact_and_required_only_on_judge_pages(tmp_path, capsys):
    write(tmp_path, "competition/brief.md", DISCLOSURE.replace("simulated", "Simulated"))
    write(tmp_path, "competition/submission.yaml", "schema: 1")
    write(tmp_path, EXHIBIT / "index.html", DISCLOSURE.replace(". No", ".\nNo"))
    write(tmp_path, EXHIBIT / "notes.html", "<p>Nothing to disclose here.</p>")

    assert check(tmp_path) == 1
    assert capsys.readouterr().err.splitlines() == [
        f"competition/brief.md:1: missing exact disclosure: {DISCLOSURE}",
        f"{EXHIBIT_PATH}/index.html:1: missing exact disclosure: {DISCLOSURE}",
    ]


def test_word_boundaries_and_scan_scope(tmp_path, capsys):
    write(tmp_path, "competition/SUBMISSION.md", DISCLOSURE)
    write(tmp_path, "competition/submission.yaml", "label: firsthand, pineapple, ungeneralized")
    write(tmp_path, EXHIBIT / "index.html", f"<p>{DISCLOSURE}</p><p>Beats " "frontiers.</p>")
    write(tmp_path, EXHIBIT / "script.py", "# apple")
    write(tmp_path, "competition/nested/note.md", "First \u2014 apple.")
    write(tmp_path, "README.md", "First \u2014 apple.")

    assert check(tmp_path) == 0
    assert capsys.readouterr().err == ""


