from check_public import MAX_FILE, MAX_TOTAL, check, read_allowlist, read_release_paths


def test_nested_sensitive_key(tmp_path, capsys):
    (tmp_path / "data.jsonl").write_text('{"nested": [{"ground' + '_truth": 1}]}\n')
    assert check(tmp_path, ["data.jsonl"], ["*.jsonl"])
    assert "sensitive key" in capsys.readouterr().err


def test_link_chain_to_excluded_file(tmp_path, capsys):
    (tmp_path / "a.md").write_text("[b](b.md)")
    (tmp_path / "b.md").write_text("[private](private.json)")
    (tmp_path / "private.json").write_text("{}")
    assert check(tmp_path, ["a.md", "b.md", "private.json"], ["*.md"])
    assert "b.md -> private.json" in capsys.readouterr().err


def test_markdown_and_html_links_require_public_target(tmp_path, capsys):
    for name, linked in (
        ("guide.md", "[target](private.txt) [external](https://example.com/a) [section](#part)"),
        ("page.html", '<a href="private.txt">target</a><a href="#part">section</a>'),
    ):
        (tmp_path / name).write_text(linked)
        (tmp_path / "private.txt").write_text("ordinary text")
        assert check(tmp_path, [name, "private.txt"], [name])
        assert "non-allowlisted link" in capsys.readouterr().err
        assert not check(tmp_path, [name, "private.txt"], [name, "private.txt"])
        assert not capsys.readouterr().err


def test_vite_links_resolve_from_the_web_root_and_public_alias(tmp_path, capsys):
    sources = {
        "site/web/demos.html": '<script src="/src/entry.js"></script>'
        '<img src="./evidence/plot.svg"><img src="/evidence/plot.svg">',
        "site/web/src/entry.js": "",
        "site/web/public/evidence/plot.svg": "<svg/>",
        "site/legacy.html": '<img src="/evidence/plot.svg">',
    }
    for name, text in sources.items():
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8")
    demo, entry, plot, legacy = sources
    assert not check(tmp_path, sources, [demo, entry, plot])
    assert check(tmp_path, sources, [demo, entry, legacy])
    errors = capsys.readouterr().err
    assert f"{demo} -> ./evidence/plot.svg" in errors
    assert f"{demo} -> /evidence/plot.svg" in errors
    assert f"{legacy} -> /evidence/plot.svg" in errors
    assert check(tmp_path, sources, list(sources))
    assert f"{legacy} -> /evidence/plot.svg" in capsys.readouterr().err
    (tmp_path / entry).unlink()
    assert check(tmp_path, sources, [demo, plot])
    assert f"{demo} -> /src/entry.js" in capsys.readouterr().err


def test_readme_directory_links_require_an_exported_directory(tmp_path, capsys):
    (tmp_path / "public").mkdir()
    (tmp_path / "public/page.txt").write_text("public", encoding="utf-8")
    (tmp_path / "private").mkdir()
    (tmp_path / "private/page.txt").write_text("not selected", encoding="utf-8")
    readme = tmp_path / "HF_SPACE_README.md"
    readme.write_text("[open](public/)", encoding="utf-8")
    paths = [readme.name, "public/page.txt", "private/page.txt"]
    assert not check(tmp_path, paths, paths[:2])
    readme.write_text("[missing](missing/) [private](private/)", encoding="utf-8")
    assert check(tmp_path, paths, paths[:2])
    errors = capsys.readouterr().err
    assert f"{readme.name} -> missing/" in errors
    assert f"{readme.name} -> private/" in errors
    guide = tmp_path / "guide.md"
    guide.write_text("[open](public/)", encoding="utf-8")
    assert check(tmp_path, [guide.name, paths[1]], [guide.name, paths[1]])
    assert f"{guide.name} -> public/" in capsys.readouterr().err


def test_legacy_asset_links_still_require_exact_selected_files(tmp_path, capsys):
    page = tmp_path / "site/index.html"
    asset = tmp_path / "site/assets/site.js"
    asset.parent.mkdir(parents=True)
    page.write_text('<script src="assets/site.js"></script>', encoding="utf-8")
    asset.write_text("", encoding="utf-8")
    paths = ["site/index.html", "site/assets/site.js"]
    assert not check(tmp_path, paths, paths)
    assert check(tmp_path, paths, paths[:1])
    assert "site/index.html -> assets/site.js" in capsys.readouterr().err
    asset.unlink()
    assert check(tmp_path, paths, paths)
    assert "cannot inspect site/assets/site.js" in capsys.readouterr().err


def test_allowlist_globs_do_not_cross_directories(tmp_path, capsys):
    direct = tmp_path / "a/direct.py"
    nested = tmp_path / "a/b/c.py"
    nested.parent.mkdir(parents=True)
    direct.write_text("x = 1\n")
    nested.write_text("x = 2\n")
    assert not check(tmp_path, ["a/direct.py", "a/b/c.py"], ["a/*.py"])
    assert "Included 1 files" in capsys.readouterr().out


def test_single_star_rejects_recursive_inventory(tmp_path, capsys):
    path = tmp_path / "nested/data.bin"
    path.parent.mkdir()
    path.write_bytes(b"safe")
    assert check(tmp_path, ["nested/data.bin"], ["*"])
    assert "does not include nested paths" in capsys.readouterr().err


def test_sensitive_key_across_binary_chunk_boundary(tmp_path, capsys):
    path = tmp_path / "weights.bin"
    path.write_bytes(b"x" * (1024 * 1024 - 3) + b"ground" + b"_truth")
    assert check(tmp_path, ["weights.bin"], ["weights.bin"])
    assert "sensitive key" in capsys.readouterr().err


def test_size_limits(tmp_path, capsys):
    (tmp_path / "big.bin").write_bytes(b"x" * (MAX_FILE + 1))
    assert check(tmp_path, ["big.bin"], ["*.bin"])
    assert "file exceeds" in capsys.readouterr().err
    (tmp_path / "big.bin").write_bytes(b"123")
    assert check(tmp_path, ["big.bin"], ["*.bin"], max_total=3)
    assert "total reaches" in capsys.readouterr().err
    assert MAX_TOTAL == 100_000_000


def test_custom_limits_without_git_checkout(tmp_path, capsys):
    (tmp_path / "data.bin").write_bytes(b"1234")
    assert not check(tmp_path, ["data.bin"], ["*"], max_file=4, max_total=5)
    assert not check(tmp_path, ["data.bin"], ["*"], max_file=4, max_total=None)
    assert check(tmp_path, ["data.bin"], ["*"], max_file=3, max_total=5)
    assert "file exceeds 3 bytes" in capsys.readouterr().err


def test_sensitive_data_and_explicit_source_exemption(tmp_path, capsys):
    key = "ground" + "_truth"
    data = tmp_path / "data.yaml"
    data.write_text(f"{key}: hidden\n", encoding="utf-8")
    assert check(tmp_path, ["data.yaml"], ["*.yaml"])
    assert "sensitive key" in capsys.readouterr().err

    source = tmp_path / "research/holdout/paired_eval.py"
    source.parent.mkdir(parents=True)
    source.write_text(f'value = record["{key}"]\n', encoding="utf-8")
    name = source.relative_to(tmp_path).as_posix()
    assert not check(tmp_path, [name], ["*.py"], source_exemptions={name: "test"})


def test_internal_references_and_external_jsonl(tmp_path, capsys):
    page = tmp_path / "page.md"
    for reference in (
        "vault" + "/private",
        "blob.core." + "windows.net",
        "D:" + "/private",
        "C:" + "/Users/private",
        "scratch" + "/private",
        "[data](https://example.com/data.jsonl)",
        "E:" + "\\private\\checkout",
        "halo-" + "private",
    ):
        page.write_text(reference, encoding="utf-8")
        assert check(tmp_path, ["page.md"], ["*.md"])
        assert capsys.readouterr().err


def test_literal_bracketed_inventory_is_checked(tmp_path, capsys):
    name = "nested/row[1].jsonl"
    path = tmp_path / name
    path.parent.mkdir()
    path.write_text('{"ground' + '_truth": 1}\n', encoding="utf-8")
    assert check(tmp_path, [name], [name], max_file=1)
    errors = capsys.readouterr().err
    assert "sensitive key" in errors
    assert "file exceeds" in errors


def test_windows_paths_and_other_text_are_checked(tmp_path, capsys):
    for name in ("page.html", "runner.sh"):
        path = tmp_path / name
        path.write_text("D:" + "\\private", encoding="utf-8")
        assert check(tmp_path, [name], [name])
        assert "internal reference" in capsys.readouterr().err
        path.write_text("ground" + "_truth", encoding="utf-8")
        assert check(tmp_path, [name], [name])
        assert "sensitive key" in capsys.readouterr().err


def test_source_exemptions_require_allowlist_reasons(tmp_path, capsys):
    allowlist = tmp_path / "submission/PUBLIC_ALLOWLIST.txt"
    allowlist.parent.mkdir()
    allowlist.write_text("# sensitive-key-exempt: approved.py | grader reads the key\n*.py\n")
    key = "ground" + "_truth"
    (tmp_path / "approved.py").write_text(f'value = record["{key}"]\n')
    (tmp_path / "other.py").write_text(f'value = record["{key}"]\n')
    assert not check(tmp_path, ["approved.py"], ["*.py"])
    assert check(tmp_path, ["other.py"], ["*.py"])
    assert "sensitive key" in capsys.readouterr().err
    allowlist.write_text("# sensitive-key-exempt: approved.py |\n*.py\n")
    import pytest

    with pytest.raises(ValueError, match="Invalid sensitive-key exemption"):
        check(tmp_path, ["approved.py"], ["*.py"])


def test_source_exemption_rejects_serialized_literals(tmp_path, capsys):
    key = "ground" + "_truth"
    source = tmp_path / "approved.py"
    for literal in (
        f'{key} = {{"answer": 42}}\n',
        f'data = {{"{key}": ["hidden"]}}\n',
        f'''payload = '{{"{key}": {{"value": 2}}}}'\n''',
        f'data = {{"{key}": "hidden answer"}}\n',
        f'data = {{"{key}": (1, "hidden")}}\n',
        f"{key} = -42\n",
        f"""payload = '{{"{key}": "hidden answer"}}'\n""",
        """payload = '{"ground\\\\u005ftruth": "hidden answer"}'\n""",
        f"""payload = '{{\\"{key}\\": \\"hidden answer\\"}}'\n""",
    ):
        source.write_text(literal)
        assert check(tmp_path, ["approved.py"], ["*.py"], source_exemptions={"approved.py": "test"})
        assert "sensitive key" in capsys.readouterr().err


def test_all_non_python_data_remains_sensitive(tmp_path, capsys):
    key = "ground" + "_truth"
    for name in (
        "data.jsonl",
        "data.csv",
        "data.parquet",
        "data.npz",
        "data.txt",
        "page.md",
        "page.html",
        "run.sh",
    ):
        path = tmp_path / name
        path.write_text(f'{{"{key}": {{"answer": 1}}}}\n')
        assert check(tmp_path, [name], [name], source_exemptions={name: "not a Python file"})
        assert "sensitive key" in capsys.readouterr().err


def test_forward_and_backward_internal_paths(tmp_path, capsys):
    page = tmp_path / "page.html"
    for path in (
        "vault" + "/private",
        "vault" + "\\private",
        "D:" + "/private",
        "D:" + "\\private",
    ):
        page.write_text(path)
        assert check(tmp_path, ["page.html"], ["page.html"])
        assert "internal reference" in capsys.readouterr().err


def test_sealed_paths_excluded_until_explicit_release(tmp_path, capsys):
    public = tmp_path / "research/holdout/report.py"
    sealed = tmp_path / "research/holdout/build_sealed.py"
    public.parent.mkdir(parents=True)
    public.write_text("ok = True\n")
    sealed.write_text("ok = True\n")
    inventory = [public.relative_to(tmp_path).as_posix(), sealed.relative_to(tmp_path).as_posix()]
    restricted = {inventory[1]}
    assert not check(tmp_path, inventory, ["research/holdout/*.py"], release_paths=restricted)
    assert "Included 1 files" in capsys.readouterr().out
    assert not check(
        tmp_path, inventory, ["research/holdout/*.py"], release_paths=restricted, release=True
    )
    assert "Included 2 files" in capsys.readouterr().out
    assert check(
        tmp_path, inventory[:1], ["research/holdout/*.py"], release_paths=restricted, release=True
    )
    assert "missing sealed release path" in capsys.readouterr().err


def test_pre_release_export_rejects_sealed_even_untracked(tmp_path, capsys):
    sealed = tmp_path / "research/holdout/build_sealed.py"
    sealed.parent.mkdir(parents=True)
    sealed.write_text("ok = True\n")
    assert check(
        tmp_path, [], ["*"], release_paths={"research/holdout/build_sealed.py"}, export=True
    )
    assert "sealed release path in pre-release export" in capsys.readouterr().err


def test_release_inventory_requires_literal_paths(tmp_path):
    import pytest

    inventory = tmp_path / "submission/SEALED_RELEASE.txt"
    inventory.parent.mkdir()
    inventory.write_text("# comment\nresearch/holdout/build_sealed.py\n")
    assert read_release_paths(tmp_path) == {"research/holdout/build_sealed.py"}
    for value in (
        "../private",
        "research/*.py",
        "research\\file.py",
        "",
        "# comments only",
        "RELEASED",
        "RELEASED 123",
        "RELEASED " + "z" * 40,
        "RELEASED " + "a" * 40 + "\nresearch/file.py",
        "research/file.py\nRELEASED " + "a" * 40,
        "RELEASED " + "a" * 40 + "\nRELEASED " + "b" * 40,
    ):
        inventory.write_text(value + "\n")
        with pytest.raises(ValueError):
            read_release_paths(tmp_path)
    sentinel = "RELEASED " + "a" * 40
    inventory.write_text("# released after freeze\n" + sentinel + "\n# end\n")
    assert read_release_paths(tmp_path) == sentinel
    (tmp_path / "public.py").write_text("ok = True\n")
    for options in ({"export": True}, {"release": True}):
        assert not check(tmp_path, ["public.py"], ["*.py"], release_paths=sentinel, **options)


def test_required_allowlist_rejects_missing_and_empty(tmp_path):
    import pytest

    with pytest.raises(FileNotFoundError):
        read_allowlist(tmp_path, required=True)
    allowlist = tmp_path / "submission/PUBLIC_ALLOWLIST.txt"
    allowlist.parent.mkdir()
    allowlist.write_text("# no paths\n")
    with pytest.raises(ValueError, match="Empty public allowlist"):
        read_allowlist(tmp_path, required=True)


def test_export_and_release_require_sealed_inventory(tmp_path):
    import pytest

    for options in ({"export": True}, {"release": True}):
        with pytest.raises(ValueError, match="release inventory"):
            check(tmp_path, [], [], **options)
        with pytest.raises(ValueError, match="release inventory"):
            check(tmp_path, [], [], release_paths=iter(()), **options)
