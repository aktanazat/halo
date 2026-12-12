from types import SimpleNamespace

from check_overlap import _entry, compare, grams, jaccard, normalized, state_features


def test_normalization_and_word_five_grams():
    assert normalized("  A\u00a0 B  ") == "a b"
    assert jaccard(grams("One two three four five"), grams("one TWO three four five")) == 1
    assert jaccard(grams("short text"), grams("short text")) == 0


def test_identity_template_and_images_are_distinct():
    prompt = "one two three four five six"
    state = (("hplc", (("leak", 4),)), (("flow", 3),))
    train = [_entry("hplc-1", "hplc", 1, prompt, "goal", state, True, [0])]
    evaluation = [
        _entry("hplc-2", "hplc", 2, prompt, "goal", state, True, [1]),
        _entry("hplc-1", "hplc", 1, prompt, "goal", state, True, [63]),
    ]
    result = compare(train, evaluation)
    assert result["normalized_prompt_pairs"] == 2
    assert result["jaccard_ge_0_8_pairs"] == 2
    assert result["identity_pairs"] == 1
    assert result["template_exact_distinct_seed_pairs"] == 1
    assert result["seed_intersection"] == result["id_intersection"] == 1
    assert result["fault_and_initial_bins_pairs"] == 2
    assert result["initial_frames_phash_distance_le_5"] == 1


def test_state_features_preserve_missing_bins_and_gui_targets():
    physics = SimpleNamespace(
        domain="hplc",
        env=SimpleNamespace(_schedule={4: [("f", "leak", 1)]}),
        briefing={"telemetry": {"flow_mL_min": 0.25}},
    )
    key, available = state_features(physics)
    assert available
    assert key == (("hplc", (("leak", 4),)), (("flow_mL_min", 2),))
    gui = SimpleNamespace(
        domain="screencheck",
        env=SimpleNamespace(_fault="silent_clamp"),
        briefing={"app": "x", "goal": "Set foo (element `field`) to 23.5 units"},
    )
    key, available = state_features(gui)
    assert available
    assert key == (("screencheck", "x", "silent_clamp"), (("field", 2),))
