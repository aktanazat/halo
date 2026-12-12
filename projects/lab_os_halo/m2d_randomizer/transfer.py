"""Transfer checks that need no GPU training, over the outcomes of ``generate.py run``.

    python transfer.py --out rows --sample 200

- Blind controls: families the teacher solved are replayed with every fact section blank, and with the
  manual of another family (same instrument type, and a different type). A solver that still scores 1.0
  without the right manual would mean the generator leaks answers outside the manual.
- Held-out quirk combinations: the teacher's solve rate on families holding a pair from
  ``recipe.HELDOUT_PAIRS`` (never shipped) against the rest.
- Failure shapes: the per-quirk, rule, fault and dialect table from ``generate.py report``.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path
from typing import Any

import episode
import generate
import manual
import recipe


def controls(records: list[dict[str, Any]], sample: int) -> dict[str, Any]:
    catalog = recipe.load_catalog()
    solved = [r for r in records if r.get("score") == 1.0]
    rng = random.Random("transfer-controls")
    picked = rng.sample(solved, min(sample, len(solved)))
    by_type = collections.defaultdict(list)
    for r in solved:
        by_type[r["type"]].append(r["seed"])
    out: dict[str, collections.Counter[str]] = {k: collections.Counter() for k in
                                                ("blank", "wrong_same_type", "wrong_other_type")}
    for r in picked:
        spec = recipe.build(r["seed"], catalog)
        arms = {"blank": manual.blank_manual(spec)}
        same = [s for s in by_type[r["type"]] if s != r["seed"]]
        if same:
            arms["wrong_same_type"] = manual.write_manual(recipe.build(rng.choice(same), catalog))
        other = [s["seed"] for s in solved if s["type"] != r["type"]]
        arms["wrong_other_type"] = manual.write_manual(recipe.build(rng.choice(other), catalog))
        for arm, text in arms.items():
            outcome = episode.play(spec, text)
            key = ("teacher_error" if outcome.error else "score_1.0" if outcome.score == 1.0
                   else "score_0" if outcome.score == 0 else "score_partial")
            out[arm][key] += 1
    return {"families": len(picked), **{k: dict(v) for k, v in out.items()}}


def heldout(records: list[dict[str, Any]]) -> dict[str, Any]:
    played = [r for r in records if r["status"] != "spec_rejected"]
    groups = {"train_combinations": [r for r in played if not r["heldout"]],
              "heldout_combinations": [r for r in played if r["heldout"]]}
    return {k: {"families": len(v), "solved": sum(r.get("score") == 1.0 for r in v),
                "rate": round(sum(r.get("score") == 1.0 for r in v) / max(1, len(v)), 3)}
            for k, v in groups.items()}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "rows"))
    parser.add_argument("--sample", type=int, default=200)
    args = parser.parse_args(argv)
    out = Path(args.out)
    records = generate._outcomes(out)
    result = {"controls": controls(records, args.sample), "heldout_quirk_pairs": heldout(records),
              "heldout_pairs": [sorted(p) for p in recipe.HELDOUT_PAIRS], "failure_report": generate.report(out)}
    (out / "transfer.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("controls", "heldout_quirk_pairs")}, indent=1))


if __name__ == "__main__":
    main()
