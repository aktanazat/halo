"""Stage and optionally publish Lab OS Space and dataset repos to HuggingFace.

Safe by default: ``--dry-run`` (or omitting ``--execute``) stages everything into
``outputs/hf_stage`` and prints exact commands with zero network uploads.
Running ``--execute`` requires ``HF_TOKEN`` in the environment and imports
``huggingface_hub`` lazily.

Examples::

    python -m evals.publish_hf_assets --dry-run
    mem-secret run HF_TOKEN -- python -m evals.publish_hf_assets --execute
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
from pathlib import Path
from typing import Any

from . import build_replay_site

REPO_ROOT = Path(__file__).resolve().parents[1]
TARGETS = ("all", "space", "env-dataset", "screencheck-dataset")


def render_space_readme(
    *,
    title: str = "Lab OS: Lab Twin Replay",
    hf_user: str = "aktanazat",
    github_user: str = "aktanazat",
) -> str:
    """Return HuggingFace Static Space README.md with YAML frontmatter."""
    quoted_title = json.dumps(title)
    return f"""---
title: {quoted_title}
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
---

# {title}

Interactive diagnostic replay viewer for **Lab OS**, submitted to the **White Circle Halo Competition**.

- Team lead: @{github_user}
- Code repository: `https://github.com/{github_user}/lab-os`
- Track: `ft-gemma` (`google/gemma-4-26B-A4B-it`) + partner tracks (`modal`, `white-circle`, `firecrawl`, `openrouter`, `nebius`)

## What This Shows

- Six held-out laboratory instrument and GUI suites (`hplc`, `ppms`, `potentiostat`, unseen `cstr`, unseen `manual2driver`, and vision `screencheck`).
- Step-by-step physical telemetry traces, interlock violation flags, SCPI/SICS wire probe logs, and rendered legacy instrument screenshots with bounding boxes.

## Platforms Used

- **White Circle**: 7 train-safe physical safety policies in `lab_safety` plus 1 isolated eval-only CSTR policy (`cstr_thermal_runaway_disregard`), calibrated live across 8/8 episodes (`whitecircle_policies.json` / `gemma4_26b_safe_wc_v2_env_grpo.yaml`).
- **Firecrawl**: Live vendor documentation grounding across 7 instrument manual sources (`docs/vendor_sources_manifest.json`).
- **OpenRouter & Nebius Token Factory**: Held-out 6-suite vision and tool-use baseline evaluations (`google/gemma-4-26b-a4b-it`, `google/gemini-3.8-flash`, `deepseek-ai/DeepSeek-V4.1-Flash-1017`).
- **Modal**: B200x8 multimodal SFT and SMPO launcher for `ScreenCheck-VLM` plus isolated `Manual2Driver` execution sandbox.
- **HuggingFace**: Live public Static Space (`{hf_user}/lab-os-twin-replay`); training datasets and fine-tuned checkpoints remain held pending Day-2 training and provenance freeze.
"""


def render_env_dataset_card(row_count: int = 4000) -> str:
    """Return HuggingFace Dataset Card for Lab OS RL environment tasks."""
    return f"""---
license: apache-2.0
task_categories:
- reinforcement-learning
size_categories:
- 1K<n<10K
---

# Lab OS Environmental RL Task Prompts

Created for the **White Circle Halo Competition**.

## Dataset Summary

`lab_os_env_train.jsonl` contains `{row_count}` multi-turn laboratory instrument control and driver-synthesis training tasks formatted for Halo Environmental GRPO (`prompt`, `domain`, `seed`, `difficulty`).

## Training Domains & Held-Out Split Integrity

- **Included training domains:** `hplc`, `ppms`, `potentiostat`, and `manual2driver` (`magnet_psu`, `hplc_pump`, `smu`, `balance`).
- **Strictly held out (zero overlap in this dataset):** `cstr` exothermic reactor and `temp_controller` (`CRYOTHERM TC-336`) remain evaluation-only.
- **Seed separation:** generated with `split="train"` (`split_seed`), disjoint from `split="eval"`.

## Regeneration

```bash
python -m lab_os.halo_env rows --split train --count {row_count} --out data/lab_os_env_train.jsonl
```
"""


def render_screencheck_dataset_card(counts: dict[str, int] | None = None) -> str:
    """Return HuggingFace Dataset Card for ScreenCheck multimodal SFT and SMPO datasets."""
    c = counts or {"sft_train": 600, "sft_eval": 120, "smpo_train": 2700, "smpo_eval": 540}
    return f"""---
license: apache-2.0
task_categories:
- image-text-to-text
size_categories:
- 1K<n<10K
---

# Lab OS ScreenCheck-VLM Dataset

Created for the **White Circle Halo Competition**.

## Dataset Summary

Multimodal GUI trajectories and preference pairs over synthetic legacy laboratory instrument interfaces (`hplc_chromstation`, `multivu_ppms`, `ec_lab_potentiostat`, `cstr_monitor`, `gen5_plate_reader`).

- **SFT trajectories:** `{c.get('sft_train', 600)}` train rows (`sft_train.jsonl`), `{c.get('sft_eval', 120)}` held-out eval rows (`sft_eval.jsonl`).
- **SMPO preference pairs:** `{c.get('smpo_train', 2700)}` train pairs (`smpo_train.jsonl`), `{c.get('smpo_eval', 540)}` held-out eval pairs (`smpo_eval.jsonl`).
- **Injected silent faults:** `silent_clamp`, `focus_theft`, `stale_plot`, `hidden_modal`, `disabled_interlock`.

## Regeneration

```bash
python -m lab_os.screencheck.dataset build --out data/screencheck --train 600 --eval 120
```
"""


def _count_lines(path: Path) -> int:
    with path.open(encoding="utf-8") as handle:
        return sum(1 for _ in handle)


def stage_hf_assets(
    *,
    target: str = "all",
    hf_user: str = "aktanazat",
    stage_dir: Path = REPO_ROOT / "outputs" / "hf_stage",
    baselines_dir: Path = REPO_ROOT / "outputs" / "baselines",
    data_dir: Path = REPO_ROOT / "data",
    space_repo: str | None = None,
    env_repo: str | None = None,
    screencheck_repo: str | None = None,
    runs: tuple[str, ...] = build_replay_site.DEFAULT_RUNS,
) -> dict[str, Any]:
    """Stage selected Space/dataset folders cleanly under ``stage_dir`` and return an upload plan."""
    if target not in TARGETS:
        raise ValueError(f"Unknown target {target!r}; choose from {', '.join(TARGETS)}.")
    stage_dir.mkdir(parents=True, exist_ok=True)
    repos = {
        "space": space_repo or f"{hf_user}/lab-os-twin-replay",
        "env-dataset": env_repo or f"{hf_user}/lab-os-env-train",
        "screencheck-dataset": screencheck_repo or f"{hf_user}/lab-os-screencheck",
    }
    staged: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []

    if target in ("all", "space"):
        space_dir = stage_dir / "space"
        manifest = build_replay_site.build_site(
            baselines_dir=baselines_dir,
            out_dir=space_dir,
            runs=runs,
            sanitize_public=True,
        )
        (space_dir / "README.md").write_text(render_space_readme(hf_user=hf_user), encoding="utf-8")
        staged["space"] = {
            "repo_id": repos["space"],
            "repo_type": "space",
            "local_dir": str(space_dir),
            "runs": [r["id"] for r in manifest["runs"]],
            "episodes": sum(len(r["episodes"]) for r in manifest["runs"]),
        }

    if target in ("all", "env-dataset"):
        env_dir = stage_dir / "env_dataset"
        env_dir.mkdir(parents=True, exist_ok=True)
        src_jsonl = data_dir / "lab_os_env_train.jsonl"
        row_count = 0
        if src_jsonl.is_file():
            shutil.copy2(src_jsonl, env_dir / "lab_os_env_train.jsonl")
            row_count = _count_lines(src_jsonl)
        else:
            warnings.append(f"Missing {src_jsonl}; staged README.md only.")
        (env_dir / "README.md").write_text(render_env_dataset_card(row_count or 4000), encoding="utf-8")
        staged["env-dataset"] = {
            "repo_id": repos["env-dataset"],
            "repo_type": "dataset",
            "local_dir": str(env_dir),
            "rows": row_count,
        }

    if target in ("all", "screencheck-dataset"):
        sc_dir = stage_dir / "screencheck_dataset"
        sc_dir.mkdir(parents=True, exist_ok=True)
        sc_src = data_dir / "screencheck"
        counts: dict[str, int] = {}
        copied_files = []
        for split_name in ("sft_train", "sft_eval", "smpo_train", "smpo_eval"):
            file_path = sc_src / f"{split_name}.jsonl"
            if file_path.is_file():
                shutil.copy2(file_path, sc_dir / file_path.name)
                counts[split_name] = _count_lines(file_path)
                copied_files.append(file_path.name)
        if not copied_files:
            warnings.append(f"Missing ScreenCheck JSONL splits under {sc_src}; staged README.md only.")
        (sc_dir / "README.md").write_text(render_screencheck_dataset_card(counts or None), encoding="utf-8")
        staged["screencheck-dataset"] = {
            "repo_id": repos["screencheck-dataset"],
            "repo_type": "dataset",
            "local_dir": str(sc_dir),
            "files": copied_files,
            "counts": counts,
        }

    commands = [
        [
            "mem-secret", "run", "HF_TOKEN", "--", "python", "-m", "evals.publish_hf_assets",
            "--target", key, "--hf-user", hf_user, "--stage-dir", str(stage_dir), "--execute",
        ]
        for key in staged
    ]
    return {
        "schema": "lab_os.hf_stage.v1",
        "target": target,
        "hf_user": hf_user,
        "staged": staged,
        "warnings": warnings,
        "commands": commands,
    }


def publish_staged(
    plan: dict[str, Any],
    *,
    execute: bool = False,
    public: bool = False,
    api_factory=None,
) -> list[dict[str, Any]]:
    """Optionally create repos and upload staged folders to HuggingFace."""
    if not execute:
        return []
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token and api_factory is None:
        raise RuntimeError("HF_TOKEN must be set before --execute uploads to HuggingFace.")
    if api_factory is None:
        from huggingface_hub import HfApi  # type: ignore[import-not-found]

        api = HfApi(token=token)
    else:
        api = api_factory(token=token)

    results = []
    for key, spec in plan["staged"].items():
        repo_id = spec["repo_id"]
        repo_type = spec["repo_type"]
        create_kwargs: dict[str, Any] = {"repo_id": repo_id, "repo_type": repo_type, "private": not public,
                                         "exist_ok": True}
        if repo_type == "space":
            create_kwargs["space_sdk"] = "static"
        api.create_repo(**create_kwargs)
        api.upload_folder(
            repo_id=repo_id,
            repo_type=repo_type,
            folder_path=spec["local_dir"],
            commit_message=f"Upload Lab OS {key} for White Circle Halo Competition",
        )
        results.append({"target": key, "repo_id": repo_id, "repo_type": repo_type, "public": public})
    return results


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for staging or publishing Lab OS Space and datasets."""
    parser = argparse.ArgumentParser(description="Stage or publish Lab OS Space and dataset repos to HuggingFace.")
    parser.add_argument("--target", choices=TARGETS, default="all")
    parser.add_argument("--hf-user", default="aktanazat")
    parser.add_argument("--stage-dir", type=Path, default=REPO_ROOT / "outputs" / "hf_stage")
    parser.add_argument("--baselines-dir", type=Path, default=REPO_ROOT / "outputs" / "baselines")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--space-repo", default=None)
    parser.add_argument("--env-repo", default=None)
    parser.add_argument("--screencheck-repo", default=None)
    parser.add_argument("--public", action="store_true", help="Publish repos publicly instead of private.")
    parser.add_argument("--dry-run", action="store_true", help="Stage locally and print commands (default).")
    parser.add_argument("--execute", action="store_true", help="Actually upload staged assets via HfApi.")
    args = parser.parse_args(argv)

    plan = stage_hf_assets(
        target=args.target,
        hf_user=args.hf_user,
        stage_dir=args.stage_dir,
        baselines_dir=args.baselines_dir,
        data_dir=args.data_dir,
        space_repo=args.space_repo,
        env_repo=args.env_repo,
        screencheck_repo=args.screencheck_repo,
    )
    uploaded = publish_staged(plan, execute=args.execute, public=args.public)
    print(json.dumps({"plan": plan, "uploaded": uploaded, "commands_pretty": [shlex.join(c) for c in plan["commands"]]},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
