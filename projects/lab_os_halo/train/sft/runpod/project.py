"""Conservative Run A cost projection from a completed, matching H200 probe."""

import math


def project(metrics, profile, hourly_usd, epochs, *, attention_only=False):
    if (
        metrics.get("mode") != "probe"
        or metrics.get("completed") is not True
        or metrics.get("dataset_sha256") != profile["data_sha256"]
        or metrics.get("manifest_sha256") != profile["manifest_sha256"]
        or metrics.get("revision") != "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
        or "H200" not in metrics.get("gpu", "")
        or metrics.get("lora_rank") != 16
        or metrics.get("lora_alpha") != 32
        or metrics.get("gradient_accumulation") != 8
        or metrics.get("attention_only") is not attention_only
    ):
        raise ValueError("Probe does not match the required completed H200 recipe")
    if not math.isfinite(hourly_usd) or hourly_usd < 5.29 or epochs not in (1, 2):
        raise ValueError("Invalid conservative live rate or epoch count")
    rows = metrics.get("micro_steps", [])
    longest = sorted(profile["records"], key=lambda x: (-x["tokens"], x["seed"]))[:8]
    if (
        len(rows) != 32
        or len(metrics.get("steps", [])) != 4
        or [r["seed"] for r in rows[:8]] != [r["seed"] for r in longest]
        or len({r["seed"] for r in rows}) != 32
    ):
        raise ValueError(
            "Probe did not complete eight longest plus 24 distinct sampled micro-steps"
        )
    steady = rows[12:]
    if any(not r.get("steady_sample") or r["seconds"] <= 0 or r["tokens"] <= 0 for r in steady):
        raise ValueError("Invalid steady-state sample")
    tokens_per_second = sum(x["tokens"] for x in steady) / sum(x["seconds"] for x in steady)
    setup = metrics["setup_seconds"]
    if not math.isfinite(setup) or setup < 0:
        raise ValueError("Invalid setup duration")
    projected_seconds = setup + epochs * profile["total_tokens"] / tokens_per_second
    projected_cost = projected_seconds * hourly_usd / 3600
    return {
        "epochs": epochs,
        "setup_seconds": setup,
        "tokens_per_second": tokens_per_second,
        "corpus_tokens_per_epoch": profile["total_tokens"],
        "projected_seconds": projected_seconds,
        "hourly_usd": hourly_usd,
        "projected_cost_usd": projected_cost,
        "under_60_usd": projected_cost <= 60.0,
    }
