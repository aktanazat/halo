# General-capability pre-check

This is an **approximation, not the judges' regression check**. The competition says the judges run a general regression check but does not disclose its dataset, prompts, inference, metrics, thresholds, or implementation (`halo-private/AGENTS.md:130-137`). The reference benchmark driver is for optimization tracks, not evidence of the post-training regression protocol (`halo-private/AGENTS.md:121-127`). Halo's QA documentation names MMLU-Pro (`halo-private/agent-docs/training-methods/async-grpo/environments/tasks/qa-benchmarks.md:5-8`), and its environmental GRPO test takes the initial 200 test examples from `TIGER-Lab/MMLU-Pro` and labels up to ten options (`halo-private/tests/gpu/trainers/grpo/test_environmental_grpo_benchmarks.py:124-147`). This pre-check uses the same public subset as that test, not a claim about the judges' subset. It does not access the Lab OS sealed holdout.

The stock training image installs the locked dependencies (`halo-private/Dockerfile:290-298`); the declared packages include datasets, PyTorch and Transformers (`halo-private/pyproject.toml:19-50`). Halo's Gemma guide identifies the multimodal class for the 26B-A4B model and SDPA for its wide heads (`halo-private/agent-docs/models/gemma4.md:66-70,86-90`). This script uses local merged safetensors checkpoints, bf16, `AutoModelForMultimodalLM`, `AutoProcessor`, and SDPA. No server or extra package is required. It loads the checkpoints **one at a time**. Use the same stock image and GPU for both.

## Data preparation

The pinned public `TIGER-Lab/MMLU-Pro` revision below was verified against the Hub. The repository contains no benchmark copy. Stage it in a separate environment: `datasets==4.4.1`, used for the pilot export, changes Hugging Face Hub dependencies and must not replace those of the inference image.

```sh
export REV=b189ec765aa7ed75c8acfea42df31fdae71f97be
export WORK="$HOME/regression-work"
mkdir -p "$WORK"
export DATA="$WORK/mmlu-pro-test-first200.jsonl"
python -m venv "$WORK/data-venv"
. "$WORK/data-venv/bin/activate"
python -m pip install 'datasets==4.4.1'
python -c 'import os; from datasets import load_dataset; load_dataset("TIGER-Lab/MMLU-Pro", split="test[:200]", revision=os.environ["REV"])'
```

Export offline from that cache, outside the repository and checkpoint directories. Do not use a Lab OS holdout. This fails if the pinned revision is not cached.

```sh
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python - <<'PY'
import json
import os
from datasets import load_dataset

rows = load_dataset('TIGER-Lab/MMLU-Pro', split='test[:200]', revision=os.environ['REV'])
if len(rows) != 200:
    raise RuntimeError('expected 200 test rows')
with open(os.environ['DATA'], 'w', encoding='utf-8') as out:
    for row in rows:
        out.write(json.dumps({key: row[key] for key in ('question', 'options', 'answer_index')},
                             ensure_ascii=False, sort_keys=True) + '\n')
PY
sha256sum "$DATA"
deactivate
```

The pilot's export SHA-256 was `76dd0706b9a66178cbfc6aa3f3049dc51ffe56a077286e54ebd3ee9a189eb5a8`. Compare before using a regenerated export.

Supply that SHA-256 to the pre-check. The revision is recorded as operator-supplied provenance: the script checks the exported bytes against the supplied hash and validates the row schema and count, but cannot independently prove those bytes came from that Hub revision. Preserve the export and revision for reproducibility. Verify that this public test set was not used to tune the model; public benchmark contamination remains possible.

## Run

```sh
export BASE="/checkpoints/huggingface/hub/models--google--gemma-4-26B-A4B-it/snapshots/4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
export TUNED="/checkpoints/native-pilot-643f40d2ca674860a65ca4795ed6b25a/merged-bf16"
export DATA_SHA256="$(sha256sum "$DATA" | cut -d' ' -f1)"
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python evals/regression/precheck.py \
  --base "$BASE" --tuned "$TUNED" \
  --data "$DATA" --data-sha256 "$DATA_SHA256" \
  --dataset-revision "$REV" --out "$WORK/general-precheck.json"
```

These example paths are inside the private `screencheck-lora-smoke` Modal volume mounted at `/checkpoints`; access to that workspace and volume is required. The base is the cached revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`; the tuned checkpoint is the merged ScreenCheck LoRA smoke pilot, not Run A. A Run A checkpoint and its arguments are planned, not yet pinned here.

The pilot used Modal image `im-IvrrWPJ8uPMGI8CGAx4FBb` (PyTorch 2.9.1, Transformers 5.24.1, NumPy 2.5.5). Its CUDA base image config digest was `sha256:ea99449708fcb9ba38a11f98a230992a5b0aee359209f40766bbfcd8ccbee40d`; this is a config digest, not a captured OCI manifest digest. The Modal image ID, rather than a verified OCI digest, is the available inference-image identifier.

With that image and private volume available, this launches the pinned smoke pair on one H100. It requires an authorized Modal account and incurs GPU charges. The timeout bounds function runtime, not a provider-enforced dollar cap; monitor costs and stop the app if the authorized budget would be exceeded. It writes a result under a unique name in the volume.

```sh
cat > "$WORK/modal-precheck.py" <<'PY'
import argparse
import json
import os
from pathlib import Path
from uuid import uuid4
import modal

app = modal.App("regression-precheck")
volume = modal.Volume.from_name("screencheck-lora-smoke")
image = modal.Image.from_id("im-IvrrWPJ8uPMGI8CGAx4FBb")
if modal.is_local():
    image = image.add_local_file("evals/regression/precheck.py", "/root/precheck.py")

@app.function(image=image, gpu="H100", cpu=(4, 8), memory=(32768, 65536),
              timeout=2700, startup_timeout=90, retries=0, max_containers=1,
              volumes={"/checkpoints": volume})
def run():
    import precheck
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    work = Path("/checkpoints/regression-screencheck-pilot-20261202")
    args = argparse.Namespace(
        base=Path("/checkpoints/huggingface/hub/models--google--gemma-4-26B-A4B-it/snapshots/4d7ae4984b7db7de8f8457170b3f1a419ee76d52"),
        tuned=Path("/checkpoints/native-pilot-643f40d2ca674860a65ca4795ed6b25a/merged-bf16"),
        data=work / "mmlu-pro-test-first200.jsonl",
        data_sha256="76dd0706b9a66178cbfc6aa3f3049dc51ffe56a077286e54ebd3ee9a189eb5a8",
        dataset_revision="b189ec765aa7ed75c8acfea42df31fdae71f97be",
    )
    result = precheck.run(args)
    out = work / f"precheck-{uuid4().hex}.json"
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    volume.commit()
    print(out, json.dumps(result), flush=True)

@app.local_entrypoint()
def main():
    run.remote()
PY
modal run --timestamps "$WORK/modal-precheck.py"
```

Do not use an adapter-only folder. Both directories must contain `config.json` and merged `.safetensors` weights, plus processor and tokenizer files. The result records hashes of the weights and relevant config/tokenizer files. It verifies the data hash before loading either checkpoint and refuses invalid rows, invalid token mappings, non-finite scores, and incomplete runs. A top-choice tie or over-length input counts as incorrect for the affected model only; the other model keeps its result. The gate fails if either model has more than 2% invalid results. The output path must not be the input file or inside either checkpoint. An existing output is replaced with `error` before work starts. Exit 0 means `pass`; an inconclusive interval, measured regression, invalid coverage, or error exits 1. A failure to create the output itself also cannot produce a successful exit.

Each item uses a chat-formatted question and labeled options. The scorer takes the highest next-token logit among the available single-token answer letters, with no sampled generation or chain of thought. This is not Halo's generated-response grader and can rank models differently; separate tokenizer/chat-template changes can also affect results. Both models see the same 200 ordered items. The report gives accuracies and tuned-minus-base difference, plus a percentile 95% paired bootstrap interval from 10,000 resamples of item pairs using NumPy `default_rng(20261130)`. The conservative local rule is `pass` only when the lower interval bound is strictly greater than -0.05, a five-percentage-point non-inferiority margin. This margin is our pre-check policy, not a disclosed judge threshold. A `fail` can mean uncertainty rather than proof of regression. The fixed set is small and not a comprehensive general-capability evaluation.

**H100 measured pilot:** the smoke-adapter comparison took 201.44 seconds in the function including checkpoint hashes, with 48.71 seconds for base load and score and 41.96 seconds for tuned load and score. The original gate result used a superseded invalid-result rule and must not be used; see [PILOT_RESULT.md](PILOT_RESULT.md) for the audit, costs and limitations. This is a no-reasoning single-letter protocol, not the judges' undisclosed check or Run A, and its scores are not comparable to published benchmark accuracy. Public-data contamination is possible. Disk speed, sequence lengths, SDPA and model implementation can change runtime substantially; an OOM or unsupported model interface reports `error`, not a pass. The official regression check follows Run A, on the merged Run A model.
