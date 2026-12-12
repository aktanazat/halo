"""Stage the hash-pinned admitted mixed dataset and configure the C1 RunPod job."""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path

import yaml
from datasets import DatasetDict, load_from_disk
from c1_examples import expand_batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--world-size", type=int, choices=(2, 8), required=True)
    args = parser.parse_args()
    if args.sha256 not in {
        "d91c8e1b585e875477d81527136051d8d35264fdd0c8771eaf985b9f50741838",
        "7a82a00ec97e498bf430e75c7767a26fdd40147573530f72cb747111d5b72301",
    }:
        raise ValueError("Unexpected admitted C1 pack digest")
    digest = hashlib.sha256()
    with args.archive.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != args.sha256:
        raise ValueError("Admitted C1 pack digest mismatch")
    destination = Path("runpod-input/unpacked")
    destination.mkdir(parents=True, exist_ok=False)
    with tarfile.open(args.archive, "r:gz") as archive:
        members = [m for m in archive.getmembers() if m.name.startswith("src/admitted/")]
        archive.extractall(destination, members=members, filter="data")
    admitted = destination / "src/admitted"
    dataset = load_from_disk(str(admitted / "mixed"))
    if not isinstance(dataset, DatasetDict) or set(dataset) != {"train", "test"}:
        raise ValueError("Expected the admitted mixed train/test DatasetDict")
    if (len(dataset["train"]), len(dataset["test"])) != (6000, 300):
        raise ValueError("Unexpected admitted mixed split counts")
    for split in dataset.values():
        if set(split.column_names) != {"prompt", "tools", "images", "source"}:
            raise ValueError("Unexpected admitted mixed schema")
        if str(split.features["prompt"]) != "Value('string')" or str(split.features["tools"]) != "Value('string')":
            raise ValueError("Dataset lacks the audited JSON-string wire format")
    expanded = dataset.map(expand_batch, batched=True, batch_size=100,
                           remove_columns=dataset["train"].column_names)
    expanded_path = admitted / "mixed-per-action"
    expanded.save_to_disk(str(expanded_path))
    png = Path("png")
    if png.exists() or png.is_symlink():
        raise FileExistsError("Refusing to overwrite png path")
    png.symlink_to((admitted / "png").resolve(), target_is_directory=True)
    config = yaml.safe_load(Path("configs/c1.yaml").read_text(encoding="utf-8"))
    config.update(dataset=[str(expanded_path)], expert_parallel_size=args.world_size)
    if config["images_field"] != "images":
        raise ValueError("Explicit VLM detection must remain enabled")
    output = Path("runpod-input/c1-effective.yaml")
    output.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    metadata = {"schema": "labos.halo.c1-input.v1", "archive_sha256": args.sha256,
                "train_rows": 6000, "test_rows": 300,
                "train_actions": len(expanded["train"]), "test_actions": len(expanded["test"]),
                "expert_parallel_size": args.world_size,
                "config_sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
    Path("runpod-output").mkdir(parents=True, exist_ok=True)
    Path("runpod-output/run-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
