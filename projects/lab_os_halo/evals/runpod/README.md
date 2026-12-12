# RunPod paired evaluation

The pod evaluates HPLC, PPMS, potentiostat, CSTR and ScreenCheck: 88 cases and 264 pairs. Manual2Driver runs separately in an isolated environment because its generated code is untrusted: four cases and 12 pairs. Disclose the split when combining results under the frozen manifest.

The base snapshot is downloaded anonymously at the pinned revision and LFS-verified using `train/sft/runpod/native_train.py`. Supply a verified merged BF16 checkpoint archive and a Git bundle containing the pinned upstream commit. Choose an even GPU count from measured fit; Run A memory results are pending. `--ref` must identify a committed LabOS revision containing this script.

```sh
python evals/runpod/serve_pair.py --dry-run \
  --gpu "$GPU" --gpu-count "$GPU_COUNT" --run-id "$RUN_ID" --ref "$LABOS_COMMIT" \
  --tuned-blob "$TUNED_BLOB" --tuned-sha256 "$TUNED_SHA256" --tuned-subdir "$TUNED_SUBDIR" \
  --lab-os-bundle "$LAB_OS_BUNDLE" --lab-os-sha256 "$BUNDLE_SHA256"
```

The live-price preview creates no pod; launch requires separate authorization. The lifetime limit uses the runner's deadman and watchdog but is not a guaranteed billing cap.

The runner exports `vault/runpod/<run_id>/outputs.tar.gz` with `eval/` inside and records its SHA-256 in `blob-manifest.json`.
