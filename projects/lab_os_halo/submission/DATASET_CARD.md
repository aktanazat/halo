# Lab OS dataset card pointer

All instruments, data and replays are simulated. No real hardware was used.

For the White Circle Halo Competition entry, the [competition dataset card](../../../competition/DATASET_CARD.md) documents the training data of the final nominee and its ancestors, the CSTR split and the two Manual2Driver grading-path incidents. The rows are published as labos-halo/lab-os-train, revision e7150ff672e5524162f986b6e2c86b0b5232818f. This legacy export template does not identify attached rows as B100 data. The [reproduction notes](../REPRODUCE.md) record hashes for historical generator checks, not for B100's training data.

For B100, CSTR episodes were excluded from the audited training datasets. Later CSTR work uses separate TRAIN cases; this is not a claim that the entire instrument was held out for a model trained on those cases.
