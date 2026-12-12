"""Shared TRAIN reservations and grayscale PNG encoding for imaging instruments."""

from io import BytesIO

from PIL import Image


IMAGING_TRAIN_INDICES = {
    "fib_sem": range(6520600, 6520750), "fib_sem_hard": range(6520750, 6520900),
    "industrial_ct": range(6537750, 6538000), "industrial_ct_hard": range(6538000, 6538300),
}
OVERNIGHT_TRAIN_INDICES = range(6_557_000, 6_560_000)


def require_imaging_train_seed(domain, seed, split):
    if split == "train":
        indices = IMAGING_TRAIN_INDICES[domain]
        if seed not in indices and seed not in OVERNIGHT_TRAIN_INDICES:
            raise ValueError(f"{domain} seed {seed} is outside its reserved TRAIN allocation "
                             f"[{indices.start}, {indices.stop}).")


def grayscale_png(raster):
    with BytesIO() as stream:
        Image.fromarray(raster).save(stream, format="PNG")
        return stream.getvalue()
