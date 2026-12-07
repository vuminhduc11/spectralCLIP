"""BigEarthNet v2.0 (reBEN) data module — 12-band Sentinel-2 multi-label loader.

This is a thin wrapper around :class:`torchgeo.datamodules.BigEarthNetDataModule`
(or :class:`torchgeo.datasets.BigEarthNet` directly) that:

1. Picks the 12-band Sentinel-2 stack in canonical order
   (B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B11, B12).
2. Returns the 19-class reBEN label as a binary tensor with the canonical
   class order from :mod:`spectralclip.prompts.reben_classes`.
3. Applies per-channel z-score normalisation by default.
4. Exposes a ``fraction`` knob for fast smoke tests on the laptop, and a
   helper to count per-class frequencies for the CB-ACL loss.

The full dataset (~118 GB) lives outside the repo under
``$SPECTRALCLIP_DATA_DIR/bigearthnet_v2``. See
[docs/SETUP.md](../../../docs/SETUP.md) for download instructions.

Implementation note:
The torchgeo API for BigEarthNet v2.0 has shifted between releases. To stay
robust we lazily import :class:`torchgeo.datasets.BigEarthNet` (which still
exposes the historically stable ``BigEarthNet`` interface) and adapt its
output. When torchgeo publishes a dedicated ``BigEarthNetV2`` class we can
switch to it without touching downstream code.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.enums import Resampling
from torch.utils.data import DataLoader, Dataset, Subset

from spectralclip.data.transforms import (
    BIGEARTHNET_S2_MEAN_REBEN,
    BIGEARTHNET_S2_STD_REBEN,
    NormalizeBands,
    NormalizeS1,
)
from spectralclip.prompts.reben_classes import REBEN_CLASS_NAMES, REBEN_NUM_CLASSES

#: Canonical Sentinel-2 band order — frozen project-wide.
#: B10 (cirrus) is not part of BigEarthNet v2.0.
S2_BAND_ORDER: tuple[str, ...] = (
    "B01", "B02", "B03", "B04", "B05", "B06",
    "B07", "B08", "B8A", "B09", "B11", "B12",
)

#: Canonical Sentinel-1 band order. Frozen as (VV, VH) — note this is the
#: reverse of what an alphabetical ``sorted()`` over the patch directory
#: returns, which is how torchgeo orders them.
S1_BAND_ORDER: tuple[str, ...] = ("VV", "VH")

#: Native reBEN patch size at 10 m. Lower-resolution S2 bands are resampled up.
PATCH_SIZE: tuple[int, int] = (120, 120)

#: reBEN split names in ``metadata.parquet`` differ from ours for validation.
_SPLIT_NAMES: dict[str, str] = {"train": "train", "val": "validation", "test": "test"}


def _resolve_data_root(data_root: str | os.PathLike[str] | None) -> Path:
    if data_root is not None:
        return Path(data_root).expanduser().resolve()
    env = os.environ.get("SPECTRALCLIP_DATA_DIR")
    if env:
        return (Path(env) / "bigearthnet_v2").expanduser().resolve()
    raise EnvironmentError(
        "BigEarthNet v2.0 root unspecified. Either pass `data_root=...` or set the "
        "SPECTRALCLIP_DATA_DIR environment variable (see docs/SETUP.md)."
    )


@dataclass
class BigEarthNetV2Config:
    """Configuration for the BigEarthNet v2.0 data module."""

    data_root: str | None = None
    split: str = "train"  # one of {"train", "val", "test"}
    # {"s2", "s1", "all"}. "s2" (default) keeps the phase-1 torchgeo path and
    # yields {"image", "label"}; "all" yields {"s1", "s2", "label"} via
    # ReBENMultiModalDataset.
    bands: str = "s2"
    # With bands="all": read the arrays written by scripts/pack_reben.py from
    # <data_root>_packed instead of 14 GeoTIFFs per sample (see PackedReBENDataset).
    packed: bool = False
    fraction: float = 1.0
    image_size: int = 120  # native BigEarthNet patch size
    batch_size: int = 64
    num_workers: int = 4
    pin_memory: bool = True
    shuffle: bool = True
    drop_last: bool = True
    normalize: bool = True
    transforms: list[Callable] = field(default_factory=list)
    seed: int = 42

    # Sentinel-1 normalisation, only used when ``bands == "all"``. None falls
    # back to the measured constants in ``transforms.NormalizeS1``; keeping the
    # numbers live in config rather than being hardcoded.
    s1_mean: list[float] | None = None
    s1_std: list[float] | None = None
    s1_clip: list[list[float]] | None = None

    # Sentinel-2 normalisation. None means "pick by path": the multi-modal path
    # uses statistics measured on reBEN, the Sentinel-2-only path keeps the
    # BigEarthNet v1 constants that phase-1 results were produced with.
    s2_mean: list[float] | None = None
    s2_std: list[float] | None = None


def _read_band(dataset) -> np.ndarray:
    """Read band 1 of an open rasterio dataset as ``(120, 120)`` float32.

    20 m / 60 m Sentinel-2 bands are resampled up bilinearly. GDAL resamples in
    the source dtype, so Sentinel-2 comes back as whole DN even after
    interpolation (verified on real patches 05/10/2026) — which is why uint16
    packing is lossless. Sentinel-1 is float32 dB and stays fractional; the
    output dtype is float32 rather than torchgeo's int32 — see
    :class:`ReBENMultiModalDataset` for why that matters. Shared with
    ``scripts/pack_reben.py`` so packed and file-based samples decode alike.
    """
    return dataset.read(
        indexes=1,
        out_shape=PATCH_SIZE,
        out_dtype="float32",
        resampling=Resampling.bilinear,
    )


def _read_stack(paths: list[Path]) -> torch.Tensor:
    """Read one band per path into a ``(C, 120, 120)`` float32 tensor."""
    arrays = []
    for path in paths:
        with rasterio.open(path) as dataset:
            arrays.append(_read_band(dataset))
    return torch.from_numpy(np.stack(arrays, axis=0))


def _multi_hot(names, class_index: dict[str, int]) -> torch.Tensor:
    target = torch.zeros(REBEN_NUM_CLASSES, dtype=torch.int64)
    for name in names:
        target[class_index[name]] = 1
    return target


class ReBENMultiModalDataset(Dataset):
    """Paired Sentinel-1 + Sentinel-2 patches from BigEarthNet v2.0 (reBEN).

    Yields ``{"s1": (2,120,120), "s2": (12,120,120), "label": (19,)}``.
    Pairing comes straight from the official ``metadata.parquet`` (``s1_name``
    is populated for every row), so no name matching is needed here.

    Why not :class:`torchgeo.datasets.BigEarthNetV2` with ``bands="all"``:

    1. Its ``_load_image`` reads every band with ``out_dtype='int32'``.
       Harmless for Sentinel-2 DN, but it **truncates** the float32 dB values
       of Sentinel-1 (−16.3912 → −16), collapsing a ~30 dB dynamic range onto
       ~30 discrete levels.
    2. Its ``__getitem__`` always loads the CORINE reference map, which we
       never use for training — one extra GeoTIFF open on top of 14 per sample,
       and I/O is the binding constraint on this dataset.
    3. It orders the two S1 files with ``sorted()``, i.e. VH before VV.

    Fixing 1–3 on a subclass is possible, but the subclass would have to stay
    picklable for Windows ``spawn`` DataLoader workers, which rules out
    building it lazily inside a function. Resolving the paths here is both
    shorter and explicit: band order comes from :data:`S2_BAND_ORDER` and
    :data:`S1_BAND_ORDER` rather than from a sort function.

    The Sentinel-2-only path still uses torchgeo (see
    :meth:`BigEarthNetV2Module.setup`) so phase-1 numbers stay reproducible.
    """

    def __init__(
        self,
        root: Path,
        split: str,
        transforms: Callable[[dict], dict] | None = None,
    ) -> None:
        import pandas as pd  # heavy; only needed when a real dataset is built

        if split not in _SPLIT_NAMES:
            raise ValueError(f"split must be one of {tuple(_SPLIT_NAMES)}, got {split!r}")
        self.root = Path(root)
        self.transforms = transforms

        frame = pd.read_parquet(
            self.root / "metadata.parquet",
            columns=["patch_id", "s1_name", "labels", "split"],
        )
        frame = frame[frame["split"] == _SPLIT_NAMES[split]]
        # Plain lists rather than a DataFrame: DataLoader workers pickle the
        # whole dataset on Windows, and lists survive that more cheaply.
        self.patch_ids: list[str] = frame["patch_id"].tolist()
        self.s1_names: list[str] = frame["s1_name"].tolist()
        self.labels: list[list[str]] = [list(x) for x in frame["labels"]]
        self._class_index = {name: i for i, name in enumerate(REBEN_CLASS_NAMES)}

    def __len__(self) -> int:
        return len(self.patch_ids)

    def subsample(self, indices) -> "ReBENMultiModalDataset":
        """Return a new dataset holding only ``indices``.

        Preferred over :class:`torch.utils.data.Subset`. Windows spawns
        DataLoader workers, so the entire dataset object is pickled into each
        one; a ``Subset`` keeps a reference to the full 237 871-row lists, which
        meant several hundred MB of pickle per worker and minutes of start-up
        before the first batch — even for a 200-patch smoke run.
        """
        clone = object.__new__(type(self))
        clone.root = self.root
        clone.transforms = self.transforms
        clone._class_index = self._class_index
        clone.patch_ids = [self.patch_ids[i] for i in indices]
        clone.s1_names = [self.s1_names[i] for i in indices]
        clone.labels = [self.labels[i] for i in indices]
        return clone

    def __getitem__(self, index: int) -> dict:
        patch_id, s1_name = self.patch_ids[index], self.s1_names[index]
        s2_dir = self.root / "BigEarthNet-S2" / "_".join(patch_id.split("_")[:-2]) / patch_id
        s1_dir = self.root / "BigEarthNet-S1" / "_".join(s1_name.split("_")[:-3]) / s1_name

        sample = {
            "s2": _read_stack([s2_dir / f"{patch_id}_{b}.tif" for b in S2_BAND_ORDER]),
            "s1": _read_stack([s1_dir / f"{s1_name}_{b}.tif" for b in S1_BAND_ORDER]),
            "label": _multi_hot(self.labels[index], self._class_index),
            "patch_id": self.patch_ids[index],
        }
        if self.transforms is not None:
            sample = self.transforms(sample)
        return sample


#: Bands written per patch by ``scripts/pack_reben.py``: 12 Sentinel-2 + 2 Sentinel-1.
PACKED_BANDS_PER_PATCH = len(S2_BAND_ORDER) + len(S1_BAND_ORDER)

#: Packed sets: the three official splits (test is touched once, for the final
#: model — chapter 1, section 1.4.5e), plus every cloud/shadow patch reBEN
#: excluded from its splits (the real-cloud set).
PACKED_SETS: tuple[str, ...] = ("train", "val", "test", "cloudy")


class PackedReBENDataset(Dataset):
    """Same samples as :class:`ReBENMultiModalDataset`, read from packed arrays.

    7.7 M small GeoTIFFs on the D: HDD cap the file-based loader at ~8
    patches/s (measured 05/10/2026) because every file costs a disk seek.
    ``scripts/pack_reben.py`` decodes each band once with :func:`_read_band`
    and stores it in one contiguous array per set:

    - ``{set}_s2.npy``   uint16  ``(N, 12, 120, 120)`` — lossless (see _read_band)
    - ``{set}_s1.npy``   float16 ``(N, 2, 120, 120)``  — dB, ≤ 0.016 dB error
    - ``{set}_done.npy`` uint8   ``(N,)`` — bands written; must all be 14
    - ``{set}_index.parquet`` — ``patch_id``, ``s1_name``, ``labels``, ``split``

    The arrays are memory-mapped lazily inside each DataLoader worker
    (a memmap would otherwise be pickled by value on Windows ``spawn``).
    ``only_split`` keeps the rows of one source split, e.g. the validation
    part of ``cloudy``.
    """

    def __init__(
        self,
        packed_dir: Path,
        name: str,
        transforms: Callable[[dict], dict] | None = None,
        only_split: str | None = None,
    ) -> None:
        import pandas as pd

        if name not in PACKED_SETS:
            raise ValueError(f"name must be one of {PACKED_SETS}, got {name!r}")
        self.packed_dir = Path(packed_dir)
        self.name = name
        self.transforms = transforms
        self._class_index = {c: i for i, c in enumerate(REBEN_CLASS_NAMES)}

        done = np.load(self.packed_dir / f"{name}_done.npy")
        if not (done == PACKED_BANDS_PER_PATCH).all():
            missing = int((done != PACKED_BANDS_PER_PATCH).sum())
            raise RuntimeError(
                f"{name}: {missing} patches incomplete in {self.packed_dir}; rerun scripts/pack_reben.py"
            )
        frame = pd.read_parquet(self.packed_dir / f"{name}_index.parquet")
        rows = np.arange(len(frame))
        if only_split is not None:
            rows = rows[(frame["split"] == _SPLIT_NAMES.get(only_split, only_split)).to_numpy()]
        self.rows: list[int] = rows.tolist()
        self.labels: list[list[str]] = [list(frame["labels"].iat[r]) for r in self.rows]
        self.patch_ids: list[str] = [frame["patch_id"].iat[r] for r in self.rows]
        self._s2 = self._s1 = None

    def __len__(self) -> int:
        return len(self.rows)

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_s2"] = state["_s1"] = None  # re-mapped in the worker
        return state

    def subsample(self, indices) -> "PackedReBENDataset":
        clone = object.__new__(type(self))
        clone.__dict__.update(self.__getstate__())
        clone.rows = [self.rows[i] for i in indices]
        clone.labels = [self.labels[i] for i in indices]
        clone.patch_ids = [self.patch_ids[i] for i in indices]
        return clone

    def __getitem__(self, index: int) -> dict:
        if self._s2 is None:
            self._s2 = np.load(self.packed_dir / f"{self.name}_s2.npy", mmap_mode="r")
            self._s1 = np.load(self.packed_dir / f"{self.name}_s1.npy", mmap_mode="r")
        row = self.rows[index]
        sample = {
            "s2": torch.from_numpy(self._s2[row].astype(np.float32)),
            "s1": torch.from_numpy(self._s1[row].astype(np.float32)),
            "label": _multi_hot(self.labels[index], self._class_index),
            "patch_id": self.patch_ids[index],
        }
        if self.transforms is not None:
            sample = self.transforms(sample)
        return sample


class _SampleTransform:
    """Top-level (picklable) transform used by `BigEarthNetV2Module`.

    Replaces an inner-function closure that DataLoader workers could not
    pickle on Windows (multiprocessing.spawn). Kept as a private class so the
    public API of the module is unchanged.

    Handles both sample layouts: ``{"image", "label"}`` from the torchgeo
    Sentinel-2 path, and ``{"s1", "s2", "label"}`` from
    :class:`ReBENMultiModalDataset`. User-supplied transforms are applied to
    the **optical** stream only — they were written for a 12-band stack and
    would be meaningless on a 2-channel SAR one.
    """

    def __init__(
        self,
        normalize,
        user_transforms: tuple[Callable, ...],
        normalize_s1=None,
    ) -> None:
        self.normalize = normalize
        self.user_transforms = user_transforms
        self.normalize_s1 = normalize_s1

    def __call__(self, sample: dict) -> dict:
        for key in ("image", "s2"):
            if key not in sample:
                continue
            image = sample[key].to(torch.float32)
            if self.normalize is not None:
                image = self.normalize(image)
            for t in self.user_transforms:
                image = t(image)
            sample[key] = image

        if "s1" in sample:
            radar = sample["s1"].to(torch.float32)
            if self.normalize_s1 is not None:
                radar = self.normalize_s1(radar)
            sample["s1"] = radar
        return sample


class BigEarthNetV2Module:
    """Lightweight data module providing one Dataset per split + DataLoader factories.

    The class deliberately mirrors a small subset of the PyTorch Lightning
    ``LightningDataModule`` API so it composes with our Hydra configs but
    does not depend on Lightning itself (we may add a Lightning trainer in a
    later phase).
    """

    def __init__(self, cfg: BigEarthNetV2Config) -> None:
        self.cfg = cfg
        self._normalize = self._build_s2_normalizer() if cfg.normalize else None
        self._normalize_s1 = self._build_s1_normalizer() if cfg.normalize else None
        self._train: Dataset | None = None
        self._val: Dataset | None = None
        self._test: Dataset | None = None
        self._class_frequencies: torch.Tensor | None = None

    def _build_s2_normalizer(self) -> NormalizeBands:
        """Build the S2 normaliser, preferring config values over the defaults.

        With nothing in config the choice follows the path: ``bands="all"``
        (phase 2) gets the constants measured on reBEN, anything else keeps the
        BigEarthNet v1 constants so phase-1 results stay reproducible.
        """
        mean, std = self.cfg.s2_mean, self.cfg.s2_std
        if mean is None and std is None and self.cfg.bands == "all":
            mean, std = BIGEARTHNET_S2_MEAN_REBEN, BIGEARTHNET_S2_STD_REBEN
        kwargs = {}
        if mean is not None:
            kwargs["mean"] = tuple(mean)
        if std is not None:
            kwargs["std"] = tuple(std)
        return NormalizeBands(**kwargs)

    def _build_s1_normalizer(self) -> NormalizeS1:
        """Build the S1 normaliser, preferring config values over the defaults."""
        kwargs = {}
        if self.cfg.s1_mean is not None:
            kwargs["mean"] = tuple(self.cfg.s1_mean)
        if self.cfg.s1_std is not None:
            kwargs["std"] = tuple(self.cfg.s1_std)
        if self.cfg.s1_clip is not None:
            kwargs["clip"] = tuple(tuple(pair) for pair in self.cfg.s1_clip)
        return NormalizeS1(**kwargs)

    # ------------------------------------------------------------------ setup

    def setup(self, stage: str | None = None) -> None:
        """Materialise the requested splits.

        Args:
            stage: ``"fit"`` builds train + val; ``"validate"`` builds val;
                ``"test"`` builds test; ``None`` builds all three.
        """
        # torchgeo 0.9.0 ships `BigEarthNetV2` for the reBEN v2.0 release on
        # Zenodo 10891137 (directories `BigEarthNet-S1/`, `BigEarthNet-S2/`,
        # `Reference_Maps/`, `metadata.parquet`). The older `BigEarthNet`
        # class only knows about v1.0 (separate Zenodo record, `*-v1.0`
        # subdirs, CSV splits) and will raise DatasetNotFoundError on our
        # data layout.
        root = _resolve_data_root(self.cfg.data_root)
        if not root.exists():
            raise FileNotFoundError(
                f"BigEarthNet v2.0 root not found at {root}. "
                "Run scripts/download_bigearthnet_v2.ps1 (or .sh) on the workstation."
            )

        if self.cfg.bands == "all" and self.cfg.packed:
            packed_dir = root.with_name(root.name + "_packed")

            def build(split: str) -> Dataset:
                return PackedReBENDataset(packed_dir, split, self._wrap_transforms())
        elif self.cfg.bands == "all":
            # Paired S1+S2. Deliberately does NOT go through torchgeo — see
            # ReBENMultiModalDataset for the three reasons.
            def build(split: str) -> Dataset:
                return ReBENMultiModalDataset(root, split, self._wrap_transforms())
        else:
            from torchgeo.datasets import BigEarthNetV2  # imported lazily

            # BigEarthNetV2 has 19 classes hard-coded (no num_classes parameter)
            # and otherwise matches the v1 BigEarthNet signature.
            common: dict = {
                "root": str(root),
                "bands": self.cfg.bands,
                "transforms": self._wrap_transforms(),
                "download": False,
                "checksum": False,
            }

            def build(split: str) -> Dataset:
                return BigEarthNetV2(split=split, **common)

        if stage in (None, "fit"):
            self._train = self._sub_sample(build("train"))
            self._val = build("val")
        if stage in (None, "validate"):
            self._val = build("val")
        if stage in (None, "test"):
            self._test = build("test")

    def _wrap_transforms(self) -> "_SampleTransform":
        """Compose normalisation and user-supplied transforms into one callable.

        Returns a picklable class instance (NOT a closure) so DataLoader workers
        can `spawn` it on Windows. PyTorch's Windows multiprocessing backend
        pickles the whole Dataset (with its `transforms`) into each worker;
        a local function captured by a closure raises
        `AttributeError: Can't pickle local object` at the first batch.
        """
        return _SampleTransform(
            self._normalize, tuple(self.cfg.transforms), self._normalize_s1
        )

    def _sub_sample(self, dataset: Dataset) -> Dataset:
        if self.cfg.fraction >= 1.0:
            return dataset
        n = len(dataset)  # type: ignore[arg-type]
        k = max(1, int(round(self.cfg.fraction * n)))
        gen = torch.Generator().manual_seed(self.cfg.seed)
        perm = torch.randperm(n, generator=gen)[:k].tolist()
        # Materialise rather than wrap where the dataset supports it — see
        # ReBENMultiModalDataset.subsample for why Subset is expensive here.
        if hasattr(dataset, "subsample"):
            return dataset.subsample(perm)
        return Subset(dataset, perm)

    # ---------------------------------------------------------------- loaders

    def train_dataloader(self) -> DataLoader:
        if self._train is None:
            self.setup("fit")
        assert self._train is not None
        return DataLoader(
            self._train,
            batch_size=self.cfg.batch_size,
            num_workers=self.cfg.num_workers,
            shuffle=self.cfg.shuffle,
            drop_last=self.cfg.drop_last,
            pin_memory=self.cfg.pin_memory,
        )

    def val_dataloader(self) -> DataLoader:
        if self._val is None:
            self.setup("validate")
        assert self._val is not None
        return DataLoader(
            self._val,
            batch_size=self.cfg.batch_size,
            num_workers=self.cfg.num_workers,
            shuffle=False,
            drop_last=False,
            pin_memory=self.cfg.pin_memory,
        )

    def test_dataloader(self) -> DataLoader:
        if self._test is None:
            self.setup("test")
        assert self._test is not None
        return DataLoader(
            self._test,
            batch_size=self.cfg.batch_size,
            num_workers=self.cfg.num_workers,
            shuffle=False,
            drop_last=False,
            pin_memory=self.cfg.pin_memory,
        )

    # -------------------------------------------------------- class frequencies

    def class_frequencies(self) -> torch.Tensor:
        """Number of positive samples per class on the *current* training subset.

        Computed lazily and cached. Used by the CB-ACL loss to derive
        class-balanced weights and per-class temperatures.
        """
        if self._class_frequencies is not None:
            return self._class_frequencies
        if self._train is None:
            self.setup("fit")
        assert self._train is not None
        counts = torch.zeros(REBEN_NUM_CLASSES, dtype=torch.int64)
        for sample in _iter_dataset(self._train):
            counts += sample["label"].to(torch.int64)
        self._class_frequencies = counts
        return counts


def _iter_dataset(dataset: Dataset):
    """Iterate over a Dataset / Subset emitting ``sample`` dicts."""
    if hasattr(dataset, "__iter__"):
        try:
            yield from dataset  # type: ignore[misc]
            return
        except TypeError:
            pass
    n = len(dataset)  # type: ignore[arg-type]
    for i in range(n):
        yield dataset[i]
