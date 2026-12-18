"""Ozone and RDAPS forecasts initialized at 00 or 12 UTC, March through October.

The data root contains LGBM_O3_6km/<year>, RDAPS_new/300x300 and the study mask.
Each O3 file holds a single 360 x 360 map. Each RDAPS file holds seven 300 x 300
maps for one initialization and lead. Both use training-set z-scores.
"""

import csv
import json
import re
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

# Insertion order is the input channel order, independent of the NPZ and CSV order.
VARIABLES = {
    "t2m": ("tp", "t", "2t", "temperature", "temp"),
    "rh": ("r", "relativehumidity", "humidity"),
    "u10": ("10u", "u10m", "ucomponentofwindheightaboveground"),
    "v10": ("10v", "v10m", "vcomponentofwindheightaboveground"),
    "maxgust": ("gust", "fg10", "windgust"),
    "sp": ("surfacepressure", "pres", "pressure"),
    "blh": ("hpbl", "pblh", "pbl", "boundarylayerheight", "planetaryboundarylayerheight"),
}
HISTORY = range(-69, 1, 3)
LEADS = range(3, 73, 3)
TIME_FORMAT = "%Y%m%d%H"


def load_mask(root):
    with np.load(root / "studyarea_mask_6km_NEA_Domain02_360x360.npz") as data:
        mask = data["studyarea_mask"].astype(bool)
    if mask.shape != (360, 360) or not mask.any():
        raise ValueError("Expected a nonempty 360 x 360 study mask")
    return torch.from_numpy(mask)


def variable_keys(keys):
    """Match the RDAPS file and CSV columns in checkpoint channel order."""
    names = {re.sub("[^a-z0-9]", "", key.lower()): key for key in keys}
    for variable, aliases in VARIABLES.items():
        for key in (variable, *aliases):
            if key in names:
                yield names[key]
                break
        else:
            raise KeyError(f"Missing RDAPS variable {variable} in {list(keys)}")


def stats(row):
    mean, std = np.float64(row["mean"]), np.float64(row["std"])
    if not np.isfinite([mean, std]).all() or std <= 0:
        raise ValueError(f"Invalid normalization statistics in {row}")
    return mean, std


def weather_stats(root):
    path = root / "RDAPS_new/global_stats_meteo_240x240_2020-2021.csv"
    with path.open(encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        labels = ("variable", "var", "name", "vars", "index")
        column = next((k for k in labels if k in reader.fieldnames), reader.fieldnames[0])
        rows = {row[column]: row for row in reader}
    values = [stats(rows[key]) for key in variable_keys(rows)]
    return np.array(values, dtype=np.float32).T[:, :, None, None]


def normalize(x, mean, std):
    z = (x - mean) / (std + 1e-8)
    return np.nan_to_num(z, nan=0, posinf=0, neginf=0).astype(np.float32)


def index_files(root, years):
    ozone, rdaps = {}, {}
    for year in years:
        for path in (root / "LGBM_O3_6km" / str(year)).rglob("*.npz"):
            match = re.search(r"(\d{8}_\d{2})\.npz$", path.name)
            if match:
                stamp = datetime.strptime(match[1], "%Y%m%d_%H")
                if stamp in ozone:
                    raise ValueError(f"Duplicate ozone time in {path}")
                ozone[stamp] = path

    for path in (root / "RDAPS_new" / "300x300").rglob("NEA_RDAPS_*.npz"):
        match = re.fullmatch(r"NEA_RDAPS_(\d{10})_f(\d{3})_(\d{10})\.npz", path.name)
        if not match or int(match[1][:4]) not in years:
            continue
        base, lead = datetime.strptime(match[1], TIME_FORMAT), int(match[2])
        if (base + timedelta(hours=lead)).strftime(TIME_FORMAT) != match[3]:
            raise ValueError(f"Inconsistent RDAPS valid time in {path}")
        if (base, lead) in rdaps:
            raise ValueError(f"Duplicate RDAPS forecast in {path}")
        rdaps[base, lead] = path
    return ozone, rdaps


class OzoneDataset(Dataset):
    """Read raw NPZ files or reuse an existing normalized RDAPS memory map."""

    def __init__(self, root, years):
        root = Path(root)
        path = root / "LGBM_O3_6km/global_stats_2020-2021.csv"
        with path.open(encoding="utf-8-sig") as file:
            self.mean, self.std = stats(next(csv.DictReader(file)))
        split = "years_" + "-".join(map(str, years))
        cache = root / "cache/model_final2_240_zscore_v1/rdaps" / split
        self.cached = cache.is_dir()
        if self.cached:
            self._open_cache(cache)
        else:
            self.weather_stats = weather_stats(root)
            self.ozone, self.rdaps = index_files(root, years)
            self.times = sorted(filter(self._complete, self.ozone), key=lambda t: (t.hour, t))
        self.indices = {time: i for i, time in enumerate(self.times)}

    def _complete(self, base):
        if base.hour not in (0, 12) or not 3 <= base.month <= 10:
            return False
        if (base + timedelta(hours=72)).month > 10:
            return False
        return all(base + timedelta(hours=h) in self.ozone for h in range(-69, 73, 3)) and all(
            (base, lead) in self.rdaps for lead in LEADS
        )

    def _open_cache(self, folder):
        meta = json.loads((folder / "manifest.json").read_text())
        required = {
            "complete": True,
            "meteo_source": "rdaps",
            "meteo_var_list": list(VARIABLES),
            "n_frames_input": 24,
            "n_frames_output": 24,
            "step_hours": 3,
            "base_hours": [0, 12],
            "meteo_crop": [30, 270, 30, 270],
            "norm_mode": "zscore",
            "meteo_norm_mode": "zscore",
        }
        for key, value in required.items():
            if meta.get(key) != value:
                raise ValueError(f"Incompatible {key} in {folder}")
        with np.load(folder / "index.npz") as index:
            utc = index["sample_time_ns"].astype("datetime64[ns]")
            self.times = utc.astype("datetime64[s]").tolist()
            self.history = index["input_o3_indices"]
            self.future = index["target_o3_indices"]
            self.leads = index["meteo_indices"]
        self.ozone = np.load(folder / "o3_data.npy", mmap_mode="r")
        self.missing = np.load(folder / "o3_missing.npy", mmap_mode="r")
        self.rdaps = np.load(folder / "meteo_data.npy", mmap_mode="r")

    def _read_ozone(self, base, offsets):
        frames = []
        for hours in offsets:
            with np.load(self.ozone[base + timedelta(hours=hours)]) as data:
                frames.append(data[data.files[0]].squeeze())
        return np.stack(frames)[:, None]

    def _read_rdaps(self, base):
        frames = []
        for lead in LEADS:
            with np.load(self.rdaps[base, lead]) as data:
                fields = [data[k].squeeze()[30:270, 30:270] for k in variable_keys(data.files)]
            frames.append(np.stack(fields))
        return normalize(np.stack(frames), *self.weather_stats)

    def inputs(self, base):
        """Forecasting only needs ozone through the initialization time."""
        if self.cached:
            if base not in self.indices:
                raise ValueError(f"No cached RDAPS sample for {base} UTC")
            i = self.indices[base]
            return self.ozone[self.history[i]], self.rdaps[self.leads[i]]
        try:
            past = self._read_ozone(base, HISTORY)
            return normalize(past, self.mean, self.std), self._read_rdaps(base)
        except KeyError as exc:
            raise ValueError(f"Incomplete inputs for {base} UTC, missing {exc}") from exc

    def denormalize(self, ozone):
        return ozone * float(self.std) + float(self.mean)

    def __len__(self):
        return len(self.times)

    def __getitem__(self, i):
        base = self.times[i]
        past, weather = self.inputs(base)
        if self.cached:
            target = self.ozone[self.future[i]]
            missing = self.missing[self.future[i]]
        else:
            raw = self._read_ozone(base, LEADS)
            target = normalize(raw, self.mean, self.std)
            missing = ~np.isfinite(raw)
        return past, weather, target, missing, base.strftime(TIME_FORMAT)
