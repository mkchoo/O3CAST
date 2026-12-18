"""Run python predict.py --time 2023051900 for one forecast or omit --time for the 2023 test set."""

import argparse
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

from dataset import LEADS, TIME_FORMAT, OzoneDataset, load_mask
from flow import RectifiedFlow, autocast
from simvp import SimVP


def load_models(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    simvp, flow = SimVP(), RectifiedFlow()
    # Research checkpoints also contain unused encoders. Require every active weight.
    weights = checkpoint["simvp_state_dict"]
    simvp.load_state_dict({key: weights[key] for key in simvp.state_dict()})
    flow.model.load_state_dict(checkpoint["ema_diffusion_state_dict"])
    return simvp.to(device).eval(), flow.to(device).eval()


def save_forecast(output, base, prediction, target):
    for i, lead in enumerate(LEADS):
        valid = base + timedelta(hours=lead)
        filename = f"O3_final_{base:%Y%m%d%H}_lead{lead:02d}_{valid:%Y%m%d_%H}.npz"
        fields = {"prediction": prediction[i]}
        if target is not None:
            fields["ground_truth"] = target[i]
        np.savez(output / filename, **fields)


@torch.inference_mode()
def predict(data, checkpoint, output, time=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = OzoneDataset(data, (time.year if time else 2023,))
    mask = load_mask(data).numpy()
    simvp, flow = load_models(checkpoint, device)
    output.mkdir(parents=True, exist_ok=True)
    times = [time] if time else dataset.times
    if not times:
        raise ValueError("No complete 2023 test samples found")

    squared_error, count = 0.0, 0
    for i, base in enumerate(times):
        stamp = base.strftime(TIME_FORMAT)
        if time is None:
            past, weather, target, missing, _ = dataset[i]
            target = dataset.denormalize(target[:, 0])
            target[missing[:, 0] | ~mask] = np.nan
        else:
            past, weather = dataset.inputs(base)
            target = None

        past = torch.from_numpy(past).unsqueeze(0).to(device)
        weather = torch.from_numpy(weather).unsqueeze(0).to(device)
        with autocast(device):
            forecast = simvp(past, weather)
            result = flow.sample(forecast, weather, [stamp])
        prediction = dataset.denormalize(result[0, :, 0].cpu().numpy())
        prediction[:, ~mask] = np.nan
        if target is not None:
            valid = np.isfinite(target)
            prediction[~valid] = np.nan
            squared_error += np.square(prediction[valid] - target[valid]).sum(dtype=np.float64)
            count += valid.sum()
        save_forecast(output, base, prediction, target)
        print(f"[{i + 1}/{len(times)}] Saved forecast for {stamp} UTC")

    if count:
        print(f"Test RMSE {(squared_error / count) ** 0.5:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("predictions"))
    parser.add_argument(
        "--time", type=lambda s: datetime.strptime(s, TIME_FORMAT), help="UTC YYYYMMDDHH"
    )
    args = parser.parse_args()
    predict(args.data, args.checkpoint, args.output, args.time)
