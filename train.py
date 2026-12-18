"""Train O3Cast with future RDAPS forecasts. Run python train.py --data data"""

import argparse
from copy import deepcopy
from itertools import chain
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from dataset import OzoneDataset, load_mask
from flow import RectifiedFlow, autocast
from simvp import SimVP


def weighted_mse(forecast, target):
    """Emphasize above-average ozone over the full standardized field."""
    weights = target.clamp(0, 20).exp()
    errors = (forecast.float() - target).square()
    return (weights * errors).sum() / weights.sum()


@torch.no_grad()
def update_ema(ema, flow, step):
    if step < 2000:
        ema.load_state_dict(flow.state_dict())
        return
    for average, current in zip(ema.parameters(), flow.parameters(), strict=True):
        average.copy_(0.995 * average + 0.005 * current)


@torch.inference_mode()
def validate(simvp, ema, loader, mask, device):
    simvp.eval()
    loss = 0.0
    for past, weather, target, _, times in loader:
        weather = weather.to(device)
        with autocast(device):
            forecast = simvp(past.to(device), weather)
            prediction = ema.sample(forecast, weather, times)
        # Only checkpoint selection uses the spatial mask.
        error = prediction - target.to(device)
        loss += error[..., mask].square().mean().item()
    return loss / len(loader)


def train(data, output, epochs=500):
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_set = OzoneDataset(data, (2020, 2021))
    val_set = OzoneDataset(data, (2022,))
    # Validate at 00 UTC on the first day of each month.
    indices = [i for i, t in enumerate(val_set.times) if t.day == 1 and t.hour == 0]
    if not train_set or not indices:
        raise ValueError("Check training data and monthly 00 UTC validation forecasts")
    train_loader = DataLoader(train_set, batch_size=1, shuffle=True, num_workers=4)
    val_loader = DataLoader(Subset(val_set, indices), batch_size=1)
    mask = load_mask(data).to(device)

    simvp = SimVP().to(device)
    flow = RectifiedFlow().to(device)
    ema = deepcopy(flow).eval().requires_grad_(False)
    parameters = list(chain(simvp.parameters(), flow.parameters()))
    optimizer = torch.optim.AdamW(parameters, lr=1e-4, weight_decay=1e-4)
    output.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    step = 0

    for epoch in range(1, epochs + 1):
        simvp.train()
        total = 0.0
        for past, weather, target, _, _ in train_loader:
            past, weather, target = past.to(device), weather.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device):
                forecast = simvp(past, weather)
                # Both losses train SimVP through the attached forecast.
                loss = weighted_mse(forecast, target) + 10 * flow(target, forecast, weather)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 2.0, error_if_nonfinite=True)
            optimizer.step()
            update_ema(ema, flow, step)
            step += 1
            total += loss.item()

        score = validate(simvp, ema, val_loader, mask, device)
        print(f"Epoch {epoch}/{epochs}  loss {total / len(train_loader):.5f}  val MSE {score:.5f}")
        if score < best:
            best = score
            checkpoint = {
                "epoch": epoch,
                "val_final_loss_masked": score,
                "simvp_state_dict": simvp.state_dict(),
                "ema_diffusion_state_dict": ema.model.state_dict(),
            }
            torch.save(checkpoint, output / "best.pt.tmp")
            (output / "best.pt.tmp").replace(output / "best.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints"))
    parser.add_argument("--epochs", type=int, default=500)
    args = parser.parse_args()
    train(args.data, args.output, args.epochs)
