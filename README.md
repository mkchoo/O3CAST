# O3Cast

O3Cast forecasts ozone concentrations over Northeast Asia on a 6 km grid. It produces a map every three hours for the next three days.

We use the 24 most recent ozone maps and the next 72 hours of weather forecasts from a single RDAPS run. For a 00 UTC ozone forecast, we use the 00 UTC RDAPS run from the same day.

## How it works

The RDAPS grid covers a wider area than the ozone maps. [Nested SimVP](simvp.py) places the encoded ozone maps at the center of that grid, combines them with the weather fields and predicts all 24 ozone maps at once.

We add Gaussian noise to this first forecast and use [rectified flow](flow.py) to generate the final maps. At each step, the [Flow U-Net](flow_unet.py) uses the original SimVP forecast and the RDAPS fields to estimate the clean ozone maps from the noisy ones.

We train both networks together and give more weight to higher ozone concentrations in the SimVP loss.

## Running the code

The code uses Python 3.10+, PyTorch and NumPy. The repository contains only the code. See [dataset.py](dataset.py) for the input files and directory layout.

We use March–October forecasts initialized at 00 and 12 UTC, with 2020–2021 for training, 2022 for validation and 2023 for testing.

```bash
python train.py --data data
python predict.py --data data --checkpoint checkpoints/best.pt --time 2023051900
```

The example starts at 00 UTC on May 19, 2023. It writes 24 maps to `predictions/`, from 03 UTC on May 19 through 00 UTC on May 22. Omit `--time` to run the 2023 test set and report RMSE.
