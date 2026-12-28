# POEs + FDS-Syn

A research implementation for imbalanced age regression on IMDB-WIKI-DIR.
It combines a ResNet-50 backbone with probabilistic ordinal embeddings (POEs)
and feature distribution smoothing (FDS). The same label-conditioned affine
map calibrates both the sampled features used for regression and the Gaussian
parameters used by the ordinal (ORD) and variational information bottleneck
(VIB) losses.

## What is synchronized?

The ResNet-50 trunk outputs 2,048 features per image. The POEs head produces
a 4,096-dimensional mean and log variance. At the end of each epoch the model
runs in evaluation mode on every training image without augmentation. It draws
one uncalibrated feature per image using an independent random generator.

```text
z = mu + exp(0.5 * logvar) * epsilon
```

FDS tracks per-coordinate means and variances in 100 age buckets, with ages
99 and above sharing the last bucket. Only FDS uses the clipped ages.
The first epoch trains without calibration. From epoch two onward the previous
epoch's frozen statistics define a transform for each training label y.

```text
a       = sqrt(clip(smoothed_var[y] / var[y], 0.1, 10))
T_y(x)  = (x - mean[y]) * a + smoothed_mean[y]
z_syn   = T_y(z)
mu_syn  = T_y(mu)
lv_syn  = logvar + 2 * log(a)
```

Coordinates with zero variance use the identity map. The regression head
receives 50 samples per image transformed before dropout. ORD and VIB use
`mu_syn` and `lv_syn`. For the same noise, sampling from the transformed
Gaussian gives the same feature as transforming a raw sample.
Validation and test predictions use the linear head on the raw mean with
no label input. The Monte Carlo prediction is recorded separately.

## Setup

Use Linux, Python 3.10 or 3.11 and a CUDA GPU. Install a CUDA-compatible
PyTorch and torchvision pair for your machine, then run the following commands.

```bash
git clone https://github.com/IMLfsv/POEs-FDS-Syn.git
cd POEs-FDS-Syn
python -m pip install -r requirements.txt
python fetch_upstream.py
python train_fds.py check
```

The check runs on synthetic CUDA tensors without the dataset or pretrained
weights. It checks official FDS equivalence, the same-noise identity, gradient
flow, EMA updates, bucket clipping and inference behavior. Keep Python
assertions enabled.

The setup script verifies SHA-256 hashes and places the following upstream
modules under the ignored `upstream/` directory. Their original terms apply.

- [AllenPu/POEs at b4c0789](https://github.com/AllenPu/POEs/tree/b4c0789d04a74f4269bb597783316963389b9b38/codes/adience_poe/poe) provides the stochastic forward pass and ProbOrdiLoss.
- [YyzHarry/imbalanced-regression at a6fdc45](https://github.com/YyzHarry/imbalanced-regression/tree/a6fdc45d45c04e6f5c40f43925bc66e580911084/imdb-wiki-dir) provides FDS, calibration utilities and the IMDB-WIKI-DIR data instructions.

## Data and training

Prepare the official split under `data/` with `imdb_wiki.csv` and the image
files at the relative paths in its `path` column. The experiment checks for
191,509 training, 11,022 validation and 11,022 test examples.
The default initialization is the ImageNet ResNet-50 V1 checkpoint.

```bash
mkdir -p weights
curl -fL https://download.pytorch.org/models/resnet50-0676ba61.pth -o weights/resnet50-0676ba61.pth
# Optional overrides for existing data and weights
# export IMDB_DATA=/path/to/data
# export RESNET50_WEIGHTS=/path/to/resnet50-0676ba61.pth
python train_fds.py train --seed 0
```

Repeat with seeds 1 and 2 for the three-seed protocol. Each process uses one
GPU. Allow extra memory for the full training feature buffer (about 2.9 GiB).
Training uses Adam, batch size 32, 50 epochs and a learning rate of 1e-4
multiplied by 0.1 after epoch 30. Both auxiliary weights are 1e-4, with
JDistance and margin 5. FDS uses a Gaussian kernel of size 5, sigma 2 and
momentum 0.9.

## Evaluation and analysis

```bash
python train_fds.py evaluate --seed 0
python report.py 0
```

- `seed0/best.pt` is selected by minimum overall validation MAE.
  A completed run writes `test.csv` and `result.json`. Independent evaluation
  writes `reeval.csv` and `reeval.json` and records whether training finished.
- Repeating the training command resumes from `resume.pt` when present.
  The checkpoint stores optimizer, scheduler, FDS state and PyTorch RNG states.
  Worker-level augmentation streams can differ after a restart.
- `audit.jsonl` compares raw and synchronized losses at fixed logits on the
  first batch of each epoch. `stats.jsonl` tracks the calibration statistics.
- `sync0_analysis/` contains per-age statistics, shot metrics and joint train/test
  t-SNE plots of true-age prototypes. Mean features and one-draw features
  are analyzed separately. Many, Medium and Few use training counts above
  100, from 20 through 100, and below 20 respectively. The error decomposition
  uses population variance. Sample variance is also reported.

**Known limitation.** In the original experiment seeds 0 and 1 encountered
non-finite statistics at the end of epochs 48 and 32 respectively. Seed 2
completed 50 epochs. The implementation retains the numerical checks and
stops on invalid values. Report incomplete runs explicitly when evaluating
their saved checkpoints. Data, weights and experiment outputs are excluded.
