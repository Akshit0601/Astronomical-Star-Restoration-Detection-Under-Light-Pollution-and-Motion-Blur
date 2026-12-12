# ECE 253: Astronomical Star Restoration & Detection Under Light Pollution and Motion Blur

An end-to-end classical and deep-learning image restoration codebase for smartphone astrophotography under **atmospheric light pollution** and **camera-shake motion blur**, evaluated via downstream **DAOStarFinder** point-source star detection.

**🔗 Repository:** [github.com/Akshit0601/Astronomical-Star-Restoration-Detection-Under-Light-Pollution-and-Motion-Blur](https://github.com/Akshit0601/Astronomical-Star-Restoration-Detection-Under-Light-Pollution-and-Motion-Blur) · **🌐 Project Page:** [akshit0601.github.io/Astronomical-Star-Restoration-Detection-Under-Light-Pollution-and-Motion-Blur](https://akshit0601.github.io/Astronomical-Star-Restoration-Detection-Under-Light-Pollution-and-Motion-Blur/)

## The Artifacts

| Light Pollution | Motion Blur |
| :---: | :---: |
| <img src="assets/artifact_light_pollution.jpg" height="240" alt="Light pollution example"> | <img src="assets/artifact_motion_blur.jpg" height="240" alt="Motion blur example"> |
| Uneven skyglow from city lights brightens the background, washes out faint stars, and adds noise that looks like false stars. | Camera shake during long exposures smears each star into a trail, lowering its peak brightness below the detection threshold. |

**Our aim:** restore these images *before* detection, so that an unchanged star detector (`DAOStarFinder`) finds more real stars and fewer false ones. For each artifact, and for both together, we compare a classical method against a learning-based one using Precision, Recall, and F1.

The repository is organized into three code sections plus gitignored `data/` and `ckpt/` directories with matching subdivisions (`light_pollution/` and `motion_blur/`):
1. **[`light_pollution/`](light_pollution/README.md)** — Subdivided into `classical/`, `data_prep/`, `ml/`, `infer/`, and `docs/`.
2. **[`motion_blur/`](motion_blur/README.md)** — Subdivided into `common/`, `classical/`, `data_prep/`, `ml/`, `infer/`, and `scripts/`.
3. **[`combined_pipeline/`](combined_pipeline/README.md)** — Sequential dual-degradation restoration cascading `LP-UNet` skyglow removal into blind tiled `NAFNet` deblurring.

---

## Repository Structure

```
ece_253/
├── README.md                              # Project overview, setup, and navigation
├── requirements.txt                       # Shared Python dependencies
├── .gitignore                             # Ignores all images, videos, data/, and ckpt/
│
├── light_pollution/                       # Section 1: Light Pollution Mitigation
│   ├── README.md
│   ├── classical/                         # Morphological Top-Hat baseline + DAOStarFinder
│   ├── data_prep/                         # Video extraction, clean-target dataset builder, LP synth
│   ├── ml/                                # LP-UNet architecture, patch dataset, training
│   ├── infer/                             # Source matching & Top-Hat vs. LP-UNet benchmark
│   └── docs/                              # Flowcharts & benchmark notes
│
├── motion_blur/                           # Section 2: Motion Blur Deblurring
│   ├── README.md
│   ├── requirements.txt
│   ├── common/                            # PSF generation, FFT conv, synthetic fields, metrics, I/O
│   ├── classical/                         # Tuned TV-RL hybrid deconvolution & Optuna tuning
│   ├── data_prep/                         # Linear-light standardization, quality triage, video pairs
│   ├── ml/                                # NAFNet model, losses, dataset, training & tiled prediction
│   ├── infer/                             # Blind PSF estimation, TV-RL/NAFNet inference CLI & video
│   └── scripts/                           # Pair generation, classical vs. NAFNet comparison & report/training notebooks (.ipynb)
│
├── combined_pipeline/                     # Section 3: Combined LP + Motion Blur Pipeline
│   ├── README.md
│   └── run_combined_pipeline.py           # Sequential LP-UNet -> NAFNet -> DAOStarFinder runner
│
├── data/                                  # (gitignored) Local datasets & test images
│   ├── light_pollution/
│   │   ├── videos/                        # Raw .mp4 night-sky captures
│   │   └── test_images/                   # Real smartphone night-sky test images
│   └── motion_blur/
│       ├── raw data/                      # Physically collected videos & images (unprocessed)
│       ├── prepared.zip                   # Standardized dataset + synthetic pairs generated from the videos
│       └── test_images/                   # Real-world images used for visual testing & the final presentation
│
├── ckpt/                                  # (gitignored) Local model checkpoints & training logs
│   ├── light_pollution/                   # LP-UNet weights (best.pt, last.pt, config.json, log.csv)
│   └── motion_blur/                       # NAFNet weights (best.pt, last.pt, args.json, log.csv) + tuned_params.json (TV-RL hybrid)
│
├── results/                               # Quantitative CSV/JSON/MD benchmark summaries (images gitignored)
│   ├── light_pollution/                   # tophat/ and unet/ evaluation outputs
│   ├── motion_blur/                       # Motion blur inference outputs
│   └── combined_pipeline/                 # Combined LP-UNet + NAFNet CSV/JSON summaries
│
├── doc/                                   # Project specification (ECE_253_PROJECT_v2.pdf)
└── slidedeck/                             # Project presentation slides
```

> **Data & Checkpoints Download (Google Drive):** Because all images, videos, datasets (`data/`), and checkpoints (`ckpt/`) are excluded from Git via `.gitignore`, download `data/` and `ckpt/` from **[Google Drive](https://drive.google.com/drive/folders/1tPpghPaoqUmJWikRhYZnxdwUpjjEi05g?usp=sharing)** and place them at the repository root (`ece_253/data/` and `ece_253/ckpt/`).
> - Only source inputs (`videos/` and `test_images/`) are needed locally; derived light-pollution datasets (`data/light_pollution/lp_fixed_synth/` and `data/light_pollution/lp_unet/`) can also be regenerated from `data/light_pollution/videos/` using the `data_prep/` scripts below.

---

## Environment Setup

Tested on Python 3.10+ (locally Python 3.12). From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Verify PyTorch and CUDA availability:
```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
```

---

## Section 1: Light Pollution (`light_pollution/`)

Handles steep spatial horizon gradients, amber/sodium-vapor skyglow casts, and elevated background noise modeled as:

**Light-polluted image = clean sky + smooth skyglow + noise**

- **Classical Baseline (`classical/tophat.py`):** Multi-channel 45×45 elliptical Morphological Top-Hat opening with cosmic pedestal preservation (sky pedestal = 20) and background color neutralization.
- **Learning-Based Model (`ml/unet.py`, `ml/train.py`):** `LPUNet` predicts the smooth skyglow field B̂(x, y) at 1/8 resolution (using average-pool downsampling, reflect-padded residual blocks, GroupNorm, and a global-context FiLM bottleneck) and subtracts it (restored = input − B̂), preventing star erasure by construction.

### Quickstart (run from repo root)
```bash
# 1. Extract & synthesize fixed benchmark frames -> generates data/light_pollution/lp_fixed_synth/
python light_pollution/data_prep/extract_frames.py

# 2. Classical Morphological Top-Hat benchmark (20 images) -> outputs to results/light_pollution/tophat/
python light_pollution/classical/tophat.py --total_images 20

# 3. Build LP-UNet dataset (clean targets + on-the-fly randomized skyglow) -> generates data/light_pollution/lp_unet/
python light_pollution/data_prep/build_dataset.py

# 4. Train LP-UNet -> saves checkpoints to ckpt/light_pollution/<name>/
python light_pollution/ml/train.py --name bg_base32

# 5. Evaluate Top-Hat vs. LP-UNet on held-out test split and real test_images (step 5b works without steps 1–4)
python light_pollution/infer/compare.py --ckpt ckpt/light_pollution/best.pt --split all --n 1000 --out results/light_pollution/unet/test_all
python light_pollution/infer/compare.py --ckpt ckpt/light_pollution/best.pt --real --out results/light_pollution/unet/real
```

### Summary Results (Held-Out Synthetic Test Split, N = 98, 1,249 Stars)

| Method | TP | FP | FN | Precision | Recall | F1 | MAE (grey) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Morphological Top-Hat (45×45) | 1,043 | 4,011 | 206 | 0.206 | 0.835 | 0.331 | 14.97 |
| **`LP-UNet` (1/8-res background)** | **1,046** | **564** | **203** | **0.650** | **0.837** | **0.732** | **5.01** |

See [`light_pollution/README.md`](light_pollution/README.md) for full details on each subdivision.

---

## Section 2: Motion Blur (`motion_blur/`)

Restores camera-shake star trails in linear-light luminance space:

- **Standardized Data Prep (`data_prep/`):** Linearizes sRGB/raw/HEIC inputs, normalizes sky background, filters hot pixels, rescales star FWHM, and builds synthetic and real frame-averaged blur pairs from the physically collected `raw data/`.
- **Classical Baseline (`classical/`, `infer/psf_estimate.py`):** Estimates linear PSF length L and angle θ from second-order streak moments, then applies a tuned spatially weighted TV–Richardson–Lucy hybrid deconvolution. The tuned parameters used for the report results are shipped in `ckpt/motion_blur/tuned_params.json`.
- **Learning-Based Model (`ml/`):** Single-channel `NAFNet` (`small` preset, width 32) trained with brightness-weighted Charbonnier + FFT frequency loss and run with blind tiled inference (512×512 tiles, 64 px overlap).

### Data layout (`data/motion_blur/`)

| Path | Contents |
| :--- | :--- |
| `raw data/` | Videos and images collected physically; unprocessed input to `data_prep.build_dataset` |
| `prepared.zip` | Standardized dataset (linear light, sky-normalized) incl. synthetic pairs generated from the videos, created by the `data_prep` preprocessing |
| `test_images/` | Real-world images used for visual testing and showcased in the final presentation |

Unzip the prepared dataset once (assumes the archive holds a top-level `prepared/` folder; otherwise extract into `data/motion_blur/prepared/`):
```bash
unzip data/motion_blur/prepared.zip -d data/motion_blur/      # -> data/motion_blur/prepared/
```

### Quickstart (run from `motion_blur/`)
```bash
cd motion_blur

# Sanity self-test on synthetic blurred image + video
python -m infer.selftest --ckpt ../ckpt/motion_blur/best.pt

# (Optional) Rebuild the standardized dataset from the raw captures instead of using prepared.zip
python -m data_prep.build_dataset --src "../data/motion_blur/raw data" --dst ../data/motion_blur/prepared --workers 4

# Train NAFNet on the prepared dataset (or --data synthetic, no data needed)
python -m ml.train --data prepared --prepared-dir ../data/motion_blur/prepared --preset small --iters 80000 --amp --out ../ckpt/motion_blur

# Classical TV-RL hybrid with the report's tuned parameters
python -m classical.run_hybrid blurred.png out.png --length 15 --angle 30 --params ../ckpt/motion_blur/tuned_params.json

# Deblur test images (ML, or --method both with --params ../ckpt/motion_blur/tuned_params.json)
python -m infer.deblur --input ../data/motion_blur/test_images --output ../results/motion_blur --method ml --ckpt ../ckpt/motion_blur/best.pt

# Benchmark classical vs. NAFNet
python -m scripts.compare --params ../ckpt/motion_blur/tuned_params.json --ckpt ../ckpt/motion_blur/best.pt --n 50 --save-samples ../results/motion_blur/cmp/
```

> **Reproducing the report:** use the provided `ckpt/motion_blur/tuned_params.json` for the classical hybrid. You can re-tune (`python -m classical.tune --trials 150 --samples 12 --psf-jitter 1.0 --out tuned_params_new.json`), but the values will vary between runs, so write them to a separate file.

> **Reproducing the report/presentation results:** two notebooks in `motion_blur/scripts/` (`mb_report_evalutation_script.ipynb` for the report tables and figures, `mb_tuning_training_preliminarytesting_script.ipynb` for training, tuning and preliminary tests) regenerate them. See the "Reproducing the report and presentation results" section in [`motion_blur/README.md`](motion_blur/README.md) for how to run them.

### Summary Results (Synthetic Benchmark, N = 50)

| Method | PSNR (dB) | SSIM | Flux Ratio | bgRMSE |
| :--- | :---: | :---: | :---: | :---: |
| Blurred Input | 34.80 | 0.901 | 0.393 | 0.0122 |
| RL (no TV) | 35.75 | 0.800 | 0.820 | 0.0160 |
| TV–RL Hybrid (default) | 39.50 | 0.918 | 0.839 | 0.0099 |
| TV–RL Hybrid (Optuna-tuned) | 40.94 | 0.949 | 0.868 | 0.0087 |
| **`NAFNet` (blind)** | **47.05** | **0.988** | **0.951** | **0.0039** |

See [`motion_blur/README.md`](motion_blur/README.md) for full CLI options across `classical`, `ml`, `data_prep`, `infer`, and `scripts`.

---

## Section 3: Combined Pipeline (`combined_pipeline/`)

Evaluates simultaneous light pollution and motion blur by cascading both learned restorers in sequence:

**Noisy (mb + lp) → `LP-UNet` → skyglow-removed RGB → `NAFNet` (Y channel) → restored RGB → `DAOStarFinder` → detections**

### Quickstart (run from repo root)
```bash
python combined_pipeline/run_combined_pipeline.py \
    --input-dir data/motion_blur/test_images \
    --output-dir results/combined_pipeline \
    --lp-ckpt ckpt/light_pollution/best.pt \
    --mb-ckpt ckpt/motion_blur/best.pt \
    --seed 42
```

### Summary Results (N = 10 Doubly Degraded Captures, 185 Reference Stars)

| Pipeline Stage | Detections | TP | FP | FN | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Noisy (`mb + lp`) | 11 | 11 | 0 | 174 | 1.000 | 0.059 | 0.112 |
| After `LP-UNet` (`lp_treated`) | 130 | 109 | 21 | 76 | 0.838 | 0.589 | 0.692 |
| **After `LP-UNet` + `NAFNet` (`mb_treated`)** | **194** | **163** | **31** | **22** | **0.840** | **0.881** | **0.860** |

See [`combined_pipeline/README.md`](combined_pipeline/README.md) for output layout and per-stage details.
