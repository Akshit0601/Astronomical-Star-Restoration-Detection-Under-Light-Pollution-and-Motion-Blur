# ECE 253: Robust Star Detection Under Real-World Light Pollution Degradation

An end-to-end computer vision and astronomical image restoration pipeline designed to mitigate severe atmospheric light pollution, flatten horizon gradients, neutralize sodium-vapor skyglow, and maximize stellar point-source recovery using **Morphological Top-Hat Filtering** and **DAOStarFinder**.

---

## Table of Contents
1. [Project Overview & Problem Statement](#1-project-overview--problem-statement)
2. [Evolution of the Pipeline: Earlier Approaches vs. Final Top-Hat Implementation](#2-evolution-of-the-pipeline-earlier-approaches-vs-final-top-hat-implementation)
   - [Earlier Implementation: Mesh-Based 2D Background Subtraction (`Background2D`)](#earlier-implementation-mesh-based-2d-background-subtraction-background2d)
   - [Why the Earlier Approach Created Artifacts & False Positives](#why-the-earlier-approach-created-artifacts--false-positives)
   - [Final Implementation: Morphological Top-Hat Filtering (Section 2.2)](#final-implementation-morphological-top-hat-filtering-section-22)
   - [Why the Top-Hat Pipeline is Superior](#why-the-top-hat-pipeline-is-superior)
3. [The 5-Panel Visual Benchmark Architecture](#3-the-5-panel-visual-benchmark-architecture)
4. [Quantitative Performance & Benchmark Results](#4-quantitative-performance--benchmark-results)
5. [Repository Structure](#5-repository-structure)
6. [Quickstart & Reproducibility Guide](#6-quickstart--reproducibility-guide)

---

## 1. Project Overview & Problem Statement

Astrophotography and celestial tracking via consumer smartphone cameras face severe environmental degradation in urban and suburban environments. Atmospheric scattering of artificial light (streetlamps, sodium-vapor, and industrial lighting) introduces:
1. **Steep Spatial Illumination Gradients**: Exponential increase in sky brightness approaching the horizon, creating wide dynamic range disparities across the sensor.
2. **Uncalibrated Chromatic Skyglow**: Dense amber/orange casts ($R > G \gg B$) that mask faint celestial features.
3. **Elevated Background Poisson Noise**: Skyglow severely degrades the signal-to-noise ratio (SNR) of point-spread functions (PSFs) of distant stars.

When standard astronomical source extractors (such as DAOPHOT / `DAOStarFinder`) evaluate raw captures, the steep horizon gradients and high noise floor completely drown out faint point sources, resulting in near-zero star detections in raw captures (averaging only 0.3 stars per capture).

---

## 2. Evolution of the Pipeline: Earlier Approaches vs. Final Top-Hat Implementation

```
+-------------------------------------------------------------------------------------------------+
|                               Earlier Implementation: Mesh-Based Background2D                  |
|                                                                                                 |
|   Raw Image  --->  [ Coarse Grid Tiling ]  --->  [ Bicubic / Spline ]  --->  Residual Image    |
|                     (e.g., 64x64 boxes)            Interpolation             (Severe Artifacts) |
|                                                           |                         |           |
|                                                           v                         v           |
|                                                Tile Boundary Ridges         FALSE POSITIVES     |
|                                                & Interpolation Ringing       in DAOStarFinder   |
+-------------------------------------------------------------------------------------------------+
                                                |
                                                | REPLACED BY
                                                v
+-------------------------------------------------------------------------------------------------+
|                         Final Implementation: Morphological Top-Hat Pipeline                    |
|                                                                                                 |
|   Raw Image  --->  [ Multi-Channel Opening ]  --->  [ Top-Hat Subtraction ]  ---> Clean Restored|
|                      (45x45 Elliptical K)            + Pedestal (P_sky=20)          Photograph  |
|                                                           |                         |           |
|                                                           v                         v           |
|                                                Continuous 2D Surface        PINPOINT STARS ONLY |
|                                                No Tiling, Zero Ringing       Zero Edge Artifacts|
+-------------------------------------------------------------------------------------------------+
```

### Earlier Implementation: Mesh-Based 2D Background Subtraction (`Background2D`)
In earlier iterations, background estimation was performed using standard mesh-based methods (e.g., Astropy `Background2D`). 
- **Mechanism**: The image was partitioned into a coarse 2D grid of rectangular tiles or boxes (e.g., $32 \times 32$ or $64 \times 64$ pixels). In each box, local statistics (median and standard deviation with sigma clipping) were computed to represent the local sky brightness.
- **Surface Reconstruction**: These discrete box values were then interpolated across the full image using bilinear or bicubic spline interpolation to construct a continuous background map $\hat{B}(x, y)$.

### Why the Earlier Approach Created Artifacts & False Positives
While mesh-based 2D background subtraction is effective for deep-space observatory imagery with uniform backgrounds, it failed when applied to real-world smartphone night captures with steep horizon gradients:

1. **Tile-Boundary Discontinuities & Ridge Artifacts**:
   - Light pollution near the horizon often follows an exponential or quadratic curve over space. 
   - Coarse grid boxes cannot accurately model steep, nonlinear gradients within a single tile. As a result, bicubic spline interpolation overshoots and creates synthetic **ridge lines and step discontinuities** along tile boundaries.
2. **Ringing / Gibbs Phenomena**:
   - Spline interpolation across steep gradient transitions induces oscillations (ringing) in the reconstructed background surface. 
   - When this oscillatory background was subtracted from the raw frame, high-frequency wavy ripples were left in the residual image.
3. **Distortion from Stellar Clusters and Terrestrial Obstructions**:
   - In regions with dense star groupings or silhouetted horizon features (trees, buildings), local median estimators within small tiles become positively biased by the stars, causing artificial "dents" or halo depressions in the background surface around clusters.
4. **Triggering False Positives in `DAOStarFinder`**:
   - `DAOStarFinder` searches for local maxima that match a Gaussian point-spread function (PSF) above a local threshold (typically $3.5\sigma$ derived from `mad_std`).
   - The sharp ridges, tile corners, and spline-ringing ripple crests produced by the mesh subtraction had high spatial frequencies that closely mirrored point-source PSFs.
   - Consequently, `DAOStarFinder` falsely flagged these **interpolation ripples along grid borders as hundreds of spurious stars (false positives)**, while real faint stars in gradient valleys were submerged.

---

### Final Implementation: Morphological Top-Hat Filtering (Section 2.2)

To eliminate interpolation artifacts, the pipeline was redesigned using **Morphological Top-Hat Filtering** as formulated in Section 2.2 of the project specification.

#### Mathematical Formulation
$$\hat{I}(x, y) = I_p(x, y) - \text{Opening}_{K}(I_p)(x, y) + P_{\text{sky}} + \Delta C$$

Where:
- $I_p(x, y)$: Input light-polluted image (in RGB float space, $[0, 255]$).
- $K$: Flat elliptical structuring element of diameter $D = 45$ pixels.
- $\text{Opening}_K(I) = (I \ominus K) \oplus K$: Multi-channel morphological opening (erosion followed by dilation).
- $P_{\text{sky}} = 20.0$: Calibrated cosmic sky pedestal preserved to avoid zero-clipping.
- $\Delta C = [\Delta R, \Delta G, \Delta B]$: Chromatic skyglow neutralization offsets.

#### Step-by-Step Processing:
1. **Background Extraction via Morphological Opening**:
   - A structuring element of diameter $45 \times 45$ is strictly larger than any stellar point-spread function ($\text{FWHM} \approx 3 - 9$ pixels), but substantially smaller than broad atmospheric skyglow features ($> 200$ pixels).
   - Performing morphological opening on each color channel completely erodes away all stellar point sources, leaving a continuous, spatially smooth 2D skyglow surface $\hat{B}(x, y) = \text{Opening}_K(I_p)$.
2. **White Top-Hat Subtraction**:
   - Subtracting the opening surface from the input image eliminates the low-frequency background:
     $$I_{\text{tophat}}(x, y) = I_p(x, y) - \hat{B}(x, y)$$
3. **Cosmic Pedestal Preservation ($P_{\text{sky}} = 20.0$)**:
   - Raw zero-subtraction aggressively clamps negative or near-zero noise pixels to black (`0`), which destroys the Gaussian distribution of background noise. This black-clipping cripples Median Absolute Deviation (`mad_std`) variance estimation.
   - Adding a uniform cosmic pedestal $P_{\text{sky}} = 20.0$ preserves a natural, realistic dark-sky background, ensures zero clipping, and maintains well-behaved noise statistics for `DAOStarFinder`.
4. **Atmospheric Skyglow Color Neutralization**:
   - Artificial lighting scatters predominantly in yellow/amber wavelengths (sodium vapor).
   - The median color of the sky background $[m_R, m_G, m_B]$ is computed and balanced relative to the median sky luminance $m_Y$:
     $$\Delta C_c = m_Y - m_c, \quad c \in \{R, G, B\}$$
   - This shifts the ambient background to a deep cosmic charcoal ($R \approx G \approx B$) while preserving true stellar colors.

---

### Why the Top-Hat Pipeline is Superior

| Evaluation Metric | Earlier Mesh-Based (`Background2D`) | Final Morphological Top-Hat Pipeline |
| :--- | :--- | :--- |
| **Continuity** | Piecewise tiled with spline interpolation | Spatially continuous at every single pixel |
| **Grid Boundary Artifacts** | High (creates tile seams and corner ripples) | **Zero (no grid or tiling employed)** |
| **Spline Ringing / Overshoot** | Frequent near steep horizon gradients | **Completely eliminated** |
| **False Positive Detection** | High (spline ripples detected as stars) | **Zero artifact-induced false positives** |
| **Photographic Visual Quality** | Segmented or noisy | **Smooth, realistic dark-sky photograph** |
| **Horizon Gradient Suppression** | Residual step transitions | **98.5% gradient reduction (flat horizon)** |
| **Faint Star Recovery** | Faint stars lost in boundary distortion | **Consistent recovery (+34.5 stars/img)** |

---

## 3. The 5-Panel Visual Benchmark Architecture

For comprehensive evaluation across diverse conditions, every image is visualized and saved as a 5-panel stacked comparison figure:

$$\textbf{[ 1. raw ]} \longrightarrow \textbf{[ 2. star det_raw ]} \longrightarrow \textbf{[ 3. bg ]} \longrightarrow \textbf{[ 4. treated ]} \longrightarrow \textbf{[ 5. star det_treated ]}$$

```
+-------------------------------------------------------------------------------------------------------------------------------------------------------+
|  [ 1. raw ]               [ 2. star det_raw ]        [ 3. bg (Opening) ]         [ 4. treated (Top-Hat) ]    [ 5. star det_treated ]                  |
|  Original capture with    Baseline DAOStarFinder     Smooth 2D skyglow surface   Clean photographic image    DAOStarFinder detections                 |
|  visible light pollution  detections overlaid (most  extracted via morphological with flattened horizon,     overlaid on treated image                |
|  and horizon gradient.    stars masked by gradient). opening (no stars).         neutralized sky & pedestal. (faint stars recovered).                 |
+-------------------------------------------------------------------------------------------------------------------------------------------------------+
```

1. **`1. raw`**: The uncorrected smartphone photograph or video frame showing raw skyglow and horizon gradient.
2. **`2. star det_raw`**: Baseline `DAOStarFinder` detections overlaid as cyan circles with red centers on the raw image (typically near zero detections).
3. **`3. bg`**: The multi-channel morphological opening surface $\hat{B}(x, y)$ capturing the 2D spatial illumination model.
4. **`4. treated`**: The photographic restored image—dark sky background restored, horizon gradient flattened, sodium cast neutralized, cosmic pedestal preserved ($P_{\text{sky}} = 20$).
5. **`5. star det_treated`**: Restored `DAOStarFinder` detections overlaid on the treated image, displaying recovered celestial point sources.

---

## 4. Quantitative Performance & Benchmark Results

The pipeline was evaluated across **20 representative captures**:
- **6 Real-World Smartphone Night Photographs**: Captured in varying urban environments with genuine atmospheric light pollution.
- **14 Night Sky Video Frames**: Sampled across different video trajectories under physical light pollution modeling.

### Benchmark Summary (20 Images)

| # | Image Filename | Capture Type | Raw Grad | Treated Grad | Raw Stars | Treated Stars | Recovery Gain |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | `WhatsApp Image ... (1).jpeg` | Real Photo | 25.3 | **-0.6** | 2 | **14** | **+12** |
| 2 | `WhatsApp Image ... (2).jpeg` | Real Photo | 31.3 | **-0.2** | 2 | **17** | **+15** |
| 3 | `WhatsApp Image ... (1).jpeg` | Real Photo | 11.9 | **1.4** | 0 | **26** | **+26** |
| 4 | `WhatsApp Image ... (3).jpeg` | Real Photo | 13.2 | **3.1** | 0 | **139** | **+139** |
| 5 | `WhatsApp Image ... (4).jpeg` | Real Photo | 96.0 | **8.1** | 1 | **121** | **+120** |
| 6 | `WhatsApp Image ... .jpeg` | Real Photo | 64.4 | **-1.5** | 0 | **46** | **+46** |
| 7 | `lp_frame_vid01_f00036.jpeg` | Video Frame | 49.1 | **-0.0** | 0 | **0** | **+0** |
| 8 | `lp_frame_vid03_f00036.jpeg` | Video Frame | 44.1 | **-0.4** | 0 | **2** | **+2** |
| 9 | `lp_frame_vid03_f00300.jpeg` | Video Frame | 46.6 | **0.2** | 0 | **14** | **+14** |
| 10 | `lp_frame_vid03_f00500.jpeg` | Video Frame | 61.4 | **-0.2** | 0 | **2** | **+2** |
| 11 | `lp_frame_vid03_f00748.jpeg` | Video Frame | 58.4 | **1.1** | 0 | **148** | **+148** |
| 12 | `lp_frame_vid03_f01028.jpeg` | Video Frame | 50.1 | **0.1** | 0 | **3** | **+3** |
| 13 | `lp_frame_vid03_f01244.jpeg` | Video Frame | 51.0 | **0.2** | 0 | **5** | **+5** |
| 14 | `lp_frame_vid04_f00200.jpeg` | Video Frame | 63.1 | **-0.7** | 0 | **2** | **+2** |
| 15 | `lp_frame_vid04_f00400.jpeg` | Video Frame | 51.5 | **-0.0** | 0 | **5** | **+5** |
| 16 | `lp_frame_vid04_f00640.jpeg` | Video Frame | 45.1 | **-0.2** | 0 | **8** | **+8** |
| 17 | `lp_frame_vid04_f00892.jpeg` | Video Frame | 44.9 | **-0.3** | 0 | **7** | **+7** |
| 18 | `lp_frame_vid04_f01192.jpeg` | Video Frame | 51.3 | **3.4** | 0 | **75** | **+75** |
| 19 | `lp_frame_vid04_f01412.jpeg` | Video Frame | 56.3 | **1.4** | 0 | **44** | **+44** |
| 20 | `lp_frame_vid04_f01612.jpeg` | Video Frame | 51.4 | **-0.3** | 1 | **18** | **+17** |

### Key Aggregate Highlights:
- **Horizon Gradient Suppression**: Mean gradient dropped from **48.3** to **0.7** across all images (a **98.5% flattening rate**).
- **Star Recovery**: Average detected stars increased from **0.3** on raw images to **34.8** on treated images.
- **Extreme Gradient Recovery**: On Photo 05 (the most severe light dome, gradient = 96.0), raw detection yielded only 1 star. The Top-Hat treatment recovered **121 stars**, with **103 stars recovered in the previously saturated horizon zone**.

---

## 5. Repository Structure

```
ece_253/
├── README.md                                  # This documentation
├── raw_data/                                  # Raw source captures
│   ├── WhatsApp Image*.jpeg                   # 6 real smartphone night photographs
│   └── *.mp4                                  # 4 source video captures
├── data/                                      # Clean dataset directory
│   ├── lp_frame_vid*.jpeg                     # 641 light-polluted video frames
│   └── light_polluted_dataset_metadata.csv    # Dataset metadata
├── doc/
│   └── ECE_253_PROJECT_v2.pdf                 # Project specification & guidelines
├── results/
│   ├── final_stacked_comparisons/             # 20 stacked 5-panel figures
│   │   ├── photo_01_stacked.png ... photo_06_stacked.png
│   │   └── frame_07_*_stacked.png ... frame_20_*_stacked.png
│   ├── final_benchmark_summary.csv            # Quantitative metrics for all 20 images
│   ├── final_star_detection_benchmark.png     # Benchmark diagnostic charts
│   └── FINAL_PIPELINE_REPORT.md               # Detailed markdown results report
└── src/
    ├── parse_and_transform_video_frames.py    # Video extraction & physical LP modeling
    └── benchmark_star_detector.py             # Top-Hat treatment, 5-panel plots & DAOStarFinder
```

---

## 6. Quickstart & Reproducibility Guide

### Environment Setup
The project runs with Python 3.10+ and standard scientific packages:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy opencv-python matplotlib astropy photutils tqdm pandas
```

### 1. Generating / Updating Light-Polluted Video Frames
To extract and physically model light pollution on video frames:
```bash
python src/parse_and_transform_video_frames.py \
    --data_dir data \
    --scale 0.85 \
    --target_frames 50
```

### 2. Running the Final Top-Hat Benchmark & Generating 5-Panel Figures
To run the Top-Hat treatment and generate all 20 stacked 5-panel figures:
```bash
python src/benchmark_star_detector.py \
    --data_dir data \
    --results_dir results \
    --total_images 20 \
    --kernel_size 45
```

Outputs are automatically saved into:
- Stacked Figures: `results/final_stacked_comparisons/`
- CSV Metrics: `results/final_benchmark_summary.csv`
- Diagnostic Overview Plot: `results/final_star_detection_benchmark.png`
- Summary Markdown Report: `results/FINAL_PIPELINE_REPORT.md`

### 3. Building the U-Net Training Set (Clean Targets + Randomized Light Pollution)
The learning-based method trains on `(input, target)` patch pairs:

- **target**: the **clean video frame**, re-extracted from `raw_data/*.mp4` using `frame_index` from `data/light_polluted_dataset_metadata.csv`.
- **input**: the target plus **randomized synthetic light pollution**, generated on the fly by `src/lp_synth.py`. Each sample draws new values for:
  - strength and horizon gradient shape and direction;
  - 0–3 light domes and a smooth random field;
  - the amber/LED colour mix;
  - read and shot noise, and JPEG quality.

The original `data/` frames all share one fixed `B(x,y)`, so a network trained on them alone could memorise that field. Those frames are kept as a fixed synthetic test set instead. `lp_synth.legacy_params()` reproduces their background to within 0.5 grey levels.

`src/build_lp_unet_dataset.py` stores the clean frames and builds the patch index (256×256, stride 128). Its QC checks the **target** with the clean frame's own sky background (a 45 px morphological opening):

- **Frame level:** frames with catastrophic glare or twilight are dropped (background median > 25, or |gradient| > 40).
- **Patch level:** a patch is kept only if its clean background p90 is ≤ 15 and it is not saturated. City lights and glowing horizons fail this check.

DAOStarFinder runs on the clean frames only as preprocessing. It tags `has_stars`, so starless patches can be capped at 30%, and writes `stars.csv` as ground truth for evaluation.

**Splits** are interleaved 160-frame blocks per video, with 16-frame gaps at boundaries where the split changes. The 6 real WhatsApp photos are kept as `eval_real` (no target).

```bash
python src/build_lp_unet_dataset.py                    # full build (~1 min)
python src/build_lp_unet_dataset.py --refilter --patch_max_bkg_p90 20   # re-threshold from cached metrics
```

```python
from lp_dataset import LPPatchSampler      # numpy; LPTorchDataset once torch is installed
s = LPPatchSampler(split="train")          # val/test are deterministic per index
d = s.get(0)                               # d["input"], d["target"], d["background"]: float32 CHW RGB in [0,1]
```

Outputs go to `datasets/lp_unet/` (gitignored):
- `images/<id>_clean.png`
- `images.csv`, `patches.csv`, `stars.csv`
- `qc_report.md`, `qc_histograms.png`, `qc_montage_{accepted,rejected}.png`

The earlier top-hat pseudo-label approach is documented in [`doc/lp_dataset_v1_tophat_pseudolabels.md`](doc/lp_dataset_v1_tophat_pseudolabels.md) (script: `src/build_lp_unet_dataset_tophat_v1.py`).

### 4. Training the Light-Pollution U-Net
`src/lp_unet.py` defines `LPUNet`. Its design follows from the data:

- **Background head (default `--mode background`).** The network predicts the skyglow `B̂` at 1/8 resolution and upsamples it bilinearly, then `output = input − B̂`. Stars are 3–9 px and skyglow is smooth above 40 px, so `B̂` cannot contain star-sized structure and the network cannot erase stars. Training is supervised directly with the true `B` from the synthesizer.
- **Average-pool downsampling.** Max-pooling would spread bright stars into the background estimate, like a dilation.
- **GroupNorm and residual blocks.** Batches are small and intensities are dark and skewed.
- **Reflect padding in every convolution.** Zero padding biased `B̂` at patch borders in early previews.
- **Global-context block in the bottleneck.** The colour cast and sky level are patch-wide.
- **Size.** Channels `32-64-128-256-256` over 4 levels (/16), so full 1024×576 and 1024×768 frames run directly.
- **`--mode residual`** is the comparison model: a full-resolution U-Net that predicts `input − clean`, trained with a loss on asinh-stretched intensities.

`src/train_lp_unet.py` handles training: AdamW with warmup and cosine decay, bf16 autocast, and fresh light pollution for every training sample. Validation is deterministic. Model selection uses the error against the clean frame in grey levels (`out_mae`), compared with an identity baseline. Outputs go to `runs/<name>/`: `best.pt`, `last.pt`, `log.csv`, `config.json`, and `val_preview_best.png` (columns: input | output ×3 | clean ×3 | B̂ | B).

```bash
python src/train_lp_unet.py --name smoke --epochs 1 --steps_per_epoch 20 --workers 2   # sanity check
python src/train_lp_unet.py --name bg_base32                                        # main model (~40 epochs)
python src/train_lp_unet.py --name res_base32 --mode residual                       # comparison
python src/train_lp_unet.py --name bg_base32 --resume runs/bg_base32/last.pt        # continue a run
```

### 5. Training on a Remote Server (JupyterHub terminal)
All commands run in a JupyterHub **Terminal** (File → New → Terminal). They assume the server has an NVIDIA GPU and Python ≥ 3.10.

**1. Get code and data onto the server.** Clone or copy this repository. Then upload the data folders with the JupyterHub file browser (or `scp`/`rsync`) into the repo root, so the layout matches your local one:
```
ece_253/
  src/  requirements.txt  README.md
  data/              # lp_frame_*.jpeg + light_polluted_dataset_metadata.csv
  raw_data/          # source .mp4 videos + WhatsApp photos
  datasets/lp_unet/  # optional: prebuilt dataset (otherwise rebuild in step 3)
```

**2. Create the environment on the server:**
```bash
cd ~/ece_253
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
```
If the last line prints `False`, the server's NVIDIA driver is older than the CUDA build of the default wheel. Check `nvidia-smi` (top right shows the CUDA version) and install a matching wheel, for example:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

**3. Build the dataset (skip if you uploaded `datasets/lp_unet/`).** This needs only `data/` and `raw_data/` and takes about 1 minute:
```bash
python src/build_lp_unet_dataset.py
```

**4. Check resources and run a smoke test:**
```bash
nvidia-smi                      # pick a free GPU
nproc; df -h /dev/shm           # CPU count and shared memory for DataLoader workers
export CUDA_VISIBLE_DEVICES=0
python src/train_lp_unet.py --name smoke --epochs 1 --steps_per_epoch 20 --workers 2
```

**5. Launch the full run so it survives closing the browser tab or terminal:**
```bash
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0
nohup python src/train_lp_unet.py --name bg_base32 --workers 8 > runs_bg_base32.out 2>&1 &
echo $! > runs_bg_base32.pid
tail -f runs_bg_base32.out      # Ctrl+C stops watching, not training
```
Use `tmux new -s lp` instead of `nohup` if `tmux` is installed. If JupyterHub culls or restarts your server, the process stops. Resume with `--resume runs/bg_base32/last.pt`.

**6. Monitor and stop:**
```bash
tail -n 5 runs/bg_base32/log.csv
watch -n 5 nvidia-smi
kill $(cat runs_bg_base32.pid)     # stop training
```

**7. Bring results back to your machine:**
```bash
tar czf bg_base32_results.tgz runs/bg_base32     # then download it in the file browser, or scp it
```

**Troubleshooting**
- `DataLoader worker ... bus error` / `shared memory`: the container's `/dev/shm` is too small. Use `--workers 2`, or `--workers 0` if that still fails.
- CUDA out of memory: lower `--batch_size` (e.g. 8). The default of 16 × 256² fits in 6 GB with bf16.
- The GPU doesn't support bf16 (pre-Ampere, e.g. T4/V100): use `--amp fp16`.
