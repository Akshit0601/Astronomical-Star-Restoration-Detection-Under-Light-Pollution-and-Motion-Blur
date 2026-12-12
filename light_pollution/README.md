# Section 1: Light Pollution Mitigation & Star Detection

This module implements both the classical **Morphological Top-Hat** baseline and the learning-based **`LP-UNet`** skyglow removal pipeline, subdivided into `classical/`, `data_prep/`, `ml/`, `infer/`, and `docs/`.

---

## Subdivisions

| Folder / File | Purpose |
| :--- | :--- |
| `classical/tophat.py` | Classical $45\times 45$ elliptical Morphological Top-Hat treatment + `DAOStarFinder` 5-panel benchmark |
| `data_prep/extract_frames.py` | Streams `data/light_pollution/videos/*.mp4`, filters black/shaky frames, and generates fixed-B LP benchmark frames in `data/light_pollution/lp_fixed_synth/` |
| `data_prep/build_dataset.py` | Clean-target dataset builder (`data/light_pollution/lp_unet/`) with temporal block splits and 16-frame boundary gaps |
| `data_prep/lp_synth.py` | Randomized physical skyglow & noise synthesizer (horizon gradients, 0–3 light domes, sodium/LED mix, shot/read noise, JPEG) |
| `ml/dataset.py` | `LPPatchSampler` (NumPy) and `LPTorchDataset` (PyTorch) generating `(input, target, background)` on the fly |
| `ml/unet.py` | `LPUNet` architecture (`--mode background` at 1/8 resolution or `--mode residual` at full resolution) |
| `ml/train.py` | Training script with AdamW, cosine decay, bf16/fp16 autocast, and MAE validation |
| `infer/metrics.py` | Greedy 1-to-1 KD-tree source matching (`match_sources`, 3 px radius) |
| `infer/compare.py` | Evaluates Top-Hat vs. `LP-UNet` against clean-frame detections and on `data/light_pollution/test_images/` |
| `docs/` | Pipeline flowcharts ([`flowchart.md`](docs/flowchart.md), [`tophat_treatment_flowchart.md`](docs/tophat_treatment_flowchart.md)) and [`benchmark_20_eval.md`](docs/benchmark_20_eval.md) |

---

## Usage (Run from Repository Root)

> **Note:** Download `data/` and `ckpt/` from **[Google Drive](https://drive.google.com/drive/folders/1tPpghPaoqUmJWikRhYZnxdwUpjjEi05g?usp=sharing)** and place them at the repository root. `data/light_pollution/lp_fixed_synth/` and `data/light_pollution/lp_unet/` are generated locally from `data/light_pollution/videos/` via steps 1 and 3 below. If you only want to run inference on real photos (step 5, `--real`), only `data/light_pollution/test_images/` and `ckpt/light_pollution/best.pt` are required.

### 1. Extract & Synthesize Fixed Benchmark Frames
```bash
python light_pollution/data_prep/extract_frames.py \
    --data_dir data/light_pollution/lp_fixed_synth \
    --raw_dir data/light_pollution/videos \
    --brightness_scale 0.85
```

### 2. Classical Morphological Top-Hat Benchmark (20 Images)
```bash
python light_pollution/classical/tophat.py \
    --data_dir data/light_pollution/lp_fixed_synth \
    --real_dir data/light_pollution/test_images \
    --results_dir results/light_pollution/tophat \
    --total_images 20 \
    --kernel_size 45
```
Outputs are written to `results/light_pollution/tophat/` (`final_stacked_comparisons/`, `final_benchmark_summary.csv`, `final_star_detection_benchmark.png`, `FINAL_PIPELINE_REPORT.md`).

### 3. Build the LP-UNet Dataset
```bash
python light_pollution/data_prep/build_dataset.py
# Re-apply QC thresholds without re-extracting video frames:
python light_pollution/data_prep/build_dataset.py --refilter --patch_max_bkg_p90 20
```
Outputs go to `data/light_pollution/lp_unet/` (gitignored).

### 4. Train LP-UNet
```bash
# Quick smoke test
python light_pollution/ml/train.py --name smoke --epochs 1 --steps_per_epoch 20 --workers 2

# Default 1/8-resolution background model (40 epochs)
python light_pollution/ml/train.py --name bg_base32

# Full-resolution residual comparison model
python light_pollution/ml/train.py --name res_base32 --mode residual

# Resume from checkpoint
python light_pollution/ml/train.py --name bg_base32 --resume ckpt/light_pollution/bg_base32/last.pt
```
Checkpoints (`best.pt`, `last.pt`), `log.csv`, `config.json`, and `val_preview_best.png` are saved under `ckpt/light_pollution/<name>/`.

### 5. Compare Morphological Top-Hat vs. LP-UNet
```bash
# Held-out test split
python light_pollution/infer/compare.py --ckpt ckpt/light_pollution/best.pt --split test --n 100 --out results/light_pollution/unet/test_eval

# Full fixed synthetic split
python light_pollution/infer/compare.py --ckpt ckpt/light_pollution/best.pt --split all --n 1000 --out results/light_pollution/unet/test_all

# Real smartphone night photos (data/light_pollution/test_images/WhatsApp Image*.jpeg)
python light_pollution/infer/compare.py --ckpt ckpt/light_pollution/best.pt --real --out results/light_pollution/unet/real
```
