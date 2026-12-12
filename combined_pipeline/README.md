# Section 3: Combined Light Pollution + Motion Blur Pipeline

This module evaluates the sequential restoration of astrophotography frames degraded by **both motion blur and light pollution**.

> **Data & Checkpoints:** Download `data/` and `ckpt/` from **[Google Drive](https://drive.google.com/drive/folders/1tPpghPaoqUmJWikRhYZnxdwUpjjEi05g?usp=sharing)** and place them at the repository root (`data/motion_blur/test_images/`, `ckpt/light_pollution/best.pt`, `ckpt/motion_blur/best.pt`).

---

## Pipeline Flow

`run_combined_pipeline.py` executes the following stages per image:

1. **Load motion-blurred captures** from `data/motion_blur/test_images/*.png` (default: 10 real 4.0 s, ISO-1016 night-sky frames).
2. **Inject synthetic light pollution + noise** via `light_pollution/data_prep/lp_synth.py` (`seed=42`) to produce doubly degraded `noisy (mb + lp)` inputs.
3. **Run baseline `DAOStarFinder`** on the noisy input.
4. **Stage 1 — Light Pollution Removal (`LP-UNet`):** Runs full-frame RGB `LPUNet` (`ckpt/light_pollution/best.pt`) to remove the smooth skyglow field $\hat{B}(x, y)$ and color cast (`lp_only/`).
5. **Stage 2 — Motion Deblurring (`NAFNet`):** Converts the skyglow-treated image to linear-light grayscale, standardizes sky gain/hot pixels, runs blind tiled `NAFNet` (`ckpt/motion_blur/best.pt`, $512\times 512$ tiles, $64\text{ px}$ overlap), and recombines the restored luminance ($Y$) with Stage 1 chrominance ($\text{Cr}, \text{Cb}$).
6. **Run `DAOStarFinder`** on the final restored image (`treated/`) and export 3-panel comparisons (`noisy` | `lp_treated` | `mb_treated`), detection overlays, `summary.csv`, and `metadata.json`.

---

## Usage (Run from Repository Root)

```bash
python combined_pipeline/run_combined_pipeline.py \
    --input-dir data/motion_blur/test_images \
    --output-dir results/combined_pipeline \
    --lp-ckpt ckpt/light_pollution/best.pt \
    --mb-ckpt ckpt/motion_blur/best.pt \
    --seed 42 \
    --gain 1.0
```

---

## Tracked Evaluation Summaries (`results/combined_pipeline/`)

| File | Description |
| :--- | :--- |
| `summary.csv` | Per-frame detection counts, sky background median/$\sigma$, injected $B_{\text{mean}}/B_{\text{max}}$, and estimated blur length/angle |
| `metadata.json` | Full per-image synthesizer parameters, deblurring diagnostics, and raw centroid lists |
| `manual_fp_fn.json` | Ground-truth star counts and manual FP/FN annotations |
| `metrics_pr_f1.json` | Pooled and per-image TP / FP / FN / Precision / Recall / $F_1$ across all three stages |

Generated image folders (`noisy/`, `noisy_detections/`, `lp_only/`, `treated/`, `treated_detections/`, `comparisons/`) are also written under `results/combined_pipeline/` and ignored by Git.
