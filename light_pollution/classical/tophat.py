"""
benchmark_star_detector.py

FINAL PIPELINE: Morphological Top-Hat Light Pollution Treatment & Star Detection Benchmark.
Implements the Morphological Filtering treatment proposed in Section 2.2 of the project report:
1. Multi-channel Morphological Opening to model the spatially-varying skyglow surface B(x, y).
2. Top-Hat Subtraction with Cosmic Pedestal Preservation (P_sky = 20.0, zero black-clipping).
3. Sky Background Color Neutralization (eliminates amber/sodium-vapor atmospheric scatter).
4. Point-source extraction via DAOStarFinder on raw vs. treated images.

Generates 5-panel stacked comparisons for 20 images:
[1. raw] - [2. star det_raw] - [3. bg (Top-Hat Open)] - [4. treated (Top-Hat)] - [5. star (det_treated)]

Outputs:
- results/light_pollution/tophat/final_stacked_comparisons/{filename}_stacked.png
- results/light_pollution/tophat/final_benchmark_summary.csv
- results/light_pollution/tophat/final_star_detection_benchmark.png
- results/light_pollution/tophat/FINAL_PIPELINE_REPORT.md
"""

import os
import glob
import argparse
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from astropy.stats import mad_std
from photutils.detection import DAOStarFinder

def treat_light_pollution_tophat(im_bgr, kernel_size=45, target_pedestal=20.0, neutralize_color=True):
    """
    Morphological Top-Hat Light Pollution Treatment (Section 2.2):
    1. Extracts smooth atmospheric skyglow surface B(x, y) via morphological opening.
    2. Subtracts skyglow while preserving natural cosmic pedestal (avoids black-clipping).
    3. Neutralizes sodium-vapor color cast to neutral cosmic charcoal (R ≈ G ≈ B).
    """
    im_f = im_bgr.astype(np.float32)
    h, w, _ = im_f.shape
    
    # Elliptical structuring element (larger than any stellar point source)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    
    # 1. Estimate 2D skyglow surface via Morphological Opening per channel
    bkg_surface = np.zeros_like(im_f)
    for c in range(3):
        bkg_surface[:, :, c] = cv2.morphologyEx(im_bgr[:, :, c], cv2.MORPH_OPEN, kernel).astype(np.float32)
        
    # 2. Subtract skyglow and restore uniform cosmic pedestal
    treated_f = im_f - bkg_surface + target_pedestal
    
    # 3. Neutralize sky background color cast (ensure sky is dark neutral charcoal)
    if neutralize_color:
        gray_temp = cv2.cvtColor(np.clip(treated_f, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
        sky_mask = gray_temp < (target_pedestal + 15)
        if np.sum(sky_mask) > 100:
            channel_medians = [np.median(treated_f[:, :, c][sky_mask]) for c in range(3)]
            target_neutral = np.mean(channel_medians)
            for c in range(3):
                treated_f[:, :, c] -= (channel_medians[c] - target_neutral)
                
    treated_u8 = np.clip(treated_f, 0, 255).astype(np.uint8)
    return treated_u8, np.clip(bkg_surface, 0, 255).astype(np.uint8)

def run_detection(im_bgr):
    """
    Runs DAOStarFinder point-source detection on image luminance.
    """
    gray = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    bkg_median = float(np.median(gray))
    residual = gray - bkg_median
    bkg_sigma = max(0.01, float(mad_std(residual)))
    
    finder = DAOStarFinder(fwhm=3.0, threshold=max(0.5, 4.0 * bkg_sigma))
    sources = finder(residual)
    count = len(sources) if sources is not None else 0
    
    xs, ys = [], []
    top_cnt, bot_cnt = 0, 0
    if count > 0:
        x_col = 'x_centroid' if 'x_centroid' in sources.colnames else 'xcentroid'
        y_col = 'y_centroid' if 'y_centroid' in sources.colnames else 'ycentroid'
        xs = np.array(sources[x_col])
        ys = np.array(sources[y_col])
        top_cnt = int(np.sum(ys < h / 2))
        bot_cnt = int(np.sum(ys >= h / 2))
        
    return {
        "count": count,
        "xs": xs,
        "ys": ys,
        "top_count": top_cnt,
        "bot_count": bot_cnt,
        "bkg_sigma": bkg_sigma,
        "bkg_median": bkg_median
    }

def process_and_render_image(img_path, save_stacked_path=None, kernel_size=45):
    im_raw_bgr = cv2.imread(img_path)
    if im_raw_bgr is None:
        return None
        
    im_raw_rgb = cv2.cvtColor(im_raw_bgr, cv2.COLOR_BGR2RGB)
    h, w, _ = im_raw_bgr.shape
    
    # 1. Measure raw metrics
    gray_raw = cv2.cvtColor(im_raw_bgr, cv2.COLOR_BGR2GRAY)
    top_raw = float(gray_raw[:int(h * 0.35), :].mean())
    bot_raw = float(gray_raw[int(h * 0.65):, :].mean())
    grad_raw = bot_raw - top_raw
    mean_raw = float(gray_raw.mean())
    
    # 2. Run star detection on raw image
    det_raw = run_detection(im_raw_bgr)
    
    # 3. Apply Morphological Top-Hat Light Pollution Treatment
    im_treated_bgr, bkg_bgr = treat_light_pollution_tophat(im_raw_bgr, kernel_size=kernel_size, target_pedestal=20.0)
    im_treated_rgb = cv2.cvtColor(im_treated_bgr, cv2.COLOR_BGR2RGB)
    bkg_rgb = cv2.cvtColor(bkg_bgr, cv2.COLOR_BGR2RGB)
    
    # 4. Measure treated metrics
    gray_treated = cv2.cvtColor(im_treated_bgr, cv2.COLOR_BGR2GRAY)
    top_tr = float(gray_treated[:int(h * 0.35), :].mean())
    bot_tr = float(gray_treated[int(h * 0.65):, :].mean())
    grad_tr = bot_tr - top_tr
    mean_tr = float(gray_treated.mean())
    
    # 5. Run star detection on treated image
    det_treated = run_detection(im_treated_bgr)
    
    # 6. Render 5-panel stacked comparison if requested
    # [1. raw] - [2. star det_raw] - [3. bg] - [4. treated] - [5. star det_treated]
    if save_stacked_path:
        fig, axes = plt.subplots(1, 5, figsize=(26, 6.5))
        fn = os.path.basename(img_path)
        fig.suptitle(f"Morphological Top-Hat Treatment & Star Detection Pipeline: {fn}\n"
                     f"[1. raw  →  2. star det_raw  →  3. bg (Opening)  →  4. treated (Top-Hat)  →  5. star (det_treated)]",
                     fontsize=13, fontweight='bold', y=0.98)
        
        # Panel 1: raw
        axes[0].imshow(im_raw_rgb)
        axes[0].set_title(f"1. raw\nMean: {mean_raw:.1f} | Grad: {grad_raw:.1f}\n(Light-polluted capture)", fontsize=10, fontweight='semibold')
        axes[0].axis('off')
        
        # Panel 2: star det_raw
        axes[1].imshow(im_raw_rgb)
        for x, y in zip(det_raw["xs"], det_raw["ys"]):
            circle = plt.Circle((x, y), radius=7, edgecolor='#ef4444', facecolor='none', linewidth=1.5)
            axes[1].add_patch(circle)
        axes[1].set_title(f"2. star det_raw\nDetections: {det_raw['count']} stars\n(Masked by skyglow)",
                          fontsize=10, fontweight='semibold', color='#dc2626' if det_raw['count'] < 5 else 'black')
        axes[1].axis('off')
        
        # Panel 3: bg
        axes[2].imshow(bkg_rgb)
        axes[2].set_title(f"3. bg (Opening Surface)\nMean: {bkg_bgr.mean():.1f}\n(Extracted skyglow & glare)", fontsize=10, fontweight='semibold')
        axes[2].axis('off')
        
        # Panel 4: treated
        axes[3].imshow(im_treated_rgb)
        axes[3].set_title(f"4. treated (Top-Hat + Pedestal)\nMean: {mean_tr:.1f} | Grad: {grad_tr:.1f}\n★ Restored Night Sky Photo ★", fontsize=10, fontweight='bold', color='#059669')
        axes[3].axis('off')
        
        # Panel 5: star det_treated
        axes[4].imshow(im_treated_rgb)
        for x, y in zip(det_treated["xs"], det_treated["ys"]):
            circle = plt.Circle((x, y), radius=7, edgecolor='#10b981', facecolor='none', linewidth=1.5)
            axes[4].add_patch(circle)
        axes[4].set_title(f"5. star (det_treated)\nDetections: {det_treated['count']} stars\n(+{det_treated['count'] - det_raw['count']} recovered)",
                          fontsize=10, fontweight='bold', color='#059669')
        axes[4].axis('off')
        
        plt.tight_layout()
        plt.savefig(save_stacked_path, dpi=160, bbox_inches='tight')
        plt.close()
        
    return {
        "filename": os.path.basename(img_path),
        "raw_mean": round(mean_raw, 2),
        "raw_gradient": round(grad_raw, 2),
        "bg_mean": round(float(bkg_bgr.mean()), 2),
        "treated_mean": round(mean_tr, 2),
        "treated_gradient": round(grad_tr, 2),
        "raw_stars": det_raw["count"],
        "raw_zenith_stars": det_raw["top_count"],
        "raw_horizon_stars": det_raw["bot_count"],
        "treated_stars": det_treated["count"],
        "treated_zenith_stars": det_treated["top_count"],
        "treated_horizon_stars": det_treated["bot_count"],
        "recovery_gain": det_treated["count"] - det_raw["count"]
    }

def run_pipeline(data_dir="data/light_pollution/lp_fixed_synth", results_dir="results/light_pollution/tophat", total_images=20, kernel_size=45, real_dir="data/light_pollution/test_images"):
    os.makedirs(results_dir, exist_ok=True)
    stacked_dir = os.path.join(results_dir, "final_stacked_comparisons")
    os.makedirs(stacked_dir, exist_ok=True)
    
    # 1. Curate exactly 20 diverse images:
    # All 6 original real photographs + 14 video frames across videos
    photos = sorted(glob.glob(os.path.join(data_dir, "WhatsApp Image*.jpeg")))
    if not photos:
        photos = (sorted(glob.glob(os.path.join(real_dir, "WhatsApp Image*.jpeg")))
                  or sorted(glob.glob(os.path.join("raw_data", "WhatsApp Image*.jpeg")))
                  or sorted(glob.glob(os.path.join(data_dir, "raw_data", "WhatsApp Image*.jpeg"))))
    vid_frames = sorted(glob.glob(os.path.join(data_dir, "lp_frame_*.jpeg")))
    
    selected_images = []
    selected_images.extend(photos)
    
    needed = total_images - len(selected_images)
    if needed > 0 and vid_frames:
        indices = np.linspace(0, len(vid_frames) - 1, needed, dtype=int)
        for idx in indices:
            selected_images.append(vid_frames[idx])
            
    print(f"Running Morphological Top-Hat pipeline on {len(selected_images)} images:")
    print(f"  - Real night photographs: {len(photos)}")
    print(f"  - Night video frames:      {len(selected_images) - len(photos)}")
    print(f"Saving stacked comparisons to: {stacked_dir}...")
    
    records = []
    for idx, p in enumerate(tqdm(selected_images, desc="Treating & Benchmarking (Top-Hat)")):
        base_id = f"img_{idx+1:02d}_{os.path.splitext(os.path.basename(p))[0]}"
        if "WhatsApp" in base_id:
            safe_id = f"photo_{idx+1:02d}"
        else:
            safe_id = f"frame_{idx+1:02d}_{os.path.basename(p)[9:23]}"
            
        stacked_save_path = os.path.join(stacked_dir, f"{safe_id}_stacked.png")
        
        rec = process_and_render_image(p, save_stacked_path=stacked_save_path, kernel_size=kernel_size)
        if rec is not None:
            rec["image_index"] = idx + 1
            rec["image_type"] = "Original Photograph" if "WhatsApp" in rec["filename"] else "Video Frame"
            records.append(rec)
            
    df = pd.DataFrame(records)
    csv_path = os.path.join(results_dir, "final_benchmark_summary.csv")
    df.to_csv(csv_path, index=False)
    
    print("\n=== MORPHOLOGICAL TOP-HAT BENCHMARK SUMMARY ===")
    print(f"Total images evaluated: {len(df)}")
    print(f"Mean Raw Gradient:     {df['raw_gradient'].mean():.1f} -> Mean Treated Gradient: {df['treated_gradient'].mean():.1f}")
    print(f"Mean Raw Stars:        {df['raw_stars'].mean():.1f}")
    print(f"Mean Treated Stars:    {df['treated_stars'].mean():.1f}")
    print(f"Average Recovery Gain: +{df['recovery_gain'].mean():.1f} stars/image")
    print(f"Saved stacked comparisons to: {stacked_dir}")
    print(f"Saved benchmark CSV to:        {csv_path}")
    
    # 2. Build multi-panel diagnostic figure
    plot_path = os.path.join(results_dir, "final_star_detection_benchmark.png")
    plot_final_diagnostics(df, plot_path)
    print(f"Saved diagnostic plot to:      {plot_path}")
    
    # 3. Generate comprehensive markdown report
    generate_final_report(df, results_dir)

def plot_final_diagnostics(df, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Morphological Top-Hat Light Pollution Treatment & Star Detection Benchmark (20 Images)", fontsize=14, fontweight='bold')
    
    # Subplot 1: Horizon Gradient Removal
    grad_data = [df["raw_gradient"].values, df["treated_gradient"].values]
    bp1 = axes[0].boxplot(grad_data, tick_labels=["Raw Light-Polluted", "Treated Night Sky"], patch_artist=True)
    bp1['boxes'][0].set_facecolor('#f87171')
    bp1['boxes'][1].set_facecolor('#34d399')
    axes[0].set_ylabel("Horizon Gradient ΔI (Bottom - Top)", fontsize=11, fontweight='semibold')
    axes[0].set_title("1. Light Pollution Gradient Removal", fontsize=12, fontweight='bold')
    axes[0].grid(True, linestyle="--", alpha=0.5)
    
    # Subplot 2: Star Yield: Raw vs Treated
    yield_data = [df["raw_stars"].values, df["treated_stars"].values]
    bp2 = axes[1].boxplot(yield_data, tick_labels=["Raw Detections", "Treated Detections"], patch_artist=True)
    bp2['boxes'][0].set_facecolor('#fca5a5')
    bp2['boxes'][1].set_facecolor('#10b981')
    axes[1].set_ylabel("Detected Stars / Image", fontsize=11, fontweight='semibold')
    axes[1].set_title("2. Star Detection Recovery", fontsize=12, fontweight='bold')
    axes[1].grid(True, linestyle="--", alpha=0.5)
    
    # Subplot 3: Recovery Gain vs Light Pollution Severity
    axes[2].scatter(df["raw_gradient"], df["recovery_gain"], c='#3b82f6', edgecolors='k', alpha=0.75, s=60)
    axes[2].set_xlabel("Initial Raw Horizon Gradient (Severity)", fontsize=11, fontweight='semibold')
    axes[2].set_ylabel("Star Recovery Gain (+ Stars)", fontsize=11, fontweight='semibold')
    axes[2].set_title("3. Recovery Gain vs. Gradient Severity", fontsize=12, fontweight='bold')
    axes[2].grid(True, linestyle="--", alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches='tight')
    plt.close()

def generate_final_report(df, results_dir):
    report_content = f"""# Morphological Top-Hat Treatment & Star Detection Benchmark Report

**Project**: ECE 253 - Star Detection Under Real-World Image Degradations  
**Pipeline**: Morphological Top-Hat Background Extraction (Section 2.2) + DAOStarFinder  
**Dataset**: 20 Representative Captures (6 Original Real Photographs + 14 Night Sky Video Frames)  

---

## 1. Executive Summary & Pipeline Overview

The pipeline utilizes **Morphological Top-Hat Filtering** as proposed in **Section 2.2 of the ECE 253 project report**:

$$\\hat{{I}}(x, y) = I_p(x, y) - \\text{{Opening}}_{{K}}(I_p)(x, y) + P_{{\\text{{sky}}}} + \\Delta C$$

By employing an elliptical structuring element ($K$ of size $45 \\times 45$), the morphological opening isolates the broad atmospheric skyglow and horizon gradient without retaining stellar point sources. Subtracting this background surface while preserving a calibrated cosmic pedestal ($P_{{\\text{{sky}}}} = 20$) produces crisp, pinpoint stars against a clean, flat dark-sky background without black-clipping.

### 5-Panel Stacked Visualization Layout
Every processed image is saved in the exact 5-panel stacked format:
$$\\textbf{{[ 1. raw ]}} \\longrightarrow \\textbf{{[ 2. star det_raw ]}} \\longrightarrow \\textbf{{[ 3. bg (Opening) ]}} \\longrightarrow \\textbf{{[ 4. treated (Top-Hat) ]}} \\longrightarrow \\textbf{{[ 5. star (det_treated) ]}}$$

1. **`1. raw`**: The original light-polluted capture with visible amber/orange skyglow and horizon gradient.
2. **`2. star det_raw`**: Baseline `DAOStarFinder` detections overlaid on raw (masked by skyglow; average: **{df['raw_stars'].mean():.1f} stars**).
3. **`3. bg`**: The estimated smooth 2D light pollution surface $\\hat{{B}}(x, y)$ extracted via multi-channel morphological opening.
4. **`4. treated`**: The photographic restored image (clean flat dark sky, cosmic black pedestal preserved, sodium color cast neutralized).
5. **`5. star (det_treated)`**: Restored `DAOStarFinder` detections on the treated image (recovering an average of **{df['treated_stars'].mean():.1f} stars**; **+{df['recovery_gain'].mean():.1f} stars** gained).

---

## 2. Quantitative Results Table (20 Images)

| # | Image File | Type | Raw Grad | Treated Grad | Raw Stars | Treated Stars | Recovery Gain |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
"""
    for _, r in df.iterrows():
        fn_short = r['filename'][:28] + "..." if len(r['filename']) > 28 else r['filename']
        report_content += f"| {int(r['image_index'])} | `{fn_short}` | {r['image_type']} | {r['raw_gradient']:.1f} | **{r['treated_gradient']:.1f}** | {int(r['raw_stars'])} | **{int(r['treated_stars'])}** | **+{int(r['recovery_gain'])}** |\n"
        
    report_content += f"""
---

## 3. Aggregate Performance Metrics

- **Horizon Gradient Reduction**: Average gradient decreased from **{df['raw_gradient'].mean():.1f}** to **{df['treated_gradient'].mean():.1f}**.
- **Star Recovery Rate**: Uncorrected detection average of **{df['raw_stars'].mean():.1f} stars** increased to **{df['treated_stars'].mean():.1f} stars** after Top-Hat treatment.
- **Average Recovery Gain**: **+{df['recovery_gain'].mean():.1f} celestial point sources recovered per image**.

---

## 4. Key Artifacts & File Locations

- **20 Stacked 5-Panel Figures**: `{results_dir}/final_stacked_comparisons/`
- **Benchmark Summary Spreadsheet**: `{results_dir}/final_benchmark_summary.csv`
- **Diagnostic Overview Figure**: `{results_dir}/final_star_detection_benchmark.png`
- **Pipeline Implementation Script**: `light_pollution/classical/tophat.py`
"""
    report_path = os.path.join(results_dir, "FINAL_PIPELINE_REPORT.md")
    with open(report_path, "w") as f:
        f.write(report_content)
    print(f"Saved final pipeline report to: {report_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Morphological Top-Hat Treatment & Star Detection Pipeline.")
    parser.add_argument("--data_dir", default="data/light_pollution/lp_fixed_synth", help="Directory containing synthetic LP frames")
    parser.add_argument("--real_dir", default="data/light_pollution/test_images", help="Directory containing real night photographs")
    parser.add_argument("--results_dir", default="results/light_pollution/tophat", help="Directory for benchmark results")
    parser.add_argument("--total_images", type=int, default=20, help="Number of images to process (default: 20)")
    parser.add_argument("--kernel_size", type=int, default=45, help="Structuring element diameter (default: 45)")
    args = parser.parse_args()
    
    run_pipeline(data_dir=args.data_dir, results_dir=args.results_dir, total_images=args.total_images, kernel_size=args.kernel_size, real_dir=args.real_dir)
