"""
parse_and_transform_video_frames.py

Streams all night-sky video captures (.mp4) from data/light_pollution/videos/, extracts valid
frames, applies Method 5 (Physical Light Pollution Model at optimal scale=0.85),
and saves the resulting plain JPEG images + metadata CSV into data/light_pollution/lp_fixed_synth/.

Reproducible: videos are read sequentially (no frame seeking, which can be inaccurate
across OpenCV/ffmpeg builds) and the noise uses a seeded RNG.
"""

import os
import glob
import argparse
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from astropy.stats import mad_std

def compute_sharpness(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

def apply_physical_light_pollution(im_bgr, brightness_scale=0.85, horizon_amp=60.0, base_skyglow=20.0, dome_amp=35.0, noise_sigma=1.5, rng=None):
    """
    Method 5: Physically modeled Light Pollution Injection (Equation 2 from Project Proposal):
    Ip(x, y) = I(x, y) + B(x, y) + n(x, y)
    
    Parameters:
      brightness_scale: Master scaling factor (default 0.85, chosen as optimal).
      horizon_amp: Intensity of the exponential horizon gradient.
      base_skyglow: Diffuse skyglow pedestal across the zenith.
      dome_amp: Localized urban light dome amplitude.
      noise_sigma: Realistic photon shot noise.
    """
    im_f = im_bgr.astype(np.float32)
    h, w, _ = im_f.shape
    
    y = np.linspace(0, 1, h)[:, None]
    x = np.linspace(0, 1, w)[None, :]
    
    # 1. Exponential horizon gradient (zenith y=0 to horizon y=1)
    horizon_grad = base_skyglow + horizon_amp * np.power(y, 2.2)
    
    # 2. Localized urban light dome (centered horizontally around 0.55)
    dome = dome_amp * np.exp(-((x - 0.55)**2 / (2 * 0.25**2) + (y - 1.0)**2 / (2 * 0.35**2)))
    
    # Master scaling
    B_total = brightness_scale * (horizon_grad + dome)
    
    # 3. Spectral color vector for Sodium / Amber Skyglow [B, G, R]
    color_weights = np.array([0.70, 0.90, 1.15], dtype=np.float32)
    B_color = np.zeros_like(im_f)
    for c in range(3):
        B_color[:, :, c] = B_total * color_weights[c]
        
    # 4. Photon shot noise
    rng = rng if rng is not None else np.random.default_rng()
    noise = rng.normal(0, noise_sigma, im_f.shape).astype(np.float32)
    
    out = im_f + B_color + noise
    return np.clip(out, 0, 255).astype(np.uint8)

def compute_metrics(im_bgr):
    gray = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    mean_val = float(np.mean(gray))
    median_val = float(np.median(gray))
    bkg_sigma = max(0.01, float(mad_std(gray)))
    top_mean = float(np.mean(gray[:int(h * 0.35), :]))
    bot_mean = float(np.mean(gray[int(h * 0.65):, :]))
    grad = float(bot_mean - top_mean)
    sat_px = int(np.sum(gray >= 240))
    sat_pct = float(sat_px / (h * w) * 100.0)
    return {
        "mean": round(mean_val, 2),
        "median": round(median_val, 2),
        "horizon_gradient": round(grad, 2),
        "bkg_sigma": round(bkg_sigma, 2),
        "sat_pct": round(sat_pct, 3)
    }

def run_pipeline(data_dir="data/light_pollution/lp_fixed_synth", stride=4, brightness_scale=0.85, raw_dir="data/light_pollution/videos", seed=0):
    video_files = sorted(glob.glob(os.path.join(raw_dir, "*.mp4"))) or sorted(glob.glob(os.path.join(data_dir, "*.mp4")))
    if not video_files:
        print(f"No .mp4 video files found in {raw_dir} or {data_dir}!")
        return
    os.makedirs(data_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    print(f"Found {len(video_files)} video files.")
    print(f"Parsing frames with stride={stride}, brightness_scale={brightness_scale}, seed={seed}...")
    
    records = []
    total_saved = 0
    
    for v_idx, vid_path in enumerate(video_files, 1):
        vid_name = os.path.basename(vid_path)
        cap = cv2.VideoCapture(vid_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        print(f"\n--> Video {v_idx}/{len(video_files)}: {vid_name} ({total_frames} frames)...")
        
        f_idx = -1
        while True:
            ret, frame = cap.read()
            f_idx += 1
            if not ret or frame is None:
                break
            if f_idx % stride:
                continue
                
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mean_raw = float(gray.mean())
            if mean_raw < 0.5:
                continue  # skip completely black / covered frames
                
            sharpness = compute_sharpness(gray)
            if sharpness < 0.8 and mean_raw < 20.0:
                continue  # skip severe shake blur on dim sky
                
            # Apply optimal light pollution transformation
            trans_frame = apply_physical_light_pollution(frame, brightness_scale=brightness_scale, rng=rng)
            
            # Plain JPEG filename directly in data/
            out_filename = f"lp_frame_vid{v_idx:02d}_f{f_idx:05d}.jpeg"
            out_path = os.path.join(data_dir, out_filename)
            cv2.imwrite(out_path, trans_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            
            m_trans = compute_metrics(trans_frame)
            m_raw = compute_metrics(frame)
            
            records.append({
                "filename": out_filename,
                "source_video": vid_name,
                "frame_index": f_idx,
                "timestamp_sec": round(f_idx / fps, 2),
                "sharpness": round(sharpness, 2),
                "raw_mean": m_raw["mean"],
                "raw_gradient": m_raw["horizon_gradient"],
                "trans_mean": m_trans["mean"],
                "trans_gradient": m_trans["horizon_gradient"],
                "trans_bkg_sigma": m_trans["bkg_sigma"],
                "trans_sat_pct": m_trans["sat_pct"]
            })
            total_saved += 1
            
        cap.release()
        
    df = pd.DataFrame(records)
    csv_path = os.path.join(data_dir, "light_polluted_dataset_metadata.csv")
    df.to_csv(csv_path, index=False)
    
    print("\n=== Frame Extraction & Transformation Complete ===")
    print(f"Total plain JPEG frames saved directly in {data_dir}: {total_saved}")
    print(f"Average Transformed Mean: {df['trans_mean'].mean():.1f} / 255 (Raw: {df['raw_mean'].mean():.1f})")
    print(f"Average Horizon Gradient: {df['trans_gradient'].mean():.1f} (Raw: {df['raw_gradient'].mean():.1f})")
    print(f"Average Saturation: {df['trans_sat_pct'].mean():.3f}%")
    print(f"Metadata catalog saved to: {csv_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parse video frames and apply physical light pollution at scale 0.85.")
    parser.add_argument("--data_dir", default="data/light_pollution/lp_fixed_synth", help="Output directory for JPEGs + metadata CSV")
    parser.add_argument("--raw_dir", default="data/light_pollution/videos", help="Directory with source .mp4 videos")
    parser.add_argument("--seed", type=int, default=0, help="Noise RNG seed")
    parser.add_argument("--stride", type=int, default=4, help="Frame sample stride (default: 4)")
    parser.add_argument("--brightness_scale", type=float, default=0.85, help="Brightness scale (default: 0.85)")
    args = parser.parse_args()
    
    run_pipeline(data_dir=args.data_dir, stride=args.stride, brightness_scale=args.brightness_scale, raw_dir=args.raw_dir, seed=args.seed)
