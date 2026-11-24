"""
generate_motion_blur_dataset.py

Extracts video frames that fail the Laplacian variance sharpness threshold (representing
real camera-induced motion blur) while meeting strict astronomical presence criteria:
1. Sharpness condition: 0.45 <= Laplacian Variance < 0.80 (just below sharp threshold).
2. Minimum brightness: Raw Mean >= 1.5 to eliminate pitch-black frames.
3. Prominent stellar sources: Raw Peak >= 65 and at least 8 pixels with intensity >= 45.
4. Physical Light Pollution Injection: Applies Method 5 (Equation 2 from Proposal):
   Ip(x, y) = I(x, y) + B(x, y) + n(x, y)
   with exponential horizon gradient, 2D Gaussian urban light dome, sodium/amber spectral
   weighting, and photon shot noise.
"""

import os
import glob
import argparse
import cv2
import numpy as np
import pandas as pd
from astropy.stats import mad_std

def compute_sharpness(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

def apply_physical_light_pollution(im_bgr, brightness_scale=0.85, horizon_amp=60.0, base_skyglow=20.0, dome_amp=35.0, noise_sigma=1.5):
    """
    Physical Light Pollution Injection (Method 5):
    Ip(x, y) = I(x, y) + B(x, y) + n(x, y)
    """
    im_f = im_bgr.astype(np.float32)
    h, w, _ = im_f.shape
    y = np.linspace(0, 1, h)[:, None]
    x = np.linspace(0, 1, w)[None, :]
    
    # 1. Exponential horizon gradient (zenith y=0 to horizon y=1)
    horizon_grad = base_skyglow + horizon_amp * np.power(y, 2.2)
    
    # 2. Localized urban light dome (centered horizontally at 0.55)
    dome = dome_amp * np.exp(-((x - 0.55)**2 / (2 * 0.25**2) + (y - 1.0)**2 / (2 * 0.35**2)))
    
    # Master scaling
    B_total = brightness_scale * (horizon_grad + dome)
    
    # 3. Spectral color vector for Sodium / Amber Skyglow [B, G, R]
    color_weights = np.array([0.70, 0.90, 1.15], dtype=np.float32)
    B_color = np.zeros_like(im_f)
    for c in range(3):
        B_color[:, :, c] = B_total * color_weights[c]
        
    # 4. Photon shot noise
    noise = np.random.normal(0, noise_sigma, im_f.shape).astype(np.float32)
    out = im_f + B_color + noise
    return np.clip(out, 0, 255).astype(np.uint8)

def compute_metrics(im_bgr):
    gray = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    mean_val = float(np.mean(gray))
    bkg_sigma = max(0.01, float(mad_std(gray)))
    top_mean = float(np.mean(gray[:int(h * 0.35), :]))
    bot_mean = float(np.mean(gray[int(h * 0.65):, :]))
    grad = float(bot_mean - top_mean)
    sat_px = int(np.sum(gray >= 240))
    sat_pct = float(sat_px / (h * w) * 100.0)
    return {
        'mean': round(mean_val, 2),
        'horizon_gradient': round(grad, 2),
        'bkg_sigma': round(bkg_sigma, 2),
        'sat_pct': round(sat_pct, 3),
        'max': round(float(gray.max()), 1)
    }

def generate_dataset(data_dir="data", out_dir="motion_blur", n_samples=50, brightness_scale=0.85):
    os.makedirs(out_dir, exist_ok=True)
    video_files = sorted(glob.glob(os.path.join(data_dir, "*.mp4")))
    if not video_files:
        print(f"No video files found in {data_dir}")
        return

    print(f"Scanning {len(video_files)} video files for motion-blurred frames...")
    candidates = []

    for v_idx, v_path in enumerate(video_files, 1):
        cap = cv2.VideoCapture(v_path)
        f_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mean_raw = float(gray.mean())
            sharpness = compute_sharpness(gray)
            max_val = float(gray.max())
            
            # Quality criteria:
            # - Laplacian sharpness just failing [0.45, 0.80)
            # - Not pitch black (mean >= 1.5)
            # - Prominent star presence (max >= 65 and >= 8 pixels above 45)
            if 0.45 <= sharpness < 0.80 and 1.5 <= mean_raw <= 25.0 and max_val >= 65.0:
                star_pixels = int(np.sum(gray >= 45))
                if star_pixels >= 8:
                    candidates.append({
                        'video_idx': v_idx,
                        'video_path': v_path,
                        'video_name': os.path.basename(v_path),
                        'frame_idx': f_idx,
                        'sharpness': sharpness,
                        'raw_mean': mean_raw,
                        'raw_max': max_val,
                        'star_pixels': star_pixels
                    })
            f_idx += 1
        cap.release()

    df_candidates = pd.DataFrame(candidates)
    print(f"Found {len(df_candidates)} candidates meeting all quality checks.")
    
    if len(df_candidates) == 0:
        return

    df_candidates = df_candidates.sort_values(by=['video_idx', 'frame_idx']).reset_index(drop=True)
    indices = np.linspace(0, len(df_candidates) - 1, min(n_samples, len(df_candidates)), dtype=int)
    selected = df_candidates.iloc[indices].copy().reset_index(drop=True)

    records = []
    for i, row in selected.iterrows():
        cap = cv2.VideoCapture(row['video_path'])
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(row['frame_idx']))
        ret, frame = cap.read()
        cap.release()

        if ret and frame is not None:
            # Inject physical light pollution model
            lp_frame = apply_physical_light_pollution(frame, brightness_scale=brightness_scale)
            m = compute_metrics(lp_frame)

            out_name = f"motion_blur_{i+1:02d}_vid{row['video_idx']:02d}_f{int(row['frame_idx']):05d}_sharp{row['sharpness']:.2f}.jpeg"
            out_path = os.path.join(out_dir, out_name)
            cv2.imwrite(out_path, lp_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

            records.append({
                'filename': out_name,
                'source_video': row['video_name'],
                'frame_index': int(row['frame_idx']),
                'raw_sharpness': round(row['sharpness'], 4),
                'raw_mean': round(row['raw_mean'], 2),
                'raw_max': round(row['raw_max'], 1),
                'lp_mean': m['mean'],
                'lp_horizon_gradient': m['horizon_gradient'],
                'lp_bkg_sigma': m['bkg_sigma'],
                'lp_max': m['max'],
                'lp_sat_pct': m['sat_pct']
            })

    df_out = pd.DataFrame(records)
    csv_path = os.path.join(out_dir, "motion_blur_metadata.csv")
    df_out.to_csv(csv_path, index=False)
    print(f"Saved {len(df_out)} images with light pollution to {out_dir}/ and metadata to {csv_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract motion-blurred frames and inject physical light pollution.")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--out_dir", default="motion_blur")
    parser.add_argument("--n_samples", type=int, default=50)
    parser.add_argument("--brightness_scale", type=float, default=0.85)
    args = parser.parse_args()
    generate_dataset(data_dir=args.data_dir, out_dir=args.out_dir, n_samples=args.n_samples, brightness_scale=args.brightness_scale)
