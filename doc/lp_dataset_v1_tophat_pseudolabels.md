# Light-Pollution U-Net Dataset — v1: Top-Hat Pseudo-Labels + QC (superseded)

**Status:** superseded by v2, which uses clean video frames as targets with randomized synthetic light pollution (`src/build_lp_unet_dataset.py`).
**Code (kept for reproducibility):** `src/build_lp_unet_dataset_tophat_v1.py`, `src/lp_qc.py`
**Outputs:** `datasets/lp_unet_tophat_v1/` (gitignored: `images.csv`, `patches.csv`, `qc_report.md`, montages)

```bash
python src/build_lp_unet_dataset_tophat_v1.py            # ~1 min, 15 workers
python src/build_lp_unet_dataset_tophat_v1.py --refilter --patch_fp_abs 3
```

---

## 1. Goal

Build `(input, target)` pairs for a U-Net light-pollution remover, where:
- **input** is a light-polluted frame from `data/`;
- **target** is the conventional Morphological Top-Hat output (a pseudo-label).

Pairs whose pseudo-label is unreliable are rejected. DAOStarFinder is used only as a QC tool during data preparation and is never part of training.

## 2. Source data

| Item | Detail |
|---|---|
| Inputs | 640 frames `data/lp_frame_vidXX_fYYYYY.jpeg`, 1024×576 (portrait), JPEG q95 |
| How inputs were made | `src/parse_and_transform_video_frames.py`: `I_p = I_clean + B(x,y) + n`, with B fixed (horizon gradient `20 + 60·y^2.2`, amber dome at x=0.55, colour weights BGR = [0.70, 0.90, 1.15], scale 0.85, Gaussian noise σ = 1.5) |
| Clean reference | Re-extracted from `raw_data/<source_video>` at `frame_index` (from `data/light_polluted_dataset_metadata.csv`) by reading each video sequentially once. Used **only for grading**. |
| Real held-out set | 6 `raw_data/WhatsApp Image*.jpeg` photos (1024×768, real light pollution, no clean reference), assigned `split = eval_real` |

Frames per video: vid01 = 40, vid02 = 8, vid03 = 250, vid04 = 343.

## 3. What was done to each image

For every frame (multiprocess):

1. **Top-hat treatment.** Reuses `treat_light_pollution_tophat` from `src/benchmark_star_detector.py`:
   - a per-channel morphological opening with a 45×45 elliptical kernel gives the background `B̂`;
   - `target = input − B̂ + 20` (cosmic pedestal);
   - the sky colour is neutralised by shifting channel medians to their mean;
   - the result is clipped to uint8.

   Saved as lossless PNG: `<id>_input.png`, `<id>_target.png`, `<id>_bkg.png`, `<id>_clean.png`. Check: `|target − tophat(input)| = 0` for every image.
2. **Star detection, three times.** `run_detection` (DAOStarFinder, FWHM 3, threshold `4·mad_std`) is run on the input, the treated image and the clean frame. Treated detections are matched one-to-one to clean detections within 3 px (KD-tree, greedy), which gives TP / FP / FN, precision, recall and F1.
3. **Image-level QC metrics** (`src/lp_qc.py`):
   - *Darkness:* sky median and its offset from the pedestal, `mad_std`, 99th percentile, residual horizon gradient (bottom 35% mean − top 35% mean), channel-median spread.
   - *Artifacts:* fraction of pixels clipped to 0, fraction saturated (≥ 240), low-frequency residue (std of a Gaussian blur with σ = 15), and extended bright structures (connected components above `median + 5σ` with area ≥ 1590 px ≈ the kernel area, which catches horizon edges, city lights and the moon).
4. **Patches.** 256×256 tiles with stride 128 (28 per frame). Detections are computed once per full image and assigned to patches by coordinate. Per patch: median, low-frequency std, extended-structure pixels, and patch-local TP / FP / FN.

## 4. Filtering rules (final thresholds)

**Image rejected** if any of these hold. The image level was deliberately relaxed to catch only catastrophic frames.

| Rule | Condition |
|---|---|
| `fp_jump` | `FP > max(40, 5 · n_clean)` |
| `low_precision` | `precision < 0.1` and `n_treated ≥ 10` |
| `not_dark` | `|sky_median − 20| > 8` |
| `gradient` | `|residual_gradient| > 5` |
| `color_cast` | `channel_spread > 6` |
| `clipping` | `clip0 > 2%` or `sat > 1%` |
| `lowfreq_residue` | `lowfreq_std > 3.0` |

**Patch rejected** if any of these hold:

| Rule | Condition |
|---|---|
| `image_rejected` | its image was rejected |
| `excluded_split` | its image is in a split-boundary gap |
| `extended_artifact` | it overlaps any extended bright structure |
| `fp_excess` | `FP > max(2, 0.3 · n_clean_patch)` |
| `not_dark` | `|median − 20| > 8` |
| `lowfreq_residue` | `lowfreq_std > 2.0` |
| `starless_cap` | starless patches randomly capped at 30% of kept patches per split (seeded) |

**Splits.**
- Each video is cut into blocks of 160 frame indices (about 6.5 s), and the blocks are shuffled into train / val / test at 70 / 15 / 15 (seed derived from `crc32(video name)`).
- Frames within 16 indices of a boundary where the split changes are dropped (`gap`).
- Videos with fewer than 20 frames go entirely to train.
- Leakage is checked by assertion: frames in different splits are at least 16 indices apart.

## 5. Calibration history

1. **First thresholds** (`tau_jump = 3`, `img_fp_abs = 15`, `p_min = 0.3`) rejected 58% of images, and val/test were left with about 100 patches. Many visually good patches were dropped only because their parent image failed.
2. **Image level relaxed** to catastrophic-only (5 / 40 / 0.1); the patch level does the fine selection.
3. **Contiguous 70/15/15 time split** put val/test at the end of each video, where quality is worst (vid04's val block had a median of 80 FPs). Replaced with interleaved blocks.
4. **96-frame blocks with a 24-frame gap** dropped 24% of images into gaps. Changed to 160-frame blocks with a 16-frame gap.
5. **Bug:** the split seed used Python `hash()`, which is salted per process, so splits were not reproducible. Fixed with `zlib.crc32`.

## 6. Results (final run)

**Images:** 361 / 647 kept.

| Split | Total | Kept |
|---|---|---|
| train | 372 | 234 |
| val | 85 | 33 |
| test | 98 | 53 |
| gap | 86 | — |
| eval_real | 6 | 4 |

The two failed real photos (03 and 04) have strong horizon glow and lights.

**Pseudo-label quality vs clean frames** (pooled):

| Group | n images | Mean n_clean | Mean n_treated | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| kept | 357 | 6.4 | 14.8 | 0.317 | 0.734 | 0.442 |
| rejected | 284 | 7.1 | 63.9 | 0.096 | 0.865 | 0.173 |
| all | 641 | 6.7 | 36.6 | **0.146** | 0.796 | 0.246 |

**Patches kept:** 3,675 = 2,965 train / 320 val / 250 test / 140 eval_real (about 70% with stars).

| Patch group | Precision | Recall |
|---|---|---|
| kept | 0.703 | 0.879 |
| rejected | 0.110 | 0.756 |

**Patch reject counts:** image_rejected 8022, fp_excess 5189, starless_cap 4298, excluded_split 2408, extended_artifact 1593, lowfreq_residue 1184, not_dark 3.

## 7. Observations and why v1 was superseded

- **Top-hat false positives are severe.** Image-level precision against clean frames is only 0.146: about 37 detections for about 7 real stars. False positives come from:
  - coloured JPEG/chroma noise blobs amplified relative to the flattened background;
  - horizon and terrain edges;
  - city lights.
- **QC separates good labels from bad.** Kept patches reach precision 0.70 versus 0.11 for rejected ones. The rejected-patch montage shows they really are horizon edges, lights and noise-dominated sky.
- **Even kept pseudo-labels carry about 30% false positives**, so a U-Net trained on them would at best imitate top-hat, errors included.
- **The synthetic B(x,y) is identical in every frame.** Measured `blur(input − clean)`: mean 36.8 for all frames, with differences under 2 grey levels (only from clipping and JPEG). The clean frames are an exact, registered target, but training on these fixed inputs would let the network memorise one field.

**Decision → v2:**
- **target = clean video frame**;
- **inputs re-synthesised on the fly** with randomised light pollution (strength, gradient direction and shape, domes, colour, noise, JPEG);
- the fixed `data/` JPEGs are kept as a fixed synthetic test set, and the real photos as the out-of-distribution eval;
- top-hat becomes a baseline.

Some clean frames are not dark themselves (raw_mean up to 118, gradient up to 84), so v2 QC checks the **darkness of the target** rather than pseudo-label false positives.
