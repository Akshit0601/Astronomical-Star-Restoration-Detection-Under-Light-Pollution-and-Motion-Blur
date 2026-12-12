# Morphological Top-Hat Treatment & Star Detection Benchmark Report

**Project**: ECE 253 - Star Detection Under Real-World Image Degradations  
**Pipeline**: Morphological Top-Hat Background Extraction (Section 2.2) + DAOStarFinder  
**Dataset**: 20 Representative Captures (6 Original Real Photographs + 14 Night Sky Video Frames)  

---

## 1. Executive Summary & Pipeline Overview

The pipeline utilizes **Morphological Top-Hat Filtering** as proposed in **Section 2.2 of the ECE 253 project report**:

$$\hat{I}(x, y) = I_p(x, y) - \text{Opening}_{K}(I_p)(x, y) + P_{\text{sky}} + \Delta C$$

By employing an elliptical structuring element ($K$ of size $45 \times 45$), the morphological opening isolates the broad atmospheric skyglow and horizon gradient without retaining stellar point sources. Subtracting this background surface while preserving a calibrated cosmic pedestal ($P_{\text{sky}} = 20$) produces crisp, pinpoint stars against a clean, flat dark-sky background without black-clipping.

### 5-Panel Stacked Visualization Layout
Every processed image is saved in the exact 5-panel stacked format:
$$\textbf{[ 1. raw ]} \longrightarrow \textbf{[ 2. star det_raw ]} \longrightarrow \textbf{[ 3. bg (Opening) ]} \longrightarrow \textbf{[ 4. treated (Top-Hat) ]} \longrightarrow \textbf{[ 5. star (det_treated) ]}$$

1. **`1. raw`**: The original light-polluted capture with visible amber/orange skyglow and horizon gradient.
2. **`2. star det_raw`**: Baseline `DAOStarFinder` detections overlaid on raw (masked by skyglow; average: **0.3 stars**).
3. **`3. bg`**: The estimated smooth 2D light pollution surface $\hat{B}(x, y)$ extracted via multi-channel morphological opening.
4. **`4. treated`**: The photographic restored image (clean flat dark sky, cosmic black pedestal preserved, sodium color cast neutralized).
5. **`5. star (det_treated)`**: Restored `DAOStarFinder` detections on the treated image (recovering an average of **34.8 stars**; **+34.5 stars** gained).

---

## 2. Quantitative Results Table (20 Images)

| # | Image File | Type | Raw Grad | Treated Grad | Raw Stars | Treated Stars | Recovery Gain |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | `WhatsApp Image 2026-11-16 at...` | Original Photograph | 25.3 | **-0.6** | 2 | **14** | **+12** |
| 2 | `WhatsApp Image 2026-11-16 at...` | Original Photograph | 31.3 | **-0.2** | 2 | **17** | **+15** |
| 3 | `WhatsApp Image 2026-11-16 at...` | Original Photograph | 11.9 | **1.4** | 0 | **26** | **+26** |
| 4 | `WhatsApp Image 2026-11-16 at...` | Original Photograph | 13.2 | **3.1** | 0 | **139** | **+139** |
| 5 | `WhatsApp Image 2026-11-16 at...` | Original Photograph | 96.0 | **8.1** | 1 | **121** | **+120** |
| 6 | `WhatsApp Image 2026-11-16 at...` | Original Photograph | 64.4 | **-1.5** | 0 | **46** | **+46** |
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

---

## 3. Aggregate Performance Metrics

- **Horizon Gradient Reduction**: Average gradient decreased from **48.3** to **0.7**.
- **Star Recovery Rate**: Uncorrected detection average of **0.3 stars** increased to **34.8 stars** after Top-Hat treatment.
- **Average Recovery Gain**: **+34.5 celestial point sources recovered per image**.

---

## 4. Key Artifacts & File Locations

- **20 Stacked 5-Panel Figures**: `results/final_stacked_comparisons/`
- **Benchmark Summary Spreadsheet**: `results/final_benchmark_summary.csv`
- **Diagnostic Overview Figure**: `results/final_star_detection_benchmark.png`
- **Pipeline Implementation Script**: `src/benchmark_star_detector.py`
