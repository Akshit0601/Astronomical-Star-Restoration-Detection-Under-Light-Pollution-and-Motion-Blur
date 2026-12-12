# Star Detection Benchmark Evaluation (20 Images)

This evaluation benchmark records point-source detection performance before and after the Morphological Top-Hat light pollution treatment pipeline.

All 5-panel stacked comparison images are saved in the [`stacked_results/`](../../results/light_pollution/tophat/stacked_results/) directory.

Layout of each 5-panel stacked image:
$$\textbf{[ 1. Raw Input ]} \longrightarrow \textbf{[ 2. Raw Detection ]} \longrightarrow \textbf{[ 3. Skyglow Surface B(x,y) ]} \longrightarrow \textbf{[ 4. Treated (Top-Hat) ]} \longrightarrow \textbf{[ 5. Treated Detection ]}$$

---

## 1. Summary Evaluation Table

Fill in your observed **False Positives (FPs)** in the dedicated blank column below:

| # | Image File | Type | Stars Before (Raw) | Stars After (Treated) | Recovery Gain | FPs (To Fill) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **01** | `WhatsApp Image 2026-11-16 at 3.27.06 PM (1).jpeg` | Original Photo | 2 | 14 | **+12** | `[   3  ]` |
| **02** | `WhatsApp Image 2026-11-16 at 3.27.06 PM (2).jpeg` | Original Photo | 2 | 17 | **+15** | `[   5  ]` |

| **07** | `lp_frame_vid01_f00036.jpeg` | Video Frame | 0 | 0 | **+0** | `[ 0]` |
| **08** | `lp_frame_vid03_f00036.jpeg` | Video Frame | 0 | 2 | **+2** | `[ 0]` |
| **09** | `lp_frame_vid03_f00300.jpeg` | Video Frame | 0 | 14 | **+14** | `[   5  ]` |
| **10** | `lp_frame_vid03_f00500.jpeg` | Video Frame | 0 | 2 | **+2** | `[  2   ]` |
| **14** | `lp_frame_vid04_f00200.jpeg` | Video Frame | 0 | 2 | **+2** | `[    0 ]` |
| **15** | `lp_frame_vid04_f00400.jpeg` | Video Frame | 0 | 5 | **+5** | `[    0 ]` |
| **16** | `lp_frame_vid04_f00640.jpeg` | Video Frame | 0 | 8 | **+8** | `[  2   ]` |
| **17** | `lp_frame_vid04_f00892.jpeg` | Video Frame | 0 | 7 | **+7** | `[  3   ]` |


---

## 2. Per-Image Breakdown & Review Cards

### Image 01
* **Source File:** `WhatsApp Image 2026-11-16 at 3.27.06 PM (1).jpeg` (Original Photograph)
* **Stacked Result:** [`stacked_results/image_01_original_stacked.png`](../../results/light_pollution/tophat/stacked_results/image_01_original_stacked.png)
* **Stars Detected Before:** `2`
* **Stars Detected After:** `14` (Gain: `+12`)
* **False Positives (FPs):** `[       ]`
* **User Notes:** `[                                           ]`

---

### Image 02
* **Source File:** `WhatsApp Image 2026-11-16 at 3.27.06 PM (2).jpeg` (Original Photograph)
* **Stacked Result:** [`stacked_results/image_02_original_stacked.png`](../../results/light_pollution/tophat/stacked_results/image_02_original_stacked.png)
* **Stars Detected Before:** `2`
* **Stars Detected After:** `17` (Gain: `+15`)
* **False Positives (FPs):** `[       ]`
* **User Notes:** `[                                           ]`

---

### Image 03
* **Source File:** `WhatsApp Image 2026-11-16 at 3.27.07 PM (1).jpeg` (Original Photograph)
* **Stacked Result:** [`stacked_results/image_03_original_stacked.png`](../../results/light_pollution/tophat/stacked_results/image_03_original_stacked.png)
* **Stars Detected Before:** `0`
* **Stars Detected After:** `26` (Gain: `+26`)
* **False Positives (FPs):** `[       ]`
* **User Notes:** `[                                           ]`

---

### Image 04
* **Source File:** `WhatsApp Image 2026-11-16 at 3.27.07 PM (3).jpeg` (Original Photograph)
* **Stacked Result:** [`stacked_results/image_04_original_stacked.png`](../../results/light_pollution/tophat/stacked_results/image_04_original_stacked.png)
* **Stars Detected Before:** `0`
* **Stars Detected After:** `139` (Gain: `+139`)
* **False Positives (FPs):** `[       ]`
* **User Notes:** `[                                           ]`

---

### Image 05
* **Source File:** `WhatsApp Image 2026-11-16 at 3.27.07 PM (4).jpeg` (Original Photograph)
* **Stacked Result:** [`stacked_results/image_05_original_stacked.png`](../../results/light_pollution/tophat/stacked_results/image_05_original_stacked.png)
* **Stars Detected Before:** `1`
* **Stars Detected After:** `121` (Gain: `+120`)
* **False Positives (FPs):** `[       ]`
* **User Notes:** `[                                           ]`

---

### Image 06
* **Source File:** `WhatsApp Image 2026-11-16 at 3.27.07 PM.jpeg` (Original Photograph)
* **Stacked Result:** [`stacked_results/image_06_original_stacked.png`](../../results/light_pollution/tophat/stacked_results/image_06_original_stacked.png)
* **Stars Detected Before:** `0`
* **Stars Detected After:** `46` (Gain: `+46`)
* **False Positives (FPs):** `[       ]`
* **User Notes:** `[                                           ]`

---

### Image 07
* **Source File:** `lp_frame_vid01_f00036.jpeg` (Video Frame)
* **Stacked Result:** [`stacked_results/image_07_video_stacked.png`](../../results/light_pollution/tophat/stacked_results/image_07_video_stacked.png)
* **Stars Detected Before:** `0`
* **Stars Detected After:** `0` (Gain: `+0`)
* **False Positives (FPs):** `[       ]`
* **User Notes:** `[                                           ]`

---

### Image 08
* **Source File:** `lp_frame_vid03_f00036.jpeg` (Video Frame)
* **Stacked Result:** [`stacked_results/image_08_video_stacked.png`](../../results/light_pollution/tophat/stacked_results/image_08_video_stacked.png)
* **Stars Detected Before:** `0`
* **Stars Detected After:** `2` (Gain: `+2`)
* **False Positives (FPs):** `[       ]`
* **User Notes:** `[                                           ]`

---

### Image 09
* **Source File:** `lp_frame_vid03_f00300.jpeg` (Video Frame)
* **Stacked Result:** [`stacked_results/image_09_video_stacked.png`](../../results/light_pollution/tophat/stacked_results/image_09_video_stacked.png)
* **Stars Detected Before:** `0`
* **Stars Detected After:** `14` (Gain: `+14`)
* **False Positives (FPs):** `[       ]`
* **User Notes:** `[                                           ]`

---

### Image 10
* **Source File:** `lp_frame_vid03_f00500.jpeg` (Video Frame)
* **Stacked Result:** [`stacked_results/image_10_video_stacked.png`](../../results/light_pollution/tophat/stacked_results/image_10_video_stacked.png)
* **Stars Detected Before:** `0`
* **Stars Detected After:** `2` (Gain: `+2`)
* **False Positives (FPs):** `[       ]`
* **User Notes:** `[                                           ]`

---

### Image 11
* **Source File:** `lp_frame_vid03_f00748.jpeg` (Video Frame)
* **Stacked Result:** [`stacked_results/image_11_video_stacked.png`](../../results/light_pollution/tophat/stacked_results/image_11_video_stacked.png)
* **Stars Detected Before:** `0`
* **Stars Detected After:** `148` (Gain: `+148`)
* **False Positives (FPs):** `[       ]`
* **User Notes:** `[                                           ]`

---

### Image 12
* **Source File:** `lp_frame_vid03_f01028.jpeg` (Video Frame)
* **Stacked Result:** [`stacked_results/image_12_video_stacked.png`](../../results/light_pollution/tophat/stacked_results/image_12_video_stacked.png)
* **Stars Detected Before:** `0`
* **Stars Detected After:** `3` (Gain: `+3`)
* **False Positives (FPs):** `[       ]`
* **User Notes:** `[                                           ]`

---

### Image 13
* **Source File:** `lp_frame_vid03_f01244.jpeg` (Video Frame)
* **Stacked Result:** [`stacked_results/image_13_video_stacked.png`](../../results/light_pollution/tophat/stacked_results/image_13_video_stacked.png)
* **Stars Detected Before:** `0`
* **Stars Detected After:** `5` (Gain: `+5`)
* **False Positives (FPs):** `[       ]`
* **User Notes:** `[                                           ]`

---

### Image 14
* **Source File:** `lp_frame_vid04_f00200.jpeg` (Video Frame)
* **Stacked Result:** [`stacked_results/image_14_video_stacked.png`](../../results/light_pollution/tophat/stacked_results/image_14_video_stacked.png)
* **Stars Detected Before:** `0`
* **Stars Detected After:** `2` (Gain: `+2`)
* **False Positives (FPs):** `[       ]`
* **User Notes:** `[                                           ]`

---

### Image 15
* **Source File:** `lp_frame_vid04_f00400.jpeg` (Video Frame)
* **Stacked Result:** [`stacked_results/image_15_video_stacked.png`](../../results/light_pollution/tophat/stacked_results/image_15_video_stacked.png)
* **Stars Detected Before:** `0`
* **Stars Detected After:** `5` (Gain: `+5`)
* **False Positives (FPs):** `[       ]`
* **User Notes:** `[                                           ]`

---

### Image 16
* **Source File:** `lp_frame_vid04_f00640.jpeg` (Video Frame)
* **Stacked Result:** [`stacked_results/image_16_video_stacked.png`](../../results/light_pollution/tophat/stacked_results/image_16_video_stacked.png)
* **Stars Detected Before:** `0`
* **Stars Detected After:** `8` (Gain: `+8`)
* **False Positives (FPs):** `[       ]`
* **User Notes:** `[                                           ]`

---

### Image 17
* **Source File:** `lp_frame_vid04_f00892.jpeg` (Video Frame)
* **Stacked Result:** [`stacked_results/image_17_video_stacked.png`](../../results/light_pollution/tophat/stacked_results/image_17_video_stacked.png)
* **Stars Detected Before:** `0`
* **Stars Detected After:** `7` (Gain: `+7`)
* **False Positives (FPs):** `[       ]`
* **User Notes:** `[                                           ]`

---

### Image 18
* **Source File:** `lp_frame_vid04_f01192.jpeg` (Video Frame)
* **Stacked Result:** [`stacked_results/image_18_video_stacked.png`](../../results/light_pollution/tophat/stacked_results/image_18_video_stacked.png)
* **Stars Detected Before:** `0`
* **Stars Detected After:** `75` (Gain: `+75`)
* **False Positives (FPs):** `[       ]`
* **User Notes:** `[                                           ]`

---

### Image 19
* **Source File:** `lp_frame_vid04_f01412.jpeg` (Video Frame)
* **Stacked Result:** [`stacked_results/image_19_video_stacked.png`](../../results/light_pollution/tophat/stacked_results/image_19_video_stacked.png)
* **Stars Detected Before:** `0`
* **Stars Detected After:** `44` (Gain: `+44`)
* **False Positives (FPs):** `[       ]`
* **User Notes:** `[                                           ]`

---

### Image 20
* **Source File:** `lp_frame_vid04_f01612.jpeg` (Video Frame)
* **Stacked Result:** [`stacked_results/image_20_video_stacked.png`](../../results/light_pollution/tophat/stacked_results/image_20_video_stacked.png)
* **Stars Detected Before:** `1`
* **Stars Detected After:** `18` (Gain: `+17`)
* **False Positives (FPs):** `[       ]`
* **User Notes:** `[                                           ]`
