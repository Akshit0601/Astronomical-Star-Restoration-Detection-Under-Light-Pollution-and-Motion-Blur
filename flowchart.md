# Light Pollution Data Generation Pipeline Flowchart

This flowchart illustrates the video frame extraction, quality filtering, physical light pollution injection, and dataset cataloging pipeline implemented in [`src/parse_and_transform_video_frames.py`](file:///home/akshit/ece_253/src/parse_and_transform_video_frames.py).

```mermaid
flowchart TD
    %% Inputs
    subgraph S1["1. Video Ingestion & Sampling"]
        A["Input Night-Sky Videos (.mp4) in data/"] --> B["Stream Video Capture (cv2.VideoCapture)"]
        B --> C["Sample Frame at interval (stride = 4)"]
    end

    %% Quality Validation
    subgraph S2["2. Quality Filtering"]
        C --> D{"Is Frame Mean < 0.5?"}
        D -- "Yes (Empty / Covered)" --> DROP1["Drop Frame"]
        D -- "No" --> E["Compute Laplacian Variance Sharpness"]
        E --> F{"Sharpness < 0.8 AND Mean < 20.0?"}
        F -- "Yes (Severe Shake Blur)" --> DROP2["Drop Frame"]
    end

    %% Physical Modeling & Injection
    subgraph S3["3. Physical Light Pollution Injection: Ip = I + B + n"]
        F -- "No (Passed Quality Check)" --> G["Normalized Grid Coordinates: x, y in [0, 1]"]
        
        G --> H["Exponential Horizon Gradient<br/>base_skyglow + 60 * y^2.2"]
        G --> I["Urban Light Dome<br/>2D Gaussian Centered at Horizon"]
        
        H --> J["Sum Components & Scale<br/>B_total = 0.85 * (Horizon + Dome)"]
        I --> J
        
        J --> K["Apply Sodium/Amber Spectral Weights<br/>BGR = [0.70, 0.90, 1.15] * B_total"]
        K --> L["Add Photon Shot Noise<br/>n ~ N(0, 1.5^2)"]
        
        L --> M["Composite & Clip<br/>Ip = clip(I + B_color + noise, 0, 255)"]
    end

    %% Metrics & Cataloging
    subgraph S4["4. Metadata Cataloging & Export"]
        M --> N["Compute Frame Diagnostics<br/>(Mean, Median, Gradient, MAD Sigma, Saturation %)"]
        
        N --> O["Save Degraded Image<br/>data/lp_frame_vidXX_fXXXXX.jpeg (Quality 95)"]
        N --> P["Append Metrics Record to Dataset Table"]
        
        P --> Q["Export Metadata Catalog<br/>data/light_polluted_dataset_metadata.csv"]
    end
```

---

### Pipeline Stage Details

| Stage | Operation | Description / Formula |
| :--- | :--- | :--- |
| **Ingestion** | Frame Striding | Iterates through raw night-sky video with `stride=4` to capture diverse sky orientations without redundant frames. |
| **Quality Filter** | Black Frame Rejection | Drops frames with `mean < 0.5` (lens caps, dark transitions). |
| **Quality Filter** | Motion/Shake Blur Filter | Discards low-light frames where `Laplacian.var() < 0.8` to ensure ground-truth reference stars remain sharp. |
| **Physical Model** | Horizon Gradient | $B_{\text{horizon}}(y) = 20.0 + 60.0 \cdot y^{2.2}$ (exponential brightening toward horizon $y=1$). |
| **Physical Model** | Urban Light Dome | $\text{Dome}(x, y) = 35.0 \cdot \exp\left(-\left(\frac{(x - 0.55)^2}{2(0.25)^2} + \frac{(y - 1.0)^2}{2(0.35)^2}\right)\right)$. |
| **Physical Model** | Chromatic Tint | Scales total background by $0.85$ and applies amber/sodium skyglow weights: $\text{BGR} = [0.70, 0.90, 1.15]$. |
| **Physical Model** | Photon Shot Noise | Injects zero-mean Gaussian noise $\sigma = 1.5$ to simulate elevated sensor photon noise under skyglow. |
| **Output** | Storage & Logging | Writes JPEG frames (quality 95) and updates [`data/light_polluted_dataset_metadata.csv`](file:///home/akshit/ece_253/data/light_polluted_dataset_metadata.csv). |
