# Conventional Light Pollution Treatment Flowchart

Based on the degradation model in Equation (2) of the project proposal:
$$I_p(x, y) = I(x, y) + B(x, y) + n(x, y)$$

* $I(x, y)$: Pristine star signal (true celestial point sources).
* $B(x, y)$: Spatially-varying unwanted background illumination (skyglow, horizon gradient, urban lighting dome).
* $n(x, y)$: Additive noise (photon shot noise and sensor read noise).

---

## Pipeline Flowchart with Mathematical Estimation Terms

```mermaid
flowchart TD
    subgraph Model["Light Pollution Degradation Model:  Ip(x, y) = I(x, y) + B(x, y) + n(x, y)"]
        direction TB

        subgraph S1["Stage 1: Input Degradation"]
            direction LR
            T1["Term: Ip(x, y)<br/>(Observed image)"] --- P1["Light-Polluted Capture<br/>Raw image containing star flux I, skyglow B, and noise n"]
        end

        subgraph S2["Stage 2: Background Estimation"]
            direction LR
            T2["Estimating: B_hat(x, y)<br/>(Target: Unwanted skyglow B)"] --- P2["Morphological Opening<br/>Large elliptical structuring element filters out small stars<br/>to reconstruct smooth 2D skyglow surface B_hat(x, y)"]
        end

        subgraph S3["Stage 3: Background Removal"]
            direction LR
            T3["Calculating: Ip - B_hat<br/>(Target: I + n)"] --- P3["Top-Hat Subtraction<br/>Subtracts estimated background B_hat from input Ip<br/>eliminating the broad gradient while retaining stellar peaks"]
        end

        subgraph S4["Stage 4: Signal Restoration"]
            direction LR
            T4["Estimating: I_hat(x, y)<br/>(Target: Clean image I)"] --- P4["Pedestal Preservation & Color Neutralization<br/>Adds calibrated floor P_sky = 20 to prevent clipping<br/>and neutralizes sodium/amber cast to cosmic charcoal"]
        end

        subgraph S5["Stage 5: Downstream Extraction"]
            direction LR
            T5["Extracting: Stars (x, y)<br/>(Target: Celestial coordinates)"] --- P5["DAOStarFinder Point-Source Detection<br/>Detects star centroids on restored I_hat with high SNR<br/>(Average recovery gain: +34.5 stars per frame)"]
        end

        P1 --> P2
        P2 --> P3
        P3 --> P4
        P4 --> P5
    end
```

---

### Step-by-Step Mathematical Term Mapping

| Pipeline Stage | Mathematical Term | What It Estimates / Operates On | Conventional Method Action |
| :--- | :--- | :--- | :--- |
| **Stage 1: Input** | $I_p(x, y)$ | Observed degraded image | Captures raw night-sky frame containing true stars $I$, skyglow $B$, and noise $n$. |
| **Stage 2: Estimation** | $\hat{B}(x, y)$ | **Estimates $B(x, y)$** (unwanted background) | Applies morphological opening $\text{Opening}_K(I_p)$ to filter out compact stars and isolate the continuous 2D skyglow surface. |
| **Stage 3: Subtraction** | $I_p(x, y) - \hat{B}(x, y)$ | **Isolates $I(x, y) + n(x, y)$** | Top-Hat difference removes the smooth background gradient, keeping high-frequency star peaks. |
| **Stage 4: Restoration** | $\hat{I}(x, y)$ | **Estimates $I(x, y)$** (pristine image) | Injects non-clipping black pedestal ($+20.0$) and neutralizes amber color cast, restoring clean star contrast. |
| **Stage 5: Detection** | Star Centroids $(x_i, y_i)$ | Ground-truth coordinates | `DAOStarFinder` extracts star locations from restored $\hat{I}(x, y)$ that were previously hidden in $B(x, y)$. |
