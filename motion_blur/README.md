# Section 2: Star-Image Motion Deblurring (Tuned TV–RL Hybrid + NAFNet)

```
common/      psf.py (motion kernels, FFT conv) | synthetic.py (star fields + degradation) | metrics.py | io_utils.py
classical/   hybrid_tv_rl.py (improved hybrid) | tune.py (Optuna / random search) | run_hybrid.py (CLI)
ml/          nafnet.py | dataset.py | losses.py | train.py | predict.py (tiled inference)
data_prep/   build_dataset.py (main) | readers | standardize | quality | video_pairs | synth | inspect_dataset | selftest
infer/       deblur.py (main CLI) | prepare | psf_estimate | engines | pipeline | video | selftest
scripts/     make_pairs.py (preprocessing) | compare.py (benchmark everything)
             mb_report_evalutation_script.ipynb (report tables & figures) | mb_tuning_training_preliminarytesting_script.ipynb (training, tuning, preliminary tests)
```
Run commands below from inside `motion_blur/` (`cd motion_blur`) after installing dependencies from the repository root (`pip install -r ../requirements.txt`) or `pip install -r requirements.txt`.

## Data & Checkpoints

Download `data/` and `ckpt/` from **[Google Drive](https://drive.google.com/drive/folders/1tPpghPaoqUmJWikRhYZnxdwUpjjEi05g?usp=sharing)** and place them at the repository root (`../data/motion_blur/` and `../ckpt/motion_blur/`):

```
data/motion_blur/
├── raw data/          videos and images collected physically (unprocessed); input to data_prep.build_dataset
├── prepared.zip       standardised dataset (photos + synthetic pairs generated from the videos), produced by data_prep
└── test_images/       real-world images used for visual testing and showcased in the final presentation

ckpt/motion_blur/
├── best.pt            trained NAFNet checkpoint
└── tuned_params.json  tuned TV–RL hybrid parameters used for the results in the report
```

**Quick start (use the shipped dataset, no preprocessing needed):**
```
unzip ../data/motion_blur/prepared.zip -d ../data/motion_blur/      # -> ../data/motion_blur/prepared/
```
All commands below assume this unzipped folder: `../data/motion_blur/prepared`. (If the archive does not contain a top-level `prepared/` folder, extract it into `../data/motion_blur/prepared/` instead.)

> **Reproducing the report:** use the provided `../ckpt/motion_blur/tuned_params.json` for the classical hybrid. You can re-run the tuning (Section 2), but the resulting values will vary between runs, so write them to a different file to avoid overwriting the reference parameters.

## Reproducing the report and presentation results (notebooks)

Two Jupyter notebooks in `scripts/` were used to produce the numbers, tables and figures in the report and the presentation. Both run on **Colab (GPU runtime)** or a **local Jupyter with a GPU**, and both need `data/` and `ckpt/` from the Google Drive link above.

| Notebook | What it does | Where the outputs go |
| :--- | :--- | :--- |
| `scripts/mb_report_evalutation_script.ipynb` | Evaluation for the report: dataset statistics, synthetic benchmark (N = 50) with detection precision/recall/F1, results by blur length, PSF-jitter robustness, hybrid ablation, blind PSF estimation, held-out real video pairs, naturally blurred photos, training curve and runtime/size. Uses the shipped `best.pt` and `tuned_params.json`. | `results/motion_blur/report_results/` (`tab_*.tex` LaTeX table rows, `mb_*.png` figures, `*.csv`) |
| `scripts/mb_tuning_training_preliminarytesting_script.ipynb` | Development workflow: NAFNet training, classical hybrid tuning, preliminary results on the val/test sets (`ml.predict` on `real_blur`, `scripts.compare`), and deblurring of `data/motion_blur/test_images`. | `ckpt/motion_blur/retrain/` (new model), `ckpt/motion_blur/tuned_params_retuned.json` (new parameters), `results/motion_blur/` (predictions, `cmp/` samples, deblurred test images) |

**How to run**
1. Open the notebook (Colab: upload or open from GitHub; local: `jupyter lab` from the repository root) and run it top to bottom.
2. In the first code cell (**PATH CONFIGURATION**), leave everything as `None` to auto-detect the paths from the repository layout, or set them manually. Usually only `REPO_ROOT` needs a value, for example `'/content/drive/MyDrive/ece_253'` on Colab with the repo and data on Drive.
3. The cell after it checks every path and prints what is missing. If a path fails, point it to:

   | Variable | Must point to |
   | :--- | :--- |
   | `REPO_ROOT` | the folder containing `motion_blur/`, `data/` and `ckpt/` |
   | `MB_CODE` | `<REPO_ROOT>/motion_blur` |
   | `PREPARED_DIR` | the unzipped folder containing `manifest.csv`, `pairs/`, `sharp/`, `real_blur/` (or set `PREPARED_ZIP` to `data/motion_blur/prepared.zip`, which is extracted automatically) |
   | `CKPT` | `ckpt/motion_blur/best.pt` |
   | `PARAMS_JSON` | `ckpt/motion_blur/tuned_params.json` |
   | `TEST_IMAGES` (training/testing notebook) | `data/motion_blur/test_images` |

**Notes**
- The report numbers are reproduced with the shipped `best.pt` and `tuned_params.json`, which is the default in both notebooks. In the training/tuning notebook, retraining and retuning write to **new** locations and never overwrite the shipped files. Set `USE_RETRAINED = True` / `USE_RETUNED = True` in its path cell to evaluate with the new ones; the values will differ slightly from the report.
- The evaluation notebook uses fixed seeds (the same 50 held-out synthetic images as `scripts/compare.py`), so its tables should match the report. Its synthetic benchmark prints the expected reference values for a quick check (NAFNet PSNR ≈ 47.05 dB, tuned hybrid ≈ 40.94 dB, blurred input ≈ 34.80 dB).
- To skip the long training run, simply do not run the training cell; the shipped checkpoint is used.

## 1. Build the standardised dataset from your photos + videos (optional)

Only needed if you want to regenerate `prepared/` from the raw captures (otherwise unzip `prepared.zip`, see above).
```
python -m data_prep.selftest                                   # sanity check on fabricated sources (no data needed)
python -m data_prep.build_dataset --src "../data/motion_blur/raw data" --dst ../data/motion_blur/prepared --workers 4
python -m data_prep.inspect_dataset --root ../data/motion_blur/prepared     # contact sheets in prepared/_preview
```
Look at `prepared/_overview/{sharp,blurred,ambiguous,unusable}/` once: those are thumbnails of every photo by the
label the pipeline gave it. Fix mistakes with `--labels labels.csv` (columns `file,label`; label = sharp|blurred|skip).

Outputs (all 256x256, 16-bit, grayscale, **linear light**, sky background normalised to 0.03):
```
prepared/sharp/{train,val,test}/            clean ground-truth patches (photos + video stacks)
prepared/pairs/{split}/{blur,sharp,psf}/    syn_* synthetic pairs, vid_* real frame-averaged pairs, psf/*.npy = exact kernel
prepared/real_blur/{split}/                 naturally blurred photos (no ground truth) -> qualitative / blind tests
prepared/manifest.csv                       one row per file: source, split, origin, gain, scale, noise, kernel type/length...
```
Train on it: `python -m ml.train --data prepared --prepared-dir ../data/motion_blur/prepared --preset small --iters 80000 --amp`
(on-the-fly blur of `sharp/` + fixed pairs + 25% synthetic star fields). Tune the classical hybrid on it by pointing
`classical.tune` at pairs + `psf/*.npy` (it currently draws its own synthetic set; the `.npy` kernels are the true PSFs).
**New photos must go through the same standardisation** (linearise, sky-gain) before inference; the gain is in manifest.csv.

## 2. Classical hybrid

Run with the provided tuned parameters (reproduces the report):
```
python -m classical.run_hybrid blurred.png out.png --length 15 --angle 30 --params ../ckpt/motion_blur/tuned_params.json
```
Re-tune (optional; results will differ from the report):
```
python -m classical.tune --trials 150 --samples 12 --psf-jitter 1.0 --out tuned_params_new.json
python -m classical.run_hybrid blurred.png out.png --length 15 --angle 30 --params tuned_params_new.json
```

## 3. NAFNet
```
python -m ml.train --data synthetic --preset small --iters 60000 --amp --out ../ckpt/motion_blur      # no data needed
python -m ml.train --data prepared --prepared-dir ../data/motion_blur/prepared --preset small --iters 80000 --amp --out ../ckpt/motion_blur
python -m ml.train --data sharp_folder --train-dir ../data/motion_blur/prepared/sharp/train --preset base --iters 100000 --amp    # sharp images only
python -m ml.train --data paired --train-blur ../data/motion_blur/prepared/pairs/train/blur --train-sharp ../data/motion_blur/prepared/pairs/train/sharp --val-blur ../data/motion_blur/prepared/pairs/val/blur --val-sharp ../data/motion_blur/prepared/pairs/val/sharp
python -m ml.predict --ckpt ../ckpt/motion_blur/best.pt --input blurred.png --output ../results/motion_blur/
```
Tip: train on synthetic first, then fine-tune on your real/sharp data (`--resume` with lower `--lr 2e-4`).

## 4. Compare
```
python -m scripts.compare --params ../ckpt/motion_blur/tuned_params.json --ckpt ../ckpt/motion_blur/best.pt --n 50 --save-samples ../results/motion_blur/cmp/
```

## 5. Deblur NEW, unprepared photos / videos
```
python -m infer.selftest [--ckpt ../ckpt/motion_blur/best.pt]       # fabricated blurred photo+video with known truth
python -m infer.deblur --input ../data/motion_blur/test_images --output ../results/motion_blur --method ml --ckpt ../ckpt/motion_blur/best.pt
python -m infer.deblur --input folder_or_clip.mp4 --output ../results/motion_blur --method both --ckpt ../ckpt/motion_blur/best.pt --params ../ckpt/motion_blur/tuned_params.json
```
`../data/motion_blur/test_images` holds the real-world images used for the visual tests and the final presentation.

Same standardisation as training (linear light, sky gain, star-size rescale) is applied automatically and undone afterwards.
Per image you get `<name>_ml.png` / `<name>_classical.png` (16-bit, same encoding/brightness as the input),
`<name>_compare.jpg` (stretched input | outputs) and `report.csv` (label, estimated blur, gain, scale).
Classical needs a PSF: it is estimated from the star streaks, or forced with `--length/--angle` (original pixels).
Videos: frame-by-frame, `--every N`, `--max-frames`, `--side-by-side`; audio is not kept.
