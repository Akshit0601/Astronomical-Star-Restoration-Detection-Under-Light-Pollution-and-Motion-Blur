# Section 2: Star-Image Motion Deblurring (Tuned TV–RL Hybrid + NAFNet)

```
common/      psf.py (motion kernels, FFT conv) | synthetic.py (star fields + degradation) | metrics.py | io_utils.py
classical/   hybrid_tv_rl.py (improved hybrid) | tune.py (Optuna / random search) | run_hybrid.py (CLI)
ml/          nafnet.py | dataset.py | losses.py | train.py | predict.py (tiled inference)
data_prep/   build_dataset.py (main) | readers | standardize | quality | video_pairs | synth | inspect_dataset | selftest
infer/       deblur.py (main CLI) | prepare | psf_estimate | engines | pipeline | video | selftest
scripts/     make_pairs.py (preprocessing) | compare.py (benchmark everything)
```
Run commands below from inside `motion_blur/` (`cd motion_blur`) after installing dependencies from the repository root (`pip install -r ../requirements.txt`) or `pip install -r requirements.txt`.

> **Data & Checkpoints:** Download `data/` and `ckpt/` from **[Google Drive](https://drive.google.com/drive/folders/1tPpghPaoqUmJWikRhYZnxdwUpjjEi05g?usp=sharing)** and place them at the repository root (`../data/motion_blur/` and `../ckpt/motion_blur/`).

## 1. Classical hybrid
```
python -m classical.tune --trials 150 --samples 12 --psf-jitter 1.0 --out tuned_params.json
python -m classical.run_hybrid blurred.png out.png --length 15 --angle 30 --params tuned_params.json
```
## 2. NAFNet
```
python -m ml.train --data synthetic --preset small --iters 60000 --amp --out ../ckpt/motion_blur      # no data needed
python -m ml.train --data sharp_folder --train-dir ../data/motion_blur/sharp --preset base --iters 100000 --amp    # your sharp images
python -m ml.train --data paired --train-blur ... --train-sharp ... --val-blur ... --val-sharp ...
python -m ml.predict --ckpt ../ckpt/motion_blur/best.pt --input blurred.png --output ../results/motion_blur/
```
Tip: train on synthetic first, then fine-tune on your real/sharp data (`--resume` with lower `--lr 2e-4`).

## 3. Compare
`python -m scripts.compare --params tuned_params.json --ckpt ../ckpt/motion_blur/best.pt --n 50 --save-samples ../results/motion_blur/cmp/`

## 0. Build the standardised dataset from your photos + videos
```
python -m data_prep.selftest                                   # sanity check on fabricated sources (no data needed)
python -m data_prep.build_dataset --src /path/to/nightsky --dst prepared --workers 4
python -m data_prep.inspect_dataset --root prepared            # contact sheets in prepared/_preview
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
Train on it: `python -m ml.train --data prepared --prepared-dir prepared --preset small --iters 80000 --amp`
(on-the-fly blur of `sharp/` + fixed pairs + 25% synthetic star fields). Tune the classical hybrid on it by pointing
`classical.tune` at pairs + `psf/*.npy` (it currently draws its own synthetic set; the `.npy` kernels are the true PSFs).
**New photos must go through the same standardisation** (linearise, sky-gain) before inference; the gain is in manifest.csv.

## 4. Deblur NEW, unprepared photos / videos
```
python -m infer.selftest [--ckpt ../ckpt/motion_blur/best.pt]       # fabricated blurred photo+video with known truth
python -m infer.deblur --input ../data/motion_blur/test_images --output ../results/motion_blur --method ml --ckpt ../ckpt/motion_blur/best.pt
python -m infer.deblur --input folder_or_clip.mp4 --output ../results/motion_blur --method both --ckpt ... --params tuned_params.json
```
Same standardisation as training (linear light, sky gain, star-size rescale) is applied automatically and undone afterwards.
Per image you get `<name>_ml.png` / `<name>_classical.png` (16-bit, same encoding/brightness as the input),
`<name>_compare.jpg` (stretched input | outputs) and `report.csv` (label, estimated blur, gain, scale).
Classical needs a PSF: it is estimated from the star streaks, or forced with `--length/--angle` (original pixels).
Videos: frame-by-frame, `--every N`, `--max-frames`, `--side-by-side`; audio is not kept.
