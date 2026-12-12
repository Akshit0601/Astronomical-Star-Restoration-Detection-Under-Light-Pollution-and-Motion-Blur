from dataclasses import dataclass


@dataclass
class PrepConfig:
    # ---- standardisation -------------------------------------------------------------------
    patch: int = 256
    stride: int = 256
    linearize: bool = True          # undo sRGB gamma so blur/noise physics (sum of light) is valid
    tif16_linear: bool = True       # treat 16-bit TIFF as already linear (set False if from Photoshop etc.)
    sky_level: float = 0.03         # every image is gain-scaled so its sky background sits here
    gain_clamp: tuple = (0.25, 30.0)
    remove_hot_pixels: bool = True
    target_fwhm: float = 3.0        # px: stars bigger than max_fwhm are downscaled toward this
    max_fwhm: float = 4.5           #     (our synthetic training stars have FWHM 1.8-3.5 px)
    max_side: int = 3000            # hard cap on long side for photos
    video_max_side: int = 1920
    # ---- patch quality / sharp-vs-blurred labelling ---------------------------------------
    star_k: float = 5.0
    min_stars: int = 8
    max_star_area: int = 600
    min_peak_snr: float = 7.0 
    min_label_stars: int = 15
    sharp_elong_max: float = 1.35   # median star elongation (major/minor axis) of a sharp image
    blur_elong_min: float = 1.8     # ... of a motion-blurred image
    max_big_frac: float = 0.05      # reject patches with moon / buildings / clouds
    max_sat_frac: float = 0.02
    label_sample: int = 32          # patches analysed to decide an image's label
    max_patches_per_image: int = 24
    # ---- synthetic pairs ------------------------------------------------------------------
    synth_per_patch: int = 1
    lmin: float = 5.0
    lmax: float = 31.0
    curved_frac: float = 0.3        # fraction of hand-shake-like curved kernels
    noise_mode: str = "match"       # 'match' (use measured noise of the source) | 'random'
    # ---- video frame-superposition --------------------------------------------------------
    bin_size: int = 15
    max_bins: int = 30
    patches_per_bin: int = 6
    min_response: float = 0.05      # phase-correlation confidence
    min_ncc: float = 0.4            # post-alignment sanity check
    static_px: float = 1.0          # total path < this  => camera static (stack only)
    min_blur_px: float = 4.0        # total path >= this => usable real blur
    max_step_px: float = 2.5        # per-frame step above this => gapped "dotted" streaks -> no pair
    # ---- split ----------------------------------------------------------------------------
    val_frac: float = 0.1
    test_frac: float = 0.1
    seed: int = 0
