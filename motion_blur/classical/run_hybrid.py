"""python -m classical.run_hybrid in.png out.png --length 15 --angle 30 --params tuned_params.json"""
import argparse, json
from common.io_utils import load_image, save_image
from common.psf import motion_psf
from classical.hybrid_tv_rl import HybridParams, hybrid_tv_rl

ap = argparse.ArgumentParser()
ap.add_argument("inp"); ap.add_argument("out")
ap.add_argument("--length", type=float, required=True)
ap.add_argument("--angle", type=float, required=True)
ap.add_argument("--params", default=None)
a = ap.parse_args()
p = HybridParams(**json.load(open(a.params))) if a.params else HybridParams()
save_image(a.out, hybrid_tv_rl(load_image(a.inp), motion_psf(a.length, a.angle), p))
