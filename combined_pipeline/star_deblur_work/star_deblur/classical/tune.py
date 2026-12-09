"""
Tune HybridParams on synthetic star fields (Optuna TPE; falls back to random search).

    python -m classical.tune --trials 150 --samples 12 --psf-jitter 1.0 --out tuned_params.json

--psf-jitter perturbs the PSF given to the solver (length +/- px, angle +/- 2*px deg) so the tuned
parameters stay robust when your estimated PSF is imperfect (it always is in practice).
"""
import argparse, json, time
import numpy as np
from common.synthetic import make_pair
from common.psf import motion_psf
from common.metrics import evaluate
from classical.hybrid_tv_rl import HybridParams, hybrid_tv_rl


def build_set(n, size, seed0):
    return [make_pair(size, size, seed=seed0 + i) for i in range(n)]


def score_params(params, data, jitter, w_ssim=10.0, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for blur, sharp, info in data:
        L = max(info["length"] + rng.uniform(-jitter, jitter), 1.0)
        A = info["angle"] + rng.uniform(-2 * jitter, 2 * jitter)
        out = hybrid_tv_rl(blur, motion_psf(L, A), params)
        m = evaluate(sharp, out)
        vals.append(m["psnr"] + w_ssim * m["ssim"])
    return float(np.mean(vals))


def params_from(d):
    return HybridParams(**d)


def sample_random(rng):
    return dict(iters=int(rng.integers(10, 101)), lam=float(np.exp(rng.uniform(np.log(1e-4), np.log(5e-2)))),
                star_scale=float(rng.uniform(0, 1)), star_k=float(rng.uniform(2, 8)),
                mask_sigma=float(rng.uniform(0.5, 4)), tv_eps=float(np.exp(rng.uniform(np.log(1e-4), np.log(1e-2)))),
                accel=bool(rng.integers(0, 2)), post_tv=float(rng.choice([0.0, 0.0, 0.003, 0.01])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--psf-jitter", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out", default="tuned_params.json")
    a = ap.parse_args()

    data = build_set(a.samples, a.size, seed0=a.seed * 1000)
    base = score_params(HybridParams(), data, a.psf_jitter)
    print(f"default HybridParams score: {base:.3f}")

    t0 = time.time()
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(t):
            d = dict(iters=t.suggest_int("iters", 10, 100, step=5),
                     lam=t.suggest_float("lam", 1e-4, 5e-2, log=True),
                     star_scale=t.suggest_float("star_scale", 0.0, 1.0),
                     star_k=t.suggest_float("star_k", 2.0, 8.0),
                     mask_sigma=t.suggest_float("mask_sigma", 0.5, 4.0),
                     tv_eps=t.suggest_float("tv_eps", 1e-4, 1e-2, log=True),
                     accel=t.suggest_categorical("accel", [True, False]),
                     post_tv=t.suggest_categorical("post_tv", [0.0, 0.003, 0.01]))
            return score_params(params_from(d), data, a.psf_jitter)

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=a.seed))
        study.enqueue_trial(HybridParams().to_dict() | {"post_tv": 0.0})
        study.optimize(objective, n_trials=a.trials, show_progress_bar=True)
        best, best_score = study.best_params, study.best_value
    except ImportError:
        print("optuna not installed -> random search")
        rng = np.random.default_rng(a.seed)
        best, best_score = HybridParams().to_dict(), base
        for i in range(a.trials):
            d = sample_random(rng)
            s = score_params(params_from(d), data, a.psf_jitter)
            if s > best_score:
                best, best_score = d, s
                print(f"[{i}] new best {s:.3f}")

    print(f"tuned score {best_score:.3f} (default {base:.3f}) in {time.time()-t0:.0f}s")
    json.dump(best, open(a.out, "w"), indent=2)
    print("saved", a.out, best)


if __name__ == "__main__":
    main()
