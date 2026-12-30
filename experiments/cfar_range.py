"""CA-CFAR over range on the motion energy profile, against a fixed threshold.

Same scenes, seeds and wall as energy_threshold.py. The profile is the mean
|X|^2 over the window's frames after static removal, per range bin beyond
0.5 m (what rangeproc.motion_energy takes the max of). Two detectors look
at it:

- energy: the max over range against a fixed threshold, the largest of
  --trials empty windows at --train-noise and kept for every noise level;
- CFAR: cfar.motion_cfar along range, a detection if any bin fires. The
  per-bin pfa is --window-pfa over the number of bins, and n_looks is the
  number of frames less one (remove_static takes out the mean).

The fixed threshold is right only at the noise level it was set at; CFAR
sets its own from the bins around each one, so it should hold its empty
room rate at every level.

--chirps averages that many chirps per frame (rangeproc.average_chirps)
before the range FFT. Several values share one simulation of the largest,
each taking the first chirps of every frame, so its rows see the same
scenes and differ only in how much of each frame they use.

    python experiments/cfar_range.py
    python experiments/cfar_range.py --train 8 --guard 4
    python experiments/cfar_range.py --chirps 1 4 16
"""

import argparse

import numpy as np
from energy_threshold import FAN_RCS_M2, TEST_SEED, WALL_M, WALL_RCS_M2, scene_targets

from mmpresence.cfar import motion_cfar
from mmpresence.rangeproc import (
    average_chirps,
    range_axis_m,
    range_fft,
    remove_static,
)
from mmpresence.sim import ChirpConfig, chirp_times_s, if_frames, two_way_amplitude


def profile(cfg, kind, noise_std, rng, chirps=(1,), n_frames=400, r_min_m=0.5):
    """Motion energy over range, (len(chirps), n_bins), for one window.

    Row i averages the first chirps[i] of the cfg.chirps_per_frame chirps.
    """
    t = chirp_times_s(cfg, n_frames)
    r, a = scene_targets(cfg, kind, t, rng, FAN_RCS_M2)
    ranges = np.vstack([np.full((1, len(t)), WALL_M), r])
    amps = np.vstack([np.full((1, len(t)), two_way_amplitude(WALL_M, WALL_RCS_M2)), a])
    x = if_frames(cfg, ranges, amps, noise_std, rng)
    in_frame = np.arange(len(t)) % cfg.chirps_per_frame
    p = [
        np.mean(
            np.abs(remove_static(range_fft(average_chirps(x[in_frame < k], k)))) ** 2,
            axis=0,
        )
        for k in chirps
    ]
    return np.array(p)[:, range_axis_m(cfg) >= r_min_m]


def profiles(cfg, kind, noise_std, seed, n, chirps=(1,)):
    """(n, len(chirps), n_bins) for n windows."""
    rng = np.random.default_rng(seed)
    return np.array([profile(cfg, kind, noise_std, rng, chirps) for _ in range(n)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--noise", type=float, nargs="+", default=[0.3, 1.0, 3.0])
    ap.add_argument("--train-noise", type=float, default=1.0)
    ap.add_argument("--train", type=int, default=16, help="training bins per side")
    ap.add_argument("--guard", type=int, default=2, help="guard bins per side")
    ap.add_argument("--window-pfa", type=float, default=0.01)
    ap.add_argument(
        "--chirps", type=int, nargs="+", default=[1], help="chirps averaged per frame"
    )
    args = ap.parse_args()
    if min(args.chirps) < 1:
        ap.error("--chirps needs at least 1")
    cfg = ChirpConfig(chirps_per_frame=max(args.chirps))
    empty = profiles(cfg, "empty", args.train_noise, 1, args.trials, args.chirps)
    thr = empty.max(axis=(0, 2))
    for k, th in zip(args.chirps, thr, strict=True):
        print(f"energy threshold {th:.3e} from noise {args.train_noise}, chirps {k}")
    print("noise_std  chirps  detector  " + "  ".join(f"{k:>7}" for k in TEST_SEED))
    for noise_std in args.noise:
        p = {
            kind: profiles(cfg, kind, noise_std, seed, args.trials, args.chirps)
            for kind, seed in TEST_SEED.items()
        }
        for i, k in enumerate(args.chirps):
            energy = [(q[:, i].max(axis=1) > thr[i]).sum() for q in p.values()]
            cf = [
                sum(
                    motion_cfar(w, 400, args.window_pfa, args.train, args.guard).any()
                    for w in q[:, i]
                )
                for q in p.values()
            ]
            for name, over in (("energy", energy), ("CFAR", cf)):
                print(
                    f"{noise_std:9.2f}  {k:6d}  {name:8s}  "
                    + "  ".join(f"{n:3d}/{args.trials:<3d}" for n in over)
                )


if __name__ == "__main__":
    main()
