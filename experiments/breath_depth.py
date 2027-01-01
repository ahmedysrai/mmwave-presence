"""Breath depth at the strongest moving range bin, against the simulated depth.

Same person and pet scenes, seeds and wall as breathing_rate.py: the
range bin beyond 0.5 m with the most motion energy after static removal
is taken as the chest, and vitals.breath_depth_m reads the depth from
its phase with the auto low-pass three ways: from the std of the phase,
from a sine fitted at the breathing rate the same window reads
(line_hz, rate from breathing_rate_hz with the auto cut), and with
vitals.picked_depth_m, which takes the fit below 3.5 mm and the std
above. Only the
windows CFAR over range flags are counted, since those are the ones a
depth would be reported for.

Printed per scene and noise level: the windows, how many have a slip
(vitals.phase_slips), and for each depth the median of read / drawn and
the share within 1 mm, over all flagged windows and over the ones with a
slip. --overlap draws the breaths from energy_threshold.BREATH_OVERLAP.
Each frame is the mean of --chirps chirps, 16 by default as in
classifier.py.

    python experiments/breath_depth.py
    python experiments/breath_depth.py --trials 300 --seed-offset 777
    python experiments/breath_depth.py --overlap
    python experiments/breath_depth.py --chirps 1
"""

import argparse

import numpy as np
from energy_threshold import (
    BREATH_OVERLAP,
    BREATH_SPLIT,
    DEFAULT_CHIRPS,
    FAN_RCS_M2,
    TEST_SEED,
    WALL_M,
    WALL_RCS_M2,
    scene_targets,
)

from mmpresence.cfar import motion_cfar
from mmpresence.rangeproc import (
    average_chirps,
    range_axis_m,
    range_fft,
    remove_static,
)
from mmpresence.sim import ChirpConfig, chirp_times_s, if_frames, two_way_amplitude
from mmpresence.vitals import (
    breath_depth_m,
    breathing_rate_hz,
    phase_slips,
    picked_depth_m,
)

R_MIN_M = 0.5
N_FRAMES = 400


def trial(cfg, kind, noise_levels, rng, breath, window_pfa=0.01):
    """One row per noise level, all of the same scene and noise draw: (drawn
    depth m, CFAR fired, slips, depth m from the std, from the fitted sine,
    picked by size)."""
    # scene_targets draws range, rate and depth first for a person or pet
    peek = np.random.default_rng()
    peek.bit_generator.state = rng.bit_generator.state
    (f_lo, f_hi), (d_lo, d_hi) = breath[kind]
    peek.uniform(1.5, 5.0), peek.uniform(f_lo, f_hi)
    depth_m = peek.uniform(d_lo, d_hi)

    t = chirp_times_s(cfg, N_FRAMES)
    r, a = scene_targets(cfg, kind, t, rng, FAN_RCS_M2, breath=breath)
    ranges = np.vstack([np.full((1, len(t)), WALL_M), r])
    amps = np.vstack([np.full((1, len(t)), two_way_amplitude(WALL_M, WALL_RCS_M2)), a])
    far = range_axis_m(cfg) >= R_MIN_M
    rows = []
    for x in if_frames(cfg, ranges, amps, noise_levels, rng):
        X = range_fft(average_chirps(x, cfg.chirps_per_frame))
        p = np.mean(np.abs(remove_static(X)) ** 2, axis=0)[far]
        b = np.flatnonzero(far)[0] + np.argmax(p)
        rate_hz = breathing_rate_hz(X, b, cfg.frame_period_s, lowpass_hz="auto")
        rows.append(
            (
                depth_m,
                motion_cfar(p, N_FRAMES, window_pfa).any(),
                phase_slips(X, b, cfg.frame_period_s),
                breath_depth_m(X, b, cfg),
                breath_depth_m(X, b, cfg, line_hz=rate_hz),
                picked_depth_m(X, b, cfg, rate_hz),
            )
        )
    return rows


def summary(rows):
    if len(rows) == 0:
        return f"{0:4d}" + "      -" * 6
    true, _, _, std, line, picked = rows.T
    cells = []
    for est in (std, line, picked):
        cells += [np.median(est / true), np.mean(np.abs(est - true) <= 1e-3)]
    return f"{len(rows):4d}" + "".join(f"  {c:5.2f}" for c in cells)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--noise", type=float, nargs="+", default=[0.1, 0.3, 1.0])
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument(
        "--overlap", action="store_true", help="person and pet ranges overlap"
    )
    ap.add_argument(
        "--chirps",
        type=int,
        default=DEFAULT_CHIRPS,
        help="chirps averaged per frame (default 16)",
    )
    args = ap.parse_args()
    if args.chirps < 1:
        ap.error("--chirps needs at least 1")
    cfg = ChirpConfig(chirps_per_frame=args.chirps)
    breath = BREATH_OVERLAP if args.overlap else BREATH_SPLIT
    print("CFAR windows; read / drawn depth (median) and share within 1 mm")
    print("                            std          fitted sine   picked")
    print("scene   noise  windows   n  ratio  <=1mm  ratio  <=1mm  ratio  <=1mm")
    for kind in ("person", "pet"):
        rng = np.random.default_rng(TEST_SEED[kind] + args.seed_offset)
        windows = np.array(
            [trial(cfg, kind, args.noise, rng, breath) for _ in range(args.trials)]
        )
        for j, noise_std in enumerate(args.noise):
            rows = windows[:, j]
            rows = rows[rows[:, 1] > 0]
            for name, sel in [("all", slice(None)), ("slips", rows[:, 2] > 0)]:
                print(f"{kind:6s}  {noise_std:5.1f}  {name:7s}" + summary(rows[sel]))


if __name__ == "__main__":
    main()
