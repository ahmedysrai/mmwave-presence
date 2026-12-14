"""Breathing rate at the strongest moving range bin, against the simulated rate.

Same person and pet scenes, seeds and wall as energy_threshold.py. In each
20 s window the range bin beyond 0.5 m with the most motion energy after
static removal is taken as the chest, and vitals.breathing_rate_hz reads
the rate from its phase. Printed per noise level: how often that bin is
within one bin of the true chest range, the median absolute error, and
the share of windows within 1 breath per minute (1/60 Hz). The same is
given for the windows CFAR over range (cfar_range.py defaults) flags, which
is where a rate would be reported. The last two columns repeat the error
with the slow-time series low-passed at --lowpass Hz before the phase is
read, and the two after that with the cut set per window from the chest
bin's Doppler spread (lowpass_hz="auto"). --seed-offset runs other
windows than the default ones, which the auto cut was tuned on.
--phase-steps reads every rate from the spectrum of the frame to frame
phase step (breathing_rate_hz phase_steps=True), which a 2 pi slip in
the unwrapped phase does not drag to the bottom of the band.

    python experiments/breathing_rate.py
    python experiments/breathing_rate.py --noise 0.3 1.0 --trials 300
    python experiments/breathing_rate.py --lowpass 3
    python experiments/breathing_rate.py --noise 0.3 1.0 --trials 200 --seed-offset 777
    python experiments/breathing_rate.py --phase-steps
"""

import argparse

import numpy as np
from energy_threshold import (
    BREATH_SPLIT,
    FAN_RCS_M2,
    TEST_SEED,
    WALL_M,
    WALL_RCS_M2,
    scene_targets,
)

from mmpresence.cfar import motion_cfar
from mmpresence.fmcw import range_resolution_m
from mmpresence.rangeproc import range_axis_m, range_fft, remove_static
from mmpresence.sim import ChirpConfig, if_frames, two_way_amplitude
from mmpresence.vitals import breathing_rate_hz

R_MIN_M = 0.5
N_FRAMES = 400


def trial(cfg, kind, noise_std, rng, lowpass_hz, steps=False, window_pfa=0.01):
    """(true range m, true rate Hz, estimate Hz, chosen bin m, CFAR fired,
    estimate Hz after the low-pass, estimate Hz with the auto cut)."""
    # scene_targets draws range then rate first for a person or pet
    peek = np.random.default_rng()
    peek.bit_generator.state = rng.bit_generator.state
    lo, hi = BREATH_SPLIT[kind][0]
    r0_m, rate_hz = peek.uniform(1.5, 5.0), peek.uniform(lo, hi)

    t = np.arange(N_FRAMES) * cfg.frame_period_s
    r, a = scene_targets(cfg, kind, t, rng, FAN_RCS_M2)
    ranges = np.vstack([np.full((1, N_FRAMES), WALL_M), r])
    amps = np.vstack(
        [np.full((1, N_FRAMES), two_way_amplitude(WALL_M, WALL_RCS_M2)), a]
    )
    X = range_fft(if_frames(cfg, ranges, amps, noise_std, rng))
    far = range_axis_m(cfg) >= R_MIN_M
    p = np.mean(np.abs(remove_static(X)) ** 2, axis=0)[far]
    k = np.argmax(p)
    first = np.flatnonzero(far)[0]
    b, dt = first + k, cfg.frame_period_s
    est_hz = breathing_rate_hz(X, b, dt, phase_steps=steps)
    lp_hz = breathing_rate_hz(X, b, dt, lowpass_hz=lowpass_hz, phase_steps=steps)
    auto_hz = breathing_rate_hz(X, b, dt, lowpass_hz="auto", phase_steps=steps)
    fired = motion_cfar(p, N_FRAMES, window_pfa).any()
    return r0_m, rate_hz, est_hz, range_axis_m(cfg)[first + k], fired, lp_hz, auto_hz


def summary(rows, bin_m):
    if len(rows) == 0:
        return "   none"
    r0, rate, est, r_bin, _, lp, auto = rows.T
    err_bpm = 60 * np.abs(est - rate)
    lp_bpm = 60 * np.abs(lp - rate)
    auto_bpm = 60 * np.abs(auto - rate)
    on_chest = np.abs(r_bin - r0) <= 1.5 * bin_m
    return (
        f"{len(rows):4d}  {on_chest.mean():6.2f}  {np.median(err_bpm):7.2f}"
        f"  {(err_bpm <= 1).mean():6.2f}  {np.median(lp_bpm):7.2f}"
        f"  {(lp_bpm <= 1).mean():6.2f}  {np.median(auto_bpm):7.2f}"
        f"  {(auto_bpm <= 1).mean():6.2f}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--noise", type=float, nargs="+", default=[0.1, 0.3, 1.0, 3.0])
    ap.add_argument("--lowpass", type=float, default=4.0, help="Hz")
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument(
        "--phase-steps", action="store_true", help="rate from the phase steps"
    )
    args = ap.parse_args()
    cfg = ChirpConfig()
    bin_m = range_resolution_m(cfg.bandwidth_hz)
    print(
        "scene   noise  windows     n  chest  med bpm  <=1bpm"
        f"  low-passed at {args.lowpass:g} Hz   auto cut"
    )
    for kind in ("person", "pet"):
        for noise_std in args.noise:
            rng = np.random.default_rng(TEST_SEED[kind] + args.seed_offset)
            rows = np.array(
                [
                    trial(cfg, kind, noise_std, rng, args.lowpass, args.phase_steps)
                    for _ in range(args.trials)
                ]
            )
            for name, sel in [("all", slice(None)), ("CFAR", rows[:, 4] > 0)]:
                print(
                    f"{kind:6s}  {noise_std:5.1f}  {name:7s}  "
                    + summary(rows[sel], bin_m)
                )


if __name__ == "__main__":
    main()
