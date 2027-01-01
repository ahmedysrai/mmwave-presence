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
The "counted" columns are vitals.counted_rate_hz, breaths counted in the
phase instead of a spectral peak, with the auto cut.
--irregular gives every breath its own period and depth
(energy_threshold.BREATH_CV) and compares with the rate the window really
had, breaths over time. The last columns are there for that: the same
error for a rate read off the true chest range, without radar or noise,
by the same spectral peak and by counting, which is the best each can do.
Each frame is the mean of --chirps chirps, 16 by default as in
classifier.py.

    python experiments/breathing_rate.py
    python experiments/breathing_rate.py --noise 0.3 1.0 --trials 300
    python experiments/breathing_rate.py --lowpass 3
    python experiments/breathing_rate.py --noise 0.3 1.0 --trials 200 --seed-offset 777
    python experiments/breathing_rate.py --phase-steps
    python experiments/breathing_rate.py --irregular --trials 300
    python experiments/breathing_rate.py --chirps 1
"""

import argparse

import numpy as np
from energy_threshold import (
    BREATH_CV,
    BREATH_SPLIT,
    DEFAULT_CHIRPS,
    FAN_RCS_M2,
    TEST_SEED,
    WALL_M,
    WALL_RCS_M2,
    scene_targets,
)

from mmpresence.cfar import motion_cfar
from mmpresence.fmcw import range_resolution_m
from mmpresence.rangeproc import (
    average_chirps,
    range_axis_m,
    range_fft,
    remove_static,
)
from mmpresence.sim import (
    ChirpConfig,
    chirp_times_s,
    if_frames,
    irregular_breathing,
    two_way_amplitude,
)
from mmpresence.vitals import breathing_rate_hz, counted_rate_hz

R_MIN_M = 0.5
N_FRAMES = 400


def trial(
    cfg,
    kind,
    noise_levels,
    rng,
    lowpass_hz,
    steps=False,
    window_pfa=0.01,
    breath_seed=None,
):
    """One row per noise level, all of the same scene and noise draw: (true
    range m, true rate Hz, estimate Hz, chosen bin m, CFAR fired, estimate
    Hz after the low-pass, estimate Hz with the auto cut, counted Hz, peak
    and counted Hz from the true chest range). breath_seed makes the
    breaths irregular."""
    # scene_targets draws range then rate first for a person or pet
    peek = np.random.default_rng()
    peek.bit_generator.state = rng.bit_generator.state
    rates_hz, depths_m = BREATH_SPLIT[kind]
    r0_m, rate_hz = peek.uniform(1.5, 5.0), peek.uniform(*rates_hz)

    t = chirp_times_s(cfg, N_FRAMES)
    breath_rng = None
    if breath_seed is not None:
        depth_m, phase_rad = peek.uniform(*depths_m), peek.uniform(0, 2 * np.pi)
        _, rate_hz = irregular_breathing(
            t,
            r0_m,
            rate_hz,
            depth_m,
            *BREATH_CV,
            phase_rad,
            np.random.default_rng(breath_seed),
        )
        breath_rng = np.random.default_rng(breath_seed)
    r, a = scene_targets(cfg, kind, t, rng, FAN_RCS_M2, breath_rng=breath_rng)
    ranges = np.vstack([np.full((1, len(t)), WALL_M), r])
    amps = np.vstack([np.full((1, len(t)), two_way_amplitude(WALL_M, WALL_RCS_M2)), a])
    dt = cfg.frame_period_s
    # 100 rad/m: a phase that follows the chest and never comes near a wrap
    chest_m = r[0, :: cfg.chirps_per_frame]
    chest = np.exp(100j * (chest_m - chest_m.mean()))[:, None]
    chest_hz = breathing_rate_hz(chest, 0, dt, phase_steps=steps)
    chest_count_hz = counted_rate_hz(chest, 0, dt, lowpass_hz=None)
    far = range_axis_m(cfg) >= R_MIN_M
    rows = []
    for x in if_frames(cfg, ranges, amps, noise_levels, rng):
        X = range_fft(average_chirps(x, cfg.chirps_per_frame))
        p = np.mean(np.abs(remove_static(X)) ** 2, axis=0)[far]
        b = np.flatnonzero(far)[0] + np.argmax(p)
        rows.append(
            (
                r0_m,
                rate_hz,
                breathing_rate_hz(X, b, dt, phase_steps=steps),
                range_axis_m(cfg)[b],
                motion_cfar(p, N_FRAMES, window_pfa).any(),
                breathing_rate_hz(X, b, dt, lowpass_hz=lowpass_hz, phase_steps=steps),
                breathing_rate_hz(X, b, dt, lowpass_hz="auto", phase_steps=steps),
                counted_rate_hz(X, b, dt),
                chest_hz,
                chest_count_hz,
            )
        )
    return rows


def summary(rows, bin_m, irregular):
    if len(rows) == 0:
        return "   none"
    r0, rate, est, r_bin, _, lp, auto, count, chest, chest_count = rows.T
    line = f"{len(rows):4d}  {(np.abs(r_bin - r0) <= 1.5 * bin_m).mean():6.2f}"
    ests = [est, lp, auto, count] + [chest, chest_count] * irregular
    for e in ests:
        # no rate (nan from the count) is a miss
        err_bpm = np.nan_to_num(60 * np.abs(e - rate), nan=np.inf)
        line += f"  {np.median(err_bpm):7.2f}  {(err_bpm <= 1).mean():6.2f}"
    return line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--noise", type=float, nargs="+", default=[0.1, 0.3, 1.0, 3.0])
    ap.add_argument("--lowpass", type=float, default=4.0, help="Hz")
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument(
        "--phase-steps", action="store_true", help="rate from the phase steps"
    )
    ap.add_argument(
        "--irregular", action="store_true", help="period and depth vary per breath"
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
    bin_m = range_resolution_m(cfg.bandwidth_hz)
    print(
        "scene   noise  windows     n  chest  med bpm  <=1bpm"
        f"  low-passed at {args.lowpass:g} Hz   auto cut         counted"
        + "          true chest       chest counted"
        * args.irregular
    )
    for kind in ("person", "pet"):
        seed = TEST_SEED[kind] + args.seed_offset
        rng = np.random.default_rng(seed)
        windows = np.array(
            [
                trial(
                    cfg,
                    kind,
                    args.noise,
                    rng,
                    args.lowpass,
                    args.phase_steps,
                    breath_seed=[seed, i] if args.irregular else None,
                )
                for i in range(args.trials)
            ]
        )
        for j, noise_std in enumerate(args.noise):
            rows = windows[:, j]
            for name, sel in [("all", slice(None)), ("CFAR", rows[:, 4] > 0)]:
                print(
                    f"{kind:6s}  {noise_std:5.1f}  {name:7s}  "
                    + summary(rows[sel], bin_m, args.irregular)
                )


if __name__ == "__main__":
    main()
