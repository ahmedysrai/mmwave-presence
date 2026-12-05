"""Person or pet from one feature of the chest bin, one threshold each.

Same person and pet scenes, seeds and wall as breathing_rate.py. In each
20 s window the strongest moving range bin beyond 0.5 m is taken as the
chest and three numbers are read from it: the Doppler spread
(vitals.doppler_spread_hz), the breathing rate and the breath depth, both
with the auto low-pass cut. Only windows that CFAR over range flags are
kept, since a window nobody detected needs no label.

For each feature one threshold is picked on the default windows, pooled
over the noise levels, as the one with the best balanced accuracy (mean of
the person and pet hit rates). It is then counted on other windows
(--seed-offset, 777 by default), per noise level.

The simulated person breathes at 0.2 to 0.33 Hz and the pet at 0.33 to
0.67 Hz (energy_threshold.py), so in this scene the rate alone splits them
at 0.33 Hz by construction. A slow-breathing cat or a panting person would
not follow that; the rate column is there to show what the scene gives
away, not as a feature to rely on. The depth has the same problem in a
milder form: the person breathes 4 to 10 mm and the pet 1 to 3 mm, so
there is a clean gap at 3 to 4 mm that a real room may not have.
--overlap uses energy_threshold.BREATH_OVERLAP instead, where both
overlap, so neither feature is handed the answer.

    python experiments/person_vs_pet.py              # about 40 s
    python experiments/person_vs_pet.py --overlap
    python experiments/person_vs_pet.py --noise 0.3 --trials 300
"""

import argparse

import numpy as np
from energy_threshold import (
    BREATH_OVERLAP,
    BREATH_SPLIT,
    FAN_RCS_M2,
    TEST_SEED,
    WALL_M,
    WALL_RCS_M2,
    scene_targets,
)

from mmpresence.cfar import motion_cfar
from mmpresence.rangeproc import range_axis_m, range_fft, remove_static
from mmpresence.sim import ChirpConfig, if_frames, two_way_amplitude
from mmpresence.vitals import breath_depth_m, breathing_rate_hz, doppler_spread_hz

R_MIN_M = 0.5
N_FRAMES = 400
# name, scale for printing, unit, True when a person sits above the threshold
FEATURES = [
    ("spread", 1.0, "Hz", True),
    ("depth", 1e3, "mm", True),
    ("rate", 60.0, "bpm", False),
]


def window_features(cfg, kind, noise_std, rng, breath, window_pfa=0.01):
    """(CFAR fired, spread Hz, depth m, rate Hz) for one window."""
    t = np.arange(N_FRAMES) * cfg.frame_period_s
    r, a = scene_targets(cfg, kind, t, rng, FAN_RCS_M2, breath=breath)
    ranges = np.vstack([np.full((1, N_FRAMES), WALL_M), r])
    amps = np.vstack(
        [np.full((1, N_FRAMES), two_way_amplitude(WALL_M, WALL_RCS_M2)), a]
    )
    X = range_fft(if_frames(cfg, ranges, amps, noise_std, rng))
    far = range_axis_m(cfg) >= R_MIN_M
    p = np.mean(np.abs(remove_static(X)) ** 2, axis=0)[far]
    b = np.flatnonzero(far)[0] + np.argmax(p)
    fired = motion_cfar(p, N_FRAMES, window_pfa).any()
    return (
        fired,
        doppler_spread_hz(X, b, cfg.frame_period_s),
        breath_depth_m(X, b, cfg),
        breathing_rate_hz(X, b, cfg.frame_period_s, lowpass_hz="auto"),
    )


def run(cfg, noise_levels, trials, seed_offset, breath):
    """{(kind, noise): (n_detected, 3) features of the CFAR-flagged windows}."""
    out = {}
    for kind in ("person", "pet"):
        for noise_std in noise_levels:
            rng = np.random.default_rng(TEST_SEED[kind] + seed_offset)
            rows = np.array(
                [
                    window_features(cfg, kind, noise_std, rng, breath)
                    for _ in range(trials)
                ]
            )
            out[kind, noise_std] = rows[rows[:, 0] > 0, 1:]
    return out


def best_threshold(person, pet, person_above):
    """Threshold with the best balanced accuracy, and that accuracy."""
    if not person_above:
        person, pet = -person, -pet
    cands = np.unique(np.concatenate([person, pet]))
    cands = cands[np.isfinite(cands)]
    acc = [((person > c).mean() + (pet <= c).mean()) / 2 for c in cands]
    i = int(np.argmax(acc))
    thr = cands[i] if person_above else -cands[i]
    return thr, acc[i]


def hit_rates(person, pet, thr, person_above):
    if person_above:
        return (person > thr).mean(), (pet <= thr).mean()
    return (person < thr).mean(), (pet >= thr).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--noise", type=float, nargs="+", default=[0.1, 0.3, 1.0])
    ap.add_argument("--seed-offset", type=int, default=777)
    ap.add_argument(
        "--overlap", action="store_true", help="person and pet ranges overlap"
    )
    args = ap.parse_args()
    cfg = ChirpConfig()
    breath = BREATH_OVERLAP if args.overlap else BREATH_SPLIT

    fit = run(cfg, args.noise, args.trials, 0, breath)
    held = run(cfg, args.noise, args.trials, args.seed_offset, breath)

    print("CFAR-flagged windows, medians (default seeds)")
    print("scene   noise     n  " + "  ".join(f"{n:>6s}" for n, *_ in FEATURES))
    for (kind, noise_std), f in fit.items():
        meds = [np.median(f[:, j]) * s for j, (_, s, _, _) in enumerate(FEATURES)]
        print(
            f"{kind:6s}  {noise_std:5.1f}  {len(f):4d}  "
            + "  ".join(f"{m:6.2f}" for m in meds)
        )

    print(
        f"\nthresholds picked on the default seeds, counted on offset {args.seed_offset}"
    )
    print("feature  threshold      fit   noise  person n  person ok  pet n  pet ok")
    for j, (name, scale, unit, above) in enumerate(FEATURES):
        person = np.concatenate([fit["person", n][:, j] for n in args.noise])
        pet = np.concatenate([fit["pet", n][:, j] for n in args.noise])
        thr, acc = best_threshold(person, pet, above)
        for i, noise_std in enumerate(args.noise):
            hp, hq = held["person", noise_std][:, j], held["pet", noise_std][:, j]
            ok_person, ok_pet = hit_rates(hp, hq, thr, above)
            head = (
                f"{name:7s}  {thr * scale:5.2f} {unit:3s}  {acc:6.2f}"
                if i == 0
                else " " * 26
            )
            print(
                f"{head}  {noise_std:5.1f}  {len(hp):8d}  {ok_person:9.2f}"
                f"  {len(hq):5d}  {ok_pet:6.2f}"
            )


if __name__ == "__main__":
    main()
