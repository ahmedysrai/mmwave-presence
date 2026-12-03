"""Empty, person, pet or fan from five features of one window.

Same scenes, seeds and wall as energy_threshold.py. Each 20 s window
gives five numbers:

- the peak to median ratio of the motion energy over range beyond
  0.5 m, in dB: the strongest bin's energy (rangeproc.motion_energy)
  over the typical bin, which is mostly noise
- the low-band score, max over range beyond 0.5 m, with --pool 8
  (doppler.low_band_score), in dB with scores under 1 set to 1. Raw, it
  runs from about 4 in an empty room to several hundred for a near
  person at low noise, and a linear model on that scale lets a few near
  people set the weight
- the Doppler spread, breath depth and breathing rate of the strongest
  moving range bin, as in person_vs_pet.py (rate and depth with the auto
  low-pass cut)

In an empty room the last three are read off whatever noise bin is
strongest; they are numbers like any other, and the classifier learns
what they look like there. The spread is inf when nothing in that bin
stands above the noise floor, which happens in most empty rooms and some
fans; it is set to the 6 Hz floor then, the widest it can otherwise be.

A softmax classifier (classify.fit_softmax) is fitted on the default
seeds with all noise levels pooled, then counted per noise level on
windows from --seed-offset (777 by default). Next to it, the baseline:
motion energy over the largest empty-room energy on the default seeds
means "present", under it "empty". The baseline gets its own threshold
at each noise level, as in energy_threshold.py, which the classifier
does not: it has to work without being told the noise level, and its
features are chosen so that they do not scale with it. The baseline cannot say pet or fan, so
every pet or fan it passes is a false alarm.

The scene gives person and pet depths and rates that do not overlap
(energy_threshold.py), so the person/pet columns say how well those
survive the noise, not how well real people and pets would separate.

    python experiments/classifier.py              # about 2 min
    python experiments/classifier.py --noise 0.3 --trials 200
"""

import argparse

import numpy as np
from energy_threshold import FAN_RCS_M2, TEST_SEED, WALL_M, WALL_RCS_M2, scene_targets

from mmpresence.classify import confusion_matrix, fit_softmax
from mmpresence.doppler import doppler_axis_hz, doppler_fft, low_band_score
from mmpresence.rangeproc import motion_energy, range_axis_m, range_fft, remove_static
from mmpresence.sim import ChirpConfig, if_frames, two_way_amplitude
from mmpresence.vitals import breath_depth_m, breathing_rate_hz, doppler_spread_hz

SCENES = ["empty", "person", "pet", "fan"]
FEATURES = ["peak dB", "score dB", "spread", "depth", "rate"]
R_MIN_M = 0.5
N_FRAMES = 400
POOL_BINS = 8
SPREAD_FLOOR_HZ = 6.0  # doppler_spread_hz default floor_hz


def window_features(cfg, kind, noise_std, rng):
    t = np.arange(N_FRAMES) * cfg.frame_period_s
    r, a = scene_targets(cfg, kind, t, rng, FAN_RCS_M2)
    ranges = np.vstack([np.full((1, N_FRAMES), WALL_M), r])
    amps = np.vstack(
        [np.full((1, N_FRAMES), two_way_amplitude(WALL_M, WALL_RCS_M2)), a]
    )
    X = range_fft(if_frames(cfg, ranges, amps, noise_std, rng))
    moving = remove_static(X)
    far = range_axis_m(cfg) >= R_MIN_M
    p = np.mean(np.abs(moving) ** 2, axis=0)[far]
    b = np.flatnonzero(far)[0] + np.argmax(p)
    f_hz = doppler_axis_hz(N_FRAMES, cfg.frame_period_s)
    score = low_band_score(np.abs(doppler_fft(moving)) ** 2, f_hz, 4.0, POOL_BINS)
    energy = motion_energy(X, cfg, R_MIN_M)
    return energy, [
        10 * np.log10(p.max() / np.median(p)),
        10 * np.log10(max(score[far].max(), 1.0)),
        # inf when nothing stands above the floor (noise only): call that
        # the full band below the 6 Hz floor
        min(doppler_spread_hz(X, b, cfg.frame_period_s), SPREAD_FLOOR_HZ),
        breath_depth_m(X, b, cfg) * 1e3,
        breathing_rate_hz(X, b, cfg.frame_period_s, lowpass_hz="auto") * 60,
    ]


def dataset(cfg, noise_levels, trials, seed_offset):
    """Features (n, 5), motion energy, scene label and noise of every window."""
    x, energy, y, noise = [], [], [], []
    for label, kind in enumerate(SCENES):
        for noise_std in noise_levels:
            rng = np.random.default_rng(TEST_SEED[kind] + seed_offset)
            for _ in range(trials):
                e, f = window_features(cfg, kind, noise_std, rng)
                x.append(f)
                energy.append(e)
            y += [label] * trials
            noise += [noise_std] * trials
    return np.array(x), np.array(energy), np.array(y), np.array(noise)


def print_matrix(m, cols):
    print("          " + "".join(f"{c:>8s}" for c in cols))
    for name, row in zip(SCENES, m):
        print(f"  {name:8s}" + "".join(f"{v:8d}" for v in row))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--noise", type=float, nargs="+", default=[0.1, 0.3, 1.0])
    ap.add_argument("--seed-offset", type=int, default=777)
    ap.add_argument("--l2", type=float, default=1e-2)
    args = ap.parse_args()
    cfg = ChirpConfig()

    x_fit, e_fit, y_fit, n_fit = dataset(cfg, args.noise, args.trials, 0)
    x_new, e_new, y_new, n_new = dataset(cfg, args.noise, args.trials, args.seed_offset)
    model = fit_softmax(x_fit, y_fit, len(SCENES), args.l2)
    pred = model.predict(x_new)

    print(f"weights on standardised features (l2 {args.l2})")
    print("            " + "".join(f"{s:>8s}" for s in SCENES))
    for name, w in zip(FEATURES + ["bias"], model.weights):
        print(f"  {name:10s}" + "".join(f"{v:8.2f}" for v in w))
    print(f"fit-set accuracy {np.mean(model.predict(x_fit) == y_fit):.2f}")

    for noise_std in args.noise:
        sel = n_new == noise_std
        thr = e_fit[(y_fit == 0) & (n_fit == noise_std)].max()
        base = (e_new[sel] > thr).astype(int)
        print(f"\nnoise {noise_std}, seed offset {args.seed_offset}, rows true")
        print("classifier")
        print_matrix(confusion_matrix(y_new[sel], pred[sel], 4), SCENES)
        print("energy threshold")
        m = confusion_matrix(y_new[sel], base, 4)[:, :2]
        print_matrix(m, ["empty", "present"])


if __name__ == "__main__":
    main()
