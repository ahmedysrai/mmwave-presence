"""Empty, person, pet or fan from six or seven features of one window.

Same scenes, seeds and wall as energy_threshold.py, but every frame is
the mean of a burst of 16 chirps instead of one chirp (NOTES 12-31);
--chirps 1 is the old single chirp. Each 20 s window gives six numbers:

- the peak to median ratio of the motion energy over range beyond
  0.5 m, in dB: the strongest bin's energy (rangeproc.motion_energy)
  over the typical bin, which is mostly noise
- the low-band score, max over range beyond 0.5 m, with --pool 8
  (doppler.low_band_score), in dB with scores under 1 set to 1. Raw, it
  runs from about 4 in an empty room to several hundred for a near
  person at low noise, and a linear model on that scale lets a few near
  people set the weight
- the Doppler spread, breath depth and breathing rate of the strongest
  moving range bin (depth and rate with the auto low-pass cut). The rate
  is read from the spectrum of the frame to frame phase step
  (breathing_rate_hz phase_steps=True), which a phase slip hardly moves
- the number of phase slips in that bin (vitals.phase_slips, as
  log(1 + n)). A weak return slips more

With --rcs, a seventh: moving_rcs of the strongest bin in dB (floored at
-40 dB), its power above the median scaled back by R^4 and the wall
loss. The scene gives every person the same RCS (0.5 m^2) and every pet
another (0.05 m^2), so this feature is handed the answer the way depth
and rate were on the split scene; the number to read from it is how
well the estimate survives range and noise. --rcs-overlap draws each
person's and pet's RCS per window from energy_threshold.RCS_OVERLAP
instead, where the two meet, for both the fit and the counted windows.
--by-rcs adds, per noise level, the counted person and pet windows split
into 5 dB bins of the RCS the scene drew, and where each went.
--person-rcs-db sets the one person RCS of the default scene in dBsm
(energy_threshold.py has the same flag and the measured value).
--plain-rate reads the rate from the phase itself and leaves the slip
count out, the default until NOTES 12-25. With slips that rate sits on
the band floor, which the model learns as a sign of fan (NOTES 12-14).
--line-depth reads the depth from a sine fitted at the plain rate
(breath_depth_m line_hz) instead of the std of the phase (NOTES 12-18).
--compare fits the gated classifier seven times on the same windows,
with the plain rate, plain rate and slips, phase-step rate, phase-step
rate and slips, the fitted-sine depth, both depths, and the depth picked
by size (vitals.picked_depth_m, NOTES 12-21) (COMPARE; --rcs adds the
RCS to each), and prints how
many each gets right per scene and noise, with an exact paired test
against plain (classify.paired_sign_test): the windows only one of the
two gets right decide it, not the spread of each count.
--linear swaps the Gaussian kernel for the linear softmax
(classify.fit_softmax), the default until NOTES 12-24, and prints its
weights. It works with --compare too. --compare models counts the two
the same paired way on the default features, linear first, next to the
linear softmax with a hundredth of the penalty, which shows how much of
the kernel's gain is only the penalty.
--compare rates counts the default features against the same set with
the counted rate (vitals.counted_rate_hz) in place of the phase-step
rate, with both, and with neither. The counted rate is much the better reading of
uneven breaths, so this one is meant for --irregular.
--chirps N averages N chirps at the start of each frame
(rangeproc.average_chirps) instead of 16. Several numbers fit and count
the default classifier once per number, each with its own CFAR gate. All
of them read one simulation of the largest, as in cfar_range.py, so the
windows are the same and differ only in how much of each frame is used.
That prints where the person, pet and fan windows went, and the paired
test against the first number given. The test counts windows the gate
misses as wrong, since the gates differ.

In an empty room the spread, depth, rate and slips are read off whatever
noise bin is strongest; they are numbers like any other, and the
classifier learns what they look like there. The spread is inf when nothing in that bin
stands above the noise floor, which happens in most empty rooms and some
fans; it is set to the 6 Hz floor then, the widest it can otherwise be.

CFAR over range (cfar.motion_cfar, 1 % false alarms per empty window)
decides empty or not first. A window it does not flag is empty; the
windows it flags go to a softmax on a Gaussian kernel
(classify.fit_kernel_softmax) over person, pet and fan, fitted on the
flagged person, pet and fan windows of the default seeds with all noise
levels pooled. The empty row then
has a false alarm rate set by design, which a softmax over four classes
does not give: it balances the classes and nothing else. --no-gate
fits one model over all four scenes and every window instead, as on
2026-12-03. Both are counted per noise level on windows from
--seed-offset (777 by default). Next to it, the baseline:
motion energy over the largest empty-room energy on the default seeds
means "present", under it "empty". The baseline gets its own threshold
at each noise level, as in energy_threshold.py, which the classifier
does not: it has to work without being told the noise level, and its
features are chosen so that they do not scale with it. The baseline cannot say pet or fan, so
every pet or fan it passes is a false alarm.

The default scene gives person and pet depths and rates that do not
overlap (energy_threshold.py), so the person/pet columns say how well
those survive the noise, not how well real people and pets would
separate. --overlap draws them from energy_threshold.BREATH_OVERLAP,
where they overlap, for both the fit and the counted windows.
--irregular gives every breath of a person or pet its own period and
depth (energy_threshold.BREATH_CV), in the fit and the counted windows.
--irregular counted leaves the fit windows steady, so the model meets
uneven breathing it was not fitted on. The rest of each window, noise
included, is the same as without the flag.

    python experiments/classifier.py              # about 5 min
    python experiments/classifier.py --overlap
    python experiments/classifier.py --noise 0.3 --trials 200
    python experiments/classifier.py --no-gate
    python experiments/classifier.py --overlap --rcs
    python experiments/classifier.py --overlap --rcs --rcs-overlap
    python experiments/classifier.py --overlap --rcs --rcs-overlap --by-rcs
    python experiments/classifier.py --empty 3000  # about 15 min
    python experiments/classifier.py --overlap --rcs --rcs-overlap --plain-rate
    python experiments/classifier.py --overlap --rcs --rcs-overlap --compare
    python experiments/classifier.py --overlap --rcs --rcs-overlap --line-depth
    python experiments/classifier.py --compare --trials 300  # about 15 min
    python experiments/classifier.py --overlap --rcs --rcs-overlap --linear
    python experiments/classifier.py --overlap --rcs --rcs-overlap --compare models
    python experiments/classifier.py --overlap --rcs --rcs-overlap --irregular
    python experiments/classifier.py --irregular --trials 300 --compare rates  # about 15 min
    python experiments/classifier.py --chirps 1 4 16  # about 6 min

--empty N draws N empty windows per noise level from the counted seed
and prints how many raise an alarm, with a 95 % Clopper-Pearson
interval, what the classifier names them, and how many pass the
baseline's energy threshold. The first --trials of them are the empty
rows of the matrices.

--plot writes the classifier matrices, one panel per noise level, to
figures/confusion.png, with the flags in the name (for example
figures/confusion_overlap_rcs_rcs-overlap.png). With --by-rcs it also
writes the share of people and pets named correctly per 5 dB RCS bin to
figures/by_rcs_<flags>.png.
"""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np
from energy_threshold import (
    BREATH_OVERLAP,
    BREATH_SPLIT,
    FAN_RCS_M2,
    RCS_OVERLAP,
    TEST_SEED,
    WALL_LOSS_DB,
    WALL_M,
    WALL_RCS_M2,
    scene_targets,
)

from mmpresence.cfar import motion_cfar
from mmpresence.classify import (
    confusion_matrix,
    fit_kernel_softmax,
    fit_softmax,
    paired_sign_test,
    rate_interval,
)
from mmpresence.doppler import doppler_axis_hz, doppler_fft, low_band_score
from mmpresence.rangeproc import (
    average_chirps,
    motion_energy,
    moving_rcs,
    range_axis_m,
    range_fft,
    remove_static,
)
from mmpresence.sim import ChirpConfig, chirp_times_s, if_frames, two_way_amplitude
from mmpresence.vitals import (
    breath_depth_m,
    breathing_rate_hz,
    counted_rate_hz,
    doppler_spread_hz,
    phase_slips,
    picked_depth_m,
)

SCENES = ["empty", "person", "pet", "fan"]
DEFAULT_CHIRPS = 16  # per frame, averaged; NOTES 12-30 has 1, 4 and 16
FEATURES = [
    "peak dB",
    "score dB",
    "spread",
    "depth",
    "rate",
    "rcs dB",
    "slips",
    "rate steps",
    "depth line",
    "depth picked",
    "rate counted",
]
# --compare: feature columns of each set, before --rcs adds column 5
COMPARE = {
    "plain": [0, 1, 2, 3, 4],
    "plain+slips": [0, 1, 2, 3, 4, 6],
    "steps": [0, 1, 2, 3, 7],
    "steps+slips": [0, 1, 2, 3, 7, 6],
    "line depth": [0, 1, 2, 8, 4],
    "both depths": [0, 1, 2, 3, 4, 8],
    "picked depth": [0, 1, 2, 9, 4],
}
DEFAULT_SET = "steps+slips"
# --compare rates: the default set against the counted rate
COMPARE_RATES = {
    "steps+slips": [0, 1, 2, 3, 7, 6],
    "counted+slips": [0, 1, 2, 3, 10, 6],
    "both+slips": [0, 1, 2, 3, 7, 10, 6],
    "no rate": [0, 1, 2, 3, 6],
}
KERNEL_L2 = 1e-5  # with width 2, by cross-validation on the fit seeds
R_MIN_M = 0.5
N_FRAMES = 400
POOL_BINS = 8
SPREAD_FLOOR_HZ = 6.0  # doppler_spread_hz default floor_hz
RCS_FLOOR_DB = -40.0
FIG_DIR = Path(__file__).resolve().parent.parent / "figures"


def window_chirps(
    cfg, kind, noise_levels, rng, breath, rcs_db, person_db=None, breath_rng=None
):
    """IF samples of every chirp in one window, one stack per noise level,
    and the RCS it drew in dBsm."""
    t = chirp_times_s(cfg, N_FRAMES)
    r, a = scene_targets(
        cfg,
        kind,
        t,
        rng,
        FAN_RCS_M2,
        breath=breath,
        rcs_db=rcs_db,
        person_rcs_db=person_db,
        breath_rng=breath_rng,
    )
    ranges = np.vstack([np.full((1, len(t)), WALL_M), r])
    amps = np.vstack([np.full((1, len(t)), two_way_amplitude(WALL_M, WALL_RCS_M2)), a])
    # the RCS the scene drew, back out of two_way_amplitude; a fan's
    # segments have no one RCS
    if kind in ("person", "pet"):
        true_db = 20 * np.log10(a[0, 0] * r[0, 0] ** 2) + 2 * WALL_LOSS_DB
    else:
        true_db = np.nan
    return if_frames(cfg, ranges, amps, noise_levels, rng), true_db


def window_features(cfg, X):
    """Motion energy, CFAR flag and features of range profiles X, one row
    per frame."""
    moving = remove_static(X)
    far = range_axis_m(cfg) >= R_MIN_M
    p = np.mean(np.abs(moving) ** 2, axis=0)[far]
    b = np.flatnonzero(far)[0] + np.argmax(p)
    f_hz = doppler_axis_hz(N_FRAMES, cfg.frame_period_s)
    score = low_band_score(np.abs(doppler_fft(moving)) ** 2, f_hz, 4.0, POOL_BINS)
    energy = motion_energy(X, cfg, R_MIN_M)
    fired = motion_cfar(p, N_FRAMES).any()
    _, rcs_m2 = moving_rcs(X, cfg, R_MIN_M, WALL_LOSS_DB)
    rate_hz = breathing_rate_hz(X, b, cfg.frame_period_s, lowpass_hz="auto")
    counted_hz = counted_rate_hz(X, b, cfg.frame_period_s, lowpass_hz="auto")
    features = [
        10 * np.log10(p.max() / np.median(p)),
        10 * np.log10(max(score[far].max(), 1.0)),
        # inf when nothing stands above the floor (noise only): call that
        # the full band below the 6 Hz floor
        min(doppler_spread_hz(X, b, cfg.frame_period_s), SPREAD_FLOOR_HZ),
        breath_depth_m(X, b, cfg) * 1e3,
        rate_hz * 60,
        # the wall loss is the scene's; only a constant offset if it is wrong
        10 * np.log10(max(rcs_m2, 10 ** (RCS_FLOOR_DB / 10))),
        np.log1p(phase_slips(X, b, cfg.frame_period_s)),
        breathing_rate_hz(X, b, cfg.frame_period_s, lowpass_hz="auto", phase_steps=True)
        * 60,
        breath_depth_m(X, b, cfg, line_hz=rate_hz) * 1e3,
        picked_depth_m(X, b, cfg, rate_hz) * 1e3,
        # nan when the phase turns less than twice: no breaths, rate 0
        np.nan_to_num(counted_hz) * 60,
    ]
    return energy, fired, features


def dataset(
    cfg,
    noise_levels,
    trials,
    seed_offset,
    breath,
    rcs_db=None,
    kinds=SCENES,
    person_db=None,
    irregular=False,
    chirps=(DEFAULT_CHIRPS,),
):
    """One tuple per number in chirps: features (n, 11), motion energy,
    CFAR flag, scene label, noise and true RCS in dBsm (nan for empty and
    fan) of every window, from the mean of that many chirps at the start of
    each frame. A window has the same scene and noise draw at every noise
    level. irregular varies the breaths."""
    in_frame = np.arange(N_FRAMES * cfg.chirps_per_frame) % cfg.chirps_per_frame
    windows = [[] for _ in chirps]
    y, noise, true_db = [], [], []
    for kind in kinds:
        seed = TEST_SEED[kind] + seed_offset
        rng = np.random.default_rng(seed)
        # per number of chirps and noise level, so that a level's windows
        # end up together
        rows = [[[] for _ in noise_levels] for _ in chirps]
        drawn_db = []
        for i in range(trials):
            breath_rng = np.random.default_rng([seed, i]) if irregular else None
            stacks, d = window_chirps(
                cfg, kind, noise_levels, rng, breath, rcs_db, person_db, breath_rng
            )
            for k, by_level in zip(chirps, rows, strict=True):
                for s, out in zip(stacks, by_level, strict=True):
                    X = range_fft(average_chirps(s[in_frame < k], k))
                    out.append(window_features(cfg, X))
            drawn_db.append(d)
        for all_rows, by_level in zip(windows, rows, strict=True):
            for out in by_level:
                all_rows += out
        y += [SCENES.index(kind)] * trials * len(noise_levels)
        noise += [n for n in noise_levels for _ in range(trials)]
        true_db += drawn_db * len(noise_levels)
    sets = []
    for rows in windows:
        energy, gate, x = (np.array(c) for c in zip(*rows, strict=True))
        sets.append((x, energy, gate, np.array(y), np.array(noise), np.array(true_db)))
    return sets


def print_matrix(m, cols):
    print("          " + "".join(f"{c:>8s}" for c in cols))
    for name, row in zip(SCENES, m):
        print(f"  {name:8s}" + "".join(f"{v:8d}" for v in row))


def print_by_rcs(y, pred, true_db, edges_db):
    """Person and pet windows by the RCS the scene drew: how many, and
    where each went."""
    print("  true dBsm      n   empty  person     pet     fan")
    for label in (1, 2):
        print(f"  {SCENES[label]}")
        for lo, hi in pairwise(edges_db):
            sel = (y == label) & (true_db >= lo) & (true_db < hi)
            if not sel.any():
                continue
            counts = np.bincount(pred[sel], minlength=4)
            print(
                f"  {lo:4.0f} to {hi:3.0f} {sel.sum():6d}"
                + "".join(f"{v:8d}" for v in counts)
            )


def print_empty(args, cfg, breath, rcs_db, model, cols, e_fit, y_fit, n_fit):
    """False alarms on args.empty empty windows per noise level, drawn on
    from the counted seed, so the first --trials are the matrices' own."""
    ((x, energy, gate, _, noise, _),) = dataset(
        cfg,
        args.noise,
        args.empty,
        args.seed_offset,
        breath,
        rcs_db,
        ["empty"],
        chirps=args.chirps,
    )
    x = x[:, cols]
    if args.no_gate:
        named = model.predict(x)
    else:
        named = np.where(gate, model.predict(x) + 1, 0)
    print(
        f"\n{args.empty} empty windows per noise level, seed offset {args.seed_offset}"
    )
    print("  noise   alarms    rate   95 % interval   person  pet  fan   energy")
    for noise_std in args.noise:
        sel = noise == noise_std
        k = int(np.count_nonzero(named[sel]))
        low, high = rate_interval(k, args.empty)
        counts = np.bincount(named[sel], minlength=4)
        thr = energy_threshold_at(e_fit, y_fit, n_fit, noise_std)
        base = int(np.count_nonzero(energy[sel] > thr))
        print(
            f"  {noise_std:5g} {k:8d} {k / args.empty:7.2%}  {low:6.2%} to {high:5.2%}"
            f" {counts[1]:8d} {counts[2]:4d} {counts[3]:4d} {base:8d}"
        )


def model_choice(args):
    """The fit function and its l2: --linear or the kernel."""
    if args.linear:
        return fit_softmax, args.l2
    return fit_kernel_softmax, KERNEL_L2


def compare(args, x_fit, g_fit, y_fit, x_new, g_new, y_new, n_new):
    """Fit the gated classifier on each COMPARE or COMPARE_RATES feature
    set, or each of three models on the default set, and count them on the
    same windows.
    Each one's right count per scene and noise, and against the first
    (plain rate, default set or linear model): windows only the first got right, only
    the other got right, and the exact two-sided p of that split
    (paired_sign_test). The CFAR gate is the same for all, so empty rows
    and gate losses match and the differences are all in the softmax."""
    if args.compare == "models":
        cols = COMPARE[DEFAULT_SET]
        fits = {
            "linear": (cols, fit_softmax, args.l2),
            "l2 / 100": (cols, fit_softmax, args.l2 / 100),
            "kernel": (cols, fit_kernel_softmax, KERNEL_L2),
        }
    else:
        fit, l2 = model_choice(args)
        sets = COMPARE_RATES if args.compare == "rates" else COMPARE
        fits = {name: (cols, fit, l2) for name, cols in sets.items()}
    rights = {}
    sel = g_fit & (y_fit > 0)
    for name, (cols, fit, l2) in fits.items():
        cols = cols + [5] * args.rcs
        model = fit(x_fit[sel][:, cols], y_fit[sel] - 1, 3, l2)
        pred = np.where(g_new, model.predict(x_new[:, cols]) + 1, 0)
        rights[name] = pred == y_new
    first, *others = fits
    print(
        f"right per {args.trials} windows, seed offset {args.seed_offset}; "
        f"vs {first}: only {first} right / only this one right, p"
    )
    print("  noise  scene " + "".join(f"{n:>22s}" for n in fits))
    for noise_std in args.noise:
        for label in (1, 2, 3):
            s = (n_new == noise_std) & (y_new == label)
            row = f"  {noise_std:5g}  {SCENES[label]:6s}"
            row += f"{np.count_nonzero(rights[first][s]):22d}"
            for name in others:
                n_a, n_b, p = paired_sign_test(rights[first][s], rights[name][s])
                cell = f"{np.count_nonzero(rights[name][s])} ({n_a}/{n_b} p {p:.2f})"
                row += f"{cell:>22s}"
            print(row)
    print("  all windows past the gate, every noise level")
    past = g_new & (y_new > 0)
    row = f"  {'':5s}  {'':6s}{np.count_nonzero(rights[first][past]):22d}"
    for name in others:
        n_a, n_b, p = paired_sign_test(rights[first][past], rights[name][past])
        cell = f"{np.count_nonzero(rights[name][past])} ({n_a}/{n_b} p {p:.3f})"
        row += f"{cell:>22s}"
    print(row)


def count_chirps(args, fit_sets, new_sets):
    """For each --chirps, fit the gated classifier on its own windows and
    print where the counted ones went, by scene and noise. The last column
    is the paired test on right and wrong against the first --chirps."""
    fit, l2 = model_choice(args)
    cols = COMPARE[DEFAULT_SET] + [5] * args.rcs
    preds = []
    for (x_fit, _, g_fit, y_fit, _, _), (x, _, gate, y, noise, _) in zip(
        fit_sets, new_sets, strict=True
    ):
        sel = g_fit & (y_fit > 0)
        model = fit(x_fit[sel][:, cols], y_fit[sel] - 1, 3, l2)
        preds.append(np.where(gate, model.predict(x[:, cols]) + 1, 0))
    first = args.chirps[0]
    print(
        f"{args.trials} windows per row, seed offset {args.seed_offset}; "
        f"vs {first}: only {first} right / only this one right, p"
    )
    print(
        "  noise  scene   chirps"
        + "".join(f"{c:>8s}" for c in SCENES)
        + f"{f'vs {first}':>20s}"
    )
    # y and noise are the same in every set
    for noise_std in args.noise:
        for label in (1, 2, 3):
            s = (noise == noise_std) & (y == label)
            for k, pred in zip(args.chirps, preds, strict=True):
                counts = np.bincount(pred[s], minlength=4)
                n_a, n_b, p = paired_sign_test(preds[0][s] == label, pred[s] == label)
                print(
                    f"  {noise_std:5g}  {SCENES[label]:6s}{k:8d}"
                    + "".join(f"{v:8d}" for v in counts)
                    + f"{f'{n_a}/{n_b} p {p:.3f}':>20s}"
                )


def energy_threshold_at(e_fit, y_fit, n_fit, noise_std):
    """The baseline's threshold: largest empty-room energy on the fit seeds."""
    return e_fit[(y_fit == 0) & (n_fit == noise_std)].max()


def fig_name(args, stem):
    """figures/<stem>[_overlap][_rcs][_rcs-overlap][_no-gate][_plain-rate]
    [_line-depth][_linear][_irregular][_irregular-counted]
    [_chirps<N>][_person-rcs-db<dB>].png"""
    flags = [
        ("overlap", args.overlap),
        ("rcs", args.rcs),
        ("rcs-overlap", args.rcs_overlap),
        ("no-gate", args.no_gate),
        ("plain-rate", args.plain_rate),
        ("line-depth", args.line_depth),
        ("linear", args.linear),
        ("irregular", args.irregular == "all"),
        ("irregular-counted", args.irregular == "counted"),
    ]
    parts = [stem] + [f for f, on in flags if on]
    if args.chirps != [DEFAULT_CHIRPS]:
        parts.append(f"chirps{args.chirps[0]}")
    if args.person_rcs_db is not None:
        parts.append(f"person-rcs-db{args.person_rcs_db:g}")
    return FIG_DIR / ("_".join(parts) + ".png")


def plot_matrices(matrices, noise_levels, title, path):
    """One panel per noise level, shaded by row share, counts written in."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(matrices), figsize=(6, 2.8), squeeze=False)
    for ax, m, noise_std in zip(axes[0], matrices, noise_levels):
        share = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i, j in np.ndindex(m.shape):
            colour = "white" if share[i, j] > 0.6 else "black"
            ax.text(j, i, m[i, j], ha="center", va="center", fontsize=7, c=colour)
        ax.set_xticks(range(len(SCENES)), SCENES, rotation=90, fontsize=7)
        ax.set_yticks(range(len(SCENES)), SCENES, fontsize=7)
        ax.set_title(f"noise {noise_std:g}", fontsize=8)
        ax.set_xlabel("predicted", fontsize=7)
    axes[0, 0].set_ylabel("true", fontsize=7)
    fig.suptitle(title, fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"wrote {path.relative_to(path.parent.parent)}")


def plot_by_rcs(results, edges_db, title, path):
    """Share of person and pet windows named correctly per RCS bin, one
    line per noise level. results: (noise, y, pred, true_db) per level."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shared_db = (RCS_OVERLAP["person"][0], RCS_OVERLAP["pet"][1])
    centres = (edges_db[:-1] + edges_db[1:]) / 2
    fig, axes = plt.subplots(1, 2, figsize=(6, 3), sharey=True)
    for ax, label in zip(axes, (1, 2)):
        ax.axvspan(*shared_db, color="0.9", label="shared band")
        for noise_std, y, pred, true_db in results:
            share = np.full(len(centres), np.nan)
            for k, (lo, hi) in enumerate(pairwise(edges_db)):
                sel = (y == label) & (true_db >= lo) & (true_db < hi)
                if sel.any():
                    share[k] = np.mean(pred[sel] == label)
            ax.plot(centres, share, "o-", ms=3, lw=1, label=f"noise {noise_std:g}")
        ax.set_title(f"{SCENES[label]} named {SCENES[label]}", fontsize=8)
        ax.set_xlabel("RCS drawn for the window (dBsm)", fontsize=7)
        ax.set_xticks(edges_db)
        ax.tick_params(labelsize=7)
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("share of windows in the 5 dB bin", fontsize=7)
    axes[0].legend(fontsize=7, loc="upper left")
    fig.suptitle(title, fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"wrote {path.relative_to(path.parent.parent)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--noise", type=float, nargs="+", default=[0.1, 0.3, 1.0])
    ap.add_argument("--seed-offset", type=int, default=777)
    ap.add_argument(
        "--l2", type=float, default=1e-2, help="penalty of the linear softmax"
    )
    ap.add_argument(
        "--no-gate", action="store_true", help="one model over all four scenes"
    )
    ap.add_argument(
        "--overlap", action="store_true", help="person and pet ranges overlap"
    )
    ap.add_argument(
        "--rcs", action="store_true", help="add the moving_rcs feature (dB)"
    )
    ap.add_argument(
        "--rcs-overlap",
        action="store_true",
        help="draw person and pet RCS per window from overlapping ranges",
    )
    ap.add_argument(
        "--by-rcs",
        action="store_true",
        help="break the person and pet rows down by true RCS (5 dB bins)",
    )
    ap.add_argument(
        "--empty",
        type=int,
        default=0,
        metavar="N",
        help="also count false alarms on N empty windows per noise level",
    )
    ap.add_argument(
        "--person-rcs-db",
        type=float,
        help="one person RCS in dBsm instead of CHEST_RCS_M2",
    )
    ap.add_argument(
        "--plain-rate",
        action="store_true",
        help="read the breathing rate from the phase, without the slip count",
    )
    ap.add_argument(
        "--line-depth",
        action="store_true",
        help="read the breath depth from a sine fitted at the rate",
    )
    ap.add_argument(
        "--plot",
        action="store_true",
        help="write the classifier confusion matrices to figures/",
    )
    ap.add_argument(
        "--linear",
        action="store_true",
        help="linear softmax instead of the one on a Gaussian kernel",
    )
    ap.add_argument(
        "--compare",
        nargs="?",
        const="features",
        choices=["features", "rates", "models"],
        help="fit each COMPARE feature set, the default set with the counted "
        "rate, or the linear and kernel models, on the same windows, paired "
        "counts",
    )
    ap.add_argument(
        "--irregular",
        nargs="?",
        const="all",
        choices=["all", "counted"],
        help="period and depth vary per breath, in all windows or only the "
        "counted ones",
    )
    ap.add_argument(
        "--chirps",
        type=int,
        nargs="+",
        default=[DEFAULT_CHIRPS],
        help="chirps averaged per frame (default 16); several numbers fit and "
        "count once for each, against the first",
    )
    args = ap.parse_args()
    if args.compare and (args.plain_rate or args.line_depth or args.no_gate):
        ap.error("--compare picks the features itself, gated")
    if len(args.chirps) > 1 and (
        args.compare
        or args.plain_rate
        or args.line_depth
        or args.no_gate
        or args.empty
        or args.by_rcs
        or args.plot
    ):
        ap.error("several --chirps print one table for the default features, gated")
    if min(args.chirps) < 1:
        ap.error("--chirps needs at least 1")
    if args.compare == "models" and args.linear:
        ap.error("--compare models counts both models; drop --linear")
    if args.rcs_overlap and args.person_rcs_db is not None:
        ap.error("--rcs-overlap draws the person RCS; drop --person-rcs-db")
    cfg = ChirpConfig(chirps_per_frame=max(args.chirps))
    # only the matrices and the energy threshold look at empty rooms
    kinds = SCENES[1:] if args.compare or len(args.chirps) > 1 else SCENES
    breath = BREATH_OVERLAP if args.overlap else BREATH_SPLIT
    rcs_db = RCS_OVERLAP if args.rcs_overlap else None

    fit_sets, new_sets = (
        dataset(
            cfg,
            args.noise,
            args.trials,
            seed_offset,
            breath,
            rcs_db,
            kinds,
            args.person_rcs_db,
            irregular,
            args.chirps,
        )
        for seed_offset, irregular in (
            (0, args.irregular == "all"),
            (args.seed_offset, args.irregular is not None),
        )
    )
    if len(args.chirps) > 1:
        count_chirps(args, fit_sets, new_sets)
        return
    x_fit, e_fit, g_fit, y_fit, n_fit, _ = fit_sets[0]
    x_new, e_new, g_new, y_new, n_new, d_new = new_sets[0]
    if args.compare:
        compare(args, x_fit, g_fit, y_fit, x_new, g_new, y_new, n_new)
        return
    cols = COMPARE["plain" if args.plain_rate else DEFAULT_SET] + [5] * args.rcs
    if args.line_depth:
        cols = [8 if c == 3 else c for c in cols]
    x_fit, x_new = x_fit[:, cols], x_new[:, cols]
    fit, l2 = model_choice(args)
    if args.no_gate:
        classes = SCENES
        model = fit(x_fit, y_fit, len(SCENES), l2)
        pred = model.predict(x_new)
        fit_pred = model.predict(x_fit)
    else:
        # person, pet and fan windows that CFAR flags; labels 1-3 become 0-2
        classes = SCENES[1:]
        sel = g_fit & (y_fit > 0)
        model = fit(x_fit[sel], y_fit[sel] - 1, len(classes), l2)
        pred = np.where(g_new, model.predict(x_new) + 1, 0)
        fit_pred = np.where(g_fit, model.predict(x_fit) + 1, 0)

    if not args.linear:
        print(f"kernel softmax (width {model.width:g}, l2 {l2})")
    else:
        print(f"weights on standardised features (l2 {l2})")
        print("            " + "".join(f"{s:>8s}" for s in classes))
        for name, w in zip([FEATURES[c] for c in cols] + ["bias"], model.weights):
            print(f"  {name:10s}" + "".join(f"{v:8.2f}" for v in w))
    print(f"fit-set accuracy {np.mean(fit_pred == y_fit):.2f}")

    matrices = []
    by_rcs = []
    edges_db = np.arange(-20, 1, 5)
    for noise_std in args.noise:
        sel = n_new == noise_std
        thr = energy_threshold_at(e_fit, y_fit, n_fit, noise_std)
        base = (e_new[sel] > thr).astype(int)
        print(f"\nnoise {noise_std}, seed offset {args.seed_offset}, rows true")
        print("classifier")
        matrices.append(confusion_matrix(y_new[sel], pred[sel], 4))
        print_matrix(matrices[-1], SCENES)
        print("energy threshold")
        m = confusion_matrix(y_new[sel], base, 4)[:, :2]
        print_matrix(m, ["empty", "present"])
        if args.by_rcs:
            print("classifier by true RCS")
            print_by_rcs(y_new[sel], pred[sel], d_new[sel], edges_db)
            by_rcs.append((noise_std, y_new[sel], pred[sel], d_new[sel]))

    if args.empty:
        print_empty(args, cfg, breath, rcs_db, model, cols, e_fit, y_fit, n_fit)

    if args.plot:
        name = fig_name(args, "confusion")
        scene = name.stem.removeprefix("confusion").replace("_", " --").strip()
        scene = scene.replace("irregular-counted", "irregular counted")
        scene = scene.replace("chirps", "chirps ")
        title = (
            f"classifier.py {scene or '(default scene)'}: {args.trials} windows "
            f"per scene and noise, seed offset {args.seed_offset}"
        )
        plot_matrices(matrices, args.noise, title, name)
        if args.by_rcs:
            name = fig_name(args, "by_rcs")
            plot_by_rcs(by_rcs, edges_db, title, name)


if __name__ == "__main__":
    main()
