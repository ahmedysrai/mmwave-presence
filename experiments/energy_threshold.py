"""Crude end-to-end check: motion energy threshold on four scenes.

Each trial is one 20 s window (400 chirps at 20 Hz) seen through a wall:
an empty room, a breathing person, a breathing pet, or a ceiling fan. The
threshold is the largest empty-room energy on the validation seed. The
other scenes are counted against it on a separate test seed; a pet or a
fan over the threshold is a false alarm.

    python experiments/energy_threshold.py

Assumed scene, no measurement behind any of it: wall return at 0.3 m with
RCS 10 m^2, 3 dB one-way wall loss. Person: chest RCS 0.5 m^2 at 1.5 to
5 m, breathing 0.2 to 0.33 Hz with 4 to 10 mm peak-to-peak chest motion.
Pet (cat or small dog): RCS 0.05 m^2 at 1.5 to 5 m, breathing 0.33 to
0.67 Hz, 1 to 3 mm peak-to-peak. Fan: 3 blades of 0.66 m radius (a 52 in
fan) at 80 to 200 rpm, hub 2 to 4 m away and 1.4 m above the radar, each
blade cut into 4 segments that flash as they cross the line of sight
(sim.fan_echo). --fan-rcs is a segment's RCS averaged over a revolution,
0.02 m^2 by default; the peak is that times 2 pi L / lambda, about 160x.
--isotropic-fan puts back the 2026-11-20 model: 4 point scatterers per
blade that return the same at every angle, each with --fan-rcs.

BREATH_OVERLAP is a second, also assumed, set of person and pet
breathing ranges that overlap: a person at 0.2 to 0.5 Hz (an adult at
rest up to a child) and 3 to 10 mm (a shallow sleeper), a pet at 0.25 to
0.67 Hz (a resting dog down to 15 breaths a minute) and 1 to 5 mm (a
larger dog). Rates of 0.33 to 0.5 Hz and depths of 3 to 5 mm fit both.
The default scene keeps the split ranges, so earlier tables still hold.

RCS_OVERLAP, also assumed, replaces the one RCS per class with an RCS
per window, drawn uniform in dB: a person at -10 to 0 dBsm (0.1 to
1 m^2, posture and aspect; 0.5 m^2 is inside), a pet at -20 to -5 dBsm
(0.01 to 0.3 m^2, a cat up to a large dog side on; 0.05 m^2 is inside).
-10 to -5 dBsm fits both. It is drawn after range, rate, depth and
breathing phase, and only when asked for, so without it every seed
draws what it drew before.

The person range has a measurement to check it against: Schubert,
Kunert, Menzel, Fortuny-Guasch and Chareau, "Human RCS Measurements and
Dummy Requirements for the Assessment of Radar Based Active Pedestrian
Safety Systems", IRS 2013. Three adults in an anechoic chamber, standing,
in two gait poses and in several sets of clothing, averaged over
frequency and azimuth: -5.9 to -7.4 dBsm at 76-81 GHz and -3.6 to
-5.2 dBsm at 23-28 GHz. At single aspects the 76-81 GHz polar plots run
from -16 to +1 dBsm. 60 GHz sits between the two bands, so -10 to 0 dBsm
holds the averages but leaves out the deepest aspect nulls, and
CHEST_RCS_M2 (-3 dBsm) is about 3 dB above the averages.

The pet range stays an assumption: no measured dog or cat RCS at 60 or
77 GHz was found. The nearest measurement compares returns, not RCS:
Wang et al., "Method for Distinguishing Humans and Animals in Vital Signs
Monitoring Using IR-UWB Radar", IJERPH 16(22) 4462, 2019, at 7.3 GHz and
1 m. There the energy of the breathing return was much lower for cats
(1 to 3.5 kg) and rabbits than for people, while dogs of 10 to 22 kg
sometimes returned more than a person. A dog that size would sit at the
top of the -20 to -5 dBsm range or above it, so the range is kinder to
the person than a home with a large dog.

--person-rcs-db sets the one person RCS in dBsm instead of
CHEST_RCS_M2. PERSON_RCS_MEASURED_DB is the 76-81 GHz all-pose mean from
the paper, -6.6 dBsm: the nearer of the two measured bands to 60 GHz,
and the lower one, so it errs against the person. It changes amplitudes
only; every seed draws the same ranges, rates and noise as before.

scene_targets can also vary the breaths within a window
(sim.irregular_breathing), for breathing_rate.py and classifier.py
--irregular. The spread is measured, on people awake at rest: Dellaca,
Aliverti, Lo Mauro, Lutchen, Pedotti and Suki, "Correlated Variability in
the Breathing Pattern and End-Expiratory Lung Volumes in Conscious
Humans", PLoS ONE 10(3) e0116317, 2015, 16 seated adults over 35 to 40
minutes: mean coefficient of variation 0.24 for the breath period (Table
3) and 0.30 for the tidal volume (Table 2, whole chest wall). Tobin,
Mador, Guenther, Lodato and Sackner, J. Appl. Physiol. 65(1) 309, 1988,
found 0.21 for the frequency and 0.33 for the tidal volume in 65 people.
Chest motion is taken to follow the tidal volume. Pets get the same
numbers, which is an assumption.

    python experiments/energy_threshold.py --person-rcs-db -6.6
"""

import argparse

import numpy as np

from mmpresence.fmcw import C_MPS
from mmpresence.rangeproc import motion_energy, range_fft
from mmpresence.sim import (
    ChirpConfig,
    breathing_range_m,
    fan_echo,
    fan_ranges_m,
    if_frames,
    irregular_breathing,
    two_way_amplitude,
)

WALL_M = 0.3
WALL_RCS_M2 = 10.0
WALL_LOSS_DB = 3.0
CHEST_RCS_M2 = 0.5
# all-pose mean, 76-81 GHz (Schubert et al. IRS 2013, NOTES 2026-12-09)
PERSON_RCS_MEASURED_DB = -6.6
# breath to breath, period and depth (Dellaca et al. 2015, Tables 3 and 2)
BREATH_CV = (0.24, 0.30)
PET_RCS_M2 = 0.05
FAN_RCS_M2 = 0.02
# breathing rate (Hz) and peak-to-peak chest depth (m) ranges per scene
BREATH_SPLIT = {
    "person": ((0.2, 0.33), (4e-3, 10e-3)),
    "pet": ((0.33, 0.67), (1e-3, 3e-3)),
}
BREATH_OVERLAP = {
    "person": ((0.2, 0.5), (3e-3, 10e-3)),
    "pet": ((0.25, 0.67), (1e-3, 5e-3)),
}
# RCS range in dBsm per scene, drawn per window when rcs_db is given
RCS_OVERLAP = {"person": (-10.0, 0.0), "pet": (-20.0, -5.0)}
# per frame, averaged, where a script does that; NOTES 12-30 has 1, 4 and 16
DEFAULT_CHIRPS = 16
# test seed per scene; person and empty keep the seeds of the 2026-11-19 run
TEST_SEED = {"empty": 3, "person": 2, "pet": 4, "fan": 5}


def scene_targets(
    cfg,
    kind,
    t,
    rng,
    fan_rcs_m2,
    isotropic_fan=False,
    breath=BREATH_SPLIT,
    rcs_db=None,
    person_rcs_db=None,
    breath_rng=None,
):
    """Ranges and amplitudes, (n_targets, n_frames), of the moving targets.

    breath maps "person" and "pet" to their (rate Hz, depth m) ranges.
    Range, rate and depth are drawn in that order whichever is used, so a
    seed gives the same range under either. rcs_db, if given, maps them to
    a (lo, hi) dBsm range drawn per window after those; None keeps
    CHEST_RCS_M2 and PET_RCS_M2. person_rcs_db replaces CHEST_RCS_M2 with
    a fixed dBsm value and cannot be used with rcs_db. breath_rng, if
    given, draws a period and a depth for every breath around the
    window's, with BREATH_CV; rng is used the same way with or without
    it, so the noise and everything else stay the same.
    """
    if rcs_db is not None and person_rcs_db is not None:
        raise ValueError("rcs_db draws the person RCS; drop person_rcs_db")
    if kind == "empty":
        return np.empty((0, len(t))), np.empty((0, len(t)))
    if kind in ("person", "pet"):
        (f_lo, f_hi), (d_lo, d_hi) = breath[kind]
        r0 = rng.uniform(1.5, 5.0)
        rate_hz, depth_m = rng.uniform(f_lo, f_hi), rng.uniform(d_lo, d_hi)
        if breath_rng is None:
            r = breathing_range_m(t, r0, rate_hz, depth_m, rng)
        else:
            phase_rad = rng.uniform(0, 2 * np.pi)
            r, _ = irregular_breathing(
                t, r0, rate_hz, depth_m, *BREATH_CV, phase_rad, breath_rng
            )
        if rcs_db is None:
            rcs_m2 = CHEST_RCS_M2 if kind == "person" else PET_RCS_M2
            if kind == "person" and person_rcs_db is not None:
                rcs_m2 = 10 ** (person_rcs_db / 10)
        else:
            rcs_m2 = 10 ** (rng.uniform(*rcs_db[kind]) / 10)
        return r[None, :], two_way_amplitude(r[None, :], rcs_m2, WALL_LOSS_DB)
    if kind == "fan":
        hub_m, rpm = rng.uniform(2.0, 4.0), rng.uniform(80, 200)
        if isotropic_fan:
            r = fan_ranges_m(t, hub_m, 1.4, 0.66, rpm, rng=rng)
            return r, two_way_amplitude(r, fan_rcs_m2, WALL_LOSS_DB)
        # chirp mean frequency, which the slow-time phase follows (NOTES 11-19)
        lam_m = C_MPS / (cfg.fc_hz + cfg.bandwidth_hz / 2)
        seg_m = 0.75 * 0.66 / 4
        peak_rcs_m2 = fan_rcs_m2 * 2 * np.pi * seg_m / lam_m
        r, gain = fan_echo(t, hub_m, 1.4, 0.66, rpm, lam_m, rng=rng)
        return r, two_way_amplitude(r, peak_rcs_m2, WALL_LOSS_DB) * gain
    raise ValueError(f"unknown scene {kind!r}")


def trial(
    cfg,
    kind,
    noise_std,
    rng,
    fan_rcs_m2,
    isotropic_fan,
    person_rcs_db=None,
    n_frames=400,
):
    t = np.arange(n_frames) * cfg.frame_period_s
    r, a = scene_targets(
        cfg, kind, t, rng, fan_rcs_m2, isotropic_fan, person_rcs_db=person_rcs_db
    )
    ranges = np.vstack([np.full((1, n_frames), WALL_M), r])
    amps = np.vstack(
        [np.full((1, n_frames), two_way_amplitude(WALL_M, WALL_RCS_M2)), a]
    )
    x = if_frames(cfg, ranges, amps, noise_std, rng)
    return motion_energy(range_fft(x), cfg)


def energies(
    cfg, kind, noise_std, seed, n, fan_rcs_m2=FAN_RCS_M2, iso=False, person_db=None
):
    rng = np.random.default_rng(seed)
    return np.array(
        [trial(cfg, kind, noise_std, rng, fan_rcs_m2, iso, person_db) for _ in range(n)]
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--noise", type=float, nargs="+", default=[0.1, 1.0, 3.0, 10.0])
    ap.add_argument(
        "--fan-rcs", type=float, default=FAN_RCS_M2, help="m^2 per blade scatterer"
    )
    ap.add_argument("--isotropic-fan", action="store_true")
    ap.add_argument(
        "--person-rcs-db",
        type=float,
        help=f"person RCS in dBsm (default {10 * np.log10(CHEST_RCS_M2):.1f})",
    )
    args = ap.parse_args()
    cfg = ChirpConfig()
    print("noise_std  threshold  " + "  ".join(f"{k:>7}" for k in TEST_SEED))
    for noise_std in args.noise:
        thr = energies(cfg, "empty", noise_std, 1, args.trials).max()
        over = [
            (
                energies(
                    cfg,
                    k,
                    noise_std,
                    seed,
                    args.trials,
                    args.fan_rcs,
                    args.isotropic_fan,
                    args.person_rcs_db,
                )
                > thr
            ).sum()
            for k, seed in TEST_SEED.items()
        ]
        print(
            f"{noise_std:9.2f}  {thr:9.2e}  "
            + "  ".join(f"{n:3d}/{args.trials:<3d}" for n in over)
        )


if __name__ == "__main__":
    main()
