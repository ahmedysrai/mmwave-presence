import numpy as np
import pytest

from mmpresence.fmcw import C_MPS, range_resolution_m
from mmpresence.rangeproc import range_fft
from mmpresence.sim import (
    ChirpConfig,
    breathing_range_m,
    if_frames,
    irregular_breathing,
)
from mmpresence.vitals import (
    auto_lowpass_hz,
    breath_depth_m,
    breathing_rate_hz,
    chest_phase_rad,
    counted_rate_hz,
    doppler_spread_hz,
    phase_slips,
    picked_depth_m,
)


def chest_profiles(cfg, r_m, noise_std=0.0, seed=0):
    return range_fft(
        if_frames(cfg, r_m[None, :], 1.0, noise_std, np.random.default_rng(seed))
    )


def chest_bin(cfg, r0_m):
    return round(r0_m / range_resolution_m(cfg.bandwidth_hz))


@pytest.mark.parametrize("rate_hz", [0.21, 0.27, 0.33, 0.55])
def test_rate_of_clean_breathing(rate_hz):
    cfg = ChirpConfig()
    t = np.arange(400) * cfg.frame_period_s
    r = breathing_range_m(t, 2.5, rate_hz, 0.006)
    X = chest_profiles(cfg, r)
    est = breathing_rate_hz(X, chest_bin(cfg, 2.5), cfg.frame_period_s)
    assert est == pytest.approx(rate_hz, abs=0.005)


def test_phase_swing_follows_mean_chirp_wavelength():
    # 8 mm peak-to-peak turns the phase by 4 pi d / lambda: 20.6 rad at the
    # chirp mean frequency (61.5 GHz), 20.1 rad at fc.
    cfg = ChirpConfig()
    t = np.arange(400) * cfg.frame_period_s
    r = breathing_range_m(t, 2.5, 0.25, 0.008)
    phi = chest_phase_rad(chest_profiles(cfg, r), chest_bin(cfg, 2.5))
    lam_m = C_MPS / (cfg.fc_hz + cfg.bandwidth_hz / 2)
    assert np.ptp(phi) == pytest.approx(4 * np.pi * 0.008 / lam_m, rel=0.005)


def test_slow_drift_does_not_take_the_peak():
    # Leaning back 2 cm over the window puts a 51 rad ramp under a
    # breathing swing of 2.6 rad (1 mm at 7 breaths a minute). The Hann
    # window alone leaves enough of the ramp to pull the peak to the
    # bottom of the band.
    cfg = ChirpConfig()
    t = np.arange(400) * cfg.frame_period_s
    r = breathing_range_m(t, 2.5, 0.12, 0.001) + 0.02 * t / t[-1]
    X = chest_profiles(cfg, r)
    est = breathing_rate_hz(X, chest_bin(cfg, 2.5), cfg.frame_period_s)
    assert est == pytest.approx(0.12, abs=0.005)


@pytest.mark.parametrize("rate_hz", [0.21, 0.33, 0.55])
def test_rate_from_phase_steps_of_clean_breathing(rate_hz):
    cfg = ChirpConfig()
    t = np.arange(400) * cfg.frame_period_s
    r = breathing_range_m(t, 2.5, rate_hz, 0.002) + 0.02 * t / t[-1]
    X = chest_profiles(cfg, r)
    est = breathing_rate_hz(
        X, chest_bin(cfg, 2.5), cfg.frame_period_s, phase_steps=True
    )
    assert est == pytest.approx(rate_hz, abs=0.005)


def test_phase_steps_ride_over_2pi_slips():
    # A 2 mm breath at 0.45 Hz swings the phase by 5.2 rad; four slips of
    # one turn each (spread over three frames, as noise near a dip in the
    # bin's amplitude makes them) leave a staircase of 25 rad under it.
    cfg = ChirpConfig()
    t = np.arange(400) * cfg.frame_period_s
    lam_m = C_MPS / (cfg.fc_hz + cfg.bandwidth_hz / 2)
    phi = 4 * np.pi * 0.001 * np.sin(2 * np.pi * 0.45 * t) / lam_m
    for k0, sign in [(60, 1), (150, 1), (230, -1), (310, 1)]:
        phi[k0:] += sign * 2 * np.pi * np.minimum(np.arange(400 - k0) + 1, 3) / 3
    X = np.exp(1j * phi)[:, None]
    plain = breathing_rate_hz(X, 0, cfg.frame_period_s)
    steps = breathing_rate_hz(X, 0, cfg.frame_period_s, phase_steps=True)
    assert plain < 0.2
    # the spikes add a flat floor that can pull the line by up to half the
    # 0.05 Hz resolution
    assert steps == pytest.approx(0.45, abs=0.025)


def four_slip_phase(cfg):
    """2 mm at 0.45 Hz with four one-turn slips, each spread over three
    frames (see test_phase_steps_ride_over_2pi_slips)."""
    t = np.arange(400) * cfg.frame_period_s
    lam_m = C_MPS / (cfg.fc_hz + cfg.bandwidth_hz / 2)
    phi = 4 * np.pi * 0.001 * np.sin(2 * np.pi * 0.45 * t) / lam_m
    for k0, sign in [(60, 1), (150, 1), (230, -1), (310, 1)]:
        phi[k0:] += sign * 2 * np.pi * np.minimum(np.arange(400 - k0) + 1, 3) / 3
    return np.exp(1j * phi)[:, None]


def test_slips_counted_once_each():
    cfg = ChirpConfig()
    X = four_slip_phase(cfg)
    assert phase_slips(X, 0, cfg.frame_period_s, lowpass_hz=None) == 4


@pytest.mark.parametrize(("depth_m", "rate_hz"), [(0.010, 0.33), (0.006, 0.67)])
def test_no_slips_in_a_clean_breath(depth_m, rate_hz):
    cfg = ChirpConfig()
    t = np.arange(400) * cfg.frame_period_s
    X = chest_profiles(cfg, breathing_range_m(t, 2.5, rate_hz, depth_m))
    assert phase_slips(X, chest_bin(cfg, 2.5), cfg.frame_period_s) == 0


def test_running_median_follows_a_fast_deep_breath():
    # 10 mm at 0.55 Hz turns the phase by up to 1.8 rad a frame. Without
    # the low-pass that is no slip. With the auto cut it is one: the cut
    # stops at 4 Hz and this breath spreads to about 6 Hz, so the filter
    # takes the amplitude down at the fastest turns and the phase slips.
    cfg = ChirpConfig()
    t = np.arange(400) * cfg.frame_period_s
    X = chest_profiles(cfg, breathing_range_m(t, 2.5, 0.55, 0.010))
    b = chest_bin(cfg, 2.5)
    assert phase_slips(X, b, cfg.frame_period_s, lowpass_hz=None) == 0
    assert phase_slips(X, b, cfg.frame_period_s) == 1


def test_lowpass_keeps_the_deepest_breath():
    # 10 mm at 0.33 Hz, the top of the person range, spreads to about
    # 4.3 Hz (NOTES 11-22). A 4 Hz cut keeps the swing; 2 Hz halves it.
    cfg = ChirpConfig()
    t = np.arange(400) * cfg.frame_period_s
    r = breathing_range_m(t, 2.5, 0.33, 0.010)
    X = chest_profiles(cfg, r)
    b = chest_bin(cfg, 2.5)
    plain = np.ptp(chest_phase_rad(X, b))
    kept = np.ptp(chest_phase_rad(X, b, cfg.frame_period_s, lowpass_hz=4.0))
    assert kept == pytest.approx(plain, rel=0.01)
    cut = np.ptp(chest_phase_rad(X, b, cfg.frame_period_s, lowpass_hz=2.0))
    assert cut < 0.6 * plain


def test_lowpass_rescues_noisy_windows():
    # At this noise the unwrapped phase slips in about half the windows.
    cfg = ChirpConfig()
    t = np.arange(400) * cfg.frame_period_s
    r = breathing_range_m(t, 2.5, 0.25, 0.006)
    b = chest_bin(cfg, 2.5)
    hits = {None: 0, 4.0: 0}
    for seed in range(40):
        X = chest_profiles(cfg, r, noise_std=16.0, seed=seed)
        for lp in hits:
            est = breathing_rate_hz(X, b, cfg.frame_period_s, lowpass_hz=lp)
            hits[lp] += abs(est - 0.25) <= 1 / 60
    assert hits[None] <= 30
    assert hits[4.0] >= 35


@pytest.mark.parametrize(
    "depth_m, rate_hz", [(0.010, 0.33), (0.004, 0.20), (0.002, 0.50), (0.001, 0.33)]
)
def test_spread_follows_carson(depth_m, rate_hz):
    # One-sided Carson bandwidth (beta + 1) f with beta = 2 pi d / lambda,
    # the peak phase deviation. Carson takes in about 98 % of the power,
    # the estimate 95 %, so it comes out a little under.
    cfg = ChirpConfig()
    t = np.arange(400) * cfg.frame_period_s
    r = breathing_range_m(t, 2.5, rate_hz, depth_m)
    X = chest_profiles(cfg, r)
    lam_m = C_MPS / (cfg.fc_hz + cfg.bandwidth_hz / 2)
    carson_hz = (2 * np.pi * depth_m / lam_m + 1) * rate_hz
    spread = doppler_spread_hz(X, chest_bin(cfg, 2.5), cfg.frame_period_s)
    assert 0.8 * carson_hz <= spread <= carson_hz


def test_spread_ignores_the_noise_floor():
    cfg = ChirpConfig()
    t = np.arange(400) * cfg.frame_period_s
    r = breathing_range_m(t, 2.5, 0.20, 0.004)
    b = chest_bin(cfg, 2.5)
    clean = doppler_spread_hz(chest_profiles(cfg, r), b, cfg.frame_period_s)
    noisy = [
        doppler_spread_hz(chest_profiles(cfg, r, 4.0, seed), b, cfg.frame_period_s)
        for seed in range(10)
    ]
    assert np.median(noisy) == pytest.approx(clean, abs=0.1)


def test_auto_lowpass_stays_in_its_limits():
    cfg = ChirpConfig()
    t = np.arange(400) * cfg.frame_period_s
    b = chest_bin(cfg, 2.5)
    deep = chest_profiles(cfg, breathing_range_m(t, 2.5, 0.33, 0.010))
    shallow = chest_profiles(cfg, breathing_range_m(t, 2.5, 0.33, 0.001))
    mid = chest_profiles(cfg, breathing_range_m(t, 2.5, 0.20, 0.004))
    assert auto_lowpass_hz(deep, b, cfg.frame_period_s) == 4.0
    assert auto_lowpass_hz(shallow, b, cfg.frame_period_s) == 1.5
    assert 1.5 < auto_lowpass_hz(mid, b, cfg.frame_period_s) < 4.0
    for X, rate_hz in [(deep, 0.33), (shallow, 0.33), (mid, 0.20)]:
        est = breathing_rate_hz(X, b, cfg.frame_period_s, lowpass_hz="auto")
        assert est == pytest.approx(rate_hz, abs=0.005)


def test_spread_ignores_a_static_return_in_the_bin():
    # A strong static reflector at the chest range only adds a 0 Hz line.
    cfg = ChirpConfig()
    t = np.arange(400) * cfg.frame_period_s
    r = breathing_range_m(t, 2.5, 0.20, 0.004)
    b = chest_bin(cfg, 2.5)
    ranges = np.vstack([r, np.full_like(r, 2.5)])
    amps = np.array([[1.0], [10.0]])
    X = range_fft(if_frames(cfg, ranges, amps, 0.0, np.random.default_rng(0)))
    alone = doppler_spread_hz(chest_profiles(cfg, r), b, cfg.frame_period_s)
    assert doppler_spread_hz(X, b, cfg.frame_period_s) == pytest.approx(alone)


@pytest.mark.parametrize(
    "depth_m, rate_hz", [(0.001, 0.50), (0.003, 0.35), (0.006, 0.25), (0.010, 0.20)]
)
def test_depth_of_clean_breathing(depth_m, rate_hz):
    # Whole cycles of a cosine and no low-pass, so the detrend takes
    # nothing off and 2 sqrt(2) std is exact; with lambda at fc it reads
    # 2.5 % high.
    cfg = ChirpConfig()
    t = np.arange(400) * cfg.frame_period_s
    r = 2.5 + depth_m / 2 * np.cos(2 * np.pi * rate_hz * t)
    X = chest_profiles(cfg, r)
    est = breath_depth_m(X, chest_bin(cfg, 2.5), cfg, lowpass_hz=None)
    assert est == pytest.approx(depth_m, rel=0.005)


def test_depth_through_a_slow_lean():
    # The 2 cm lean of test_slow_drift_does_not_take_the_peak is 10 times
    # the breath; the detrend has to take it off before the std.
    cfg = ChirpConfig()
    t = np.arange(400) * cfg.frame_period_s
    r = breathing_range_m(t, 2.5, 0.25, 0.002) + 0.02 * t / t[-1]
    X = chest_profiles(cfg, r)
    est = breath_depth_m(X, chest_bin(cfg, 2.5), cfg)
    assert est == pytest.approx(0.002, rel=0.05)


def test_depth_in_noise_needs_the_lowpass():
    # Noise adds its own phase variance and slips, so the depth reads
    # high. At this level (the one of test_lowpass_rescues_noisy_windows)
    # the raw phase puts a 3 mm breath at about 5.5 mm, deeper than a
    # person's 4 mm; with the auto cut the medians stay within 1.5x.
    cfg = ChirpConfig()
    t = np.arange(400) * cfg.frame_period_s
    b = chest_bin(cfg, 2.5)
    med = {}
    for depth_m in (0.003, 0.004):
        r = breathing_range_m(t, 2.5, 0.33, depth_m)
        est = [
            breath_depth_m(chest_profiles(cfg, r, 16.0, s), b, cfg) for s in range(20)
        ]
        med[depth_m] = np.median(est)
        assert depth_m < med[depth_m] < 1.5 * depth_m
    assert med[0.003] < med[0.004]


@pytest.mark.parametrize("rate_hz", [0.21, 0.37, 0.55])
def test_line_depth_of_clean_breathing(rate_hz):
    # Not whole cycles and a lean under the breath: the sine and the line
    # are fitted together, so neither takes from the other.
    cfg = ChirpConfig()
    t = np.arange(400) * cfg.frame_period_s
    r = breathing_range_m(t, 2.5, rate_hz, 0.004) + 0.01 * t / t[-1]
    X = chest_profiles(cfg, r)
    b = chest_bin(cfg, 2.5)
    est = breath_depth_m(X, b, cfg, lowpass_hz=None, line_hz=rate_hz)
    assert est == pytest.approx(0.004, rel=0.01)


def test_line_depth_rides_over_2pi_slips():
    # The four slips leave a 25 rad staircase under the 2 mm breath; the
    # std of the detrended phase takes it in and reads near 4 mm, the
    # fitted sine at the breathing rate stays within 10 %.
    cfg = ChirpConfig()
    X = four_slip_phase(cfg)
    std = breath_depth_m(X, 0, cfg, lowpass_hz=None)
    line = breath_depth_m(X, 0, cfg, lowpass_hz=None, line_hz=0.45)
    assert std > 0.0035
    assert line == pytest.approx(0.002, rel=0.1)


def test_picked_depth_takes_the_fit_below_the_split():
    # The 2 mm breath of the four-slip phase: the fit reads it, the std
    # (near 4 mm) would put it over the split.
    cfg = ChirpConfig()
    X = four_slip_phase(cfg)
    line = breath_depth_m(X, 0, cfg, lowpass_hz=None, line_hz=0.45)
    est = picked_depth_m(X, 0, cfg, 0.45, lowpass_hz=None)
    assert est == line
    assert picked_depth_m(X, 0, cfg, 0.45, split_m=1e-3, lowpass_hz=None) > 0.0035


def test_picked_depth_reads_deep_and_shallow_breaths_in_noise():
    # At this noise a deep breath slips about 8 times in the window and
    # the fit reads it near 0.77 of its depth, while the std reads a
    # shallow one 1.25 deep; picking by size gets both within 10 %.
    cfg = ChirpConfig()
    t = np.arange(400) * cfg.frame_period_s
    b = chest_bin(cfg, 2.5)
    for depth_m, rate_hz, wrong in [(0.008, 0.3, "line"), (0.002, 0.45, "std")]:
        r = breathing_range_m(t, 2.5, rate_hz, depth_m)
        X = [chest_profiles(cfg, r, 16.0, s) for s in range(20)]
        picked = np.median([picked_depth_m(x, b, cfg, rate_hz) for x in X])
        line_hz = rate_hz if wrong == "line" else None
        other = np.median([breath_depth_m(x, b, cfg, line_hz=line_hz) for x in X])
        assert picked == pytest.approx(depth_m, rel=0.1)
        assert abs(other / depth_m - 1) > 0.15


def phase_profile(phase_rad):
    return np.exp(1j * phase_rad)[:, None]


@pytest.mark.parametrize("rate_hz", [0.21, 0.33, 0.55])
@pytest.mark.parametrize("start_rad", [0.0, 1.3, 4.0])
def test_counted_rate_of_steady_breathing(rate_hz, start_rad):
    t = np.arange(400) * 0.05
    X = phase_profile(8 * np.sin(2 * np.pi * rate_hz * t + start_rad))
    assert counted_rate_hz(X, 0, 0.05) == pytest.approx(rate_hz, abs=0.007)


def test_counted_rate_follows_breaths_of_unequal_length():
    # one deep 6 s breath among five shallow 2.8 s ones: 6 breaths in 20 s.
    # The deep one owns the spectrum and takes the peak below 0.2 Hz.
    t = np.arange(400) * 0.05
    starts_s = np.array([0, 2.8, 5.6, 11.6, 14.4, 17.2, 20.0])
    breaths = np.interp(t, starts_s, np.arange(7))
    depth_rad = np.array([4, 4, 14, 4, 4, 4])[np.minimum(breaths.astype(int), 5)]
    X = phase_profile(depth_rad / 2 * (1 - np.cos(2 * np.pi * breaths)))
    assert breathing_rate_hz(X, 0, 0.05) < 0.2
    assert counted_rate_hz(X, 0, 0.05) == pytest.approx(0.3, abs=1 / 60)


def test_counted_rate_ignores_a_ripple_on_the_breath():
    # the 0.8 Hz ripple is inside the band-pass and curves the phase more
    # than the breath does, so it adds small turns at the ends of the breath
    t = np.arange(400) * 0.05
    breath = 8 * np.sin(2 * np.pi * 0.25 * t)
    X = phase_profile(breath + 1.2 * np.sin(2 * np.pi * 0.8 * t))
    assert counted_rate_hz(X, 0, 0.05) == pytest.approx(0.25, abs=1 / 60)


def test_counted_rate_on_irregular_chest_through_the_radar():
    cfg = ChirpConfig()
    t = np.arange(400) * cfg.frame_period_s
    err_bpm = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        r, rate_hz = irregular_breathing(t, 2.5, 0.3, 0.006, 0.24, 0.3, 1.0, rng)
        X = chest_profiles(cfg, r, noise_std=0.5, seed=seed)
        est = counted_rate_hz(X, chest_bin(cfg, 2.5), cfg.frame_period_s)
        err_bpm.append(60 * abs(est - rate_hz))
    assert np.sum(np.array(err_bpm) <= 1) >= 18


def test_counted_rate_is_nan_without_two_turns():
    # half a breath in the window: a ramp with one bend
    t = np.arange(100) * 0.05
    X = phase_profile(3 * np.sin(2 * np.pi * 0.05 * t))
    assert np.isnan(counted_rate_hz(X, 0, 0.05))
