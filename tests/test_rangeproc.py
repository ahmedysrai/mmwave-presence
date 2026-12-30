import numpy as np
import pytest

from mmpresence.fmcw import C_MPS, range_resolution_m
from mmpresence.rangeproc import (
    average_chirps,
    motion_energy,
    moving_rcs,
    range_axis_m,
    range_fft,
)
from mmpresence.sim import (
    ChirpConfig,
    breathing_range_m,
    chirp_times_s,
    if_frames,
    two_way_amplitude,
)


@pytest.fixture
def rng():
    return np.random.default_rng(3)


def test_on_bin_tone_has_its_amplitude():
    cfg = ChirpConfig()
    r = 50 * range_resolution_m(cfg.bandwidth_hz)
    x = if_frames(cfg, [[r]], 0.3, 0.0, np.random.default_rng(0))
    X = range_fft(x)
    assert np.argmax(np.abs(X[0])) == 50
    assert abs(X[0, 50]) == pytest.approx(0.3, rel=1e-9)
    assert range_axis_m(cfg)[50] == pytest.approx(r)


def test_static_target_leaves_no_motion_energy():
    cfg = ChirpConfig()
    x = if_frames(cfg, np.full((1, 100), 2.3), 1.0, 0.0, np.random.default_rng(0))
    assert motion_energy(range_fft(x), cfg) < 1e-20


def test_breathing_target_shows_motion_energy_at_its_range(rng):
    cfg = ChirpConfig()
    t = np.arange(400) * cfg.frame_period_s
    r = breathing_range_m(t, 2.5, 0.25, 0.008)
    X = range_fft(if_frames(cfg, r[None, :], 1.0, 0.0, rng))
    p_moving = np.mean(np.abs(X - X.mean(axis=0)) ** 2, axis=0)
    bin_m = range_resolution_m(cfg.bandwidth_hz)
    assert abs(range_axis_m(cfg)[np.argmax(p_moving)] - 2.5) < bin_m


def test_moving_fraction_follows_bessel_j0():
    # Sinusoidal phase beta sin(wt) leaves J0(beta)^2 of the power static.
    # The range bin's phase follows the chirp's mean frequency, not fc:
    # 60 GHz + 0.5 * 255 samples * 12 MHz/sample = 61.53 GHz. For 1 mm
    # peak-to-peak, beta = 4 pi 0.5 mm * 61.53 GHz / c = 1.2896 rad and
    # J0(beta) = 0.6255 (with fc alone it would be 0.6421, which fails).
    cfg = ChirpConfig()
    t = np.arange(400) * cfg.frame_period_s  # 5 whole breaths at 0.25 Hz
    r = breathing_range_m(t, 50 * range_resolution_m(cfg.bandwidth_hz), 0.25, 1e-3)
    X = range_fft(if_frames(cfg, r[None, :], 1.0, 0.0, np.random.default_rng(0)))
    fraction = motion_energy(X, cfg) / np.mean(np.abs(X[:, 50]) ** 2)
    assert fraction == pytest.approx(1 - 0.6255**2, abs=2e-4)


def _whole_cycle_target(cfg, bin_index, n_frames=400, cycles=2):
    # range creeps out by `cycles` half wavelengths over the window, so the
    # bin phase turns through whole cycles and none of the power is static
    lam_m = C_MPS / (cfg.fc_hz + cfg.bandwidth_hz / 2)
    r0 = bin_index * range_resolution_m(cfg.bandwidth_hz)
    return r0 + cycles * lam_m / 2 * np.arange(n_frames) / n_frames


@pytest.mark.parametrize("bin_index", [40, 70])
def test_moving_rcs_undoes_range_and_wall(bin_index):
    cfg = ChirpConfig()
    r = _whole_cycle_target(cfg, bin_index)
    a = two_way_amplitude(r, 0.5, wall_loss_db=3.0)
    X = range_fft(if_frames(cfg, r[None, :], a, 0.0, np.random.default_rng(0)))
    r_m, rcs_m2 = moving_rcs(X, cfg, wall_loss_db=3.0)
    assert abs(r_m - r[0]) < range_resolution_m(cfg.bandwidth_hz)
    assert 10 * np.log10(rcs_m2 / 0.5) == pytest.approx(0.0, abs=0.1)


def test_moving_rcs_takes_the_noise_floor_off(rng):
    # noise per bin after the Hann range FFT is noise_std^2 / 170, so the
    # target bin holds about 2.7x the noise
    cfg = ChirpConfig()
    r = _whole_cycle_target(cfg, 60)
    a = two_way_amplitude(r, 0.5)
    noise_std = 8.0 * a[0]
    rcs = [
        moving_rcs(range_fft(if_frames(cfg, r[None, :], a, noise_std, rng)), cfg)[1]
        for _ in range(20)
    ]
    assert 10 * np.log10(np.median(rcs) / 0.5) == pytest.approx(0.0, abs=0.3)


def test_moving_rcs_is_zero_without_motion():
    cfg = ChirpConfig()
    x = if_frames(cfg, np.full((1, 100), 2.3), 1.0, 0.0, np.random.default_rng(0))
    assert moving_rcs(range_fft(x), cfg)[1] < 1e-20


def test_averaging_chirps_divides_the_noise_power(rng):
    cfg = ChirpConfig(chirps_per_frame=8)
    x = if_frames(cfg, np.full((1, 1600), 3.0), 0.0, 0.4, rng)
    y = average_chirps(x, 8)
    assert y.shape == (200, cfg.n_samples)
    assert np.mean(np.abs(y) ** 2) == pytest.approx(0.4**2 / 8, rel=0.03)


def test_averaging_chirps_keeps_a_breathing_chest():
    cfg = ChirpConfig(chirps_per_frame=16)
    r = breathing_range_m(chirp_times_s(cfg, 400), 2.5, 0.33, 0.010)
    x = if_frames(cfg, r[None, :], 1.0, 0.0, np.random.default_rng(0))
    e_mean = motion_energy(range_fft(average_chirps(x, 16)), cfg)
    e_first = motion_energy(range_fft(x[::16]), cfg)
    assert e_mean == pytest.approx(e_first, rel=1e-3)


@pytest.mark.parametrize("v_mps", [1.0, 2.5, 6.0])
def test_averaging_chirps_fades_a_fast_target(v_mps):
    # x = 2 pi v T / lambda at the chirp's mean frequency; with 8 chirps of
    # 60 us the first null is at lambda / (2 * 8 * 60 us) = 5.08 m/s
    cfg = ChirpConfig(chirps_per_frame=8)
    r = 50 * range_resolution_m(cfg.bandwidth_hz) + v_mps * chirp_times_s(cfg, 1)
    x = if_frames(cfg, r[None, :], 1.0, 0.0, np.random.default_rng(0))
    got = np.abs(range_fft(average_chirps(x, 8))[0, 50])
    lam_m = C_MPS / (cfg.fc_hz + cfg.bandwidth_hz / 2)
    phase = 2 * np.pi * v_mps * cfg.chirp_period_s / lam_m
    want = abs(np.sin(8 * phase) / (8 * np.sin(phase)))
    assert got == pytest.approx(want, abs=0.01)


def test_average_chirps_rejects_a_part_frame():
    with pytest.raises(ValueError, match="do not fill"):
        average_chirps(np.zeros((10, 4)), 4)
