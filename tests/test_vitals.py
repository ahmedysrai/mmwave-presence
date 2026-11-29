import numpy as np
import pytest

from mmpresence.fmcw import C_MPS, range_resolution_m
from mmpresence.rangeproc import range_fft
from mmpresence.sim import ChirpConfig, breathing_range_m, if_frames
from mmpresence.vitals import breathing_rate_hz, chest_phase_rad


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
