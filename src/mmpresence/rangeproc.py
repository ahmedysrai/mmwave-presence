"""Range processing over a stack of chirps."""

import numpy as np

from mmpresence.fmcw import range_resolution_m


def average_chirps(chirps, chirps_per_frame):
    """Coherent mean of the chirps in each frame.

    chirps: (n_frames * chirps_per_frame, n_samples) in time order. Returns
    (n_frames, n_samples). White noise power falls by chirps_per_frame. A
    target keeps its amplitude only while its phase holds still over the
    frame: at radial speed v the mean of N chirps T apart scales it by
    |sin(N x) / (N sin(x))| with x = 2 pi v T / lambda. A breathing chest
    (10 mm/s) loses nothing; a fan blade at several m/s can lose most of
    its echo.
    """
    n_chirps, n_samples = chirps.shape
    if n_chirps % chirps_per_frame:
        raise ValueError(f"{n_chirps} chirps do not fill frames of {chirps_per_frame}")
    return chirps.reshape(-1, chirps_per_frame, n_samples).mean(axis=1)


def range_fft(frames):
    """Hann-windowed range FFT of each chirp.

    frames: complex (n_frames, n_samples). Returns complex
    (n_frames, n_samples) range profiles. Complex sampling means every bin
    is a positive beat frequency, so all n_samples bins are kept. Scaled by
    the window sum, so a tone of amplitude a centred on a bin gives |X| = a.
    """
    w = np.hanning(frames.shape[-1])
    return np.fft.fft(frames * w, axis=-1) / w.sum()


def range_axis_m(cfg):
    return np.arange(cfg.n_samples) * range_resolution_m(cfg.bandwidth_hz)


def remove_static(profiles):
    """Subtract the mean over slow time from every range bin.

    Takes out the wall, furniture and anything else that does not move over
    the window. A sitting person is mostly static too: only the part of the
    chest return that changes with breathing survives.
    """
    return profiles - profiles.mean(axis=0, keepdims=True)


def motion_energy(profiles, cfg, r_min_m=0.5):
    """Largest slow-time power over range bins beyond r_min_m.

    The crude presence feature: mean |X|^2 over frames after static removal,
    maximised over range. Bins nearer than r_min_m are skipped to keep the
    wall and the antenna leakage out.
    """
    p = np.mean(np.abs(remove_static(profiles)) ** 2, axis=0)
    return p[range_axis_m(cfg) >= r_min_m].max()


def moving_rcs(profiles, cfg, r_min_m=0.5, wall_loss_db=0.0):
    """Range and RCS-like strength of the strongest moving bin beyond r_min_m.

    Returns (range_m, rcs_m2). The moving power of that bin, less the
    median over the bins beyond r_min_m (mostly noise), is scaled back by
    R^4 and the wall loss both ways, on the scale of sim.two_way_amplitude:
    a target whose phase turns through whole cycles over the window comes
    out at its RCS. Breathing leaves J0(beta)^2 of the power static
    (beta = 2 pi depth / lambda), so a shallow breath reads low: 2.2 dB
    for 1 mm peak-to-peak, under 0.8 dB from 1.3 mm up. The Hann
    window loses up to 1.4 dB for a target between bins. Clipped at zero
    when the bin is no stronger than the median.
    """
    p = np.mean(np.abs(remove_static(profiles)) ** 2, axis=0)
    far = np.flatnonzero(range_axis_m(cfg) >= r_min_m)
    b = far[np.argmax(p[far])]
    r_m = range_axis_m(cfg)[b]
    excess = max(p[b] - np.median(p[far]), 0.0)
    return r_m, excess * r_m**4 * 10 ** (2 * wall_loss_db / 10)
