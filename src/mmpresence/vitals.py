"""Breathing rate from the slow-time phase of one range bin.

Chest motion of a few mm moves the echo by a fraction of a 4.9 cm range
bin, so the bin's amplitude hardly changes, but its phase turns by
4 pi dR / lambda: about 21 rad for 8 mm at 60 GHz. The breathing rate is
the main spectral line of that phase after unwrapping.

The phase is taken from the raw profile, without remove_static: taking off
the slow-time mean of a signal whose phase swings by many radians would
bend the phase, not remove clutter. A strong static return in the same bin
would bend it too; that case is not handled here.
"""

import numpy as np
from scipy.signal import butter, sosfiltfilt


def chest_phase_rad(profiles, bin_idx, frame_period_s=None, lowpass_hz=None):
    """Unwrapped slow-time phase of one range bin, (n_frames,) in radians.

    Unwrapping assumes the phase moves by less than pi between frames. For
    8 mm peak to peak at 0.33 Hz the phase swings +-10.3 rad and turns at
    up to 21 rad/s, about 1.1 rad per frame at 20 Hz, so the margin to pi
    is not large and noise can push a step past it.

    With lowpass_hz set, the complex series is first put through a 4th
    order Butterworth low-pass, run forwards and backwards so it adds no
    delay. The chest signal stays under about 4 Hz (NOTES 11-22) while
    white noise fills the whole +-1 / (2 frame_period_s) span, so the
    filter takes out most of the noise before the phase is read.
    """
    x = profiles[:, bin_idx]
    if lowpass_hz is not None:
        sos = butter(4, lowpass_hz, fs=1 / frame_period_s, output="sos")
        x = sosfiltfilt(sos, x)
    return np.unwrap(np.angle(x))


def breathing_rate_hz(
    profiles,
    bin_idx,
    frame_period_s,
    band_hz=(0.1, 0.7),
    n_fft=8192,
    lowpass_hz=None,
):
    """Peak of the phase spectrum of one range bin inside band_hz.

    The phase has a straight line taken off (slow drift of the person or of
    the radar's own phase), then a Hann window and an n_fft point FFT; the
    zero padding only interpolates the spectrum, the resolution is still
    1 / window length (0.05 Hz for 20 s). The default band covers 6 to 42
    breaths per minute, which takes in a resting adult and a cat.
    lowpass_hz is passed on to chest_phase_rad.
    """
    phi = chest_phase_rad(profiles, bin_idx, frame_period_s, lowpass_hz)
    n = len(phi)
    k = np.arange(n)
    phi = phi - np.polyval(np.polyfit(k, phi, 1), k)
    spec = np.abs(np.fft.rfft(phi * np.hanning(n), n_fft))
    f_hz = np.fft.rfftfreq(n_fft, frame_period_s)
    inside = (f_hz >= band_hz[0]) & (f_hz <= band_hz[1])
    return f_hz[inside][np.argmax(spec[inside])]
