"""Breathing rate from the slow-time phase of one range bin.

Chest motion of a few mm moves the echo by a fraction of a 4.9 cm range
bin, so the bin's amplitude hardly changes, but its phase turns by
4 pi dR / lambda: about 21 rad for 8 mm at 60 GHz. The breathing rate is
the main spectral line of that phase after unwrapping, or, for breaths
of unequal length, the number of them over the time they took.

The phase is taken from the raw profile, without remove_static: taking off
the slow-time mean of a signal whose phase swings by many radians would
bend the phase, not remove clutter. A strong static return in the same bin
would bend it too; that case is not handled here.

How far the chest bin spreads in Doppler depends on the breath: the phase
swing beta times the rate, plus the rate (Carson's rule), so from about
0.8 Hz for a 1 mm pet breath to 4.6 Hz for a 10 mm person breath. A fixed
low-pass cut is either too wide for the pet or too narrow for the person
(NOTES 11-30); lowpass_hz="auto" sets it from the measured spread.
"""

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfiltfilt

from mmpresence.fmcw import C_MPS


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


def doppler_spread_hz(profiles, bin_idx, frame_period_s, fraction=0.95, floor_hz=6.0):
    """|f_d| below which `fraction` of the bin's moving power lies, in Hz.

    The slow-time mean is taken off first (wall, and the 0 Hz line of a
    small swing), then the Hann power spectrum is folded onto |f_d|. The
    mean power at |f_d| >= floor_hz is the noise floor and comes off every
    bin, the same flat floor as doppler.low_band_excess. Returns inf when
    nothing is left above the floor. With slips in the unwrapped phase this
    still works, since it never unwraps.
    """
    x = profiles[:, bin_idx]
    x = x - x.mean()
    n = len(x)
    power = np.abs(np.fft.fft(x * np.hanning(n))) ** 2
    f_hz = np.abs(np.fft.fftfreq(n, frame_period_s))
    order = np.argsort(f_hz, kind="stable")
    f_hz, excess = f_hz[order], power[order] - power[f_hz >= floor_hz].mean()
    below = f_hz < floor_hz
    cum = np.cumsum(excess[below])
    if cum[-1] <= 0:
        return np.inf
    return f_hz[below][np.argmax(cum >= fraction * cum[-1])]


def auto_lowpass_hz(
    profiles, bin_idx, frame_period_s, margin=1.5, lo_hz=1.5, hi_hz=4.0
):
    """Low-pass cut for chest_phase_rad from the bin's own Doppler spread.

    margin times doppler_spread_hz, kept between lo_hz and hi_hz. The
    Butterworth is already 3 dB down at its cut, hence the margin. hi_hz
    keeps the deepest simulated breath (4.3 Hz at 95 %) almost whole; lo_hz
    stops a noisy spread estimate from cutting into a pet's breath. The
    three numbers were picked on the breathing_rate.py windows and checked
    on other seeds (NOTES 12-01).
    """
    spread = doppler_spread_hz(profiles, bin_idx, frame_period_s)
    return float(np.clip(margin * spread, lo_hz, hi_hz))


def breathing_rate_hz(
    profiles,
    bin_idx,
    frame_period_s,
    band_hz=(0.1, 0.7),
    n_fft=8192,
    lowpass_hz=None,
    phase_steps=False,
):
    """Peak of the phase spectrum of one range bin inside band_hz.

    The phase has a straight line taken off (slow drift of the person or of
    the radar's own phase), then a Hann window and an n_fft point FFT; the
    zero padding only interpolates the spectrum, the resolution is still
    1 / window length (0.05 Hz for 20 s). The default band covers 6 to 42
    breaths per minute, which takes in a resting adult and a cat.
    lowpass_hz is passed on to chest_phase_rad; "auto" takes it from
    auto_lowpass_hz.

    With phase_steps, the spectrum is taken of the frame to frame phase
    step (np.diff, mean removed) instead of the phase. When noise slips
    the unwrapped phase by 2 pi a few times in the window, the phase gains
    a staircase whose spectrum falls as 1/f and takes the peak at the
    bottom of band_hz; in the steps each slip is one spike, which spreads
    flat over frequency, and the breathing line stands above it (NOTES
    12-14). The spikes still add to the spectrum at the line and can pull
    the peak by up to about half the 1 / window resolution. The step
    spectrum is the phase spectrum times 2 sin(pi f frame_period_s),
    about proportional to f in band; on a clean 20 s line that does not
    move the peak.
    """
    if lowpass_hz == "auto":
        lowpass_hz = auto_lowpass_hz(profiles, bin_idx, frame_period_s)
    phi = chest_phase_rad(profiles, bin_idx, frame_period_s, lowpass_hz)
    if phase_steps:
        phi = np.diff(phi)
        phi = phi - phi.mean()
    else:
        k = np.arange(len(phi))
        phi = phi - np.polyval(np.polyfit(k, phi, 1), k)
    n = len(phi)
    spec = np.abs(np.fft.rfft(phi * np.hanning(n), n_fft))
    f_hz = np.fft.rfftfreq(n_fft, frame_period_s)
    inside = (f_hz >= band_hz[0]) & (f_hz <= band_hz[1])
    return f_hz[inside][np.argmax(spec[inside])]


def counted_rate_hz(
    profiles,
    bin_idx,
    frame_period_s,
    band_hz=(0.1, 1.0),
    turn_frac=0.2,
    lowpass_hz="auto",
):
    """Breathing rate from counting breaths in the phase of one range bin.

    The spectral peak of breathing_rate_hz needs breaths of equal length.
    When period and depth change from breath to breath the spectrum is a
    hump and its top is not the mean rate (NOTES 12-26). Here the turning
    points of the phase, end of inhale and end of exhale, are found and
    the rate is half breaths between the first and the last of them over
    the time between them. The parts of a breath before the first and
    after the last turn are left out, which takes them to run at the mean
    rate of the rest.

    The phase has a straight line taken off and goes through a 2nd order
    Butterworth band-pass over band_hz, forwards and backwards. The lower
    edge flattens the staircase that 2 pi slips leave, the upper
    one the noise that would add turns. A turn counts once the phase has
    come back from it by turn_frac of the swing, 2 sqrt(2) times the
    std, so a breath much shallower than the rest is not counted. band_hz and turn_frac were picked on
    the default breathing_rate.py windows (NOTES 12-27). lowpass_hz is as
    in breathing_rate_hz.

    Returns nan with fewer than two turns.
    """
    if lowpass_hz == "auto":
        lowpass_hz = auto_lowpass_hz(profiles, bin_idx, frame_period_s)
    phi = chest_phase_rad(profiles, bin_idx, frame_period_s, lowpass_hz)
    k = np.arange(len(phi))
    phi = phi - np.polyval(np.polyfit(k, phi, 1), k)
    sos = butter(2, band_hz, "bandpass", fs=1 / frame_period_s, output="sos")
    phi = sosfiltfilt(sos, phi)
    turns = _turning_points(phi, turn_frac * 2 * np.sqrt(2) * phi.std())
    if len(turns) < 2:
        return np.nan
    return (len(turns) - 1) / 2 / ((turns[-1] - turns[0]) * frame_period_s)


def _turning_points(x, back):
    """Indices of alternating maxima and minima that x comes back from by
    more than `back`. The first sample is never one."""
    turns = []
    hi = lo = 0
    rising = None  # not known until x has moved by `back`
    for i in range(1, len(x)):
        if x[i] > x[hi]:
            hi = i
        if x[i] < x[lo]:
            lo = i
        if rising is not False and x[i] < x[hi] - back:
            turns.append(hi)
            rising, lo = False, i
        elif rising is not True and x[i] > x[lo] + back:
            turns.append(lo)
            rising, hi = True, i
    return [i for i in turns if i > 0]


def phase_slips(
    profiles, bin_idx, frame_period_s, lowpass_hz="auto", med_frames=11, span=5
):
    """How many times the unwrapped phase of one bin slips by a turn.

    A slip is where noise near a dip in the bin's amplitude carries the
    phase once round, so np.unwrap adds a step of about 2 pi that the
    chest never made. After the low-pass the turn is spread over a few
    frames, each step under pi, so no single step gives it away (NOTES
    12-14). Here each frame to frame step has its running median over
    med_frames taken off, which a breath barely changes (a median keeps
    a monotone run as it is and only clips the turning points of the
    step), and the rest is summed over span frames. A stretch where that
    sum is over pi counts as one slip.

    med_frames of 11 is 0.55 s at 20 Hz, a quarter of the fastest breath
    in the default band, and three smeared frames are still a minority
    in it. Heavy noise adds events of its own; for the classifier that is
    the same message, that the phase of the bin is not clean.
    lowpass_hz is as in breathing_rate_hz. The auto cut stops at 4 Hz,
    and the deepest fast breaths spread past it (10 mm at 0.5 Hz to about
    6 Hz); the filter then makes one slip of its own.
    """
    if lowpass_hz == "auto":
        lowpass_hz = auto_lowpass_hz(profiles, bin_idx, frame_period_s)
    steps = np.diff(chest_phase_rad(profiles, bin_idx, frame_period_s, lowpass_hz))
    rest = steps - median_filter(steps, med_frames, mode="nearest")
    over = np.abs(np.convolve(rest, np.ones(span), mode="same")) > np.pi
    return int(over[0] + np.count_nonzero(over[1:] & ~over[:-1]))


def breath_depth_m(profiles, bin_idx, cfg, lowpass_hz="auto", line_hz=None):
    """Peak-to-peak chest motion from the swing of the bin's phase, in m.

    The phase turns by 4 pi dR / lambda, with lambda at the chirp mean
    frequency (NOTES 11-19). After the same straight-line detrend as
    breathing_rate_hz, the depth is taken as 2 sqrt(2) times the phase
    std, which is the peak to peak of a sine, rather than np.ptp, so one
    noisy frame does not set it. A 2 pi slip left in the unwrapped phase
    adds a step and reads as a deeper breath, and noise adds its own
    phase variance. The detrend also takes off the part of the breath
    that lines up with a ramp: up to 2 % for four cycles in the window.

    With line_hz (the breathing rate, from breathing_rate_hz) the swing is
    instead twice the amplitude of a sine at line_hz, fitted by least
    squares together with the straight line. Slips and noise spread over
    every frequency and only the part at line_hz gets into the fit, so
    a far pet whose phase slips a few times reads close to its depth
    where the std reads it 1.5 to 2 times deep (NOTES 12-18). The fit
    takes only the fundamental: a breath with harmonics reads shallow by
    their share, and a wrong line_hz reads shallow too.
    """
    if lowpass_hz == "auto":
        lowpass_hz = auto_lowpass_hz(profiles, bin_idx, cfg.frame_period_s)
    phi = chest_phase_rad(profiles, bin_idx, cfg.frame_period_s, lowpass_hz)
    lam_m = C_MPS / (cfg.fc_hz + cfg.bandwidth_hz / 2)
    k = np.arange(len(phi))
    if line_hz is not None:
        w = 2 * np.pi * line_hz * cfg.frame_period_s * k
        basis = np.column_stack([np.cos(w), np.sin(w), k, np.ones_like(w)])
        c = np.linalg.lstsq(basis, phi, rcond=None)[0]
        return 2 * np.hypot(c[0], c[1]) * lam_m / (4 * np.pi)
    phi = phi - np.polyval(np.polyfit(k, phi, 1), k)
    return 2 * np.sqrt(2) * phi.std() * lam_m / (4 * np.pi)


def picked_depth_m(profiles, bin_idx, cfg, line_hz, split_m=3.5e-3, lowpass_hz="auto"):
    """Fitted-sine depth for a shallow breath, std depth for a deep one, in m.

    The two depths of breath_depth_m fail on opposite ends. A slip adds a
    2 pi step whatever the breath, which doubles the std of a 1 mm swing
    (2.5 rad) and barely moves a 10 mm one (25 rad), so the std reads
    shallow far pets 1.5 to 2 times deep. A deep breath turns the phase by
    about 1 rad a frame at its fastest, and there noise makes np.unwrap
    drop turns against the motion, which takes from the swing at the rate
    itself; the fit reads deep people with slips at 0.7 to 0.85 of their
    depth (NOTES 12-18). So the fit is read first, and above split_m the
    std is returned instead. 3.5 mm sits in the middle of a flat top
    from 3 to 4 mm on the breath_depth.py windows (NOTES 12-21).
    """
    if lowpass_hz == "auto":
        lowpass_hz = auto_lowpass_hz(profiles, bin_idx, cfg.frame_period_s)
    line = breath_depth_m(profiles, bin_idx, cfg, lowpass_hz, line_hz=line_hz)
    if line < split_m:
        return line
    return breath_depth_m(profiles, bin_idx, cfg, lowpass_hz)
