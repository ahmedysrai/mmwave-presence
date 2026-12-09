# How it works

## The problem

A radar on one side of a wall should say whether someone is in the room
on the other side, from the breathing of a person who sits or lies
still. Two things in a home also move: a pet, which breathes the same
way on a smaller scale, and a ceiling fan, which moves a lot. A simple
motion detector fires on both. The project builds the signal chain that
finds the moving thing and names it person, pet or fan, and measures
how well each step does on simulated 60 GHz FMCW data.

## The chain

One window is 20 s of chirps at 20 Hz (400 chirps, one per frame).

1. IF signal: `sim.if_frames` turns target ranges and amplitudes into
   complex baseband samples for each chirp, plus white noise.
2. Range FFT: `rangeproc.range_fft`, Hann window over the 256 samples of
   a chirp. One bin is 4.9 cm.
3. Static removal: `rangeproc.remove_static` takes the mean over the
   window off every range bin. The wall and furniture go; what is left
   in a breathing person's bin is the part of the chest return that
   changes as the chest moves.
4. Detection: `cfar.motion_cfar`, cell-averaging CFAR over range on the
   power left after step 3, beyond 0.5 m, set for 1 % false alarms per
   empty window.
5. Features of the strongest moving bin: Doppler spread
   (`vitals.doppler_spread_hz`), breath depth and rate from the
   unwrapped phase (`vitals.breath_depth_m`, `vitals.breathing_rate_hz`),
   the low-band score (`doppler.low_band_score`), peak to median energy
   over range, and optionally a range-compensated strength
   (`rangeproc.moving_rcs`).
6. Decision: a window CFAR does not flag is empty. A flagged window goes
   to a softmax over person, pet and fan (`classify.fit_softmax`).

The baseline kept next to it is the crude detector from the first day:
the largest motion energy over range against a fixed threshold, the
largest seen in 100 empty rooms.

## Why each step is done this way

**Phase, not amplitude, carries the breathing.** At 60 GHz the
wavelength is about 5 mm, so a chest that moves 4 mm changes the
two-way path by 8 mm and the bin's phase by about 10 rad, while the
range moves by a tenth of a bin. The amplitude hardly changes. The
phase of the chest bin over slow time is

$$\phi(t) = \frac{4 \pi}{\lambda} R(t),$$

with $\lambda$ taken at the chirp's mean frequency, not its start:
the phase of a bin follows the centre of the sweep (NOTES.md,
2026-11-19). A 3 GHz sweep from 60 GHz moves it by 2.5 %, which is
2.5 % on every depth.

**Static removal before anything else.** The wall is 5 to 17 times nearer
than a person and has a far larger RCS, so its return dwarfs the
chest. It does not move, so the mean over the window removes it
exactly here (in practice only as well as the wall holds still).

**CFAR, not a fixed threshold.** A fixed energy threshold is right only
at the noise level it was set at. At three times that noise it fired on
every empty room, while CFAR, which sets each bin's threshold from the
bins around it, fired on none. The threshold factor comes from the F
distribution with $2L$ and $2LN$ degrees of freedom, since each bin is
an average of $L$ = 399 looks (one frame is lost to the mean) and the
training cells are averaged too. The per-window false alarm rate is
split evenly over the range bins beyond 0.5 m, which keeps the wall
and antenna leakage out.

**The low-band score against fans.** A fan blade flashes as it crosses
the line of sight, and at 20 Hz frames those flashes alias over the
whole $\pm 10$ Hz Doppler span. Breathing stays under about 4 Hz. So
the power below 4 Hz, less the flat floor measured above it, is near
zero for a fan and for noise and large for breathing. Dividing by the
scatter of that floor in the same bin and its neighbours makes it a
score with no units that keeps one empty-room threshold at every noise
level.

**Low-pass before unwrapping.** Unwrapping assumes the phase moves less
than $\pi$ between frames; a deep breath turns about 1.1 rad per frame,
so noise can push a step over and slip the phase by $2\pi$. Filtering
the bin first stops most slips. The cut is set per window at 1.5 times
the bin's Doppler spread, clipped to 1.5 to 4 Hz, because a pet does
better with a narrow cut and a deep human breath needs a wide one.

**A softmax behind the gate, not a four-class model.** A softmax over
empty, person, pet and fan balances the classes and nothing else, so it
cannot promise a false alarm rate for empty rooms. CFAR can. The
classifier only has to name what CFAR finds, and its features are
chosen so that they do not scale with the noise level, so one model
serves every noise level without being told which one it is on.

**RCS from range-compensated power.** Range alone spreads the received
power by 21 dB over 1.5 to 5 m, which hides the 10 dB between the
default person and pet. Scaling the strongest moving bin's power above
the median back by $R^4$ and the wall loss gives an RCS estimate.
It reads about 1 dB low, from the power breathing leaves at zero
Doppler ($J_0^2$ of the phase swing) and the Hann scalloping loss.

## What is simulated, and where it flatters the method

Everything is simulated. The radar settings are an assumed
configuration inside the TI IWR6843 limits (datasheet SWRS219F, device
comparison table: 60 to 64 GHz, 10 MHz maximum IF, 12.5 Msps maximum
complex sampling): 60 MHz/us slope, 256 samples at 5 Msps, one chirp
per 50 ms frame, one receive channel.

The generator assumes:

- Every target is a point, or for the fan a few line segments. A real
  body spreads over several range bins and several parts of it move
  differently; here all the breathing lands in one bin.
- Breathing is a pure sine at a fixed rate, with no heartbeat, no drift
  in rate or depth, no sighs and no body movement. Real breathing is
  less regular, so rate and depth would scatter more than they do here.
- The wall is a static point at 0.3 m with 10 m^2 RCS and a flat 3 dB
  one-way loss. There is no multipath between the wall and the target,
  no reverberation inside the wall, and nothing else in the room, so
  static removal is perfect. The loss is an assumption; thicker or wetter
  walls lose more, and multipath puts ghost copies of the person at other
  ranges.
- Noise is white and Gaussian. There is no phase noise, no leakage from
  the transmitter, no curtains or plants moving in a draught.
- Each window holds one target or none.
- Person and pet are drawn from uniform ranges of rate, depth and RCS
  that the project chose. With the default split ranges, depth and rate
  separate the two by construction; `--overlap` and `--rcs-overlap` make
  the ranges meet, and the person/pet numbers worth quoting come from
  those. The training and test windows come from the same generator on
  different seeds, so a held-out result measures noise and draw
  variation, not a mismatch between the model and real rooms.

Which numbers have a source:

- Person RCS: Schubert, Kunert, Menzel, Fortuny-Guasch and Chareau,
  "Human RCS Measurements and Dummy Requirements for the Assessment of
  Radar Based Active Pedestrian Safety Systems", IRS 2013, measured
  -5.9 to -7.4 dBsm averaged over aspect at 76-81 GHz and -3.6 to
  -5.2 dBsm at 23-28 GHz, with single aspects from -16 to +1 dBsm at
  76-81 GHz. The scene's -10 to 0 dBsm holds the averages. The default
  0.5 m^2 (-3 dBsm) is about 3 dB above them, so every table on the
  default scene is about 3 dB kinder to the person than a measured
  average would be. Those were standing adults seen whole; a seated or
  lying person behind a wall, and the share of the return that moves
  with breathing, were not measured.
- Pet RCS (0.05 m^2 default, -20 to -5 dBsm overlapping), pet and person
  breathing ranges, wall loss, and fan blade RCS (0.02 m^2 per segment
  averaged over a turn) are assumptions with no measurement behind them.
  The blade RCS is the weakest of these, and it sets how many fans the
  energy detector passes.
