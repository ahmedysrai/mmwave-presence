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

One window is 20 s of 50 ms frames, 400 of them.

1. IF signal: `sim.if_frames` turns target ranges and amplitudes into
   complex baseband samples for each chirp, plus white noise.
2. Chirp averaging: each frame starts with a burst of 16 chirps in 1 ms,
   and `rangeproc.average_chirps` takes their coherent mean.
3. Range FFT: `rangeproc.range_fft`, Hann window over the 256 samples of
   a chirp. One bin is 4.9 cm.
4. Static removal: `rangeproc.remove_static` takes the mean over the
   window off every range bin. The wall and furniture go; what is left
   in a breathing person's bin is the part of the chest return that
   changes as the chest moves.
5. Detection: `cfar.motion_cfar`, cell-averaging CFAR over range on the
   power left after step 4, beyond 0.5 m, set for 1 % false alarms per
   empty window.
6. Features of the strongest moving bin: Doppler spread
   (`vitals.doppler_spread_hz`), breath depth and rate from the
   unwrapped phase (`vitals.breath_depth_m`, `vitals.breathing_rate_hz`),
   the number of phase slips (`vitals.phase_slips`), the low-band score
   (`doppler.low_band_score`), peak to median energy over range, and
   optionally a range-compensated strength (`rangeproc.moving_rcs`).
7. Decision: a window CFAR does not flag is empty. A flagged window goes
   to a softmax on a Gaussian kernel over person, pet and fan
   (`classify.fit_kernel_softmax`).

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

**Sixteen chirps, averaged.** A chest moves 10 um at most in the 1 ms
the burst takes, so the mean leaves its echo alone and takes the noise
down by 4 in amplitude, which is what finds the weak pets and the far
people. A fan blade at several m/s loses most of its echo in the same
mean, so at noise 0.3 about 4 fans in 10 are not detected and the room
reads as empty. That costs a presence sensor nothing, which is why the
classifier averages 16 and not 4: with 4 the fans stay but fewer people
and pets are found (results below). `--chirps 4` or `--chirps 1` runs the
others.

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
the bin first makes that rarer: at noise 0.3 the rate is within 1 breath
a minute for 95 % of the pets CFAR flags, against 70 % unfiltered. The
cut is set per window at 1.5 times the bin's Doppler spread, clipped to
1.5 to 4 Hz, because a pet does better with a narrow cut and a deep
human breath needs a wide one.

**The rate from phase steps, with the slips counted.** The slips that are
left put $2\pi$ jumps in the phase, and their slow drift can outweigh a
shallow breath in its spectrum. The classifier therefore reads the rate
from the spectrum of the frame to frame phase step, where a slip is a
spike a few frames wide. The plain rate had been telling the model about
slips too, by dropping to the bottom of the band, so the slip count goes
in as a feature of its own. The two together beat the plain rate on the
hardest scene, on windows the choice was not made on (known limits, below).

**Counting breaths when the rate itself is wanted.** The spectral peak is
the right tool for a steady sine, but breaths of unequal length have no
single line. `vitals.counted_rate_hz` finds where the phase turns, at the
end of each inhale and exhale, and divides the breaths between the first
and last turn by the time between them. A 0.1 to 1 Hz band-pass comes
first, to flatten the staircase from slips and stop noise from adding
turns, and a turn has to be followed by a move of 0.2 of the swing to
count. The classifier does not use it.

**A softmax behind the gate, not a four-class model.** A softmax over
empty, person, pet and fan balances the classes and nothing else, so it
cannot promise a false alarm rate for empty rooms. CFAR can. The
classifier only has to name what CFAR finds, and its features are
chosen so that they do not scale with the noise level, so one model
serves every noise level without being told which one it is on.

**A kernel, not a weight per feature.** A linear softmax gives each
feature one weight, whatever the others say. A weak person has a low
low-band score and a wide spread, which is also what a fan looks like,
and the linear model calls many of them fans. With a Gaussian kernel the
scores depend on how near a window lies to each fitted one in all the
features together, so depth and rate can count differently for weak
returns. It is fitted by the same solver, with a width of 2 standard
deviations and a penalty picked by cross-validation on the fit windows
(NOTES.md, 2026-12-23). What it costs is the table of weights: there is
nothing in the fitted model to read. `--linear` brings the linear one
back.

**RCS from range-compensated power.** Range alone spreads the received
power by 21 dB over 1.5 to 5 m, which hides the 10 dB between the
default person and pet. Scaling the strongest moving bin's power above
the median back by $R^4$ and the wall loss gives an RCS estimate.
It reads about 1 dB low, from the power breathing leaves at zero
Doppler ($J_0^2$ of the phase swing) and the Hann scalloping loss. The
wall loss is taken as known; a wrong value shifts every estimate by the
same number of dB.

## What is simulated, and where it flatters the method

Every signal here comes from the simulator. The radar settings are an assumed
configuration inside the TI IWR6843 limits (datasheet SWRS219F, device
comparison table: 60 to 64 GHz, 10 MHz maximum IF, 12.5 Msps maximum
complex sampling; section 7.9 RF Specification: 250 MHz/us ramp rate):
60 MHz/us slope, 256 samples at 5 Msps, 50 ms frames of 16 chirps 60 us
apart (the gap between chirps is assumed too), one receive channel. `tests/test_sim.py` checks the defaults against all
four.

The generator assumes:

- Every target is a point, or for the fan a few line segments. A real
  body spreads over several range bins and several parts of it move
  differently; here all the breathing lands in one bin.
- Breathing is a pure sine at a fixed rate and depth unless a script is
  run with `--irregular`, which gives every breath its own period and
  depth with a spread measured on resting adults (coefficient of
  variation 0.24 and 0.30, Dellaca et al., PLoS ONE 10(3) e0116317,
  2015). Either way there is no heartbeat, no sigh, no pause and no body
  movement.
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
  average would be; `--person-rcs-db -6.6` runs it at the 76-81 GHz
  mean (results below). Those were standing adults seen whole; a seated or
  lying person behind a wall, and the share of the return that moves
  with breathing, were not measured.
- Pet RCS (0.05 m^2 default, -20 to -5 dBsm overlapping) stays an
  assumption: no measured dog or cat RCS at 60 or 77 GHz was found. The
  nearest measurement, Wang et al., "Method for Distinguishing Humans and
  Animals in Vital Signs Monitoring Using IR-UWB Radar", IJERPH 16(22)
  4462, 2019, compares breathing returns at 7.3 GHz and 1 m rather than
  RCS. Cats of 1 to 3.5 kg and rabbits returned much less than people,
  and dogs of 10 to 22 kg sometimes more. The scene's range fits a cat
  or small dog; a large dog would sit at its top or above it, where
  person and pet meet even more than in the overlap band.
- Pet and person breathing ranges, wall loss, and fan blade RCS (0.02 m^2
  per segment averaged over a turn) are assumptions with no measurement
  behind them. The blade RCS is the weakest of these, and it sets how
  many fans the energy detector passes.

## Results, and the command behind each

All counts are out of 100 windows per scene and noise level. The noise
level is the standard deviation of the white noise on each IF sample;
its scale is arbitrary, so read 0.1, 0.3, 1.0 and 3.0 as easy, harder,
hard and near the edge rather than as a distance or a wall. The
classifier averages 16 chirps per frame and its tables were rerun on
2026-12-31, when that became the default; `breathing_rate.py` and
`breath_depth.py` followed on 2027-01-01. The other scripts take one
chirp per frame, and their numbers are from 2026-12-22 unless dated
otherwise. With one chirp, a person at noise 1.0 is seen when nearer than
about 2.5 m and lost beyond 3.5 m (NOTES.md, 2026-11-19); with 16, CFAR
finds all 100 people of the default scene there, which go out to 5 m. The
classifier tables are counted on windows from seed offset 777, which none
of its weights were fitted on; the detection and breathing numbers use
the default seeds, with each threshold set on a validation seed and
counted on a separate test seed.

For detection, the baseline (motion energy against the largest of 100
empty rooms at the same noise level) passes 99 pets and 100 fans as
present at noise 0.1, and at noise 1.0 sees 51 people, 11 pets and 17
fans. `python experiments/energy_threshold.py` (default seeds, about
40 s). With the threshold learned at 1.0, the same check fires on all
100 empty rooms at 3.0; CFAR over range fires on none and still finds
12 people. `python experiments/cfar_range.py` (about 45 s).

Averaging several chirps at the start of each frame
(`rangeproc.average_chirps`) lifts what CFAR finds. Windows flagged, with
the same 100 windows per scene in every column:

| noise | people, 1 / 4 / 16 chirps | pets, 1 / 4 / 16 | fans, 1 / 4 / 16 |
|------:|--------------------------:|-----------------:|-----------------:|
| 0.3   | 100 / 100 / 100           | 46 / 84 / 100    | 99 / 99 / 59     |
| 1.0   | 48 / 87 / 100             | 7 / 22 / 57      | 10 / 26 / 4      |
| 3.0   | 10 / 33 / 63              | 2 / 1 / 13       | 0 / 1 / 2        |

A chest stands still over the 1 ms that 16 chirps take, so only the noise
averages out. A fan blade does not: when it lies across the line of sight
and returns the most, it moves at several m/s along it, its phase turns
within the burst, and the mean cancels most of its echo. Empty rooms stay
at 0 to 2 in 100. `python experiments/cfar_range.py --chirps 1 4 16`
(about 11 min).

The classifier, fitted again for each number of chirps, turns that into
right names. On the hardest scene, windows named right out of 100:

| noise | people, 1 / 4 / 16 chirps | pets, 1 / 4 / 16 | fans, 1 / 4 / 16 |
|------:|--------------------------:|-----------------:|-----------------:|
| 0.1   | 92 / 94 / 94              | 91 / 96 / 96     | 99 / 99 / 100    |
| 0.3   | 79 / 95 / 94              | 48 / 78 / 94     | 93 / 98 / 61     |
| 1.0   | 33 / 60 / 92              | 5 / 25 / 56      | 9 / 32 / 2       |

The fans lost at 16 chirps come out as empty, not as someone: 1 fan in
300 is named person or pet there, 2 with 4 chirps and 10 with one.
`python experiments/classifier.py --chirps 1 4 16 --overlap --rcs
--rcs-overlap` (about 6 min). The 16 column is the same run as the
hardest-scene table further down.

Against fans, the low-band score with `--pool 8` and its threshold at the 99th
percentile of 1000 empty rooms passes no fan at any noise level and
keeps 100 people at 0.1 and 49 at 1.0 (energy: 51). It fires on 2 of the
100 empty test rooms, where 1 is expected.
`python experiments/low_band.py --empty 1000 --quantile 0.99 --pool 8`
(about 2 min). The figure in the README, `figures/fan_spectrum.png`,
comes from `python experiments/fan_spectrum.py`.

The breathing rate, with the auto low-pass cut, is within 1 breath a
minute of the simulated rate on CFAR-flagged windows for 100 % of people at
0.1 and 0.3 and 99 % at 1.0; for pets it is 100, 95 and 78 %.
`python experiments/breathing_rate.py --trials 300 --seed-offset 777`
(about 2 min; the auto cut was tuned on the default seeds). This is the
plain rate. `--phase-steps` gives the one the classifier uses, which is
within 1 for 100 % at all three levels for people and 100, 100 and 94 %
for pets. All of it holds for steady breathing only.

With breaths that differ, counting them is much better than the peak.
Within 1 breath a minute on flagged windows, `python
experiments/breathing_rate.py --irregular --trials 300 --seed-offset 777`
(about 2 min; the counting was tuned on the default seeds):

| noise | people, peak | people, counted | pets, peak | pets, counted |
|------:|-------------:|----------------:|-----------:|--------------:|
| 0.1   | 54 %         | 97 %            | 40 %       | 97 %          |
| 0.3   | 55 %         | 97 %            | 36 %       | 88 %          |
| 1.0   | 51 %         | 91 %            | 31 %       | 64 %          |

CFAR flags all 300 windows in every row but the last for pets, which is
165. At noise 3.0 it still flags 199 of the people, and counting gets 66 %
of those. With one chirp per frame (`--chirps 1`) the counted columns are
97, 83 and 67 % for people and 75, 57 and 11 % for pets, out of fewer
windows. On steady breathing (the same command without `--irregular`) the
count and the peak are within 2 points of each other in all six cells.

The classifier, gated by CFAR, on the default scene:

| noise | empty right | people right | pets right | fans right |
|------:|------------:|-------------:|-----------:|-----------:|
| 0.1   | 99          | 100          | 100        | 99         |
| 0.3   | 99          | 100          | 100        | 60         |
| 1.0   | 99          | 98           | 49         | 3          |

`python experiments/classifier.py` (about 5 min). Nearly all the misses
are CFAR's, and come out as empty: 39 fans at 0.3, and 97 fans and 49 pets
at 1.0. The energy baseline on the same windows calls every pet and fan it
sees present. On this scene person and pet breathing do not overlap, so
the person and pet columns are kinder than they should be.

The table to quote for person against pet is the hardest scene, where
breathing and RCS both overlap:

| noise | people right | read as pet | pets right | read as person | fans right |
|------:|-------------:|------------:|-----------:|---------------:|-----------:|
| 0.1   | 94           | 6           | 96         | 4              | 100        |
| 0.3   | 94           | 6           | 94         | 5              | 61         |
| 1.0   | 92           | 3           | 56         | 3              | 2          |

`python experiments/classifier.py --overlap --rcs --rcs-overlap`
(about 5 min). Adding `--by-rcs` splits the person and pet rows by
the RCS each window was given: at 0.1 all 10 people and pets taken for
each other were drawn in the -10 to -5 dBsm band the two ranges share, and
outside it all 51 people and 71 pets are right. With `--plot` as well, the
script draws the matrices to
`figures/confusion_overlap_rcs_rcs-overlap.png` and the split by RCS to
`figures/by_rcs_overlap_rcs_rcs-overlap.png`; `--plot` alone on the
default scene gives `figures/confusion.png`.

On 3000 empty windows per noise level the gated classifier raises 33
alarms: 1.10 %, with a 95 % interval of 0.76 to 1.54 %, against the
1 % CFAR design. The count is the same at every noise level, window
for window, since the empty scene draws the same noise scaled and CFAR
does not depend on scale. 29 of the 33 are named fan, 4 pet and none
person. The baseline's energy threshold, the largest of 100 empty windows
on the fit seeds, passes 12 of the same 3000 (0.4 %). With one chirp per
frame it passed 76: a maximum of 100 draws is a noisy place to set a
threshold.
`python experiments/classifier.py --empty 3000` (about 15 min).

With the person at the measured -6.6 dBsm instead of -3, all 100 people
are still named right at noise 0.1 and 0.3, on the default scene and with
`--overlap --rcs`. At 1.0 the row drops from 98 to 93 and from 99 to 94,
mostly people that no longer pass the CFAR gate (4 and 3). On the default
scene 3 fans in 100 at noise 0.3 are now named person, against none. The
energy threshold, on one chirp per frame, sees 34 people at noise 1.0
instead of 51.
`python experiments/energy_threshold.py --person-rcs-db -6.6` and
`python experiments/classifier.py --person-rcs-db -6.6` (with
`--overlap --rcs` for the second scene).
The `--rcs-overlap` tables already draw the person from -10 to 0 dBsm
and need no change.

## Known limits

Fans are the largest loss, and a harmless one if the question is whether
someone is there: 39 of 100 at noise 0.3 and 97 at 1.0 read as empty. After
them come weak pets at noise 1.0, where CFAR misses 49 of 100 on the
default scene, and with `--rcs-overlap` 18 of the 28 drawn under
-15 dBsm. Nothing after the gate sees those windows, so a better
classifier cannot get them back; only more signal can, from more chirps,
more receive channels or a longer window. The gain from averaging assumes
noise that is independent from chirp to chirp; phase noise and leakage,
which are not simulated, need not average out the same way.

Person against pet at the same RCS rests on depth and rate. In the
shared -10 to -5 dBsm band the classifier gets 43 of 49 people and 25 of
29 pets right at noise 0.1, a mean of 87 %. Inside the band the RCS says
nothing about which of the two it is, so on RCS alone that mean would be
50 %. How wide that band is in a real home is the scene's assumption:
the person range has a measured source, the pet range has none, and a
large dog could return as much as a person (Wang et al. 2019, above),
which no feature here but depth and rate would separate.

Some numbers lean the scene's way. The default person is about 3 dB
stronger than the measured average, which at noise 1.0 is worth 5
people in 100 (see results), the fan results follow from an assumed blade
RCS, and nobody moves other than by breathing. The radar has one receive
channel and no angle, so two targets at the same range would merge into
one bin, and every window holds at most one target anyway.

The breathing rate from the spectral peak is poor when breaths differ: even
on the simulated chest motion itself, with no radar and no noise, it is
within 1 breath a minute for only 55 % of people and 39 % of pets. The
counted rate gets 97 and 98 % there. Behind the wall it reaches that for
people up to noise 0.3; what it loses at 1.0, and on pets from 0.3, comes
from noise and phase slips.
Neither has met a sigh, a pause or a person who moves
(`breathing_rate.py --irregular --trials 300 --seed-offset 777`, last
columns).

The classifier hardly notices, since its other features change little. On
300 windows per scene and noise, with irregular breaths in the counted
windows only, it gets 2111 of the 2140 windows past the gate right on the
default scene (steady: 2124 of 2138) and 1963 of 2133 on the hardest
(1997 of 2127). Fitting it on irregular breaths too gives 2121 and 1959.
`python experiments/classifier.py --trials 300 --irregular counted`, or
`--irregular` for both, with `--overlap --rcs --rcs-overlap` for the
hardest scene (about 15 min each).

The counted rate reads uneven breaths far better, but does not help the
classifier. Put in place of the phase-step rate, with irregular breaths
throughout, it gets 2021 windows right instead of 2017 on the hardest scene
(paired test, p = 0.66) and 2111 instead of 2121 on the default one
(p = 0.09), of 2155 and 2146 past the gate. On seed offset 777 it had
looked better on the hardest scene, 1984 against 1959 with p = 0.002, as
one of several sets tried there; offset 2331 was new, and the rule for
adopting it was fixed before the run (NOTES.md, 2027-01-02). With no rate
at all the counts are 2013 and 2096. `python experiments/classifier.py
--trials 300 --irregular --compare rates --seed-offset 2331`, with
`--overlap --rcs --rcs-overlap` for the hardest scene (about 15 min each).

The kernel softmax was picked over the linear one on the same simulator
it was fitted on, which suits a flexible model more than a simple one. On
300 windows per scene and noise it gets 1997 of the 2127 windows past
the gate right on the hardest scene, where the linear one gets 1951, and
2124 against 2040 of 2138 on the default one. People at noise 0.1 on the
hardest scene go the other way, 284 in 300 against 290. `python
experiments/classifier.py --overlap --rcs --rcs-overlap --compare models
--trials 300` (about 15 min). With one chirp per frame it also stayed ahead
when it was fitted on one of the two scenes and counted on the other
(NOTES.md 2026-12-25), but a real room differs from both by more than they
differ from each other.

The empty-room false alarm rate, 0.76 to 1.54 % on 3000 windows,
holds for this scene's room: a static wall and white noise. Anything
that moves in a real empty room (curtains, a plant in a draught, a
heater's air) is not simulated, and those would read as fan or worse.

The phase-step rate and the slip count were first picked as the best of
six feature sets tried on the same windows, which flatters them. On seed
offset 1554, which played no part in that, they get 2015 of the 2145
windows past the gate right on the hardest scene, where the plain rate
gets 1999 (paired test, p = 0.009). On the default scene, where nearly
everything past the gate is right already, it is 2136 against 2133 of 2149
(p = 0.61). So the choice matters far less than the gate or the kernel.
`python experiments/classifier.py --compare --trials 300 --seed-offset
1554`, with `--overlap --rcs --rcs-overlap` for the hardest scene (about
15 min each). `--plain-rate` runs the old features.

The breath depth can be read in more than one way too. The std of the phase
reads far pets with slips 1.2 to 1.9 times deep; a sine fitted at the
rate reads them at 0.9 but reads deep people with slips at 0.78 to 0.85 of
their depth; `vitals.picked_depth_m` takes the fit below 3.5 mm and the
std above, and reads both close: for windows with slips the median
reading is 0.89 to 0.99 of the drawn depth (`breath_depth.py --trials 300
--seed-offset 777`, with and without `--overlap`). With 16 chirps about 1
pet window in 5 has a slip at noise 0.3 on the overlapping scene, fewer in
every other row up to there, and a quarter to two fifths of all flagged
windows have one at 1.0. As a classifier feature neither the fit nor the
pick is ahead of the std on both scenes and both seed offsets (NOTES.md
2026-12-31), so the std stays in the tables, and the picked depth is the
one to read when the depth itself is wanted.

## Next steps

- Add phase noise to the simulator and see how much of the gain from
  averaging 16 chirps is left.
