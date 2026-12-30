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
   the number of phase slips (`vitals.phase_slips`), the low-band score
   (`doppler.low_band_score`), peak to median energy over range, and
   optionally a range-compensated strength
   (`rangeproc.moving_rcs`).
6. Decision: a window CFAR does not flag is empty. A flagged window goes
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
the bin first makes that rarer: at noise 1.0 the rate is within 1 breath
a minute for 82 % of the people CFAR flags, against 53 % unfiltered. The
cut is set per window at 1.5 times the bin's Doppler spread, clipped to
1.5 to 4 Hz, because a pet does better with a narrow cut and a deep
human breath needs a wide one.

**The rate from phase steps, with the slips counted.** The slips that are
left put $2\pi$ jumps in the phase, and their slow drift can outweigh a
shallow breath in its spectrum. The classifier therefore reads the rate
from the spectrum of the frame to frame phase step, where a slip is a
spike a few frames wide. The plain rate had been telling the model about
slips too, by dropping to the bottom of the band, so the slip count goes
in as a feature of its own. The two together beat the plain rate on windows
nothing had used before (known limits, below).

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
60 MHz/us slope, 256 samples at 5 Msps, one chirp per 50 ms frame, one
receive channel. `tests/test_sim.py` checks the defaults against all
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
hard and near the edge rather than as a distance or a wall. A person at
noise 1.0 is seen when nearer than about 2.5 m and lost beyond 3.5 m
(NOTES.md, 2026-11-19). The classifier tables below were rerun on
2026-12-25, when the phase-step rate and the slip count became the
default features, and the rest on 2026-12-22. The classifier tables are
counted on windows from seed offset 777, which none of its weights were
fitted on; the detection and breathing numbers use the default seeds,
with each threshold set on a validation seed and counted on a separate
test seed.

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
--rcs-overlap` (about 25 min). Drawing noise for 16 chirps
moves the seeds on, so these are other windows than in the classifier
tables below, and the one-chirp column differs by a few. Every other number
here uses one chirp per frame.

Against fans, the low-band score with `--pool 8` and its threshold at the 99th
percentile of 1000 empty rooms passes no fan at any noise level and
keeps 100 people at 0.1 and 49 at 1.0 (energy: 51). It fires on 2 of the
100 empty test rooms, where 1 is expected.
`python experiments/low_band.py --empty 1000 --quantile 0.99 --pool 8`
(about 2 min). The figure in the README, `figures/fan_spectrum.png`,
comes from `python experiments/fan_spectrum.py`.

The breathing rate, with the auto low-pass cut, is within 1 breath a
minute of the simulated rate on CFAR-flagged windows for 100 % at 0.1,
98 % at 0.3, 82 % at 1.0; pets 85 % at 0.1 and 79 % at 0.3.
`python experiments/breathing_rate.py` (about 15 s). The auto cut was
tuned on these windows; NOTES.md (2026-12-01) has it on held-out ones,
from `--seed-offset 777`. This is the plain rate; `--phase-steps` gives
the one the classifier uses. All of it holds for steady breathing only.

With breaths that differ, counting them is much better than the peak.
Within 1 breath a minute on flagged windows, `python
experiments/breathing_rate.py --irregular --trials 300 --seed-offset 777`
(about 40 s; the counting was tuned on the default seeds):

| noise | people, peak | people, counted | pets, peak | pets, counted |
|------:|-------------:|----------------:|-----------:|--------------:|
| 0.1   | 54 %         | 97 %            | 28 %       | 75 %          |
| 0.3   | 48 %         | 83 %            | 23 %       | 57 %          |
| 1.0   | 39 %         | 67 %            | 6 %        | 11 %          |

The last pet row is only 18 windows. On steady breathing (the same command
without `--irregular`) the count is within 3 points of the peak for people,
at 100, 97 and 88 %, and 2 to 4 points behind it for pets at 0.1 and 0.3.

The classifier, gated by CFAR, on the default scene:

| noise | empty right | people right | pets right | fans right |
|------:|------------:|-------------:|-----------:|-----------:|
| 0.1   | 99          | 100          | 93         | 100        |
| 0.3   | 99          | 99           | 38         | 98         |
| 1.0   | 99          | 51           | 4          | 16         |

`python experiments/classifier.py` (about 2 min). Most of the misses are
CFAR's, and come out as empty: 59 pets at 0.3, and 93 pets, 84 fans and
44 people at 1.0. Every fan at 0.3 is detected. The energy baseline on
the same windows calls every pet and fan it sees present. On this scene
person and pet breathing do not overlap, so the person and pet columns
are kinder than they should be.

The table to quote for person against pet is the hardest scene, where
breathing and RCS both overlap:

| noise | people right | read as pet | pets right | read as person | fans right |
|------:|-------------:|------------:|-----------:|---------------:|-----------:|
| 0.1   | 94           | 4           | 86         | 8              | 99         |
| 0.3   | 78           | 3           | 43         | 8              | 95         |
| 1.0   | 31           | 1           | 11         | 2              | 14         |

`python experiments/classifier.py --overlap --rcs --rcs-overlap`
(about 2 min). Adding `--by-rcs` splits the person and pet rows by
the RCS each window was given: at 0.1 every person read as a pet and
6 of the 8 pets read as a person were drawn in the -10 to -5 dBsm band
the two ranges share. Outside that band 41 of 42 people and 57 of 65
pets are right. With `--plot` as well, the script draws the matrices to
`figures/confusion_overlap_rcs_rcs-overlap.png` and the split by RCS to
`figures/by_rcs_overlap_rcs_rcs-overlap.png`; `--plot` alone on the
default scene gives `figures/confusion.png`.

On 3000 empty windows per noise level the gated classifier raises 27
alarms: 0.90 %, with a 95 % interval of 0.59 to 1.31 %, against the
1 % CFAR design. The count is the same at every noise level, window
for window, since the empty scene draws the same noise scaled and CFAR
does not depend on scale. At every level 1 of the 27 is named person and
the rest fan, apart from 2 named pet at noise 0.1 and 1 at 1.0, so an
empty room reads as a person in 1 of 3000 windows. The baseline's
energy threshold, the largest of 100 empty windows on the fit seeds,
passes 76 of the same 3000 (2.5 %): a maximum of 100 draws is a noisy
place to set a threshold.
`python experiments/classifier.py --empty 3000` (about 6 min).

With the person at the measured -6.6 dBsm instead of -3, noise 0.1 is
unchanged (100 people right on the default scene, 99 against 100 with
`--overlap --rcs`), but at noise 0.3 the person row drops from 99 to 92
and from 100 to 85. Most of the people lost fail the CFAR gate (all 8,
and 10 of 15) and the rest are named fan. In the second table the fans
suffer too: 10 of 100 are named person, against none at -3 dBsm. The
energy threshold sees 34 people at noise 1.0 instead of 51.
`python experiments/energy_threshold.py --person-rcs-db -6.6` and `python experiments/classifier.py
--person-rcs-db -6.6` (with `--overlap --rcs` for the second table).
The `--rcs-overlap` tables already draw the person from -10 to 0 dBsm
and need no change.

## Known limits

Weak pets are the largest loss. At noise 0.3 CFAR misses 59 of 100 pets
on the default scene, and with `--rcs-overlap` 25 of the 31 pets drawn
under -15 dBsm. Nothing after the gate sees those windows, so a better
classifier cannot get them back; only more signal can. Four chirps per
frame take the pets named right at 0.3 on the hardest scene from 48 to 78 of
100, and 16 take them to 94 (results above). That assumes noise that is
independent from chirp to chirp; phase noise and leakage, which are not
simulated, need not average out the same way. More receive channels or a
longer window would add signal too.

Person against pet at the same RCS rests on depth and rate. In the
shared -10 to -5 dBsm band the classifier gets 53 of 58 people and 29 of
35 pets right at noise 0.1, a mean of 87 %. Inside the band the RCS says
nothing about which of the two it is, so on RCS alone that mean would be
50 %. How wide that band is in a real home is the scene's assumption:
the person range has a measured source, the pet range has none, and a
large dog could return as much as a person (Wang et al. 2019, above),
which no feature here but depth and rate would separate.

Some numbers lean the scene's way. The default person is about 3 dB
stronger than the measured average, which at noise 0.3 is worth 7 to 15
people in 100 (see results), the fan results follow from an assumed blade
RCS, and nobody moves other than by breathing. The radar has one receive
channel and no angle, so two targets at the same range would merge into
one bin, and every window holds at most one target anyway.

The breathing rate from the spectral peak is poor when breaths differ: even
on the simulated chest motion itself, with no radar and no noise, it is
within 1 breath a minute for only 54 % of people and 35 % of pets. The
counted rate gets 97 % of both there, so what it still loses behind the
wall comes from noise and phase slips, and there more signal would help.
Neither has met a sigh, a pause or a person who moves
(`breathing_rate.py --irregular --trials 300 --seed-offset 777`, last
columns).

The classifier hardly notices, since its other features change little. On
300 windows per scene and noise, with irregular breaths in the counted
windows only, it gets 1792 of the 1847 windows past the gate right on the
default scene (steady: 1800 of 1842) and 1618 of 1770 on the hardest
(1633 of 1771). Fitting it on irregular breaths too gives 1792 and 1619.
`python experiments/classifier.py --trials 300 --irregular counted`, or
`--irregular` for both, with `--overlap --rcs --rcs-overlap` for the
hardest scene (about 6 min each).

The counted rate does not improve it either, although it reads uneven
breaths far better. With irregular breaths throughout, putting it in place
of the phase-step rate gives 1796 instead of 1792 on the default scene and
1629 instead of 1619 on the hardest, both within chance (paired test, p =
0.54 and 0.25). The rate matters little here: with no rate at all the
counts are 1762 and 1615. `python experiments/classifier.py --trials 300
--irregular --compare rates`, with `--overlap --rcs --rcs-overlap` for the
hardest scene (about 6 min each).

The kernel softmax was picked over the linear one on the same simulator
it was fitted on, which suits a flexible model more than a simple one. On
300 windows per scene and noise it gets 1633 of the 1771 windows past
the gate right on the hardest scene, where the linear one gets 1487; at
noise 0.1 that is 280 people in 300 instead of 241. `python
experiments/classifier.py --overlap --rcs --rcs-overlap --compare models
--trials 300` (about 6 min). It stays ahead when it is fitted on one of
the two scenes and counted on the other (NOTES.md 2026-12-25), but a
real room differs from both by more than they differ from each other.

The empty-room false alarm rate, 0.59 to 1.31 % on 3000 windows,
holds for this scene's room: a static wall and white noise. Anything
that moves in a real empty room (curtains, a plant in a draught, a
heater's air) is not simulated, and those would read as fan or worse.

The phase-step rate and the slip count were first picked as the best of
six feature sets tried on the same windows, which flatters them. Counted
again on seed offset 1554, unused until then, they get 1808 of the 1842
windows past the gate right on the default scene, where the plain rate
gets 1788, and 1667 of 1791 against 1648 on the hardest (paired test, p =
0.001 and 0.03). That is about one more window in 100, so the choice
matters far less than the gate or the kernel.
`python experiments/classifier.py --compare --trials 300 --seed-offset
1554`, with `--overlap --rcs --rcs-overlap` for the hardest scene (about
8 min each). `--plain-rate` runs the old features. In the table above the
fans at 0.3 on the hardest scene fall from 99 to 95 with the new ones; on
the 300 fresh windows they go from 290 to 289.

The breath depth can be read in more than one way too. The std of the phase
reads far pets with slips 1.3 to 2.6 times deep; a sine fitted at the
rate reads them right but reads deep people with slips at 0.7 to 0.85 of
their depth; `vitals.picked_depth_m` takes the fit below 3.5 mm and the
std above, and reads both close: for windows with slips the median
reading is 0.87 to 1.04 of the drawn depth, apart from the 13 pets at
noise 1.0 on the default scene (`breath_depth.py --trials 300
--seed-offset 777`, with and without `--overlap`). As a classifier
feature none of the three is ahead of the std over all windows past the
gate (NOTES.md 2026-12-24), so the std stays in the
tables, and the picked depth is the one to read when the depth itself is
wanted.

## Next steps

- Choose the default number of chirps per frame and rerun every table and
  figure on it. Four beat one on people, pets and fans alike; sixteen find
  more people and pets still, and miss 4 fans in 10 at noise 0.3.
