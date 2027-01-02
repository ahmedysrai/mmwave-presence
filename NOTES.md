# Notes

## 2026-11-19

First end-to-end path: IF simulator, Hann range FFT, mean removal over a
20 s window, and the largest remaining range-bin power as the presence
feature. Threshold is the largest empty-room value on a validation seed,
reported on a separate test seed, 100 windows per class.
(`experiments/energy_threshold.py`)

    noise_std  threshold  detected  false_alarms
         0.10   7.08e-05   100/100     0/100
         1.00   7.08e-03    51/100     0/100
         3.00   6.37e-02    14/100     0/100
        10.00   7.08e-01     3/100     0/100

The empty room is only a static wall plus white noise, so mean removal
takes the wall out exactly and the threshold is pure noise floor; it scales
with noise_std^2 as it should. At noise_std 1.0, binned by person range:
1.5-2.5 m 32/32, 2.5-3.5 m 19/32, 3.5-5 m 0/36. That is the R^-4 of the
two-way path doing what it should. The noise levels are arbitrary, so the
table only says where the cliff is relative to them. The real test of this
feature is a fan or a pet, which the scene doesn't have yet.

While writing the Bessel test for the moving fraction of a breathing echo,
the prediction with fc = 60 GHz came out at 0.588 against 0.609 from the
simulator. The slow-time phase of a range bin follows the chirp's mean
frequency, 61.53 GHz here, not its start frequency: over a 3 GHz sweep that
is 2.5 % more phase per mm. With 61.53 GHz the prediction matches to 1e-5.
Worth remembering for the breathing-rate and displacement estimate.

## 2026-11-20

Added a pet and a ceiling fan to the scene. Same threshold rule as
yesterday, same seeds for the person and the empty room, 100 windows per
scene; the counts are windows over the empty-room threshold.
(`experiments/energy_threshold.py`)

    noise_std  threshold    empty   person      pet      fan
         0.10   7.08e-05    0/100  100/100   99/100  100/100
         1.00   7.08e-03    0/100   51/100   11/100    3/100
         3.00   6.37e-02    0/100   14/100    1/100    2/100
        10.00   7.08e-01    0/100    3/100    1/100    2/100

The pet is the expected problem. At noise 0.1 it is over the threshold
99/100, the same as the person. At 1.0 it falls to 11/100 only because it
is a weaker target (RCS 0.05 against 0.5 m^2, 1 to 3 mm of chest motion),
not because the feature tells it apart.

The fan came out much weaker than I expected: 3/100 at noise 1.0 with the
default 0.02 m^2 per scatterer. Static removal leaves all of its echo in
place (a blade tip moves about 10 m/s at 140 rpm, so its slow-time phase is
effectively random from one chirp to the next), but the blades sweep about
24 range bins for a hub 3 m out, and the max-over-bins feature only sees
one of them. Noise-free median energy over 50 windows: person 1.4e-3, pet
1.2e-4, fan 7.0e-5.

So the fan result depends almost entirely on the blade RCS, which is a
guess. At noise 1.0:

    --fan-rcs 0.02    3/100
    --fan-rcs 0.2    41/100
    --fan-rcs 2.0   100/100

A flat blade flashes when it faces the radar and returns much less at other
angles, and the model has nothing like that yet. Next: an aspect-dependent
blade return, then the Doppler FFT, where the fan's aliased, wideband
spectrum should stand apart from a breathing line near 0 Hz.

## 2026-11-21

The fan blades now flash. Each blade is 4 straight segments, and each segment is
the coherent sum of points lambda/8 apart along it (`sim.fan_echo`), so it
returns strongly only while it lies across the line of sight. In the far
field the mean of |gain|^2 over a turn is lambda / (2 pi L), 0.0063 for a
12.4 cm segment at the chirp's mean frequency; the test checks this to 2 %.
At 2 to 4 m the segment is well inside its far-field distance
(2 L^2 / lambda, about 6 m), and the flash is blunted and wider: with the
hub 2 to 4 m away and 1.4 m up, peak |gain|^2 is 0.67 to 0.89 and the mean
over a turn 0.0077 to 0.0066.

To change one thing at a time, `--fan-rcs` now means a segment's RCS
averaged over a turn and the peak is set to that times 2 pi L / lambda
(about 160x), so the fan sends back about the same power as yesterday's
isotropic points. Same seeds as before; `--isotropic-fan` gives yesterday's
model and reproduces its fan column exactly.

    noise_std  threshold    empty   person      pet      fan
         0.10   7.08e-05    0/100  100/100   99/100  100/100
         1.00   7.08e-03    0/100   51/100   11/100   17/100
         3.00   6.37e-02    0/100   14/100    1/100    2/100
        10.00   7.08e-01    0/100    3/100    1/100    2/100

At noise 1.0, fan false alarms against the RCS averaged over a turn:

    --fan-rcs   isotropic   flashing
       0.02       3/100      17/100
       0.2       41/100      98/100
       2.0      100/100     100/100

Same mean power, but the flashing fan beats the energy threshold far more
often. The reason is where the power lands in range. A segment flashes when
it lies across the line of sight, and so does the rest of its blade, so a
flash puts the whole blade into one or two range bins. Noise-free, 50
windows: the largest bin holds a median 51 % of the fan's motion energy
against 8 % for the isotropic points (more than half the peak in 2 bins
against 12), and the max-over-bins feature goes from 6.7e-5 to 4.8e-4. The
person is at 1.4e-3. A fan is a real false-alarm risk for this feature
after all, and it still rests on a guessed blade RCS. The Doppler FFT is
next. At 140 rpm a flash lasts about 2 ms, much less than the 50 ms
between chirps, so a chirp either lands in one or misses it, and the fan
should spread over every Doppler bin while breathing stays near 0 Hz.

## 2026-11-22

Doppler FFT over slow time (`doppler.doppler_fft`, Hann over all 400 chirps
of a window, so 0.05 Hz bins over +-10 Hz). `experiments/doppler_spread.py`
takes the range bin with the most motion energy, the one the energy
threshold fires on, and prints the share of its energy above a Doppler
cut. Same scenes and seeds as the energy threshold, 50 trials, median and
[5th, 95th] percentile. Noise-free:

    scene   |f_d| > 2 Hz        |f_d| > 4 Hz        |f_d| > 8 Hz
    person  0.32 [0.00, 0.61]   0.00 [0.00, 0.01]   0.00 [0.00, 0.00]
    pet     0.01 [0.00, 0.17]   0.00 [0.00, 0.00]   0.00 [0.00, 0.00]
    fan     0.80 [0.77, 0.84]   0.60 [0.57, 0.64]   0.20 [0.14, 0.24]

The fan comes out flat over the whole span: a flat spectrum gives
(10 - cut) / 10, which is 0.80, 0.60 and 0.20. That is what yesterday's
guess said. A flash lasts about 2 ms and the chirps are 50 ms apart, so
whether a chirp catches one is close to random from chirp to chirp, and
the tip Doppler (about 4 kHz at 140 rpm) aliases many times over.

Breathing stays under 4 Hz. Phase modulation by a sine of beta radians
spreads out to about beta times the breathing rate, with
beta = 2 pi d / lambda for peak-to-peak depth d. At the 10 mm, 0.33 Hz end
of the person range that is 4.3 Hz, which matches the 0.01 at the 95th
percentile. The pet, with 1 to 3 mm, stays under 2 Hz most of the time.

With noise the picture depends on the margin. At noise 0.1 the person is
still 0.03 [0.00, 0.13] above 4 Hz and the fan 0.61, but the pet goes to
0.20 [0.02, 0.50] because the weaker pets are near the noise. At noise 1.0
everything reads like the empty room (0.59 above 4 Hz; person 0.53
[0.16, 0.65]), since the noise is white too. So the high-Doppler share
alone cannot tell a fan from noise; it has to go with the energy.

One way to use this: in each range bin, the band above 4 Hz estimates the
flat floor (noise plus fan), so 4/6 of the high-band power estimates the
floor inside |f_d| < 4 Hz. Low-band power minus that is near zero for
noise and for the fan and positive for breathing. Not tried yet.

## 2026-11-23

Tried the low-band excess from yesterday (`doppler.low_band_excess`): in
each range bin, Doppler power at |f_d| < 4 Hz minus the number of those
bins times the mean power at |f_d| >= 4 Hz, then the max over range beyond
0.5 m. `experiments/low_band.py` runs it on the same windows as the energy
threshold, each feature with its own threshold (largest empty-room value
on the validation seed), 100 trials per scene:

    noise_std   energy: person  pet  fan    low band: person  pet  fan
    0.10                100     99   100              100     97   34
    1.00                 51     11    17               46      8    0
    3.00                 14      1     2                7      0    0
    10.00                 3      1     2                0      0    0

(Empty room 0/100 for both at every noise level.)
The energy column is the energy_threshold.py table, as it should be.

The fan false alarms drop from 17 to 0 at noise 1.0 and from 100 to 34 at
noise 0.1. It costs some person detections at the weaker end (51 to 46 at
noise 1.0, 14 to 7 at noise 3.0): the floor estimate from 120 high bins
has its own spread, and taking it off 160 low bins adds that spread to the
feature, so the empty-room threshold sits higher relative to a weak
breather. The pet goes through as before, which was expected, since it
breathes below 4 Hz too.

The 34 fans left at noise 0.1 are not spread evenly over speed:

    rpm       80-100  100-120  120-140  140-160  160-180  180-200
    fans          18       12       12       22       19       17
    over thr       9        1        2        5       10        7

Three blades flash at the blade-pass rate 3 rpm / 60, 4 to 10 Hz here.
My guess is that the flash train is periodic enough to have harmonics, and
those fold back into the low band: at 160 to 200 rpm the second harmonic
(16 to 20 Hz) aliases to -4 to 0 Hz, and at 80 to 100 rpm the fundamental
sits right at the 4 Hz cut. Not checked yet; looking at the spectrum of
one 180 rpm fan would settle it.

## 2026-11-24

Checked yesterday's guess that the fans left over the low-band threshold
are blade-pass harmonics folding into |f_d| < 4 Hz. It is wrong.

`experiments/fan_spectrum.py` runs the fan alone, noise-free, at 80 to
200 rpm in 5 rpm steps (five hub ranges each) and prints the share of the
strongest range bin's Doppler power below 4 Hz. A flat spectrum gives
0.40. Almost every speed gives 0.32 to 0.42. The exceptions are the speeds
whose blade-pass rate divides the 20 Hz frame rate exactly (80, 100, 160
and 200 rpm, i.e. 4, 5, 8 and 10 Hz): 0.08, 0.00, 0.08 and 0.00, with
0.24 at 120 rpm (6 Hz, 3 blade passes every 10 frames). Only there is the
spectrum a few clean lines, and they sit on multiples of the blade-pass
rate, outside the low band. At any other speed a 2 ms flash caught every
50 ms lands at a different point of the flash each chirp, and the
spectrum looks like noise (figures/fan_spectrum.png, 183 rpm against
100 rpm and a breathing person).

So the low-band excess of a fan is a random number around zero whose
spread grows with the fan's power. `low_band.py --fan-detail` splits the
34 fans over the threshold at noise 0.1:

    hub m     2-2.5  2.5-3  3-3.5  3.5-4
    over      18/28   6/22   4/25   6/25

    rpm       80-100  100-120  120-140  140-160  160-180  180-200
    over        9/18     1/12     2/12     5/22    10/19     7/17

The rpm row is yesterday's table. Hub range sorts them much better: two
thirds of the near fans (strongest return) cross, against a quarter or
less beyond 2.5 m. I now think the rpm pattern is mostly which hub ranges
happened to be drawn with which speeds, but I haven't checked that
directly. Taking the floor off is right on average; what is missing is a
test of whether the excess is large compared with how much the floor
estimate itself scatters. Next thing to try: divide the excess by the
standard error of the floor (from the spread of the bins above 4 Hz)
and threshold that.

## 2026-11-25

Tried yesterday's idea: divide the low-band excess by how much it
scatters when the range bin holds only a flat floor
(`doppler.low_band_score`). The spread s of one Doppler bin's power comes
from the 241 bins at |f_d| >= 4 Hz, and the excess is divided by
s * sqrt(n_low * (1 + n_low / n_high)). For white noise that should be a
unit normal if the bins were independent; the Hann window correlates
neighbours (power correlation 4/9 one bin apart, 1/36 two apart), so the
std comes out at 1.43 over 4000 range bins, against 1.39 from those
correlations.

`experiments/low_band.py` now prints three columns, each with its own
empty-room threshold on the validation seed:

    noise   energy (person pet fan)   excess (person pet fan)   score (person pet fan)
     0.1        100   99  100              100   97   34              100   89    0
     1.0         51   11   17               46    8    0               41    3    0
     3.0         14    1    2                7    0    0                2    1    0
    10.0          3    1    2                0    0    0                0    1    0

out of 100 each, empty room 0/100 everywhere. The 34 fans at noise 0.1
are gone, at every hub range (`--fan-detail`: 0/28 at 2-2.5 m, where the
excess let 18/28 through). The pet at noise 0.1 drops from 97 to 89,
which I didn't expect; probably the weaker pets at the far end, whose
excess was large in absolute terms only because noise was low, but I
haven't split it by range.

The cost is at higher noise: 46 -> 41 people at 1.0, 7 -> 2 at 3.0. The
empty-room score does not change with noise level at all (threshold 8.52
at 0.1, 1.0 and 3.0, same seeds), because the room is the wall, which
static removal takes out, plus noise, and the score has no units. That is
the useful property: one fixed threshold holds the false alarm rate
whatever the noise, the way CFAR does. But 8.52 is high. The empty
windows have a median max-over-range score of 4.67 and the top five are
6.35, 6.38, 6.57, 7.54 and 8.52, so the threshold is set by one or two
windows out of 100, about 6 times the per-bin std. The median max over
245 range bins of a std-1.43 normal is about 4, so the tail is heavier
than normal; my guess is range bins where s comes out low by chance. The threshold would be steadier from a quantile of more empty
windows than from the max of 100.

## 2026-11-26

Yesterday's guess was that the score threshold (8.52) was high because
it was the max of only 100 empty windows. `low_band.py` now takes
`--empty N --quantile q`; the defaults (N = --trials, q = 1) give the
old max and reproduce the 2026-11-25 table exactly. With 1000 empty
windows on the same validation seed (the first 100 are yesterday's):

    empty-room score, max over range   noise 0.1   1.0    3.0
      max of 1000                        8.70      8.70   8.70
      99.9th pct                         8.52      8.52   8.52
      99th pct                           7.85      7.85   7.85
      median                             4.63      4.63   4.63

So 8.52 was not a fluke of a small sample: it is about the 1-in-1000
point, and even the 99th percentile sits at 7.85, 1.7 times the median.
The tail really is heavy. Same identical numbers at every noise level
as yesterday.

With every feature thresholded at its own 99th percentile of the 1000
empty windows (test-seed empty room should then read about 1/100):

    noise   energy (empty person pet fan)   excess (empty person pet fan)   score (empty person pet fan)
     0.1        0  100   99  100                 0  100   98   36                 1  100   93    0
     1.0        0   51   11   22                 0   49   10    0                 1   43    5    0
     3.0        0   14    1    5                 0    9    1    0                 1    3    1    0
    10.0        0    3    1    5                 0    0    1    0                 1    0    1    0

out of 100 each. The score gets back 2 people at noise 1.0 (41 -> 43) and
1 at 3.0 (2 -> 3) and still has no fans over it, but it stays behind the
raw excess (49, 9) and the energy (51, 14). Energy and excess hardly move
because their empty-room values are tight (energy q99 equals the max to
three figures at noise 1.0). The empty column for energy and excess still
reads 0/100 on the test seed, the score 1/100, as it should.

So the score's loss of people is not about how the threshold is
estimated. It comes from the shape of the empty-room score distribution.
The next thing to check is whether the high empty windows are the ones
where the floor spread s came out low, which would point at estimating s
over more bins (or over neighbouring range bins) rather than at the
threshold.

## 2026-11-27

Are the high empty-room scores the windows where the floor spread s
came out low? 300 empty windows on the validation seed at noise 1.0,
looking at the range bin that gives each window its max score, with s
divided by that window's median s over range:

    window                 score   s / median s   excess / median s
    top 1                   8.52       0.73             101
    top 2                   8.50       0.74             102
    top 3                   8.43       0.62              85
    top 10 (range)    6.82-8.52   0.62-0.89          83-119
    median window           4.67       0.82              62

Over all range bins of all windows s / median s has 1st and 5th
percentiles 0.77 and 0.83. So the bin that wins the max over range
already has a low s in a typical window (0.82), and the top windows have
s in about the lowest 1 to 2 percent, though their excess is high as well
(correlation of score and s at the max bin -0.32). Low s is part of it,
not all of it.

First try: replace s in each bin by the median s of the 2k + 1 bins
around it (noise after the range FFT is flat in range, so they should
agree). The empty tail shrinks (q99 7.85 -> 5.97 at k = 8) and people
come back, but at noise 0.1 fans go from 0 to 34-35 in 100 for k >= 4,
which is the raw excess again. Of course: a strong fan in its own bin
has a large s, and that is exactly what the score divides by. Pooling
throws that away.

So s is raised to the neighbourhood median but never lowered
(`low_band_score(..., pool_bins=k)`, `low_band.py --pool k`). Same
1000 empty windows and q99 thresholds as yesterday, score column only:

    k                     0      2      4      8     16
    empty median        4.63   4.13   4.01   3.96   3.94
    empty q99           7.85   6.57   6.13   5.97   5.79
    noise 0.1   fan        0      0      0      0      0
                pet       93     96     97     98     98
    noise 1.0   person    43     46     48     49     49
                pet        5      7      9      8     10
    noise 3.0   person     3      6      9      8      9

out of 100. k = 0 is yesterday's column exactly. With k = 8 the score
matches the excess at noise 1.0 (49) and is close at 3.0 (8 against 9),
with no fans over it at any noise level, where the excess lets 36
through at 0.1. Still behind the energy at 3.0 (14), but the energy lets
22 fans through at 1.0. The test-seed empty room reads 2/100 at k = 8
(1/100 at k = 0) against an expected 1 in 100.

The pet drop at noise 0.1 (97 -> 89/93) that I noted on 11-25 mostly goes
away too (98 at k = 8), so it was probably the same low-s effect rather
than anything about range. The pet is a breathing target, so the score
is right to fire on it; telling it apart from a person is the
classifier's job later.

k = 8 is a guess that sits on the flat part of the table; anything from 4
up gives about the same. Next is CFAR over range, which needs the same
kind of neighbourhood estimate, so this may get folded into it.

## 2026-11-28

CA-CFAR over range (`cfar.ca_cfar`) on the motion energy profile: mean
|X|^2 over the 400 frames after static removal, bins beyond 0.5 m (245
bins). 16 training and 2 guard bins a side. The threshold factor is the
upper pfa point of F(2L, 2LN) for N training cells that are each a mean
of L exponential powers; L = 399 here, since remove_static takes out one.

First, does the design pfa hold per bin? 300 empty windows at noise 1.0,
bins away from the ends:

    design pfa         1e-2      1e-3      1e-4
    guard 0          0.0091    0.0008    0.0001
    guard 2          0.0107    0.0012    0.00015
    guard 4          0.0108    0.0012    0.00018

Close at 1e-2 and 1e-3, up to 1.8x high at 1e-4. The F formula assumes
independent bins; neighbouring bins after the Hann range FFT have power
correlation 0.44, which is (2/3)^2 for Hann's neighbour coherence of 2/3.
Two bins apart it is 0.01. I have not worked out why that pushes the
far tail up; noted, not chased.

Then `experiments/cfar_range.py`: a detection if any bin fires, per-bin
pfa 1 % over 245 bins. Against it, the energy check with its threshold
set once at noise 1.0 (largest of 100 empty windows) and kept:

    noise  detector   empty  person  pet  fan
    0.3    energy        0     15     0     0
    0.3    CFAR          0     99    53    99
    1.0    energy        0     51    11    17
    1.0    CFAR          0     51     9    15
    3.0    energy      100    100   100   100
    3.0    CFAR          0     12     1     4

out of 100. At the noise level the fixed threshold was set at, the two
are the same (51 people, the energy_threshold.py column, and 15 against
17 fans). Away from it the fixed threshold either misses most people
(0.3) or fires on everything (3.0); CFAR keeps the empty room at 0 and
at 3.0 gets 12 people, against 14 for an energy threshold re-learned at
that level. That is the case CFAR is for: the noise floor of a real
radar moves with temperature, gain and the wall, and nobody re-learns a
threshold each time.

CFAR does nothing about the fan (15 at 1.0, 99 at 0.3, where it is
strong enough to stand out). It looks at energy only; the low-band score
is what separates the fan by its spectrum. The two can go together:
the score already divides by a spread taken from neighbouring range bins.

## 2026-11-29

Breathing rate (`vitals.breathing_rate_hz`): unwrapped phase of one range
bin, a straight line taken off, Hann, peak of an 8192 point FFT in
0.1-0.7 Hz. Noise-free it lands within 0.005 Hz. Taking off only the mean
instead of a line was fine for 3 mm breathing under a 2 cm lean, but with
1 mm at 0.12 Hz the ramp pulled the peak to 0.10 Hz, so the line stays.

`experiments/breathing_rate.py`: the bin beyond 0.5 m with the most motion
energy is taken as the chest, the rate read there and compared with the
simulated one. 100 windows per row; "chest" is the share where that bin
is within 1.5 bins of the true range, then the median absolute error and
the share within 1 breath a minute:

    scene   noise  windows     n  chest  med bpm  <=1bpm
    person    0.1  all       100    1.00     0.04    1.00
    person    0.3  all       100    1.00     0.06    0.86
    person    1.0  all       100    0.61     6.67    0.28
    person    1.0  CFAR       51    1.00     0.64    0.53
    person    3.0  CFAR       12    0.83     5.39    0.25
    pet       0.1  all       100    1.00     0.07    0.64
    pet       0.3  CFAR       53    1.00    17.92    0.40
    pet       1.0  CFAR        9    1.00    20.17    0.00

(CFAR counts match the cfar_range.py table, same seeds.) Where the bin is
right and the rate wrong, the estimate nearly always sits at 0.10 Hz,
the bottom of the band. Guess: noise flips the phase past pi between
frames, unwrap adds a 2 pi step each time, and the steps add up to a
random walk whose spectrum rises towards 0 Hz. A quick check outside the
repo supports it: the failing windows have a median of 120-150 frame to
frame steps over pi/2 (of 399), the good ones 3-87. Reading the rate from
the wrapped phase difference angle(x[n] x*[n-1]) instead, where a slip
is one spike and not a step, did better in that check (people at noise
0.3: 86 -> 91 of 100; pets at 0.1: 64 -> 76) but not enough to fix it.

The real limit is per-frame SNR in the chest bin: a pet at 4-5 m is under
the noise in one chirp even at noise 0.1. The chest signal sits below
about 4 Hz (2026-11-22) while the frame rate is 20 Hz, so low-pass
filtering the complex slow-time series before taking the phase should
gain about 2.5x in SNR. That is the next thing to try.

## 2026-11-30

Low-pass before the phase (`vitals.chest_phase_rad(..., lowpass_hz=)`):
4th order Butterworth on the complex slow-time series of the chest bin,
run forwards and backwards. On a clean 10 mm, 0.33 Hz breath a 4 Hz cut
keeps the phase swing to within 0.01 %, 3 Hz keeps 76 % and 2 Hz 49 %.
Filtering the unwrapped phase instead of the complex series does not
help, since the slips are already in it: done as a deliberate break, it
fails both new tests.

The docstring of chest_phase_rad said 8 mm at 0.33 Hz turns 0.1 rad per
frame. It is about 1.1: the phase swings +-10.3 rad, so its peak rate is
10.3 x 2 pi x 0.33 = 21 rad/s, over 20 frames a second. Clean breathing
still unwraps, but a deep breath leaves only about 2 rad of margin to pi.

`experiments/breathing_rate.py` now prints the low-passed error next to
the plain one, same windows and seeds (the plain columns match the 11-29
table). CFAR windows only, 100 trials per row, share within 1 breath a
minute, plain then low-passed:

    scene   noise     n  plain   2 Hz   3 Hz   4 Hz   6 Hz
    person    0.3    99   0.87   0.90   0.98   0.97   0.94
    person    1.0    51   0.53   0.71   0.80   0.78   0.73
    pet       0.1    99   0.65   0.87   0.85   0.74   0.73
    pet       0.3    53   0.40   0.83   0.62   0.68   0.51
    pet       1.0     9   0.00   0.33   0.22   0.00   0.00

People do best at 3-4 Hz, pets at 2 Hz. A cut below a person's spread
shrinks the swing but hardly moves the spectral peak, which is why 2 Hz
still helps people. At noise 3.0 (12 people) 4 Hz takes 0.25 to 0.42;
the other cuts were not run there. The default stays at 4 Hz, which leaves the deepest
simulated breath intact. A pet breathes 1-3 mm, so its spread is under
2 Hz and a lower cut costs it nothing; choosing the cut per bin from the
measured spread is an option.

Pets at noise 0.1 are still off by more than 1 bpm in a quarter of the
windows at 4 Hz and 13-15 % at 2-3 Hz. Whether those are the far pets
(4-5 m) with slips left, or something else, is not yet looked at.

## 2026-12-01

Cut chosen per window from the chest bin's own Doppler spread
(`vitals.doppler_spread_hz`, `lowpass_hz="auto"`). The spread is the
|f_d| below which 95 % of the bin's power lies, after taking off the
slow-time mean and the flat floor seen above 6 Hz. On clean breaths it
sits just under Carson's (beta + 1) f with beta = 2 pi d / lambda: 4.30
against 4.59 Hz for 10 mm at 0.33 Hz, 0.65 against 0.76 Hz for 1 mm at
0.33 Hz. In the test setup (unit amplitude at 2.5 m) at noise 16, where
the unwrapped phase slips in about half the windows, the median over 10
windows barely moves, but single windows reach 3.4-4 Hz for the 1-4 mm
breaths.

The cut is 1.5 times the spread, kept within 1.5-4 Hz. I picked those
three numbers from nine combinations (margin 1, 1.25, 1.5; floor 1, 1.5,
2 Hz) on the same CFAR windows as the 11-30 table, so that table flatters
it. To check, `--seed-offset 777 --trials 200` runs windows the choice
never saw. Share within 1 breath a minute, CFAR windows:

    scene   noise     n  plain   2 Hz   4 Hz   auto
    default seeds, 100 trials
    person    0.3    99   0.87   0.90   0.97   0.98
    person    1.0    51   0.53   0.71   0.78   0.82
    pet       0.1    99   0.65   0.87   0.74   0.85
    pet       0.3    53   0.40   0.83   0.68   0.79
    seed offset 777, 200 trials
    person    0.3   200   0.81   0.89   0.95   0.96
    person    1.0    95   0.54   0.65   0.83   0.85
    pet       0.1   196   0.60   0.89   0.79   0.88
    pet       0.3    98   0.30   0.76   0.60   0.74

On the unseen windows the auto cut is as good as or a little better than
4 Hz for people and within 1-2 windows of 2 Hz for pets, without being
told which it is looking at. It does not beat the best fixed cut for
either; what it buys is not having to choose one. At noise 3.0 (12
people) it gets 0.58 against 0.42 at 4 Hz, too few windows to lean on.

The spread estimate itself could be a feature for the classifier: a pet
breath (1-3 mm) spreads less than a person's (4-10 mm) at the same rate.
Not tried yet.

## 2026-12-02

Person or pet from one number read off the chest bin, with one
threshold for all noise levels (`experiments/person_vs_pet.py`). New
feature: the breath depth from the phase swing (`vitals.breath_depth_m`,
2 sqrt(2) times the std of the detrended, auto low-passed phase, turned
into metres with lambda at the chirp mean frequency). Thresholds picked
on the default CFAR windows, counted on windows from seed offset 777:

    feature  threshold   fit   noise  person ok  pet ok (pet n)
    spread    1.75 Hz   0.75    0.1     0.85      0.62  (97)
                                0.3     0.87      0.59  (41)
    depth     4.16 mm   0.94    0.1     0.99      0.90  (97)
                                0.3     0.99      0.83  (41)
    rate     19.9 bpm   0.90    0.1     1.00      0.81  (97)
                                0.3     1.00      0.80  (41)

The spread is a poor feature on its own. It goes as (beta + 1) f, and
the pet's faster breath makes up for its smaller beta: person medians
2.4-2.7 Hz, pet 1.5-1.7 Hz, with a wide overlap. The depth takes the
rate out and does much better.

Both depth and rate split the two classes by construction here: the
scene gives the person 4-10 mm at 0.2-0.33 Hz and the pet 1-3 mm at
0.33-0.67 Hz, with no overlap in either. So the numbers say how well
each can be measured through the noise, not how well it would tell a
real person from a real cat. Rate is measured worse than depth for
pets (0.81 against 0.90 at 0.1), from the rate errors seen on 11-29.

The pets that read as people at noise 0.1 (10 of 97) were all 3.9-5 m
away and read 4.3-7.6 mm deep. That is a scratch check, not committed:
weak far returns whose phase still slips or carries noise variance,
which both push the depth up. At noise 1.0 only 7-9 pets are detected,
too few to read anything into.

## 2026-12-03

First four-way classifier: empty, person, pet or fan from five numbers
per window (`experiments/classifier.py`, softmax regression in
`classify.py`). Fitted on the default seeds with noise 0.1, 0.3 and 1.0
pooled, counted on seed offset 777, 100 windows per scene and noise.
Rows are the true scene:

    noise 0.1     empty  person   pet   fan    energy: present
    empty           81      2      17     0            1
    person           0     98       0     2          100
    pet              6     14      80     0           98
    fan              0      1       0    99          100

    noise 0.3
    empty           83      4      13     0            1
    person           1     80      19     0          100
    pet             44      4      52     0           46
    fan             15      3       7    75          100

    noise 1.0
    empty           84      4      12     0            1
    person          39     36      25     0           61
    pet             76      5      19     0           13
    fan             89      3       8     0           17

Two feature choices came out of the first runs. A plain log of the
motion energy grows with the noise, so one model for all noise levels
mixed them up (person at 0.1 read as empty when the threshold sat at
the noise-1.0 level); the peak to median ratio over range does not
scale with noise and replaces it. The low-band score runs from about 4
in an empty room to several hundred for a near person, and taken raw a
few near people set its weight; in dB, fans at noise 0.1 go from 78 to
99 right (scratch check on cached features, then the script).

What the table shows:

- At noise 0.1 the classifier keeps people and names fans and most
  pets, where the energy check passes every pet and fan as present.
- It pays for that in the empty row: 17 empty rooms read as pet at 0.1,
  against 1 for the energy check. Nothing in the fit fixes a false
  alarm rate; the softmax just balances the four classes.
- At noise 1.0 most pets and all fans are below what any of the
  features can see, and they land in empty, which is the right answer
  for a presence alarm but not for the confusion matrix. The person
  row splits into person and pet: depth and rate from a noisy bin
  drift toward the pet's side.
- The person and pet depths and rates do not overlap in this scene, so
  the person/pet split flatters the features (2026-12-02).

The fit-set accuracy is 0.67 and a smaller l2 changes little
(1e-3: 0.69 fit, 0.68 new; scratch), so the limit is the features and
the linear model, not the penalty. Pairwise products of the features
(scratch) gave 0.69 on the new windows with the raw score, about what
the dB score gives without them.

## 2026-12-04

The classifier now sits behind CFAR over range (`cfar.motion_cfar`,
1 % false alarms per empty window, defaults as in `cfar_range.py`). A
window CFAR does not flag is empty; a flagged one goes to a softmax over
person, pet and fan, fitted only on the flagged person, pet and fan
windows of the default seeds (all noise levels pooled). Same windows as
2026-12-03, counted on seed offset 777; `--no-gate` gives the old table
back exactly. Rows are the true scene:

    noise 0.1     empty  person   pet   fan    energy: present
    empty           99      0       0     1            1
    person           0     98       0     2          100
    pet              3      4      86     7           98
    fan              0      1       1    98          100

    noise 0.3
    empty           99      0       0     1            1
    person           0     96       2     2          100
    pet             59      2      35     4           46
    fan              0      3       5    92          100

    noise 1.0
    empty           99      0       0     1            1
    person          44     45       2     9           61
    pet             93      1       2     4           13
    fan             84      0       0    16           17

- The empty row is the point of the change: 1 false alarm in 100 at
  every noise level, against 17, 13 and 12 without the gate. It is the
  same window each time. The empty scene draws the same noise at each
  level, only scaled, and CFAR does not see the scale (window 86 at all
  three, checked). So this is 1 in 100, not 3 in 300: consistent with
  the 1 % design, and too few windows to say more.
- People at 0.3 go from 80 to 96 right. Without the gate, 19 of them
  were called pet; with empty windows out of the fit, the softmax no
  longer spends its weights on telling noise from a pet, and depth gets
  a larger weight (0.98 for person, against 0.56 before).
- Pets at 0.1 go from 80 to 86 right. 4 read as person, against 14
  before, but 7 now read as fan.
- At 0.3 and 1.0, most pets and fans are not flagged at all, so they are
  empty here. That is a detection limit, the same one the energy check
  has (46 and 13 pets present), not something the classifier can fix.
- People at 1.0: CFAR flags 56, of which 45 are named person and 9 fan.
  Before, 36 were named person.

Fit-set accuracy is 0.73 over all windows, gate included (0.67 before).

## 2026-12-05

The person/pet results so far had the answer built into the scene: the
person breathed at 0.2 to 0.33 Hz and 4 to 10 mm, the pet at 0.33 to
0.67 Hz and 1 to 3 mm, so rate and depth each had a clean gap
(2026-12-02). `energy_threshold.BREATH_OVERLAP` is a second set of
assumed ranges that overlap: person 0.2 to 0.5 Hz and 3 to 10 mm (up to
a child's rate, down to a shallow sleeper), pet 0.25 to 0.67 Hz and 1 to
5 mm (a resting dog, a larger dog). The default scene is unchanged and
`person_vs_pet.py` without `--overlap` prints the 2026-12-02 table byte
for byte. Same seeds, so every window has the same range as before;
only rate and depth change.

`person_vs_pet.py --overlap`, one threshold per feature picked on the
default windows, counted on offset 777, CFAR-flagged windows only:

    feature  threshold  fit   noise  person ok  pet ok  (split scene)
    spread   1.70 Hz    0.64  0.1    0.90       0.36    0.85  0.62
                              0.3    0.91       0.38    0.87  0.59
    depth    3.66 mm    0.75  0.1    0.90       0.57    0.99  0.90
                              0.3    0.93       0.42    0.99  0.83
    rate     25.9 bpm   0.66  0.1    0.80       0.47    1.00  0.81
                              0.3    0.83       0.40    1.00  0.80

With the true values and no noise, the best a single threshold can do
on these uniform ranges is 0.86 balanced accuracy for depth (5 mm: every
pet, 5 of 7 parts of the person range) and 0.70 for rate (0.5 Hz). The
fit column is 0.75 and 0.66 against those ceilings, so depth now loses
more to noise than to the scene, and rate was mostly scene. Pets at 1.0
are 7 windows and not worth reading.

`classifier.py --overlap`, the gated model fitted and counted on the
overlapping scene (rows true, offset 777; empty and fan rows barely
move, so only person and pet are shown):

    noise 0.1     empty  person   pet   fan    (split scene, 12-04)
    person           0     93       2     5     98
    pet              2     20      68    10     86

    noise 0.3
    person           0     77      16     7     96
    pet             60      4      32     4     35

    noise 1.0
    person          42     28      15    15     45
    pet             93      1       1     5      2

- Pets at 0.1 lose 18 windows to the overlap, almost all to person (20,
  was 4). People at 0.3 lose 19, mostly to pet. Fans hold (97, 92, 15
  against 98, 92, 16), since nothing about them changed.
- Depth still carries the person/pet split (weights 0.73 person, -0.80
  pet), but rate now leans pet for both (0.37 and 0.57) and adds little.
- Fit-set accuracy 0.67, against 0.73 on the split scene.
- The CFAR column is the same as before for pets (they are as weak as
  before) and nearly so for people, as expected: only rate and depth
  changed, and a deeper breath barely moves the energy.

This is the figure to quote for person against pet. The next lever is a
feature that does not come from breathing at all. The peak energy mixes
the target's RCS (10 dB between person and pet here) with its range
(about 21 dB over 1.5 to 5 m), and the model is not told the range of
the strongest bin, which would let it pull the two apart.

## 2026-12-06

`rangeproc.moving_rcs`: the strongest moving bin's power less the median
over range, times R^4 and the wall loss both ways, on the scale of
`sim.two_way_amplitude`. The peak energy feature mixes RCS (10 dB
between person and pet here) with range (about 21 dB over 1.5 to 5 m);
this pulls them apart. It reads low by 1 - J0(beta)^2 for a breath
(2.2 dB at 1 mm peak-to-peak, under 0.8 dB from 1.3 mm up) and by up to
1.4 dB for a target between range bins. On flagged held-out windows
(offset 777, `--overlap`) it gives, 5th / 50th / 95th percentile in dB:

    noise  person (true -3.0)   pet (true -13.0)     fan
    0.1    -4.5  -3.6  -3.1     -15.3  -13.9  -12.9  -7.5  -6.7  -6.2
    0.3    -4.5  -3.6  -2.8     -14.6  -13.5  -12.4  -7.7  -6.8  -5.9

So a person and a pet sit 10 dB apart with about 1 dB either way.

`classifier.py --rcs` adds it as a sixth feature. Gated model, rows
true, offset 777; without `--rcs` in brackets (12-05 for overlap, 12-04
for the split scene):

    --overlap     empty  person   pet   fan
    noise 0.1
    person           0   99 (93)    0     1
    pet              2    0 (20)   98 (68) 0
    fan              0    2         0    98 (97)
    noise 0.3
    person           0   97 (77)    0 (16) 3
    pet             60    0        39 (32) 1
    noise 1.0
    person          42   50 (28)    0 (15) 8
    pet             93    0         7      0

On the split scene: 100 / 97 / 100 people, pets, fans at 0.1 (98 / 86 /
98), and 51 people named at 1.0 (45). Fit-set accuracy 0.75 on overlap
(0.67) and 0.76 on the split scene (0.73). The rcs weight is the
largest for person and pet (1.45, -1.69 on overlap); depth drops to
0.37 and -0.27.

This should not be read as the person/pet problem solved. The scene has
one RCS per class, so the feature is handed the split the same way
depth and rate were before 12-05; the table says the estimate survives
range and noise, and that the remaining errors are pets CFAR does not
flag at 0.3 and 1.0, which no feature after the gate can fix. Next is to
draw the RCS per window from overlapping ranges, so a large dog and a
small adult can meet. The default outputs without `--rcs` are byte for
byte the same as before.

## 2026-12-07

`energy_threshold.RCS_OVERLAP` draws each person's and pet's RCS per
window, uniform in dB: a person at -10 to 0 dBsm (posture and aspect),
a pet at -20 to -5 dBsm (a cat up to a large dog side on). Both ranges
are assumed; -10 to -5 dBsm fits both. The draw comes after range,
rate, depth and breathing phase, so each window's own range and
breathing match the run without it, but the extra draw moves the rng
on and later windows of the same seed differ. Default and `--overlap
--rcs` outputs are byte for byte the same as before (checked).

`classifier.py --overlap --rcs --rcs-overlap`, gated, rows true,
offset 777; same with `--rcs` left out in brackets:

    noise 0.1     empty  person     pet     fan
    person           0   79 (82)  16 (11)  5 (7)
    pet              6   10 (20)  82 (69)  2 (5)
    fan              0    2 (2)    0 (0)  98 (98)
    noise 0.3
    person          11   65 (52)   8 (21) 16 (16)
    pet             47   10 (8)   35 (33)  8 (12)
    noise 1.0
    person          60   25 (21)   2 (5)  13 (14)
    pet             86    0 (0)   11 (10)  3 (4)

Fit-set accuracy 0.68 (0.65 without the RCS feature; 0.75 with one
RCS per class on 12-06). The rcs weight is still the largest for pet
(-1.26); for person it is 0.79, close to depth's 0.63, which climbs
back from 0.37.

So with RCS spread over 10 and 15 dB that overlap by 5, the feature is
worth about 13 more pets and 3 fewer people at 0.1, and 13 more people
at 0.3. Person against pet at 0.1 is 79 / 82, against 99 / 98 when each
class had one RCS. Some of the drop at 0.3 is the scene getting harder
rather than the classifier: people down at -10 dBsm are 7 dB weaker
than the 0.5 m^2 every person had before, and CFAR now misses 11 of them (0
before). This is the table to quote for person against pet.

Not yet checked: where in RCS the person/pet mistakes sit (if they are
all in the -10 to -5 dBsm overlap, nothing after the gate can do
better), and a source for either range.

## 2026-12-08

Where the person/pet mistakes of 12-07 sit in RCS. `classifier.py
--by-rcs` backs the drawn RCS out of each window's amplitude (checked:
person -10.0 to -0.8, pet -18.4 to -5.7 dBsm on 20 fit windows; -3.0
and -13.0 exactly without `--rcs-overlap`) and splits the counted
person and pet rows into 5 dB bins. Same run as 12-07 (`--overlap
--rcs --rcs-overlap`, offset 777), so the full matrices are unchanged;
default output byte for byte the same (checked).

    noise 0.1     n  empty  person  pet  fan
    person
      -10 to -5  58      0      39   16    3
       -5 to  0  42      0      40    0    2
    pet
      -20 to -15 31      6       0   25    0
      -15 to -10 34      0       0   32    2
      -10 to -5  35      0      10   25    0
    noise 0.3
    person
      -10 to -5  58     11      30    8    9
       -5 to  0  42      0      35    0    7
    pet
      -20 to -15 31     25       0    5    1
      -15 to -10 34     16       1   14    3
      -10 to -5  35      6       9   16    4

At 0.1 all 16 people read as pets and all 10 pets read as people were
drawn in the shared -10 to -5 dBsm band. Outside it person/pet is 40 of
42 people and 57 of 65 pets right, and no window crosses between the
two; the rest are fans (2 and 2) and quiet pets CFAR misses (6, all
under -15 dBsm). Inside it the classifier still gets 39 of 58 people and
25 of 35 pets, about 69 % against the 50 % RCS alone would give there,
so depth and rate carry that much once RCS stops helping.

At 0.3 the same holds for person against pet (8 and 9 crossings, 1
pet at -15 to -10 read as a person), but the losses that grow are CFAR
misses at low RCS: 11 people in the bottom band, 25 of 31 pets under
-15 dBsm. At 1.0 the gate misses most windows in every band (38 of 58
and 22 of 42 people), so the split by RCS says little there.

So with these assumed ranges, the person/pet errors at 0.1 are the
overlap and nothing else; the next feature has to tell a small adult
from a large dog at the same RCS, and depth and rate already do part of
it. The size of the overlap is the scene's assumption, which makes a
source for the two ranges the next thing worth having.

## 2026-12-09

Source for the person RCS range. The JRC report EUR 25762 would not
download here; the IRS 2013 paper by Schubert, Kunert, Menzel,
Fortuny-Guasch and Chareau (same JRC measurements, plus Bosch) did.
Three adults, anechoic chamber, 5 deg azimuth steps, frequency and
azimuth averaged:

    band         standing, per person    all poses and clothing
    23-28 GHz    -4.0 to -5.2 dBsm       -3.6 to -5.2 (mean -4.3)
    76-81 GHz    -6.1 to -6.9 dBsm       -5.9 to -7.4 (mean -6.6)

Single aspects at 76-81 GHz: -16 to +1 dBsm (min/max of the polar plots).
Clothing moved the average by less than 1 dB.

Against the scene: RCS_OVERLAP person -10 to 0 dBsm holds every average
with room either side; at 60 GHz the average is likely between -4 and
-7. It leaves out the aspect nulls down to -16, so a person standing
side on in a null is not in the scene. CHEST_RCS_M2 = 0.5 m^2 is
-3 dBsm, about 3 dB above the measured averages, which flatters every
detection table that uses the default scene by that much. These are
standing adults seen whole; a seated or lying person, and the share of
the return that moves with breathing, are not measured here.

No measurement found yet for cats or dogs, so the pet range stays
assumed. No code change; the docstring of energy_threshold.py now cites
the paper.

## 2026-12-12

False alarm rate of the gated classifier on more empty windows. The
matrices only had 100 per noise level, which cannot tell 1 % from 0.3 %
or 3 %. classifier.py --empty 3000, default scene, seed offset 777:

    noise   alarms    rate   95 % interval   person  pet  fan   energy
      0.1       27   0.90%   0.59% to 1.31%        0    1   26       76
      0.3       27   0.90%   0.59% to 1.31%        0    1   26       76
        1       27   0.90%   0.59% to 1.31%        0    1   26       76

The interval is Clopper-Pearson (classify.rate_interval). It holds the
1 % design. The rows are the same at every noise level because the
empty scene draws the same noise scaled and CFAR is scale free, so one
noise level would have done; the run time is the cost of not assuming
it. The alarms are almost all named fan: white noise has a flat
Doppler spectrum, and so does a fan once its flashes alias, so that is
the class the softmax has seen look like this.

The energy baseline passes 76 of 3000 (2.5 %), not the 1 % its
threshold looks like it should give. The threshold is the largest of
100 empty windows on the fit seeds, and the chance that a new window
beats the maximum of 100 is 1/101 only on average over fit sets; this
fit set's maximum landed low. A quantile of a few thousand windows would
be steadier, as low_band.py found for the score on 2026-11-26.

## 2026-12-13

Person RCS at the measured average instead of 0.5 m^2. The 2026-12-09
paper puts the all-pose mean at -6.6 dBsm at 76-81 GHz and -4.3 at
23-28 GHz; I took -6.6, the nearer band to 60 GHz and the one that
errs against the person. --person-rcs-db only changes the amplitude, so
every seed draws the same ranges, rates and noise as before (checked:
--person-rcs-db -3.0103 gives output identical to the default for both
scripts).

energy_threshold.py, people over the threshold out of 100:

    noise   -3 dBsm (default)   -6.6 dBsm
      0.1         100              100
      1.0          51               34
      3.0          14                5
     10.0           3                3

classifier.py, default scene, seed offset 777, person row
(empty / person / pet / fan) and the energy baseline's people present:

    noise   -3 dBsm          -6.6 dBsm        energy
      0.1   0 / 98 / 0 / 2   0 / 98 / 0 / 2   100 -> 100
      0.3   0 / 96 / 2 / 2   8 / 81 / 6 / 5   100 -> 94
      1.0   44 / 45 / 2 / 9  62 / 31 / 3 / 4   61 -> 42

classifier.py --overlap --rcs, person row:

    noise   -3 dBsm          -6.6 dBsm
      0.1   0 / 99 / 0 / 1   0 / 94 / 0 / 6
      0.3   0 / 97 / 0 / 3   10 / 78 / 0 / 12
      1.0   42 / 50 / 0 / 8  60 / 25 / 0 / 15

At noise 0.1 the 3.6 dB is inside the margin and the person rows hold.
At 0.3 they lose 15 to 19 people, about half to the CFAR gate and the
rest to fan (and to pet on the default scene, 2 -> 6; pets named
person go 4 -> 8 at 0.1). With --rcs the person and pet RCS are still
6.6 dB apart, so person against pet does not move; the people lost go
to empty and fan. So the default-scene numbers at 0.3 and 1.0 are the
ones the 0.5 m^2 flatters. The --rcs-overlap tables are not affected:
their person range, -10 to 0 dBsm, already holds -6.6. Default kept at
0.5 m^2 so the older tables still hold.

## 2026-12-14

Why some pets read as fan at noise 0.1 (default scene, offset 777: 86
right, 7 fan, 4 person, 3 empty). I printed the 100 pet windows with
the range and breath the scene drew and the five features. All 11
misread pets that pass CFAR are far, 3.9 to 5.0 m, and in 10 of them
the rate feature sits on 6.0 bpm, the bottom of the 0.1-0.7 Hz search
band, with depth read at 3.5 to 7.6 mm for breaths drawn at 1.1 to
2.9 mm. Counting jumps over 2.5 rad between frames in the low-passed
unwrapped phase of the chosen bin: 3 to 10 per window in those, 0 in
almost every near pet. So the phase slips by 2 pi a few times, each
slip leaves a step, a staircase has a 1/f spectrum, and the peak goes
to the band edge. The auto low-pass makes it worse here: the noisy
spread estimate puts the cut at the 4 Hz cap in most of them, where a
pet breath needs about 1.5.

Fix tried: take the spectrum of np.diff of the phase instead
(breathing_rate_hz phase_steps=True). A slip becomes one spike, which
spreads flat, and the line stands above it. On a clean line the peak
does not move (0.21 to 0.55 Hz checked); with four slips put in by hand
it moved by up to 0.027 Hz, about half the 0.05 Hz resolution.

breathing_rate.py, CFAR windows, share within 1 bpm with the auto cut
(phase / phase steps):

    default seeds            offset 777, 200 windows
    person 0.3  0.98 / 1.00  person 0.3  0.96 / 1.00
    person 1.0  0.82 / 0.98  person 1.0  0.85 / 0.93
    pet    0.1  0.85 / 0.98
    pet    0.3  0.79 / 0.94  pet    0.3  0.74 / 0.93
    pet    1.0  0.33 / 0.67  pet    1.0  0.14 / 0.57 (9 and 14 windows)

classifier.py --phase-steps, counted windows (offset 777):

    default scene, pet row (empty / person / pet / fan)
      noise 0.1   3 / 4 / 86 / 7  ->  3 / 0 / 92 / 5
      noise 0.3   59 / 2 / 35 / 4 ->  59 / 0 / 38 / 3
    default scene, person row at 0.3: 96 -> 99 right

    --overlap --rcs --rcs-overlap (people right / pets right / fans right)
      noise 0.1   79 / 82 / 98  ->  75 / 84 / 98
      noise 0.3   65 / 35 / 94  ->  61 / 39 / 91

So the rate gets better everywhere, the default scene gains, but on the
hard scene people lose 4 to fan (person read as fan 5 -> 16 at 0.1).
The reason is the fan: with the plain phase 62 of 100 flagged fans at
noise 0.1 (overlap scene) have their rate on the 6 bpm floor, because a
fan's phase in the strongest bin slips all the time. The linear model
was using "rate at the floor" as a sign of fan. With phase steps only 6
of 100 fans sit there and their rates spread over the band, so that
sign is gone. The rate feature was carrying two things: the rate, and
whether the phase is clean.

Next: give the classifier the second one on its own (a slip count, or
the share of frames with a jump near 2 pi) and read the rate from the
phase steps. Depth still reads high through slips and could use the
same count. Default stays the plain phase until that is in, so the
older tables hold.

## 2026-12-16

Slip count as its own feature (vitals.phase_slips, classifier.py
--slips). A slip after the low-pass is spread over a few frames, each
step under pi, so counting single steps over 2.5 rad as on 12-14 is not
a clean test. phase_slips takes the running median (11 frames) off each
step, sums the rest over 5 frames and counts the stretches where that
is over pi. Clean breaths give 0 across 3-10 mm and 0.2-0.67 Hz, except
8 mm at 0.67 Hz and 10 mm at 0.5 Hz and up, which give 1: those spread
past the 4 Hz cap of the auto cut and the filter itself makes the slip.
That is the top corner of the overlap person range.

classifier.py, counted windows (offset 777), people / pets / fans named
right:

    --overlap --rcs --rcs-overlap
                    plain       steps       steps+slips  plain+slips
      noise 0.1   79/82/98    75/84/98    83/84/97     82/82/98
      noise 0.3   65/35/94    61/39/91    66/39/89     65/35/96
      noise 1.0               26/12/15    27/13/14     26/12/14

    default scene
                    plain       steps       steps+slips
      noise 0.1   98/86/98    98/92/98    99/91/98
      noise 0.3   96/35/92    99/38/90    97/38/88
      noise 1.0   45/2/16     47/3/15     45/3/15

On the overlap scene the slip count gets back the people the phase
steps lost to fan (person read as fan at 0.1: 16 -> 10), and ends a
little ahead of the plain rate at 0.1. The fitted weight on slips is
positive for fan and negative for person, as expected. On the default
scene it adds nothing over the phase steps. Every change here is a few
windows in 100, where the binomial spread is about 4, so none of it is
settled; fans at 0.3 go 94 -> 89 against the plain rate. Default
classifier output is unchanged (checked identical), and the default
stays the plain rate until a larger count decides it.

## 2026-12-17

Settling plain vs phase-step rate with and without the slip count on
more windows. classifier.py --compare fits the four sets on the same
windows (both rates are computed per window now) and counts each
against plain with an exact paired test (classify.paired_sign_test):
only the windows where the two disagree count. --compare at 100
windows gives back the 12-16 table exactly.

--trials 300 (fit on offset 0, counted on 777), right per 300, and in
brackets only plain right / only this set right, two-sided p:

    --overlap --rcs --rcs-overlap
                  plain  plain+slips      steps         steps+slips
      0.1 person   249   256 (1/8 .04)   231 (28/10 .01)  241 (18/10 .18)
      0.1 pet      242   245 (0/3 .25)   246 (2/6 .29)    247 (3/8 .23)
      0.1 fan      297   298 (0/1 1)     295 (4/2 .69)    285 (13/1 .00)
      0.3 person   210   213 (3/6 .51)   197 (25/12 .05)  198 (24/12 .07)
      0.3 pet      108   106 (3/1 .62)   115 (3/10 .09)   116 (3/11 .06)
      0.3 fan      290   282 (10/2 .04)  275 (20/5 .00)   270 (26/6 .00)
      past gate   1532  1530 (23/21 .88) 1487 (92/47 .000) 1487 (95/50 .000)

    default scene
      0.1 pet      268   270 (0/2 .50)   281 (2/15 .00)   281 (2/15 .00)
      0.1 fan      297   294 (4/1 .38)   291 (8/2 .11)    285 (14/2 .00)
      0.3 pet      122   123 (0/1 1)     133 (1/12 .00)   133 (1/12 .00)
      0.3 fan      287   272 (16/1 .00)  267 (22/2 .00)   265 (24/2 .00)
      1.0 pet        5     4 (1/0 1)      12 (0/7 .02)     13 (0/8 .01)
      past gate   1713  1690 (35/12 .001) 1728 (40/55 .15) 1712 (55/54 1)

(people on the default scene and noise 1.0 rows are in the run output;
person at 0.1 is 298 or 299 for every set.)

The 12-16 gain of steps+slips on overlap people at 0.1 (79 -> 83) does
not hold: at 300 it is 249 -> 241. The phase-step rate is a real gain
for pets on the default scene (11-13 windows in 300, p < 0.01) and a
real loss for fans on both scenes (15-22 in 300 at 0.3), and on the
overlap scene it also loses people (28/10 at 0.1). Over every window
past the gate it is level on the default scene and clearly worse on the
overlap one (92/47). The slip count on top changes little either way.
The plain rate stays the default; no tables or figures change.

Why fans go: the plain rate of a fan sits on the band floor (12-14),
which the model reads as fan. Phase steps give fans a rate somewhere in
the band, so that sign goes. The pets the phase steps win are the far
ones with slips. A model that uses the phase-step rate only for windows
with slips might keep both; not tried.

## 2026-12-18

Breath depth through slips. experiments/breath_depth.py reads the depth
at the strongest bin of CFAR windows and compares it with the depth the
scene drew. First try: take the slips out of the phase before the std
(set the steps around each phase_slips event to their running median,
then sum back). It moved little: far pets with slips at noise 0.1 went
from 1.61 to 1.63 times the drawn depth (within 1 mm 0.13 -> 0.27), at
0.3 from 1.94 to 1.72. Looking at single far pets, the phase left after
taking off the true breath has a std of about 3 rad, as large as the
breath itself, so the slips are only part of it; the low-passed noise
at that SNR wanders on its own. Dropped, not committed.

Second try: fit a sine at the window's own rate (plain rate, auto cut)
together with a straight line, and take twice its amplitude
(breath_depth_m line_hz). Noise and slips spread over the band and only
the part at the rate gets in. Read / drawn depth (median) and share
within 1 mm, CFAR windows:

    default scene, default seeds       std          fitted sine
      pet    0.1  all  (99)         1.00  0.84      0.99  0.99
      pet    0.1  slips (15)        1.61  0.13      0.91  0.93
      pet    0.3  all  (53)         1.03  0.72      1.00  0.96
      person 0.3  slips (35)        0.97  0.83      0.85  0.46
      person 1.0  all  (51)         0.99  0.76      0.85  0.55

    --overlap, offset 777, 300 windows
      person 0.1  all (300)         0.99  0.94      1.00  0.92
      person 0.3  all (298)         0.99  0.83      0.98  0.70
      person 1.0  all (142)         1.00  0.62      0.84  0.50
      pet    0.1  all (296)         1.00  0.84      0.99  0.92
      pet    0.3  all (150)         1.04  0.70      0.97  0.83
      pet    1.0  all  (20)         1.86  0.20      0.92  0.50

So the fit fixes the pets, as hoped, and loses deep people with slips:
they read 0.7 to 0.85 of their depth. Fitting at the true rate gives
the same 0.72 for people with slips at noise 1.0, so the rate is not
the cause. For a deep breath the phase turns about 1 rad a frame at its
fastest, and noise there makes np.unwrap drop a turn against the
motion, which cuts the swing at the rate itself. The std reads these
people right only because the staircase the drops leave adds back about
as much. The simulated breath is a pure sine, which suits the fit; a
real breath with harmonics would read shallow by their share.

Does it help the classifier? classifier.py now keeps both depths per
window (column 8 "depth line", at the plain rate) and --compare has two
more sets: "line depth" (fitted sine in place of the std) and "both
depths". --trials 300, fit on offset 0, counted on 777, right per 300
and (only plain right / only this set right, p):

    --overlap --rcs --rcs-overlap   plain   line depth       both depths
      0.1 person                     249    263 (4/18 .00)   259 (4/14 .03)
      0.3 person                     210    215 (5/10 .30)   213 (5/8 .58)
      1.0 person                      78     71 (8/1 .04)     71 (8/1 .04)
      pets and fans                  within 2 of plain, p >= 0.6
      past gate                     1532   1545 (37/50 .20) 1544 (30/42 .20)

    default scene
      0.1 pet                        268    275 (2/9 .07)    278 (0/10 .00)
      0.3 fan                        287    278 (11/2 .02)   279 (9/1 .02)
      past gate                     1713   1708 (37/32 .63) 1722 (20/29 .25)

On the overlap scene the fitted depth names 14 more people right at
noise 0.1, which is what the depth table predicts: pets no longer read
deep and land on people's side. At noise 1.0, where people with slips
read 0.7 of their depth, 7 people go the other way, and on the default
scene fans at 0.3 lose 9 to 11. Over every window past the gate
neither set is ahead (p 0.2 and above). The std stays the default;
--line-depth swaps the fitted sine in.

## 2026-12-21

Depth for deep people with slips, where the fitted sine reads 0.7 to
0.85 of the drawn depth (12-18). First try went at the cause: unwrap
against a predicted phase (next = 2 phi[k-1] - phi[k-2], wrap only the
difference from that), so a fast breath turning 1 rad a frame does not
lose a turn to noise. breath_depth.py with it, default seeds: the fit's
median for people with slips at noise 1.0 rose from 0.72 to 0.96, but
the share within 1 mm fell (0.30 -> 0.21) and far pets got worse (pet
0.1 with slips, fit within 1 mm 0.93 -> 0.53; std 1.61 -> 2.38 deep).
The predictor carries a noisy step on to the next frame, so it slips in
its own way. Dropped, not committed.

Second try picks between the two depths. A slip adds 2 pi whatever the
breath, which matters for a 2.5 rad pet swing and hardly for a 25 rad
person swing, while dropped turns only come with fast deep breaths. So
read the fit, and if it says more than some split depth use the std
(vitals.picked_depth_m). Split chosen on default seeds, 100 windows,
both breath sets and three noise levels, counting windows within 1 mm:
fit alone 702, split 2.5 mm 724, 3 mm 729, 3.5 mm 730, 4 mm 731. Flat
from 3 to 4 mm; took 3.5 mm. Offset 777, 300 windows: fit 1996, 3 mm
2101, 3.5 mm 2099, 4 mm 2089.

breath_depth.py now has a picked column. Offset 777, 300 windows, read
/ drawn (median) and within 1 mm:

    default scene             std          fitted sine   picked
      person 0.3  all (299)   0.99  0.91   1.00  0.78   0.99  0.88
      person 0.3  slips (114) 0.98  0.75   0.84  0.42   0.95  0.69
      person 1.0  slips (96)  0.97  0.69   0.74  0.32   0.94  0.64
      pet    0.1  slips (52)  1.84  0.27   0.93  0.77   0.93  0.77
      pet    0.3  slips (44)  1.99  0.23   0.96  0.70   0.96  0.68

    --overlap
      person 0.3  slips (145) 0.98  0.66   0.78  0.39   0.94  0.63
      person 1.0  slips (104) 0.99  0.50   0.70  0.34   0.94  0.45
      pet    0.1  slips (81)  1.32  0.51   0.85  0.74   0.87  0.72
      pet    0.3  slips (73)  1.31  0.42   0.85  0.66   0.91  0.56

Picked reads like the fit for pets and close to the std for people,
a little under it: a 4 mm person whose fit reads 0.72 of it lands at
2.9 mm, under the split, and keeps the short reading. On the overlap
scene pets go up to 5 mm, and those over the split get the std's high
reading back (pet 0.3 with slips 0.66 -> 0.56). No one split fixes both
when the two depth ranges overlap; the split only works as well as the
drawn ranges are apart.

As a classifier feature: classifier.py has the picked depth as column
9 and a "picked depth" COMPARE set. --trials 300, fit on offset 0,
counted on 777, right per 300 (only plain right / only picked right, p):

    --overlap --rcs --rcs-overlap   plain   line depth       picked depth
      0.1 person                     249    263 (4/18 .00)   256 (2/9 .07)
      0.3 pet                        108    106 (7/5 .77)    101 (10/3 .09)
      1.0 person                      78     71 (8/1 .04)     70 (8/0 .01)
      past gate                     1532   1545 (37/50 .20) 1530 (33/31 .90)

    default scene
      0.1 pet                        268    275 (2/9 .07)    275 (2/9 .07)
      0.3 fan                        287    278 (11/2 .02)   279 (10/2 .04)
      past gate                     1713   1708 (37/32 .63) 1714 (34/35 1.0)

Plain and line depth columns match 12-18 exactly. The picked depth
does no better in the classifier than the fit did: people at noise 1.0
on the overlap scene still lose 8. Those are the 3 to 5 mm people whose
fit lands under the split and reads short, so they look like the larger
pets. Over everything past the gate it is level with plain on both
scenes. The std stays the classifier's depth; picked_depth_m is the
better reading of the depth itself (HOW_IT_WORKS limits).

## 2026-12-23

A non-linear classifier: the same softmax on a Gaussian kernel
(classify.fit_kernel_softmax), behind the same CFAR gate and on the same
six features. classifier.py has `--kernel`, and `--compare models`
counts it against the linear one on the same windows.

First, 0.68 of the fit windows right on the hardest scene is not mostly
the linear model's doing. CFAR misses count in that number, and a
perfect classifier behind the gate would get 0.75 there. Of the windows
past the gate the linear model gets 0.86 right.

Width and penalty by 5-fold cross-validation on the flagged fit windows
(seed offset 0, 300 windows, scratch), share right on --overlap --rcs
--rcs-overlap / default scene:

    linear, l2 1e-2 (as used)   0.854 / 0.928
    linear, l2 1e-4             0.874 / 0.949
    kernel, width 1, l2 1e-5    0.913 / 0.972
    kernel, width 2, l2 1e-5    0.913 / 0.971
    kernel, width 4, l2 1e-5    0.909 / 0.970
    kernel, width 8, l2 1e-5    0.899 / 0.958

Took width 2 and 1e-5 for both; 1e-6 is level or slightly worse. The
linear penalty was heavier than it should be, so it gets its own column.

--compare models --trials 300, counted on offset 777, right per 300 (only
plain right / only this one right, p):

    --overlap --rcs --rcs-overlap  plain  l2 / 100          kernel
      0.1 person                    249    248 (3/2 1.0)     275 (2/28 .00)
      0.1 pet                       242    250 (0/8 .01)     253 (3/14 .01)
      0.1 fan                       297    299 (0/2 .50)     299 (0/2 .50)
      0.3 person                    210    216 (5/11 .21)    232 (3/25 .00)
      0.3 pet                       108    115 (0/7 .02)     116 (4/12 .08)
      0.3 fan                       290    291 (1/2 1.0)     298 (0/8 .01)
      1.0 person                     78     76 (4/2 .69)      87 (5/14 .06)
      1.0 pet                        25     24 (1/0 1.0)      25 (1/1 1.0)
      1.0 fan                        33     32 (2/1 1.0)      33 (2/2 1.0)
      past gate (1771)             1532   1551 (16/35 .01)  1618 (20/106 .00)

    default scene
      past gate (1842)             1713   1755 (8/50 .00)   1783 (11/81 .00)

On the default scene no row is significantly worse with the kernel; the
lowest is fans at 1.0, 35 -> 32 (3/0, p 0.25). The lighter penalty is
about a fifth of the gain on the hardest scene and more than half of it
on the default one.

Where it comes from (scratch): of the people past the gate on the hardest
scene, the linear model reads 86 as fan and the kernel 43. The 47 it
wins back from fan are mostly weak returns: median low-band score 7 dB
and spread 5 Hz, against 17 dB and 3 Hz for the people both get right.
Squares and pairwise products in the linear model get most of the way
too (1583, and 1601 with l2 1e-4). On 2026-12-03 products did nothing,
but that was four classes with the empty room inside and no gate.

Both sets come from one simulator, so a flexible model could be learning
the edges of the drawn ranges. Fitting on one scene and counting on the
other (RCS included, 300 windows, scratch) moves those edges, and the
kernel stays ahead: hardest to default 1797 -> 1821 of 1842, default to
hardest 1449 -> 1500 of 1771. Real rooms are a larger step than that.

The default is still the linear model, and the tables and figures are
its own. With 100 windows, `--kernel` on the hardest scene gives people /
pets / fans right 94/86/98 at 0.1, 72/43/99 at 0.3 and 30/11/15 at 1.0,
from 79/82/98, 65/35/94 and 25/11/16.

## 2026-12-24

The kernel softmax is now the default in classifier.py; `--linear` is
the old model, and its output on 20 windows matches the old default.
Right per 100 on offset 777, linear -> kernel:

                                    0.1                 0.3                 1.0
    default           person     98 -> 100           96 -> 99            45 -> 50
                      pet        86 -> 94            35 -> 37             2 -> 4
                      fan        98 -> 100           92 -> 98            16 -> 15
    --overlap --rcs   person     79 -> 94            65 -> 72            25 -> 30
    --rcs-overlap     pet        82 -> 86            35 -> 43            11 -> 11
                      fan        98 -> 98            94 -> 99            16 -> 15

In the shared -10 to -5 dBsm band at 0.1: people 39 -> 52 of 58, pets
25 -> 28 of 35. One pet at -15 to -10 dBsm now reads as a person, so
"every mix-up is in the shared band" no longer holds (12 of 13 are).

--empty 3000: 27 alarms at each noise level as before, since the gate
sets them. The names moved: 2 of the 27 are now person, where the
linear model had none. Probably the price of calling fewer weak people
fans: a flagged noise window looks like a weak person too.

--person-rcs-db -6.6 at noise 0.3: people 88 on the default scene and 84
with --overlap --rcs (81 and 78 with the linear model), against 99 and
100 at -3 dBsm.

--compare now uses the kernel too (--linear for the old counts), since
the choice of the plain rate and the std depth was made with the linear
model. --trials 300, offset 777, right past the gate (only plain right /
only this one right, p):

                    default scene (1842)     --overlap --rcs --rcs-overlap (1771)
    plain           1783                     1618
    plain+slips     1792 (3/12 .04)          1619 (11/12 1.0)
    steps           1792 (9/18 .12)          1617 (35/34 1.0)
    steps+slips     1800 (10/27 .01)         1633 (21/36 .06)
    line depth      1777 (21/15 .41)         1613 (21/16 .51)
    both depths     1785 (8/10 .82)          1610 (17/9 .17)
    picked depth    1778 (19/14 .49)         1607 (23/12 .09)

The std depth holds: neither other reading is ahead on either scene.
The rate is less clear. The phase-step rate with the slip count is the
best column on both scenes, by 17 and 15 windows. The smallest p is
0.008, and with 12 comparisons in the table one that small turns up by
chance about one time in ten. It also costs fans on the hardest scene
at 0.3, 298 -> 291 (7/0, p 0.02). Kept the plain rate. These windows
have now been used to look for a winner, so steps+slips needs a count
on a seed offset not used so far before it can become the default.

## 2026-12-25

Counted the feature sets again on seed offset 1554, which nothing has
used before. The question was fixed yesterday: is the phase-step rate
with the slip count still ahead of the plain rate on both scenes?
`--compare --trials 300 --seed-offset 1554`, right past the gate (only
plain right / only this one right, p):

                    default scene (1842)     --overlap --rcs --rcs-overlap (1791)
    plain           1788                     1648
    plain+slips     1791 (6/9 .61)           1651 (12/15 .70)
    steps           1803 (6/21 .01)          1647 (32/31 1.0)
    steps+slips     1808 (6/26 .001)         1667 (24/43 .03)

It is, by 20 and 19 windows, against 17 and 15 on offset 777. The 7 fans
it lost at 0.3 on the hardest scene do not come back: 290 -> 289 (5/4).
On the default scene the gain is mostly people at noise 1.0, 121 -> 131
(0/10). On the hardest it is spread thin, the largest being fans at 0.1,
292 -> 299 (0/7).

Slips next to the plain rate do nothing here, so yesterday's 0.04 for
that column was probably luck. The phase-step rate on its own is ahead on the
default scene only; on the hardest scene it needs the slip count.

Width 2 and penalty 1e-5 were picked with the plain rate. Cross-validated
again with the new features (scratch, 300 fit windows), nothing else
tried is better: 0.916 on the hardest scene and 0.979 on the default one,
against 0.915 and 0.970 with the plain rate.

So steps+slips is the default in classifier.py, and `--phase-steps` and
`--slips` are gone from it. `--plain-rate` is the old set, and its output
on 20 windows matches the old default. Right per 100 on offset 777, old ->
new:

                                    0.1                 0.3                 1.0
    default           person    100 -> 100           99 -> 99            50 -> 51
                      pet        94 -> 93            37 -> 38             4 -> 4
                      fan       100 -> 100           98 -> 98            15 -> 16
    --overlap --rcs   person     94 -> 94            72 -> 78            30 -> 31
    --rcs-overlap     pet        86 -> 86            43 -> 43            11 -> 11
                      fan        98 -> 99            99 -> 95            15 -> 14

People gain 6 and fans lose 4 at 0.3 on the hardest scene. These are the
first 100 of the windows that showed the 7 lost fans yesterday, and the
fresh ones do not show it.

--empty 3000: 27 alarms as before, 1 named person instead of 2.
--person-rcs-db -6.6 at 0.3: people 92 on the default scene (88 before)
and 85 with --overlap --rcs (84), but there 10 of 100 fans now read as a
person.

--compare models now runs on the new features. The linear model does
worse with them on the hardest scene (300 windows, offset 777, past the
gate: 1532 -> 1487 of 1771), so the kernel's lead there grows to 1633
(32/178). On the default scene it is linear 1712, kernel 1800 of 1842.
Fitted on one scene and counted on the other (RCS included, scratch):
hardest to default 1765 -> 1811 of 1842, default to hardest 1413 -> 1487
of 1771. Both kernel numbers are about 10 below the ones from 12-23 with
the plain rate (1821 and 1500), so the new features carry over to a
different scene slightly worse.

## 2026-12-26

Every breath so far had the same period and depth. `sim.irregular_breathing`
draws both per breath, lognormal, with the spread measured on people awake
at rest (Dellaca et al. 2015: coefficient of variation 0.24 for the period
and 0.30 for the tidal volume; Tobin et al. 1988 found 0.21 for the
frequency and 0.33). The full references are in energy_threshold.py. Pets
get the same spread, for want of a number.

The rate to compare with is now the one the window had, breaths gone by
over time, since 4 to 7 uneven breaths do not average to the drawn rate.
`breathing_rate.py --trials 300`, with and without `--irregular`, share
within 1 breath a minute on the windows CFAR flags, auto cut. "True chest"
is the same spectral peak on the simulated chest range itself, no radar and
no noise:

                       steady    irregular   irregular,      irregular,
                                             --phase-steps   true chest
    person    0.1       1.00       0.50         0.52            0.52
              0.3       0.99       0.45         0.49            0.52
              1.0       0.82       0.33         0.45            0.48
    pet       0.1       0.87       0.30         0.32            0.34
              0.3       0.75       0.20         0.27            0.34

The radar is not the problem. At noise 0.1 the chest phase gives the same
answer as the chest itself, and both are off by a median of 1 breath a
minute for people. When the periods differ the spectrum has no single line
at the mean rate but a hump, and its highest point probably follows the
deepest breaths (not checked). So the 98 to 100 % measured so far
was the estimator on a signal that suits it.

Counting breaths in the phase should do better, since the rate is defined
by the count. Not tried yet.

Then the classifier, `--trials 300` on seed offset 777, with irregular
breaths in the counted windows only (`--irregular counted`) and in the
fit windows as well (`--irregular`). Right past the gate:

    fitted on    counted on    default scene    --overlap --rcs --rcs-overlap
    steady       steady        1800 of 1842     1633 of 1771
    steady       irregular     1792 of 1847     1618 of 1770
    irregular    irregular     1792 of 1847     1619 of 1770

A loss of under 1 in 100, and fitting on irregular breaths does not get
it back. The largest single change is pets at 0.1 on the hardest scene,
253 -> 239 of 300, with 9 more of them read as a person; people there go
280 -> 281. At noise 0.1 the peak ratio, the RCS and the slips barely
move, the depth moves by a median of 0.3 to 0.7 mm and the phase-step
rate by 1.5 to 2.2 breaths a minute, all less than the spread within a
class. The defaults stay on steady breathing, so the tables hold.

## 2026-12-27

Counting breaths, as planned yesterday. `vitals.counted_rate_hz` finds the
turning points of the band-passed phase and divides the half breaths
between the first and the last by the time between them. Share within 1
breath a minute on the windows CFAR flags, `breathing_rate.py --trials
300`, peak (auto cut) -> counted. Tuned on the default seeds, so
`--seed-offset 777` is the column to believe:

                     steady                        --irregular
                     default       offset 777      default       offset 777
    person    0.1    1.00 -> 1.00  1.00 -> 1.00    0.50 -> 0.96  0.54 -> 0.97
              0.3    0.99 -> 0.96  0.95 -> 0.97    0.45 -> 0.85  0.48 -> 0.83
              1.0    0.82 -> 0.83  0.85 -> 0.88    0.33 -> 0.71  0.39 -> 0.67
    pet       0.1    0.87 -> 0.84  0.87 -> 0.85    0.30 -> 0.76  0.28 -> 0.75
              0.3    0.75 -> 0.71  0.72 -> 0.68    0.20 -> 0.62  0.23 -> 0.57

On the true chest range with irregular breaths the count gets 0.97, where
the peak gets 0.54 for people and 0.35 for pets, so what the count still
loses is noise and slips. On steady breathing it costs pets 2 to 4 points
and its median error is larger (0.12 against 0.04 breaths a minute at
noise 0.1), since only two turning points set the time.

Tried on the same cached phases, default seeds, mean share over the five
irregular rows above:

- Threshold on a turn of 0.1 to 0.3 of the swing, upper band edge 1.0 or
  1.25 Hz, lower edge none, 0.05 or 0.1 Hz. 0.2, 1.0 and 0.1 were best at
  0.78; without the lower edge 0.76 at best.
- Working out the fraction of a breath at each end from the phase (an
  arccos of the swing) instead of leaving the ends out: worse even without
  noise, 0.87 against 0.95 for people at a threshold of 0.3, since the
  depth of the cut breath is not known.
- The turns of the analytic signal (Hilbert) after a 0.08 to 0.8 Hz
  band-pass: 0.36, no better than the peak.
- A running median over the phase steps to take out the slips, before
  counting: 0.75 at best with no band-pass.

The classifier still uses the phase-step peak. Whether the counted rate
helps it on irregular breaths is not measured.

## 2026-12-28

The counted rate in the classifier. `classifier.py --compare rates` fits
the default features, the same with the counted rate in place of the
phase-step rate, with both, and with no rate at all. `--trials 300`, seed
offset 777, right past the gate (only the default right / only this one
right, p):

                             steps+slips   counted+slips      both+slips         no rate
    default scene
      steady                 1800          1797 (14/11 .69)   1804 (4/8 .39)     1775 (35/10 <.001)
      --irregular            1792          1796 (10/14 .54)   1793 (8/9 1.0)     1762 (47/17 <.001)
      --irregular counted    1792          1789 (16/13 .71)   1790 (9/7 .80)     -
    --overlap --rcs --rcs-overlap
      steady                 1633          1614 (32/13 .007)  1625 (25/17 .28)   1616 (37/20 .03)
      --irregular            1619          1629 (26/36 .25)   1621 (20/22 .88)   1615 (33/29 .70)
      --irregular counted    1618          1615 (35/32 .81)   1609 (28/19 .24)   -

(of 1842 and 1847 windows on the default scene, 1771 and 1770 on the
hardest.) A dash is not run.

The counted rate does not help. On irregular breaths it is within 1 breath
a minute for 97 % of people at noise 0.1 against 54 % for the plain peak,
yet swapping it in for the phase-step rate moves the total by 4 and 10
windows, no more than chance. On the hardest scene with steady
breathing it is worse, by 19.

The last column shows why there was little to gain. Without any rate the
classifier loses 25 to 30 windows of about 1845 on the default scene,
where people always breathe slower than pets, and 4 to 17 of 1770 on the
hardest, where the two ranges overlap and a person and a pet can both
breathe at 0.3 Hz. The other features do most of the work, so a better
reading of the rate probably cannot add much either.

The phase-step rate stays in the classifier, and the counted rate stays
the one to read when the rate itself is wanted. Nothing was picked from
this table, so no fresh seed offset was spent on it.

## 2026-12-30

Several chirps per frame. `ChirpConfig.chirps_per_frame` and
`chirp_period_s` (60 us, assumed) put a short burst at the start of each
50 ms frame, every target moves on between the chirps, and
`rangeproc.average_chirps` takes the coherent mean before the range FFT.
Windows flagged by CFAR out of 100, `cfar_range.py --chirps 1 4 16`
(default scene and seeds; the three rows of a noise level share their
windows and noise):

    noise   chirps   empty   person   pet   fan
    0.3      1       1       100       46    99
             4       2       100       84    99
            16       0       100      100    59
    1.0      1       1        48        7    10
             4       2        87       22    26
            16       0       100       57     4
    3.0      1       1        10        2     0
             4       2        33        1     1
            16       0        63       13     2

People and pets gain what a lower noise level would give them. A chest
moves 10 um at most over the 1 ms that 16 chirps take, so only the noise
averages down, by 4 in amplitude.

Fans gain at 4 chirps and lose at 16. A blade is brightest when it lies
across the line of sight, which is also when it moves straight along it:
at 80 to 200 rpm the outermost segment does 5 to 12.5 m/s and the innermost
1.9 to 4.8 m/s, a little less for the slant down to the radar. The mean of
16 chirps has its first null at lambda / (2 x 16 x 60 us) = 2.5 m/s and
passes little above it; with 4 chirps the null is at 10 m/s.

A fan that CFAR does not flag is called empty, which is the right answer
to "is someone there". But 59 fans at 0.3 still get through, fainter than
before, and what the classifier makes of those is not measured. It has not
seen averaged windows yet, so the default stays at one chirp.

The classifier on averaged chirps, `classifier.py --chirps 1 4 16`, with
and without `--overlap --rcs --rcs-overlap`. Each number of chirps has its
own CFAR gate and its own fit on the default seeds; counted on seed offset
777, 100 windows per scene and noise. Windows named right, and after the
slash those CFAR did not flag:

                     default scene            hardest scene
    noise   chirps   person   pet     fan     person   pet     fan
    0.1      1       100/0   100/0    99/0     92/0    91/3    99/0
             4       100/0   100/0   100/0     94/0    96/0    99/0
            16       100/0   100/0    99/0     94/0    96/0   100/0
    0.3      1        99/1    41/54   94/1     79/11   48/48   93/1
             4       100/0    73/24   96/1     95/0    78/17   98/1
            16       100/0   100/0    60/39    94/0    94/0    61/39
    1.0      1        46/51    3/96   12/88    33/61    5/92    9/88
             4        83/13   20/80   30/68    60/36   25/70   32/68
            16        98/0    49/49    3/97    92/5    56/39    2/97

The gate does nearly all of it. Of the windows past it, 594 of 609, 702 of
714 and 709 of 715 are named right on the default scene with 1, 4 and 16
chirps, and 549 of 596, 677 of 708 and 689 of 720 on the hardest. So the
windows CFAR gains are named as well as the ones it had.

The worry was the fans that 16 chirps leave, faint and with their
brightest flashes gone. They are not taken for people: at 0.3 all but 1 of
the 61 flagged on the default scene are named fan, and all 61 on the
hardest. Fans named person or pet, of 300, go 6 / 5 / 2 on the default
scene and 10 / 2 / 1 on the hardest.

Against one chirp on the same windows, 4 is behind in no row. 16 is behind
on fans, at 0.3 (36 lost, 2 gained on the default scene) and at 1.0 (9 and
0), and nearly all of those read empty. If the question is only whether someone
is there, that costs nothing.

The default stays at one chirp for now. Changing it means redoing every
table and figure in one go.

## 2026-12-31

16 chirps per frame are the default in `classifier.py` now (`--chirps 1`
gives the old output back). 4 would have kept the fans, but a fan read as
an empty room is no false alarm, and people named right at noise 1.0 on
the hardest scene go 33 / 60 / 92 with 1 / 4 / 16. All the classifier
tables in HOW_IT_WORKS and the three figures are redone.

First the simulator got faster, or each table would have taken about 25 min:
two short exponentials instead of one per sample in `if_frames`, and each
window simulated once for all noise levels, which had been drawing the same
scene and noise three times. Counts did not move.

The choices made on one chirp, checked again on 16. 300 windows, right past
the gate (only the first right / only this one right, p):

                                     default scene         hardest scene
    offset 777, windows flagged      2138                  2127
      linear softmax                 2040                  1951
      kernel                         2124 (2/86 <.001)     1997 (14/60 <.001)
      plain rate                     2115                  1982
      phase steps + slips            2124 (3/12 .04)       1997 (11/26 .02)
      fitted-sine depth, plain rate  2116 (9/10 1.0)       2000 (4/22 .001)
      picked depth, plain rate       2113 (9/7 .80)        1998 (1/17 <.001)
    offset 1554, windows flagged     2149                  2145
      plain rate                     2133                  1999
      phase steps + slips            2136 (6/9 .61)        2015 (9/25 .009)
      fitted-sine depth, plain rate  2138 (5/10 .30)       2003 (9/13 .52)
      picked depth, plain rate       2137 (4/8 .39)        2006 (10/17 .25)

The kernel and the phase-step rate stand. The fitted and picked depths look
good on the hardest scene at 777 and lose that on 1554, so the std stays.
One thing I did not expect: at noise 0.1 on the hardest scene the linear
model names 290 people in 300 right and the kernel 284. It gives that back
on pets (265 against 274) and fans (290 against 299).

The counted rate is the one that changed its answer. Irregular breaths in
the fit and the counted windows, against phase steps:

    default scene    2121 -> 2116 (8/3 p .23)
    hardest scene    1959 -> 1984 (18/43 p .002)

With one chirp the second was 1619 -> 1629, p 0.25. With breaths steady in
the fit and irregular in the count it is 1963 -> 1978, p 0.10. Not adopted:
it is one of several sets tried on windows used many times over. It wants
one count on a fresh offset.

Empty rooms: 33 alarms in 3000, 4 named pet and 29 fan.

## 2027-01-01

`breathing_rate.py` and `breath_depth.py` average 16 chirps per frame now,
like the classifier. `--chirps 1` gives the old output back. Both also
simulate a window once for all noise levels, with the same counts as before.

300 windows, offset 777, past CFAR, irregular breaths, within 1 breath a
minute with the auto cut. n is how many windows CFAR flagged.

                     1 chirp              4 chirps             16 chirps
           noise     n  peak  counted     n  peak  counted     n  peak  counted
    people   0.1   300  0.54     0.97   300  0.53     0.97   300  0.54     0.97
             0.3   300  0.48     0.83   300  0.52     0.96   300  0.55     0.97
             1.0   144  0.39     0.67   265  0.39     0.78   300  0.51     0.91
             3.0    31  0.06     0.35    96  0.32     0.65   199  0.44     0.66
    pets     0.1   294  0.28     0.75   300  0.34     0.96   300  0.40     0.97
             0.3   155  0.23     0.57   240  0.23     0.68   300  0.36     0.88
             1.0    18  0.06     0.11    73  0.18     0.41   165  0.31     0.64
             3.0     2  0.00     0.00     3  0.00     0.00    48  0.12     0.27

16 chirps take the noise down by 4, so 16 at noise 1.0 should look like 1 at
0.25, and it does: people 0.91 there, between 0.97 and 0.83. The counted rate
reaches what it gets on the true chest motion (0.97) for people up to 0.3 and
for pets at 0.1. The peak cannot pass 0.55 on uneven breaths however little
noise there is, which is the reason to count.

The drawn scenes are not the same windows from one column to the next: more
chirps use up more noise samples, so only the first window of each scene
matches. The true-chest peak for pets moves between 0.34 and 0.39 from
that alone, so differences of a few points mean nothing here.

Steady breaths, plain peak with the auto cut: people 1.00 / 1.00 / 0.99 and
pets 1.00 / 0.95 / 0.78 at 0.1 / 0.3 / 1.0 (one chirp: 1.00 / 0.95 / 0.85 and
0.87 / 0.72 / 0.10). With `--phase-steps` the pets go to 1.00 / 1.00 / 0.94.

Depth, same windows with steady breaths: pets with slips at 0.3 went from 44
of 152 to 33 of 300, people at 1.0 from 96 of 141 to 75 of 300. Within 1 mm
by the picked depth, people at 1.0 0.74 -> 0.96, pets at 1.0 0.48 -> 0.91.
The pick still beats the fit on people and the std on pets, as with one
chirp; its 3.5 mm split was not tuned again.

## 2027-01-02

The counted rate against the phase-step rate, once more. The rule, written
before the run: fit on offset 0 as always, count on offset 2331, which
nothing has used, 300 windows, 16 chirps, `--compare rates`. The counted
rate becomes the default only if, with irregular breaths, it gets more
windows right on the hardest scene with p < 0.05 and not fewer on the
default scene with p < 0.05. Steady breaths are counted too and have to
pass the second test on both scenes, since the tables in the README are on
steady breaths. One run, whatever it says.

Right past the gate (only phase steps right / only this one right, p):

                       flagged  phase steps  counted             no rate
    irregular breaths
      default scene    2146     2121         2111 (19/9 .09)     2096 (31/6 <.001)
      hardest scene    2155     2017         2021 (21/25 .66)    2013 (33/29 .70)
    steady breaths
      default scene    2148     2132         2134 (3/5 .73)      2123 (12/3 .04)
      hardest scene    2152     2031         2027 (15/11 .56)    2018 (29/16 .07)

Not adopted: it fails the first test. The 25 windows it gained on the
hardest scene at offset 777 are 4 here. The models are the same ones as on
12-31, fitted on the same windows, so only the counted windows changed, and
p = 0.002 from one of several sets on windows used that often was worth
less than it looked.

With irregular breaths, where it gains is pets at noise 0.1 on the hardest
scene, 278 -> 285 (1/8, p .04), and where it loses is people at 1.0 on both
scenes, 294 -> 290 and 264 -> 258. Neither is much for 18 rows of counts.

Dropping the rate altogether costs 25 windows on the default scene, 20 of
them people at noise 1.0 (294 -> 274), and next to nothing on the hardest.
Having a rate matters a little; which of the two it is does not.
