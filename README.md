# mmwave-presence

Presence sensing through a wall with a 60 GHz FMCW radar: detect people from
their breathing and tell them apart from pets and ceiling fans.

The project is simulation based. So far there is an IF signal simulator for
point targets, the range FFT, the Doppler FFT over slow time, and a crude
presence check (motion energy after static clutter removal, against a fixed
threshold) run on four scenes: an empty room, a breathing person, a
breathing pet and a ceiling fan. The energy check passes a pet as a person
whenever the pet is close enough to be seen, which is the case the
classifier has to handle. Without noise, a ceiling fan spreads evenly over
the whole +-10 Hz Doppler span while breathing stays below about 4 Hz.
Taking that flat floor off the power below 4 Hz cuts the fan false alarms
from 17 to 0 in 100 at the 1.0 noise level, for 46 people detected against
51 with the energy check.

![Doppler spectrum of a person and two fans](figures/fan_spectrum.png)

The fans left over the excess threshold at low noise are the near, strong ones:
at most speeds the fan's spectrum looks like noise (183 rpm above), and
only when the blade-pass rate divides the 20 Hz frame rate does it fold
into a few clean lines (100 rpm).
Dividing the excess by its own scatter in the empty room
(`low_band_score`) clears those fans too (34 -> 0 in 100 at noise 0.1),
and its empty-room threshold stays the same at every noise level. It
detects fewer people when the noise is high (41 against 46 at 1.0);
NOTES.md has the table. Setting the thresholds from the 99th percentile
of 1000 empty windows, rather than the largest of 100, gets back only
two of those people (43 at 1.0), so the gap is in the score's empty-room
tail and not in how few windows set the threshold. That tail comes from
the max over range picking bins whose floor spread came out low by chance.
With the spread raised to the median of the 8 range bins either side
(`--pool 8`) the score detects 49 people at noise 1.0, the same as the
excess, and still lets no fan through at any noise level.

A fixed energy threshold only holds at the noise level it was learned at.
Cell-averaging CFAR over range (`cfar.ca_cfar`) sets each bin's threshold
from the bins around it instead. With the energy threshold learned at
noise 1.0, both detect 51 people there, but at 3.0 the fixed threshold
fires on all 100 empty rooms while CFAR fires on none and still finds 12
people. CFAR on energy passes fans just as the energy check does.

The breathing rate comes from the unwrapped phase of the strongest
moving range bin (`vitals.breathing_rate_hz`). At noise 0.1 it is within
1 breath a minute of the simulated rate for all 100 people, at 0.3 for
86. At 1.0 it holds for only half of the people CFAR detects, and the
wrong estimates sit at the bottom of the band, which looks like noise
slipping the unwrapped phase by 2 pi. Low-passing the chest bin at 4 Hz
before reading the phase raises that to 78 %, and pets at noise 0.3
from 40 % to 68 %. Pets do better with a 2 Hz cut, which is too narrow
for a deep person breath, so `lowpass_hz="auto"` sets the cut in each
window from how far the chest bin spreads in Doppler: 82 % of people at
1.0 and 79 % of pets at 0.3. NOTES.md has the tables, also on windows the
auto cut was not tuned on.

To tell a person from a pet, the breath depth read from the same phase
(`vitals.breath_depth_m`) works far better than the Doppler spread: with
one threshold, held-out windows at noise 0.1 give 99 % of people and
90 % of pets right, against 85 % and 62 % for the spread. The simulated
person and pet breathe at depths that do not overlap, so this measures
how well the depth survives the noise rather than how far apart real
people and pets are.

A small softmax classifier (`classify.fit_softmax`) on five of these
numbers per window (peak to median energy over range, low-band score,
Doppler spread, depth and rate) names what CFAR over range finds:
person, pet or fan, with one model for all noise levels. Windows CFAR
does not flag are empty, so empty rooms keep CFAR's designed 1 % false
alarm rate (1 of 100 held-out empty windows). On held-out windows at
noise 0.1 it gets 98 of 100 people, 86 pets and 98 fans right, where
the energy check calls every pet and fan present. At noise 1.0 CFAR
flags 56 of 100 people and the classifier names 45 of them as people.
NOTES.md has the confusion matrices for each noise level, and the
earlier four-class model without the gate (`--no-gate`).

Those numbers come from a scene where person and pet breathing do not
overlap. With `--overlap`, people breathe at 0.2 to 0.5 Hz and 3 to
10 mm and pets at 0.25 to 0.67 Hz and 1 to 5 mm, and at noise 0.1 the
classifier gets 93 people, 68 pets and 97 fans right; 20 pets read as
people. That is the harder test of person against pet.

`rangeproc.moving_rcs` scales the strongest moving bin's power back by
R^4, so the 10 dB RCS gap between the simulated person and pet is no
longer hidden in the 21 dB that range adds. With it as a sixth feature
(`--rcs`) on the overlapping scene, noise 0.1 gives 99 people, 98 pets
and 98 fans right. Every simulated person has the same RCS and every pet
another, so this shows the estimate holds up over range and noise.
`--rcs-overlap` draws the RCS per window instead, a person at -10 to
0 dBsm and a pet at -20 to -5 dBsm, so a small adult and a large dog
can meet. Then noise 0.1 gives 79 people, 82 pets and 98 fans right
(82, 69 and 98 without the RCS feature), and person against pet is
back to being the hard part. `--by-rcs` splits the person and pet rows
by the RCS each window was given: at noise 0.1 every person read as a
pet and every pet read as a person was drawn in the -10 to -5 dBsm band
the two ranges share.

![Classifier confusion matrices with overlapping breathing and RCS](figures/confusion_overlap_rcs_rcs-overlap.png)

Rows are the true scene and columns what the gated classifier said, on
100 held-out windows per scene at each noise level. `--plot` writes this
figure for any combination of flags; the default scene's is
`figures/confusion.png`. With `--by-rcs` it also plots the share of
people and pets named correctly in each 5 dB band of drawn RCS:

![Person and pet results by drawn RCS](figures/by_rcs_overlap_rcs_rcs-overlap.png)

```
pip install -e .[dev]
pytest
python experiments/energy_threshold.py    # about 40 s
python experiments/energy_threshold.py --person-rcs-db -6.6
python experiments/doppler_spread.py      # about 10 s
python experiments/low_band.py            # about 70 s
python experiments/low_band.py --empty 1000 --quantile 0.99   # about 2 min
python experiments/low_band.py --empty 1000 --quantile 0.99 --pool 8
python experiments/cfar_range.py          # about 45 s
python experiments/breathing_rate.py      # about 15 s
python experiments/breathing_rate.py --lowpass 2
python experiments/breathing_rate.py --noise 0.3 1.0 --trials 200 --seed-offset 777
python experiments/breathing_rate.py --phase-steps
python experiments/breath_depth.py        # about 15 s
python experiments/breath_depth.py --overlap --trials 300 --seed-offset 777
python experiments/person_vs_pet.py      # about 25 s
python experiments/person_vs_pet.py --overlap
python experiments/classifier.py --plot  # about 2 min, writes figures/
python experiments/classifier.py --no-gate
python experiments/classifier.py --overlap
python experiments/classifier.py --overlap --rcs
python experiments/classifier.py --overlap --rcs --rcs-overlap --plot
python experiments/classifier.py --overlap --rcs --rcs-overlap --by-rcs --plot
python experiments/classifier.py --empty 3000  # about 6 min
python experiments/classifier.py --person-rcs-db -6.6
python experiments/classifier.py --phase-steps
python experiments/classifier.py --phase-steps --slips
python experiments/classifier.py --overlap --rcs --rcs-overlap --phase-steps --slips
python experiments/classifier.py --overlap --rcs --rcs-overlap --compare --trials 300
python experiments/classifier.py --overlap --rcs --rcs-overlap --line-depth
python experiments/fan_spectrum.py        # about 15 s, writes figures/
```

Results so far are in NOTES.md. HOW_IT_WORKS.md walks through the chain,
why each step is done the way it is, and what the simulation assumes.
