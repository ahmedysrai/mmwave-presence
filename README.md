# mmwave-presence

Tells whether a person is on the other side of a wall from their
breathing, using a 60 GHz FMCW radar, and separates them from the two
things in a home that look alike to it: a pet and a running ceiling fan.
All signals come from the simulator in `src/mmpresence/sim.py`: one
receive channel, one 51 us chirp every 50 ms, 20 s per decision, a wall
that takes 3 dB each way.

A detector that only looks for motion is no use here. Set to stay quiet
in an empty room, it reports 94 of 100 pets and every fan as present at
the lowest noise level below. This one first asks whether anything moves
(CFAR over range), then names what moved from the strength, Doppler
spectrum and phase of that range bin: person, pet or fan.

![Classifier confusion matrices with overlapping breathing and RCS](figures/confusion_overlap_rcs_rcs-overlap.png)

Rows are what was in the room and columns what the radar said, on 100
windows each that the classifier was not fitted on. This is the hardest
of the scenes: person and pet overlap in breathing rate (0.2 to 0.5 Hz
against 0.25 to 0.67 Hz), chest motion (3 to 10 mm against 1 to 5 mm)
and radar cross-section (-10 to 0 dBsm against -20 to -5 dBsm). The
noise scale is arbitrary; for a sense of it, a -3 dBsm person at noise
1.0 is seen out to about 2.5 m and lost beyond 3.5 m.

On an easier scene, where people always breathe slower and deeper than
pets, noise 0.1 gives 100 people, 93 pets and 100 fans right. An empty room
raises an alarm in 27 of 3000 windows (0.9 %), at any noise level, and
CFAR is set for 1 %.

## Where it goes wrong

- Weak pets are missed before the classifier sees them: at noise 0.3,
  47 of 100 in the figure above, and 25 of the 31 under -15 dBsm.
- A person and a pet with the same cross-section are hard to separate. In
  the -10 to -5 dBsm band that both can have, 53 of 58 people and 29 of
  35 pets are named correctly at noise 0.1, and 10 of the 12 person/pet
  mix-ups fall in that band.
- The person's cross-section is checked against published measurements.
  The pet's, the fan blades' and the wall loss are assumptions, and a
  large dog may well return more than the range used here.
- At noise 0.3, 8 of 100 people are called fans and 4 of 100 fans are
  called people.
- Breathing is a steady sine, nobody shifts in their seat, and there is
  no multipath. Letting each breath differ as it does in resting adults
  costs the classifier under 1 window in 100 and the breathing rate rather
  more (below). The classifier is tested on the same simulator it was
  fitted on, so none of these numbers include a mismatch with a real
  room.

## Breathing rate and the fan

The breathing rate is read from the phase of the chest's range bin by
counting breaths: the turning points of the phase, over the time between
the first and the last. For people that CFAR finds, with the period and
depth changing from breath to breath as measured in resting adults, it is
within 1 breath a minute 97 % of the time at noise 0.1, 83 % at 0.3 and
67 % at 1.0. The highest peak of the phase spectrum gets 54, 48 and 39 %
on the same windows, because uneven breaths have no single spectral line.
When people breathe perfectly steadily the two are within 3 points of each
other.

A fan is told apart by its Doppler spectrum. The blades flash past much
faster than the 20 Hz chirp rate can follow, so their echo aliases over
the whole +-10 Hz span, while breathing stays below about 4 Hz:

![Doppler spectrum of a person and two fans](figures/fan_spectrum.png)

At 100 rpm the blades pass 5 times a second, which divides 20 Hz, and the
flat spectrum collapses into a few lines.

## Running it

```
pip install -e '.[dev]'
pytest

# the confusion matrices above, about 2 min
python experiments/classifier.py --overlap --rcs --rcs-overlap --plot
# the same split by cross-section
python experiments/classifier.py --overlap --rcs --rcs-overlap --by-rcs --plot
# the easier scene, and the 3000 empty rooms (about 6 min)
python experiments/classifier.py --empty 3000

python experiments/energy_threshold.py   # motion only, about 1 min
# the breathing rate, about 40 s
python experiments/breathing_rate.py --irregular --trials 300 --seed-offset 777
python experiments/fan_spectrum.py       # the Doppler figure, about 15 s
```

Each script in `experiments/` lists its other options and what they are
for at the top of the file.

HOW_IT_WORKS.md goes through the signal chain, the reason for each step,
what the simulation assumes, and the command behind every result.
NOTES.md is the dated log of what was tried, including what did not help.

MIT licence.
