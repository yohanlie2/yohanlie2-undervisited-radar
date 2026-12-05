# Undervisited Radar — Rank the Next Roblox Breakout

An offline program (Node 22, standard library only) that reads one simulated
snapshot of Roblox game records and writes the up-to-10 games under 25,000
visits most likely to pass 100,000 visits within the next 30 days.

## How it works

**1. Features.** For each eligible game it measures the shape of its last 14
days of daily visits, spike-cleaned: a robust recent level (median of the
last 4 days), a log-slope of the winsorized series (each day capped at 3x the
series median, so one huge day cannot fake growth), growth from its first
days to now, a last-3-days acceleration, the biggest day's share of visits,
and how consistent the last week was. Staying power shows in the favorites
share and the session length; youth shows in the days since release and a
new-launch flag. A snapshot-level feature, the platform drift (the median
game growing or shrinking week over week), tells a viral week from a quiet
one and from a week where nothing broke out.

**2. A gradient-boosted ensemble.** Forty small trees (depth 3, log-loss,
fitted on the kit's 12 public practice snapshots) turn the features into a
breakout probability per game. The trees are fixed constants in `main.ts`, so
two runs write the same bytes. No libraries, no network, no randomness.

**3. A gate and a list length.** When the platform is drifting down hard
(drift under 0.90) the week looks empty, so the answer is the empty list —
on an empty week any pick scores 0 and the empty list scores 1. Otherwise
the list length follows the drift: 3 picks on a quiet week, 6 on a normal
one, 10 on a viral one. Picking ten games on a week with only two breakouts
dilutes the score, so the length matters as much as the ranking.

## Results on the public examples

All 13 dev examples pass (leave-one-snapshot-out estimate on the 12
practice weeks: 11 of 12 pass, 88 of 96 points):

| case | kind | score | bar | result |
| ---- | ---- | ----- | --- | ------ |
| ex1 | example | 1.0000 | 1 | pass |
| p01–p03 | quiet | 0.53–0.77 | 0.4 | pass |
| p04–p06 | normal | 0.59–0.73 | 0.4 | pass |
| p07–p09 | viral | 0.86–1.00 | 0.4 | pass |
| p10–p12 | empty | 1.0000 | 0.4 | pass (empty list) |

Runtime is about 0.2 s per case, far under the 2 s cap, and byte-identical
across runs.

## Run it

The grader runs `node main.ts` with no arguments: the case's snapshot is the
only `.in` file in `/input` and the answer goes to `/output/<id>.out`.
Locally, pass the paths instead:

```
node main.ts examples/input/p01.in /tmp/out/p01.out
```

Score an answer with the kit's checker:

```
node <kit>/examples/reference/checker/pack/main.ts <input> <reference> <answer>
```
