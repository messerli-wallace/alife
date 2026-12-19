# Wild world search: what the parameters did (Dec 17–18 2026)

Two overnight runs of `tools/world_search.py --wild`:

| run | GPUs | world size | ticks | worlds | kept in archive |
|---|---|---|---|---|---|
| local, 256 | 1 desktop GPU + 2 T4s | 256² (≈24k cells) | 25 000 | 664 | 198 |
| Colab, 768 | A100 40 GB, 4 at a time | 768² (≈60–220k cells) | 30 000 | 71 | 46 |

Each world drew 72 parameters at random or mutated a good one (physics plus the extra mechanics, including poop).
Score = how unlike the archive it looks, how alive it is, swimmers and tadpoles.
Across the 735 worlds, 230 died or failed and 505 lived to be scored.

## Best worlds

| world | run | score | what it does |
|---|---|---|---|
| w00069 | 768 | 0.53 | **554 swimmers, 2 tadpoles**: the most swimmers yet, all poop off |
| w00477 | 256 | 0.53 | cross-shaped colony, a tadpole, 132 swimmers, poop 4.4 into the waste chemicals |
| w00595 | 256 | 0.49 | round colonies with dark rims, tadpole |
| w00294 | 256 | 0.49 | membrane-ringed colonies, tadpole |
| w00003 | 256 | 0.48 | first world with a full tadpole (tadpole-best 1.0) |
| w00168 | 256 | 0.48 | 265 swimmers in groups of 3–5 cells, tadpole |
| w00552, w00177 | 256 | 0.38 | poop into the separate dung chemical: brown pellets among the colonies |
| w00076 / w00673 / w00262 | 256 | 0.37–0.39 | about 300 swimmers each |

Tadpoles (round head plus tail) turned up in 7 worlds: w00003, w00168, w00224, w00294, w00477, w00595 (256) and w00069 (768).

## What helps (good worlds compared with all living worlds)

How to read the table: "pos" is where the middle value sits in the parameter's range across all worlds (0 = low end, 1 = high end).
The top worlds are the best 15% by score.

| parameter | top 15% pos | all-alive pos | top worlds' middle value | reading |
|---|---|---|---|---|
| `n-init` | 0.71 | 0.31 | 17 700 (on 256²) | **start dense.** Sparse starts die more often and rarely get interesting |
| `sig-wave` | 0.00 | 0.33 | 0 | waves on the signal channels never appear in a top world |
| `chem-push` | 0.72 | 0.52 | 1.46 | strong chemical push helps (bodies and swimming) |
| `noise` | 0.20 | 0.38 | 0.06 | keep motion noise low |
| `diff-max` | 0.42 | 0.26 | 0.16 | some fast-spreading channels help |
| `push-free` | 0.39 | 0.25 | 30 | |
| `sun-elong` | 0.07 | 0.19 | 1.7 | round suns beat long stripes |
| `signals` | 0.73 | 0.67 | 16 | fewer than about 8 signal channels: worlds die more often |

## What kills worlds (death rate at the low or high third of a range)

- `recycle` low: 55% die, compared with 18% when it is high. Recycling waste is a big survival factor.
- `absorb-max` low: 42% die.
- `merge` on: 52% die, `age-rate` > 0: 43%, `push-grad` > 0: 39%, `sun-jump` = 1: 38%. The dead worlds' middle value is "on" for these; the top worlds all have them off.
- `wrap` = 0 (walls): the dead worlds' middle value is walls, the living worlds' is wrap-around.
- `brain-cost` high: 41% die. `lifespan` short: 40% die. `satiety` high: 42% die.
- `signals` few: 45% die.

## Poop

| | worlds | alive | mean score | in the top 15% |
|---|---|---|---|---|
| poop off | 347 | 74% | 0.123 | 47 |
| poop on | 356 | 63% | 0.101 | 24 |
| into the waste chemicals (`poop-ch -1`) | 180 | 56% | 0.094 | |
| into its own dung chemical (`poop-ch -2`) | 176 | 70% | 0.107 | |

- Poop costs a little survival on average, but the single best 256² world (w00477) poops.
- Sending it to its own dung chemical is safer than dumping it into the waste chemicals. Only that version shows visible pellets.
- Fast dung decay (`poop-decay` high) goes with more deaths (41%). Slow decay (around 0.0005–0.001) keeps the pellets on screen and the worlds alive.

## Habitats, currents and drift (crazy search v2, Dec 18)

`--crazy` added six physics settings: `biome` / `biome-k` (habitats: each place decays each chemical at its own rate), `flow-x` / `flow-y` (a current that carries the chemicals), `drift` (the current also carries the cells) and `diff-cap` (a ceiling on diffusion). 505 worlds at 256², 25k ticks, scored as before (`runs/wsearch5/state.json`, archive of 138).

| | worlds | alive | mean pop | archive rate (all) | archive rate (living) | swimmers (living) |
|---|---|---|---|---|---|---|
| habitats off | 180 | 86% | 13,496 | 46% | 54% | 37.9 |
| habitats on | 325 | 44% | 6,190 | 29% | 66% | 11.4 |
| no current | 123 | 93% | 13,925 | 42% | 46% | 35.3 |
| current on | 382 | 48% | 7,142 | 33% | 68% | 18.7 |
| no drift | 179 | – | – | 49% | 56% | 31.6 |
| drift > 0.5 | 146 | – | – | 22% | 74% | 3.8 |

- On random parameters, habitats and currents kill about half the worlds. The survivors are more often new, and more of them enter the archive.
- Hand-picked worlds go the other way. Same seed (w00168, 256²): uniform physics crashed to 3,487 cells, and `biome 1.5` held 23,967. Habitats rescue worlds that are already good; they don't rescue random ones.
- Drift (cells carried by the current) all but removes swimmers. Keep `drift` ≤ 0.3, or 0.
- `diff-cap 0.125` removes the checkerboard pattern in the tissue render. Worlds with a lower cap (< 0.125) died more often (50% vs 38%).
- Fraser-like 1024² films with several species bodies in one world: w00069 with `biome 1.5`, w00168 with `biome 1.5`, w00477 with `biome 2 --biome-k 2`, and the foam variant (`kin-cohere 0.5 steric 0.6 steric-r 2`). These are in `runs/fr/films1024` (not in git).
- Next: start habitats from known-good worlds (seed + `biome 1–2`) instead of drawing them at random, and keep currents without drift.

## Search v4 with a target (12-19): likeness to w00354

`world_search.py --target tools/search/targets/w00354-z.json` adds 2 x the CLIP similarity between a world's late frames and w00354's (a 256² world with membrane-bound cells and structure inside) to the score. On the v2 archive this likeness spreads 0.47–0.97, so it separates cell-like worlds from the rest. The surrogate switches from predicting open-endedness to predicting the full score once 30 worlds have a likeness. Two runs from the same seeds (w00354 and its relatives): `runs/wsearch7` (T4s, 153 worlds) and `runs/wsearch7-wild` (R9700, 270 worlds, 50% random draws, sigma 0.25), plus about 155 on a Colab L4.

| how the world was made | worlds (R9700 run) | mean likeness | likeness > 0.9 |
|---|---|---|---|
| habitat graft of an archive world | 158 | 0.857 | 43 (27%) |
| parameter mutant | 70 | 0.791 | 3 (4%) |
| random draw | 26 (20 screened out) | 0.63 | 0 |

The T4 run agrees: grafts 25% over 0.9, mutants 12.5%.

- The average likeness of new worlds did not rise over the night (0.82–0.84 per block of 25). The archive filled with a family of w00354 descendants instead. Seven generations of grafts (w00000 → w00051 → w00060 → w00114 → w00153 → w00208 → w00223) kept the membrane and the inner granules.
- Grafting habitats (`biome` 0.5–1, `biome-k` 1–4, light currents) onto a good world is the best way found so far to make more worlds like it.
- The early screen (3,000 ticks) dropped 33 of 423 worlds, most of them random draws.
- At 1024² (same parameters, cells scaled with the area), w00223, w00057 and wsearch7/w00090 keep their look: oval cells with a clear membrane, some with a dark core (w00223); dark striated bodies next to pale loose ones (w00057); big striped cells (w00090). w00137 changes at 1024²: the green sheet becomes lumpy, grainy amoeba-like bodies. Films: `runs/finds` (not in git).
- Follow-up (`runs/wsearch8-graft`, 56 worlds in an hour on the R9700): `--graft 0.8 --random 0`, seeded from the 6 best worlds of the night. 29 of 45 grafts (64%) scored over 0.9, mean likeness 0.908, against 27% and 0.857 in the night run. This run also started from a better archive and had no random draws, so not all of the gain comes from grafting. To make more cell-like worlds, use `--graft 0.8` with seeds from this family.

## Next things to try

- Seed the next search from w00069, w00477, w00168 and w00595. Fix `n-init` high, `sig-wave` 0, `wrap` 1 and `recycle` ≥ 0.3, and spend the randomness on the rest.
- Large worlds pay off: the only 768² world with tadpoles had 4× the swimmers of any 256² world. Spend A100 time on 768–1024² worlds seeded from the winners above, not on random draws.
- Poop: keep `poop-ch -2`, with `poop-decay` 0.0003–0.001.

Raw data: `runs/wsearch4/state.json`, `runs/wild768/.../state.json` (not in git). Regenerate the tables with `python tools/search/param_findings.py <state.json> ...`.
