---
description: Core first-principles scientific mandate, experimental honesty rules, and repo hygiene for the alife project.
---

# Project Rules: First-Principles Artificial Life

## 1. Strictly From Basic Principles (Non-Negotiable)

The goal of this project is **broad, open-ended emergent artificial life** — large worlds where diverse lineages, body plans, and ecologies emerge spontaneously from minimal, uniform physical laws, inspired by Fraser Price's field-only cellular worlds (`DESIGN-fraser.md`).

- **Never hack organisms, shapes, or behaviors into existence.** Do NOT add or turn on bespoke rules designed to force a specific visual motif (e.g., "fish", "tails", "mold", "membranes", or "colonies").
- **Zero direct particle-to-particle interactions.** Everything goes through the multi-channel field tensor (reading, absorbing, writing, diffusing, decaying).
- **No fitness functions or teleology.** Persistence, division, mutation, copy-fidelity costs, energy scarcity, and open-ended space are the only selection pressures.
- **Keep worlds broad.** Default to large worlds (`1024x1024`, hundreds of thousands to millions of cells) with spatially and temporally heterogeneous energy (shifting sunlight) and continuous random spawning, so many distinct ecological niches can coexist in one world. Do NOT shrink to small tiles (`320x320`) or flatten light to overfit a single pattern.

### Strict Minimal Fraser Mode (`--strict-fraser 1`)
Use `--fraser 1 --strict-energy 1 --strict-fraser 1` for pure Fraser-core experiments: the CLI hard-errors on any non-Fraser crutch, override, or spotlight/field-geometry distortion — including direct forces, `--field-force`, `--push-lin`/`--push-free`/`--push-soft`/`--push-grad`, `--gate-softmax`/`--gate-cost`, `--sense-self`/`--sense-inv`, `--rate-min >= 0.99`, `--write-smooth`, `--res-layers`, `--waste-mode`, `--corpse`, `--poison-leak`, `--sun-base`, `--nn-motor`, small herding spotlights (`--sun-radius < 0.35`), racing suns (`sun_speed * res > 0.45`), sun-dominated channel spectra (`--sun-channels > 12`), and short-range-only decay (`--decay-min > 0.005`) — keeping Fraser's minimal 32-channel field, broad/slow Gaussian sunlight, absorption-driven chemistry, binary write gate, and evolving RNN/senses core (while allowing pure 1st-law `--conserve 1`, receptor budget `--gate-budget`, and Drake's Law `--mut-drake`).

### Banned Hack Flags (Must Stay `0` / Off in Research Runs)
Unless running an explicit historical ablation clearly labeled as a control, keep all organism-forcing shortcuts disabled:
- Direct particle interactions / morphology crutches: `--steric 0`, `--predation 0`, `--kin-bite 0`, `--cohere 0`, `--kin-cohere 0`, `--wake-align 0`
- Behavioral / ecological crutches: `--nn-motor 0`, `--waste-trail 0`, `--write-trail 0`, `--goldilocks 0`, `--catalyst 0`, `--coop-abs 0`, `--recoil 0`, `--e-move 0`, `--div-reg 0`, `--div-local 0`, `--signals 0`

### Gatekeeping Test for Any New Engine Knob
Before proposing or implementing any new physics parameter, verify it passes **all four** checks:
1. **Universal law:** It describes a fundamental property of the field, thermodynamics, chemistry, or neural/evolutionary substrate — not a creature behavior.
2. **Morphology-agnostic:** It does not privilege any specific body shape (tails, shells, clusters, carpets).
3. **Field-mediated:** It introduces zero direct particle-to-particle forces or special-case kin checks.
4. **Conservation-safe:** It respects strict energy accounting (`--crowd-share 2 --strict-energy 1`, zero negative field, zero overflow).

## 2. Visual & Scientific Honesty

- **Judge with raw discrete particles first.** Primary inspection and milestone clips must use `--render 0 --dots full` at both wide (`1x`) and zoomed (`4x`, `8x`) scales.
- **Never use Voronoi to disguise noise.** Voronoi rendering (`--dots voronoi`) turns fuzzy particle clouds into organic-looking cellular textures; treat it strictly as an optional artistic lens, never as evidence of emergent structure.
- **Inspect multi-second video frames before making claims.** Never declare emergent organisms from a single still PNG or single-frame `groups`/`swimmers` counts (boiling thermal gas triggers hundreds of transient "groups" that dissolve in 1 second). Always watch consecutive frames of the rendered `--dots full` video and pair visual observations with quantitative ledger and evolution metrics.
- **Check a video's length before opening it.** Run `ffprobe -v error -show_entries format=duration -of csv=p=0 <file>` first. Omit StartTime/EndTime for clips of 15 s or less, and never request a time past the end: it fails with INVALID_MEDIA (HTTP 400) and breaks the whole conversation.
- **Avoid spinning on micro-tweaks.** When a pure-physics run stalls, audit the fundamental math/code/timescales rather than bolting on another flag.

## 3. Known Dead Settings & Parameter Traps (Do Not Repeat)

Every run MUST pass a fast 3,000-tick ignition check (`born > 0`, `ovf 0`, `negative field 0.0`, healthy `gain > upkeep`) before scaling to long/multi-GPU runs. Avoid these empirically verified dead-end combinations:

- **`--xavier-init 1` + `--gate-softmax` in `(0, 4.0]` -> instant tick-0 starvation:** Small Xavier `OFF_ABS` weights flatten softmax to uniform `~0.03` across all 32 channels. Use either `--xavier-init 0` with `--gate-softmax 1..2` (sharp 1-hot receptors) OR `--gate-softmax >= 6.0` / `--gate-budget 6..10` with `--xavier-init 1`.
- **Over-diffused fields (`--diff-max >= 1.0` with `--field-substeps >= 4`, `D_eff = 6..24`) -> boiling static:** Smears every cell's emitted basin flat across 15+ pixels in 1 tick (`self-pull ~ 0.03`), leaving only 1-pixel shot noise (`turn 20–44 deg/tick`). Keep local-basin diffusion tight (`--diff-max 0.04..0.12`, `--field-substeps 1`) with fast sun decay (`--sun-decay 0.035 >> decay-min 0.003`).
- **`--n-src 0` + `--sun-diff 0.0` + strong `--push-free` -> 1-pixel pinhole pinball:** Eating one pixel creates a jagged 1-pixel cliff next to an uneaten pixel, bouncing every dot randomly (`speed ~ 1.0`, `100% moving`) into uniform mist.
- **`--n-src 0` + low `--recycle` (`<= 1.4`) across `4..8` sun channels -> diluted starvation:** Total energy `recycle * res^2` spread uniformly across every pixel and channel yields `0.10–0.35/px`, starving sharp-softmax newborns.
- **`--balance >= 0.72` (or high `--write-max 0.25` with `--balance > 0`) -> tick-0 extinction:** Loses `80–94%` of food before organic channels (`16..31`) populate, while newborns bleed energy writing. Keep `--balance` in `0.35..0.55`, `--write-max <= 0.10`, and `--corpse-ch >= 16`.
- **`--push-basin` under `--gate-budget` / `--gate-softmax` / uniform light -> 60% extinction & zero groups:** Multiplies push by tiny `take` while erasing the gradient it tries to surf.
- **`--push-absorb 1` + `--gate-softmax > 0` + `--field-force 0` -> 31/32-channel force blindness:** Softmax zeroes `ag` on 31/32 channels (`take = 0`), leaving cells physically blind to all cell-emitted morphogen channels except toxic `poison_leak` (`self-pull < 0`). Use `--push-absorb 0 --field-force 1.5..3.0 --field-force-val 1` for smooth all-32-channel phoresis.
- **`--n-src 0` uniform ambient light + few sun channels (`<= 8`) under `--crowd-share 2 --ev-norm 1` -> dispersal confetti:** Solitary cells hide all negative `evc` in dark channels, so packing strictly loses food (`1/N`) with zero benefit (`in-groups 0–4%`). Use either localized light (`--n-src > 0`) or broad-spectrum Law 1 radiation shielding (`--sun-channels 20..24`, `--poison-leak 0.10..0.14`, `--poison-gain 1.5..2.0`, calibrated right on the solitary-extinction Allee threshold).
- **Spatial saturation (`particles / res^2 >= 0.85`) or multi-substep diffusion (`--diff-multi 1 --field-substeps >= 2 --diff-max >= 0.14`) under Law 1 foam -> speckle:** Jams hollow membranes wall-to-wall or dilutes local morphogen peaks `19x`. Keep `0.45..0.68` cells/px and `--diff-multi 0 --field-substeps 1 --diff-max 0.04..0.10`.
- **`--grad-gain > 0.25` under Law 1 phoretic foam -> silent `s_x[97]` sensory swap & foam collapse:** In `neural.wgsl`, `GRAD_GAIN > 0.25` (when `NN_MOTOR == 0`) silently replaces sensory input `s_x[97]` (Fraser's stochastic noise) with deterministic speed while saturating gradient inputs; in controlled A/B tests across seeds and biomes, `--grad-gain 0.25` consistently gives `64–80%` hollow foam / positive `sun-pull` / `88–95%` mixed layered bodies, whereas `--grad-gain >= 0.4` collapses to `4–19%` loose mist with negative `sun-pull`. Keep `--grad-gain 0.25`.
- **`--assay decisions` with `--age-rate > 0` -> Arm 2 artificial immortality:** Freezing `think = false` after `age >= 4` locks youthful `age = 3` absorption gates and bypasses neural senescence (`g_dk`), making Arm 2 outlive senescent controls. Use `--age-death 0.15` (pre-senile turnover) and judge recurrent causality from unconfounded Arm 0 (frozen inputs) & Arm 1 (no recurrence), or run with `--age-rate 0` for Arm 2.
- **Historical `--strict-energy 0` dependence:** Legacy recipes calibrated with `--strict-energy 0` rely on poison-debt free energy and collapse once `--strict-energy 1` closes the leak.
- **Short timescales (`15k` ticks at slow upkeep = `~25` gens) -> premature evaluation:** Real multicellular organization and multi-layer recurrent brain divergence require `80k–150k+` ticks (`200–600+` generations).
- **Circular spotlight herding (`--sun-radius < 0.35`), racing spotlights (`sun_speed * res > 0.45`), sun-dominated spectra (`--sun-channels > 12`), and short-range-only decay (`--decay-min > 0.005`):** Small Gaussian spotlights dictate 1x geometry into circular clouds; fast suns outrun cells and smear colonies into trailing wakes; `> 12` sun channels crowd out the 32-channel cell-morphogen substrate; `--decay-min > 0.005` caps diffusion length at `L <= ~7 px`, making Fraser-scale `R=25–40 px` halos impossible. All four are hard-errored under `--strict-fraser 1` (and the spotlight, speed, and decay traps also warn in `Cfg::warn_known_traps()`).
- **Non-Fraser sensory, chemistry, push, write, and layer distortions (hard-errored under `--strict-fraser 1`):** `--sense-self` (overwrites 32/64 gradient inputs with a hardcoded static `evc` cheat-sheet), `--sense-inv` (collapses 2D `(gx, gy)` into 1D `dot(grad, v_hat)`, blinding stationary cells), `--rate-min >= 0.99` (disables all 32 heritable absorption-rate genes), `--gate-cost` (pays cells to close morphogen gates), `--push-soft` / `--push-grad` (removes weak-channel gain or divides push by `val + floor`, crushing cell-written gradients), `--write-smooth` (replaces Fraser's binary write gate), and `--res-layers` (non-Fraser residual layer shortcut).
- **Additional CLI-guarded footguns (`Cfg::warn_known_traps()` in `src/neural/mod.rs`):** Conservation without `--crowd-share 2 --strict-energy 1` (free-energy exploit); `--goldilocks > 0` with `--push-free 0` (cuts digestion to `0.25x` forever); `--aim-hard 1` with `--signals > 0 --write-all 0` (charges write energy while depositing `0`); explicit 5-point diffusion `> 0.125` with `--diff-multi 0` (checkerboard overshoot); `--e-cap 1` with fast `--move-gain >= 0.30` / `--max-speed >= 2.5` (outruns morphogen basins, `writers -> 0%`); `--biome != 0 --biome-round 0` (45° fake rods); `--ladder != 1 --wrap 1` (Strip-1 seam cheat); `--age-rate > 0 --brain-layers > 1 --fade-once 0` (silences deep layers `g^L`); `--fraser 1` placed after flags it overrides; and silent no-op flag pairings (`--kin-cohere` without `--steric-blur`, `--signed-sig` without `--aim-l2`, `--pain` without `--nn-motor-body`, `--age-death > 0` with `--age-rate 0`, parity `--gate-static >= 5` with even `--report-every`).

## 4. Public Repository Hygiene

- This repository is public (MIT). Never put local usernames, emails, hostnames, private network names, or local absolute paths in committed files or commit messages.
- Never `git add -f` gitignored research/handoff/local files, and never bypass pre-commit hooks (`--no-verify`).
