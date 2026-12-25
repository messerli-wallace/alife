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
- **Inspect images before making claims.** Always view rendered frames and pair visual observations with quantitative ledger and evolution metrics.
- **Avoid spinning on micro-tweaks.** When a pure-physics run stalls, audit the fundamental math/code/timescales rather than bolting on another flag.

## 3. Public Repository Hygiene

- This repository is public (MIT). Never put local usernames, emails, hostnames, private network names, or local absolute paths in committed files or commit messages.
- Never `git add -f` gitignored research/handoff/local files, and never bypass pre-commit hooks (`--no-verify`).
