// `alife neural`: an evolution sim built to Fraser Price's published spec.
//
// Particles never touch. A G x G x 32 field is the only medium: each particle
// absorbs from it, is pushed or pulled by what it absorbs, and writes energy
// back into it. What absorbing a channel does (energy gained or lost, push or
// pull, how fast) is a heritable per-particle "chemistry". A recurrent net with
// an evolvable number of active units reads the field and decides when to
// split, how much the child gets, and where (which channel mix) and how much
// energy to write. Random newcomers spawn every tick. Nothing else is coded:
// no roles for channels, no cohesion, no fitness -- only death.

const F: u32 = 32u;          // field channels
// Brain width: max hidden units per layer (--brain-width; Rust rewrites this line). Every genome offset below follows
// from it; at the default 32 they are the v5 layout (OFF_CHEM 2724 ... GW 5468). Each lane runs units l, l+32, ...
const H: u32 = 32u;          // max hidden units
const HU: u32 = H / 32u;     // hidden units per lane
const NIN: u32 = 100u;       // inputs: 32 values, 64 grads, energy, noise, bias, age
const L1: u32 = NIN + H;     // halves per W1 row (132 at H 32)
const L1W: u32 = L1 / 2u;    // words per W1 row
const NOUT: u32 = 36u;       // split, share, write gate, write amount, 32 aim logits
const L2W: u32 = H / 2u + 1u; // words per W2 row: H weights + bias + pad (17)
const OFF_W2: u32 = H * L1W; // 2112
const OFF_CHEM: u32 = OFF_W2 + NOUT * L2W; // 2724
const OFF_TRAIT: u32 = OFF_CHEM + 48u;     // 2772 (+4: heritable field-coupling gains abs/push, +5: write)
// Deeper layers (brain v2): each row = 32 weights from the layer below, 32 recurrent
// weights, bias -> 33 words. All-zero = absent, so v1 genomes behave exactly as before.
const L2RW: u32 = H + 1u;    // H/2 words from below, H/2 recurrent, bias (33)
const OFF_L2: u32 = OFF_TRAIT + 6u;       // layer 2: H rows (2778)
const OFF_L3: u32 = OFF_L2 + H * L2RW;    // layer 3: H rows (3832)
const OFF_T2: u32 = OFF_L3 + H * L2RW;   // x: layer-2 units, y: layer-1 recurrence gate
                             // +1 x: layer-3 units, y: layer-2 recurrence gate
                             // +2 x: layer-3 recurrence gate
// Absorb gates (brain v3): 32 more output rows (L2W words each), one per channel. With
// --absorb-ctl the net decides how much of each channel to take in (and so be pushed by).
const OFF_ABS: u32 = OFF_T2 + 3u;          // 4891
// Per-channel sense ranges (brain v4): one range logit per channel, used with --sense-ch.
const OFF_SENSE: u32 = OFF_ABS + F * L2W;  // 5435
// A pipeline constant, not a uniform: without --sense-ch the branch is compiled out, so old runs
// keep exactly their old arithmetic (a uniform branch here changed the compiler's float code).
override SENSE_CH: bool = false;
// --grad-cross 1: legacy 4-point cross gradient stencil (A/B control for the isotropic 8-point grad8);
// default false = isotropic grad8 in the active push and the RNN gradient senses. Numerical stencil only.
override GRAD_CROSS: bool = false;
// --waste-org 1: division cost and no-corpse death spill return to the organic food channels
// (SUN_CH..nf-1) evenly instead of the legacy split (sun channels only under --diff-multi, all
// channels otherwise). Exact 1st-law return; removes sun-channel waste hotspots.
override WASTE_ORG: bool = false;
// --sense-mut P: heritable inputs. Genes at OFF_SMASK, one f16 per net input (input k on when its gene >= 0;
// all-zero = all on, so older genomes read everything). Random newcomers hold each input with chance P.
override SENSE_MUT: f32 = 0.0;
override SENSE_COST: f32 = 0.0;   // energy per tick per input held
// --grow G / --grow-step S: a layer gains or loses 1..S units with chance G x mut_rate per division.
override GROW: f32 = 4.0;
override GROW_STEP: f32 = 1.0;
// --units-lo/--units-hi: layer-1 units of random newcomers (0 = the old 4..H); deeper layers 0..hi.
override UNITS_LO: f32 = 0.0;
override UNITS_HI: f32 = 0.0;
// --div-reg K: genome kinds (hashed cells of width DIV_REG_W in genome-projection space, 64 buckets);
// a kind with population share f pays (1 + K f) x living costs (p.dreg, set by the CPU).
override DIV_REG: f32 = 0.0;
override DIV_REG_W: f32 = 0.5;
// --crowd-share 2 (field-only competition), compiled in only when on, like SENSE_CH.
override FIELD_COMPETE: bool = false;
// Fraser-spec switches, compiled in only when on (runs without them keep their old arithmetic):
// --write-frac 1: a write spends wamt * write_max of the cell's energy (no fixed cap);
// --push-absorb 1: absorbing a channel pushes the cell, in proportion to what it took;
// --e-cap 0: no energy cap.
override WRITE_FRAC: bool = false;
override PUSH_ABSORB: bool = false;
override NO_ECAP: bool = false;
// Test world (--season-flip P): channels 1 and 3 are food in one half of each period and poison in
// the other (p.season = +1/-1); channel 31 shows the season to anyone who senses it.
override SEASON_FLIP: bool = false;
// Predation (--predation B): cells eat each other through their grid square. A net output 'bite'
// (0..1) times BITE_MAX is what a cell tries to take per tick; biters in a square share up to
// half of all the energy held there, every cell in the square loses the same fraction of its
// energy, and biters keep BITE_EFF of what they take. PRED_OFF: where the per-square energy
// pool and bite demand live in delta.
override PREDATION: bool = false;
override BITE_MAX: f32 = 0.0;
override BITE_EFF: f32 = 0.8;
override PRED_OFF: u32 = 0u;
// --kin-bite C: kin-aware predation. A cell's kin marker is its heritable lineage hue (unit vector).
// A bite takes energy only from cells unlike the square's biters, each in proportion to
// (1 - marker . biters' mean marker) / 2, so biting your own kind yields nothing; every bite also
// costs C times what it tries to take. Biting should then pay only where strangers are: body edges.
override KIN_PRED: bool = false;
override KIN_BITE_COST: f32 = 0.0;
// --satiety H (>0): food converts at 1 / (1 + (energy / (H div_min))^2); see the absorb step.
override SATIETY: f32 = 0.0;
// --balance B (0..1, 0 = off): two essential nutrients. Food from channels 0..F/2-1 (where the sun
// shines) and from F/2..F-1 must be eaten in balance: gain = food0 + food1 - B |food0 - food1|.
// B = 1 is Liebig's law (only 2 min(food0, food1) counts); the surplus is lost. With waste_mode 1 the
// second half is filled only by other chemistries' waste, so no lineage can live well on its own.
override BALANCE: f32 = 0.0;
// --balance-pass P: that share of the surplus is not lost but excreted along the waste direction (with waste_mode 1:
// the maker's worst channels), so a sun-eater's surplus becomes the second nutrient for others (syntrophy).
override BAL_PASS: f32 = 0.0;
// --coop 1 (default where the GPU has subgroups): every weight row is read by all 32 lanes at once (consecutive
// words, so the reads coalesce) and summed with one subgroup add, instead of each lane walking its own row. Same
// weights and inputs, same function; only the order of the additions differs (results agree to float rounding).
override COOP: bool = false;
// --spawn-replace 1: random spawning goes on at the cap, overwriting whichever cell holds the drawn slot
// (a steady rain of fresh random particles; off = spawn only into empty slots).
override SPAWN_REPLACE: bool = false;
// --spawn-reserve R: the last R slots belong to the random rain. Spawns only land there (topping up the band as
// its cells die); births only land below it. Life is never overwritten; the rain's share is at most R / n.
override SPAWN_RESERVE: u32 = 0u;
// --spawn-pool S (with --recycle): random spawns are paid out of the energy pool, up to a share S of it per tick,
// instead of out of the one square they land on (which in a dense closed world almost never holds enough).
override SPAWN_POOL: f32 = 0.0;
// --spawn-push k: random particles (start and spawns) get push/pull genes x k. Mutation keeps its own scale,
// so lineages can evolve stronger pushes; k < 1 makes the random soup sluggish.
override SPAWN_PUSH: f32 = 1.0;
// --field-force k: chemistry pushes by presence too, not only by what a cell absorbs: every channel pushes
// the cell along its gradient by its push/pull gene (k x pv x direction x tanh(|gradient| x push_scale)),
// eaten or not. What a lineage writes then moves its neighbours (kin drawn in, rivals shoved away).
override FIELD_FORCE: f32 = 0.0;
// --macro P: per division, the chance of one big jump in the child (see macro_src). N_FOOD = channels that can be food.
override MACRO_P: f32 = 0.0;
override N_FOOD: u32 = 32u;
// --sources 1: each cell keeps moving averages of its income from the sun channels (0..SUN_CH), the other food
// channels (what cells write and excrete) and bites, plus what bites took from it, after the act block.
override SOURCES: bool = false;
override SUN_CH: u32 = 4u;
// --catalyst K (needs --signals S): the signal channels are enzymes. Enzyme j speeds up how fast every cell there
// absorbs each food channel c with c % S == j, by up to 1 + K (Michaelis-Menten in the enzyme's level, half at
// CAT_HALF). A write is then a multiplier, not a transfer: it lets cells take more of food that would otherwise
// diffuse away, so it can pay the writer's body back more than it cost.
override CATALYST: f32 = 0.0;
override CAT_HALF: f32 = 0.05;
// --catalyst-pool 1: pooled extracellular enzyme activity (sum of all enzyme channels at the cell's
// location boosts every food channel, not only channels c % S == j).
override CATALYST_POOL: bool = false;
// --convert-rate R / --convert-src SRC / --convert-dst DST: enzyme-catalysed route SRC -> DST in the
// field: q = min(R * E/(E + CAT_HALF) * SRC, SRC), SRC -= q, DST += q (exact transfer, energy conserved).
// E is the sum of the S enzyme channels at that pixel. 0 = off.
override CONVERT_RATE: f32 = 0.0;
override CONVERT_SRC: u32 = 0u;
override CONVERT_DST: u32 = 0u;
// --sorb: reversible sorption of organic channels (c >= SUN_CH) to an immobile bound plane at
// BOUND_OFF + id*F + c: x = clamp(KON*mobile - KOFF*bound, -bound, mobile); mobile -= x;
// bound += x; both decay; bound is not absorbed. Conservative transfer, retards halo diffusion.
override SORB: bool = false;
override BOUND_OFF: u32 = 0u;
override SORB_KON: f32 = 0.0;
override SORB_KOFF: f32 = 0.0;
// --noxious-push K: noxious channels (evc < 0) add an extra push away from their gradient:
// effective push polarity tanh(pv - K*max(0,-evc)); universal valence-taxis law, field-mediated.
override NOXIOUS_PUSH: f32 = 0.0;
// --sun-elong L: suns are L times longer along their motion than across. --inherit: children copy the parent's net state.
override SUN_ELONG: f32 = 1.0;
override INHERIT: bool = false;
// --corpse X: every division costs the parent X more (the child's body); a dying cell gives that X back, plus what it
// still held, in channel CORPSE_CH, a food no sun feeds. Energy is conserved: corpses are paid for at birth.
// --bite-tax T: a cell biting at strength b takes (1 - T*b) of its sun, so hunting and grazing trade off.
override CORPSE: f32 = 0.0;
override CORPSE_CH: u32 = 0u;
override CORPSE_AIM: bool = false;
override BITE_TAX: f32 = 0.0;
// --focus K: a cell's food is worth n^-K, where n = how many foods its chemistry eats (participation ratio of its
// positive energy values). Specialists digest well; a cell that eats everything gets little from each.
override FOCUS: f32 = 0.0;
override FOCUS_REF: f32 = 1.0;
override FOCUS_RAMP: f32 = 0.0;
// --diet-k K: a cell digests only its K best foods (highest energy values); every other food channel gives it
// nothing (poisons still hurt). Hard specialisation: nothing can eat everything.
override DIET_K: u32 = 0u;
// --mineral-src K: the last K sources feed a mineral (channel MIN_CH) instead of sunlight. Minerals are not food: a
// cell stores what it absorbs (N, per cell) and a division costs N_DIV of it. Writing to MIN_CH spends N (not
// energy), so cells can pass minerals on through the field; a dying cell returns its N there. Cells need two
// resources found in different places (Liebig; Biomaker CA's roots and leaves), so no cell is self-sufficient.
override MINERAL: bool = false;
override MIN_CH: u32 = 0u;
override N_DIV: f32 = 0.1;
override N_LEAK: f32 = 0.0;
override N_TAX: f32 = 0.0;
// --kin-share R (DISHTINY-style resource sharing in kin groups): every tick each cell puts R of its energy (and of its
// minerals) into a pool for its square and lineage bucket (lineage hue in 8 bins), and the pool is split evenly among
// the bucket's cells there. Conserves both exactly; strangers in the same square share nothing.
override KIN_SHARE: f32 = 0.0;
// --sky-sink K (with --soil): minerals in the sky half (world y > 0) decay at K per tick, so only soil holds them
// and a sky cell can get minerals only from kin (--kin-share) or by reaching down.
override SKY_SINK: f32 = 0.0;
override SHARE_OFF: u32 = 0u;
// --share-bins B: lineage-hue bins for --kin-share (default 8). Hue drifts ~0.01 per division, so 64 bins = close family.
override SHARE_BINS: u32 = 8u;
// --share-evo 1: each cell's share is KIN_SHARE * sigm(2w), w = genome half OFF_TRAIT+3 .y (0 at founding, so half of
// KIN_SHARE; mutates like the other traits). Unused by anything else unless --merge is on. Cheats keep more.
override SHARE_EVO: bool = false;
// --share-evo 2: a two-way pipe (gap junction) instead of a pool: cell i gives r_i of what it holds and gets
// r_i * (sum r_j x_j) / (sum r_j), so it moves toward the openness-weighted mean at its own rate. Conserved;
// a closed cell (r = 0) neither gives nor gets, so there is nothing to free-ride.
override SHARE_PIPE: bool = false;
fn share_rate(i: u32) -> f32 {
  if (!SHARE_EVO) { return KIN_SHARE; }
  return KIN_SHARE * sigm(2.0 * unpack2x16float(gw(i, OFF_TRAIT + 3u)).y);
}
fn share_slot(i: u32, ci: u32) -> u32 {
  let b = min(u32(unpack2x16float(gw(i, OFF_TRAIT + 1u)).y * f32(SHARE_BINS)), SHARE_BINS - 1u);
  return SHARE_OFF + (ci * SHARE_BINS + b) * 3u;
}
// --write-all 1 (with signals): Fraser's write. The aim spans every channel: the share aimed at food channels is energy
// (it costs that much energy and lands as food), the share aimed at signal channels costs signal_cost per unit.
override WRITE_ALL: bool = false;   // --mineral-leak L: a cell's stored minerals seep out at rate L per tick, where it stands
fn nslot(i: u32) -> u32 { return p.n * (ACT + 4u) + i * 2u; }  // --focus-ramp T: K grows from 0 to its value over the first T ticks   // --focus-ref r: food is worth (n/r)^-K, so a cell eating r foods is unchanged
fn mslot(i: u32) -> u32 { return p.n * (ACT + 6u) + i * 2u; }
fn sun_tax(i: u32, c: u32) -> f32 {
  if (c >= SUN_CH) { return 1.0; }
  var t = 1.0;
  if (BITE_TAX != 0.0 && PREDATION) { t = max(1.0 - BITE_TAX * act[i * ACT + 68u], 0.0); }
  if (N_TAX != 0.0 && MINERAL) {
    // --mineral-tax T: a cell's inherited mineral uptake rate r (0..1) cuts its sunlight to (1 - T*r): roots or leaves.
    let av = unpack2x16float(gw(i, OFF_CHEM + 32u + MIN_CH / 2u));
    let r = sigm(select(av.x, av.y, (MIN_CH & 1u) == 1u));
    t *= max(1.0 - N_TAX * r, 0.0);
  }
  return t;
}
// --spawn-push-spread s: each random particle's push scale is also x 2^(s * u), u uniform in [-1, 1] per particle,
// so most of the soup is weak and a rare few start strong.
override SPAWN_SPREAD: f32 = 0.0;
// LANE_SUM: replaced by Rust with a subgroupAdd when the device has subgroups.
fn lane_sum(v: f32) -> f32 { return v; }
// Probe (--steer-probe 1): how far can a cell steer by gating? Per cell per tick, a random
// direction u; 'best' = the largest push along u it could get by choosing its absorb gates
// (sum over channels of the positive part of each channel's ungated push along u, capped at 1
// like the real push), 'now' = its actual push. Measures only; changes nothing.
override STEER_PROBE: bool = false;
// Gene swap (--hgt P, Agüera y Arcas's 'computational life': programs change by rewriting each
// other on contact, not only by mutation). Each tick a random half of the cells may donate; each
// cell of the other half, with probability HGT_P, has HGT_LEN genome words overwritten by a
// donor's in its grid square (one donor per square, picked by hash). Donors are never receivers in
// the same tick, so the result is deterministic. Donor keys and swap jobs live in the jobs buffer.
override HGT: bool = false;
override HGT_P: f32 = 0.0;
override HGT_LEN: u32 = 64u;
override HGT_DON: u32 = 0u;      // jobs-buffer offset of the per-square donor keys
const HGT_JOBS: u32 = 262148u;    // 4 + MAX_JOBS * 4: swap jobs, 3 words each
const MAX_HGT: u32 = 16384u;
// Merging (--merge P, symbiogenesis): a cell absorbs a neighbour whole. Per grid square, one
// would-be donor and one would-be receiver are picked by hash (as for gene swap). The receiver
// keeps all its own net units and gains the donor's as extra units in every layer (up to H per
// layer; the two halves start unconnected), sums both halves' outputs (biases averaged), keeps for
// each channel whichever chemistry absorbs it faster, and takes the donor's energy; the donor
// dies. Only brains of the same depth merge. Receiver keys follow the donor keys in jobs.
// Evolved ageing death (--age-death 1, Fraser's 'evolved aging'): with --age-rate, a cell's net
// fades as exp(-rate * age) at a heritable rate; it dies once the net has faded below AGE_DEATH_AT.
override AGE_DEATH: bool = false;
override AGE_DEATH_AT: f32 = 0.05;
override CULL: f32 = 0.0;
// --fid-rate R: copy fidelity q also scales effective mutation rate by 2^(-R*q) (0 = off, scales sigma only).
override FID_RATE: f32 = 0.0;
// --conserve: energy is conserved everywhere except the sun (source) and field decay (sink): absorption
// losses, upkeep, moving, dividing all go back into the field; spawned cells take their energy from it.
override CONSERVE: bool = false;
override CONSERVE_2ND: bool = false;
override STORE_LEAK: f32 = 0.0;
// --strict-energy 1 (with --conserve): a dying cell's waste is cut by the energy it was in debt. Without it, poison
// losses past zero went back to the field in full, so rich poisoned squares made energy from nothing. 0 = old runs.
override STRICT_ENERGY: bool = false;
override PUSH_GRAD: f32 = 0.0;
override ABSORB_R: i32 = 0;
// --absorb-smooth 1|2: strictly conservative 3x3 (1) or 5x5 (2) isotropic binomial field-only demand + absorb
// (zero head counts, exact mirror of smooth bilinear writes; eliminates the 1-pixel 1/N super-packing cliff).
override ABSORB_SMOOTH: u32 = 0u;
override AIM_HARD: bool = false;
override STERIC: f32 = 0.0;
override STERIC_R: i32 = 1;
override STERIC_BLUR: f32 = 0.0;
override PUSH_R: f32 = 1.0;
override E_MOVE: f32 = 0.0;
override KIN_COHERE: f32 = 0.0;
override KIN_COHERE_OFF: u32 = 0u;
// --waste-trail D (>0): continuous metabolic waste is deposited D * tanh(|v|*3) squares behind velocity
// (0 at rest so static moss stays round; moving swimmers stream a continuous single-line rear wake).
override WASTE_TRAIL: f32 = 0.0;
// --wake-align K (>0): field-mediated hydrodynamic fluid slipstream (3 grid planes px, py, mass at WAKE_OFF).
// Moving bodies drag the local fluid; trailing cells draft into the slipstream without moving static moss.
override WAKE_ALIGN: f32 = 0.0;
override WAKE_OFF: u32 = 0u;
// --goldilocks G (>0): non-monotonic Goldilocks field potential + cooperative body digestion bonus
// on PUSH_FREE channels (G = characteristic morphogen concentration scale; 0 = off, bitwise identical).
override GOLDILOCKS: f32 = 0.0;
// Write recoil (--recoil K): writing channel c pushes the writer the opposite way to absorbing it
// (-push/pull gene × the channel's gradient direction × tanh(written × push_scale × 5 × K)). The
// writer gets a steering lever of its own, separate from eating; nothing else changes.
override RECOIL: bool = false;
override RECOIL_K: f32 = 1.0;
override MERGE: bool = false;
override MERGE_P: f32 = 0.0;
override MRG_JOBS: u32 = 0u;     // jobs-buffer offset of the merge jobs (2 words each)
const MAX_MRG: u32 = 16384u;
fn hgt_role(i: u32) -> u32 { return pcg(i * 0x9E3779B1u ^ p.tick * 0x85EBCA77u ^ p.seed * 0xC2B2AE3Du); }
// Probe (--write-force 1): the write gate is always open; the net still sets amount and aim.
override WRITE_FORCE: bool = false;
// First-principles smooth write gate (--write-smooth 1): removes the hard wgate > 0.5 step cliff
// by scaling write volume continuously by wgate^2 * wamt (0..1) so cells can emit tiny traces or pulses.
override WRITE_SMOOTH: bool = false;
// Universal passive membrane permeability (--passive-abs P): every channel has at least a small
// passive exposure floor P before active transport modulation: ag = P + (1 - P) * ag.
override PASSIVE_ABS: f32 = 0.0;
// Clean Xavier weight init with zero hidden/output biases (--xavier-init 1) so early brains respond
// to field gradients instead of being drowned out by static bias.
override XAVIER_INIT: bool = false;
// Ablation (--gate-static 2): the whole net freezes after a cell's first ticks (split, child share,
// writes, aim, absorb gates): does anything the net does in the moment matter?
override FREEZE_ALL: bool = false;
override FREEZE_HALF: bool = false;
override ASSAY_BASE: u32 = 0u;
override ASSAY_ROTATION: u32 = 0u;
// --assay-arms 1 (decisions output-freeze dissection): arms 3-6 hold one output group at its
// age-3 value while the rest of the net keeps running (3 split/share, 4 write gate/amount,
// 5 aim, 6 absorb gates); arm 7 stays the intact control. 0 keeps arms 3-7 as controls.
override ASSAY_ARMS: u32 = 0u;
override TEST_DECISIONS: bool = false;
override TEST_FEEDBACK: bool = false;
var<workgroup> assay_arm: u32;
override FREEZE_SHAM: bool = false;   // --gate-static 4 / 6: count the half, freeze nothing (control)
override FREEZE_PARITY: bool = false;   // --gate-static 5 (6 = sham): odd slots are frozen, in every lineage
// Bite output row (brain v5, --predation): one more output row, L2W words.
const OFF_BITE: u32 = OFF_SENSE + 16u;     // 5451
// Direct 2D RNN motor output rows (brain v7, --nn-motor): fx, fy (2 * L2W words).
const OFF_MOTOR: u32 = OFF_BITE + L2W;     // 5468
const OFF_SMASK: u32 = OFF_MOTOR + 2u * L2W;  // 50 words: sense genes, one f16 per net input (--sense-mut)
const GW: u32 = OFF_SMASK + 50u;           // words per genome (two f16 per word): 5552 at H 32
const NL: u32 = 3u;          // hidden-state slots per particle: NL * H
const FIX: f32 = 65536.0;
const INV_FIX: f32 = 1.0 / 65536.0;
const ACT: u32 = 72u;        // cached net outputs per particle (36 + 32 absorb gates + bite + 3 spare)

struct Params {
  n: u32, res: u32, tick: u32, seed: u32,
  cell: f32, noise: f32, max_speed: f32, damping: f32,
  move_gain: f32, absorb_max: f32, absorb_eff: f32, upkeep: f32,
  brain_cost: f32, move_cost: f32, write_max: f32, write_eff: f32,
  div_min: f32, div_cost: f32, fid_cost: f32, mut_rate: f32,
  mut_scale: f32, init_w: f32, sun_cap: f32, lifespan: u32,
  spawn_n: u32, spawn_e: f32, think_every: u32, per_buf: u32,
  n_src: u32, field_scale: f32, range_max: f32, init_n: u32,
  floor: f32, push_scale: f32, excrete: f32, sense_noise: f32,
  crowd_share: u32, ev_norm: u32, rate_min: f32, aim_gain: f32,
  colour_mode: u32, waste_mode: u32, phys: f32, poison_gain: f32,
  crowd_max: f32, cohere: f32, cohere_bias: f32, cohere_r: f32,
  push_mode: u32, max_layers: u32, signals: u32, signal_cost: f32,
  signal_pull: f32, absorb_ctl: f32, age_rate: f32, gate_static: f32,
  signed_writes: f32, sense_ch: f32, season: f32, _q3: f32,
  gnorm: array<vec4f, 2>,   // colour mode 6: population mean and 1/sd of the genome projection
  src: array<vec4f, 256>,   // x, y (world), radius, amplitude
  src_ch: array<vec4u, 64>,   // channel each source feeds
  src_mask: array<vec4u, 64>, // --sun-spread>1: seed-chosen sun-channel bitmask per source
  diff: array<vec4f, 8>,
  decay: array<vec4f, 8>,
  src_dir: array<vec4f, 128>,   // unit direction each source moves, two per vec4 (--sun-elong)
  dreg: array<vec4f, 16>,       // --div-reg: living-cost multiplier of each of the 64 genome kinds
};

struct Particle {
  pos: vec2f,
  vel: vec2f,
  energy: f32,
  age: u32,
  alive: u32,
  colour: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(2) var<storage, read_write> hidden: array<f32>;
@group(0) @binding(3) var<storage, read_write> act: array<f32>;
@group(0) @binding(4) var<storage, read> field: array<f32>;
@group(0) @binding(5) var<storage, read_write> field_next: array<f32>;
@group(0) @binding(6) var<storage, read_write> delta: array<atomic<i32>>;
@group(0) @binding(7) var<storage, read_write> stats: array<atomic<u32>>;
// Division jobs for this tick: [0] = count, then (parent, child, key, sigma bits) per job.
// `divide` decides and records; `divide_copy` copies the genomes with many threads each.
@group(0) @binding(8) var<storage, read_write> jobs: array<atomic<u32>>;
{{GENOME_BUFFERS}}
const MAX_JOBS: u32 = 65536u;

// --- genome storage: slots are spread over up to 32 buffers (a binding caps at 2 GB) ---
// One genome buffer (the usual case up to ~90k slots): plain indexing, no switch or division,
// so the compiler can issue the weight loads of a loop together.
{{AGENT_OFFSET}}
const ONE_GBUF: bool = {{ONE_GBUF}};

override TILE_WEIGHTS: bool = false;

fn weight_word(base: u32, rows: u32, width: u32, row: u32, col: u32) -> u32 {
  if (!TILE_WEIGHTS) { return base + row * (width + 1u) + col; }
  return base + (col / 4u * rows + row) * 4u + col % 4u;
}

fn matrix_word(base: u32, rows: u32, width: u32, row: u32, col: u32) -> u32 {
  if (TILE_WEIGHTS && col == width) { return base + rows * width + row; }
  return weight_word(base, rows, width, row, col);
}

fn genome_word(w: u32) -> u32 {
  if (!TILE_WEIGHTS || w < OFF_W2) { return w; }
  if (w < OFF_CHEM) {
    let j = w - OFF_W2;
    return matrix_word(OFF_W2, NOUT, H / 2u, j / L2W, j % L2W);
  }
  if (w >= OFF_L2 && w < OFF_T2) {
    let base = select(OFF_L2, OFF_L3, w >= OFF_L3);
    let j = w - base;
    return matrix_word(base, H, H, j / L2RW, j % L2RW);
  }
  if (w >= OFF_ABS && w < OFF_SENSE) {
    let j = w - OFF_ABS;
    return matrix_word(OFF_ABS, F, H / 2u, j / L2W, j % L2W);
  }
  return w;
}

fn gw(slot: u32, w: u32) -> u32 {
  return stored_word(slot, genome_word(w));
}

fn stored_word(slot: u32, w: u32) -> u32 {
  if (ONE_GBUF) { return {{SINGLE_READ}}; }
  let b = slot / p.per_buf;
  let o = (slot - b * p.per_buf) * GW + w;
  switch b {
    {{GENOME_READ}}
  }
}

fn gw_set(slot: u32, index: u32, v: u32) {
  let w = genome_word(index);
  if (ONE_GBUF) { {{SINGLE_WRITE}} = v; return; }
  let b = slot / p.per_buf;
  let o = (slot - b * p.per_buf) * GW + w;
  switch b {
    {{GENOME_WRITE}}
  }
}

fn gh(slot: u32, half: u32) -> f32 {
  let v = unpack2x16float(gw(slot, half >> 1u));
  return select(v.x, v.y, (half & 1u) == 1u);
}

// --- small helpers -------------------------------------------------------------
fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn rnd(v: u32) -> f32 { return f32(pcg(v) >> 8u) / 16777216.0; }
fn sigm(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }

fn cidx(x: i32, y: i32) -> u32 {
  let r = i32(p.res);
  if (WRAP_POS) {
    let wx = ((x % r) + r) % r;
    let wy = ((y % r) + r) % r;
    return u32(wy) * p.res + u32(wx);
  }
  return u32(clamp(y, 0, r - 1)) * p.res + u32(clamp(x, 0, r - 1));
}
fn grid_of(pos: vec2f) -> vec2f { return (pos + vec2f(1.0)) / p.cell - vec2f(0.5); }

fn diff_of(c: u32) -> f32 { return p.diff[c / 4u][c % 4u]; }
fn decay_of(c: u32) -> f32 {
  let d = p.decay[c / 4u][c % 4u];
  // --long-range K: first K organic channels get one slow decay rate (long-lived smooth halos).
  if (LONG_K > 0.0 && LONG_N > 0u && c >= SUN_CH && c < SUN_CH + LONG_N) { return LONG_K; }
  return d;
}

fn sample(g: vec2f, c: u32) -> f32 {
  let i = vec2i(floor(g));
  let f = g - floor(g);
  let a = field[cidx(i.x, i.y) * F + c];
  let b = field[cidx(i.x + 1, i.y) * F + c];
  let d = field[cidx(i.x, i.y + 1) * F + c];
  let e = field[cidx(i.x + 1, i.y + 1) * F + c];
  return mix(mix(a, b, f.x), mix(d, e, f.x), f.y);
}
// 8-point isotropic octagon gradient at radius r (same stencil shape as PUSH_PROP): removes the
// 0/90-degree cross-stencil bias of the old 4-point (+-x, +-y only) gradient estimate, which made
// cell motion look axis-aligned / up-down-left-right instead of radial.
fn grad8(g: vec2f, c: u32, r: f32) -> vec2f {
  let gx = sample(g + vec2f(r, 0.0), c) - sample(g - vec2f(r, 0.0), c);
  let gy = sample(g + vec2f(0.0, r), c) - sample(g - vec2f(0.0, r), c);
  let r7 = r * 0.70710678;
  let dpp = sample(g + vec2f(r7, r7), c) - sample(g - vec2f(r7, r7), c);
  let dpm = sample(g + vec2f(r7, -r7), c) - sample(g - vec2f(r7, -r7), c);
  return vec2f(gx + 0.70710678 * (dpp + dpm), gy + 0.70710678 * (dpp - dpm)) / (4.0 * r);
}
// gradient used by push and RNN gradient senses; GRAD_CROSS=true reproduces the old 4-point cross.
fn grad_iso(g: vec2f, c: u32, r: f32) -> vec2f {
  if (GRAD_CROSS) {
    let dx = sample(g + vec2f(r, 0.0), c) - sample(g - vec2f(r, 0.0), c);
    let dy = sample(g + vec2f(0.0, r), c) - sample(g - vec2f(0.0, r), c);
    return vec2f(dx, dy) / (2.0 * r);
  }
  return grad8(g, c, r);
}
fn sample_hc(g: vec2f) -> f32 {
  let hc0 = p.res * p.res * F;
  let i = vec2i(floor(g));
  let f = g - floor(g);
  let a = field[hc0 + cidx(i.x, i.y)];
  let b = field[hc0 + cidx(i.x + 1, i.y)];
  let d = field[hc0 + cidx(i.x, i.y + 1)];
  let e = field[hc0 + cidx(i.x + 1, i.y + 1)];
  return mix(mix(a, b, f.x), mix(d, e, f.x), f.y);
}
fn sample_plane(g: vec2f, off: u32) -> f32 {
  let i = vec2i(floor(g));
  let f = g - floor(g);
  let a = field[off + cidx(i.x, i.y)];
  let b = field[off + cidx(i.x + 1, i.y)];
  let d = field[off + cidx(i.x, i.y + 1)];
  let e = field[off + cidx(i.x + 1, i.y + 1)];
  return mix(mix(a, b, f.x), mix(d, e, f.x), f.y);
}
fn sample_kin(g: vec2f, c1: f32, s1: f32, c2: f32, s2: f32) -> f32 {
  let cells = p.res * p.res;
  let tot = sample_hc(g);
  let rc1 = sample_plane(g, KIN_COHERE_OFF);
  let rs1 = sample_plane(g, KIN_COHERE_OFF + cells);
  let rc2 = sample_plane(g, KIN_COHERE_OFF + 2u * cells);
  let rs2 = sample_plane(g, KIN_COHERE_OFF + 3u * cells);
  let rk = max(0.0, 0.33333333 * tot + 0.5 * (c1 * rc1 + s1 * rs1) + 0.16666667 * (c2 * rc2 + s2 * rs2));
  let ro = max(0.0, tot - rk);
  return rk - max(KIN_COHERE - 1.0, 0.0) * ro;
}

fn fx(v: f32) -> i32 { if (abs(v) > 16384.0) { atomicAdd(&stats[29], 1u); } return i32(round(clamp(v, -32767.0, 32767.0) * FIX)); }

// Guard fixed-point i32 accumulation against signed wraparound (+-32767) if many cells pile onto one square.
fn safe_delta_add(idx: u32, v: i32) {
  if (v == 0) { return; }
  let cur = atomicLoad(&delta[idx]);
  if ((v > 0 && cur > 1073741824) || (v < 0 && cur < -1073741824)) {
    atomicAdd(&stats[29], 1u);
    return;
  }
  atomicAdd(&delta[idx], v);
}

// Deposits/removals go to the nearest grid cell (one atomic per channel).
fn put(g: vec2f, c: u32, amount: f32) {
  let i = vec2i(round(g));
  safe_delta_add(cidx(i.x, i.y) * F + c, fx(amount));
}

override WRITE_BILINEAR: bool = false;
fn flush_delta(g: vec2f, c: u32, v: i32) {
  if (v == 0) { return; }
  if (WRITE_BILINEAR) {
    let i = vec2i(floor(g));
    let f = g - floor(g);
    let fv = f32(v);
    let v00 = i32(round(fv * (1.0 - f.x) * (1.0 - f.y)));
    let v10 = i32(round(fv * f.x * (1.0 - f.y)));
    let v01 = i32(round(fv * (1.0 - f.x) * f.y));
    let v11 = v - v00 - v10 - v01;
    safe_delta_add(cidx(i.x, i.y) * F + c, v00);
    safe_delta_add(cidx(i.x + 1, i.y) * F + c, v10);
    safe_delta_add(cidx(i.x, i.y + 1) * F + c, v01);
    safe_delta_add(cidx(i.x + 1, i.y + 1) * F + c, v11);
    return;
  }
  let i = vec2i(round(g));
  safe_delta_add(cidx(i.x, i.y) * F + c, v);
}
// --waste-org 1: return an exact fixed-point cost/spill amount evenly over organic food channels.
fn flush_div_waste(gq: vec2f, amount: f32) {
  if (amount <= 1e-6) { return; }
  let nf = F - p.signals;
  if (WASTE_ORG) {
    let c0 = min(SUN_CH, nf);
    let n = max(nf - c0, 1u);
    let tot = i32(round(amount * FIX));
    let per = tot / i32(n);
    let rem = tot - per * i32(n);
    for (var cc = c0; cc < nf; cc++) { flush_delta(gq, cc, per + select(0, rem, cc == nf - 1u)); }
  } else {
    let nret = select(nf, min(SUN_CH, nf), DIFF_MULTI);
    let tot = i32(round(amount * FIX));
    let per = tot / i32(nret);
    let rem = tot - per * i32(nret);
    for (var cc = 0u; cc < nret; cc++) { flush_delta(gq, cc, per + select(0, rem, cc == nret - 1u)); }
  }
}

// --write-trail D (Physarum-style trails, Jones 2010): a cell's writes land D grid squares behind it along its
// velocity (D < 0: ahead), so a moving cell lays a line instead of a round cloud on its own square. A still cell
// writes on its own square. Off (0) = bit-identical.
override WRITE_TRAIL: f32 = 0.0;
// --poop G: a cell's waste (everything it would release each tick) collects in a gut instead; once the gut holds G
// it is dropped as one lump --poop-dist D squares behind the cell (along its velocity), into the waste channels or,
// with --poop-ch K >= 0, all into channel K (dung that only some chemistries eat). A dying cell spills its gut on
// its own square, so energy stays conserved. Off (0) = bit-identical.
override POOP: f32 = 0.0;
override POOP_DIST: f32 = 2.0;
override POOP_CH: i32 = -1;
override GUT_OFF: u32 = 0u;
// --flow X,Y: a current (grid squares per tick) that carries every field channel across the world (upwind
// advection), like a river or a wind. --drift K: the share of it that also carries the cells. Off (0) = bit-identical.
override FLOW_X: f32 = 0.0;
override FLOW_Y: f32 = 0.0;
override DRIFT: f32 = 0.0;
// --biome S: regions of the world where each chemical lasts longer or shorter. A channel's decay is multiplied by
// 2^(S * b) with b in [-1, 1] a smooth map that tiles the wrapped world (--biome-k K waves across it), a different map
// per channel, so one world holds many habitats. Off (0) = bit-identical.
override BIOME: f32 = 0.0;
override BIOME_K: f32 = 1.0;
// --biome-round 1: round patches. The default map's cos(k(x - y)) term makes diagonal stripes, all leaning one way.
override BIOME_ROUND: bool = false;
fn biome_f(c: u32, wp: vec2f) -> f32 {
  if (BIOME == 0.0) { return 1.0; }
  let fc = f32(c);
  let px = fract(fc * 0.6180339) * 6.2831853;
  let py = fract(fc * 0.4142136 + 0.37) * 6.2831853;
  let k = BIOME_K * 3.14159265;
  let s = 0.5 * (sin(k * (wp.x + 1.0) + px) + sin(k * (wp.y + 1.0) + py));
  let b = select(s * cos(k * (wp.x - wp.y) + px - py), s, BIOME_ROUND);
  return exp2(BIOME * b);
}
// --ladder L (after Baym et al. 2016 and Fraser's strips): the world is cut into --strips N upright strips and living
// costs m times as much in each, m rising left to right from 1 to L (evenly, or by equal factors with --ladder-geo 1).
// The world wraps, so the hardest strip also touches the easiest. With --recycle the extra cost goes to the shared pool,
// not to the cell's own square: a harder strip is dearer, not richer. 1 = off, bit-identical.
override LADDER: f32 = 1.0;
override STRIPS: u32 = 10u;
override LADDER_GEO: bool = false;
fn ladder_mult(x: f32) -> f32 {
  let k = clamp(floor((x + 1.0) * 0.5 * f32(STRIPS)), 0.0, f32(STRIPS - 1u)) / f32(max(STRIPS, 2u) - 1u);
  return select(1.0 + (LADDER - 1.0) * k, pow(LADDER, k), LADDER_GEO);
}
fn flush_trail(g: vec2f, vel: vec2f, c: u32, v: i32) {
  if (v == 0) { return; }
  let sp = length(vel);
  var off = vec2f(0.0);
  if (sp > 1e-6) { off = -vel / sp * WRITE_TRAIL; }
  flush_delta(g + off, c, v);
}

fn pack(rgb: vec3f) -> u32 {
  let c = clamp(rgb, vec3f(0.0), vec3f(1.0)) * 255.0;
  return u32(c.x) | (u32(c.y) << 8u) | (u32(c.z) << 16u) | (255u << 24u);
}

// --- field ------------------------------------------------------------------------
// --recycle E (closed energy): the field's food channels have one more store, a pool (field[RECYCLE_OFF]) that
// starts holding E. Everything that decays out of a food channel (and any energy the >= 0 clamp creates, as a
// debt) goes into the pool, and the suns pay their light out of it: each sun square gets k x its usual light,
// k = pool / last tick's total sun demand (capped at RECYCLE_KMAX), worked out by recycle_step. So total
// energy (cells + field + pool) stays what it was: spent energy comes back as food, but only at the moving suns.
override RECYCLE: bool = false;
override RECYCLE_OFF: u32 = 0u;
override RECYCLE_KMAX: f32 = 4.0;
override RECYCLE_RATE: f32 = 1.0;
override RECYCLE_WASTE: f32 = 0.0;
// --recycle-regions R: R x R pools, one per block of the world, each paying its own suns (k = its pool / its
// demand), so a lineage that hoards light drains only its own region. Region pools and payout factors are
// (pool, k) pairs at field[RECYCLE_OFF + REC_RP + 2r]; the per-tick sums are atomics at delta[RECYCLE_OFF + REC_RA + 3r].
// Needs res to be a multiple of 64 R (a 64-square workgroup then lies in one region).
override RECYCLE_REG: u32 = 1u;
const REC_RP: u32 = 8u;
const REC_RA: u32 = 16u;
fn rec_region(id: u32) -> u32 {
  return ((id / p.res) * RECYCLE_REG / p.res) * RECYCLE_REG + (id % p.res) * RECYCLE_REG / p.res;
}
const REC_ST: u32 = 30u;          // stats words: removed, paid out, sun demand (x REC_FIX, summed per workgroup)
const REC_FIX: f32 = 4096.0;
var<workgroup> s_rec: array<atomic<i32>, 3>;
@compute @workgroup_size(64)
fn field_step(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) l: u32) {
  var r = vec3f(0.0);
  if (gid.x < p.res * p.res) { r = field_cell(gid.x, 0u, 1u); }
  if (RECYCLE) {
    if (l < 3u) { atomicStore(&s_rec[l], 0); }
    workgroupBarrier();
    atomicAdd(&s_rec[0], i32(round(r.x * 65536.0)));
    atomicAdd(&s_rec[1], i32(round(r.y * 65536.0)));
    atomicAdd(&s_rec[2], i32(round(min(r.z, 64.0) * 65536.0)));
    workgroupBarrier();
    if (l < 3u) {
      let v = i32(round(f32(atomicLoad(&s_rec[l])) * (REC_FIX / 65536.0)));
      atomicAdd(&stats[REC_ST + l], bitcast<u32>(v));
      if (RECYCLE_REG > 1u) { atomicAdd(&delta[RECYCLE_OFF + REC_RA + 3u * rec_region(gid.x - l) + l], v); }
    }
  }
}

// One thread: settle the pool after field_step (pool += removed - paid) and set next tick's payout factor k.
@compute @workgroup_size(1)
fn recycle_step() {
  let removed = f32(bitcast<i32>(atomicLoad(&stats[REC_ST]))) / REC_FIX;
  let paid = f32(bitcast<i32>(atomicLoad(&stats[REC_ST + 1u]))) / REC_FIX;
  let demand = f32(bitcast<i32>(atomicLoad(&stats[REC_ST + 2u]))) / REC_FIX;
  let resp = f32(atomicLoad(&delta[RECYCLE_OFF + 4u])) * INV_FIX;   // --recycle-waste, spent by cells last tick
  let pool = field[RECYCLE_OFF] + removed - paid + resp;
  field_next[RECYCLE_OFF] = pool;
  field_next[RECYCLE_OFF + 1u] = clamp(max(pool, 0.0) * RECYCLE_RATE / max(demand, 1e-6), 0.0, RECYCLE_KMAX);
  field_next[RECYCLE_OFF + 2u] = removed;
  field_next[RECYCLE_OFF + 3u] = paid;
}

// --recycle-regions: settle each region's pool and set its payout factor; words 0..3 keep the world totals.
@compute @workgroup_size(1)
fn recycle_step_reg() {
  let nr = RECYCLE_REG * RECYCLE_REG;
  let resp = f32(atomicLoad(&delta[RECYCLE_OFF + 4u])) * INV_FIX / f32(nr);
  var tp = 0.0;
  var tr = 0.0;
  var tq = 0.0;
  var td = 0.0;
  for (var r = 0u; r < nr; r++) {
    let a = RECYCLE_OFF + REC_RA + 3u * r;
    let removed = f32(atomicExchange(&delta[a], 0)) / REC_FIX;
    let paid = f32(atomicExchange(&delta[a + 1u], 0)) / REC_FIX;
    let demand = f32(atomicExchange(&delta[a + 2u], 0)) / REC_FIX;
    let w = RECYCLE_OFF + REC_RP + 2u * r;
    let pool = field[w] + removed - paid + resp;
    field_next[w] = pool;
    field_next[w + 1u] = clamp(max(pool, 0.0) * RECYCLE_RATE / max(demand, 1e-6), 0.0, RECYCLE_KMAX);
    tp += pool;
    tr += removed;
    tq += paid;
    td += demand;
  }
  field_next[RECYCLE_OFF] = tp;
  field_next[RECYCLE_OFF + 1u] = clamp(max(tp, 0.0) * RECYCLE_RATE / max(td, 1e-6), 0.0, RECYCLE_KMAX);
  field_next[RECYCLE_OFF + 2u] = tr;
  field_next[RECYCLE_OFF + 3u] = tq;
}

@compute @workgroup_size(256)
fn field_channels(@builtin(global_invocation_id) gid: vec3u) {
  let id = gid.x / 4u;
  if (id < p.res * p.res) {
    _ = field_cell(id, gid.x % 4u, 4u);
  }
}

// Returns (energy removed from the food channels by decay and the clamp, light paid out, light demand) for --recycle.
fn field_cell(id: u32, lane: u32, stride: u32) -> vec3f {
  var rec = vec3f(0.0);
  let nfood = F - p.signals;
  var kpay = select(1.0, field[RECYCLE_OFF + 1u], RECYCLE);
  if (RECYCLE && RECYCLE_REG > 1u) { kpay = field[RECYCLE_OFF + REC_RP + 2u * rec_region(id) + 1u]; }
  let x = i32(id % p.res);
  let y = i32(id / p.res);
  let wp = (vec2f(f32(x), f32(y)) + 0.5) * p.cell - vec2f(1.0);
  let n0 = cidx(x - 1, y) * F;
  let n1 = cidx(x + 1, y) * F;
  let n2 = cidx(x, y - 1) * F;
  let n3 = cidx(x, y + 1) * F;
  let d0 = cidx(x - 1, y - 1) * F;
  let d1 = cidx(x + 1, y - 1) * F;
  let d2 = cidx(x - 1, y + 1) * F;
  let d3 = cidx(x + 1, y + 1) * F;
  let base = id * F;
  let sbase = BOUND_OFF + id * F;
  let channels = select(F, SUN_CH, p.tick == 0u && !MINERAL && !SEASON_FLIP && p.signals == 0u);
  for (var c = lane; c < channels; c += stride) {
    let v = field[base + c];
    var lap: f32;
    var df = diff_of(c);
    if (DIFF_MULTI) {
      lap = (4.0 * (field[n0 + c] + field[n1 + c] + field[n2 + c] + field[n3 + c])
           + (field[d0 + c] + field[d1 + c] + field[d2 + c] + field[d3 + c])
           - 20.0 * v) * 0.2;
      df = clamp(df / f32(DIFF_SUBS + 1u), 0.0, 0.15);
    } else {
      lap = field[n0 + c] + field[n1 + c] + field[n2 + c] + field[n3 + c] - 4.0 * v;
    }
    let bf = biome_f(c, wp);
    var out = v + df * lap - decay_of(c) * bf * v + f32(atomicLoad(&delta[base + c])) * INV_FIX;
    if (SUN_DECAY > 0.0 && c < SUN_CH) { out = v + df * lap - SUN_DECAY * bf * v + f32(atomicLoad(&delta[base + c])) * INV_FIX; }
    // --flow: a current carries the chemicals across the world (first-order upwind advection)
    if (FLOW_X != 0.0 || FLOW_Y != 0.0) {
      let ux = select(field[n1 + c], field[n0 + c], FLOW_X > 0.0);
      let uy = select(field[n3 + c], field[n2 + c], FLOW_Y > 0.0);
      out -= abs(FLOW_X) * (v - ux) + abs(FLOW_Y) * (v - uy);
    }
    if (RECYCLE && c < nfood) { rec.x += select(decay_of(c), SUN_DECAY, SUN_DECAY > 0.0 && c < SUN_CH) * bf * v; }
    if (MINERAL && SKY_SINK > 0.0 && c == MIN_CH && wp.y > 0.0) { out *= 1.0 - SKY_SINK; }
    if (SIG_WAVE > 0.0 && p.signals >= 2u && c >= F - p.signals) {
      let sidx = c - (F - p.signals);
      let dep = f32(atomicLoad(&delta[base + c])) * INV_FIX;
      let dc = decay_of(c);
      if ((sidx & 1u) == 0u && c + 1u < F) {
        out = (1.0 - dc) * v + SIG_WAVE * field[base + c + 1u] + dep;
      } else if ((sidx & 1u) == 1u) {
        let u = field[base + c - 1u];
        let lap_u = field[n0 + c - 1u] + field[n1 + c - 1u] + field[n2 + c - 1u] + field[n3 + c - 1u] - 4.0 * u;
        out = (1.0 - dc) * v + SIG_WAVE * (0.25 * lap_u - 0.04 * u) + dep;
      }
    }
    if (QUAD_K > 0.0 && c >= SUN_CH && c < nfood) { out -= QUAD_K * max(v, 0.0) * max(v, 0.0); }
    if (SORB && c >= SUN_CH) {
      var mob = max(out, 0.0);
      let bd = max(field[sbase + c], 0.0) * (1.0 - decay_of(c));
      let xs = clamp(SORB_KON * mob - SORB_KOFF * bd, -bd, mob);
      mob -= xs;
      out = mob;
      field_next[sbase + c] = bd + xs;
    }
    field_next[base + c] = out;
    if (stride > 1u) {
      atomicStore(&delta[base + c], 0);
      if (FIELD_COMPETE) { atomicStore(&delta[p.res * p.res * (F + 1u) + base + c], 0); }
    }
  }
  // Sunlight: drifting Gaussian sources, each feeding one channel (or a seed-chosen subset of S channels
  // under --sun-spread S>1, light split 1/S each), logistic.
  let spread = max(SUN_SPREAD, 1u);
  let cyclic = stride == SUN_CH && !MINERAL && spread <= 1u;
  let step = select(1u, stride, cyclic);
  for (var s = select(0u, lane, cyclic); s < p.n_src; s += step) {
    let c = select(p.src_ch[s / 4u][s % 4u], lane, cyclic);
    if ((spread <= 1u || c >= SUN_CH) && c % stride != lane) { continue; }
    let src = p.src[s];
    var d = wp - src.xy;
    if (WRAP_POS) { d -= round(d * 0.5) * 2.0; }
    var g = exp(-dot(d, d) / (src.z * src.z));
    if (SUN_ELONG != 1.0) {
      let dv = p.src_dir[s / 2u];
      let u = select(dv.xy, dv.zw, (s & 1u) == 1u);
      let a = dot(d, u);
      let b = d.x * u.y - d.y * u.x;
      g = exp(-(a * a / (SUN_ELONG * SUN_ELONG) + b * b) / (src.z * src.z));
    }
    if (g < 0.01) { continue; }
    if (spread > 1u && c < SUN_CH) {
      let mask = p.src_mask[s / 4u][s % 4u];
      let q0 = (src.w * g) / f32(spread);
      for (var j = 0u; j < SUN_CH; j++) {
        if (((mask >> j) & 1u) == 0u) { continue; }
        if (j % stride != lane) { continue; }
        let v = field_next[base + j];
        let q = q0 * max(1.0 - v / p.sun_cap, 0.0);
        field_next[base + j] = v + kpay * q;
        rec.y += kpay * q;
        rec.z += q;
      }
    } else {
      let v = field_next[base + c];
      let q = src.w * g * max(1.0 - v / p.sun_cap, 0.0);
      field_next[base + c] = v + kpay * q;
      rec.y += kpay * q;
      rec.z += q;
    }
  }
  if (SUN_BASE > 0.0) {
    for (var c = lane; c < SUN_CH; c += stride) {
      let v = field_next[base + c];
      let q = SUN_BASE * max(1.0 - v / p.sun_cap, 0.0);
      field_next[base + c] = v + kpay * q;
      rec.y += kpay * q;
      rec.z += q;
    }
  }
  if (SEASON_FLIP && lane == stride - 1u) { field_next[base + F - 1u] = select(0.0, 0.5, p.season > 0.0); }
  for (var c = lane; c < channels; c += stride) {
    if ((SIGNED_SIG || SIG_WAVE > 0.0) && p.signals != 0u && c >= F - p.signals) {
      field_next[base + c] = clamp(field_next[base + c], -4.0, 4.0);
    } else {
      if (RECYCLE && c < nfood) { rec.x -= max(-field_next[base + c], 0.0); }
      field_next[base + c] = max(field_next[base + c], 0.0);
    }
  }
  // --convert: enzyme-catalysed SRC -> DST reaction at this pixel (single-thread per pixel path).
  if (CONVERT_RATE > 0.0 && stride == 1u) {
    var e = 0.0;
    for (var k = F - p.signals; k < F; k++) { e += max(field_next[base + k], 0.0); }
    let sv = max(field_next[base + CONVERT_SRC], 0.0);
    let q = min(CONVERT_RATE * (e / (e + CAT_HALF)) * sv, sv);
    if (q > 0.0) {
      field_next[base + CONVERT_SRC] = sv - q;
      field_next[base + CONVERT_DST] = field_next[base + CONVERT_DST] + q;
    }
  }
  if (lane != 0u) { return rec; }
  // Last tick's head count per grid cell, so absorption can be shared fairly.
  let cc = p.res * p.res * F + id;
  field_next[cc] = f32(atomicLoad(&delta[cc]));
  if (stride > 1u) { atomicStore(&delta[cc], 0); }
  if (KIN_COHERE > 0.0) {
    let cells = p.res * p.res;
    for (var k = 0u; k < 4u; k++) {
      let kc = KIN_COHERE_OFF + k * cells + id;
      field_next[kc] = f32(atomicLoad(&delta[kc])) * INV_FIX;
    }
  }
  if (WAKE_ALIGN > 0.0) {
    let cells = p.res * p.res;
    let i0 = cidx(x - 1, y);
    let i1 = cidx(x + 1, y);
    let i2 = cidx(x, y - 1);
    let i3 = cidx(x, y + 1);
    for (var k = 0u; k < 3u; k++) {
      let wo = WAKE_OFF + k * cells;
      let prev = field[wo + id];
      let lapw = field[wo + i0] + field[wo + i1] + field[wo + i2] + field[wo + i3] - 4.0 * prev;
      let dep = f32(atomicLoad(&delta[wo + id])) * INV_FIX;
      field_next[wo + id] = 0.72 * (prev + 0.12 * lapw) + dep;
    }
  }
  return rec;
}

// Pure isotropic 9-point diffusion substep (--field-substeps K > 0): expands macroscopic field
// length scales (L = 20-50 grid squares) for giant dark vacuoles, 1-cell rings, and smooth circular halos.
@compute @workgroup_size(64)
fn field_diffuse(@builtin(global_invocation_id) gid: vec3u) {
  let id = gid.x;
  if (id >= p.res * p.res) { return; }
  let x = i32(id % p.res);
  let y = i32(id / p.res);
  let n0 = cidx(x - 1, y) * F;
  let n1 = cidx(x + 1, y) * F;
  let n2 = cidx(x, y - 1) * F;
  let n3 = cidx(x, y + 1) * F;
  let d0 = cidx(x - 1, y - 1) * F;
  let d1 = cidx(x + 1, y - 1) * F;
  let d2 = cidx(x - 1, y + 1) * F;
  let d3 = cidx(x + 1, y + 1) * F;
  let base = id * F;
  for (var c = 0u; c < F; c++) {
    let v = field[base + c];
    if (SIG_WAVE > 0.0 && p.signals >= 2u && c >= F - p.signals) {
      field_next[base + c] = v;
      continue;
    }
    var dsub = diff_of(c);
    if (DIFF_MULTI) {
      dsub = clamp(dsub / f32(DIFF_SUBS + 1u), 0.0, 0.15);
    } else {
      dsub = clamp(dsub, 0.0, 0.15);
    }
    if (dsub <= 0.0) {
      field_next[base + c] = v;
      continue;
    }
    let lap9 = (4.0 * (field[n0 + c] + field[n1 + c] + field[n2 + c] + field[n3 + c])
              + (field[d0 + c] + field[d1 + c] + field[d2 + c] + field[d3 + c])
              - 20.0 * v) * 0.2;
    if (SIGNED_SIG && p.signals != 0u && c >= F - p.signals) {
      field_next[base + c] = clamp(v + dsub * lap9, -4.0, 4.0);
    } else {
      field_next[base + c] = max(v + dsub * lap9, 0.0);
    }
  }
  let cc = p.res * p.res * F + id;
  if (STERIC_BLUR > 0.0) {
    let hc0 = p.res * p.res * F;
    let cv = field[cc];
    let clap9 = (4.0 * (field[hc0 + cidx(x - 1, y)] + field[hc0 + cidx(x + 1, y)]
                      + field[hc0 + cidx(x, y - 1)] + field[hc0 + cidx(x, y + 1)])
               + (field[hc0 + cidx(x - 1, y - 1)] + field[hc0 + cidx(x + 1, y - 1)]
                + field[hc0 + cidx(x - 1, y + 1)] + field[hc0 + cidx(x + 1, y + 1)])
               - 20.0 * cv) * 0.2;
    field_next[cc] = max(cv + STERIC_BLUR * clap9, 0.0);
  } else {
    field_next[cc] = field[cc];
  }
  if (KIN_COHERE > 0.0) {
    let cells = p.res * p.res;
    for (var k = 0u; k < 4u; k++) {
      let ko = KIN_COHERE_OFF + k * cells;
      let kc = ko + id;
      if (STERIC_BLUR > 0.0) {
        let kv = field[kc];
        let klap9 = (4.0 * (field[ko + cidx(x - 1, y)] + field[ko + cidx(x + 1, y)]
                          + field[ko + cidx(x, y - 1)] + field[ko + cidx(x, y + 1)])
                   + (field[ko + cidx(x - 1, y - 1)] + field[ko + cidx(x + 1, y - 1)]
                    + field[ko + cidx(x - 1, y + 1)] + field[ko + cidx(x + 1, y + 1)])
                   - 20.0 * kv) * 0.2;
        field_next[kc] = kv + STERIC_BLUR * klap9;
      } else {
        field_next[kc] = field[kc];
      }
    }
  }
  if (WAKE_ALIGN > 0.0) {
    let cells = p.res * p.res;
    for (var k = 0u; k < 3u; k++) {
      let wo = WAKE_OFF + k * cells;
      field_next[wo + id] = field[wo + id];
    }
  }
  if (RECYCLE && id == 0u) {
    for (var k = 0u; k < 4u; k++) { field_next[RECYCLE_OFF + k] = field[RECYCLE_OFF + k]; }
    if (RECYCLE_REG > 1u) {
      let nr2 = 2u * RECYCLE_REG * RECYCLE_REG;
      for (var k = 0u; k < nr2; k++) { field_next[RECYCLE_OFF + REC_RP + k] = field[RECYCLE_OFF + REC_RP + k]; }
    }
  }
  if (SORB) {
    // --sorb: the immobile bound plane (BOUND_OFF + id*F + c) is not diffused; carry it unchanged across the swap.
    let sbase = BOUND_OFF + id * F;
    for (var c = 0u; c < F; c++) { field_next[sbase + c] = field[sbase + c]; }
  }
}

// --long-range K: extra diffusion substeps applied ONLY to the first K organic channels (they also get the
// regular field_diffuse passes). Copies every other lane/plane unchanged so advance_field swaps safely.
@compute @workgroup_size(64)
fn field_diffuse_long(@builtin(global_invocation_id) gid: vec3u) {
  let id = gid.x;
  if (id >= p.res * p.res) { return; }
  let x = i32(id % p.res);
  let y = i32(id / p.res);
  let n0 = cidx(x - 1, y) * F;
  let n1 = cidx(x + 1, y) * F;
  let n2 = cidx(x, y - 1) * F;
  let n3 = cidx(x, y + 1) * F;
  let d0 = cidx(x - 1, y - 1) * F;
  let d1 = cidx(x + 1, y - 1) * F;
  let d2 = cidx(x - 1, y + 1) * F;
  let d3 = cidx(x + 1, y + 1) * F;
  let base = id * F;
  for (var c = 0u; c < F; c++) {
    let v = field[base + c];
    if (LONG_N > 0u && c >= SUN_CH && c < SUN_CH + LONG_N) {
      let dsub = clamp(LONG_D, 0.0, 0.15);
      let lap9 = (4.0 * (field[n0 + c] + field[n1 + c] + field[n2 + c] + field[n3 + c])
                + (field[d0 + c] + field[d1 + c] + field[d2 + c] + field[d3 + c])
                - 20.0 * v) * 0.2;
      field_next[base + c] = max(v + dsub * lap9, 0.0);
    } else {
      field_next[base + c] = v;
    }
  }
  // All non-long-range planes are carried unchanged (normal steric blur/kin already ran in field_diffuse).
  let cc = p.res * p.res * F + id;
  field_next[cc] = field[cc];
  if (KIN_COHERE > 0.0) {
    let cells = p.res * p.res;
    for (var k = 0u; k < 4u; k++) { let kc = KIN_COHERE_OFF + k * cells + id; field_next[kc] = field[kc]; }
  }
  if (WAKE_ALIGN > 0.0) {
    let cells = p.res * p.res;
    for (var k = 0u; k < 3u; k++) { let wo = WAKE_OFF + k * cells; field_next[wo + id] = field[wo + id]; }
  }
  if (RECYCLE && id == 0u) {
    for (var k = 0u; k < 4u; k++) { field_next[RECYCLE_OFF + k] = field[RECYCLE_OFF + k]; }
    if (RECYCLE_REG > 1u) {
      let nr2 = 2u * RECYCLE_REG * RECYCLE_REG;
      for (var k = 0u; k < nr2; k++) { field_next[RECYCLE_OFF + REC_RP + k] = field[RECYCLE_OFF + REC_RP + k]; }
    }
  }
  if (SORB) {
    let sbase = BOUND_OFF + id * F;
    for (var c = 0u; c < F; c++) { field_next[sbase + c] = field[sbase + c]; }
  }
}

// --phase-sep: conservative Cahn-Hilliard step on the first PHASE_CH organic channels.
fn lap9_v(x: i32, y: i32, c: u32) -> f32 {
  let v = field[cidx(x, y) * F + c];
  let s4 = field[cidx(x - 1, y) * F + c] + field[cidx(x + 1, y) * F + c]
         + field[cidx(x, y - 1) * F + c] + field[cidx(x, y + 1) * F + c];
  let d4 = field[cidx(x - 1, y - 1) * F + c] + field[cidx(x + 1, y - 1) * F + c]
         + field[cidx(x - 1, y + 1) * F + c] + field[cidx(x + 1, y + 1) * F + c];
  return (4.0 * s4 + d4 - 20.0 * v) * 0.2;
}
fn mu_phase(x: i32, y: i32, c: u32) -> f32 {
  let v = field[cidx(x, y) * F + c];
  // clamp u for the double-well slope so f'' stays bounded (explicit stability when v spikes)
  let u = clamp(v / max(PHASE_HI, 1e-3), 0.0, 1.25);
  return v * (1.0 - u) * (1.0 - 2.0 * u) - PHASE_KAPPA * lap9_v(x, y, c);
}
@compute @workgroup_size(64)
fn field_phase(@builtin(global_invocation_id) gid: vec3u) {
  let id = gid.x;
  if (id >= p.res * p.res) { return; }
  let x = i32(id % p.res);
  let y = i32(id / p.res);
  let base = id * F;
  for (var c = 0u; c < F; c++) {
    let v = field[base + c];
    if (PHASE_SEP > 0.0 && PHASE_CH > 0u && c >= SUN_CH && c < SUN_CH + PHASE_CH) {
      let mc = mu_phase(x, y, c);
      let mxp = mu_phase(x + 1, y, c);
      let mxm = mu_phase(x - 1, y, c);
      let myp = mu_phase(x, y + 1, c);
      let mym = mu_phase(x, y - 1, c);
      let d = PHASE_SEP * ((mxp + mxm + myp + mym) - 4.0 * mc);
      field_next[base + c] = max(v + d, 0.0);
    } else {
      field_next[base + c] = v;
    }
  }
  let cc = p.res * p.res * F + id;
  field_next[cc] = field[cc];
  if (KIN_COHERE > 0.0) {
    let cells = p.res * p.res;
    for (var k = 0u; k < 4u; k++) { let kc = KIN_COHERE_OFF + k * cells + id; field_next[kc] = field[kc]; }
  }
  if (WAKE_ALIGN > 0.0) {
    let cells = p.res * p.res;
    for (var k = 0u; k < 3u; k++) { let wo = WAKE_OFF + k * cells; field_next[wo + id] = field[wo + id]; }
  }
  if (RECYCLE && id == 0u) {
    for (var k = 0u; k < 4u; k++) { field_next[RECYCLE_OFF + k] = field[RECYCLE_OFF + k]; }
    if (RECYCLE_REG > 1u) {
      let nr2 = 2u * RECYCLE_REG * RECYCLE_REG;
      for (var k = 0u; k < nr2; k++) { field_next[RECYCLE_OFF + REC_RP + k] = field[RECYCLE_OFF + REC_RP + k]; }
    }
  }
  if (SORB) {
    let sbase = BOUND_OFF + id * F;
    for (var c2 = 0u; c2 < F; c2++) { field_next[sbase + c2] = field[sbase + c2]; }
  }
}

// --phase-blk B>1: coarse-grid conservative Cahn-Hilliard on BxB block means of the phase channels.
fn cmean(bx: i32, by: i32, c: u32) -> f32 {
  let B = i32(max(PHASE_BLK, 1u));
  var s = 0.0;
  for (var dy = 0; dy < B; dy++) {
    for (var dx = 0; dx < B; dx++) {
      s += field[cidx(bx * B + dx, by * B + dy) * F + c];
    }
  }
  return s / f32(B * B);
}
fn lap9_cb(bx: i32, by: i32, c: u32) -> f32 {
  let v = cmean(bx, by, c);
  let s4 = cmean(bx - 1, by, c) + cmean(bx + 1, by, c) + cmean(bx, by - 1, c) + cmean(bx, by + 1, c);
  let d4 = cmean(bx - 1, by - 1, c) + cmean(bx + 1, by - 1, c) + cmean(bx - 1, by + 1, c) + cmean(bx + 1, by + 1, c);
  return (4.0 * s4 + d4 - 20.0 * v) * 0.2;
}
fn mu_cb(bx: i32, by: i32, c: u32) -> f32 {
  let v = cmean(bx, by, c);
  let u = clamp(v / max(PHASE_HI, 1e-3), 0.0, 1.25);
  return v * (1.0 - u) * (1.0 - 2.0 * u) - PHASE_KAPPA * lap9_cb(bx, by, c);
}
@compute @workgroup_size(64)
fn field_phase_coarse(@builtin(global_invocation_id) gid: vec3u) {
  let id = gid.x;
  if (id >= p.res * p.res) { return; }
  let x = i32(id % p.res);
  let y = i32(id / p.res);
  let B = i32(max(PHASE_BLK, 1u));
  let bx = x / B;
  let by = y / B;
  let base = id * F;
  for (var c = 0u; c < F; c++) {
    let v = field[base + c];
    if (PHASE_SEP > 0.0 && PHASE_CH > 0u && c >= SUN_CH && c < SUN_CH + PHASE_CH) {
      let mc = mu_cb(bx, by, c);
      let d = PHASE_SEP * ((mu_cb(bx + 1, by, c) + mu_cb(bx - 1, by, c) + mu_cb(bx, by + 1, c) + mu_cb(bx, by - 1, c)) - 4.0 * mc);
      field_next[base + c] = max(v + d, 0.0);
    } else {
      field_next[base + c] = v;
    }
  }
  let cc = p.res * p.res * F + id;
  field_next[cc] = field[cc];
  if (KIN_COHERE > 0.0) {
    let cells = p.res * p.res;
    for (var k = 0u; k < 4u; k++) { let kc = KIN_COHERE_OFF + k * cells + id; field_next[kc] = field[kc]; }
  }
  if (WAKE_ALIGN > 0.0) {
    let cells = p.res * p.res;
    for (var k = 0u; k < 3u; k++) { let wo = WAKE_OFF + k * cells; field_next[wo + id] = field[wo + id]; }
  }
  if (RECYCLE && id == 0u) {
    for (var k = 0u; k < 4u; k++) { field_next[RECYCLE_OFF + k] = field[RECYCLE_OFF + k]; }
    if (RECYCLE_REG > 1u) {
      let nr2 = 2u * RECYCLE_REG * RECYCLE_REG;
      for (var k = 0u; k < nr2; k++) { field_next[RECYCLE_OFF + REC_RP + k] = field[RECYCLE_OFF + REC_RP + k]; }
    }
  }
  if (SORB) {
    let sbase = BOUND_OFF + id * F;
    for (var c2 = 0u; c2 < F; c2++) { field_next[sbase + c2] = field[sbase + c2]; }
  }
}

// --- a random particle (initial seeding and continuous spawning) ------------------
fn random_particle(key: u32) -> Particle {
  var pt: Particle;
  pt.pos = vec2f(rnd(key ^ 0x1u), rnd(key ^ 0x2u)) * 1.96 - vec2f(0.98);
  pt.vel = vec2f(0.0);
  pt.energy = p.spawn_e;
  pt.age = 1u;
  pt.alive = 1u;
  pt.colour = 0xff808080u;
  return pt;
}

override RANDOM_KEYS: u32 = 0u;

fn set_random_key(slot: u32, key: u32) {
  if (RANDOM_KEYS != 0u) {
    atomicStore(&jobs[RANDOM_KEYS + slot], select(0u, key, p.init_w == 1.0));
  }
}

fn seed_state(slot: u32, key: u32) {
  for (var j = 0u; j < NL * H; j++) { hidden[slot * NL * H + j] = 0.0; }
  for (var j = 0u; j < ACT; j++) { act[slot * ACT + j] = 0.0; }
  if (PLAST > 0.0) { for (var j = 0u; j < PLW; j++) { act[pl(slot, j)] = 0.0; } }
  particles[slot] = random_particle(key);
  set_random_key(slot, key);
  if (MINERAL) { act[nslot(slot)] = 2.0 * N_DIV; act[nslot(slot) + 1u] = 0.0; }
  if (NN_MOTOR > 0.0) { act[mslot(slot)] = 0.0; act[mslot(slot) + 1u] = 0.0; }
}

fn random_input_word(key: u32, w: u32) -> u32 {
  let r = pcg(key ^ (w * 0x9E3779B9u));
  let scale = select(p.init_w / sqrt(f32(NIN) * 0.5), p.init_w * sqrt(3.0 / (f32(NIN) * 0.5)), XAVIER_INIT);
  var x = (rnd(r) * 2.0 - 1.0) * scale;
  let y = (rnd(r ^ 0x5bd1e995u) * 2.0 - 1.0) * scale;
  if (XAVIER_INIT && (w % L1W) == 49u) { x = 0.0; }
  return pack2x16float(vec2f(x, y));
}

// Genome word w of a random particle (depends only on key and w, so any thread can write it).
fn random_word(slot: u32, key: u32, w: u32) {
  if (w < OFF_W2) {
    gw_set(slot, w, random_input_word(key, w));
    return;
  }
  {
    let k = pcg(key ^ (w * 0x9E3779B9u));
    var a = rnd(k) * 2.0 - 1.0;
    var b = rnd(k ^ 0x5bd1e995u) * 2.0 - 1.0;
    if (w < OFF_CHEM) {
      if (XAVIER_INIT) {
        if ((w - OFF_W2) % L2W == H / 2u) { a = 0.0; b = 0.0; }
        else { let s = p.init_w * sqrt(3.0 / f32(H)); a *= s; b *= s; }
      } else {
        a *= p.init_w * 0.35; b *= p.init_w * 0.35;
      }
    } else if (w < OFF_CHEM + 32u) {
      // energy value and push/pull per channel: uniform in [-1, 1]
      if ((SPAWN_PUSH != 1.0 || SPAWN_SPREAD != 0.0) && w >= OFF_CHEM + 16u) {
        let ks = SPAWN_PUSH * exp2(SPAWN_SPREAD * (rnd(key ^ 0x51ED2701u) * 2.0 - 1.0));
        a *= ks; b *= ks;
      }
      // Newborns can start attracted to the signal channels (push word, signal lanes),
      // so the first signals have someone to move; it is heritable from there.
      if (w >= OFF_CHEM + 16u && p.signals != 0u && p.signal_pull != 0.0) {
        let c0 = (w - OFF_CHEM - 16u) * 2u;
        if (c0 >= F - p.signals) { a = p.signal_pull + a * 0.25; }
        if (c0 + 1u >= F - p.signals) { b = p.signal_pull + b * 0.25; }
      }
    } else if (w < OFF_TRAIT) {
      // absorption rate logits, mostly low: a particle starts by tasting a few channels
      a = a * 2.5 - 1.5; b = b * 2.5 - 1.5;
    } else if (w == OFF_TRAIT) {
      a = a * 2.0;                       // sense range logit
      b = 4.0 + rnd(k ^ 77u) * f32(H - 4u);  // active hidden units, 4..H
      if (UNITS_HI > 0.0) {
        let lo = clamp(UNITS_LO, 1.0, f32(H));
        b = lo + rnd(k ^ 77u) * (clamp(UNITS_HI, lo, f32(H)) - lo);
      }
    } else if (w == OFF_TRAIT + 1u) {
      a = rnd(k) * 2.0;                  // copy fidelity q (mutation scale 2^-q)
      b = rnd(k ^ 99u);                  // lineage hue
    } else if (w == OFF_TRAIT + 2u) {
      // evolved physics: damping and movement gain, as log2 multipliers (x phys)
    } else if (w == OFF_TRAIT + 3u) {
      b = 0.0;                           // x: cohesion (pull up the head-count gradient)
    } else if (w == OFF_TRAIT + 4u) {
      // evolved field-coupling physics: log2 gains on absorb (.x) and push (.y), uniform in [-2,2]
      a = rnd(k) * 4.0 - 2.0;
      b = rnd(k ^ 0x9E3779B9u) * 4.0 - 2.0;
    } else if (w == OFF_TRAIT + 5u) {
      // evolved field-coupling physics: log2 gain on write (.x), uniform in [-2,2]
      a = rnd(k) * 4.0 - 2.0;
      b = 0.0;
    } else if (w >= OFF_L2 && w < OFF_T2) {
      let rscale = select(1.0, 0.1, RES_LAYERS);
      if (XAVIER_INIT) {
        let lay_off = select(OFF_L2, OFF_L3, w >= OFF_L3);
        if ((w - lay_off) % L2RW == H) { a = 0.0; b = 0.0; }
        else { let s = p.init_w * sqrt(3.0 / f32(H)) * rscale; a *= s; b *= s; }
      } else {
        let s = p.init_w / sqrt(f32(H)) * rscale;
        a *= s; b *= s;   // deeper layers (near-identity residual init when RES_LAYERS)
      }
    } else if (w == OFF_T2) {
      a = rnd(k ^ 31u) * f32(H);         // layer-2 units, 0..H
      if (UNITS_HI > 0.0) { a = rnd(k ^ 31u) * min(UNITS_HI, f32(H)); }
      b = rnd(k ^ 32u) * 1.5 - 1.0;      // layer-1 recurrence gate: clamp(1 + b, 0, 1)
      if (MLP_START) { a = 0.0; b = -1.0; }
    } else if (w == OFF_T2 + 1u) {
      a = rnd(k ^ 33u) * f32(H);         // layer-3 units, 0..H
      if (UNITS_HI > 0.0) { a = rnd(k ^ 33u) * min(UNITS_HI, f32(H)); }
      b = rnd(k ^ 34u) * 1.5 - 1.0;      // layer-2 recurrence gate
      if (MLP_START) { a = 0.0; b = -1.0; }
    } else if (w == OFF_T2 + 2u) {
      a = rnd(k ^ 35u) * 1.5 - 1.0;      // layer-3 recurrence gate
      b = rnd(k ^ 36u) * 4.0 - 2.0;      // ageing-rate logit (used with --age-rate)
      if (MLP_START) { a = -1.0; }
    } else if (w >= OFF_SMASK) {
      // sense genes: uniform in [P - 1, P], so each input is held (gene >= 0) with chance P;
      // ordinary mutation moves them, so genes near 0 switch their input on and off
      if (SENSE_MUT > 0.0) { a = rnd(k) - (1.0 - SENSE_MUT); b = rnd(k ^ 0x5bd1e995u) - (1.0 - SENSE_MUT); }
      else { a = 0.0; b = 0.0; }
    } else if (w >= OFF_MOTOR) {
      // 2D motor output rows (fx, fy): zero-centered bias, responsive hidden weights so random RNNs steer from tick 1
      if ((w - OFF_MOTOR) % L2W == H / 2u) { a = a * 0.25; b = 0.0; }
      else { a *= p.init_w * 0.8; b *= p.init_w * 0.8; }
    } else if (w >= OFF_BITE) {
      // bite output row: bias starts at -1 +- 1.5, so a few cells bite from the start
      if (w - OFF_BITE == H / 2u) { a = -1.0 + a * 1.5; b = 0.0; }
      else { a *= p.init_w * 2.0; b *= p.init_w * 2.0; }
    } else if (w >= OFF_SENSE) {
      a = a * 2.0; b = b * 2.0;          // per-channel sense range logits, like the global one
    } else if (w >= OFF_ABS) {
      // absorb-gate output rows: under XAVIER_INIT, scale cleanly by sqrt(3/H) so logits aren't 10x saturated.
      if (XAVIER_INIT) {
        if ((w - OFF_ABS) % L2W == H / 2u) {
          if (ABS_BIAS_ZERO) { a = 0.0; b = 0.0; } else { a = 1.0; b = 0.0; }
        } else {
          let s = p.init_w * sqrt(3.0 / f32(H)); a *= s; b *= s;
        }
      } else {
        if ((w - OFF_ABS) % L2W == H / 2u) {
          if (ABS_BIAS_ZERO) { a = a * 1.2; b = 0.0; } else { a = 1.5 + a * 1.5; b = 0.0; }
        }
        else { a *= p.init_w * 2.0; b *= p.init_w * 2.0; }
      }
    } else {
      a = 0.0; b = 0.0;
    }
    gw_set(slot, w, pack2x16float(vec2f(a, b)));
  }
}

@compute @workgroup_size(64)
fn seed_pass(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lane: u32) {
  let i = wid.y * 65535u + wid.x;
  if (i >= p.init_n || i >= p.n) { return; }
  let key = pcg(i * 0x27D4EB2Fu ^ p.seed * 0x85EBCA6Bu);
  for (var w = lane; w < GW; w += 64u) { random_word(i, key, w); }
  if (lane == 0u) { seed_state(i, key); }
}

// One 64-thread workgroup per spawn attempt; the threads share the genome writes.
var<workgroup> s_alive: u32;
@compute @workgroup_size(64)
fn spawn(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) l: u32) {
  let j = wid.x;
  if (j >= p.spawn_n) { return; }
  // Distinct slots within a tick: base + j * stride, stride * spawn_n < n.
  let stride = max(p.n / max(p.spawn_n, 1u), 1u);
  var slot = (pcg(p.tick ^ p.seed * 0x9E3779B9u) + j * stride) % p.n;
  if (SPAWN_RESERVE > 0u) {
    let r = min(SPAWN_RESERVE, p.n);
    slot = p.n - r + (pcg(p.tick ^ p.seed * 0x9E3779B9u) + j * max(r / max(p.spawn_n, 1u), 1u)) % r;
  }
  if (l == 0u) {
    s_alive = min(particles[slot].alive, 1u);
    if (RECYCLE && SPAWN_POOL > 0.0) {
      // how many whole spawns the share buys; the fraction left over is a chance of one more
      let can = SPAWN_POOL * max(field[RECYCLE_OFF], 0.0) / (p.spawn_e + CORPSE);
      let luck = f32(pcg(p.tick * 0x2545F491u ^ p.seed)) / 4294967296.0;
      if (f32(j) + luck >= can) { s_alive = 2u; }
    }
  }
  let taken = workgroupUniformLoad(&s_alive);
  if (taken == 2u || (taken != 0u && !SPAWN_REPLACE)) { return; }
  let key = pcg(p.tick * 0x85EBCA6Bu ^ j * 0xC2B2AE35u ^ p.seed);
  for (var w = l; w < GW; w += 64u) { random_word(slot, key, w); }
  for (var k = l; k < NL * H; k += 64u) { hidden[slot * NL * H + k] = 0.0; }
  for (var k = l; k < ACT; k += 64u) { act[slot * ACT + k] = 0.0; }
  if (PLAST > 0.0) { for (var k = l; k < PLW; k += 64u) { act[pl(slot, k)] = 0.0; } }
  if (l == 0u) {
    particles[slot] = random_particle(key);
    set_random_key(slot, key);
    if (RECYCLE && SPAWN_POOL > 0.0) {
      particles[slot].energy = p.spawn_e;
      atomicAdd(&delta[RECYCLE_OFF + 4u], fx(-(p.spawn_e + CORPSE)));   // settled by the next recycle_step
    } else if (CONSERVE) {
      // A spawned cell's energy comes out of the field where it appears (up to half of what is there).
      let gs = vec2i(round(grid_of(particles[slot].pos)));
      let cs = cidx(gs.x, gs.y);
      let nf = F - p.signals;
      var have = 0.0;
      for (var cc = 0u; cc < nf; cc++) { have += max(field[cs * F + cc], 0.0); }
      var e0 = min(p.spawn_e, 0.5 * have);
      // --recycle / --corpse with --conserve: a spawn also pays its --corpse reserve from the field square
      var paid = e0;
      if (RECYCLE || CORPSE > 0.0) {
        e0 = min(p.spawn_e, 0.5 * have - CORPSE);
        paid = e0 + CORPSE;
        if (e0 < 0.05) { particles[slot].alive = 0u; return; }
      }
      particles[slot].energy = e0;
      if (have > 1e-9) {
        for (var cc = 0u; cc < nf; cc++) {
          atomicAdd(&delta[cs * F + cc], fx(-paid * max(field[cs * F + cc], 0.0) / have));
        }
      }
    }
    if (MINERAL) { act[nslot(slot)] = 2.0 * N_DIV; act[nslot(slot) + 1u] = 0.0; }
    if (NN_MOTOR > 0.0) { act[mslot(slot)] = 0.0; act[mslot(slot) + 1u] = 0.0; }
    atomicAdd(&stats[3], 1u);
  }
}

// --- Evolvable rates (need --sense-ch 0: they live in the then-unused sense-range words) ---------------------------
// --clock 1: each cell inherits how often it thinks (every 1, 2, 4, 8 or 16 ticks; word OFF_SENSE .x). Thinking
//   costs: brain upkeep scales with think_every / interval, so a fast thinker pays more and a slow one less. A cell
//   also only divides on its think ticks.
// --tempo R: pace of life (OFF_SENSE .y): a heritable factor s = 2^(+-R) that scales absorption, upkeep and movement
//   gain by s and the division threshold by 1/s (clamped 0.5..2): fast cells eat, burn, move and breed fast.
// --plast K: in-life learning (OFF_SENSE+1 .x): a heritable learning rate eta = K * max(tanh(x), 0). Each think the
//   cell's energy change since its last think, against its own running average, is the reward; a learned bias on each
//   output (32 absorb gates, motor x/y, bite, split) moves along what the output did last time (node perturbation:
//   reward x (logit - its running mean)), with exploration noise only in cells that learn. Children start blank.
override CLOCK: bool = false;
override TEMPO: f32 = 0.0;
override PLAST: f32 = 0.0;
override PLAST_OFF: u32 = 0u;
override PLAST_DECAY: f32 = 0.001;
override PLAST_NOISE: f32 = 0.3;
// --plast-lambda L > 0: eligibility traces (e = L*e + new) so credit reaches actions a few thinks back, and the reward is a
// smoothed energy change (fast average of de against the slow one) instead of one think's de.
override PLAST_LAMBDA: f32 = 0.0;
const PLW: u32 = 112u;   // per cell: 36 learned biases, 36 running means, 36 eligibilities, e_prev, reward mean, reward scale
override FRASER_MODES: bool = false;

fn think_t(i: u32) -> u32 {
  if (!CLOCK) { return select(max(p.think_every, 1u), 1u, FRASER_MODES); }
  return 1u << u32(clamp(round(unpack2x16float(gw(i, OFF_SENSE)).x + 2.0), 0.0, 4.0));
}
fn tempo(i: u32) -> f32 {
  if (TEMPO == 0.0) { return 1.0; }
  return exp2(clamp(unpack2x16float(gw(i, OFF_SENSE)).y, -2.0, 2.0) * 0.5 * TEMPO);
}
fn eta_of(i: u32) -> f32 {
  if (PLAST == 0.0) { return 0.0; }
  return PLAST * max(tanh(unpack2x16float(gw(i, OFF_SENSE + 1u)).x), 0.0);
}
fn pl(i: u32, k: u32) -> u32 { return PLAST_OFF + i * PLW + k; }
// One output's learned logit: update its bias from the last action's eligibility and this think's reward, add
// exploration noise (learners only), and keep the new eligibility.
fn plastic(i: u32, k: u32, z: f32, rn: f32, et: f32) -> f32 {
  let bi = pl(i, k);
  let mi = pl(i, 36u + k);
  let ei = pl(i, 72u + k);
  var pb = act[bi];
  pb = clamp(pb + et * rn * act[ei] - PLAST_DECAY * pb, -4.0, 4.0);
  var zz = z + pb;
  if (et > 0.0) {
    let key = pcg(i * 0x9E3779B1u ^ p.tick * 0x85EBCA77u ^ k * 0xC2B2AE3Du ^ p.seed);
    zz += PLAST_NOISE * (rnd(key) + rnd(key ^ 0x5bd1e995u) - 1.0) * 2.45;
  }
  let mu = mix(act[mi], zz, 0.1);
  act[bi] = pb;
  act[mi] = mu;
  act[ei] = select(zz - mu, PLAST_LAMBDA * act[ei] + (zz - mu), PLAST_LAMBDA > 0.0);
  return zz;
}

// --bite-ahead D (front mouth): a moving cell bites the grid square D squares ahead of it along its velocity, so in a
// body that swims, only its leading cells meet strangers to eat. Victims still lose energy from their own square.
override BITE_AHEAD: f32 = 0.0;
override PAIN: bool = false;
fn bite_sq(pt: Particle, ci: u32) -> u32 {
  if (BITE_AHEAD == 0.0) { return ci; }
  let sp = length(pt.vel);
  if (sp < 1e-4) { return ci; }
  let gf = vec2i(round(grid_of(pt.pos) + pt.vel / sp * BITE_AHEAD));
  return cidx(gf.x, gf.y);
}

// Predation in one square: x = energy eaten there this tick, y = the pool it came from (kin-weighted with --kin-bite),
// z = total bite strength aimed at it; w unused. kin mean of the biters in m.
fn pred_sq(q: u32) -> vec4f {
  let pool = f32(atomicLoad(&delta[PRED_OFF + q])) * INV_FIX;
  let bt = f32(atomicLoad(&delta[PRED_OFF + p.res * p.res + q])) * INV_FIX;
  if (bt <= 1e-6) { return vec4f(0.0, pool, bt, 0.0); }
  if (KIN_PRED) {
    let cells = p.res * p.res;
    let m = vec2f(f32(atomicLoad(&delta[PRED_OFF + 2u * cells + q])), f32(atomicLoad(&delta[PRED_OFF + 3u * cells + q]))) * INV_FIX / bt;
    let eu = vec2f(f32(atomicLoad(&delta[PRED_OFF + 4u * cells + q])), f32(atomicLoad(&delta[PRED_OFF + 5u * cells + q]))) * INV_FIX;
    let pk = max(0.5 * (pool - dot(eu, m)), 0.0);
    if (pk <= 1e-5) { return vec4f(0.0, pk, bt, 0.0); }
    return vec4f(min(bt, pk * 0.5), pk, bt, 0.0);
  }
  if (pool <= 1e-6) { return vec4f(0.0, pool, bt, 0.0); }
  return vec4f(min(bt, pool * 0.5), pool, bt, 0.0);
}
fn pred_m(q: u32, bt: f32) -> vec2f {
  let cells = p.res * p.res;
  return vec2f(f32(atomicLoad(&delta[PRED_OFF + 2u * cells + q])), f32(atomicLoad(&delta[PRED_OFF + 3u * cells + q]))) * INV_FIX / max(bt, 1e-9);
}

fn cat_mult(g: vec2f, c: u32) -> f32 {
  if (CATALYST == 0.0 || p.signals == 0u || c >= F - p.signals) { return 1.0; }
  var e = 0.0;
  if (CATALYST_POOL) {
    for (var k = F - p.signals; k < F; k++) { e += max(sample(g, k), 0.0); }
  } else {
    e = max(sample(g, F - p.signals + c % p.signals), 0.0);
  }
  return 1.0 + CATALYST * e / (e + CAT_HALF);
}

// --mm-abs H: Monod/Michaelis-Menten saturation of uptake at high local field: factor S/(S+H).
fn mm_mult(c: u32, v: f32) -> f32 {
  if (MM_ABS > 0.0 && (!MM_ORG || c >= SUN_CH)) { let s = max(v, 0.0); return s / (s + MM_ABS); }
  return 1.0;
}

// Heritable per-particle field-coupling physics (Fraser: "physics is randomly evolved per
// particle within broad param ranges"): log2 gains on absorb, push and write, scaled by --phys.
// Genes live in OFF_TRAIT+4 (.x absorb, .y push) and OFF_TRAIT+5 (.x write); clamped to [-3,3]
// so each gain stays in [2^(-3*phys), 2^(3*phys)] (x0.35..2.83 at --phys 0.5). These only scale
// how strongly a lineage couples to the field: uptake is still capped by the field's own value
// and conservation, push is still proportional to absorbed field, writes are still paid from
// the cell's energy per unit deposited.
fn cpl_abs(i: u32) -> f32 {
  return exp2(clamp(unpack2x16float(gw(i, OFF_TRAIT + 4u)).x, -3.0, 3.0) * p.phys);
}
fn cpl_push(i: u32) -> f32 {
  return exp2(clamp(unpack2x16float(gw(i, OFF_TRAIT + 4u)).y, -3.0, 3.0) * p.phys);
}
fn cpl_write(i: u32) -> f32 {
  return exp2(clamp(unpack2x16float(gw(i, OFF_TRAIT + 5u)).x, -3.0, 3.0) * p.phys);
}

// --- demand (--crowd-share 2 only): what every cell wants from each channel where it is ---
// Runs before `agents` each tick, with the same position, rates and gates, so the absorbing
// cells all see this tick's full demand (a one-tick lag let a crowd moving into fresh field
// overdraw it many times, and the zero clamp turned that into free energy).
fn kin_tag(i: u32) -> vec2f {
  let h = unpack2x16float(gw(i, OFF_TRAIT + 1u)).y * 6.2831853;
  return vec2f(cos(h), sin(h));
}

override SLOT_START: u32 = 0u;
const CHECK_DIVISION: u32 = 0xffffffffu;
override BIN_START: u32 = 0u;
override LIVE_START: u32 = 0u;
override BIN_SIDE: u32 = 64u;

fn spatial_bin(slot: u32) -> u32 {
  let xy = vec2u(clamp((particles[slot].pos + vec2f(1.0)) * (0.5 * f32(BIN_SIDE)), vec2f(0.0), vec2f(f32(BIN_SIDE - 1u))));
  let base = BIN_START + (slot / p.per_buf) * BIN_SIDE * BIN_SIDE;
  if (p.init_n < p.n / 2u) { return base + xy.x + xy.y * BIN_SIDE; }
  let tile = xy / 8u;
  let within = xy % 8u;
  let block = tile.y * (BIN_SIDE / 8u) + tile.x;
  return base + block * 64u + within.y * 8u + within.x;
}

@compute @workgroup_size(128)
fn count_live(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.n) { return; }
  var bin = 0u;
  if (particles[i].alive != 0u) {
    bin = spatial_bin(i);
    atomicAdd(&jobs[bin], 1u);
  }
  if (SLOT_START != 0u) { atomicStore(&jobs[SLOT_START + i], bin); }
}

var<workgroup> bin_offsets: array<u32, 256>;

@compute @workgroup_size(256)
fn prefix_live(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) l: u32) {
  let n = BIN_SIDE * BIN_SIDE / 256u;
  let base = BIN_START + wid.x * BIN_SIDE * BIN_SIDE + l * n;
  var sum = 0u;
  for (var k = 0u; k < n; k++) { sum += atomicLoad(&jobs[base + k]); }
  bin_offsets[l] = sum;
  workgroupBarrier();
  for (var d = 1u; d < 256u; d *= 2u) {
    var v = 0u;
    if (l >= d) { v = bin_offsets[l - d]; }
    workgroupBarrier();
    bin_offsets[l] += v;
    workgroupBarrier();
  }
  if (l == 255u) {
    let args = LIVE_START + p.n + wid.x * 3u;
    let groups = bin_offsets[l];
    let y = max(1u, (groups + 65534u) / 65535u);
    atomicStore(&jobs[args], (groups + y - 1u) / y);
    atomicStore(&jobs[args + 1u], y);
    atomicStore(&jobs[args + 2u], 1u);
  }
  var idx = LIVE_START + wid.x * p.per_buf + bin_offsets[l] - sum;
  for (var k = 0u; k < n; k++) {
    idx += atomicExchange(&jobs[base + k], idx);
  }
}

@compute @workgroup_size(128)
fn order_live(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.n) { return; }
  var bin = 0u;
  if (SLOT_START != 0u) {
    bin = atomicLoad(&jobs[SLOT_START + i]);
  } else if (particles[i].alive != 0u) {
    bin = spatial_bin(i);
  }
  if (bin == 0u) { return; }
  let rank = atomicAdd(&jobs[bin], 1u);
  atomicStore(&jobs[rank], i + 1u);
}

fn live_slot(local_slot: u32, lane: u32) -> u32 {
  let idx = agent_offset + local_slot;
  if (lane == 0u) {
    var item = 0u;
    if (idx < p.n && (!ONE_GBUF || local_slot < p.per_buf)) {
      if (LIVE_START != 0u) {
        item = atomicLoad(&jobs[LIVE_START + idx]);
      } else if (particles[idx].alive != 0u) {
        item = idx + 1u;
      }
    }
    s_flag = item;
  }
  return workgroupUniformLoad(&s_flag);
}

@compute @workgroup_size(32)
fn demand(@builtin(num_workgroups) nw: vec3u, @builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) l: u32) {
  let local_slot = wid.y * nw.x + wid.x;
  var i = agent_offset + local_slot;
  if (COOP_ABS > 0.0) {
    let item = live_slot(local_slot, l);
    if (item == 0u) { return; }
    i = item - 1u;
  } else {
    if (i >= p.n || (ONE_GBUF && local_slot >= p.per_buf)) { return; }
    if (LIVE_START != 0u) {
      let item = atomicLoad(&jobs[LIVE_START + i]);
      if (item == 0u) { return; }
      i = item - 1u;
    } else if (particles[i].alive == 0u) { return; }
  }
  let pt = particles[i];
  let c = l;
  let g = grid_of(pt.pos);
  let gi = vec2i(round(g));
  let ci = cidx(gi.x, gi.y);
  let val = sample(g, c);
  var cm = 1.0;
  if (COOP_ABS > 0.0) {
    if (COOP_RHO) {
      if (c < SUN_CH) {
        let hc = field[p.res * p.res * F + ci];
        cm = 1.0 + COOP_ABS * (hc * hc) / (hc * hc + COOP_HALF * COOP_HALF);
      }
    } else {
    s_red[l] = vec4f(select(0.0, max(val, 0.0), c >= SUN_CH && c < F - p.signals), 0.0, 0.0, 0.0);
    workgroupBarrier();
    if (COOP_PAIR) {
      if (c < SUN_CH) {
        var ec = 0.0;
        for (var k = SUN_CH; k < F; k++) {
          if (k % SUN_CH == c) { ec += s_red[k].x; }
        }
        cm = 1.0 + COOP_ABS * (ec * ec) / (ec * ec + COOP_HALF * COOP_HALF);
      }
    } else {
      for (var s = 16u; s > 0u; s = s >> 1u) {
        if (l < s) { s_red[l] += s_red[l + s]; }
        workgroupBarrier();
      }
      if (c < SUN_CH) {
        let ec = s_red[0].x;
        cm = 1.0 + COOP_ABS * (ec * ec) / (ec * ec + COOP_HALF * COOP_HALF);
      }
    }
    workgroupBarrier();
    }
  }
  let av = unpack2x16float(gw(i, OFF_CHEM + 32u + c / 2u));
  let rate = p.rate_min + (1.0 - p.rate_min) * sigm(select(av.x, av.y, (c & 1u) == 1u));
  // --crowd-share 3 (mass-action): each cell's uptake is limited by the local field's own value,
  // not an arbitrary 25% per-cell cap or 50% shared quota; ration proportionally only if the
  // square's whole field value is oversubscribed in one tick.
  let qcap = select(0.25, 1.0, p.crowd_share == 3u);
  var take = min(rate * p.absorb_max * tempo(i) * val * cat_mult(g, c) * mm_mult(c, val) * cpl_abs(i) * cm * sun_tax(i, c), val * qcap);
  if (c >= F - p.signals) { take = 0.0; }
  if (p.absorb_ctl != 0.0) {
    var ag_d = act[i * ACT + 36u + c] * gate_scale(i);
    if (PASSIVE_ABS > 0.0) { ag_d = PASSIVE_ABS + (1.0 - PASSIVE_ABS) * ag_d; }
    if (POISON_LEAK > 0.0) {
      let ev_d = unpack2x16float(gw(i, OFF_CHEM + c / 2u));
      var evc_d = clamp(select(ev_d.x, ev_d.y, (c & 1u) == 1u), -1.0, 1.0);
      if (p.ev_norm == 1u || p.ev_norm == 2u) {
        s_red[l] = vec4f(evc_d, 0.0, 0.0, 0.0);
        workgroupBarrier();
        for (var s = 16u; s > 0u; s = s >> 1u) {
          if (l < s) { s_red[l] += s_red[l + s]; }
          workgroupBarrier();
        }
        evc_d -= s_red[0].x / f32(F);
        workgroupBarrier();
      } else if (p.ev_norm == 3u) {
        let dz_d = 0.20;
        if (abs(evc_d) <= dz_d) { evc_d = 0.0; } else { evc_d = sign(evc_d) * (abs(evc_d) - dz_d) / (1.0 - dz_d); }
      }
      if (evc_d < 0.0 && c >= SUN_CH && !(HEAT_IMMUNE && act[i * ACT + 4u + c] > 0.12)) {
        ag_d = max(ag_d, POISON_LEAK);
      }
    }
    take *= ag_d;
  }
  if (FIELD_COMPETE && take > 1e-6) {
    if (ABSORB_SMOOTH == 1u) {
      for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
          let wk = select(select(0.0625, 0.125, dx == 0 || dy == 0), 0.25, dx == 0 && dy == 0);
          let q = cidx(gi.x + dx, gi.y + dy);
          let hq = max(field[q * F + c], 0.0);
          if (hq > 1e-9) {
            let tk = min(take * wk, hq * qcap);
            atomicAdd(&delta[p.res * p.res * (F + 1u) + q * F + c], fx(tk / max(hq, 1.0)));
          }
        }
      }
    } else if (ABSORB_SMOOTH >= 2u) {
      for (var dy = -2; dy <= 2; dy++) {
        let wy = select(select(0.0625, 0.25, abs(dy) == 1), 0.375, dy == 0);
        for (var dx = -2; dx <= 2; dx++) {
          let wx = select(select(0.0625, 0.25, abs(dx) == 1), 0.375, dx == 0);
          let wk = wx * wy;
          let q = cidx(gi.x + dx, gi.y + dy);
          let hq = max(field[q * F + c], 0.0);
          if (hq > 1e-9) {
            let tk = min(take * wk, hq * qcap);
            atomicAdd(&delta[p.res * p.res * (F + 1u) + q * F + c], fx(tk / max(hq, 1.0)));
          }
        }
      }
    } else {
      take = min(take, field[ci * F + c] * qcap);
      // Summed in units of max(have, 1) so a rich square can't overflow the i32 fixed-point sum (it wrapped negative,
      // the share-out check passed, and every cell took a quarter of the square: energy from nothing). Identical when have <= 1.
      atomicAdd(&delta[p.res * p.res * (F + 1u) + ci * F + c], fx(take / max(field[ci * F + c], 1.0)));
    }
  }
  // Merging: would-be receivers bid for their square too (after the donor keys).
  // The bid chance is heritable: MERGE_P * sigm(4 w - 2), w = genome half OFF_TRAIT+3 .y (0 at
  // birth of the random founders, so 12% of MERGE_P), so selection decides whether engulfing pays.
  var mw = 0.0;
  if (MERGE && c == 0u) { mw = sigm(4.0 * unpack2x16float(gw(i, OFF_TRAIT + 3u)).y - 2.0); atomicAdd(&stats[18], u32(mw * 1000.0)); }
  if (MERGE && c == 0u && pt.age > 0u && (hgt_role(i) & 1u) == 1u && rnd(pcg(hgt_role(i) ^ 0x7f4a7c15u)) < MERGE_P * mw) {
    atomicMax(&jobs[HGT_DON + p.res * p.res + ci], ((pcg(hgt_role(i) ^ 0x2545f491u) >> 22u) << 22u) | (i + 1u));
  }
  // Gene swap: the would-be donors of this tick each bid for their square (highest hash wins).
  if ((HGT || MERGE) && c == 0u && pt.age > 0u && (hgt_role(i) & 1u) == 0u) {
    atomicMax(&jobs[HGT_DON + ci], ((pcg(hgt_role(i)) >> 22u) << 22u) | (i + 1u));
  }
  if (KIN_SHARE > 0.0 && c == 0u) {
    let sb = share_slot(i, ci);
    let r = share_rate(i);
    if (SHARE_EVO && !MERGE) { atomicAdd(&stats[18], u32(r / KIN_SHARE * 1000.0)); }
    atomicAdd(&delta[sb], fx(r * max(pt.energy, 0.0)));
    if (MINERAL) { atomicAdd(&delta[sb + 1u], fx(r * max(act[nslot(i)], 0.0))); }
    atomicAdd(&delta[sb + 2u], fx(select(1.0, r, SHARE_PIPE)));
  }
  // Predation: the energy held in each square, and how hard its cells bite (--bite-ahead: bites land on the square ahead).
  if (PREDATION && c == 0u) {
    atomicAdd(&delta[PRED_OFF + ci], fx(max(pt.energy, 0.0)));
    let bite = act[i * ACT + 68u] * BITE_MAX;
    let cb = bite_sq(pt, ci);
    if (bite > 1e-7) { atomicAdd(&delta[PRED_OFF + p.res * p.res + cb], fx(bite)); }
    if (KIN_PRED) {
      let cells = p.res * p.res;
      let u = kin_tag(i);
      let e0 = max(pt.energy, 0.0);
      if (bite > 1e-7) {
        atomicAdd(&delta[PRED_OFF + 2u * cells + cb], fx(bite * u.x));
        atomicAdd(&delta[PRED_OFF + 3u * cells + cb], fx(bite * u.y));
      }
      atomicAdd(&delta[PRED_OFF + 4u * cells + ci], fx(e0 * u.x));
      atomicAdd(&delta[PRED_OFF + 5u * cells + ci], fx(e0 * u.y));
    }
  }
}

// --- agents: absorb, move, think, write, live or die ----------------------------
// One 32-lane workgroup per particle: lane c senses, tastes and writes channel c,
// and computes hidden unit c and output c of the net.
var<workgroup> s_flag: u32;
var<workgroup> s_red: array<vec4f, 32>;
var<workgroup> s_x: array<f32, L1>;
var<workgroup> s_h: array<f32, H>;
var<workgroup> s_r: array<f32, H>;
var<workgroup> s_n2: u32;
var<workgroup> s_n3: u32;
var<workgroup> s_nut: f32;

// One deeper layer: lane c computes unit c from the layer below (s_h) and the layer's
// own previous state (gated). Leaves the layer's output in s_h.
// Ageing (--age-rate): every net weight of a cell has decayed by exp(-rate * age). Scaling all
// of a layer's weights (and bias) scales its sum, so this is one multiply per unit.
var<private> g_dk: f32 = 1.0;
// --fade-once 1: the ageing fade scales the net's outputs once instead of every layer (compounding g^3 left
// old brains near zero, so outputs were their biases: habits). Hidden layers run at full strength.
override FADE_ONCE: bool = false;
// --gate-budget B: limited intake capacity. If a cell's 32 absorb gates add up to more than B, all are scaled down
// so they sum to B: a cell can run only so many channels at full rate, so which ones to open depends on what is
// plentiful where it is. That gives reacting to place a payoff (a fixed diet is optimal without it). 0 = off.
override GATE_BUDGET: f32 = 0.0;
override GATE_AFTER: bool = false;
// --gate-softmax G: absorb gates compete through a softmax (with a 0-logit "shut" option), scaled by G and
// capped at 1 per channel (symmetric with the aim unit vector). 0 = off (independent sigmoids).
override GATE_SOFTMAX: f32 = 0.0;
// --rec-scale R: scales every layer's recurrence gate (0 = pure feedforward MLP, 1 = default/unchanged).
override REC_SCALE: f32 = 1.0;
// --mlp-start 1: random cells spawn as a 1-layer feedforward basic MLP (n2=0, n3=0, g1=g2=g3=0),
// and can add recurrence and deeper layers later by mutation (Fraser: "can add recurrence/layers/params, otherwise a basic MLP").
override MLP_START: bool = false;
// --sun-decay K: separate decay rate for sun channels (c < SUN_CH) so abandoned sun patches empty cleanly
// for sensory switching while cell-emitted channels (c >= SUN_CH) can use slower decay to build persistent domains. 0 = off.
override SUN_DECAY: f32 = 0.0;
// --waste-mode 2 (WASTE_NONSELF): sharp single-channel aim (like --aim-hard 1) restricted to channels the cell
// CANNOT eat (evc <= 0). Prevents self-recycling monoliths while keeping bold, concentrated single-channel domains
// for obligate multi-species symbiosis and membranes.
override WASTE_NONSELF: bool = false;
// --res-layers 1: deeper layers act as residual refinements (s_h[u] = clamp(s_h[u] + 0.5 * hv, -1, 1)),
// so mutating n2/n3 from 0 -> 1+ smoothly refines an evolved L0 policy instead of zeroing out untouched units.
override RES_LAYERS: bool = false;
// --aim-signed 1: sharp dual-channel signed write (deposit 0.5*amt into top aim channel, dig 0.5*amt from lowest
// aim channel, feeding signed wdep into --recoil) so cells actively carve dark moats/basins and seesaw in them.
override AIM_SIGNED: bool = false;
// --field-force-val 1: scale FIELD_FORCE by relative gradient * local value presence so empty noise channels don't jitter.
override FF_VAL: bool = false;
// --div-free 1: race-free compacted free list for division child slots (reclaims every dead slot immediately even at 99.9% cap).
override DIV_FREE: bool = false;
override FREE_OFF: u32 = 0u;
// --div-local R (>0): local Moran birth-death at cap. When free slots are exhausted, a dividing cell replaces the
// lowest-energy live neighbor in its 3x3 grid neighborhood whose energy < parent.energy * R (strictly energy-conserving).
override DIV_LOCAL: f32 = 0.0;
override LOCAL_OFF: u32 = 0u;
// --push-basin K (>0): pure Fraser absorption-driven proportional local-gradient (d=1) basin force.
// Decouples physical propulsion from brain sense span rr and preserves gradient magnitude |grad| so cells
// smoothly settle into 1-cell spines/rings/basins instead of bang-bang overshooting.
override PUSH_BASIN: f32 = 0.0;
// --sun-spread S (1..=min(SUN_CH,8)): world solar spectrum. Each sun source feeds S of the SUN_CH sun
// channels (evenly stepped from its base channel) with its light split 1/S each, so total supply is
// unchanged but different places expose different spectra (regional niches instead of one shared sun diet).
override SUN_SPREAD: u32 = 1u;
// --cost-coupling eps (0..0.01): metabolic maintenance cost of heritable field-coupling machinery:
// upkeep += eps * (max(cpl_abs-1,0) + max(cpl_push-1,0)). "Everything costs energy": caps free gain ratchet.
override COST_COUPLING: f32 = 0.0;
// --diff-multi 1: per-channel multi-scale isotropic lap9 diffusion split evenly across DIFF_SUBS + 1 passes
// (1 pass in field_cell after fresh delta + DIFF_SUBS post-delta field_diffuse substeps, each clamped to dsub <= 0.15
// for strict positivity and zero checkerboard overshoot).
override DIFF_MULTI: bool = false;
override DIFF_SUBS: u32 = 1u;
// --long-range K: the first K organic channels (SUN_CH..SUN_CH+K) get extra long-range diffusion passes
// (each pass adds LONG_D of 9-point Laplacian, <= 0.15 for stability) and optional slow decay LONG_K.
// Universal mass-conserving isotropic diffusion; morphology-agnostic; field-only.
override LONG_N: u32 = 0u;
override LONG_D: f32 = 0.15;
override LONG_K: f32 = 0.0;
// --field-quad K: bimolecular (second-order) dissipation on organic food channels: out -= K*v^2.
// Mass-action self-reaction (2X -> sink); universal nonlinear decay, morphology-agnostic, field-only, dissipative.
override QUAD_K: f32 = 0.0;
// --grad-gain G: multiplier on RNN field-gradient inputs (default 0.25; >0.25 also feeds speed in s_x[97]).
override GRAD_GAIN: f32 = 0.25;
// --poison-leak L (>0): minimum passive exposure to cell-emitted poison/heat channels (evc < 0, c >= SUN_CH) even
// when the NN closes its absorb gate, so organisms emitting heat genuinely burn/repel non-immune competitors and carve
// sharp dark moats while NN softmax gates still freely choose which food channels (evc > 0) and sun channels to eat.
override POISON_LEAK: f32 = 0.0;
// --sun-base B (>0): uniform ambient energy drizzle per tick on c < SUN_CH (logistic to sun_cap), giving a
// static-ish living carpet across the entire world with zero circular spotlights.
override SUN_BASE: f32 = 0.0;
// --push-prop K (>0): true distance-dependent proportional multi-channel gradient force:
// push_c = pv * rate * ag * (grad/|grad|) * tanh(|grad| * K), replacing saturated unit-vector PUSH_ABSORB.
override PUSH_PROP: f32 = 0.0;
// --push-signed 1: NN absorb gate outputs act as signed chemotaxis weights (2*ag - 1 in [-1,+1]) in PUSH_PROP,
// enabling exact 1-cell isocontour locking (rings/membranes) and self-propelled chemotactic swimming.
override PUSH_SIGNED: bool = false;
// --push-sharp S (>1): sharpens the zero-crossing of PUSH_SIGNED (tanh(S*(2*ag-1))) so cells snap onto
// razor-thin 1-cell-thick closed membranes and concentric rings instead of fuzzy clouds.
override PUSH_SHARP: f32 = 1.0;
// --push-lin K (>0): true linear local-gradient multi-channel force:
// push_c = tanh(pv) * rate * pfac * grad_local(phi_c, d=1) * K, summed linearly across channels before
// smooth total saturation acc *= tanh(|acc|)/|acc|. Eliminates the 20-square rr blind spot and per-channel
// tanh/val saturation so short-range repulsion balances long-range attraction at razor-thin 1-cell rings,
// pitch-black circular vacuoles, static ambient carpet, and blazing non-reciprocal swimming fishes.
override PUSH_LIN: f32 = 0.0;
override PUSH_FREE: f32 = 0.0;
// --acc-cap C: the soft push cap tanh(|a|/C)*C (default 1). C > 1 lets steep gradients overshoot a groove in one
// explicit step (MD's "spurious oscillation") while weak forces, which build the bodies, stay as they were.
override ACC_CAP: f32 = 1.0;
override WRAP_POS: bool = false;
// --nn-motor M (>0): direct 2D steering/propulsion output (fx, fy) = tanh(out_motor) from the RNN brain,
// with own velocity (vx, vy) fed into s_x[97, 99] so cells can steer, turn, orbit, chase, flee, and lock onto
// membranes directly via their recurrent neural network instead of only static OFF_CHEM push/pull.
override NN_MOTOR: f32 = 0.0;
override NN_MOTOR_BODY: bool = false;
override SIGNED_SIG: bool = false;
override SIG_WAVE: f32 = 0.0;
// --chem-push K (default 1.0): scales chemistry push/pull (0.0 = pure RNN motor control, no static OFF_CHEM push).
override CHEM_PUSH: f32 = 1.0;
// --aim-l2 1: sparse squared-L2 unit vector aim (aim_c = o_c^2 / sum o_k^2) instead of softmax, allowing crisp
// multi-channel morphogen/signal emission while conserving total energy.
override AIM_L2: bool = false;
// --heat-immune 1: POISON_LEAK skips the channel a cell is actively emitting (aim > 0.5), so heat-emitting
// organisms kill lower-energy competitors beneath them without self-poisoning and dispersing.
override HEAT_IMMUNE: bool = false;
// --coop-abs K (>0), --coop-half H: Hill-2 cooperative ambient harvesting. Local cell-emitted field concentration
// E_cell = sum_{c>=SUN_CH} max(field[c],0) amplifies ambient uptake (c < SUN_CH) by 1 + K * E_cell^2/(E_cell^2+H^2),
// creating Turing/Gray-Scott activator-inhibitor morphogenesis (mold foam, vacuoles, dense organisms) in a uniform field.
override COOP_ABS: f32 = 0.0;
override COOP_HALF: f32 = 0.06;
// --coop-pair 1: each ambient channel c < SUN_CH is amplified ONLY by its paired guild of cell-emitted channels
// (k >= SUN_CH, k % SUN_CH == c), preventing monoculture sweeps and locking 4-6 distinct multi-colored species guilds.
override COOP_PAIR: bool = false;
// --coop-rho 1: Hill quorum uptake driven by local head count rho per square (from the field head-count plane)
// instead of organic field E: ambient uptake x (1 + K * rho^2/(rho^2 + H^2)).
override COOP_RHO: bool = false;
// --mm-abs H (>0): saturating substrate uptake (Monod/Michaelis-Menten): effective uptake is
// scaled by S/(S+H) with S = local channel value. Universal enzyme/transporter kinetics; 0 = off.
override MM_ABS: f32 = 0.0;
// --mm-org 1: apply Monod saturation only to organic food channels (c >= SUN_CH), leaving sunlight uptake linear.
override MM_ORG: bool = false;
// --jam K (>0): density-dependent mobility (crowding friction): a cell's force gain is divided
// by 1 + rho/K with rho = local head count per square (the field's head-count plane). Universal
// crowding/jamming law; K is the crowding scale in cells/px; 0 = off.
override JAM: f32 = 0.0;
// --phase-sep M / --phase-ch N / --phase-hi D / --phase-kappa K: conservative Cahn-Hilliard phase
// separation on the first N organic channels: v += M * lap( mu ), mu = v(1-v/D)(1-2v/D) - K* lap(v)
// in flux form (mass-exact on the torus). Double-well free energy with minima at 0 and D.
override PHASE_SEP: f32 = 0.0;
override PHASE_CH: u32 = 0u;
override PHASE_HI: f32 = 0.2;
override PHASE_KAPPA: f32 = 0.5;
// --phase-blk B: coarse-grid Cahn-Hilliard block size (1 = fine per-pixel kernel; >1 runs CH on BxB block means).
override PHASE_BLK: u32 = 1u;
// --abs-bias-zero 1: initialize OFF_ABS gate biases centered at 0.0 (instead of +1.5), so under PUSH_SIGNED
// random cells immediately cross zero across field values and lock onto 1-cell-thick closed isocontours & rings.
override ABS_BIAS_ZERO: bool = false;
// --sense-inv K (>0): feed rotationally invariant field derivatives (|rgd| and dot(rgd, v_hat))
// scaled by field_scale * K instead of tiny world-axis (rgd.x, rgd.y) gradients.
override SENSE_INV: f32 = 0.0;
// --input-noise N (default 1.0): scale of s_x[97] white noise (0.0 feeds own speed cleanly).
override INPUT_NOISE: f32 = 1.0;
// --sense-self S (>0): under --sense-inv, feed own chemistry tanh(S * evc) on the magnitude slot
override SENSE_SELF: f32 = 0.0;
// --mut-drake N (>0): Drake's Law genome-scaled mutation for brain weights:
// scales brain-weight mrate by min(1, N / active_brain_params) to prevent Eigen error catastrophe.
override MUT_DRAKE: f32 = 0.0;
// --gate-cost K (>0): metabolic maintenance upkeep per open absorb gate (K * sum_c ag_c per tick),
// conserved into the field under --conserve 1. Eliminates the static all-open-gates free lunch.
override GATE_COST: f32 = 0.0;
fn gate_scale(i: u32) -> f32 {
  if (GATE_BUDGET <= 0.0) { return 1.0; }
  var s = 0.0;
  for (var k = 0u; k < F; k++) { s += act[i * ACT + 36u + k]; }
  return min(1.0, GATE_BUDGET / max(s, 1e-6));
}
fn g_hid() -> f32 { return select(g_dk, 1.0, FADE_ONCE); }

fn random_input_pair(acc: f32, key: u32, row: u32, k: u32) -> f32 {
  let wv = unpack2x16float(random_input_word(key, row + k));
  return fma(wv.x, s_x[2u * k], fma(wv.y, s_x[2u * k + 1u], acc));
}

fn input_pair(i: u32, row: u32, k: u32) -> f32 {
  let wv = unpack2x16float(stored_word(i, row + k));
  return wv.x * s_x[2u * k] + wv.y * s_x[2u * k + 1u];
}

fn output_pair(i: u32, base: u32, rows: u32, row: u32, k: u32) -> f32 {
  let wv = unpack2x16float(stored_word(i, weight_word(base, rows, H / 2u, row, k)));
  return wv.x * s_h[2u * k] + wv.y * s_h[2u * k + 1u];
}

fn deep_weight_pair(i: u32, base: u32, row: u32, k: u32, feed: u32, recurrent: u32) -> f32 {
  let a = unpack2x16float(stored_word(i, weight_word(base, H, H, row, feed)));
  let b = unpack2x16float(stored_word(i, weight_word(base, H, H, row, recurrent)));
  return a.x * s_h[2u * k] + a.y * s_h[2u * k + 1u] + b.x * s_r[2u * k] + b.y * s_r[2u * k + 1u];
}

fn deep_pair(i: u32, base: u32, row: u32, k: u32) -> f32 {
  return deep_weight_pair(i, base, row, k, k, H / 2u + k);
}

var<private> feed_pairs: u32 = H / 2u;
var<private> recurrent_pairs: u32 = H / 2u;
var<private> row_pairs: u32 = H / 2u;

fn active_pairs(units: u32, trim: bool) -> u32 {
  return select(H / 2u, ((units + 7u) / 8u) * 4u, trim);
}

fn deep_four(prev: f32, i: u32, base: u32, row: u32, k: u32) -> f32 {
  let feed = select(0u, k, k < feed_pairs || prev == 0.0);
  let recurrent = select(0u, H / 2u + k, k < recurrent_pairs || prev == 0.0);
  var s = prev;
  s += deep_weight_pair(i, base, row, k + 0u, feed + 0u, recurrent + 0u);
  s += deep_weight_pair(i, base, row, k + 1u, feed + 1u, recurrent + 1u);
  s += deep_weight_pair(i, base, row, k + 2u, feed + 2u, recurrent + 2u);
  s += deep_weight_pair(i, base, row, k + 3u, feed + 3u, recurrent + 3u);
  return s;
}

fn deep_layer(i: u32, c: u32, off: u32, n: u32, gate: f32, hbase: u32) {
  for (var t = 0u; t < HU; t++) { let u = c + 32u * t; s_r[u] = hidden[hbase + u] * gate; }
  workgroupBarrier();
  var hv: array<f32, HU>;
  if (COOP) {
    for (var t = 0u; t < HU; t++) { hv[t] = 0.0; }
    for (var u = 0u; u < n; u++) {
      let row = off + u * L2RW;
      var s = 0.0;
      for (var k = c; k < H; k += 32u) {
        let a = unpack2x16float(gw(i, row + k));
        if (k < H / 2u) { s += a.x * s_h[2u * k] + a.y * s_h[2u * k + 1u]; }
        else { let kk = k - H / 2u; s += a.x * s_r[2u * kk] + a.y * s_r[2u * kk + 1u]; }
      }
      s = lane_sum(s) + unpack2x16float(gw(i, row + H)).x;
      if (c == u % 32u) { hv[u / 32u] = tanh(s * g_hid()); }
    }
    for (var t = 0u; t < HU; t++) { hidden[hbase + c + 32u * t] = hv[t]; }
    workgroupBarrier();
    for (var t = 0u; t < HU; t++) {
      let u = c + 32u * t;
      if (RES_LAYERS) { s_h[u] = clamp(s_h[u] + 0.5 * hv[t], -1.0, 1.0); } else { s_h[u] = hv[t]; }
    }
    workgroupBarrier();
    return;
  }
  for (var t = 0u; t < HU; t++) {
    let u = c + 32u * t;
    hv[t] = 0.0;
    if (u < n) {
      var s = unpack2x16float(stored_word(i, matrix_word(off, H, H, u, H))).x;
      if (TILE_WEIGHTS) {
        s = deep_four(s, i, off, u, 0u);
        if (row_pairs > 4u || s == 0.0) { s = deep_four(s, i, off, u, 4u); }
        if (row_pairs > 8u || s == 0.0) { s = deep_four(s, i, off, u, 8u); }
        if (row_pairs > 12u || s == 0.0) { s = deep_four(s, i, off, u, 12u); }
      } else {
        var k = 0u;
        for (; k < row_pairs || (k < H / 2u && s == 0.0); k += 4u) {
          s += deep_pair(i, off, u, k + 0u);
          s += deep_pair(i, off, u, k + 1u);
          s += deep_pair(i, off, u, k + 2u);
          s += deep_pair(i, off, u, k + 3u);
        }
      }
      hv[t] = tanh(s * g_hid());
    }
    hidden[hbase + u] = hv[t];
  }
  workgroupBarrier();
  for (var t = 0u; t < HU; t++) {
    let u = c + 32u * t;
    if (RES_LAYERS) { s_h[u] = clamp(s_h[u] + 0.5 * hv[t], -1.0, 1.0); } else { s_h[u] = hv[t]; }
  }
  workgroupBarrier();
}
var<workgroup> s_tint_exp: array<vec4f, 32>;
var<workgroup> s_o: array<f32, 36>;

fn logit_max4(previous: f32, k: u32) -> f32 {
  let m = max(max(previous, s_o[k]), s_o[k + 1u]);
  return max(max(m, s_o[k + 2u]), s_o[k + 3u]);
}

fn exp_sum4(previous: f32, k: u32) -> f32 {
  let z = previous + s_tint_exp[k].w + s_tint_exp[k + 1u].w;
  return z + s_tint_exp[k + 2u].w + s_tint_exp[k + 3u].w;
}

fn tint_sum(previous: vec4f, k: u32, z: f32) -> vec4f {
  let e = s_tint_exp[k];
  return previous + (e.w / z) * vec4f(e.xyz, 1.0);
}

fn out_unit(i: u32, q: u32) -> f32 { return out_row(i, OFF_W2, NOUT, q); }

// --coop: one output row, read by all lanes together; every lane gets the result. Call in uniform control flow.
fn coop_row(i: u32, l: u32, row: u32) -> f32 {
  var s = 0.0;
  for (var k = l; k < H / 2u; k += 32u) {
    let wv = unpack2x16float(gw(i, row + k));
    s += wv.x * s_h[2u * k] + wv.y * s_h[2u * k + 1u];
  }
  return (lane_sum(s) + unpack2x16float(gw(i, row + H / 2u)).x) * g_dk;
}

fn output_four(prev: f32, i: u32, base: u32, rows: u32, row: u32, k: u32) -> f32 {
  var s = prev;
  s += output_pair(i, base, rows, row, k + 0u);
  s += output_pair(i, base, rows, row, k + 1u);
  s += output_pair(i, base, rows, row, k + 2u);
  s += output_pair(i, base, rows, row, k + 3u);
  return s;
}

fn out_row(i: u32, base: u32, rows: u32, row: u32) -> f32 {
  var s = 0.0;
  if (TILE_WEIGHTS) {
    s = output_four(s, i, base, rows, row, 0u);
    if (row_pairs > 4u || s == 0.0) { s = output_four(s, i, base, rows, row, 4u); }
    if (row_pairs > 8u || s == 0.0) { s = output_four(s, i, base, rows, row, 8u); }
    if (row_pairs > 12u || s == 0.0) { s = output_four(s, i, base, rows, row, 12u); }
  } else {
    var k = 0u;
    for (; k < row_pairs || (k < H / 2u && s == 0.0); k += 4u) {
      s += output_pair(i, base, rows, row, k + 0u);
      s += output_pair(i, base, rows, row, k + 1u);
      s += output_pair(i, base, rows, row, k + 2u);
      s += output_pair(i, base, rows, row, k + 3u);
    }
  }
  return (s + unpack2x16float(stored_word(i, matrix_word(base, rows, H / 2u, row, H / 2u))).x) * g_dk;
}

@compute @workgroup_size(32)
fn agents(@builtin(num_workgroups) nw: vec3u, @builtin(workgroup_id) wid: vec3u, @builtin({{AGENT_LANE}}) l: u32) {
  let colour_mode = select(p.colour_mode, 0u, FRASER_MODES);
  let max_layers = select(p.max_layers, 3u, FRASER_MODES);
  let push_mode = select(p.push_mode, 0u, FRASER_MODES);
  let crowd_share = select(p.crowd_share, select(2u, 3u, p.crowd_share == 3u), FRASER_MODES);
  // --crowd-share 3: mass-action uptake (per-cell cap = full local field, per-pixel quota = full field).
  let qcap = select(0.25, 1.0, crowd_share == 3u);
  let qfrac = select(0.5, 1.0, crowd_share == 3u);
  let waste_mode = select(p.waste_mode, 0u, FRASER_MODES);
  let item = live_slot(wid.y * nw.x + wid.x, l);
  if (item == 0u) { return; }
  let i = item - 1u;
  var pt = particles[i];
  let c = l;

  let g = grid_of(pt.pos);
  // This lane's field deposits/removals all go to one address (own square, channel c): sum them
  // here and add once at the end (integer sums, so the result is the same as separate atomics).
  var dacc = 0i;
  var wacc = 0i;   // --write-trail: this lane's writes, deposited behind the cell instead of on its square
  let tr0 = unpack2x16float(gw(i, OFF_TRAIT));
  let tr1 = unpack2x16float(gw(i, OFF_TRAIT + 1u));
  let range = 0.5 + sigm(tr0.x) * p.range_max;
  let h_act = u32(clamp(tr0.y, 1.0, f32(H)));
  // Brain v2: deeper layers, only with --brain-layers > 1. Their unit counts and every
  // layer's recurrence gate are inherited and mutate.
  let t2a = unpack2x16float(gw(i, OFF_T2));
  let t2b = unpack2x16float(gw(i, OFF_T2 + 1u));
  let t2c = unpack2x16float(gw(i, OFF_T2 + 2u));
  var m2 = 0u;
  var m3 = 0u;
  if (max_layers >= 2u) { m2 = u32(clamp(t2a.x, 0.0, f32(H))); }
  if (max_layers >= 3u && m2 > 0u) { m3 = u32(clamp(t2b.x, 0.0, f32(H))); }
  // the layers contain barriers: make the counts provably uniform across the workgroup
  if (l == 0u) { s_n2 = m2; s_n3 = m3; }
  let n2 = workgroupUniformLoad(&s_n2);
  let n3 = workgroupUniformLoad(&s_n3);
  // recurrence gates; a zero genome gives 1, i.e. the v1 brain
  var g1 = 1.0;
  if (max_layers >= 2u) { g1 = clamp(1.0 + t2a.y, 0.0, 1.0); }
  var g2 = clamp(1.0 + t2b.y, 0.0, 1.0);
  var g3 = clamp(1.0 + t2c.x, 0.0, 1.0);
  if (REC_SCALE != 1.0) { g1 *= REC_SCALE; g2 *= REC_SCALE; g3 *= REC_SCALE; }
  var arm = 8u;
  if (TEST_DECISIONS || TEST_FEEDBACK) {
    if (l == 0u) {
      let founder = atomicLoad(&jobs[ASSAY_BASE + i]);
      assay_arm = (pcg(founder ^ 4139183u) ^ ASSAY_ROTATION) & 7u;
    }
    arm = workgroupUniformLoad(&assay_arm);
  }
  if (TEST_DECISIONS && arm == 1u && pt.age >= 4u) {
    g1 = 0.0;
    g2 = 0.0;
    g3 = 0.0;
  }
  let units = h_act + n2 + n3;
  // Evolved ageing: rate = age_rate * sigm(logit) per tick; the net fades as exp(-rate * age).
  if (p.age_rate > 0.0) { g_dk = exp(-p.age_rate * sigm(t2c.y) * f32(pt.age) * select(1.0, tempo(i), TEMPO > 0.0)); }   // --tempo: fast lives age fast

  // Sense channel c: value here, gradient at the evolved range (one per channel with --sense-ch).
  // Sense channel c: value here, gradient at the evolved range.
  let val = sample(g, c);
  var gx = sample(g + vec2f(range, 0.0), c) - sample(g - vec2f(range, 0.0), c);
  var gy = sample(g + vec2f(0.0, range), c) - sample(g - vec2f(0.0, range), c);
  // Relative gradient, with per-tick sensing noise (so one cell alone reads it badly).
  let nk = i * 7919u + c * 104729u + p.tick * 2654435u + p.seed;
  let nzs = vec2f(rnd(nk) + rnd(nk + 1u) - 1.0, rnd(nk + 2u) + rnd(nk + 3u) - 1.0);
  var rgd = grad_iso(g, c, range) / (select(val, abs(val), (SIGNED_SIG || SIG_WAVE > 0.0) && c >= F - p.signals) + p.floor) + nzs * p.sense_noise * 2.45;
  var rr = range;
  // --sense-ch: each channel at its own evolved range. (Overwrites the shared-range values, so
  // runs without it compile to exactly the old arithmetic.)
  if (SENSE_CH) {
    let sw = unpack2x16float(gw(i, OFF_SENSE + c / 2u));
    rr = 0.5 + sigm(select(sw.x, sw.y, (c & 1u) == 1u)) * p.range_max;
    gx = sample(g + vec2f(rr, 0.0), c) - sample(g - vec2f(rr, 0.0), c);
    gy = sample(g + vec2f(0.0, rr), c) - sample(g - vec2f(0.0, rr), c);
    rgd = grad_iso(g, c, rr) / (select(val, abs(val), (SIGNED_SIG || SIG_WAVE > 0.0) && c >= F - p.signals) + p.floor) + nzs * p.sense_noise * 2.45;
  }

  // Particles in the same grid cell split what is there.
  let gi = vec2i(round(g));
  let ci = cidx(gi.x, gi.y);
  var crowd = 1.0;
  if (crowd_share == 1u) { crowd = max(field[p.res * p.res * F + ci], 1.0); }
  if (l == 0u) { atomicAdd(&delta[p.res * p.res * F + ci], 1); }

  // Chemistry for channel c: heritable rate, energy value and push/pull.
  let ev = unpack2x16float(gw(i, OFF_CHEM + c / 2u));
  let pv = unpack2x16float(gw(i, OFF_CHEM + 16u + c / 2u));
  let av = unpack2x16float(gw(i, OFF_CHEM + 32u + c / 2u));
  let odd = (c & 1u) == 1u;
  let rate = p.rate_min + (1.0 - p.rate_min) * sigm(select(av.x, av.y, odd));
  // Trade-off: energy values are made zero-mean and unit-length across channels, so
  // eating one channel well means being poisoned a little by the others.
  var evc = clamp(select(ev.x, ev.y, odd), -1.0, 1.0);
  if (p.ev_norm == 1u) {
    s_red[l] = vec4f(evc, evc * evc, 0.0, 0.0);
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
      if (l < s) { s_red[l] += s_red[l + s]; }
      workgroupBarrier();
    }
    let mean = s_red[0].x / f32(F);
    let nrm = sqrt(max(s_red[0].y - f32(F) * mean * mean, 1e-6));
    evc = (evc - mean) / nrm;
    workgroupBarrier();
  } else if (p.ev_norm == 2u) {
    // Zero-mean, unit-peak (max|evc| = 1.0): keeps strict food/poison trade-off while giving ~100%
    // thermodynamic efficiency on top foods (4x higher symbiotic cell-to-cell energy return than ev_norm 1).
    s_red[l] = vec4f(evc, 0.0, 0.0, 0.0);
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
      if (l < s) { s_red[l] += s_red[l + s]; }
      workgroupBarrier();
    }
    let centered = evc - s_red[0].x / f32(F);
    workgroupBarrier();
    s_red[l] = vec4f(abs(centered), 0.0, 0.0, 0.0);
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
      if (l < s) { s_red[l].x = max(s_red[l].x, s_red[l + s].x); }
      workgroupBarrier();
    }
    evc = centered / max(s_red[0].x, 1e-6);
    workgroupBarrier();
  } else if (p.ev_norm == 3u) {
    // Balanced-sign + L2 specialist budget + neutral morphogen deadzone (|raw| <= 0.20 -> 0.0):
    // Excludes signal channels, lets cells hold exact evc = 0.0 neutral cohesion/signaling channels
    // without self-poisoning, requires nsum >= max(psum, 4.0) real poison channels for full food yield,
    // enforces 1/sqrt(psum2) generalist trade-off, and NEVER shrinks negative poison channels (evc <= 1.0).
    let food_ch = c < F - p.signals;
    let dz = 0.20;
    if (food_ch) {
      if (abs(evc) <= dz) {
        evc = 0.0;
      } else {
        evc = sign(evc) * (abs(evc) - dz) / (1.0 - dz);
      }
    }
    let p_raw = select(0.0, max(evc, 0.0), food_ch);
    let n_raw = select(0.0, max(-evc, 0.0), food_ch);
    s_red[l] = vec4f(p_raw, p_raw * p_raw, n_raw, 0.0);
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
      if (l < s) { s_red[l] += s_red[l + s]; }
      workgroupBarrier();
    }
    let psum = s_red[0].x;
    let psum2 = s_red[0].y;
    let nsum = s_red[0].z;
    if (food_ch && evc > 0.0) {
      evc *= min(1.0, nsum / max(psum, 4.0)) / max(1.0, sqrt(psum2));
    }
    workgroupBarrier();
  }
  if (DIET_K > 0u) {
    let food_c = c < F - p.signals;
    s_red[l] = vec4f(select(-1e9, evc, food_c), 0.0, 0.0, 0.0);
    workgroupBarrier();
    var above = 0u;
    for (var k = 0u; k < F; k++) {
      let o = s_red[k].x;
      if (o > evc || (o == evc && k < c)) { above += 1u; }
    }
    workgroupBarrier();
    if (food_c && above >= DIET_K && evc > 0.0) { evc = 0.0; }
  }
  var focus_mult = 1.0;
  if (FOCUS > 0.0) {
    let ep = select(max(evc, 0.0), 0.0, c >= F - p.signals);
    s_red[l] = vec4f(ep * ep, ep * ep * ep * ep, 0.0, 0.0);
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
      if (l < s) { s_red[l] += s_red[l + s]; }
      workgroupBarrier();
    }
    let pr = s_red[0].x * s_red[0].x / max(s_red[0].y, 1e-12);
    var kf = FOCUS;
    if (FOCUS_RAMP > 0.0) { kf *= min(f32(p.tick) / FOCUS_RAMP, 1.0); }
    focus_mult = pow(max(pr, 1.0) / FOCUS_REF, -kf);
    // A bonus above 1 would make energy from recycled food (waste, corpses): only sunlight-fed
    // channels may be digested better than normal, and only when --focus-ref > 1.
    if (c >= SUN_CH) { focus_mult = min(focus_mult, 1.0); }
    workgroupBarrier();
  }
  // Poisons can be potent (harm > the energy it took to write them); food cannot.
  if (SEASON_FLIP && (c == 1u || c == 3u)) { evc *= p.season; }
  if (evc < 0.0) { evc *= p.poison_gain; }
  // Signal channels (the last p.signals): sensed and pushed by, never eaten.
  let sig = c >= F - p.signals;
  var cm = 1.0;
  if (COOP_ABS > 0.0) {
    if (COOP_RHO) {
      if (c < SUN_CH) {
        let hc = field[p.res * p.res * F + ci];
        cm = 1.0 + COOP_ABS * (hc * hc) / (hc * hc + COOP_HALF * COOP_HALF);
      }
    } else {
    workgroupBarrier();
    s_red[l] = vec4f(select(0.0, max(val, 0.0), c >= SUN_CH && !sig), 0.0, 0.0, 0.0);
    workgroupBarrier();
    if (COOP_PAIR) {
      if (c < SUN_CH) {
        var ec = 0.0;
        for (var k = SUN_CH; k < F; k++) {
          if (k % SUN_CH == c) { ec += s_red[k].x; }
        }
        cm = 1.0 + COOP_ABS * (ec * ec) / (ec * ec + COOP_HALF * COOP_HALF);
      }
    } else {
      for (var s = 16u; s > 0u; s = s >> 1u) {
        if (l < s) { s_red[l] += s_red[l + s]; }
        workgroupBarrier();
      }
      if (c < SUN_CH) {
        let ec = s_red[0].x;
        cm = 1.0 + COOP_ABS * (ec * ec) / (ec * ec + COOP_HALF * COOP_HALF);
      }
    }
    workgroupBarrier();
    }
  }
  var take = min(rate * p.absorb_max * tempo(i) * val * cat_mult(g, c) * mm_mult(c, val) * cpl_abs(i) * cm * sun_tax(i, c), val * qcap / crowd);
  if (sig) { take = 0.0; }
  if (SEASON_FLIP && c == F - 1u) { take = 0.0; }   // the season cue is seen, never eaten
  // Absorb gate: the net's last decision on how much of channel c to take in (0..1).
  // Push comes from absorbing, so it is gated too: the net steers by what it eats.
  let take0 = take;   // before the gate (for --steer-probe)
  var ag = 1.0;
  var ag_push = 1.0;
  if (p.absorb_ctl != 0.0) {
    let raw_ag = act[i * ACT + 36u + c];
    ag_push = select(raw_ag * gate_scale(i), raw_ag, PUSH_SIGNED);
    ag = raw_ag * gate_scale(i);
    if (PASSIVE_ABS > 0.0) { ag = PASSIVE_ABS + (1.0 - PASSIVE_ABS) * ag; }
    if (!PUSH_SIGNED && PASSIVE_ABS > 0.0) { ag_push = ag; }
    if (POISON_LEAK > 0.0 && evc < 0.0 && c >= SUN_CH && !(HEAT_IMMUNE && act[i * ACT + 4u + c] > 0.12)) { ag = max(ag, POISON_LEAK); }
    take *= ag;
  }
  // Field-only competition (--crowd-share 2): no head count. The `demand` pass has already
  // added up what every cell here wants from this channel this tick, so each gets its share of
  // at most half of what the grid cell holds: cells compete only through the field.
  // --absorb-r R: a cell takes from a disc of radius R squares around it (rate on the disc's mean value),
  // shared with the cells on its own square, and the take is removed from each square in proportion to what it
  // holds, so a cell carves a hole R squares wide instead of a one-square dent.
  var ksum = 0.0;
  if (ABSORB_R > 0 && take > 1e-6) {
    var npts = 0.0;
    for (var dy = -ABSORB_R; dy <= ABSORB_R; dy++) {
      for (var dx = -ABSORB_R; dx <= ABSORB_R; dx++) {
        if (dx * dx + dy * dy > ABSORB_R * ABSORB_R + ABSORB_R) { continue; }
        ksum += max(field[cidx(gi.x + dx, gi.y + dy) * F + c], 0.0);
        npts += 1.0;
      }
    }
    // Cap by the head count over the whole disc: neighbours' discs overlap, and capping by the own square's count
    // let them take more than the squares held (negative field: energy from nothing under --conserve).
    var hsum = 0.0;
    for (var dy = -ABSORB_R; dy <= ABSORB_R; dy++) {
      for (var dx = -ABSORB_R; dx <= ABSORB_R; dx++) {
        if (dx * dx + dy * dy > ABSORB_R * ABSORB_R + ABSORB_R) { continue; }
        hsum += field[p.res * p.res * F + cidx(gi.x + dx, gi.y + dy)];
      }
    }
    let kmean = ksum / npts;
    take = min(take / max(val, 1e-9) * kmean, ksum * 0.25 / max(hsum, 1.0));
    // --gate-after 1: the gate scales what the cap allows, instead of the request (when the crowding cap binds, a
    // gated request was capped anyway, so the gate changed nothing and could not be selected).
    if (GATE_AFTER) { take = min(take0 / max(val, 1e-9) * kmean, ksum * 0.25 / max(hsum, 1.0)) * ag; }
  }
  var smooth_done = false;
  if (FIELD_COMPETE && take > 1e-6 && ABSORB_R == 0) {
    if (ABSORB_SMOOTH == 1u) {
      var total_act = 0.0;
      for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
          let wk = select(select(0.0625, 0.125, dx == 0 || dy == 0), 0.25, dx == 0 && dy == 0);
          let q = cidx(gi.x + dx, gi.y + dy);
          let hq = max(field[q * F + c], 0.0);
          if (hq > 1e-9) {
            let tk = min(take * wk, hq * qcap);
            let dem = f32(atomicLoad(&delta[p.res * p.res * (F + 1u) + q * F + c])) * INV_FIX * max(hq, 1.0);
            let act_k = tk * min(1.0, hq * qfrac / max(dem, 1e-9));
            if (act_k > 1e-7) {
              safe_delta_add(q * F + c, fx(-act_k));
              total_act += act_k;
            }
          }
        }
      }
      take = total_act;
      smooth_done = true;
    } else if (ABSORB_SMOOTH >= 2u) {
      var total_act = 0.0;
      for (var dy = -2; dy <= 2; dy++) {
        let wy = select(select(0.0625, 0.25, abs(dy) == 1), 0.375, dy == 0);
        for (var dx = -2; dx <= 2; dx++) {
          let wx = select(select(0.0625, 0.25, abs(dx) == 1), 0.375, dx == 0);
          let wk = wx * wy;
          let q = cidx(gi.x + dx, gi.y + dy);
          let hq = max(field[q * F + c], 0.0);
          if (hq > 1e-9) {
            let tk = min(take * wk, hq * qcap);
            let dem = f32(atomicLoad(&delta[p.res * p.res * (F + 1u) + q * F + c])) * INV_FIX * max(hq, 1.0);
            let act_k = tk * min(1.0, hq * qfrac / max(dem, 1e-9));
            if (act_k > 1e-7) {
              safe_delta_add(q * F + c, fx(-act_k));
              total_act += act_k;
            }
          }
        }
      }
      take = total_act;
      smooth_done = true;
    } else {
      let have = field[ci * F + c];
      take = min(take, have * qcap);
      let dem = f32(atomicLoad(&delta[p.res * p.res * (F + 1u) + ci * F + c])) * INV_FIX * max(have, 1.0);
      take *= min(1.0, have * qfrac / max(dem, 1e-9));
    }
  }
  var de = 0.0;
  if (take > 1e-6) {
    if (smooth_done) {
      // Strictly conserved across the 3x3 neighborhood above (<= 0.5 * field[q] per pixel).
    } else if (ABSORB_R > 0 && ksum > 1e-9) {
      for (var dy = -ABSORB_R; dy <= ABSORB_R; dy++) {
        for (var dx = -ABSORB_R; dx <= ABSORB_R; dx++) {
          if (dx * dx + dy * dy > ABSORB_R * ABSORB_R + ABSORB_R) { continue; }
          let q = cidx(gi.x + dx, gi.y + dy);
          let fv = max(field[q * F + c], 0.0);
          if (fv > 0.0) { atomicAdd(&delta[q * F + c], fx(-take * fv / ksum)); }
        }
      }
    } else if (WRITE_BILINEAR) {
      // Subtract from ci (the exact square FIELD_COMPETE reserved take from) so bilinear smearing never creates free energy on empty neighbors.
      safe_delta_add(ci * F + c, fx(-take));
    } else {
      dacc += fx(-take);
    }
    de = evc * take * p.absorb_eff;
    if (de > 0.0) { de *= focus_mult; }
    if (MINERAL && c == MIN_CH) { de = 0.0; }
    // --satiety H: a full cell gets less from food (poison still hurts in full); the food it takes
    // is used up either way, so eating while full wastes what hungry neighbours could have had.
    if (SATIETY > 0.0 && de > 0.0) {
      let fr = max(pt.energy, 0.0) / (SATIETY * p.div_min);
      de /= 1.0 + fr * fr;
    }
  }
  var nut_in = 0.0;
  if (MINERAL) {
    workgroupBarrier();
    if (c == MIN_CH) { s_nut = select(0.0, take, take > 1e-6); }
    workgroupBarrier();
    nut_in = s_nut;
    workgroupBarrier();
  }
  var nut_sh = 0.0;
  var e_sh = 0.0;
  if (KIN_SHARE > 0.0) {
    let sb = share_slot(i, ci);
    let r = share_rate(i);
    // pool scheme: split evenly by head count; pipe scheme: by openness, scaled by own openness
    let wsum = f32(atomicLoad(&delta[sb + 2u])) * INV_FIX;
    let cnt = select(max(wsum, 1.0), max(wsum, 1e-6) / r, SHARE_PIPE && r > 1e-6);
    e_sh = f32(atomicLoad(&delta[sb])) * INV_FIX / cnt - r * max(pt.energy, 0.0);
    if (MINERAL) { nut_sh = f32(atomicLoad(&delta[sb + 1u])) * INV_FIX / cnt - r * max(act[nslot(i)], 0.0); }
  }
  // push_mode 1: the push scales with what is there to absorb (absolute gradient), so
  // rich field moves a cell hard and an empty one barely at all.
  var pg = rgd;
  if (push_mode != 0u) { pg = vec2f(gx, gy) / (2.0 * rr) / p.floor + nzs * p.sense_noise * 2.45; }
  var push = ag * select(pv.x, pv.y, odd) * rate * cpl_push(i) * clamp(pg * p.push_scale * select(1.0, 0.05, push_mode != 0u), vec2f(-1.0), vec2f(1.0));
  if (PUSH_BASIN > 0.0) {
    // Pure Fraser absorption-driven proportional local-gradient (d=1) basin force with per-channel
    // smooth tanh saturation: smooth linear spring near ridges/basins (|grad| -> 0, zero chatter),
    // yet full-strength unit push on smooth long-range (L=20..40) halos without sharp L=1 spikes
    // drowning out broad clearing halos. Gradient sampled at the cell's evolved sense range rr
    // (central difference / 2rr = true derivative), matching the RNN's gradient inputs.
    let lg = grad_iso(g, c, rr);
    let g_rel = lg / (abs(val) + p.floor);
    let gl = length(g_rel);
    let g_sat = select(vec2f(0.0), g_rel * (tanh(gl * PUSH_BASIN) / gl), gl > 1e-6);
    let pvc = tanh(select(pv.x, pv.y, odd));
    let eff_take = select(take, ag * rate * p.absorb_max * abs(val) * cpl_abs(i), sig);
    push = pvc * tanh(eff_take * p.push_scale * 2.0 * cpl_push(i)) * g_sat;
  } else if (PUSH_ABSORB) {
    // Amplitude-proportional absorption-gated field phoresis along the continuous local gradient ∇F(g):
    //   fvec = ag * rate * ∇F_c * push_scale
    //   push = tanh(pv_c) * fvec * tanh(min(|fvec|, 16)) / |fvec|
    // - Preserves true field-amplitude scaling: a compact 100-cell core exerts 100x stronger radial
    //   clearing/cohesive force than 1 stray cell, while quiet 0.005 trace smears stay calm instead of boiling.
    // - Strictly gated by NN absorb gate (ag) and heritable uptake rate (rate), decoupled from 1/N
    //   crowd-sharing paralysis; min(..., 16.0) & clamp(..., -16, 16) guarantee NaN-free tanh.
    // Chemotaxis at the cell's evolved per-channel sense range rr (central difference / 2rr):
    // motion and the RNN's gradient senses now read the field at the same scale.
    let lg = grad_iso(g, c, rr);
    let pvc = tanh(clamp(select(pv.x, pv.y, odd) - NOXIOUS_PUSH * max(0.0, -evc), -16.0, 16.0));
    let fvec = ag * rate * lg * p.push_scale * cpl_push(i);
    let fl = length(fvec);
    if (fl > 1e-9) {
      push = pvc * fvec * (tanh(min(fl, 16.0)) / fl);
    } else {
      push = vec2f(0.0);
    }
    // Legacy optional relative-gradient damping (banned under --strict-fraser 1).
    if (PUSH_GRAD > 0.0) {
      let f0 = max(p.floor, 1e-3);
      push *= tanh(min(length(lg) / (abs(val) + f0) * PUSH_GRAD, 16.0));
    }
  }
  if (PUSH_PROP > 0.0) {
    // 8-point isotropic octagon gradient (eliminates 0/90-deg cross-stencil bias).
    // When PUSH_R > 0 (default 1.0): true physical local body gradient ∇F(g) at radius PUSH_R so
    // dense cores can focus down to <1.5 px knots instead of being blurred by wide sense range rr;
    // when PUSH_R <= 0: samples at the cell's evolvable sense range rr.
    var raw_g: vec2f;
    if (PUSH_R > 0.0) {
      let r = PUSH_R;
      let r7 = r * 0.70710678;
      let d_x = sample(g + vec2f(r, 0.0), c) - sample(g - vec2f(r, 0.0), c);
      let d_y = sample(g + vec2f(0.0, r), c) - sample(g - vec2f(0.0, r), c);
      let d_pp = sample(g + vec2f(r7, r7), c) - sample(g - vec2f(r7, r7), c);
      let d_pm = sample(g + vec2f(r7, -r7), c) - sample(g - vec2f(r7, -r7), c);
      raw_g = vec2f(d_x + 0.70710678 * (d_pp + d_pm), d_y + 0.70710678 * (d_pp - d_pm)) / (4.0 * r);
    } else {
      let r7 = rr * 0.70710678;
      let d_pp = sample(g + vec2f(r7, r7), c) - sample(g - vec2f(r7, r7), c);
      let d_pm = sample(g + vec2f(r7, -r7), c) - sample(g - vec2f(r7, -r7), c);
      raw_g = vec2f(gx + 0.70710678 * (d_pp + d_pm), gy + 0.70710678 * (d_pp - d_pm)) / (4.0 * rr);
    }
    let gmag = length(raw_g);
    if (gmag > 1e-12) {
      var pfac = select(ag, 2.0 * ag_push - 1.0, PUSH_SIGNED);
      if (PUSH_SIGNED && PUSH_SHARP != 1.0) { pfac = tanh(PUSH_SHARP * pfac); }
      push = select(pv.x, pv.y, odd) * rate * pfac * (raw_g / gmag) * tanh(gmag * PUSH_PROP);
    } else {
      push = vec2f(0.0);
    }
  }
  if (PUSH_LIN > 0.0) {
    let lg = 0.5 * vec2f(
      sample(g + vec2f(1.0, 0.0), c) - sample(g - vec2f(1.0, 0.0), c),
      sample(g + vec2f(0.0, 1.0), c) - sample(g - vec2f(0.0, 1.0), c)
    );
    var pfac = select(ag, 2.0 * ag_push - 1.0, PUSH_SIGNED);
    if (PUSH_SIGNED && PUSH_SHARP != 1.0) { pfac = tanh(PUSH_SHARP * pfac); }
    let pvc = tanh(select(pv.x, pv.y, odd));
    push = pvc * rate * pfac * lg * PUSH_LIN;
  }
  var gold_w = 0.0;
  var gold_b = 0.0;
  if (PUSH_FREE > 0.0) {
    var lg: vec2f;
    if (PUSH_R > 1.0) {
      let r = PUSH_R;
      let r7 = r * 0.70710678;
      let gx_s = (sample(g + vec2f(r, 0.0), c) - sample(g - vec2f(r, 0.0), c))
               + 0.70710678 * (sample(g + vec2f(r7, r7), c) - sample(g - vec2f(r7, r7), c)
                             + sample(g + vec2f(r7, -r7), c) - sample(g - vec2f(r7, -r7), c));
      let gy_s = (sample(g + vec2f(0.0, r), c) - sample(g - vec2f(0.0, r), c))
               + 0.70710678 * (sample(g + vec2f(r7, r7), c) - sample(g - vec2f(r7, r7), c)
                             - sample(g + vec2f(r7, -r7), c) + sample(g - vec2f(r7, -r7), c));
      lg = vec2f(gx_s, gy_s) / (4.0 * r);
    } else {
      lg = 0.5 * vec2f(
        sample(g + vec2f(1.0, 0.0), c) - sample(g - vec2f(1.0, 0.0), c),
        sample(g + vec2f(0.0, 1.0), c) - sample(g - vec2f(0.0, 1.0), c)
      );
    }
    var pfac = ag;
    if (PUSH_SIGNED) {
      pfac = 2.0 * ag_push - 1.0;
      if (PUSH_SHARP != 1.0) { pfac = tanh(PUSH_SHARP * pfac); }
    }
    let pvc = tanh(select(pv.x, pv.y, odd));
    if (GOLDILOCKS > 0.0) {
      let gl = length(lg);
      let u = max(val, 0.0);
      let kscale = PUSH_FREE * 0.05;
      if (gl > 1e-6 && u > 1e-5) {
        if (c >= SUN_CH && pvc > 0.05) {
          // Non-monotonic Goldilocks potential: pulls UP grad(u) when u < mu, pushes DOWN when u > mu!
          let mu_c = GOLDILOCKS * (0.15 + 1.85 * rate);
          let sig_g = 0.45 * mu_c + 0.04 * GOLDILOCKS;
          let du = u - mu_c;
          let bell = exp(-0.5 * (du * du) / (sig_g * sig_g));
          let sign_f = clamp(-du / (sig_g * sig_g) * (0.25 + 0.75 * bell) * GOLDILOCKS, -2.5, 2.5);
          let gate_g = select(1.0, 0.20 + 0.80 * ag_push, p.absorb_ctl != 0.0);
          push = pvc * gate_g * sign_f * (lg / (0.02 * GOLDILOCKS + gl)) * kscale;
          if (pvc > 0.15) {
            gold_w = pvc;
            gold_b = pvc * bell;
          }
        } else {
          // Food chemotaxis (c < SUN_CH) or non-reciprocal chase/flee & exclusion moats (pvc <= 0.05)
          let pres = tanh(u / (0.20 * GOLDILOCKS + 1e-4));
          push = pvc * pfac * pres * (lg / (0.02 * GOLDILOCKS + gl)) * kscale;
        }
      } else {
        push = vec2f(0.0);
      }
    } else {
      push = pvc * pfac * lg * PUSH_FREE;
    }
  }
  if (FIELD_FORCE != 0.0) {
    // Isotropic gradient stencil (grad8; --grad-cross 1 selects the legacy 4-point cross for A/B),
    // at the same sense range rr as the RNN gradient inputs. grad_iso already returns the physical
    // derivative, so use its length directly where the old raw cross difference needed /(2*rr).
    let fg = grad_iso(g, c, rr);
    let fl = length(fg);
    if (fl > 1e-12) {
      if (FF_VAL) {
        let fm = tanh(fl / (val + p.floor) * 2.0) * tanh(max(val, 0.0) / (p.floor * 2.0));
        push += FIELD_FORCE * select(pv.x, pv.y, odd) * (fg / fl) * fm;
      } else {
        push += FIELD_FORCE * select(pv.x, pv.y, odd) * (fg / fl) * tanh(fl * p.push_scale);
      }
    }
  }
  // w: food from the first half minus food from the second (only with --balance)
  var dw = 0.0;
  if (BALANCE > 0.0 && de > 0.0) { dw = select(de, -de, c >= F / 2u); }
{{CHANNEL_TOTAL}}  // --conserve: what a cell took from the field but did not turn into its own energy (and any energy a
  // poison cost it) is not destroyed: it goes back into the field as waste, along the aim (below).
  var cons_loss = 0.0;
  var take_sum = 0.0;
  if (CONSERVE) {
    workgroupBarrier();
    s_red[l] = vec4f(select(0.0, take, take > 1e-6 && !(MINERAL && c == MIN_CH)), 0.0, 0.0, 0.0);
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
      if (l < s) { s_red[l] += s_red[l + s]; }
      workgroupBarrier();
    }
    take_sum = s_red[0].x;
    cons_loss = max(take_sum - tot.z, 0.0);
    workgroupBarrier();
  }
  var srcv = vec2f(0.0);
  if (SOURCES) {
    workgroupBarrier();
    let pos = max(de, 0.0);
    s_red[l] = vec4f(select(0.0, pos, c < SUN_CH), select(pos, 0.0, c < SUN_CH), 0.0, 0.0);
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
      if (l < s) { s_red[l] += s_red[l + s]; }
      workgroupBarrier();
    }
    srcv = s_red[0].xy;
    workgroupBarrier();
  }
  if (STEER_PROBE) {
    var pf = select(pv.x, pv.y, odd) * rate * clamp(pg * p.push_scale * select(1.0, 0.05, push_mode != 0u), vec2f(-1.0), vec2f(1.0));
    if (PUSH_BASIN > 0.0) {
      let lg = grad_iso(g, c, rr);
      let g_rel = lg / (abs(val) + p.floor);
      let gl = length(g_rel);
      let g_sat = select(vec2f(0.0), g_rel * (tanh(gl * PUSH_BASIN) / gl), gl > 1e-6);
      let pvc = tanh(select(pv.x, pv.y, odd));
      let eff_take = select(take0, ag * rate * p.absorb_max * abs(val), sig);
      pf = pvc * tanh(eff_take * p.push_scale * 2.0) * g_sat;
    } else if (PUSH_ABSORB) {
      let lg = grad_iso(g, c, rr);
      let fvec = rate * lg * p.push_scale;
      let fl = length(fvec);
      if (fl > 1e-9) {
        pf = tanh(clamp(select(pv.x, pv.y, odd), -16.0, 16.0)) * fvec * (tanh(min(fl, 16.0)) / fl);
      } else {
        pf = vec2f(0.0);
      }
      if (PUSH_GRAD > 0.0) {
        let f0 = max(p.floor, 1e-3);
        pf *= tanh(min(length(lg) / (abs(val) + f0) * PUSH_GRAD, 16.0));
      }
    }
    let ang = rnd(i * 7717u + p.tick * 31u + p.seed * 13u) * 6.2831853;
    let u = vec2f(cos(ang), sin(ang));
    workgroupBarrier();
    s_red[l] = vec4f(max(dot(pf, u), 0.0), 0.0, 0.0, 0.0);
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
      if (l < s) { s_red[l] += s_red[l + s]; }
      workgroupBarrier();
    }
    let best = min(s_red[0].x, 1.0);
    workgroupBarrier();
    if (l == 0u) {
      atomicAdd(&stats[14], u32(min(length(tot.xy), 1.0) * 1000.0));
      atomicAdd(&stats[15], u32(best * 1000.0));
    }
  }
  var acc = tot.xy;
  if (CHEM_PUSH != 1.0) { acc *= CHEM_PUSH; }
  var gain = tot.z;
  if (GOLDILOCKS > 0.0) {
    workgroupBarrier();
    s_red[l] = vec4f(gold_b, gold_w, 0.0, 0.0);
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
      if (l < s) { s_red[l] += s_red[l + s]; }
      workgroupBarrier();
    }
    let g_match = clamp(s_red[0].x / max(s_red[0].y, 0.25), 0.0, 1.0);
    // Strong cooperative Goldilocks digestion bonus: solitary non-writers digest poorly (0.25x),
    // concrete Goldilocks bodies & membranes digest up to 2.5x -> evolution strongly selects for active morphogen writing!
    if (gain > 0.0) { gain *= 0.25 + 2.25 * g_match; }
    workgroupBarrier();
  }
  // --conserve: digestion can't beat what was taken; whatever isn't digested goes back to the field as waste.
  // This applies without --goldilocks too: under --ev-norm 1 a cell's per-channel evc can exceed 1, so
  // tot.z can exceed take_sum and would otherwise create energy from nothing.
  if (CONSERVE && gain > 0.0) {
    gain = min(gain, take_sum);
    cons_loss = max(take_sum - gain, 0.0);
  }
  var bal_lost = 0.0;
  if (BALANCE > 0.0) {
    let lost = BALANCE * abs(tot.w);
    bal_lost = lost;
    gain -= lost;
    if (l == 0u) { atomicAdd(&stats[25], u32(clamp(lost, 0.0, 1.0) * 100000.0)); }
  }
  var e = pt.energy + gain + e_sh;
  var prey = 0.0;
  var bitten = 0.0;
  var pred_loss = 0.0;
  if (PREDATION) {
    // Biters share up to half of a square's energy (by how hard each bites); every cell there, biters included, loses
    // the same fraction of what it held (with --kin-bite: only strangers are eaten, each in proportion to its
    // unlikeness to the biters). A cell is a victim in its own square and a biter in bite_sq (its own, or with
    // --bite-ahead the square ahead of it).
    let vo = pred_sq(ci);
    var lost = 0.0;
    if (vo.x > 0.0) {
      var vi = 1.0;
      if (KIN_PRED) { vi = clamp(0.5 * (1.0 - dot(kin_tag(i), pred_m(ci, vo.z))), 0.0, 1.0); }
      lost = max(pt.energy, 0.0) * vi * vo.x / vo.y;
    }
    let cb = bite_sq(pt, ci);
    var vb = vo;
    if (cb != ci) { vb = pred_sq(cb); }
    var got = 0.0;
    if (vb.x > 0.0) {
      got = act[i * ACT + 68u] * BITE_MAX / vb.z * vb.x * BITE_EFF;
      if (l == 0u) { atomicAdd(&stats[13], u32(got * 100000.0)); }
    }
    e += got - lost;
    prey = got;
    bitten = lost;
    if (KIN_PRED) { e -= act[i * ACT + 68u] * BITE_MAX * KIN_BITE_COST; }
    // --conserve: the share of a bite the biter doesn't keep, and the cost of biting, go back to the field as waste.
    if (CONSERVE) {
      pred_loss = got * (1.0 - BITE_EFF) / max(BITE_EFF, 1e-6);
      if (KIN_PRED) { pred_loss += act[i * ACT + 68u] * BITE_MAX * KIN_BITE_COST; }
    }
  }
  if (SOURCES && l == 0u) {
    let sb = p.n * ACT + i * 4u;
    act[sb] = mix(act[sb], srcv.x, 0.01);
    act[sb + 1u] = mix(act[sb + 1u], srcv.y, 0.01);
    act[sb + 2u] = mix(act[sb + 2u], prey, 0.01);
    act[sb + 3u] = mix(act[sb + 3u], bitten, 0.01);
  }

  // Colour mode 2: colour = chemistry (diet and push response), via fixed random
  // projections, so particles that behave alike look alike.
  var chemc = vec3f(0.5);
  var kin_hue = tr1.y * 6.2831853;
  if (colour_mode >= 2u) {
    workgroupBarrier();
    let sg = vec3f(f32(pcg(c * 0x9E3779B1u + 1u) & 1u), f32(pcg(c * 0x85EBCA77u + 2u) & 1u), f32(pcg(c * 0xC2B2AE3Du + 3u) & 1u)) * 2.0 - 1.0;
    let pvc = select(pv.x, pv.y, odd);
    s_red[l] = vec4f(sg.x * evc * rate, sg.y * pvc * rate, sg.z * (evc + pvc) * rate, 0.0);
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
      if (l < s) { s_red[l] += s_red[l + s]; }
      workgroupBarrier();
    }
    // Hue from two projections (similar chemistry, similar hue), full saturation, so no
    // lineage renders black; the third projection shifts lightness a little.
    let pr = s_red[0].xyz;
    let hue = atan2(pr.y, pr.x) + 0.6 * tanh(pr.z);
    kin_hue = hue;
    chemc = (vec3f(0.5) + 0.5 * vec3f(cos(hue), cos(hue - 2.094), cos(hue + 2.094))) * 0.85 + 0.15;
    workgroupBarrier();
  }
  if (KIN_COHERE > 0.0 && l == 0u) {
    let cells = p.res * p.res;
    atomicAdd(&delta[KIN_COHERE_OFF + ci], fx(cos(kin_hue)));
    atomicAdd(&delta[KIN_COHERE_OFF + cells + ci], fx(sin(kin_hue)));
    atomicAdd(&delta[KIN_COHERE_OFF + 2u * cells + ci], fx(cos(2.0 * kin_hue)));
    atomicAdd(&delta[KIN_COHERE_OFF + 3u * cells + ci], fx(sin(2.0 * kin_hue)));
  }
  if (WAKE_ALIGN > 0.0 && l == 0u) {
    let cells = p.res * p.res;
    atomicAdd(&delta[WAKE_OFF + ci], fx(pt.vel.x));
    atomicAdd(&delta[WAKE_OFF + cells + ci], fx(pt.vel.y));
    atomicAdd(&delta[WAKE_OFF + 2u * cells + ci], fx(1.0));
  }
  // Think (staggered: each particle every think_every ticks).
  var think = ((p.tick + i) % think_t(i)) == 0u;
  if ((FREEZE_ALL || (TEST_DECISIONS && arm == 2u)) && pt.age >= 4u) { think = false; }
  // --gate-static 3 (competition knockout): only lineages whose heritable hue is in the first half are frozen
  let frozen_half = FREEZE_HALF && select(fract(tr1.y) < 0.5, (i & 1u) == 1u, FREEZE_PARITY);
  if (frozen_half && !FREEZE_SHAM && pt.age >= 4u) { think = false; }
  if (FREEZE_HALF && frozen_half && l == 0u) { atomicAdd(&stats[33], 1u); }
  var wgate = act[i * ACT + 2u];
  var wamt = act[i * ACT + 3u];
  var aim = act[i * ACT + 4u + c];
  var dig_aim = 0.0;
  var hd = vec2f(1.0, 0.0);
  var hp = vec2f(0.0, 1.0);
  if (NN_MOTOR_BODY) {
    let vl = length(pt.vel);
    if (vl > 1e-4) {
      hd = pt.vel / vl;
    } else {
      let a0 = tr1.y * 6.2831853 + f32(i & 1023u) * 0.0061359;
      hd = vec2f(cos(a0), sin(a0));
    }
    hp = vec2f(-hd.y, hd.x);
  }
  if (think) {
    let hold_split = TEST_DECISIONS && ASSAY_ARMS == 1u && arm == 3u && pt.age >= 4u;
    let hold_write = TEST_DECISIONS && ASSAY_ARMS == 1u && arm == 4u && pt.age >= 4u;
    let hold_aim = TEST_DECISIONS && ASSAY_ARMS == 1u && arm == 5u && pt.age >= 4u;
    let hold_gates = TEST_DECISIONS && ASSAY_ARMS == 1u && arm == 6u && pt.age >= 4u;
    if ((SIGNED_SIG || SIG_WAVE > 0.0) && sig) {
      s_x[c] = tanh(sign(val) * log(1.0 + abs(val) / p.floor) * p.field_scale * 0.125);
    } else {
      s_x[c] = tanh(log(1.0 + val / p.floor) * p.field_scale * 0.125);
    }
    if (NN_MOTOR_BODY) {
      s_x[32u + 2u * c] = tanh(dot(rgd, hd) * p.field_scale * GRAD_GAIN);
      s_x[33u + 2u * c] = tanh(dot(rgd, hp) * p.field_scale * GRAD_GAIN);
    } else if (SENSE_INV > 0.0) {
      let vl = length(pt.vel);
      let vh = select(vec2f(0.0), pt.vel / vl, vl > 1e-4);
      if (SENSE_SELF > 0.0) {
        // Keep the gradient-magnitude slot's positive baseline (operating point) while modulating it
        // by the cell's own chemistry: low on channels that poison it, high on channels that feed it.
        s_x[32u + 2u * c] = 0.35 + 0.65 * (0.5 + 0.5 * tanh(evc * SENSE_SELF));
      } else {
        s_x[32u + 2u * c] = tanh(length(rgd) * p.field_scale * SENSE_INV);
      }
      s_x[33u + 2u * c] = tanh(dot(rgd, vh) * p.field_scale * SENSE_INV);
    } else {
      s_x[32u + 2u * c] = tanh(rgd.x * p.field_scale * GRAD_GAIN);
      s_x[33u + 2u * c] = tanh(rgd.y * p.field_scale * GRAD_GAIN);
    }
    if (l == 0u) {
      s_x[96] = tanh(e / p.div_min);
      if (NN_MOTOR_BODY) {
        s_x[97] = tanh(length(pt.vel) / max(p.max_speed, 0.1));
        s_x[98] = 1.0;
        s_x[99] = tanh(f32(pt.age) / 1000.0);
        // --pain 1: the age input becomes 'how much of my energy was bitten off this tick', so prey can learn to flee
        if (PAIN) { s_x[99] = tanh(10.0 * bitten / max(pt.energy, 0.05)); }
      } else if (NN_MOTOR > 0.0) {
        let ms = max(p.max_speed, 0.1);
        s_x[97] = clamp(pt.vel.x / ms, -1.0, 1.0);
        s_x[98] = 1.0;
        s_x[99] = clamp(pt.vel.y / ms, -1.0, 1.0);
      } else {
        if (GRAD_GAIN > 0.25 || INPUT_NOISE <= 0.0) {
          s_x[97] = tanh(length(pt.vel) / max(p.max_speed, 0.1));
        } else {
          s_x[97] = (rnd(i * 9781u + p.tick * 6271u + p.seed) * 2.0 - 1.0) * INPUT_NOISE;
        }
        s_x[98] = 1.0;
        s_x[99] = tanh(f32(pt.age) / 1000.0);
      }
    }
    if (TEST_DECISIONS && arm == 0u && pt.age >= 4u) {
      let stamp = ASSAY_BASE + p.n + i;
      let base = ASSAY_BASE + 2u * p.n + 96u * i;
      let held = atomicLoad(&jobs[stamp]) != 0u;
      storageBarrier();
      let k = 32u + 2u * c;
      if (held) {
        s_x[c] = bitcast<f32>(atomicLoad(&jobs[base + c]));
        s_x[k] = bitcast<f32>(atomicLoad(&jobs[base + k]));
        s_x[k + 1u] = bitcast<f32>(atomicLoad(&jobs[base + k + 1u]));
      } else {
        atomicStore(&jobs[base + c], bitcast<u32>(s_x[c]));
        atomicStore(&jobs[base + k], bitcast<u32>(s_x[k]));
        atomicStore(&jobs[base + k + 1u], bitcast<u32>(s_x[k + 1u]));
        if (l == 0u) { atomicStore(&jobs[stamp], 1u); }
      }
    }
    if (SENSE_MUT > 0.0) {
      // --sense-mut: each chemical channel c toggles its whole (val, gx, gy) triplet together (bias 98 always held)
      if (!sense_on(i, c)) {
        s_x[c] = 0.0;
        s_x[32u + 2u * c] = 0.0;
        s_x[33u + 2u * c] = 0.0;
      }
      if (l == 0u) {
        if (!sense_on(i, 96u)) { s_x[96] = 0.0; }
        if (!sense_on(i, 97u)) { s_x[97] = 0.0; }
        if (!sense_on(i, 99u)) { s_x[99] = 0.0; }
      }
    }
    for (var t = 0u; t < HU; t++) { let u = c + 32u * t; s_x[NIN + u] = hidden[i * NL * H + u] * g1; }
    workgroupBarrier();
    if (COOP) {
      var hv1: array<f32, HU>;
      for (var t = 0u; t < HU; t++) { hv1[t] = 0.0; }
      let kn = (NIN + h_act + 1u) / 2u;
      for (var u = 0u; u < h_act; u++) {
        let row = u * L1W;
        var s = 0.0;
        for (var k = c; k < kn; k += 32u) {
          let wv = unpack2x16float(gw(i, row + k));
          s += wv.x * s_x[2u * k] + wv.y * s_x[2u * k + 1u];
        }
        s = lane_sum(s);
        if (c == u % 32u) { hv1[u / 32u] = tanh(s * g_hid()); }
      }
      for (var t = 0u; t < HU; t++) { let u = c + 32u * t; hidden[i * NL * H + u] = hv1[t]; s_h[u] = hv1[t]; }
    }
    for (var t = 0u; t < HU && !COOP; t++) {
      let u = c + 32u * t;
      var hv = 0.0;
      if (u < h_act) {
        var s = 0.0;
        let row = u * L1W;
        // inputs past NIN + h_act are recurrent copies of inactive units (always 0): skip them
        let kn = (NIN + h_act + 1u) / 2u;
        var key = 0u;
        if (RANDOM_KEYS != 0u && p.init_w == 1.0) { key = atomicLoad(&jobs[RANDOM_KEYS + i]); }
        if (key != 0u) {
          var k = 0u;
          for (; k + 3u < kn; k += 4u) {
            s = random_input_pair(s, key, row, k + 0u);
            s = random_input_pair(s, key, row, k + 1u);
            s = random_input_pair(s, key, row, k + 2u);
            s = random_input_pair(s, key, row, k + 3u);
          }
          for (; k < kn; k++) { s = random_input_pair(s, key, row, k); }
        } else {
          var k = 0u;
          for (; k + 3u < kn; k += 4u) {
            s += input_pair(i, row, k + 0u);
            s += input_pair(i, row, k + 1u);
            s += input_pair(i, row, k + 2u);
            s += input_pair(i, row, k + 3u);
          }
          for (; k < kn; k++) { s += input_pair(i, row, k); }
        }
        hv = tanh(s * g_hid());
      }
      hidden[i * NL * H + u] = hv;
      s_h[u] = hv;
    }
    workgroupBarrier();
    var trim = false;
    if (FRASER_MODES && !RES_LAYERS && RANDOM_KEYS != 0u) {
      trim = atomicLoad(&jobs[RANDOM_KEYS + i]) != 0u;
    }
    feed_pairs = active_pairs(h_act, trim);
    recurrent_pairs = active_pairs(n2, trim);
    row_pairs = max(feed_pairs, recurrent_pairs);
    if (n2 > 0u) { deep_layer(i, c, OFF_L2, n2, g2, i * NL * H + H); }
    feed_pairs = active_pairs(select(n2, max(h_act, n2), RES_LAYERS), trim);
    recurrent_pairs = active_pairs(n3, trim);
    row_pairs = max(feed_pairs, recurrent_pairs);
    if (n3 > 0u) { deep_layer(i, c, OFF_L3, n3, g3, i * NL * H + 2u * H); }
    let top = select(select(select(h_act, n2, n2 > 0u), n3, n3 > 0u), max(h_act, max(n2, n3)), RES_LAYERS);
    row_pairs = active_pairs(top, trim);
    // Aim logits (outputs 4-35) are sharpened by aim_gain so a write goes somewhere.
    if (COOP) {
      for (var q = 0u; q < NOUT; q++) {
        let v = coop_row(i, c, OFF_W2 + q * L2W) * select(1.0, p.aim_gain, q >= 4u);
        if (c == q % 32u) { s_o[q] = v; }
      }
    } else {
      s_o[c] = out_unit(i, c) * select(1.0, p.aim_gain, c >= 4u);
      if (c < 4u) { s_o[32u + c] = out_unit(i, 32u + c) * p.aim_gain; }
    }
    workgroupBarrier();
    // Outputs 0-3 are gates; 4-35 are the aim logits (softmax: an L1 unit vector,
    // so a write moves energy without creating it).
    var m = s_o[4];
    if (FRASER_MODES) {
      m = max(m, s_o[5]);
      m = max(m, s_o[6]);
      m = max(m, s_o[7]);
      m = logit_max4(m, 8u);
      m = logit_max4(m, 12u);
      m = logit_max4(m, 16u);
      m = logit_max4(m, 20u);
      m = logit_max4(m, 24u);
      m = logit_max4(m, 28u);
      m = logit_max4(m, 32u);
    } else {
      for (var k = 1u; k < F; k++) { m = max(m, s_o[4u + k]); }
    }
    let channel_hue = f32(pcg(c * 0x632BE5ABu) & 1023u) / 1023.0 * 6.2831853;
    let channel_tint = vec3f(0.5) + 0.5 * vec3f(cos(channel_hue), cos(channel_hue - 2.094), cos(channel_hue + 2.094));
    let channel_exp = exp(s_o[4u + c] - m);
    s_tint_exp[c] = vec4f(channel_tint, channel_exp);
    workgroupBarrier();
    var z = 0.0;
    if (FRASER_MODES) {
      z = exp_sum4(z, 0u);
      z = exp_sum4(z, 4u);
      z = exp_sum4(z, 8u);
      z = exp_sum4(z, 12u);
      z = exp_sum4(z, 16u);
      z = exp_sum4(z, 20u);
      z = exp_sum4(z, 24u);
      z = exp_sum4(z, 28u);
    } else {
      for (var k = 0u; k < F; k++) { z += s_tint_exp[k].w; }
    }
    aim = channel_exp / z;
    if (p.signals != 0u && !WRITE_ALL) {
      // With signal channels the aim is two softmaxes: over the food channels (where
      // waste goes) and over the signal channels (where writes go). Each lane keeps its own.
      var zz = 0.0;
      for (var k = 0u; k < F; k++) {
        if ((k >= F - p.signals) == sig) { zz += s_tint_exp[k].w; }
      }
      aim = channel_exp / zz;
    }
    if (AIM_L2) {
      var n2a = 0.0;
      for (var k = 0u; k < F; k++) {
        if (p.signals != 0u && !WRITE_ALL && ((k >= F - p.signals) != sig)) { continue; }
        let vv = s_o[4u + k];
        n2a += vv * vv;
      }
      let vc = s_o[4u + c];
      if ((SIGNED_SIG || SIG_WAVE > 0.0) && sig) {
        aim = vc / sqrt(max(n2a, 1e-12));
      } else {
        aim = (vc * vc) / max(n2a, 1e-12);
      }
    }
    // --aim-hard 1: the aim is one channel (argmax of the logits; food channels only when there are signal channels),
    // so everything a cell emits goes into a single chemistry that its lineage can own.
    if (AIM_HARD) {
      var best = 0u; var bv = -1e30;
      for (var k = 0u; k < F; k++) {
        if (p.signals != 0u && k >= F - p.signals) { continue; }
        if (s_o[4u + k] > bv) { bv = s_o[4u + k]; best = k; }
      }
      aim = select(0.0, 1.0, c == best);
    }
    if (WASTE_NONSELF) {
      workgroupBarrier();
      s_red[l] = vec4f(evc, 0.0, 0.0, 0.0);
      workgroupBarrier();
      var best = 0u; var bv = -1e30;
      for (var k = 0u; k < F; k++) {
        if (p.signals != 0u && k >= F - p.signals) { continue; }
        if (s_red[k].x > 0.0) { continue; }
        if (s_o[4u + k] > bv) { bv = s_o[4u + k]; best = k; }
      }
      if (!sig) { aim = select(0.0, 1.0, c == best); }
      workgroupBarrier();
    }
    if (AIM_SIGNED) {
      var worst = 0u; var wv = 1e30;
      for (var k = 0u; k < F; k++) {
        if (p.signals != 0u && k >= F - p.signals) { continue; }
        if (s_o[4u + k] < wv) { wv = s_o[4u + k]; worst = k; }
      }
      dig_aim = select(0.0, 1.0, c == worst);
    }
    wgate = sigm(s_o[2]);
    wamt = sigm(s_o[3]);
    if (hold_aim) { aim = act[i * ACT + 4u + c]; } else { act[i * ACT + 4u + c] = aim; }
    // --plast: this think's reward = energy change since the cell's last think, against its own running average
    var rn = 0.0;
    var et = 0.0;
    var de = 0.0;
    var rf = 0.0;
    if (PLAST > 0.0) {
      et = eta_of(i);
      let pb0 = pl(i, 108u);
      de = e - act[pb0];
      let rs = act[pb0 + 2u];
      rf = select(de, mix(act[pb0 + 3u], de, 0.3), PLAST_LAMBDA > 0.0);
      if (rs > 0.0) { rn = clamp((rf - act[pb0 + 1u]) / max(rs, 1e-6), -3.0, 3.0); }
      if (TEST_FEEDBACK && pt.age >= 4u) {
        if (arm == 0u) { rn = 0.0; }
        if (arm == 1u) { rn = -rn; }
        if (arm == 2u) { et = 0.0; }
      }
      workgroupBarrier();   // every lane has read the reward state before lane 0 updates it (below)
    }
    // Ablation (--gate-static): a cell sets its gates in its first ticks, then they freeze, so
    // lineages keep their own gate values but nothing responds to the moment.
    if (p.absorb_ctl != 0.0 && ((p.gate_static == 0.0 && (!frozen_half || FREEZE_SHAM)) || pt.age < 4u)) {
      var gq = 0.0;
      if (COOP) {
        for (var q = 0u; q < F; q++) { let v = coop_row(i, c, OFF_ABS + q * L2W); if (c == q) { gq = v; } }
      } else {
        gq = out_row(i, OFF_ABS, F, c);
      }
      if (PLAST > 0.0 && !COOP) { gq = plastic(i, c, gq, rn, et); }
      if (GATE_SOFTMAX > 0.0) {
        workgroupBarrier();
        s_red[l] = vec4f(gq, 0.0, 0.0, 0.0);
        workgroupBarrier();
        var ms = 0.0;
        for (var k = 0u; k < F; k++) { ms = max(ms, s_red[k].x); }
        var zs = exp(-ms);
        for (var k = 0u; k < F; k++) { zs += exp(s_red[k].x - ms); }
        if (!hold_gates) { act[i * ACT + 36u + c] = min(1.0, GATE_SOFTMAX * exp(gq - ms) / zs); }
        workgroupBarrier();
      } else {
        if (!hold_gates) { act[i * ACT + 36u + c] = sigm(gq); }
      }
    }
    // Colour mode 4: colour = behaviour (Fraser: "colour = behaviour"), from what the net does
    // now: its 32 absorb gates, centred and projected by fixed random signs onto a hue.
    var behc = vec3f(0.5);
    var intake = 0.0;
    if (colour_mode == 4u || colour_mode == 5u) {
      if (GATE_SOFTMAX > 0.0 && colour_mode == 4u) {
        let hc = channel_hue;
        let gv = act[i * ACT + 36u + c];
        workgroupBarrier();
        s_red[l] = vec4f(cos(hc) * gv, sin(hc) * gv, abs(gv), 0.0);
        workgroupBarrier();
        for (var s = 16u; s > 0u; s = s >> 1u) {
          if (l < s) { s_red[l] += s_red[l + s]; }
          workgroupBarrier();
        }
        let pr = s_red[0].xy;
        let hue = atan2(pr.y, pr.x);
        let sat = clamp(length(pr) / max(s_red[0].z, 1e-6), 0.15, 1.0);
        behc = mix(vec3f(0.6), vec3f(0.5) + 0.5 * vec3f(cos(hue), cos(hue - 2.094), cos(hue + 2.094)), sat);
        workgroupBarrier();
      } else {
        let sb = vec2f(f32(pcg(c * 0x27D4EB2Fu + 5u) & 1u), f32(pcg(c * 0x165667B1u + 7u) & 1u)) * 2.0 - 1.0;
        var gv = act[i * ACT + 36u + c] - 0.5;
        // Colour mode 5: colour = what the cell actually took in this tick (its diet in context),
        // so two cells of one lineage look different if one sits where other food arrives.
        if (colour_mode == 5u) {
          workgroupBarrier(); s_red[l] = vec4f(take, 0.0, 0.0, 0.0); workgroupBarrier();
          for (var s = 16u; s > 0u; s = s >> 1u) { if (l < s) { s_red[l] += s_red[l + s]; } workgroupBarrier(); }
          gv = take / max(s_red[0].x, 1e-9) - 1.0 / f32(F);
          intake = s_red[0].x;
        }
        workgroupBarrier();
        s_red[l] = vec4f(sb * gv, abs(gv), 0.0);
        workgroupBarrier();
        for (var s = 16u; s > 0u; s = s >> 1u) {
          if (l < s) { s_red[l] += s_red[l + s]; }
          workgroupBarrier();
        }
        let pr = s_red[0].xy;
        let hue = atan2(pr.y, pr.x);
        let sat = clamp(length(pr) / max(s_red[0].z, 1e-6) * 2.5, 0.15, 1.0);
        behc = mix(vec3f(0.6), vec3f(0.5) + 0.5 * vec3f(cos(hue), cos(hue - 2.094), cos(hue + 2.094)), sat);
        workgroupBarrier();
      }
    }
    // Colour mode 6 (Fraser: "projection of genome ... normalised Vs the population"): the whole
    // genome projected by fixed random signs onto 3 axes, then z-scored against the population
    // (mean and sd from earlier ticks, kept by the CPU from stats 19..24).
    var gz = vec3f(0.0);
    if (colour_mode == 6u || DIV_REG > 0.0) {
      // The projection only changes when the genome does: computed in a cell's first ticks (and
      // after loading an old checkpoint, or every tick when genes can be swapped), then cached in
      // the spare act slots 69..71.
      var proj = vec3f(act[i * ACT + 69u], act[i * ACT + 70u], act[i * ACT + 71u]);
      if (pt.age <= think_t(i) || HGT || MERGE || all(proj == vec3f(0.0))) {
        var gp = vec3f(0.0);
        for (var w = l; w < OFF_SMASK; w += 32u) {   // (sense genes left out: same colours as before they existed)
          let v = unpack2x16float(gw(i, w));
          let h = pcg(w * 0x9E3779B9u + 0x51u);
          let sa = vec3f(f32(h & 1u), f32((h >> 1u) & 1u), f32((h >> 2u) & 1u)) * 2.0 - 1.0;
          let sb = vec3f(f32((h >> 3u) & 1u), f32((h >> 4u) & 1u), f32((h >> 5u) & 1u)) * 2.0 - 1.0;
          gp += sa * v.x + sb * v.y;
        }
        workgroupBarrier();
        s_red[l] = vec4f(gp, 0.0);
        workgroupBarrier();
        for (var s = 16u; s > 0u; s = s >> 1u) {
          if (l < s) { s_red[l] += s_red[l + s]; }
          workgroupBarrier();
        }
        proj = s_red[0].xyz * inverseSqrt(f32(2u * OFF_SMASK));
        workgroupBarrier();
        if (l < 3u) { act[i * ACT + 69u + l] = proj[l]; }
      }
      let d = proj - p.gnorm[0].xyz;
      gz = d * p.gnorm[1].xyz;
      workgroupBarrier();
      if (l == 0u) {
        for (var k = 0u; k < 3u; k++) {
          atomicAdd(&stats[19u + k], bitcast<u32>(i32(round(clamp(d[k], -1000.0, 1000.0) * 256.0))));
          atomicAdd(&stats[22u + k], u32(min(d[k] * d[k] * 256.0, 1.0e6)));
        }
      }
    }
    var bite_c = 0.0;
    if (COOP && PREDATION) { bite_c = sigm(coop_row(i, c, OFF_BITE)); }
    var mot_x = 0.0;
    var mot_y = 0.0;
    if (COOP && NN_MOTOR > 0.0) {
      mot_x = tanh(coop_row(i, c, OFF_MOTOR));
      mot_y = tanh(coop_row(i, c, OFF_MOTOR + L2W));
    }
    if (l == 0u) {
      var z_split = s_o[0];
      if (PLAST > 0.0 && !COOP) { z_split = plastic(i, 35u, z_split, rn, et); }
      if (!hold_split) {
        act[i * ACT + 0u] = sigm(z_split);            // split gate
        act[i * ACT + 1u] = 0.1 + 0.8 * sigm(s_o[1]); // child's energy share
      }
      if (PREDATION) {
        var zb = out_row(i, OFF_BITE, 1u, 0u);
        if (PLAST > 0.0 && !COOP) { zb = plastic(i, 34u, zb, rn, et); }
        act[i * ACT + 68u] = select(sigm(zb), bite_c, COOP);
      }
      if (NN_MOTOR > 0.0) {
        let ms = mslot(i);
        var zx = out_row(i, OFF_MOTOR, 1u, 0u);
        var zy = out_row(i, OFF_MOTOR + L2W, 1u, 0u);
        if (PLAST > 0.0 && !COOP) { zx = plastic(i, 32u, zx, rn, et); zy = plastic(i, 33u, zy, rn, et); }
        act[ms]      = select(tanh(zx), mot_x, COOP);
        act[ms + 1u] = select(tanh(zy), mot_y, COOP);
      }
      if (!hold_write) {
        act[i * ACT + 2u] = wgate;
        act[i * ACT + 3u] = wamt;
      }
      if (PLAST > 0.0) {
        let pb0 = pl(i, 108u);
        let rs = act[pb0 + 2u];
        if (rs > 0.0) {
          let rb = act[pb0 + 1u];
          act[pb0 + 1u] = mix(rb, de, 0.05);
          if (PLAST_LAMBDA > 0.0) { act[pb0 + 3u] = rf; }
          act[pb0 + 2u] = mix(rs, abs(de - rb), 0.05);
        } else {
          act[pb0 + 2u] = 1e-3;   // first think: start the reward scale, learn from the next one
        }
        act[pb0] = e;
      }
      // Colour = behaviour: lineage hue, tinted by what it writes.
      var wc = vec3f(0.0);
      if (FRASER_MODES) {
        var sum = vec4f(0.0);
        for (var k = 0u; k < F; k += 4u) {
          sum = tint_sum(sum, k, z);
          sum = tint_sum(sum, k + 1u, z);
          sum = tint_sum(sum, k + 2u, z);
          sum = tint_sum(sum, k + 3u, z);
        }
        wc = sum.xyz / max(sum.w, 1e-9);
      } else {
        var ws = 0.0;
        for (var k = 0u; k < F; k++) {
          let a = s_tint_exp[k].w / z;
          // Behaviour colour weights the aim cubed, so the dominant channel decides.
          let wk = select(a, a * a * a, colour_mode != 0u);
          wc += wk * s_tint_exp[k].xyz;
          ws += wk;
        }
        wc /= max(ws, 1e-9);
      }
      let lh = tr1.y * 6.2831853;
      let lc = vec3f(0.5) + 0.5 * vec3f(cos(lh), cos(lh - 2.094), cos(lh + 2.094));
      let bright = 0.55 + 0.45 * clamp(e / p.div_min, 0.0, 1.0);
      if (colour_mode == 7u && SOURCES) {
        // Colour = what the cell does (needs --sources): red = lives by biting, green = by sun, yellow = by what
        // cells wrote or excreted, blue = writing now (enzyme makers). Grey = no income yet.
        let sb = p.n * ACT + i * 4u;
        let inc = max(vec3f(act[sb], act[sb + 1u], act[sb + 2u]), vec3f(0.0));
        let it = inc.x + inc.y + inc.z;
        var ac = vec3f(0.35);
        if (it > 1e-7) { ac = (inc.z * vec3f(1.0, 0.1, 0.1) + inc.x * vec3f(0.15, 0.85, 0.2) + inc.y * vec3f(0.95, 0.85, 0.1)) / it; }
        let wr = select(select(0.0, clamp(wamt * 4.0, 0.0, 1.0), wgate > 0.5), clamp(wgate * wgate * wamt * 4.0, 0.0, 1.0), WRITE_SMOOTH);
        ac = mix(ac, vec3f(0.2, 0.45, 1.0), wr);
        if (MINERAL) { ac = mix(ac, vec3f(0.95, 0.25, 0.95), clamp(act[nslot(i) + 1u] * 500.0 / N_DIV, 0.0, 1.0)); }
        pt.colour = pack(ac * bright);
      } else if (colour_mode == 6u) {
        pt.colour = pack(clamp(vec3f(0.5) + gz * 0.25, vec3f(0.0), vec3f(1.0)) * bright);
      } else if (colour_mode == 4u || colour_mode == 5u) {
        // With predation, biting is behaviour too: hard biters turn red.
        var bc = behc;
        if (PREDATION) { bc = mix(bc, vec3f(1.0, 0.08, 0.08), smoothstep(0.3, 0.9, act[i * ACT + 68u])); }
        // mode 5: brightness = intake this tick (in units of 4x upkeep), not stored energy
        var bb = bright;
        if (colour_mode == 5u) { bb = 0.15 + 0.85 * clamp(intake / (4.0 * p.upkeep), 0.0, 1.0); }
        pt.colour = pack(bc * bb);
      } else if (colour_mode == 3u) {
        // Chemistry colour, brightness strongly by energy: starving carpet dim, fed groups bright.
        let ef = clamp(e / p.div_min, 0.0, 1.0);
        pt.colour = pack(chemc * (0.06 + 0.94 * ef * ef));
      } else if (colour_mode == 2u) {
        pt.colour = pack(chemc * bright);
      } else if (colour_mode != 0u) {
        pt.colour = pack(wc * bright);
      } else {
        pt.colour = pack(mix(lc, wc, 0.35 + 0.5 * wgate) * bright);
      }
    }
    if (hold_write) {
      // The act write above is lane 0 only; restore the held write gate/amount on every lane,
      // since the write and waste blocks below read their per-lane wgate/wamt locals.
      wgate = act[i * ACT + 2u];
      wamt = act[i * ACT + 3u];
    }
  }

  // Signed writes (--signed-writes): the aim becomes a signed unit vector (centred log-aim,
  // L1-normalised), so a write can raise some channels and dig others down. Digging takes
  // field away and the energy is lost: a cell pays to make a local basin.
  var sa = 0.0;
  if (p.signed_writes != 0.0) {
    workgroupBarrier();
    let la = log(max(aim, 1e-30));
    s_red[l] = vec4f(la, 0.0, 0.0, 0.0);
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
      if (l < s) { s_red[l] += s_red[l + s]; }
      workgroupBarrier();
    }
    let sc = la - s_red[0].x / f32(F);
    workgroupBarrier();
    s_red[l] = vec4f(abs(sc), 0.0, 0.0, 0.0);
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
      if (l < s) { s_red[l] += s_red[l + s]; }
      workgroupBarrier();
    }
    sa = sc / max(s_red[0].x, 1e-9);
    workgroupBarrier();
  }
  // Write: spend energy, deposit it into the field along the aim.
  var wdep = 0.0;   // what lane c wrote this tick (for --recoil)
  let weff = select(p.write_eff, 1.0, CONSERVE);
  let wscale = select(wamt, wgate * wgate * wamt, WRITE_SMOOTH) * cpl_write(i);
  let do_write = WRITE_SMOOTH || wgate > 0.5 || WRITE_FORCE;
  if ((WRITE_SMOOTH || wgate > 0.5) && p.signed_writes != 0.0 && p.signals == 0u) {
    let amt = min(wscale * p.write_max, max(e, 0.0));
    e -= amt;
    if (sa > 0.0) {
      let dep = sa * amt * weff;
      if (dep > 1e-6) { if (WRITE_TRAIL != 0.0) { wacc += fx(dep); } else { dacc += fx(dep); } wdep = dep; }
    } else {
      let rem = min(-sa * amt, val * 0.5);
      if (rem > 1e-6) {
        if (WRITE_BILINEAR) { atomicAdd(&delta[ci * F + c], fx(-rem)); } else { dacc += fx(-rem); }
        wdep = -rem;
        atomicAdd(&stats[12], u32(rem * 100000.0));
      }
    }
    if (l == 0u) { atomicAdd(&stats[6], u32(amt * 100000.0)); }
  } else if (do_write) {
    if (p.signals != 0u && WRITE_ALL) {
      workgroupBarrier();
      s_red[l] = vec4f(select(aim, 0.0, sig), 0.0, 0.0, 0.0);
      workgroupBarrier();
      for (var s = 16u; s > 0u; s = s >> 1u) {
        if (l < s) { s_red[l] += s_red[l + s]; }
        workgroupBarrier();
      }
      let af = s_red[0].x;
      workgroupBarrier();
      let unit = af + (1.0 - af) * p.signal_cost;
      let amt = min(wscale * p.write_max, max(e, 0.0) / max(unit, 1e-6));
      e -= amt * unit;
      var dep = aim * amt;
      if (!sig) { dep *= weff; }
      if (MINERAL && c == MIN_CH) { dep = min(aim * amt, max(act[nslot(i)] + nut_in + nut_sh, 0.0)); }
      if (dep > 1e-6) { if (WRITE_TRAIL != 0.0) { wacc += fx(dep); } else { dacc += fx(dep); } wdep = dep; }
      if (l == 0u) { atomicAdd(&stats[6], u32(amt * af * 100000.0)); }
    } else if (p.signals != 0u) {
      // Signals carry information, not energy: writing them costs a small fraction.
      let amt = min(wscale * p.write_max, max(e, 0.0) / max(p.signal_cost, 1e-6));
      e -= amt * p.signal_cost;
      if (sig && select(aim * amt > 1e-6, abs(aim * amt) > 1e-6, SIGNED_SIG || SIG_WAVE > 0.0)) {
        let sdep = aim * amt;
        if (WRITE_TRAIL != 0.0) { wacc += fx(sdep); } else { dacc += fx(sdep); }
        wdep = sdep;
      }
      if (l == 0u) { atomicAdd(&stats[6], u32(amt * 100000.0)); }
    } else if (AIM_SIGNED) {
      var amt = min(wscale * p.write_max, max(e, 0.0));
      if (WRITE_FRAC) { amt = wscale * p.write_max * max(e, 0.0); }
      let dig_amt = select(0.0, 0.5 * amt, think);
      let dep_amt = 0.5 * amt;
      e -= dep_amt + dig_amt;
      let dep = aim * dep_amt * weff;
      if (dep > 1e-6) { if (WRITE_TRAIL != 0.0) { wacc += fx(dep); } else { dacc += fx(dep); } wdep = dep; }
      let rem = min(dig_aim * dig_amt, max(val, 0.0) * 0.5);
      if (rem > 1e-6) { if (WRITE_BILINEAR) { atomicAdd(&delta[ci * F + c], fx(-rem)); } else { dacc += fx(-rem); } wdep -= rem; atomicAdd(&stats[12], u32(rem * 100000.0)); }
      if (l == 0u) { atomicAdd(&stats[6], u32((dep_amt + dig_amt) * 100000.0)); }
    } else {
      var amt = min(wscale * p.write_max, max(e, 0.0));
      if (WRITE_FRAC) { amt = wscale * p.write_max * max(e, 0.0); }
      if (amt > 1e-6) {
        e -= amt;
        var dep = aim * amt * weff;
        if (MINERAL && c == MIN_CH) { dep = min(aim * amt, max(act[nslot(i)] + nut_in + nut_sh, 0.0)); }
        if (dep > 1e-6) { if (WRITE_TRAIL != 0.0) { wacc += fx(dep); } else { dacc += fx(dep); } wdep = dep; }
        if (l == 0u) { atomicAdd(&stats[6], u32(amt * 100000.0)); }
      }
    }
  }
  if (MINERAL && N_LEAK > 0.0 && c == MIN_CH) {
    let lk = N_LEAK * max(act[nslot(i)] + nut_in + nut_sh - wdep, 0.0);
    if (lk > 1e-7) { dacc += fx(lk); wdep += lk; }
  }
  var nut_out = 0.0;
  if (MINERAL) {
    workgroupBarrier();
    if (c == MIN_CH) { s_nut = wdep; }
    workgroupBarrier();
    nut_out = s_nut;
    workgroupBarrier();
  }
  if (RECOIL) {
    var rp = vec2f(0.0);
    let gl = length(vec2f(gx, gy));
    if (AIM_SIGNED) {
      if (abs(wdep) > 0.0 && gl > 1e-12) {
        rp = -select(pv.x, pv.y, odd) * (vec2f(gx, gy) / gl) * tanh(wdep * p.push_scale * 5.0 * RECOIL_K);
      }
    } else if (abs(wdep) > 0.0 && gl > 1e-12) {
      rp = -select(pv.x, pv.y, odd) * (vec2f(gx, gy) / gl) * tanh(wdep * p.push_scale * 5.0 * RECOIL_K);
    }
    workgroupBarrier();
    s_red[l] = vec4f(rp, 0.0, 0.0);
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
      if (l < s) { s_red[l] += s_red[l + s]; }
      workgroupBarrier();
    }
    acc += s_red[0].xy;
    workgroupBarrier();
  }
  // Move: only the field moves a particle. (Every lane computes the same
  // motion and energy; lane 0 alone stores them.)
  // Cohesion: a heritable pull up (or push down) the gradient of last tick's head count.
  if (p.cohere != 0.0) {
    let tr3 = unpack2x16float(gw(i, OFF_TRAIT + 3u));
    let k = p.cohere * (p.cohere_bias + clamp(tr3.x, -2.0, 2.0));
    if (STERIC_BLUR > 0.0) {
      let r = max(p.cohere_r, 2.0);
      let r7 = r * 0.70710678;
      var hx = 0.0;
      var hy = 0.0;
      if (KIN_COHERE > 0.0) {
        let c1 = cos(kin_hue); let s1 = sin(kin_hue);
        let c2 = cos(2.0 * kin_hue); let s2 = sin(2.0 * kin_hue);
        hx = (sample_kin(g + vec2f(r, 0.0), c1, s1, c2, s2) - sample_kin(g - vec2f(r, 0.0), c1, s1, c2, s2))
           + 0.70710678 * (sample_kin(g + vec2f(r7, r7), c1, s1, c2, s2) - sample_kin(g - vec2f(r7, r7), c1, s1, c2, s2)
                         + sample_kin(g + vec2f(r7, -r7), c1, s1, c2, s2) - sample_kin(g - vec2f(r7, -r7), c1, s1, c2, s2));
        hy = (sample_kin(g + vec2f(0.0, r), c1, s1, c2, s2) - sample_kin(g - vec2f(0.0, r), c1, s1, c2, s2))
           + 0.70710678 * (sample_kin(g + vec2f(r7, r7), c1, s1, c2, s2) - sample_kin(g - vec2f(r7, r7), c1, s1, c2, s2)
                         - sample_kin(g + vec2f(r7, -r7), c1, s1, c2, s2) + sample_kin(g - vec2f(r7, -r7), c1, s1, c2, s2));
      } else {
        hx = (sample_hc(g + vec2f(r, 0.0)) - sample_hc(g - vec2f(r, 0.0)))
           + 0.70710678 * (sample_hc(g + vec2f(r7, r7)) - sample_hc(g - vec2f(r7, r7))
                         + sample_hc(g + vec2f(r7, -r7)) - sample_hc(g - vec2f(r7, -r7)));
        hy = (sample_hc(g + vec2f(0.0, r)) - sample_hc(g - vec2f(0.0, r)))
           + 0.70710678 * (sample_hc(g + vec2f(r7, r7)) - sample_hc(g - vec2f(r7, r7))
                         - sample_hc(g + vec2f(r7, -r7)) + sample_hc(g - vec2f(r7, -r7)));
      }
      let cg = vec2f(hx, hy) / (4.0 * r);
      acc += k * cg / (0.25 + length(cg));
    } else {
      let hc0 = p.res * p.res * F;
      let cr = i32(max(p.cohere_r, 1.0));
      let hx = field[hc0 + cidx(gi.x + cr, gi.y)] - field[hc0 + cidx(gi.x - cr, gi.y)];
      let hy = field[hc0 + cidx(gi.x, gi.y + cr)] - field[hc0 + cidx(gi.x, gi.y - cr)];
      acc += k * clamp(vec2f(hx, hy) / (crowd + 2.0), vec2f(-1.0), vec2f(1.0));
    }
  }
  // Steric repulsion (--steric): a fixed, non-heritable push down the gradient of last tick's head count,
  // averaged over STERIC_R squares, saturating. Gives bodies a packing density and a length scale.
  if (STERIC > 0.0) {
    if (STERIC_BLUR > 0.0) {
      let r = max(f32(STERIC_R), 1.0);
      let r7 = r * 0.70710678;
      let rho = sample_hc(g);
      let sx = (sample_hc(g + vec2f(r, 0.0)) - sample_hc(g - vec2f(r, 0.0)))
             + 0.70710678 * (sample_hc(g + vec2f(r7, r7)) - sample_hc(g - vec2f(r7, r7))
                           + sample_hc(g + vec2f(r7, -r7)) - sample_hc(g - vec2f(r7, -r7)));
      let sy = (sample_hc(g + vec2f(0.0, r)) - sample_hc(g - vec2f(0.0, r)))
             + 0.70710678 * (sample_hc(g + vec2f(r7, r7)) - sample_hc(g - vec2f(r7, r7))
                           - sample_hc(g + vec2f(r7, -r7)) + sample_hc(g - vec2f(r7, -r7)));
      let sg = vec2f(sx, sy) / (4.0 * r);
      let excess = max(rho - 0.8, 0.0);
      acc -= STERIC * excess * sg / (1.0 + length(sg));
    } else {
      let hc0 = p.res * p.res * F;
      var sg = vec2f(0.0);
      for (var d = 1; d <= STERIC_R; d++) {
        sg.x += field[hc0 + cidx(gi.x + d, gi.y)] - field[hc0 + cidx(gi.x - d, gi.y)];
        sg.y += field[hc0 + cidx(gi.x, gi.y + d)] - field[hc0 + cidx(gi.x, gi.y - d)];
      }
      sg /= f32(2 * STERIC_R);
      acc -= STERIC * sg / (1.0 + length(sg));
    }
  }
  if (NN_MOTOR > 0.0) {
    workgroupBarrier();
    let ms = mslot(i);
    if (NN_MOTOR_BODY) {
      acc += NN_MOTOR * (act[ms] * hd + act[ms + 1u] * hp);
    } else {
      acc += NN_MOTOR * vec2f(act[ms], act[ms + 1u]);
    }
  }
  if (WAKE_ALIGN > 0.0) {
    let cells = p.res * p.res;
    let wm = sample_plane(g, WAKE_OFF + 2u * cells);
    if (wm > 0.1) {
      let u_fl = vec2f(sample_plane(g, WAKE_OFF), sample_plane(g, WAKE_OFF + cells)) / (wm + 0.5);
      let ulen = length(u_fl);
      acc += WAKE_ALIGN * (u_fl - pt.vel) * tanh(ulen * 2.0);
    }
  }
  let al = length(acc);
  if (PUSH_LIN > 0.0 || PUSH_FREE > 0.0 || PUSH_BASIN > 0.0) {
    if (al > 1e-9) { acc *= ACC_CAP * tanh(al / ACC_CAP) / al; }
  } else if (al > 1.0) {
    acc /= al;
  }
  let nz = vec2f(rnd(i * 31u + p.tick * 977u) - 0.5, rnd(i * 57u + p.tick * 1693u + 11u) - 0.5);
  let tr2 = unpack2x16float(gw(i, OFF_TRAIT + 2u));
  let damp = clamp(p.damping * exp2(clamp(tr2.x, -3.0, 3.0) * p.phys), 0.01, 0.95);
  var mg = p.move_gain * exp2(clamp(tr2.y, -3.0, 3.0) * p.phys) * tempo(i);
  if (JAM > 0.0) {
    let jg = vec2i(round(g));
    let rho = field[p.res * p.res * F + cidx(jg.x, jg.y)];
    mg /= 1.0 + rho / JAM;
  }
  if (E_MOVE > 0.0) {
    let ef = clamp(e / p.div_min, 0.0, 1.0);
    let fl = select(E_MOVE, 0.03, E_MOVE >= 1.0);
    mg *= fl + (1.0 - fl) * ef * ef;
  }
  var v = pt.vel * (1.0 - damp) + acc * mg + nz * p.noise;
  let sp = length(v);
  if (sp > p.max_speed) { v *= p.max_speed / sp; }
  var pos = pt.pos + v * p.cell;
  // --drift: the share of the --flow current that also carries the cells (0 = they hold still in it)
  if (DRIFT != 0.0) { pos += vec2f(FLOW_X, FLOW_Y) * DRIFT * p.cell; }
  if (WRAP_POS) {
    if (pos.x >= 1.0) { pos.x -= 2.0; }
    if (pos.x < -1.0) { pos.x += 2.0; }
    if (pos.y >= 1.0) { pos.y -= 2.0; }
    if (pos.y < -1.0) { pos.y += 2.0; }
  } else {
    let lim = 1.0 - p.cell;
    if (pos.x > lim) { pos.x = lim; v.x = -abs(v.x); }
    if (pos.x < -lim) { pos.x = -lim; v.x = abs(v.x); }
    if (pos.y > lim) { pos.y = lim; v.y = -abs(v.y); }
    if (pos.y < -lim) { pos.y = -lim; v.y = abs(v.y); }
  }

  // Living costs: a base rate, more for a bigger brain, more for moving fast.
  var cost = p.upkeep * tempo(i) + p.brain_cost * f32(units) * select(1.0, f32(max(p.think_every, 1u)) / f32(think_t(i)), CLOCK) + p.move_cost * dot(v, v);
  if (COST_COUPLING > 0.0) {
    // heritable coupling machinery maintenance: stronger absorption/push coupling costs energy every tick
    cost += COST_COUPLING * (max(cpl_abs(i) - 1.0, 0.0) + max(cpl_push(i) - 1.0, 0.0));
  }
  if (GATE_COST > 0.0 && p.absorb_ctl != 0.0) {
    workgroupBarrier();
    s_red[l] = vec4f(ag, 0.0, 0.0, 0.0);
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
      if (l < s) { s_red[l] += s_red[l + s]; }
      workgroupBarrier();
    }
    cost += GATE_COST * s_red[0].x;
    workgroupBarrier();
  }
  // --store-leak k: holding energy costs energy (a fraction k of the store per tick, like heat loss), so hoarding
  // has a price. Under --conserve it goes back to the field, where decay is the sink.
  if (STORE_LEAK > 0.0) { cost += STORE_LEAK * max(e, 0.0); }
  // --sense-cost: every input held costs energy (Fraser: "everything costs energy")
  if (SENSE_MUT > 0.0 && SENSE_COST > 0.0) { cost += SENSE_COST * f32(senses_held(i)); }
  // --div-reg: common genome kinds live dearer (negative frequency dependence)
  if (DIV_REG > 0.0) { let dk = dreg_kind(i); cost *= p.dreg[dk / 4u][dk % 4u]; }
  e -= cost;
  var extra = 0.0;
  if (LADDER != 1.0) { extra = cost * (ladder_mult(pt.pos.x) - 1.0); e -= extra; }
  // Everything spent goes back into the field (a share of it), along the aim:
  // every living cell is a source that others can eat, follow or avoid.
  // waste_mode 1: waste is what the cell cannot use: it goes to the channels that
  // are worst for it (softmax of -energy value), so only other chemistries can eat it.
  var wdir = aim;
  if (sig) { wdir = 0.0; }   // waste and spills are energy: food channels only
  if (CONSERVE_2ND && waste_mode == 0u) {
    // 2nd-Law Thermodynamics (--conserve 2): metabolic exhaust cannot be recycled straight back
    // into the cell's own positive-evc food channels. Mask NN aim to eligible non-food channels
    // with unbypassable fallbacks (masked aim -> uniform non-food -> lowest-evc softmax) so
    // sum(wdir) == 1.0 ALWAYS (1st Law exact) and underflow cannot bypass evc <= 0.
    let elig = !sig && !(MINERAL && c == MIN_CH);
    let neg_ok = select(0.0, 1.0, elig && evc <= 0.0);
    let w_raw = select(0.0, max(wdir, 0.0), elig && evc <= 0.0);
    let low_w = select(0.0, exp(-clamp(evc, -1.0, 1.0) * 4.0), elig);
    workgroupBarrier();
    s_red[l] = vec4f(w_raw, neg_ok, low_w, 0.0);
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
      if (l < s) { s_red[l] += s_red[l + s]; }
      workgroupBarrier();
    }
    if (s_red[0].x > 1e-9) {
      wdir = w_raw / s_red[0].x;
    } else if (s_red[0].y > 0.5) {
      wdir = neg_ok / s_red[0].y;
    } else {
      wdir = low_w / max(s_red[0].z, 1e-9);
    }
    workgroupBarrier();
  }
  if (waste_mode == 1u || waste_mode == 2u) {
    workgroupBarrier();
    let wx = select(exp(-p.aim_gain * evc), 0.0, sig);
    s_red[l] = vec4f(wx, 0.0, 0.0, 0.0);
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
      if (l < s) { s_red[l] += s_red[l + s]; }
      workgroupBarrier();
    }
    wdir = wx / s_red[0].x;
  }
  if (MINERAL) {
    let m_elig = !sig && c != MIN_CH;
    if (!m_elig) { wdir = 0.0; }
    workgroupBarrier();
    s_red[l] = vec4f(wdir, select(0.0, 1.0, m_elig), 0.0, 0.0);
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
      if (l < s) { s_red[l] += s_red[l + s]; }
      workgroupBarrier();
    }
    if (s_red[0].x > 1e-9) {
      wdir /= s_red[0].x;
    } else if (s_red[0].y > 0.5) {
      wdir = select(0.0, 1.0 / s_red[0].y, m_elig);
    }
    workgroupBarrier();
  }
  if (!CONSERVE_2ND && waste_mode == 0u && !MINERAL && CORPSE > 0.0 && CORPSE_AIM) {
    // Guarantee sum(wdir) == 1.0 for 1st-Law CORPSE_AIM release even if signals > 0 or aim == 0 on tick 0.
    let w_elig = !sig;
    let w_pos = select(0.0, max(wdir, 0.0), w_elig);
    workgroupBarrier();
    s_red[l] = vec4f(w_pos, select(0.0, 1.0, w_elig), 0.0, 0.0);
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
      if (l < s) { s_red[l] += s_red[l + s]; }
      workgroupBarrier();
    }
    if (s_red[0].x > 1e-9) {
      wdir = w_pos / s_red[0].x;
    } else if (s_red[0].y > 0.5) {
      wdir = select(0.0, 1.0 / s_red[0].y, w_elig);
    }
    workgroupBarrier();
  }
  // ws: this tick's waste amount (the same in every lane); each lane releases wdir * ws on its channel.
  var ws = cost * p.excrete + bal_lost * BAL_PASS;
  if (CONSERVE) {
    // and (alive) whatever the energy cap clips off
    var clip = 0.0;
    if (!NO_ECAP && e > 0.0) { clip = max(e - p.div_min * 8.0, 0.0); }
    var spent = cost + bal_lost * BAL_PASS + cons_loss + pred_loss + clip;
    // --strict-energy: a cell killed below zero (a big poison dose in a rich field) can't release energy it never had
    if (LADDER != 1.0) {
      let due = spent + extra;
      let had = select(due, max(due + min(e, 0.0), 0.0), STRICT_ENERGY) / max(due, 1e-12);
      spent *= had;
      extra *= had;
      if (RECYCLE && l == 0u) { atomicAdd(&delta[RECYCLE_OFF + 4u], fx(extra)); }
    } else if (STRICT_ENERGY) { spent = max(spent + min(e, 0.0), 0.0); }
    ws = spent;
    // Dissipative 2nd-Law exhaust (--conserve 2 with --excrete in (0, 1)):
    // fraction p.excrete returns to non-food channels; (1 - p.excrete) dissipates as radiative heat.
    if (CONSERVE_2ND && p.excrete > 0.0 && p.excrete < 1.0) {
      ws *= p.excrete;
    }
    // --recycle-waste W: a share W of what a cell spends goes to the pool (back as sunlight at the suns), not to its square
    if (RECYCLE && RECYCLE_WASTE > 0.0) {
      ws *= 1.0 - RECYCLE_WASTE;
      if (l == 0u) { atomicAdd(&delta[RECYCLE_OFF + 4u], fx(spent * RECYCLE_WASTE)); }
    }
  }
  // --poop: hold the waste in the gut; drop it all as one lump behind the cell when the gut is full.
  var gut = 0.0;
  var pdir = wdir;
  if (POOP > 0.0) {
    if (POOP_CH >= 0) { pdir = select(0.0, 1.0, i32(c) == POOP_CH); }
    if (pt.age > 0u) { gut = act[GUT_OFF + i]; }   // a newborn's slot may hold a dead cell's gut
    workgroupBarrier();
    gut += ws;
    ws = 0.0;
    if (gut >= POOP) {
      let sp = length(v);
      var back = vec2f(0.0);
      if (sp > 1e-6) { back = -v / sp * POOP_DIST; }
      let lump = pdir * gut;
      if (lump > 1e-7) { flush_delta(grid_of(pos) + back, c, fx(lump)); }
      if (l == 0u) { atomicAdd(&stats[50], 1u); }
      gut = 0.0;
    }
  }
  let waste = wdir * ws;
  if (waste > 1e-7) {
    if (WASTE_TRAIL != 0.0) {
      let wsp = length(v);
      var woff = vec2f(0.0);
      if (wsp > 1e-5) { woff = -v / wsp * (WASTE_TRAIL * tanh(wsp * 3.0)); }
      flush_delta(grid_of(pos) + woff, c, fx(waste));
    } else {
      dacc += fx(waste);
    }
  }
  pt.age += 1u;
  var old = p.lifespan > 0u && pt.age > p.lifespan;
  if (AGE_DEATH && g_dk < AGE_DEATH_AT) { old = true; }
  // Extrinsic mortality: a fixed per-tick death chance no genome can evolve away (keeps generations turning over).
  if (CULL > 0.0 && rnd(i * 0x632BE5ABu ^ p.tick * 0x9E3779B9u ^ p.seed * 0x7FEB352Du) < CULL) { old = true; }
  if (e <= 0.0 || old) {
    // What a dying cell still holds spills into the field along its aim.
    // (--conserve with --corpse: the corpse already holds what was left, so no spill as well)
    var left = max(e, 0.0);
    if (CONSERVE && !NO_ECAP) { left = min(left, p.div_min * 8.0); }   // the clipped rest already went out as waste
    let sfrac = select(1.0, p.excrete, CONSERVE_2ND && p.excrete > 0.0 && p.excrete < 1.0);
    if (CORPSE > 0.0 && CORPSE_AIM) {
      // 1st-Law structural biomass (--corpse-ch -2): CORPSE paid by parent at division returns along
      // the dying cell's chemical signature wdir on ANY death (including lysis at e <= 0).
      let cspill = wdir * (CORPSE + left * sfrac * weff);
      if (cspill > 1e-6) { dacc += fx(cspill); }
    } else {
      let spill = select(wdir * left * weff * sfrac, 0.0, CONSERVE && CORPSE > 0.0);
      if (spill > 1e-6) { dacc += fx(spill); }
      if (CORPSE > 0.0 && c == CORPSE_CH) { dacc += fx(CORPSE + select(0.0, left, CONSERVE)); }
    }
    if (POOP > 0.0 && pdir * gut > 1e-7) { dacc += fx(pdir * gut); }   // the gut spills where it dies
    if (MINERAL && c == MIN_CH) { dacc += fx(max(act[nslot(i)] + nut_in + nut_sh - nut_out, 0.0)); }
    flush_delta(g, c, dacc);
    flush_trail(g, pt.vel, c, wacc);
    if (l != 0u) { return; }
    pt.alive = 0u;
    pt.age = 0u;
    pt.energy = 0.0;
    particles[i] = pt;
    atomicAdd(&stats[2], 1u);
    if (FREEZE_PARITY && (i & 1u) == 1u) { atomicAdd(&stats[35], 1u); }
    return;
  }
  flush_delta(g, c, dacc);
  flush_trail(g, pt.vel, c, wacc);
  if (l != 0u) { return; }
  if (POOP > 0.0) { act[GUT_OFF + i] = gut; }
  if (MINERAL) {
    let ns = nslot(i);
    act[ns] = max(act[ns] + nut_in + nut_sh - nut_out, 0.0);
    act[ns + 1u] = mix(act[ns + 1u], nut_in, 0.01);
  }
  if (NO_ECAP) { pt.energy = e; } else { pt.energy = min(e, p.div_min * 8.0); }
  pt.pos = pos;
  // jitter: turning angle between last tick's velocity and this one (moving cells only)
  let s0 = length(pt.vel);
  let s1 = length(v);
  if (s0 > 0.02 && s1 > 0.02) {
    let ct = clamp(dot(pt.vel, v) / (s0 * s1), -1.0, 1.0);
    atomicAdd(&stats[27], u32(acos(ct) * 572.9578));
    atomicAdd(&stats[28], 1u);
    // azimuth axis-alignment: cos(4*theta) = +1 along 0/90-degree axes, -1 along diagonals; stored (cos4+1)/2
    let c2a = v.x * v.x - v.y * v.y;
    let s2a = 2.0 * v.x * v.y;
    let r2a = max(s1 * s1, 1e-12);
    let c4a = (c2a * c2a - s2a * s2a) / (r2a * r2a);
    atomicAdd(&stats[62], u32(clamp(c4a * 0.5 + 0.5, 0.0, 1.0) * 10000.0));
  }
  pt.vel = v;
  particles[i] = pt;

  if (SLOT_START != 0u && !(pt.energy < p.div_min)) {
    atomicStore(&jobs[SLOT_START + i], CHECK_DIVISION);
  }
  atomicAdd(&stats[0], 1u);
  atomicAdd(&stats[4], u32(clamp(pt.energy, 0.0, 40.0) * 100.0));
  atomicAdd(&stats[5], units);
  {
    // brain parameters (weights + biases actually used), /16 so 3M cells fit a u32
    var nin = NIN;
    if (SENSE_MUT > 0.0) { let sh = senses_held(i); nin = sh + 1u; atomicAdd(&stats[52], sh); }
    var top = h_act;
    if (RES_LAYERS) {
      top = max(h_act, max(n2, n3));
    } else {
      if (n2 > 0u) { top = n2; }
      if (n3 > 0u) { top = n3; }
    }
    let prm = h_act * (nin + h_act) + n2 * (h_act + n2 + 1u) + n3 * (n2 + n3 + 1u) + (top + 1u) * (NOUT + select(0u, F, p.absorb_ctl != 0.0));
    atomicAdd(&stats[53], prm / 16u);
  }
  if (DIV_REG > 0.0) { atomicAdd(&stats[64u + dreg_kind(i)], 1u); }
  if (CLOCK) { atomicAdd(&stats[36u + u32(round(log2(f32(think_t(i)))))], 1u); }
  if (TEMPO > 0.0) { atomicAdd(&stats[41u + u32(clamp(floor((log2(tempo(i)) / TEMPO + 1.0) * 2.5), 0.0, 4.0))], 1u); }
  if (PLAST > 0.0) { atomicAdd(&stats[46u + u32(clamp(ceil(eta_of(i) / PLAST * 3.0), 0.0, 3.0))], 1u); }
  atomicAdd(&stats[7], u32(sp * 100.0));
  {
    // speed distribution (grid squares/tick) over all alive cells: bins 54..60, fast(>0.02) count 61, |acc| 63
    let spd = length(v);
    var sb = 0u;
    if (spd >= 0.005) { sb = 1u; }
    if (spd >= 0.01) { sb = 2u; }
    if (spd >= 0.02) { sb = 3u; }
    if (spd >= 0.04) { sb = 4u; }
    if (spd >= 0.08) { sb = 5u; }
    if (spd >= 0.16) { sb = 6u; }
    atomicAdd(&stats[54u + sb], 1u);
    if (spd > 0.02) { atomicAdd(&stats[61], 1u); }
    atomicAdd(&stats[63], u32(min(length(acc), 1.0) * 10000.0));
  }
  atomicAdd(&stats[8], u32(clamp(gain, 0.0, 1.0) * 100000.0));
  atomicAdd(&stats[9], u32(range * 100.0));
  atomicAdd(&stats[10], u32(clamp(tr1.x, 0.0, 8.0) * 100.0));
  atomicAdd(&stats[11], u32(act[i * ACT] * 100.0));
}

// --- divide ---------------------------------------------------------------------
fn flush_nonfood_energy(slot: u32, gq: vec2f, total: f32) {
  let nf = F - p.signals;
  var raw_ev: array<f32, 32>;
  var mean_ev = 0.0;
  for (var w = 0u; w < 16u; w++) {
    let pair = unpack2x16float(gw(slot, OFF_CHEM + w));
    let e0 = clamp(pair.x, -1.0, 1.0);
    let e1 = clamp(pair.y, -1.0, 1.0);
    raw_ev[w * 2u] = e0;
    raw_ev[w * 2u + 1u] = e1;
    mean_ev += e0 + e1;
  }
  mean_ev /= f32(F);
  let thresh = select(select(0.0, 0.20, p.ev_norm == 3u), mean_ev, p.ev_norm == 1u || p.ev_norm == 2u);
  var ws = 0.0;
  var ns = 0.0;
  var ls = 0.0;
  for (var cc = 0u; cc < nf; cc++) {
    if (MINERAL && cc == MIN_CH) { continue; }
    if (raw_ev[cc] <= thresh) {
      ws += max(act[slot * ACT + 4u + cc], 0.0);
      ns += 1.0;
    }
    ls += exp(-clamp(raw_ev[cc] - thresh, -1.0, 1.0) * 4.0);
  }
  for (var cc = 0u; cc < nf; cc++) {
    if (MINERAL && cc == MIN_CH) { continue; }
    var w = 0.0;
    if (ws > 1e-9) {
      if (raw_ev[cc] <= thresh) { w = max(act[slot * ACT + 4u + cc], 0.0) / ws; }
    } else if (ns > 0.5) {
      if (raw_ev[cc] <= thresh) { w = 1.0 / ns; }
    } else {
      w = exp(-clamp(raw_ev[cc] - thresh, -1.0, 1.0) * 4.0) / max(ls, 1e-9);
    }
    if (w > 0.0) { flush_delta(gq, cc, fx(total * w)); }
  }
}

fn mutate_r(v: f32, key: u32, rate: f32, sigma: f32) -> f32 {
  if (rnd(key) >= rate) { return v; }
  let m = rnd(pcg(key)) + rnd(pcg(key ^ 0x1234567u)) - 1.0;
  return clamp(v + m * sigma, -8.0, 8.0);
}

fn mutate(v: f32, key: u32, sigma: f32) -> f32 {
  return mutate_r(v, key, p.mut_rate, sigma);
}

@compute @workgroup_size(64)
fn free_collect(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.n) { return; }
  if (SPAWN_RESERVE > 0u && i >= p.n - min(SPAWN_RESERVE, p.n)) { return; }
  let pt = particles[i];
  if (pt.alive == 0u) {
    let idx = atomicAdd(&jobs[FREE_OFF], 1u);
    atomicStore(&jobs[FREE_OFF + 2u + idx], i);
  } else if (DIV_LOCAL > 0.0 && pt.age >= 10u && (i & 1u) != (p.tick & 1u)) {
    // Register the weakest live candidate per grid square (higher key = lower energy; 0u = empty).
    // Victims have (i + tick) odd while parents have (i + tick) even, preventing races AND
    // staying compatible with even think_t(i) (including think_every=2 and --clock 1).
    let gi = vec2i(round(grid_of(pt.pos)));
    let eq = u32(clamp(pt.energy * 64.0, 0.0, 511.0));
    let key = ((511u - eq) << 23u) | (i + 1u);
    atomicMax(&jobs[LOCAL_OFF + cidx(gi.x, gi.y)], key);
  }
}

@compute @workgroup_size(64)
fn divide(@builtin(global_invocation_id) gid: vec3u) {
  var i = gid.x;
  if (i >= p.n) { return; }
  if (SLOT_START != 0u && atomicLoad(&jobs[SLOT_START + i]) != CHECK_DIVISION) { return; }
  if (DIV_FREE) {
    let perm = pcg(p.tick ^ (p.seed * 0x9E3779B9u)) % p.n;
    i = (i + perm) % p.n;
  }
  var pt = particles[i];
  // age 0 = dead or born this tick (its genome may be mid-copy).
  if (pt.alive == 0u || pt.age == 0u) { return; }
  if (DIV_LOCAL > 0.0 && (i & 1u) != (p.tick & 1u)) { return; }
  if (((p.tick + i) % think_t(i)) != 0u) { return; }
  if (act[i * ACT] < 0.5 || pt.energy < p.div_min * clamp(1.0 / tempo(i), 0.5, 2.0)) { return; }
  if (MINERAL && act[nslot(i)] < N_DIV) { return; }
  let gi_p = vec2i(round(grid_of(pt.pos)));
  let crowded = p.crowd_max > 0.0 && field[p.res * p.res * F + cidx(gi_p.x, gi_p.y)] >= p.crowd_max;
  var child: u32;
  var q: f32;
  var e: f32;
  var replaced = false;
  if (DIV_FREE) {
    let tr1 = unpack2x16float(gw(i, OFF_TRAIT + 1u));
    q = clamp(tr1.x, 0.0, 8.0);
    e = pt.energy - p.div_cost - p.fid_cost * q - CORPSE;
    if (e <= 0.0) { return; }
    var got_free = false;
    if (!crowded) {
      let fslot = atomicAdd(&jobs[FREE_OFF + 1u], 1u);
      if (fslot < atomicLoad(&jobs[FREE_OFF])) {
        child = atomicLoad(&jobs[FREE_OFF + 2u + fslot]);
        got_free = true;
      }
    }
    if (!got_free) {
      if (DIV_LOCAL <= 0.0) { return; }
      // Local Moran replacement: claim the weakest candidate in the 3x3 neighborhood with energy < pt.energy * DIV_LOCAL.
      var best_key = 0u;
      var best_ci = 0u;
      let res_i = i32(p.res);
      for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
          let nx = gi_p.x + dx;
          let ny = gi_p.y + dy;
          if (!WRAP_POS && (nx < 0 || nx >= res_i || ny < 0 || ny >= res_i)) { continue; }
          let nci = cidx(nx, ny);
          let k = atomicLoad(&jobs[LOCAL_OFF + nci]);
          if (k > best_key) {
            let cand = (k & 0x7FFFFFu) - 1u;
            if (cand != i && particles[cand].energy < pt.energy * DIV_LOCAL) {
              best_key = k;
              best_ci = nci;
            }
          }
        }
      }
      if (best_key == 0u) { return; }
      let cas = atomicCompareExchangeWeak(&jobs[LOCAL_OFF + best_ci], best_key, 0u);
      if (!cas.exchanged) { return; }
      child = (best_key & 0x7FFFFFu) - 1u;
      replaced = true;
    }
  } else {
    if (crowded) { return; }
    var k = pcg(p.tick ^ (p.seed * 0x9E3779B9u)) % p.n;
    if (k == 0u) { k = 1u; }
    child = (i + k) % p.n;
    if (particles[child].alive != 0u) { return; }
    if (SPAWN_RESERVE > 0u && child >= p.n - min(SPAWN_RESERVE, p.n)) { return; }
    // Copy fidelity: mutation scale 2^-q, and q costs energy at every division.
    let tr1 = unpack2x16float(gw(i, OFF_TRAIT + 1u));
    q = clamp(tr1.x, 0.0, 8.0);
    e = pt.energy - p.div_cost - p.fid_cost * q - CORPSE;
    if (e <= 0.0) { return; }
  }
  // Room in this tick's job list? (16k divisions per tick; beyond that, wait a tick.)
  let jn = atomicAdd(&jobs[0], 1u);
  if (jn >= MAX_JOBS) { return; }
  if (replaced) {
    // Strictly conserve the displaced victim's remaining energy (and corpse/gut/mineral) into its square.
    let vpt = particles[child];
    let vgq = grid_of(vpt.pos);
    let nf = F - p.signals;
    var vleft = max(vpt.energy, 0.0);
    if (CONSERVE && !NO_ECAP) { vleft = min(vleft, p.div_min * 8.0); }
    if (CORPSE > 0.0 && CORPSE_AIM) {
      let dfrac = select(1.0, p.excrete, CONSERVE_2ND && p.excrete > 0.0 && p.excrete < 1.0);
      let ctot = CORPSE + vleft * dfrac;
      if (CONSERVE_2ND) {
        if (ctot > 1e-6) { flush_nonfood_energy(child, vgq, ctot); }
      } else {
        var wsum = 0.0;
        var nelig = 0.0;
        for (var cc = 0u; cc < nf; cc++) {
          if (MINERAL && cc == MIN_CH) { continue; }
          wsum += max(act[child * ACT + 4u + cc], 0.0);
          nelig += 1.0;
        }
        for (var cc = 0u; cc < nf; cc++) {
          if (MINERAL && cc == MIN_CH) { continue; }
          let w = select(1.0 / max(nelig, 1.0), max(act[child * ACT + 4u + cc], 0.0) / wsum, wsum > 1e-9);
          if (w > 0.0) { flush_delta(vgq, cc, fx(ctot * w)); }
        }
      }
    } else if (CORPSE > 0.0) {
      flush_delta(vgq, CORPSE_CH, fx(CORPSE + vleft));
    } else if (CONSERVE && vleft > 1e-6) {
      if (CONSERVE_2ND) {
        let dfrac = select(1.0, p.excrete, p.excrete > 0.0 && p.excrete < 1.0);
        if (vleft * dfrac > 1e-6) { flush_nonfood_energy(child, vgq, vleft * dfrac); }
      } else {
        flush_div_waste(vgq, vleft);
      }
    }
    if (POOP > 0.0) {
      let vgut = act[GUT_OFF + child];
      if (vgut > 1e-6) {
        if (POOP_CH >= 0) {
          flush_delta(vgq, u32(POOP_CH), fx(vgut));
        } else {
          let gper = fx(vgut / f32(nf));
          for (var cc = 0u; cc < nf; cc++) { flush_delta(vgq, cc, gper); }
        }
      }
      act[GUT_OFF + child] = 0.0;
    }
    if (MINERAL) {
      let vnut = max(act[nslot(child)], 0.0);
      if (vnut > 1e-6) { flush_delta(vgq, MIN_CH, fx(vnut)); }
    }
    atomicAdd(&stats[2], 1u);
    if (FREEZE_PARITY && (child & 1u) == 1u) { atomicAdd(&stats[35], 1u); }
  }
  let share = act[i * ACT + 1u];
  pt.energy = e * (1.0 - share);
  if (CONSERVE) {
    // the cost of dividing (and of copy fidelity) is spent into the field here
    let dcost = p.div_cost + p.fid_cost * q;
    let gq = grid_of(pt.pos);
    if (DIFF_MULTI && CORPSE > 0.0 && !CORPSE_AIM) {
      flush_delta(gq, CORPSE_CH, fx(dcost));
    } else if (CONSERVE_2ND) {
      let dfrac = select(1.0, p.excrete, p.excrete > 0.0 && p.excrete < 1.0);
      if (dcost * dfrac > 1e-6) { flush_nonfood_energy(i, gq, dcost * dfrac); }
    } else {
      flush_div_waste(gq, dcost);
    }
  }
  let sigma = p.mut_scale * exp2(-q);

  let r0 = pcg(i * 0x85EBCA6Bu ^ p.tick * 0xC2B2AE35u ^ p.seed);
  let ang = rnd(r0) * 6.2831853;
  var c: Particle;
  c.pos = pt.pos + vec2f(cos(ang), sin(ang)) * p.cell * 0.5;
  if (WRAP_POS) {
    if (c.pos.x >= 1.0) { c.pos.x -= 2.0; }
    if (c.pos.x < -1.0) { c.pos.x += 2.0; }
    if (c.pos.y >= 1.0) { c.pos.y -= 2.0; }
    if (c.pos.y < -1.0) { c.pos.y += 2.0; }
  }
  c.vel = pt.vel;
  c.energy = e * share;
  if (MINERAL) {
    let nl = act[nslot(i)] - N_DIV;
    act[nslot(i)] = nl * (1.0 - share);
    act[nslot(child)] = nl * share;
    act[nslot(child) + 1u] = act[nslot(i) + 1u];
  }
  c.age = 0u;
  c.alive = 1u;
  c.colour = pt.colour;
  particles[i] = pt;
  if (ASSAY_BASE != 0u) {
    atomicStore(&jobs[ASSAY_BASE + child], atomicLoad(&jobs[ASSAY_BASE + i]));
    if (TEST_DECISIONS) { atomicStore(&jobs[ASSAY_BASE + p.n + child], 0u); }
  }
  particles[child] = c;
  atomicAdd(&stats[1], 1u);
  if (FREEZE_PARITY && (i & 1u) == 1u) { atomicAdd(&stats[34], 1u); }
  let jb = 4u + jn * 4u;
  atomicStore(&jobs[jb], i);
  atomicStore(&jobs[jb + 1u], child);
  atomicStore(&jobs[jb + 2u], r0);
  atomicStore(&jobs[jb + 3u], bitcast<u32>(sigma));
}

// Copy (with mutation) the genomes of this tick's divisions: one 256-thread workgroup per job
// (looping if there are more jobs than workgroups), each thread a stride of words.
@compute @workgroup_size(256)
fn divide_copy(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u,
               @builtin(local_invocation_index) l: u32) {
  let n = min(atomicLoad(&jobs[0]), MAX_JOBS);
  for (var j = wid.x; j < n; j += nw.x) {
    let jb = 4u + j * 4u;
    let i = atomicLoad(&jobs[jb]);
    let child = atomicLoad(&jobs[jb + 1u]);
    let r0 = atomicLoad(&jobs[jb + 2u]);
    let sigma = bitcast<f32>(atomicLoad(&jobs[jb + 3u]));
    var mrate = p.mut_rate;
    if (FID_RATE > 0.0) {
      let q = clamp(unpack2x16float(gw(i, OFF_TRAIT + 1u)).x, 0.0, 8.0);
      mrate = p.mut_rate * exp2(-FID_RATE * q);
    }
    let mk = pcg(r0 ^ 0x6A09E667u);
    var mac = vec3u(0u);
    if (MACRO_P > 0.0 && rnd(mk) < MACRO_P) {
      let a = pcg(mk ^ 0x3C6EF372u) % N_FOOD;
      mac = vec3u(1u + (pcg(mk ^ 0xBB67AE85u) & 1u), a, (a + 1u + pcg(mk ^ 0xA54FF53Au) % (N_FOOD - 1u)) % N_FOOD);
      if (l == 0u) { atomicAdd(&stats[26], 1u); }
    }
    if (l == 0u) { set_random_key(child, 0u); }
    let dn = layer_sizes(i);
    var brain_scale = 1.0;
    if (MUT_DRAKE > 0.0) {
      var top_d = dn.x;
      if (RES_LAYERS) {
        top_d = max(dn.x, max(dn.y, dn.z));
      } else {
        if (dn.y > 0u) { top_d = dn.y; }
        if (dn.z > 0u) { top_d = dn.z; }
      }
      var n_act = f32(dn.x * (NIN + dn.x) + (NOUT + F) * (top_d + 1u));
      if (dn.y > 0u) { n_act += f32(dn.y * (dn.x + dn.y + 1u)); }
      if (dn.z > 0u) { n_act += f32(dn.z * (select(dn.y, max(dn.x, dn.y), RES_LAYERS) + dn.z + 1u)); }
      brain_scale = min(1.0, MUT_DRAKE / max(n_act, 1.0));
    }
    for (var w = l; w < GW; w += 256u) { copy_word(i, child, r0, sigma, mrate, brain_scale, w, mac, dn); }
    if (SOURCES && l < 4u) { act[p.n * ACT + child * 4u + l] = act[p.n * ACT + i * 4u + l]; }
    if (NN_MOTOR > 0.0 && l < 2u) { act[mslot(child) + l] = select(0.0, act[mslot(i) + l], INHERIT); }
    for (var k = l; k < NL * H; k += 256u) { hidden[child * NL * H + k] = select(0.0, hidden[i * NL * H + k], INHERIT); }
    if (l < ACT) { act[child * ACT + l] = select(act[i * ACT + l], 0.0, l == 0u); }
    if (PLAST > 0.0) { for (var k = l; k < PLW; k += 256u) { act[pl(child, k)] = 0.0; } }
  }
}

// Gene swap, after this tick's divisions: receivers pick their square's donor and queue a job.
@compute @workgroup_size(64)
fn hgt_pick(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.n) { return; }
  let pt = particles[i];
  if (pt.alive == 0u || pt.age == 0u) { return; }
  let h = hgt_role(i);
  if ((h & 1u) == 0u || rnd(pcg(h ^ 0x5bd1e995u)) >= HGT_P) { return; }
  let gi = vec2i(round(grid_of(pt.pos)));
  let key = atomicLoad(&jobs[HGT_DON + cidx(gi.x, gi.y)]);
  if (key == 0u) { return; }
  let d = (key & 0x3FFFFFu) - 1u;
  if (particles[d].alive == 0u || particles[d].age == 0u) { return; }
  let jn = atomicAdd(&jobs[1], 1u);
  if (jn >= MAX_HGT) { return; }
  let jb = HGT_JOBS + jn * 3u;
  atomicStore(&jobs[jb], i);
  atomicStore(&jobs[jb + 1u], d);
  atomicStore(&jobs[jb + 2u], u32(rnd(pcg(h ^ 0x27d4eb2fu)) * f32(GW - HGT_LEN + 1u)) % (GW - HGT_LEN + 1u));
  atomicAdd(&stats[16], 1u);
}

@compute @workgroup_size(256)
fn hgt_copy(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u,
            @builtin(local_invocation_index) l: u32) {
  let n = min(atomicLoad(&jobs[1]), MAX_HGT);
  for (var j = wid.x; j < n; j += nw.x) {
    let jb = HGT_JOBS + j * 3u;
    let r = atomicLoad(&jobs[jb]);
    let d = atomicLoad(&jobs[jb + 1u]);
    let s0 = atomicLoad(&jobs[jb + 2u]);
    if (l == 0u) { set_random_key(r, 0u); }
    for (var w = l; w < HGT_LEN; w += 256u) { gw_set(r, s0 + w, gw(d, s0 + w)); }
  }
}

// Net layer sizes of a genome: (layer 1, layer 2, layer 3), as the agents kernel reads them.
fn layer_sizes(s: u32) -> vec3u {
  let n1 = u32(clamp(unpack2x16float(gw(s, OFF_TRAIT)).y, 1.0, f32(H)));
  var n2 = 0u;
  var n3 = 0u;
  if (p.max_layers >= 2u) { n2 = u32(clamp(unpack2x16float(gw(s, OFF_T2)).x, 0.0, f32(H))); }
  if (p.max_layers >= 3u && n2 > 0u) { n3 = u32(clamp(unpack2x16float(gw(s, OFF_T2 + 1u)).x, 0.0, f32(H))); }
  return vec3u(n1, n2, n3);
}

// Merging, after this tick's divisions: the square's chosen receiver takes in the square's donor.
@compute @workgroup_size(64)
fn merge_pick(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.n) { return; }
  var pt = particles[i];
  if (pt.alive == 0u || pt.age == 0u) { return; }
  let gi = vec2i(round(grid_of(pt.pos)));
  let ci = cidx(gi.x, gi.y);
  let rk = atomicLoad(&jobs[HGT_DON + p.res * p.res + ci]);
  if (rk == 0u || (rk & 0x3FFFFFu) - 1u != i) { return; }
  let dk = atomicLoad(&jobs[HGT_DON + ci]);
  if (dk == 0u) { return; }
  let d = (dk & 0x3FFFFFu) - 1u;
  if (particles[d].alive == 0u || particles[d].age == 0u) { return; }
  let a = layer_sizes(i);
  let b = layer_sizes(d);
  if ((a.y > 0u) != (b.y > 0u) || (a.z > 0u) != (b.z > 0u)) { return; }
  let jn = atomicAdd(&jobs[2], 1u);
  if (jn >= MAX_MRG) { return; }
  atomicStore(&jobs[MRG_JOBS + jn * 2u], i);
  atomicStore(&jobs[MRG_JOBS + jn * 2u + 1u], d);
  pt.energy += max(particles[d].energy, 0.0) + select(0.0, CORPSE, CONSERVE && CORPSE > 0.0);
  if (POOP > 0.0) { act[GUT_OFF + i] += act[GUT_OFF + d]; act[GUT_OFF + d] = 0.0; }
  if (MINERAL) { act[nslot(i)] += act[nslot(d)]; act[nslot(d)] = 0.0; }
  particles[i] = pt;
  particles[d].alive = 0u;
  atomicAdd(&stats[17], 1u);
}

var<workgroup> s_mn: u32;
var<workgroup> s_nr: vec3u;     // receiver's layer sizes
var<workgroup> s_k: vec3u;      // donor units appended per layer
var<workgroup> s_cd: array<u32, 32>;  // 1 = channel c takes the donor's chemistry

// Receiver half h (0..63) of a row: weight to unit j of a layer where the receiver has n units and
// the donor's k units sit at n..n+k. Receiver rows get 0 from the donor's units.
fn mix_in(rv: f32, dv_at: f32, own: bool, j: u32, n: u32, k: u32) -> f32 {
  if (j >= n && j < n + k) { return select(0.0, dv_at, !own); }
  return select(0.0, rv, own && j < n);
}

@compute @workgroup_size(256)
fn merge_copy(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u,
              @builtin(local_invocation_index) l: u32) {
  if (l == 0u) { s_mn = min(atomicLoad(&jobs[2]), MAX_MRG); }
  let n = workgroupUniformLoad(&s_mn);
  for (var j = wid.x; j < n; j += nw.x) {
    let r = atomicLoad(&jobs[MRG_JOBS + j * 2u]);
    let d = atomicLoad(&jobs[MRG_JOBS + j * 2u + 1u]);
    if (l == 0u) {
      set_random_key(r, 0u);
      let a = layer_sizes(r);
      let b = layer_sizes(d);
      s_nr = a;
      s_k = min(b, vec3u(H) - a);
    }
    if (l < 32u) {
      let hr = 2u * OFF_CHEM + 64u + l;   // rate logit half of channel l
      s_cd[l] = select(0u, 1u, gh(d, hr) > gh(r, hr));
    }
    workgroupBarrier();
    let nr = s_nr;
    let k = s_k;
    // top layer (the one the output rows read)
    var nt = nr.x;
    var kt = k.x;
    if (RES_LAYERS) {
      if (nr.y > nt) { nt = nr.y; kt = k.y; }
      if (nr.z > nt) { nt = nr.z; kt = k.z; }
    } else {
      if (nr.y > 0u) { nt = nr.y; kt = k.y; }
      if (nr.z > 0u) { nt = nr.z; kt = k.z; }
    }
    for (var w = l; w < GW; w += 256u) {
      let rv = unpack2x16float(gw(r, w));
      var o = rv;
      if (w < OFF_W2) {
        // layer 1 rows: 100 inputs then H recurrent halves
        let u = w / L1W;
        let q = w - u * L1W;
        if (u < nr.x + k.x) {
          let own = u < nr.x;
          let du = u - select(nr.x, 0u, own);
          let dv = unpack2x16float(gw(d, du * L1W + q));
          var res = vec2f(0.0);
          for (var e = 0u; e < 2u; e++) {
            let x = 2u * q + e;
            if (x < NIN) {
              res[e] = select(dv[e], rv[e], own);
            } else {
              let jj = x - NIN;
              var dvj = 0.0;
              if (jj >= nr.x && jj < nr.x + k.x) { dvj = gh(d, 2u * (du * L1W) + NIN + jj - nr.x); }
              res[e] = mix_in(rv[e], dvj, own, jj, nr.x, k.x);
            }
          }
          o = res;
        }
      } else if (w < OFF_CHEM || (w >= OFF_ABS && w < OFF_SENSE) || (w >= OFF_BITE && w < OFF_SMASK)) {
        // output rows (split/share/writes/aim, absorb gates, bite): H top-layer weights + bias
        var base = OFF_W2;
        if (w >= OFF_ABS && w < OFF_SENSE) { base = OFF_ABS; }
        if (w >= OFF_BITE) { base = OFF_BITE; }
        let row = (w - base) / L2W;
        let q = w - base - row * L2W;
        let drow = base + row * L2W;
        if (q < H / 2u) {
          var res = vec2f(0.0);
          for (var e = 0u; e < 2u; e++) {
            let jj = 2u * q + e;
            if (jj >= nt && jj < nt + kt) { res[e] = gh(d, 2u * drow + jj - nt); }
            else { res[e] = select(0.0, rv[e], jj < nt); }
          }
          o = res;
        } else if (q == H / 2u) {
          o = vec2f(0.5 * (rv.x + unpack2x16float(gw(d, w)).x), rv.y);
        }
      } else if (w < OFF_TRAIT) {
        // chemistry: per channel, the faster-absorbing partner's (ev, push, rate)
        let dv = unpack2x16float(gw(d, w));
        let h0 = 2u * (w - OFF_CHEM);
        o = vec2f(select(rv.x, dv.x, s_cd[h0 % 32u] == 1u), select(rv.y, dv.y, s_cd[(h0 + 1u) % 32u] == 1u));
      } else if (w == OFF_TRAIT) {
        o = vec2f(rv.x, f32(nr.x + k.x) + 0.5);
      } else if (w >= OFF_L2 && w < OFF_T2) {
        // deeper layers: H halves from the layer below, H recurrent, bias
        var lay = OFF_L2;
        var nb = nr.x;
        var kb = k.x;
        var nl = nr.y;
        var kl = k.y;
        if (w >= OFF_L3) { lay = OFF_L3; nb = select(nr.y, max(nr.x, nr.y), RES_LAYERS); kb = select(k.y, max(k.x, k.y), RES_LAYERS); nl = nr.z; kl = k.z; }
        let u = (w - lay) / L2RW;
        let q = w - lay - u * L2RW;
        if (nl > 0u && u < nl + kl) {
          let own = u < nl;
          let du = u - select(nl, 0u, own);
          let drow = lay + du * L2RW;
          if (q < H) {
            var res = vec2f(0.0);
            for (var e = 0u; e < 2u; e++) {
              let x = 2u * q + e;
              var jj = x;
              var nn = nb;
              var kk = kb;
              if (x >= H) { jj = x - H; nn = nl; kk = kl; }
              var dvj = 0.0;
              if (jj >= nn && jj < nn + kk) { dvj = gh(d, 2u * drow + select(0u, H, x >= H) + jj - nn); }
              res[e] = mix_in(rv[e], dvj, own, jj, nn, kk);
            }
            o = res;
          } else if (q == H && !own) {
            o = vec2f(unpack2x16float(gw(d, drow + H)).x, rv.y);
          }
        }
      } else if (w == OFF_T2) {
        if (nr.y > 0u) { o = vec2f(f32(nr.y + k.y) + 0.5, rv.y); }
      } else if (w == OFF_T2 + 1u) {
        if (nr.z > 0u) { o = vec2f(f32(nr.z + k.z) + 0.5, rv.y); }
      }
      gw_set(r, w, pack2x16float(o));
    }
    for (var u = l; u < H; u += 256u) {
      if (u >= nr.x && u < nr.x + k.x) {
        hidden[r * NL * H + u] = select(0.0, hidden[d * NL * H + (u - nr.x)], INHERIT);
      }
      if (nr.y > 0u && u >= nr.y && u < nr.y + k.y) {
        hidden[r * NL * H + H + u] = select(0.0, hidden[d * NL * H + H + (u - nr.y)], INHERIT);
      }
      if (nr.z > 0u && u >= nr.z && u < nr.z + k.z) {
        hidden[r * NL * H + 2u * H + u] = select(0.0, hidden[d * NL * H + 2u * H + (u - nr.z)], INHERIT);
      }
    }
    workgroupBarrier();
  }
}

fn swp(c: u32, a: u32, b: u32) -> u32 {
  if (c == a) { return b; }
  if (c == b) { return a; }
  return c;
}

// A big jump (--macro), the parent's word w as the child should start from it. mac.x 1: food channels a and b trade
// places everywhere the genome treats a channel on its own (the brain's value and gradient inputs, the aim rows,
// chemistry, absorb gates, sense ranges), so the lineage keeps its whole way of life on a new food. mac.x 2: channel
// a's chemistry (energy value, push, rate) is redrawn at random.
fn macro_src(i: u32, w: u32, mac: vec3u, key: u32) -> vec2f {
  let v = unpack2x16float(gw(i, w));
  if (mac.x == 0u) { return v; }
  let a = mac.y;
  let b = mac.z;
  if (mac.x == 2u) {
    if (w < OFF_CHEM || w >= OFF_TRAIT) { return v; }
    let blk = (w - OFF_CHEM) / 16u;
    let k = (w - OFF_CHEM) % 16u;
    var o = v;
    for (var e = 0u; e < 2u; e++) {
      if (2u * k + e == a) {
        let r = rnd(pcg(key ^ (e + 7u))) * 2.0 - 1.0;
        o[e] = select(r, r * 3.0, blk == 2u);
      }
    }
    return o;
  }
  if (w < OFF_W2) {
    let u = w / L1W;
    let q = w - u * L1W;
    var o = vec2f(0.0);
    for (var e = 0u; e < 2u; e++) {
      let x = 2u * q + e;
      var xs = x;
      if (x < F) { xs = swp(x, a, b); }
      else if (x < 3u * F) { xs = F + 2u * swp((x - F) / 2u, a, b) + (x - F) % 2u; }
      o[e] = gh(i, 2u * (u * L1W) + xs);
    }
    return o;
  }
  if (w < OFF_CHEM) {
    let row = (w - OFF_W2) / L2W;
    if (row < 4u) { return v; }
    return unpack2x16float(gw(i, OFF_W2 + (4u + swp(row - 4u, a, b)) * L2W + (w - OFF_W2) % L2W));
  }
  if (w < OFF_TRAIT) {
    let base = 2u * (OFF_CHEM + ((w - OFF_CHEM) / 16u) * 16u);
    let k = (w - OFF_CHEM) % 16u;
    return vec2f(gh(i, base + swp(2u * k, a, b)), gh(i, base + swp(2u * k + 1u, a, b)));
  }
  if (w >= OFF_ABS && w < OFF_SENSE) {
    return unpack2x16float(gw(i, OFF_ABS + swp((w - OFF_ABS) / L2W, a, b) * L2W + (w - OFF_ABS) % L2W));
  }
  if (SENSE_CH && w >= OFF_SENSE && w < OFF_SENSE + 16u) {
    let k = w - OFF_SENSE;
    return vec2f(gh(i, 2u * OFF_SENSE + swp(2u * k, a, b)), gh(i, 2u * OFF_SENSE + swp(2u * k + 1u, a, b)));
  }
  if (SENSE_MUT > 0.0 && w >= OFF_SMASK && w < OFF_SMASK + 50u) {
    let k = w - OFF_SMASK;
    var o = vec2f(0.0);
    for (var e = 0u; e < 2u; e++) {
      let x = 2u * k + e;
      var xs = x;
      if (x < F) { xs = swp(x, a, b); }
      else if (x < 3u * F) { xs = F + 2u * swp((x - F) / 2u, a, b) + (x - F) % 2u; }
      o[e] = gh(i, 2u * OFF_SMASK + xs);
    }
    return o;
  }
  return v;
}

// --sense-mut: does genome i hold net input k (0..99)?
fn sense_on(i: u32, k: u32) -> bool {
  return gh(i, 2u * OFF_SMASK + k) >= 0.0;
}

// inputs held, of the 99 that can be lost (not the bias): 32 whole-channel (val, gx, gy) triplets + 3 internal senses
fn senses_held(i: u32) -> u32 {
  var n = 0u;
  for (var w = 0u; w < 16u; w++) {
    let v = unpack2x16float(gw(i, OFF_SMASK + w));
    n += select(0u, 3u, v.x >= 0.0) + select(0u, 3u, v.y >= 0.0);
  }
  if (sense_on(i, 96u)) { n += 1u; }
  if (sense_on(i, 97u)) { n += 1u; }
  if (sense_on(i, 99u)) { n += 1u; }
  return n;
}

// --div-reg: which of 64 genome kinds cell i is (hashed grid cell of its cached genome projection)
fn dreg_kind(i: u32) -> u32 {
  let pj = vec3f(act[i * ACT + 69u], act[i * ACT + 70u], act[i * ACT + 71u]);
  let q = vec3i(floor(pj / DIV_REG_W));
  return pcg(bitcast<u32>(q.x) * 0x9E3779B9u ^ bitcast<u32>(q.y) * 0x85EBCA6Bu ^ bitcast<u32>(q.z) * 0xC2B2AE35u) & 63u;
}

// --grow-step S: an architecture mutation moves a layer by 1..S units (exactly 1 without it)
fn arch_step(kh: u32) -> f32 {
  if (GROW_STEP <= 1.0) { return 1.0; }
  return 1.0 + floor(rnd(pcg(kh ^ 0x7F4A7C15u)) * GROW_STEP);
}

fn copy_word(i: u32, child: u32, r0: u32, sigma: f32, mrate: f32, brain_scale: f32, w: u32, mac: vec3u, dn: vec3u) {
  {
    let kw = pcg(r0 ^ (w * 0x27D4EB2Fu));
    let v = macro_src(i, w, mac, kw);
    // Keep dormant hidden rows AND dormant output/recurrent columns at their clean initial weights
    // instead of letting them drift to +-8 before architecture growth activates them.
    var top_dn = dn.x;
    if (RES_LAYERS) {
      top_dn = max(dn.x, max(dn.y, dn.z));
    } else {
      if (dn.y > 0u) { top_dn = dn.y; }
      if (dn.z > 0u) { top_dn = dn.z; }
    }
    var dormant = (w < OFF_W2 && (w / L1W >= dn.x || ((w % L1W) * 2u >= NIN + dn.x)))
      || (w >= OFF_L2 && w < OFF_L3 && ((w - OFF_L2) / L2RW >= dn.y
          || (((w - OFF_L2) % L2RW) < H / 2u && ((w - OFF_L2) % L2RW) * 2u >= dn.x)
          || (((w - OFF_L2) % L2RW) >= H / 2u && ((w - OFF_L2) % L2RW) < H && (((w - OFF_L2) % L2RW) - H / 2u) * 2u >= dn.y)))
      || (w >= OFF_L3 && w < OFF_T2 && ((w - OFF_L3) / L2RW >= dn.z
          || (((w - OFF_L3) % L2RW) < H / 2u && ((w - OFF_L3) % L2RW) * 2u >= select(dn.y, max(dn.x, dn.y), RES_LAYERS))
          || (((w - OFF_L3) % L2RW) >= H / 2u && ((w - OFF_L3) % L2RW) < H && (((w - OFF_L3) % L2RW) - H / 2u) * 2u >= dn.z)));
    if (!dormant) {
      if (w >= OFF_W2 && w < OFF_CHEM) {
        let q = (w - OFF_W2) % L2W;
        if (q < H / 2u && 2u * q >= top_dn) { dormant = true; }
      } else if (w >= OFF_ABS && w < OFF_SENSE) {
        let q = (w - OFF_ABS) % L2W;
        if (q < H / 2u && 2u * q >= top_dn) { dormant = true; }
      } else if (w >= OFF_BITE && w < OFF_SMASK) {
        let q = (w - OFF_BITE) % L2W;
        if (q < H / 2u && 2u * q >= top_dn) { dormant = true; }
      }
    }
    if (dormant) {
      gw_set(child, w, pack2x16float(v));
      return;
    }
    let is_brain = (w < OFF_CHEM) || (w >= OFF_L2 && w < OFF_T2) || (w >= OFF_ABS && w < OFF_SENSE) || (w >= OFF_BITE && w < OFF_SMASK);
    let wm = select(mrate, mrate * brain_scale, is_brain);
    var a = mutate_r(v.x, kw, wm, sigma);
    var b = mutate_r(v.y, kw ^ 0x68E31DA4u, wm, sigma);
    if (w == OFF_TRAIT) {
      // Brain size: occasionally gain or lose a unit (an architecture mutation).
      let kh = pcg(kw ^ 0xB5297A4Du);
      b = v.y;
      if (rnd(kh) < mrate * GROW) { b = clamp(v.y + select(-1.0, 1.0, rnd(pcg(kh)) < 0.5) * arch_step(kh), 1.0, f32(H)); }
    }
    if (w == OFF_T2 || w == OFF_T2 + 1u) {
      // Deeper layers gain or lose a unit at a time, like layer 1.
      let kh = pcg(kw ^ 0x2C1B3C6Du);
      a = v.x;
      if (rnd(kh) < mrate * GROW) { a = clamp(v.x + select(-1.0, 1.0, rnd(pcg(kh)) < 0.5) * arch_step(kh), 0.0, f32(H)); }
    }
    if (w == OFF_TRAIT + 1u) {
      // Fidelity mutates at the base rate and scale (else high fidelity would freeze itself).
      a = clamp(mutate(v.x, kw ^ 0x1B873593u, p.mut_scale), 0.0, 8.0);
      b = fract(v.y + (rnd(kw) - 0.5) * 0.02);  // lineage hue drifts slowly
    }
    if (w == OFF_TRAIT + 4u || w == OFF_TRAIT + 5u) {
      a = clamp(a, -3.0, 3.0);
      b = clamp(b, -3.0, 3.0);
    }
    gw_set(child, w, pack2x16float(vec2f(a, b)));
  }
}
