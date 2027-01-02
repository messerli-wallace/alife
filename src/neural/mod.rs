//! `alife neural`: an evolution sim built to Fraser Price's published design
//! (see `research/fraser/spec.md`). Particles are random recurrent nets with
//! energy that interact only through a G x G x 32 field: heritable chemistry
//! decides what absorbing each channel does (energy, push/pull); the net
//! decides when to split, what share the child gets, and how much energy to
//! write into which channels. Random newcomers spawn all the time. Nothing
//! else is designed in: whatever structure appears is selected for persisting.

mod assay;
pub use assay::Assay;
mod chemistry;
mod tiles;

use crate::gpu::{Backend, Gpu, storage_entry, storage_init, uniform_entry};
use anyhow::{Context, Result, bail};
use bytemuck::{Pod, Zeroable};
use std::io::{Read as _, Write as _};
use std::process::{Command, Stdio};
use std::time::Instant;

const F: usize = 32;
const H: usize = 32; // the default (and v1-v5 checkpoint) brain width; see Lay for others
const GW_V5: usize = 5468;

/// Genome layout for brain width h (max hidden units per layer), as in the shader. h = 32 gives v7.
#[derive(Clone, Copy, Debug)]
pub struct Lay {
    pub h: usize,
    pub gw: usize,
    pub off_chem: usize,
    pub off_trait: usize,
    pub off_t2: usize,
    pub off_sense: usize,
}

impl Lay {
    pub fn new(h: usize) -> Self {
        let (nin, nout) = (100, 36);
        let l1w = (nin + h) / 2;
        let l2w = h / 2 + 1;
        let l2rw = h + 1;
        let off_chem = h * l1w + nout * l2w;
        let off_trait = off_chem + 48;
        let off_t2 = off_trait + 6 + 2 * h * l2rw;
        let off_abs = off_t2 + 3;
        let off_sense = off_abs + F * l2w;
        // + bite row + 2 motor rows + 50 sense genes (one f16 per net input, --sense-mut)
        let gw = off_sense + 16 + 3 * l2w + SENSE_GENE_WORDS;
        Self { h, gw, off_chem, off_trait, off_t2, off_sense }
    }
}
const SENSE_GENE_WORDS: usize = 50;
const GW_V4: usize = 5451;
const GW_V3: usize = 5435;
const GW_V1: usize = 2776;
const GW_V2: usize = 4891;
const ACT_V2: usize = 36;
const NL: usize = 3; // hidden-state slots per particle: NL * H
const ACT: usize = 72;
const ACT_V3: usize = 68;
const STATS: usize = 128; // 52: inputs held (--sense-mut); 53: brain params / 16; 64..127: --div-reg genome-kind counts // 50: poops dropped this report // 36..40: think-interval histogram (1,2,4,8,16); 41..45: tempo bins; 46..49: learning-rate bins // 26: macro-mutations; 19..24: colour mode 6 genome-projection sums (centred, x256); 25: food lost to --balance
const NBUF: u32 = 32;
const FIRST_GENOME_BINDING: u32 = 9;
const N_SRC: usize = 256;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    n: u32,
    res: u32,
    tick: u32,
    seed: u32,
    cell: f32,
    noise: f32,
    max_speed: f32,
    damping: f32,
    move_gain: f32,
    absorb_max: f32,
    absorb_eff: f32,
    upkeep: f32,
    brain_cost: f32,
    move_cost: f32,
    write_max: f32,
    write_eff: f32,
    div_min: f32,
    div_cost: f32,
    fid_cost: f32,
    mut_rate: f32,
    mut_scale: f32,
    init_w: f32,
    sun_cap: f32,
    lifespan: u32,
    spawn_n: u32,
    spawn_e: f32,
    think_every: u32,
    per_buf: u32,
    n_src: u32,
    field_scale: f32,
    range_max: f32,
    init_n: u32,
    floor: f32,
    push_scale: f32,
    excrete: f32,
    sense_noise: f32,
    crowd_share: u32,
    ev_norm: u32,
    rate_min: f32,
    aim_gain: f32,
    colour_mode: u32,
    waste_mode: u32,
    phys: f32,
    poison_gain: f32,
    crowd_max: f32,
    cohere: f32,
    cohere_bias: f32,
    cohere_r: f32,
    push_mode: u32,
    max_layers: u32,
    signals: u32,
    signal_cost: f32,
    signal_pull: f32,
    absorb_ctl: f32,
    age_rate: f32,
    gate_static: f32,
    signed_writes: f32,
    sense_ch: f32,
    season: f32,
    _q: [f32; 1],
    gnorm: [[f32; 4]; 2],
    src: [[f32; 4]; N_SRC],
    src_ch: [[u32; 4]; N_SRC / 4],
    src_mask: [[u32; 4]; N_SRC / 4],
    diff: [[f32; 4]; 8],
    decay: [[f32; 4]; 8],
    src_dir: [[f32; 4]; N_SRC / 2], // unit direction each source moves (two per vec4), for --sun-elong
    dreg: [[f32; 4]; 16], // --div-reg: living-cost multiplier of each of the 64 genome kinds
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable, Debug)]
pub struct Particle {
    pub pos: [f32; 2],
    pub vel: [f32; 2],
    pub energy: f32,
    pub age: u32,
    pub alive: u32,
    pub colour: u32,
}

#[derive(Clone, Debug)]
pub struct Cfg {
    pub n_max: u32,
    pub n_init: u32,
    pub res: u32,
    pub seed: u32,
    pub ticks: u32,
    pub report_every: u32,
    pub noise: f32,
    pub max_speed: f32,
    pub damping: f32,
    pub move_gain: f32,
    pub absorb_max: f32,
    pub absorb_eff: f32,
    pub upkeep: f32,
    pub brain_cost: f32,
    pub move_cost: f32,
    pub write_max: f32,
    pub write_eff: f32,
    pub div_min: f32,
    pub div_cost: f32,
    pub fid_cost: f32,
    /// --fid-rate R: copy fidelity q also scales mutation rate by 2^(-R*q) (0 = off, scales sigma only).
    pub fid_rate: f32,
    pub mut_rate: f32,
    pub mut_scale: f32,
    pub init_w: f32,
    pub sun_cap: f32,
    pub sun_amp: f32,
    pub sun_radius: f32,
    pub sun_speed: f32,
    pub sun_jump: u32,
    /// seed of the 32 channels' diffusion and decay; 0 = --seed
    pub chem_seed: u32,
    /// seed of where the suns are and when they jump; 0 = --seed
    pub sun_seed: u32,
    pub sun_channels: u32,
    /// Solar spectrum as a world property: each sun source feeds this many sun channels (1 = old single-channel
    /// sun; up to min(sun_channels, 8)), total supply split 1/S each so different places expose different spectra.
    pub sun_spread: u32,
    /// 1 = legacy 4-point cross gradient stencil (A/B control); 0 = isotropic 8-point grad8 (default).
    pub grad_cross: u32,
    /// 1 = division cost / death spill return to organic food channels evenly (--waste-org); 0 = legacy split.
    pub waste_org: u32,
    pub n_src: u32,
    /// Linear world scale s: s x the field side, s^2 x the slots, start cells, spawns and
    /// suns, suns 1/s as wide and wandering 1/s as far, so every cell sees the same world.
    pub world_scale: f32,
    /// 1 = the net gates absorption (and so push) per channel: 32 more outputs.
    pub absorb_ctl: f32,
    /// > 0: evolved ageing. Each cell's net weights fade as exp(-r age), r = age_rate * sigm(heritable logit).
    pub age_rate: f32,
    /// Ablation: absorb gates use only their inherited bias (no sensing).
    pub gate_static: f32,
    /// 1 = writes use a signed aim: raise some channels, dig others down (energy lost).
    pub signed_writes: f32,
    /// 1 = each channel is sensed at its own evolved range (32 heritable range logits).
    pub sense_ch: f32,
    /// 1 = a write spends a fraction of the cell's energy (wamt * write_max * energy), not a capped amount:
    /// the net decides how much energy goes into the field (Fraser's spec).
    pub write_frac: f32,
    /// 1 = absorbing a channel pushes the cell, in proportion to how much it took (chemistry push
    /// from absorption, not from the gradient alone).
    pub push_absorb: f32,
    /// 0 = no energy cap (default: 8 x div_min).
    pub e_cap: f32,
    /// Probe: 1 = the write gate is always open (the net still sets the amount and the aim).
    pub write_force: f32,
    /// Test world (period in ticks, 0 = off): channels 1 and 3 flip between food and poison every
    /// half period, and channel 31 shows the season (0.5 in the + half, 0 in the - half, never eaten).
    pub season_flip: f32,
    /// Predation (0 = off): the most energy a cell can try to bite per tick (net output x this).
    /// Cells eat each other through their grid square; see the shader's PREDATION.
    pub predation: f32,
    /// share of bitten energy a biter keeps
    pub bite_eff: f32,
    /// Probe: 1 = report how far cells could steer by gating ('steer now / best' on the tick line).
    pub steer_probe: f32,
    /// Gene swap: per tick, the chance a cell has --hgt-len genome words overwritten by a neighbour's.
    pub hgt: f32,
    pub hgt_len: u32,
    /// Merging (symbiogenesis): per tick, the chance a cell bids to absorb a neighbour whole.
    pub merge: f32,
    /// Evolved ageing death: die when the net has faded below this (needs --age-rate); 0 = off.
    pub age_death: f32,
    /// Write recoil: writing channel c pushes the writer the opposite way to absorbing it; 0 = off.
    pub recoil: f32,
    /// Kin-aware predation (needs --predation): bites take only from strangers, and cost this
    /// fraction of what they try to take. See the shader's KIN_PRED.
    pub kin_bite: f32,
    /// Closed energy (0 = off): the world holds this much energy per grid square in all (cells + field + a pool). Food that
    /// decays goes into the pool and the suns are paid out of it, so the total never changes. See the shader's RECYCLE.
    pub recycle: f32,
    /// --recycle: share of the pool the suns pay out per tick (1 = all of it, as fast as the suns can take it).
    pub recycle_rate: f32,
    /// --recycle: share of what cells spend (upkeep, waste) that goes straight to the pool instead of their square.
    pub recycle_waste: f32,
    /// 1 = a cell that dies in energy debt releases only what it had (closes a leak in --conserve; 0 = old runs)
    pub strict_energy: u32,
    /// --recycle-regions R: R x R separate pools, each paying only its own block of suns (1 = one world pool).
    pub recycle_regions: u32,
    /// Front mouth (0 = off): a moving cell bites the grid square this many squares ahead of it along its velocity, not
    /// its own (needs --predation). A still cell bites its own square.
    pub bite_ahead: f32,
    /// Pain (needs --predation and --nn-motor-body): the age input becomes how much of the cell's energy was bitten off this tick.
    pub pain: f32,
    /// Evolvable brain clock (needs --sense-ch 0): each cell inherits its think interval (1..16 ticks); brain upkeep
    /// scales with think_every / interval. See the shader's CLOCK.
    pub clock: f32,
    /// Evolvable pace of life (needs --sense-ch 0): heritable factor 2^(+-R) on absorption, upkeep, movement gain, and
    /// 1/factor on the division threshold. 0 = off.
    pub tempo: f32,
    /// In-life learning (needs --sense-ch 0): the largest heritable learning rate (0 = off). Reward = energy change
    /// per think; learned output biases follow it. --plast-decay, --plast-noise.
    pub plast: f32,
    pub plast_decay: f32,
    pub plast_noise: f32,
    /// --plast-lambda: eligibility-trace decay and smoothed reward (0 = one-step, the first design)
    pub plast_lambda: f32,
    /// Satiety: food converts at 1/(1+(e/(H*div_min))^2), so eating while full wastes food.
    pub satiety: f32,
    /// Two essential nutrients (0 = off): food from the two halves of the channels must be eaten in
    /// balance; gain = f0 + f1 - B |f0 - f1|. See the shader's BALANCE.
    pub balance: f32,
    /// Share of the --balance surplus excreted as waste instead of lost (syntrophy).
    pub balance_pass: f32,
    pub lifespan: u32,
    pub spawn_n: u32,
    /// 1 = random spawns keep coming at the cap, overwriting the cell in the drawn slot
    pub spawn_replace: u32,
    /// the last N slots are kept for random spawns only (births never land there; life is never overwritten)
    pub spawn_reserve: u32,
    /// --recycle: random spawns are paid from the energy pool, up to this share of it per tick (0 = from their square)
    pub spawn_pool: f32,
    /// random particles start with push/pull genes x this (1 = unchanged)
    pub spawn_push: f32,
    /// each random particle's push scale also x 2^(s*u), u uniform in [-1,1]: a weak soup with rare strong pushers
    pub spawn_push_spread: f32,
    /// --field-force k: chemistry also pushes by presence (k x push gene x gradient direction x tanh(gradient)),
    /// whether or not the cell absorbs it, so what one cell writes moves its neighbours. 0 = off.
    pub field_force: f32,
    /// --macro P: per division, the chance of one big jump in the child's genome: two food channels trade places
    /// (chemistry, senses, absorb gates, aim and the brain's inputs, so the lineage moves to a new food whole) or one
    /// channel's chemistry is redrawn at random. 0 = off.
    pub macro_p: f32,
    /// --sources 1: track where each cell's energy comes from (sun channels, other channels = what cells write and
    /// excrete, bites) and report ways of life.
    pub sources: u32,
    /// --catalyst K (needs --signals): the signal channels are enzymes that speed up absorbing their food channels
    /// by up to 1 + K; --catalyst-half: the enzyme level that gives half of that.
    pub catalyst: f32,
    pub catalyst_half: f32,
    /// --catalyst-pool 1: pooled extracellular enzyme activity. The sum of all enzyme channels at the cell's
    /// location boosts every food channel (instead of enzyme j only boosting channels c % S == j). Writer's own
    /// plume therefore pays back across its whole diet, favouring local clusters of secretors.
    pub catalyst_pool: f32,
    /// --convert-rate R (>0): enzyme-catalysed substrate->product conversion in the field. At each pixel
    /// the S enzyme channels catalyse SRC -> DST at q = min(R * E/(E+CAT_HALF) * SRC, SRC), conserving
    /// energy exactly (SRC -= q, DST += q). SRC/DST must be non-sun food channels (< 32 - signals).
    pub convert_rate: f32,
    pub convert_src: u32,
    pub convert_dst: u32,
    /// --sorb-kon / --sorb-koff: reversible sorption of organic channels to an immobile bound phase.
    /// Each tick and pixel/channel (c >= sun_channels): exchange x = clamp(kon*mobile - koff*bound, -bound, mobile),
    /// mobile -= x, bound += x; both decay; bound is not directly absorbed. Conservative transfer, retards
    /// transport and stores local chemical memory (halos/rims/moats). Bounds: kon in (0,0.5], koff in [0.0005,0.25].
    pub sorb_kon: f32,
    pub sorb_koff: f32,
    /// --noxious-push K: noxious channels (evc < 0) add an extra phoretic push away from their
    /// gradient: absorption-driven push polarity becomes tanh(pv - K*max(0,-evc)). Universal
    /// valence-taxis law (toxins repel), field-mediated, conservation-safe; bounded [0, 2].
    pub noxious_push: f32,
    /// --sun-elong L: each sun is L times longer along the way it moves than across (1 = round); its amplitude is
    /// divided by L so the total food stays the same.
    pub sun_elong: f32,
    /// --inherit 1: a child starts with a copy of its parent's net state instead of a blank one, so a cell's role
    /// can pass down through divisions (differentiation).
    pub inherit: u32,
    /// --corpse X: a dying cell drops X + its leftover energy into channel --corpse-ch (default: the last food channel).
    pub corpse: f32,
    pub corpse_ch: i32,
    /// --bite-tax T: biting at strength b cuts sun intake to (1 - T*b).
    pub bite_tax: f32,
    /// --focus K: food is worth n^-K where n is how many foods the cell's chemistry eats.
    pub focus: f32,
    pub focus_ref: f32,
    pub focus_ramp: f32,
    /// --diet-k K: a cell digests only its K best foods.
    pub diet_k: u32,
    /// --mineral-frac f: that fraction of the sources feed a mineral (the last food channel) instead of sunlight.
    /// Cells store minerals and need --mineral-div of them per division (see neural.wgsl MINERAL).
    pub mineral_frac: f32,
    pub mineral_div: f32,
    pub mineral_amp: f32,
    pub mineral_diff: f32,
    pub mineral_decay: f32,
    pub soil: u32,
    pub soil_depth: f32,
    pub mineral_leak: f32,
    pub mineral_tax: f32,
    pub write_all: u32,
    pub kin_share: f32,
    pub sky_sink: f32,
    /// --write-trail D: writes land D grid squares behind the cell along its velocity (Physarum trails).
    pub write_trail: f32,
    /// --poop G: waste collects in a gut and is dropped as one lump --poop-dist squares behind the cell when it holds G
    /// (--poop-ch K: all of it into channel K). 0 = off
    pub poop: f32,
    pub poop_dist: f32,
    pub poop_ch: i32,
    /// --poop-decay k: the dung channel's decay per tick (default 0.0005: pellets last ~1400 ticks unless eaten)
    pub poop_decay: f32,
    /// --flow-x / --flow-y: a current (grid squares per tick) carrying the field across the world; --drift K: the share
    /// of it that also carries the cells. 0 = off.
    pub flow_x: f32,
    pub flow_y: f32,
    pub drift: f32,
    /// --biome S: habitats -- each channel's decay is x2^(S*b) over a smooth per-channel map b; --biome-k K: waves across the world
    pub biome: f32,
    pub biome_k: f32,
    /// --biome-round 1: the habitat map is round patches instead of the old map, whose cos(k(x - y)) term drew every
    /// habitat as a stripe leaning the same way (and the bodies in it leaned too).
    pub biome_round: u32,
    /// --diff-cap D: cap every channel's diffusion (0.125 = no checkerboard artefacts); 0 = off
    pub diff_cap: f32,
    /// extrinsic mortality: per-tick chance any cell dies (not heritable; keeps generations turning over). 0 = off
    pub cull: f32,
    /// --ladder L: living costs 1x in the leftmost of --strips N upright strips, rising to Lx in the rightmost
    /// (even steps, or equal factors with --ladder-geo 1). 1 = off
    pub ladder: f32,
    pub strips: u32,
    pub ladder_geo: u32,
    /// energy conservation: everything a cell loses goes back into the field; spawns take from it. 0 = off
    pub conserve: f32,
    /// fraction of a cell's stored energy it loses per tick (heat); 0 = off
    pub store_leak: f32,
    /// absorption push also scales with tanh(relative gradient x S); 0 = off (unit-direction push)
    pub push_grad: f32,
    /// absorb from a disc of this radius (grid squares) instead of the own square; 0 = off
    pub absorb_r: u32,
    /// 1 = 3x3, 2 = 5x5 strictly conservative isotropic binomial field-only demand + absorb (zero head counts)
    pub absorb_smooth: u32,
    /// emit/write into one channel only (argmax of the aim logits)
    pub aim_hard: f32,
    /// ageing fade on outputs only, not compounded through hidden layers
    pub fade_once: f32,
    /// limited intake: absorb gates scaled to sum to at most this (0 = off)
    pub gate_budget: f32,
    /// with --absorb-r: the absorb gate scales the capped take, not the request
    pub gate_after: f32,
    /// softmax absorb gates: sum to at most G (with a 0-logit shut option), capped at 1 per channel (0 = off)
    pub gate_softmax: f32,
    /// scales every layer's recurrence gate (0 = feedforward MLP, 1 = default)
    pub rec_scale: f32,
    /// 1 = deposit field deltas bilinearly onto the 4 surrounding grid squares (eliminates grid snapping)
    pub write_bilinear: f32,
    /// 1 = spawn as a 1-layer feedforward basic MLP (n2=n3=0, g1=g2=g3=0) and let mutation add depth/recurrence
    pub mlp_start: f32,
    /// > 0: separate decay rate for sun channels (c < sun_channels) so cell-emitted channels can persist as domains
    pub sun_decay: f32,
    /// 1 = deeper layers act as residual refinements so adding depth from --mlp-start doesn't wipe out L0
    pub res_layers: f32,
    /// 1 = sharp dual-channel signed write (deposit top aim, dig lowest aim, signed recoil)
    pub aim_signed: f32,
    /// 1 = scale --field-force by relative gradient * local value presence
    pub field_force_val: f32,
    /// 1 = compacted free-list slot allocation for division (reclaims every dead slot even at 99.9% cap)
    pub div_free: f32,
    /// > 0: local Moran birth-death replacement at cap (replace weakest 3x3 neighbor with energy < parent * div_local)
    pub div_local: f32,
    /// > 0: pure Fraser absorption-driven proportional local-gradient (d=1) basin force (replaces bang-bang unit-vector PUSH_ABSORB)
    pub push_basin: f32,
    /// 1 = per-channel multi-scale isotropic lap9 diffusion (D_eff up to 2.5 on fast channels, slow channels unblurred, zero pre-read smear) + clean div_cost
    pub diff_multi: f32,
    /// gradient input gain for RNN field gradients (default 0.25; higher e.g. 4.0 lets RNN sense smooth L=30 halos + feeds speed in s_x[97])
    pub grad_gain: f32,
    /// > 0: minimum passive exposure to poison/heat channels (evc < 0) even when NN closes absorb gate
    pub poison_leak: f32,
    /// > 0: uniform ambient energy drizzle per tick on c < sun_channels (zero circular spotlights)
    pub sun_base: f32,
    /// Metabolic maintenance cost per unit excess heritable field coupling (cpl_abs-1 + cpl_push-1):
    /// upkeep += cost_coupling * (max(cpl_abs-1,0) + max(cpl_push-1,0)). 0 = off. Strict range [0, 0.01].
    pub cost_coupling: f32,
    /// > 0: true distance-dependent proportional multi-channel gradient push (replaces saturated unit-vector push)
    pub push_prop: f32,
    /// 1 = NN absorb gates act as signed chemotaxis weights (2*ag - 1) in PUSH_PROP (isocontour rings & swimming)
    pub push_signed: f32,
    /// > 1: sharpens signed chemotaxis zero-crossing tanh(S*(2*ag-1)) for razor-thin 1-cell membranes
    pub push_sharp: f32,
    /// > 0: linear local-gradient (d=1) multi-channel force summed linearly before total tanh saturation
    pub push_lin: f32,
    pub push_free: f32,
    /// soft cap on the per-step push (default 1): above 1, steep field gradients can overshoot a groove in one step
    /// (the explicit-step "spurious oscillation" of molecular dynamics) while weak forces are unchanged
    pub acc_cap: f32,
    pub bounded_tanh: bool,
    pub wrap: f32,
    pub diff_log: f32,
    /// > 0: direct 2D RNN motor output (fx, fy) with velocity inputs so brains directly steer, orbit, chase, and flee
    pub nn_motor: f32,
    pub nn_motor_body: f32,
    pub signed_sig: f32,
    pub sig_wave: f32,
    /// scales chemistry push/pull (default 1.0; 0.0 = pure RNN motor control)
    pub chem_push: f32,
    /// 1 = sparse squared-L2 unit vector aim instead of softmax
    pub aim_l2: f32,
    /// 1 = POISON_LEAK skips the channel a cell is actively emitting (aim > 0.5)
    pub heat_immune: f32,
    /// > 0: Hill-2 cooperative ambient harvesting amplifier (1 + K * E_cell^2 / (E_cell^2 + H^2))
    pub coop_abs: f32,
    pub coop_half: f32,
    /// 1 = pair each ambient channel c < SUN_CH only with cell channels k % SUN_CH == c (prevents monoculture)
    pub coop_pair: f32,
    /// --coop-rho 1: Hill cooperative uptake driven by local head count (rho) instead of organic field E
    pub coop_rho: f32,
    /// --mm-abs H (>0): Monod/Michaelis-Menten saturation of uptake S/(S+H)
    pub mm_abs: f32,
    /// --mm-org 1: apply Monod saturation only to organic channels (sun uptake stays linear)
    pub mm_org: f32,
    /// --jam K (>0): crowding friction on force gain 1/(1+rho/K), rho = local head count per square
    pub jam: f32,
    /// --phase-sep M: Cahn-Hilliard mobility on first phase_ch organic channels (0 = off)
    pub phase_sep: f32,
    pub phase_ch: u32,
    pub phase_hi: f32,
    pub phase_kappa: f32,
    /// --phase-blk B: Cahn-Hilliard block size (1 = fine kernel; >1 coarse block-mean kernel)
    pub phase_blk: u32,
    /// > 0: extra isotropic 9-point field diffusion substeps per tick (expands macroscopic ring/vacuole scale L=20-50)
    pub field_substeps: u32,
    /// 1 = continuous smooth write gate (wgate^2 * wamt) without the hard wgate > 0.5 step cliff
    pub write_smooth: f32,
    /// > 0: universal passive membrane permeability floor across all 32 channels (ag = P + (1 - P) * ag)
    pub passive_abs: f32,
    /// 1 = Xavier uniform weight init with zero hidden/output biases so early brains respond to gradients
    pub xavier_init: f32,
    /// 1 = initialize OFF_ABS gate biases centered at 0.0 for immediate signed isocontour locking
    pub abs_bias_zero: f32,
    /// > 0: override diffusion rate on sun channels (c < sun_channels) for Turing activator-inhibitor morphogenesis
    pub sun_diff: f32,
    /// steric repulsion: fixed push down the head-count gradient (not heritable). 0 = off
    pub steric: f32,
    /// steric radius in grid squares
    pub steric_r: u32,
    pub steric_blur: f32,
    pub push_r: f32,
    pub e_move: f32,
    pub kin_cohere: f32,
    pub waste_trail: f32,
    pub wake_align: f32,
    pub goldilocks: f32,
    pub share_evo: u32,
    pub share_bins: u32,
    pub spawn_e: f32,
    pub think_every: u32,
    pub field_scale: f32,
    pub range_max: f32,
    pub diff_min: f32,
    pub diff_max: f32,
    /// --long-range K: first K organic channels get extra long-range diffusion passes (0 = off).
    pub long_range: u32,
    /// per-pass Laplacian rate for long-range channels (<= 0.15), steps count, and optional slow decay override.
    pub long_diff: f32,
    pub long_steps: u32,
    pub long_decay: f32,
    /// --field-quad K: second-order (bimolecular) dissipation on organic food channels: loss = K*v^2.
    pub field_quad: f32,
    pub decay_min: f32,
    pub decay_max: f32,
    pub assay: Assay,
    pub assay_rotation: u32,
    /// 0: documented arms 0-2 + controls 3-7; 1: decisions output-freeze dissection
    /// (3 split/share, 4 write gate/amount, 5 aim, 6 absorb gates, 7 control)
    pub assay_arms: u32,
    pub assay_output: Option<String>,
    pub load: Option<String>,
    pub save: Option<String>,
    pub snap: Option<String>,
    pub snap_zoom: f32,
    pub video: Option<String>,
    /// --trace PATH (with --follow 3): one JSON line per frame for the followed cell: position, energy, age,
    /// the 32 field values and gradients where it sits, its hidden units (NL x H) and its net outputs (ACT).
    pub trace: Option<String>,
    /// stream rendered Voronoi frames directly to ffmpeg during the run (every `frame_every` ticks from tick 0 to end)
    pub video_during: bool,
    /// with video_during: append N real-time frames (3 ticks apart) after `end` so the timelapse ends in smooth motion
    pub video_tail: u32,
    /// particle-level recording for tools/replay.html (`frames` frames, `frame_every` ticks apart)
    pub replay: Option<String>,
    /// record the replay during the run (a frame every `frame_every` ticks from the start)
    /// instead of `frames` extra frames after it
    pub replay_during: bool,
    /// with replay_during: record `replay_bursts` bursts of `frames` frames, `frame_every` ticks
    /// apart, each ending at the end of one of `replay_bursts` equal parts of the run
    /// (0 = one frame every `frame_every` ticks over the whole run)
    pub replay_bursts: u32,
    /// 1: replays store only the channels cells write (leave out the sun channels 0..sun_channels)
    pub replay_life: u32,
    /// after the run: time N more ticks, per kernel (GPU timestamps) and wall clock
    pub profile: u32,
    /// after the run: step N more ticks reading every velocity, and print the velocity autocorrelation
    /// (oscillation test: a seesaw makes it negative at half its period)
    pub osc_probe: u32,
    pub frames: u32,
    pub frame_every: u32,
    pub size: u32,
    pub zoom: f32,
    pub cell_r: f32,
    pub floor: f32,
    pub push_scale: f32,
    pub excrete: f32,
    pub sense_noise: f32,
    pub crowd_share: u32,
    pub crf: u32,
    pub ev_norm: u32,
    pub rate_min: f32,
    pub aim_gain: f32,
    pub colour_mode: u32,
    /// --render 1: "tissue" render like Fraser's light videos: Voronoi tiles fill the space on a pale ground, tile
    /// edges drawn dark, so packed particles (nuclei, membranes) read dark and sparse ones (cytoplasm) light.
    pub render: u32,
    pub waste_mode: u32,
    pub phys: f32,
    pub poison_gain: f32,
    pub crowd_max: f32,
    pub cohere: f32,
    pub cohere_bias: f32,
    pub cohere_r: f32,
    pub follow: u32,
    /// --look-x/--look-y: fix the zoomed camera on this world point (-1..1) instead of following anything.
    pub look: [f32; 2],
    /// 0: no tick/pop overlay on rendered videos (clean shots for edits)
    pub hud: u32,
    pub push_mode: u32,
    /// hidden layers the brain may grow (1 = the v1 brain; 2-3 = deeper, mutable layers)
    pub brain_layers: u32,
    /// max hidden units per layer (32 = the v5 brain, ~10.8k parameters; 64 = ~31.8k; multiples of 32)
    pub brain_width: u32,
    /// --sense-mut P: which net inputs a cell has is heritable (Fraser: "so do the senses"). One gene per input,
    /// on when >= 0; newborn random cells have each input with probability P; genes drift by ordinary mutation,
    /// so inputs switch on and off across generations. 0 = off (every cell reads every input).
    pub sense_mut: f32,
    /// --sense-cost C: energy per tick for each input a cell has (with --sense-mut)
    pub sense_cost: f32,
    /// --grow G: chance per division that a layer gains or loses units = G x mut_rate (4 = the old rate)
    pub grow: f32,
    /// --grow-step S: an architecture mutation changes a layer by 1..S units (1 = the old +-1)
    pub grow_step: f32,
    /// --units-lo/--units-hi: random newcomers start with this many layer-1 units (and 0..hi in deeper layers);
    /// 0/0 = the old 4..width. Small starts with a wide --brain-width let brains grow.
    pub units_lo: f32,
    pub units_hi: f32,
    /// --div-reg K: diversity regularization. Genomes are hashed into 64 kinds by their genome projection
    /// (grid of --div-reg-w); a kind holding a share f of the population pays (1 + K f) x its living costs,
    /// updated every 32 ticks. Rare kinds live cheaper: negative frequency dependence. 0 = off.
    pub div_reg: f32,
    pub div_reg_w: f32,
    /// brain read by all 32 lanes together (coalesced, subgroup sum; same results to float rounding):
    /// 2 = auto (on for --brain-width > 32, where it is 1.8-2.6x faster; off at 32, where it is slower), 1 = on, 0 = off
    pub coop: u32,
    /// the last `signals` channels are signals: sensed and pushed by, never eaten; writes go
    /// there and cost `signal_cost` Ã— the amount written (0 = off: writes move energy)
    pub signals: u32,
    pub signal_cost: f32,
    /// --signal-decay d: decay per tick of the signal channels (overrides the random draw; 0 = keep it)
    pub signal_decay: f32,
    /// newborns' push response to the signal channels (+ = attracted); heritable after that
    pub signal_pull: f32,
    /// --fraser-gate 1 (legacy alias --strict-fraser 1): hard-error on crutch flags/settings outside the Fraser core.
/// NOTE: this is a crutch-flag gate, not a guarantee that every research knob (phys, ev-norm, aim-gain,
/// push-scale, age-rate/death, div-min, sun-channels ...) is Fraser-bounded; label runs "fraser-gate" not "strict Fraser".
    pub strict_fraser: bool,
    /// --sense-inv K (>0): feed rotationally invariant field derivatives (|rgd| and dot(rgd, v_hat)) scaled by field_scale * K
    pub sense_inv: f32,
    /// --input-noise N (default 1.0): scale of s_x[97] white noise (0.0 feeds own speed cleanly)
    pub input_noise: f32,
    /// --sense-self S (>0): under --sense-inv, feed own normalized chemistry evc * S (tanh) on the
    /// gradient-magnitude input slot instead of the near-constant |rgd| magnitude
    pub sense_self: f32,
    /// --push-soft 1: remove 5x saturation cliff in PUSH_ABSORB and bound pv with tanh(pv)
    pub push_soft: f32,
    /// --mut-drake N (>0): Drake's Law genome-size scaling for brain weights (mrate * min(1, N / active_params))
    pub mut_drake: f32,
    /// --gate-cost K (>0): metabolic upkeep per open absorb gate per tick (K * sum_c ag_c)
    pub gate_cost: f32,
}

impl Default for Cfg {
    fn default() -> Self {
        Self {
            n_max: 1_000_000,
            n_init: 200_000,
            res: 1024,
            seed: 1,
            ticks: 20_000,
            report_every: 1000,
            noise: 0.05,
            max_speed: 0.6,
            damping: 0.2,
            move_gain: 0.1,
            absorb_max: 0.1,
            absorb_eff: 1.0,
            upkeep: 0.003,
            brain_cost: 0.00005,
            move_cost: 0.01,
            write_max: 0.005,
            write_eff: 0.9,
            div_min: 2.0,
            div_cost: 0.2,
            fid_cost: 0.05,
            fid_rate: 0.0,
            mut_rate: 0.01,
            mut_scale: 0.15,
            init_w: 1.0,
            sun_cap: 1.0,
            sun_amp: 0.025,
            sun_radius: 0.2,
            sun_speed: 0.002,
            sun_jump: 0,
            chem_seed: 0,
            sun_seed: 0,
            sun_channels: 4,
            sun_spread: 1,
            grad_cross: 0,
            waste_org: 0,
            n_src: 8,
            lifespan: 3000,
            spawn_n: 200,
            spawn_replace: 0,
            spawn_reserve: 0,
            spawn_pool: 0.0,
            spawn_push: 1.0,
            spawn_push_spread: 0.0,
            field_force: 0.0,
            macro_p: 0.0,
            sources: 0,
            catalyst: 0.0,
            catalyst_half: 0.05,
            catalyst_pool: 0.0,
            convert_rate: 0.0,
            convert_src: 0,
            convert_dst: 0,
            sorb_kon: 0.0,
            sorb_koff: 0.0,
            noxious_push: 0.0,
            sun_elong: 1.0,
            inherit: 0,
            corpse: 0.0,
            corpse_ch: -1,
            bite_tax: 0.0,
            focus: 0.0,
            focus_ref: 1.0,
            focus_ramp: 0.0,
            diet_k: 0,
            mineral_frac: 0.0,
            mineral_div: 0.1,
            mineral_amp: 1.0,
            mineral_diff: -1.0,
            mineral_decay: -1.0,
            soil: 0,
            soil_depth: 0.5,
            mineral_leak: 0.0,
            mineral_tax: 0.0,
            write_all: 0,
            kin_share: 0.0,
            sky_sink: 0.0,
            write_trail: 0.0,
            poop: 0.0,
            poop_dist: 2.0,
            poop_ch: -1,
            poop_decay: 0.0005,
            flow_x: 0.0,
            flow_y: 0.0,
            drift: 0.0,
            biome: 0.0,
            biome_k: 1.0,
            biome_round: 0,
            diff_cap: 0.0,
            cull: 0.0,
            ladder: 1.0,
            strips: 10,
            ladder_geo: 0,
            conserve: 0.0,
            store_leak: 0.0,
            push_grad: 0.0,
            absorb_r: 0,
            absorb_smooth: 0,
            aim_hard: 0.0,
            fade_once: 0.0,
            gate_budget: 0.0,
            gate_after: 0.0,
            gate_softmax: 0.0,
            rec_scale: 1.0,
            write_bilinear: 0.0,
            mlp_start: 0.0,
            sun_decay: 0.0,
            res_layers: 0.0,
            aim_signed: 0.0,
            field_force_val: 0.0,
            div_free: 0.0,
            div_local: 0.0,
            push_basin: 0.0,
            diff_multi: 0.0,
            grad_gain: 0.25,
            poison_leak: 0.0,
            sun_base: 0.0,
            cost_coupling: 0.0,
            push_prop: 0.0,
            push_signed: 0.0,
            push_sharp: 1.0,
            push_lin: 0.0,
            push_free: 0.0,
            acc_cap: 1.0,
            bounded_tanh: false,
            wrap: 0.0,
            diff_log: 0.0,
            nn_motor: 0.0,
            nn_motor_body: 0.0,
            signed_sig: 0.0,
            sig_wave: 0.0,
            chem_push: 1.0,
            aim_l2: 0.0,
            heat_immune: 0.0,
            coop_abs: 0.0,
            coop_half: 0.06,
            coop_pair: 0.0,
            coop_rho: 0.0,
            mm_abs: 0.0,
            mm_org: 0.0,
            jam: 0.0,
            phase_sep: 0.0,
            phase_ch: 0,
            phase_hi: 0.2,
            phase_kappa: 0.5,
            phase_blk: 1,
            field_substeps: 0,
            write_smooth: 0.0,
            passive_abs: 0.0,
            xavier_init: 0.0,
            abs_bias_zero: 0.0,
            sun_diff: 0.0,
            steric: 0.0,
            steric_r: 1,
            steric_blur: 0.0,
            push_r: 1.0,
            e_move: 0.0,
            kin_cohere: 0.0,
            waste_trail: 0.0,
            wake_align: 0.0,
            goldilocks: 0.0,
            share_evo: 0,
            share_bins: 8,
            spawn_e: 1.0,
            think_every: 2,
            field_scale: 2.0,
            range_max: 6.0,
            diff_min: 0.0,
            diff_max: 0.2,
            long_range: 0,
            long_diff: 0.15,
            long_steps: 4,
            long_decay: 0.0,
            field_quad: 0.0,
            decay_min: 0.001,
            decay_max: 0.02,
            assay: Assay::Off,
            assay_rotation: 0,
            assay_arms: 0,
            assay_output: None,
            load: None,
            save: None,
            snap: None,
            snap_zoom: 6.0,
            video: None,
            trace: None,
            video_during: false,
            video_tail: 0,
            replay: None,
            replay_during: false,
            replay_bursts: 0,
            replay_life: 0,
            profile: 0,
            osc_probe: 0,
            frames: 600,
            frame_every: 4,
            size: 1080,
            zoom: 1.0,
            cell_r: 1.6,
            floor: 0.005,
            push_scale: 20.0,
            excrete: 0.5,
            sense_noise: 0.0,
            crowd_share: 1,
            crf: 20,
            ev_norm: 0,
            rate_min: 0.0,
            aim_gain: 1.0,
            colour_mode: 0,
            render: 0,
            waste_mode: 0,
            phys: 0.0,
            poison_gain: 1.0,
            crowd_max: 0.0,
            cohere: 0.0,
            cohere_bias: 0.0,
            cohere_r: 2.0,
            follow: 0,
            look: [f32::NAN, f32::NAN],
            hud: 1,
            push_mode: 0,
            brain_layers: 1,
            brain_width: 32,
            sense_mut: 0.0,
            sense_cost: 0.0,
            grow: 4.0,
            grow_step: 1.0,
            units_lo: 0.0,
            units_hi: 0.0,
            div_reg: 0.0,
            div_reg_w: 0.5,
            coop: 2,
            signals: 0,
            signal_cost: 0.05,
            signal_decay: 0.0,
            signal_pull: 0.0,
            world_scale: 1.0,
            absorb_ctl: 0.0,
            age_rate: 0.0,
            gate_static: 0.0,
            signed_writes: 0.0,
            sense_ch: 0.0,
            write_frac: 0.0,
            push_absorb: 0.0,
            e_cap: 1.0,
            write_force: 0.0,
            season_flip: 0.0,
            predation: 0.0,
            bite_eff: 0.8,
            steer_probe: 0.0,
            hgt: 0.0,
            hgt_len: 64,
            merge: 0.0,
            age_death: 0.0,
            recoil: 0.0,
            kin_bite: 0.0,
            recycle: 0.0,
            recycle_rate: 1.0,
            recycle_waste: 0.0,
            strict_energy: 0,
            recycle_regions: 1,
            bite_ahead: 0.0,
            pain: 0.0,
            clock: 0.0,
            tempo: 0.0,
            plast: 0.0,
            plast_decay: 0.001,
            plast_noise: 0.3,
            plast_lambda: 0.0,
            balance: 0.0,
            balance_pass: 0.0,
            satiety: 0.0,
            strict_fraser: false,
            sense_inv: 0.0,
            input_noise: 1.0,
            sense_self: 0.0,
            push_soft: 0.0,
            mut_drake: 0.0,
            gate_cost: 0.0,
        }
    }
}

impl Cfg {
    fn fraser_modes(&self) -> bool {
        self.colour_mode == 0 && self.brain_layers == 3 && self.push_mode == 0
            && (self.crowd_share == 2 || self.crowd_share == 3) && self.waste_mode == 0 && self.think_every == 1
    }

    fn fraser_defaults(&self) -> bool {
        self.sense_ch != 0.0 && self.noise == 0.0 && self.sense_noise == 0.0 && self.brain_cost == 0.0
            && self.excrete == 0.0 && self.lifespan == 0 && self.gate_static == 0.0
            && self.absorb_ctl == 1.0 && self.signed_writes == 0.0
    }

    /// --poop-ch resolved: -2 = the first food channel after the suns; -1 = none (waste channels).
    pub fn dung_ch(&self) -> i32 {
        if self.poop_ch == -2 { self.sun_channels as i32 } else { self.poop_ch }
    }

    pub fn parse(args: impl Iterator<Item = String>) -> Result<Self> {
        const FRASER_CLOBBERS: &[&str] = &[
            "absorb_ctl", "crowd_share", "sense_ch",
            "write_frac", "write_max", "write_eff", "write_smooth",
            "push_absorb", "e_cap", "excrete",
            "think_every", "noise", "lifespan", "age_rate",
            "mut_rate", "mut_scale", "diff_min", "diff_max", "decay_min",
            "sun_radius", "sun_speed", "sun_channels", "rate_min",
            "brain_cost",
        ];
        let mut c = Self::default();
        let v: Vec<String> = args.collect();
        let mut seen_fraser_key: Option<String> = None;
        let mut i = 0;
        while i < v.len() {
            let k = v[i].trim_start_matches("--").replace('-', "_");
            let val = v.get(i + 1).cloned().context(format!("--{k} needs a value"))?;
            if k == "fraser" && val.parse::<f32>().unwrap_or(0.0) != 0.0 {
                if let Some(ref prev) = seen_fraser_key {
                    eprintln!(
                        "warning: --fraser 1 appeared after --{} and overwrote earlier flags; pass --fraser 1 first",
                        prev.replace('_', "-")
                    );
                }
            } else if FRASER_CLOBBERS.contains(&k.as_str()) {
                seen_fraser_key = Some(k.clone());
            }
            c.set(&k, &val)?;
            i += 2;
        }
        let s = c.world_scale;
        if s != 1.0 {
            let k = s * s;
            let m = |x: u32| (x as f32 * k).round() as u32;
            c.res = (c.res as f32 * s).round() as u32;
            c.n_max = m(c.n_max);
            c.n_init = m(c.n_init);
            c.spawn_n = m(c.spawn_n);
            c.n_src = m(c.n_src).min(N_SRC as u32);
            c.sun_radius /= s;
        }
        if c.recycle > 0.0 && c.recycle_regions > 1 && c.res % (64 * c.recycle_regions) != 0 {
            anyhow::bail!("--recycle-regions {}: the field side {} must be a multiple of {}", c.recycle_regions, c.res, 64 * c.recycle_regions);
        }
        if c.strict_fraser {
            let bad = c.fraser_violations();
            if !bad.is_empty() {
                anyhow::bail!(
                    "--strict-fraser 1 rejected {} non-Fraser setting(s):\n  - {}",
                    bad.len(),
                    bad.join("\n  - ")
                );
            }
        }
        Ok(c)
    }

    /// --season-flip: +1 or -1 by the half of the period (0 when off).
    /// The mineral channel: the last food channel (must not be a sun channel: use --sun-channels below it).
    pub fn min_ch(&self) -> u32 {
        F as u32 - self.signals.min(F as u32 - 2) - 1
    }
    pub fn n_mineral(&self) -> usize {
        if self.mineral_frac <= 0.0 { 0 } else { ((self.n_src as f32 * self.mineral_frac).round() as usize).clamp(1, self.n_src as usize) }
    }
    pub fn season_at(&self, tick: u32) -> f32 {
        if self.season_flip <= 0.0 {
            return 0.0;
        }
        if (tick as f32 / self.season_flip).fract() < 0.5 { 1.0 } else { -1.0 }
    }

    fn set(&mut self, k: &str, v: &str) -> Result<()> {
        let f = || -> Result<f32> { Ok(v.parse::<f32>()?) };
        let u = || -> Result<u32> { Ok(v.parse::<f32>()? as u32) };
        match k {
            "n_max" | "particles" => self.n_max = u()?,
            "n_init" => self.n_init = u()?,
            "res" => self.res = u()?,
            "seed" => self.seed = u()?,
            "ticks" => self.ticks = u()?,
            "report_every" => self.report_every = u()?,
            "noise" => self.noise = f()?,
            "max_speed" => self.max_speed = f()?,
            "damping" => self.damping = f()?,
            "move_gain" => self.move_gain = f()?,
            "absorb_max" => self.absorb_max = f()?,
            "absorb_eff" => self.absorb_eff = f()?,
            "upkeep" => self.upkeep = f()?,
            "brain_cost" => self.brain_cost = f()?,
            "move_cost" => self.move_cost = f()?,
            "write_max" => self.write_max = f()?,
            "write_eff" => self.write_eff = f()?,
            "div_min" => self.div_min = f()?,
            "div_cost" => self.div_cost = f()?,
            "fid_cost" => self.fid_cost = f()?,
            "fid_rate" => self.fid_rate = f()?.max(0.0),
            "mut_rate" => self.mut_rate = f()?,
            "mut_scale" => self.mut_scale = f()?,
            "init_w" => self.init_w = f()?,
            "sun_cap" => self.sun_cap = f()?,
            "sun_amp" => self.sun_amp = f()?,
            "sun_radius" => self.sun_radius = f()?,
            "sun_speed" => self.sun_speed = f()?,
            "sun_jump" => self.sun_jump = u()?,
            "chem_seed" => self.chem_seed = u()?,
            "sun_seed" => self.sun_seed = u()?,
            "sun_channels" => self.sun_channels = u()?.clamp(1, F as u32),
            "sun_spread" => self.sun_spread = u()?,
            "grad_cross" => self.grad_cross = u()?.min(1),
            "waste_org" => self.waste_org = u()?.min(1),
            "n_src" => self.n_src = u()?.min(N_SRC as u32),
            "world_scale" => self.world_scale = f()?,
            "absorb_ctl" => self.absorb_ctl = f()?,
            "age_rate" => self.age_rate = f()?,
            "gate_static" => self.gate_static = f()?,
            "signed_writes" => self.signed_writes = f()?,
            "sense_ch" => self.sense_ch = f()?,
            "write_frac" => self.write_frac = f()?,
            "push_absorb" => self.push_absorb = f()?,
            "e_cap" => self.e_cap = f()?,
            // Fraser's spec in one switch (put it first: later flags override it). Field-only
            // competition, net-gated absorption, per-channel evolved senses, uncapped energy writes
            // chosen by the net, push from absorption, no waste/cap/noise, every-tick thinking,
            // evolved ageing instead of a lifespan, per-channel diffusion drawn from a wide range,
            // and a mutation rate at which the net can actually evolve within a run.
            "fraser" => {
                if f()? != 0.0 {
                    (self.absorb_ctl, self.crowd_share, self.sense_ch) = (1.0, 2, 1.0);
                    (self.write_frac, self.write_max, self.write_eff, self.write_smooth) = (1.0, 0.04, 1.0, 0.0);
                    (self.push_absorb, self.e_cap, self.excrete) = (1.0, 0.0, 0.0);
                    (self.think_every, self.noise, self.lifespan, self.age_rate) = (1, 0.0, 0, 0.0015);
                    (self.mut_rate, self.mut_scale, self.diff_min, self.decay_min) = (0.02, 0.22, 0.001, 0.001);
                    (self.sun_radius, self.sun_speed, self.sun_channels, self.rate_min) = (0.25, 0.002, 8, 0.0);
                    if self.diff_multi == 0.0 && self.diff_max > 0.125 { self.diff_max = 0.12; }
                    // Match Fraser's ~3.0 cells/px density by default (576^2 x 1M = 3.01 cells/px)
                    // when the user left the global 1024^2 x 1M defaults untouched.
                    if self.res == 1024 && self.n_max == 1_000_000 { self.res = 576; }
                    // Audit 2026-12-12: heritable physics ("randomly evolved per particle"),
                    // brains that can grow layers, and no brain cost (it prunes brains). Only
                    // where earlier flags left the defaults, so explicit values win.
                    self.brain_cost = 0.0;
                    if self.phys == 0.0 { self.phys = 0.5; }
                    if self.brain_layers == 1 { self.brain_layers = 3; }
                }
            }
            "write_force" => self.write_force = f()?,
            "season_flip" => self.season_flip = f()?,
            "predation" => self.predation = f()?,
            "recycle" => self.recycle = f()?,
            "recycle_rate" => self.recycle_rate = f()?,
            "recycle_waste" => self.recycle_waste = f()?,
            "strict_energy" => self.strict_energy = u()?.min(1),
            "fraser_gate" => self.strict_fraser = u()? != 0,
        "strict_fraser" => self.strict_fraser = u()? != 0, // legacy alias for --fraser-gate
            "sense_inv" => self.sense_inv = f()?.max(0.0),
            "input_noise" => self.input_noise = f()?.max(0.0),
            "sense_self" => self.sense_self = f()?.max(0.0),
            "push_soft" => self.push_soft = f()?,
            "mut_drake" => self.mut_drake = f()?.max(0.0),
            "gate_cost" => self.gate_cost = f()?.max(0.0),
            "recycle_regions" => self.recycle_regions = u()?.max(1),
            "bite_ahead" => self.bite_ahead = f()?,
            "pain" => self.pain = f()?,
            "clock" => self.clock = f()?,
            "tempo" => self.tempo = f()?,
            "plast" => self.plast = f()?,
            "plast_decay" => self.plast_decay = f()?,
            "plast_noise" => self.plast_noise = f()?,
            "plast_lambda" => self.plast_lambda = f()?,
            "bite_eff" => self.bite_eff = f()?,
            "steer_probe" => self.steer_probe = f()?,
            "hgt" => self.hgt = f()?,
            "hgt_len" => self.hgt_len = f()? as u32,
            "merge" => self.merge = f()?,
            "age_death" => self.age_death = f()?,
            "recoil" => self.recoil = f()?,
            "kin_bite" => self.kin_bite = f()?,
            "balance" => self.balance = f()?.clamp(0.0, 1.0),
            "balance_pass" => self.balance_pass = f()?.clamp(0.0, 1.0),
            "satiety" => self.satiety = f()?,
            "lifespan" => self.lifespan = u()?,
            "spawn_n" => self.spawn_n = u()?,
            "spawn_replace" => self.spawn_replace = u()?.min(1),
            "spawn_reserve" => self.spawn_reserve = u()?,
            "spawn_pool" => self.spawn_pool = f()?.clamp(0.0, 1.0),
            "spawn_push" => self.spawn_push = f()?.max(0.0),
            "spawn_push_spread" => self.spawn_push_spread = f()?.clamp(0.0, 8.0),
            "field_force" => self.field_force = f()?,
            "macro" => self.macro_p = f()?,
            "sources" => self.sources = u()?,
            "catalyst" => self.catalyst = f()?,
            "catalyst_half" => self.catalyst_half = f()?,
            "catalyst_pool" => self.catalyst_pool = f()?,
            "convert_rate" => self.convert_rate = f()?,
            "convert_src" => self.convert_src = f()? as u32,
            "convert_dst" => self.convert_dst = f()? as u32,
            "sorb_kon" => self.sorb_kon = f()?,
            "sorb_koff" => self.sorb_koff = f()?,
            "noxious_push" => self.noxious_push = f()?,
            "sun_elong" => self.sun_elong = f()?.max(1.0),
            "inherit" => self.inherit = u()?,
            "corpse" => self.corpse = f()?,
            "corpse_ch" => self.corpse_ch = f()? as i32,
            "bite_tax" => self.bite_tax = f()?,
            "focus" => self.focus = f()?,
            "focus_ref" => self.focus_ref = f()?.max(0.01),
            "focus_ramp" => self.focus_ramp = f()?,
            "diet_k" => self.diet_k = u()?,
            "mineral_frac" => self.mineral_frac = f()?,
            "mineral_div" => self.mineral_div = f()?,
            "mineral_amp" => self.mineral_amp = f()?,
            "mineral_diff" => self.mineral_diff = f()?,
            "mineral_decay" => self.mineral_decay = f()?,
            "soil" => self.soil = u()?,
            "soil_depth" => self.soil_depth = f()?,
            "mineral_leak" => self.mineral_leak = f()?,
            "mineral_tax" => self.mineral_tax = f()?,
            "write_all" => self.write_all = u()?,
            "kin_share" => self.kin_share = f()?,
            "sky_sink" => self.sky_sink = f()?,
            "write_trail" => self.write_trail = f()?,
            "poop" => self.poop = f()?,
            "poop_dist" => self.poop_dist = f()?,
            "poop_decay" => self.poop_decay = f()?,
            "flow_x" => self.flow_x = f()?,
            "flow_y" => self.flow_y = f()?,
            "drift" => self.drift = f()?,
            "biome" => self.biome = f()?,
            "biome_k" => self.biome_k = f()?,
            "biome_round" => self.biome_round = u()?,
            "diff_cap" => self.diff_cap = f()?,
            "poop_ch" => self.poop_ch = f()? as i32,   // -1: waste channels; -2: the first food channel (after the suns)
            "cull" => self.cull = f()?,
            "ladder" => self.ladder = f()?.max(0.0),
            "strips" => self.strips = u()?.max(1),
            "ladder_geo" => self.ladder_geo = u()?,
            "conserve" => self.conserve = f()?.max(0.0),
            "store_leak" => self.store_leak = f()?,
            "push_grad" => self.push_grad = f()?,
            "absorb_r" => self.absorb_r = f()? as u32,
            "absorb_smooth" => self.absorb_smooth = (f()? as u32).min(2),
            "aim_hard" => self.aim_hard = f()?,
            "fade_once" => self.fade_once = f()?,
            "gate_budget" => self.gate_budget = f()?,
            "gate_after" => self.gate_after = f()?,
            "gate_softmax" => self.gate_softmax = f()?,
            "rec_scale" => self.rec_scale = f()?,
            "write_bilinear" => self.write_bilinear = f()?,
            "mlp_start" => self.mlp_start = f()?,
            "sun_decay" => self.sun_decay = f()?,
            "res_layers" => self.res_layers = f()?,
            "aim_signed" => self.aim_signed = f()?,
            "field_force_val" => self.field_force_val = f()?,
            "div_free" => self.div_free = f()?,
            "div_local" => self.div_local = f()?,
            "push_basin" => self.push_basin = f()?,
            "cost_coupling" => self.cost_coupling = f()?,
            "diff_multi" => self.diff_multi = f()?,
            "grad_gain" => self.grad_gain = f()?,
            "poison_leak" => self.poison_leak = f()?,
            "sun_base" => self.sun_base = f()?,
            "push_prop" => self.push_prop = f()?,
            "push_signed" => self.push_signed = f()?,
            "push_sharp" => self.push_sharp = f()?,
            "push_lin" => self.push_lin = f()?,
            "push_free" => self.push_free = f()?,
            "acc_cap" => self.acc_cap = f()?,
            "bounded_tanh" => self.bounded_tanh = u()? != 0,
            "wrap" => self.wrap = f()?,
            "diff_log" => self.diff_log = f()?,
            "nn_motor" => self.nn_motor = f()?,
            "nn_motor_body" => self.nn_motor_body = f()?,
            "signed_sig" => self.signed_sig = f()?,
            "sig_wave" => self.sig_wave = f()?,
            "chem_push" => self.chem_push = f()?,
            "aim_l2" => self.aim_l2 = f()?,
            "heat_immune" => self.heat_immune = f()?,
            "coop_abs" => self.coop_abs = f()?,
            "coop_half" => self.coop_half = f()?,
            "coop_pair" => self.coop_pair = f()?,
            "coop_rho" => self.coop_rho = f()?,
            "mm_abs" => self.mm_abs = f()?,
            "mm_org" => self.mm_org = f()?,
            "jam" => self.jam = f()?,
            "phase_sep" => self.phase_sep = f()?,
            "phase_ch" => self.phase_ch = u()?,
            "phase_hi" => self.phase_hi = f()?,
            "phase_kappa" => self.phase_kappa = f()?,
            "phase_blk" => self.phase_blk = u()?,
            "field_substeps" => self.field_substeps = f()? as u32,
            "write_smooth" => self.write_smooth = f()?,
            "passive_abs" => self.passive_abs = f()?.clamp(0.0, 1.0),
            "xavier_init" => self.xavier_init = f()?,
            "abs_bias_zero" => self.abs_bias_zero = f()?,
            "sun_diff" => self.sun_diff = f()?,
            "steric" => self.steric = f()?,
            "steric_r" => self.steric_r = f()? as u32,
            "steric_blur" => self.steric_blur = f()?,
            "push_r" => self.push_r = f()?,
            "e_move" => self.e_move = f()?,
            "kin_cohere" => self.kin_cohere = f()?,
            "waste_trail" => self.waste_trail = f()?,
            "wake_align" => self.wake_align = f()?,
            "goldilocks" => self.goldilocks = f()?,
            "share_evo" => self.share_evo = u()?,
            "share_bins" => self.share_bins = u()?.max(1),
            "spawn_e" => self.spawn_e = f()?,
            "think_every" => self.think_every = u()?.max(1),
            "field_scale" => self.field_scale = f()?,
            "range_max" => self.range_max = f()?,
            "diff_min" => self.diff_min = f()?,
            "diff_max" => self.diff_max = f()?.min(2.5),
            "long_range" => self.long_range = u()?,
            "long_diff" => self.long_diff = f()?,
            "long_steps" => self.long_steps = u()?,
            "long_decay" => self.long_decay = f()?,
            "field_quad" => self.field_quad = f()?,
            "decay_min" => self.decay_min = f()?,
            "decay_max" => self.decay_max = f()?,
            "assay" => self.assay = match v {
                "capture" => Assay::Capture,
                "decisions" => Assay::Decisions,
                "feedback" => Assay::Feedback,
                "sham" => Assay::Sham,
                _ => bail!("expected --assay capture, decisions, feedback or sham"),
            },
            "assay_rotation" => self.assay_rotation = v.parse()?,
            "assay_arms" => self.assay_arms = u()?,
            "assay_output" => self.assay_output = Some(v.to_owned()),
            "load" => self.load = Some(v.to_string()),
            "save" => self.save = Some(v.to_string()),
            "snap" => self.snap = Some(v.to_string()),
            "snap_zoom" => self.snap_zoom = f()?,
            "video" => self.video = Some(v.to_string()),
            "video_during" => self.video_during = u()? != 0,
            "video_tail" => self.video_tail = u()?,
            "replay" => self.replay = Some(v.to_string()),
            "trace" => self.trace = Some(v.to_string()),
            "replay_during" => self.replay_during = u()? != 0,
            "replay_bursts" => self.replay_bursts = u()?,
            "replay_life" => self.replay_life = u()?,
            "profile" => self.profile = u()?,
            "osc_probe" => self.osc_probe = u()?,
            "frames" => self.frames = u()?,
            "frame_every" => self.frame_every = u()?.max(1),
            "size" => self.size = u()?,
            "zoom" => self.zoom = f()?,
            "cell_r" => self.cell_r = f()?,
            "floor" => self.floor = f()?,
            "push_scale" => self.push_scale = f()?,
            "excrete" => self.excrete = f()?,
            "sense_noise" => self.sense_noise = f()?,
            "crowd_share" => self.crowd_share = f()? as u32,
            "crf" => self.crf = f()? as u32,
            "ev_norm" => self.ev_norm = f()? as u32,
            "rate_min" => self.rate_min = f()?,
            "aim_gain" => self.aim_gain = f()?,
            "colour_mode" => self.colour_mode = f()? as u32,
            "render" => self.render = f()? as u32,
            "waste_mode" => self.waste_mode = f()? as u32,
            "phys" => self.phys = f()?,
            "poison_gain" => self.poison_gain = f()?,
            "crowd_max" => self.crowd_max = f()?,
            "cohere" => self.cohere = f()?,
            "cohere_bias" => self.cohere_bias = f()?,
            "cohere_r" => self.cohere_r = f()?,
            "follow" => self.follow = f()? as u32,
            "look_x" => self.look[0] = f()?,
            "look_y" => self.look[1] = f()?,
            "hud" => self.hud = f()? as u32,
            "push_mode" => self.push_mode = f()? as u32,
            "brain_layers" => self.brain_layers = (f()? as u32).clamp(1, 3),
            "brain_width" => self.brain_width = ((f()? as u32).clamp(32, 128) + 31) / 32 * 32,
            "sense_mut" => self.sense_mut = f()?.clamp(0.0, 1.0),
            "sense_cost" => self.sense_cost = f()?,
            "grow" => self.grow = f()?.max(0.0),
            "grow_step" => self.grow_step = f()?.max(1.0),
            "units_lo" => self.units_lo = f()?.max(0.0),
            "units_hi" => self.units_hi = f()?.max(0.0),
            "div_reg" => self.div_reg = f()?.max(0.0),
            "div_reg_w" => self.div_reg_w = f()?.max(1e-4),
            "coop" => self.coop = u()?.min(2),
            "signals" => self.signals = u()?.min(16),
            "signal_cost" => self.signal_cost = f()?,
            "signal_decay" => self.signal_decay = f()?,
            "signal_pull" => self.signal_pull = f()?,
            _ => bail!("unknown option --{k}"),
        }
        Ok(())
    }
    fn known_traps(&self) -> Vec<String> {
        let mut w = Vec::new();
        // Conservation / energy-accounting exploits
        if self.crowd_share == 0 {
            w.push("--crowd-share 0 lets overlapping cells each take 25% of the same grid square (free-energy exploit); use --crowd-share 2 (half-field quota) or 3 (mass-action full-field quota)".into());
        } else if (self.conserve != 0.0 || self.recycle > 0.0) && (self.crowd_share < 2 || self.strict_energy == 0) {
            w.push("energy conservation (--conserve/--recycle) without --crowd-share 2/3 --strict-energy 1 leaks free energy via overdraw and poison debt".into());
        }
        // Ignition / starvation / impossible division traps
        if self.xavier_init != 0.0 && self.gate_softmax > 0.0 && self.gate_softmax <= 4.0 {
            w.push(format!("--xavier-init 1 with --gate-softmax {:.2} flattens initial gates to ~{:.3}/ch (likely tick-0 starvation); use --xavier-init 0 for sharp 1-hot softmax or --gate-softmax >= 6", self.gate_softmax, self.gate_softmax / F as f32));
        }
        if self.absorb_ctl != 0.0 && self.gate_budget > 0.0 && self.gate_budget <= 8.0 && self.upkeep >= 0.004 {
            w.push(format!("--gate-budget {:.1} with --upkeep {:.4} scales 32 initial random gates down to ~{:.2}/ch (likely tick-0 starvation); use --gate-budget >= 12..14 or lower --upkeep <= 0.0035", self.gate_budget, self.upkeep, self.gate_budget / F as f32));
        }
        if self.n_src == 0 && self.sun_base == 0.0 {
            w.push("--n-src 0 with --sun-base 0 injects zero sunlight energy (guaranteed heat death); set --n-src > 0 or --sun-base > 0".into());
        }
        if self.n_src == 0 && self.recycle > 0.0 && self.recycle / (self.sun_channels.max(1) as f32) < 0.35 {
            w.push(format!("--n-src 0 with --recycle {:.2} across {} sun channels yields only {:.2}/px/ch (may starve newborns)", self.recycle, self.sun_channels, self.recycle / self.sun_channels.max(1) as f32));
        }
        if self.absorb_max > 0.25 {
            w.push(format!("--absorb-max {:.2} exceeds the 0.25*val per-cell uptake cap in neural.wgsl (silently clipped to 0.25)", self.absorb_max));
        }
        if self.balance >= 0.72 {
            w.push(format!("--balance {:.2} discards most tick-0 food before organic channels (16..31) populate (likely extinction); keep --balance in 0.35..0.55", self.balance));
        }
        if self.balance > 0.0 && self.corpse > 0.0 && self.corpse_ch >= 0 && self.corpse_ch < (F / 2) as i32 {
            w.push(format!("--balance {:.2} with --corpse-ch {} deposits corpses in the sun half (0..15) instead of the organic half (16..31)", self.balance, self.corpse_ch));
        }
        if self.load.is_none() && self.focus >= 0.6 && self.focus_ref <= 1.5 && self.focus_ramp == 0.0 {
            w.push(format!("--focus {:.2} with --focus-ref {:.2} and no --focus-ramp heavily penalizes random generalist founders (likely tick-0 starvation); raise --focus-ref or set --focus-ramp", self.focus, self.focus_ref));
        }
        if self.e_cap != 0.0 && self.div_cost + self.corpse >= self.div_min * 8.0 {
            w.push(format!("--div-cost ({:.2}) + --corpse ({:.2}) >= energy cap (8 * --div-min = {:.2}); division is mathematically impossible (set --e-cap 0 or raise --div-min)", self.div_cost, self.corpse, self.div_min * 8.0));
        }
        if self.spawn_reserve >= self.n_max {
            w.push(format!("--spawn-reserve {} >= --particles {} reserves all slots for random spawns, blocking all cell division", self.spawn_reserve, self.n_max));
        }
        // Silent shader bugs & channel collisions
        if self.goldilocks > 0.0 && self.push_free == 0.0 {
            w.push(format!("--goldilocks {:.2} requires --push-free > 0; with --push-free 0 it never matches and silently cuts all food digestion to 0.25x", self.goldilocks));
        }
        if self.aim_hard != 0.0 && self.signals > 0 && self.write_all == 0 {
            w.push(format!("--aim-hard 1 with --signals {} and --write-all 0 zeroes aim on all signal channels (writes cost energy but deposit nothing, breaking catalysis/recoil)", self.signals));
        }
        let nfood = (F as u32).saturating_sub(self.signals.min(F as u32 - 2)) as i32;
        let corpse_aim = self.corpse_ch == -2;
        let eff_corpse_ch = if self.corpse_ch >= 0 { self.corpse_ch } else { nfood - 1 };
        if self.corpse > 0.0 && !corpse_aim && eff_corpse_ch >= nfood {
            w.push(format!("--corpse-ch {} lands in a signal channel (>= {}), which can never be eaten or recycled (energy sink)", eff_corpse_ch, nfood));
        }
        if self.poop > 0.0 && self.dung_ch() >= nfood {
            w.push(format!("--poop-ch {} lands in a signal channel (>= {}), which can never be eaten or recycled (energy sink)", self.dung_ch(), nfood));
        }
        if self.mineral_frac > 0.0 && self.corpse > 0.0 && !corpse_aim && eff_corpse_ch == self.min_ch() as i32 {
            w.push(format!("--corpse-ch {} collides with the non-food mineral channel {} (set an explicit --corpse-ch < {})", eff_corpse_ch, self.min_ch(), self.min_ch()));
        }
        if self.mineral_frac > 0.0 && self.sun_channels > self.min_ch() {
            w.push(format!("--sun-channels {} overlaps the non-food mineral channel {}; reduce --sun-channels below {}", self.sun_channels, self.min_ch(), self.min_ch()));
        }
        // Diffusion, physics, & false-emergence traps
        let eff_diff = {
            let d = self.diff_max.min(0.24).max(self.sun_diff);
            if self.diff_cap > 0.0 { d.min(self.diff_cap) } else { d }
        };
        if self.diff_multi == 0.0 && eff_diff > 0.125 {
            w.push(format!("explicit 5-point diffusion reaches {:.3} > 0.125 (checkerboard overshoot/instability); set --diff-cap 0.125, --diff-max <= 0.125, or --diff-multi 1", eff_diff));
        }
        if self.diff_multi != 0.0 && self.field_substeps == 0 && self.diff_max > 0.15 {
            w.push(format!("--diff-multi 1 with --field-substeps 0 clamps all diffusion to 0.15 (ignoring --diff-max {:.2}); set --field-substeps >= 1", self.diff_max));
        }
        if self.diff_multi != 0.0 && self.diff_log == 0.0 && self.diff_max >= 1.0 && self.field_substeps >= 4 {
            w.push(format!("over-diffused field (--diff-max {:.2} across {} substeps with --diff-log 0) smears cell basins flat into boiling static; prefer --diff-log 1 or --diff-max <= 0.80", self.diff_max, self.field_substeps));
        }
        if self.conserve >= 1.5 && self.waste_mode > 0 {
            w.push(format!("--conserve {:.1} (2nd-Law non-self exhaust) is silently overridden by --waste-mode {}; set --waste-mode 0", self.conserve, self.waste_mode));
        }
        if self.conserve >= 1.5 && self.ev_norm == 0 {
            w.push("--conserve 2 with --ev-norm 0 lets genomes evolve all-positive evc (leaving no evc <= 0 exhaust channels); set --ev-norm 1, 2, or 3".into());
        }
        if self.conserve >= 1.0 && (self.conserve < 1.5 || self.excrete == 0.0) && self.decay_min < 0.004 && self.res > 0 {
            let dens = (self.n_max as f32) / ((self.res * self.res) as f32);
            if dens >= 1.5 {
                w.push(format!("100% metabolic recycling (--conserve {:.0} --excrete 0) with slow --decay-min {:.4} at Fraser density ({:.2} cells/px) floods organic channels into a 4.0+ cap-locked nutrient bath; set --conserve 2 --excrete 0.10..0.25 or --conserve 0", self.conserve, self.decay_min, dens));
            }
        }
        if self.push_absorb != 0.0 && self.div_min >= 1.5 && self.upkeep <= 0.008 {
            w.push(format!("glacial generation timescale (--div-min {:.2} with --upkeep {:.4} yields ~800-1500t/gen); use --div-min 0.4..0.8 for rapid evolution", self.div_min, self.upkeep));
        }
        if self.mut_drake > 0.0 && self.mut_drake < 500.0 && self.brain_layers >= 2 && self.brain_width >= 32 {
            w.push(format!("--mut-drake {:.0} throttles multi-layer brain mutation ~30x slower than OFF_CHEM chemistry, freezing absorb gates at initial bias; use --mut-drake 0", self.mut_drake));
        }
        if self.push_soft != 0.0 {
            w.push("--push-soft is deprecated and a no-op (amplitude-proportional PUSH_ABSORB is already smooth)".into());
        }
        if self.diff_multi != 0.0 && self.field_substeps >= 2 && self.diff_max >= 0.14 && self.field_force > 0.0 {
            w.push(format!("multi-substep diffusion (--diff-multi 1 --field-substeps {} --diff-max {:.2}) with --field-force {:.1} dilutes local morphogen peaks ~19x, turning hollow foam into speckle; prefer --diff-multi 0 --field-substeps 1 --diff-max 0.04..0.10", self.field_substeps, self.diff_max, self.field_force));
        }
        if self.push_absorb != 0.0 && self.gate_softmax > 0.0 && self.field_force == 0.0 && self.push_free == 0.0 && self.push_prop == 0.0 && self.push_lin == 0.0 {
            w.push(format!("--push-absorb 1 with --gate-softmax {:.2} and --field-force 0 makes cells force-blind to all non-eaten cell-emitted channels (ag=0 except toxic poison-leak, driving self-pull < 0); use --push-absorb 0 --field-force 1.5..3.0 --field-force-val 1", self.gate_softmax));
        }
        if self.n_src == 0 && self.sun_base > 0.0 && self.sun_channels <= 8 && self.crowd_share >= 2 && self.ev_norm != 0 && self.conserve == 0.0 && self.corpse == 0.0 && self.steric == 0.0 && self.cohere == 0.0 {
            w.push(format!("uniform ambient light (--n-src 0) with only {} sun channels and empty organic channels under --crowd-share 2 --ev-norm {} lets solitary cells hide all negative evc in dark channels, making dispersal an unbeatable attractor (confetti); use --n-src > 0, populated organic channels (--conserve 2/--corpse), or broad-spectrum radiation shielding (--sun-channels 20..24 --poison-leak 0.10..0.14)", self.sun_channels, self.ev_norm));
        }
        if self.n_src == 0 && self.sun_channels >= 16 && self.res > 0 && (self.n_max as f32) / ((self.res * self.res) as f32) >= 0.85 {
            w.push(format!("high slot density ({:.2} cells/px = {}/{}^2) under broad-spectrum radiation shielding (--sun-channels {}) jams hollow cellular foam wall-to-wall into speckle; keep 0.45..0.68 cells/px", (self.n_max as f32) / ((self.res * self.res) as f32), self.n_max, self.res, self.sun_channels));
        }
        if self.push_absorb != 0.0 && self.field_force == 0.0 && self.n_src > 0 && self.res > 0 {
            let dens = (self.n_max as f32) / ((self.res * self.res) as f32);
            if dens < 1.8 {
                w.push(format!("sparse Fraser density ({:.2} cells/px = {}/{}^2 < 1.8); Fraser worlds need ~2.5-3.0 cells/px (e.g. 576^2 x 1M, 384^2 x 440k, or 320^2 x 300k) so crowding and clearing halos work", dens, self.n_max, self.res));
            }
        }
        if self.e_cap != 0.0 && (self.move_gain >= 0.30 || self.max_speed >= 2.5) && self.write_max > 0.0 {
            w.push(format!("fast kinematics (--move-gain {:.2} --max-speed {:.2}) with --e-cap 1 makes cells outrun their own morphogen basins and drives writers to ~0%; use --e-cap 0 and calmer --move-gain 0.12..0.22 --max-speed 0.5..1.0", self.move_gain, self.max_speed));
        }
        if self.assay == Assay::Decisions && self.age_rate > 0.0 {
            w.push(format!("--assay decisions with --age-rate {:.4} confounds Arm 2 (think=false freezes gates at age 3, bypassing neural senescence and causing artificial immortality); interpret Arm 0 (blind) and Arm 1 (no recurrence) against controls, or run with --age-rate 0 to test Arm 2", self.age_rate));
        }
        if self.grad_gain > 0.25 && self.nn_motor == 0.0 && self.nn_motor_body == 0.0 && self.field_force > 0.0 && self.sun_channels >= 16 {
            w.push(format!("--grad-gain {:.2} (> 0.25) silently replaces sensory input s_x[97] with deterministic speed instead of stochastic noise (and boosts gradient saturation), collapsing Law 1 radiation-shielding foam from 64-80% in-groups to 4-19% mist; keep --grad-gain 0.25", self.grad_gain));
        }
        if self.n_src == 0 && self.sun_base > 0.0 && self.sun_diff == 0.0 && self.push_free >= 20.0 {
            w.push(format!("--n-src 0 with --sun-diff 0 and --push-free {:.1} causes 1-pixel pinhole pinball; set --sun-diff >= 0.4", self.push_free));
        }
        if self.push_basin > 0.0 && (self.gate_budget > 0.0 || self.gate_softmax > 0.0 || self.n_src == 0) {
            w.push(format!("--push-basin {:.1} under gated uptake or uniform light has high extinction and suppresses grouping", self.push_basin));
        }
        if self.biome != 0.0 && self.biome_round == 0 {
            w.push(format!("--biome {:.2} with --biome-round 0 uses a 45-degree striped habitat map that creates fake aligned rod bodies; set --biome-round 1 or --biome 0", self.biome));
        }
        if self.ladder != 1.0 && self.wrap != 0.0 {
            w.push(format!("--ladder {:.1} with --wrap 1 lets Strip-1 cells spill directly into the hardest strip across the wrap seam; use --wrap 0", self.ladder));
        }
        if self.n_src > 0 && self.sun_radius < 0.16 {
            w.push(format!("tiny Gaussian spotlights (--sun-radius {:.2} < 0.16) dictate 1x geometry and herd cells into circular spotlight clouds; use --sun-radius 0.18..0.30", self.sun_radius));
        }
        if self.n_src > 0 {
            let one_sun = (std::f32::consts::PI * (1.517 * self.sun_radius).powi(2) / 4.0).min(0.99);
            let sun_cov = 1.0 - (1.0 - one_sun).powi(self.n_src as i32);
            if sun_cov > 0.96 {
                w.push(format!("wall-to-wall sunlight (--n-src {} x --sun-radius {:.2} covers ~{:.0}% of the map, on-sun ~99%) erases dark space and flattens RNN gradients; reduce --sun-radius or --n-src", self.n_src, self.sun_radius, sun_cov * 100.0));
            }
            if self.sun_base == 0.0 && self.sun_channels > 0 {
                let per_ch = (self.n_src as f32 / self.sun_channels as f32).max(1.0);
                let ch_cov = 1.0 - (1.0 - one_sun).powf(per_ch);
                if ch_cov < 0.65 {
                    w.push(format!("per-channel circular Gaussian spotlight cages (--n-src {} across --sun-channels {} = {:.1} lamps/ch, ~{:.0}% per-channel coverage with --sun-base 0) draw fake drifting circular bubbles and drown cell-to-cell fields; use --n-src 0 --sun-base 0.010..0.025 (or add --sun-base > 0)", self.n_src, self.sun_channels, per_ch, ch_cov * 100.0));
                }
            }
        }
        if self.crowd_share >= 2 && self.upkeep >= 0.006 {
            let est_supply = if self.n_src == 0 {
                self.sun_base * (self.sun_channels as f32)
            } else {
                let area_frac = (std::f32::consts::PI * self.sun_radius * self.sun_radius / 4.0).min(1.0);
                self.sun_base * (self.sun_channels as f32) + 0.6 * self.sun_amp * (self.n_src as f32) * area_frac
            };
            let max_pack = est_supply / self.upkeep;
            if est_supply > 0.0 && max_pack < 10.0 {
                w.push(format!("super-packing starvation ceiling (est sun supply {:.4}/px/t / --upkeep {:.4} = {:.1} cells/px < 10) mathematically blocks Fraser's 50-200 cell condensed cores and R=30-60 px clearing domes under --crowd-share 2; lower --upkeep to 0.0008..0.002", est_supply, self.upkeep, max_pack));
            }
        }
        let sun_px_per_tick = 0.2 * self.sun_speed * (self.res as f32);
        if self.n_src > 0 && sun_px_per_tick > 0.45 {
            w.push(format!("racing suns (mean 0.2 * --sun-speed {:.5} * --res {} = {:.2} px/tick > 0.45) move faster than cells and smear colonies into trailing wakes; keep 0.2 * sun_speed * res <= 0.45", self.sun_speed, self.res, sun_px_per_tick));
        }
        if self.decay_min > 0.005 {
            w.push(format!("short-range-only field decay (--decay-min {:.4} > 0.005) caps diffusion length L <= ~7 px, making Fraser-scale R=25-40 px halos mathematically impossible; keep --decay-min <= 0.005", self.decay_min));
        }
        if self.n_src > 0 && self.sun_elong >= 2.0 && self.sun_speed <= 0.0005 && self.sun_jump == 0 {
            w.push(format!("slow elongated suns (--sun-elong {:.2}, --sun-speed {:.5}, --sun-jump 0) impersonate oval membrane-rimmed cells; check on-sun% or use round/moving/jumping suns", self.sun_elong, self.sun_speed));
        }
        if (self.flow_x != 0.0 || self.flow_y != 0.0) && self.drift > 0.5 {
            w.push(format!("--drift {:.2} with nonzero current sweeps cells passively and suppresses swimmers; keep --drift <= 0.3", self.drift));
        }
        // Brain, evolution, & assay traps
        if self.gate_static >= 5.0 && self.clock == 0.0 && self.think_every % 2 == 0 && self.report_every % 2 == 0 {
            w.push(format!("parity knockout (--gate-static {:.0}) with even --think-every {} and even --report-every {} only samples even ticks, so frozen odd-slot births always read 0; use an odd --report-every", self.gate_static, self.think_every, self.report_every));
        }
        if self.osc_probe > 0 && self.osc_probe < 256 {
            w.push(format!("--osc-probe {} is too short and produces spurious negative autocorrelation dips from mean subtraction; use >= 256", self.osc_probe));
        }
        if self.age_rate > 0.0 && self.brain_layers > 1 && self.fade_once == 0.0 && (self.age_rate >= 0.004 || self.age_death == 0.0) {
            w.push(format!("--age-rate {:.4} with --brain-layers {} and --fade-once 0 compounds ageing across layers (g^{}), silencing deep hidden layers into static biases; set --fade-once 1 or lower --age-rate <= 0.002 with --age-death > 0", self.age_rate, self.brain_layers, self.brain_layers));
        }
        if self.brain_cost >= 1e-4 || (self.brain_cost >= 5e-5 && (self.brain_layers > 1 || self.brain_width > 32 || self.plast > 0.0)) {
            w.push(format!("--brain-cost {:.1e} aggressively prunes brains toward ~1-2 hidden units; use --brain-cost 0 (or <= 1e-5)", self.brain_cost));
        }
        if self.div_reg > 0.0 && self.div_reg < 0.1 {
            w.push(format!("--div-reg {:.4} adds <{:.1}% living cost even in a 100% monoculture (cost scales as 1 + K*f); use 1.0..4.0 for active diversity selection", self.div_reg, self.div_reg * 100.0));
        }
        if self.load.is_none() && self.div_reg >= 1.0 && self.goldilocks == 0.0 && self.catalyst > 0.0 && self.n_init < 80_000 {
            w.push(format!("--div-reg {:.2} from tick 0 in a small Zero-Goldilocks catalyst world (--n-init {}) creates an Allee nucleation barrier; start with --n-init >= 80000 or enable --div-reg in stage 2 via --load", self.div_reg, self.n_init));
        }
        if self.diet_k == 1 && self.sun_channels == 1 && (self.corpse > 0.0 || self.excrete > 0.0 || self.conserve != 0.0) {
            w.push("--diet-k 1 with --sun-channels 1 creates a fitness valley blocking evolution from sunlight to corpses/waste; use --diet-k 0 or >= 2".into());
        }
        if self.signals > 0 && self.write_all != 0 && (self.catalyst > 0.0 || self.signal_cost < 0.25) {
            w.push(format!("--write-all 1 with --signals {} charges full food-energy cost on non-signal aim weight, driving voluntary writes to ~0; use --write-all 0 for cheap signal/enzyme secretion", self.signals));
        }
        if self.recycle > 0.0 && self.conserve != 0.0 && self.spawn_n > 0 && self.spawn_pool == 0.0 && (self.corpse > 0.0 || self.sun_base == 0.0) {
            w.push(format!("--spawn-n {} under --recycle with --spawn-pool 0 fails on empty pixels (spawns silently abort); set --spawn-pool 0.01..0.05 to fund spawns from the pool", self.spawn_n));
        }
        if self.lifespan == 0 && self.age_death == 0.0 && self.cull == 0.0 && self.ticks >= 20_000 {
            w.push("--lifespan 0 with --age-death 0 and --cull 0 gives cells no age/extrinsic mortality (risks slot-cap turnover freeze); set --age-death, --cull, or --lifespan".into());
        }
        if self.mut_rate >= 0.15 && self.mut_scale >= 0.25 {
            w.push(format!("high mutation (--mut-rate {:.2} --mut-scale {:.2}) mutates thousands of weights per division, destroying kin relatedness and multicellular body plans; consider --mut-rate 0.003..0.05", self.mut_rate, self.mut_scale));
        }
        if self.aim_gain <= 2.0 && self.aim_hard == 0.0 && self.aim_l2 == 0.0 && self.aim_signed == 0.0 && self.waste_mode == 0 && (self.excrete > 0.0 || self.conserve != 0.0 || self.write_max > 0.0) {
            w.push(format!("softmax --aim-gain {:.2} smears emissions nearly uniformly across channels (aim-peak ~0.05, no lineage signal); use --aim-gain >= 6, --aim-l2 1, or --aim-hard 1", self.aim_gain));
        }
        // Silent no-op / dead-knob feature mismatches
        if self.sig_wave > 0.0 && self.signals < 2 {
            w.push(format!("--sig-wave {:.2} requires --signals >= 2 (currently {}); wave dynamics are silently disabled", self.sig_wave, self.signals));
        }
        if self.kin_cohere > 0.0 && (self.cohere == 0.0 || self.steric_blur == 0.0) {
            w.push(format!("--kin-cohere {:.2} is silently ignored unless both --cohere != 0 and --steric-blur > 0 (still allocates 4 extra field planes)", self.kin_cohere));
        }
        if self.signed_sig != 0.0 && (self.signals == 0 || (self.aim_l2 == 0.0 && self.sig_wave == 0.0)) {
            w.push("--signed-sig 1 requires --signals > 0 and --aim-l2 1; with softmax aim all deposits stay positive and signal channels never go negative".into());
        }
        if self.catalyst > 0.0 && self.signals == 0 {
            w.push(format!("--catalyst {:.2} has no effect when --signals 0 (enzymes live on signal channels)", self.catalyst));
        }
        if (self.signed_writes != 0.0 || self.aim_signed != 0.0) && self.signals > 0 {
            w.push("--signed-writes / --aim-signed are silently disabled when --signals > 0".into());
        }
        if (self.push_scale - 20.0).abs() > 1e-3 && (self.push_free > 0.0 || self.push_prop > 0.0 || self.push_lin > 0.0) && self.recoil == 0.0 && (self.field_force == 0.0 || self.field_force_val != 0.0) {
            w.push(format!("--push-scale {:.1} is ignored by --push-free/--push-prop/--push-lin (tune those directly instead)", self.push_scale));
        }
        if self.push_signed != 0.0 && self.push_free == 0.0 && self.push_prop == 0.0 && self.push_lin == 0.0 {
            w.push("--push-signed 1 only affects --push-free/--push-prop/--push-lin and is ignored in default push mode".into());
        }
        if self.push_r > 1.0 && self.push_free == 0.0 && self.push_prop == 0.0 {
            w.push(format!("--push-r {:.1} only affects --push-free > 0 or --push-prop > 0 and is silently ignored otherwise", self.push_r));
        }
        if self.predation == 0.0 && (self.kin_bite > 0.0 || self.bite_ahead > 0.0 || self.bite_tax > 0.0 || self.pain != 0.0) {
            w.push("--kin-bite/--bite-ahead/--bite-tax/--pain have no effect when --predation 0".into());
        } else if self.pain != 0.0 && self.nn_motor_body == 0.0 {
            w.push("--pain 1 is only wired into sensory input 99 when --nn-motor-body 1 (currently ignored)".into());
        }
        if self.absorb_ctl == 0.0 && (self.gate_budget > 0.0 || self.gate_softmax > 0.0 || self.passive_abs > 0.0 || self.abs_bias_zero != 0.0) {
            w.push("--gate-budget/--gate-softmax/--passive-abs/--abs-bias-zero have no effect when --absorb-ctl 0".into());
        }
        if self.passive_abs > 0.20 {
            w.push(format!("high --passive-abs {:.2} (> 0.20) overrides the NN absorption gates with a large constant uptake floor (food and poison taken regardless of gates); keep --passive-abs <= 0.10..0.20", self.passive_abs));
        }
        if self.age_death > 0.0 && self.age_rate == 0.0 {
            w.push(format!("--age-death {:.3} has no effect when --age-rate 0 (weights never decay)", self.age_death));
        }
        if self.poop > 0.0 && self.conserve == 0.0 && self.excrete == 0.0 && (self.balance == 0.0 || self.balance_pass == 0.0) {
            w.push(format!("--poop {:.2} gut never fills when --conserve 0 and --excrete 0 (zero waste produced)", self.poop));
        }
        if self.gate_after != 0.0 && self.absorb_r == 0 {
            w.push("--gate-after 1 has no effect when --absorb-r 0".into());
        }
        if self.sense_cost > 0.0 && self.sense_mut == 0.0 {
            w.push(format!("--sense-cost {:.1e} has no effect when --sense-mut 0", self.sense_cost));
        }
        if self.sky_sink > 0.0 && self.mineral_frac == 0.0 {
            w.push(format!("--sky-sink {:.3} has no effect when --mineral-frac 0", self.sky_sink));
        }
        if self.drift != 0.0 && self.flow_x == 0.0 && self.flow_y == 0.0 {
            w.push(format!("--drift {:.2} has no effect when --flow-x 0 and --flow-y 0", self.drift));
        }
        if self.replay_bursts > 0 && !self.replay_during {
            w.push(format!("--replay-bursts {} is silently ignored when --replay-during 0 (records only at the end of the run); set --replay-during 1 to sample bursts across the run", self.replay_bursts));
        }
        w
    }

    fn warn_known_traps(&self) {
        for msg in self.known_traps() {
            eprintln!("warning: {msg}");
        }
    }

    /// Settings that deviate from Fraser Price's minimal field-only setup (DESIGN-fraser.md / spec.md).
    /// Enforced as a hard error when `--strict-fraser 1` is passed.
    pub fn fraser_violations(&self) -> Vec<String> {
        let mut v = Vec::new();
        fn ban_f(v: &mut Vec<String>, name: &str, val: f32, why: &str) {
            if val != 0.0 { v.push(format!("--{name} {val} ({why})")); }
        }
        fn ban_u(v: &mut Vec<String>, name: &str, val: u32, why: &str) {
            if val != 0 { v.push(format!("--{name} {val} ({why})")); }
        }
        // Required Fraser core invariants
        if self.absorb_ctl != 1.0 { v.push(format!("--absorb-ctl {} (Fraser requires NN-gated absorption = 1)", self.absorb_ctl)); }
        if self.crowd_share != 2 && self.crowd_share != 3 { v.push(format!("--crowd-share {} (requires strict field-only sharing = 2 or mass-action full-field = 3)", self.crowd_share)); }
        if self.strict_energy != 1 { v.push("--strict-energy 0 (requires strict energy accounting = 1)".into()); }
        if self.sense_ch == 0.0 { v.push("--sense-ch 0 (Fraser requires per-channel evolved sense ranges = 1)".into()); }
        if self.push_absorb == 0.0 { v.push("--push-absorb 0 (Fraser drives motion from absorption = 1)".into()); }
        if self.push_basin < 0.0 || self.push_basin > 64.0 { v.push(format!("--push-basin {} (admitted absorption-proportional basin force must be in [0, 64])", self.push_basin)); }
        if self.sun_spread < 1 || self.sun_spread > self.sun_channels.min(8) { v.push(format!("--sun-spread {} (solar spectrum spread must be in 1..=min(sun-channels {}, 8))", self.sun_spread, self.sun_channels)); }
        if self.cost_coupling < 0.0 || self.cost_coupling > 0.01 { v.push(format!("--cost-coupling {} (coupling maintenance cost must be in [0, 0.01])", self.cost_coupling)); }
        if self.write_trail < 0.0 || self.write_trail > 2.0 { v.push(format!("--write-trail {} (wake advection offset must be in [0, 2] grid squares)", self.write_trail)); }
        if self.long_range > 8 || self.sun_channels + self.long_range > F as u32 { v.push(format!("--long-range {} (must be 0..=8 and sun-channels + long-range <= {})", self.long_range, F)); }
        if self.long_diff < 0.0 || self.long_diff > 0.15 { v.push(format!("--long-diff {} (per-pass long-range diffusion must be in [0, 0.15])", self.long_diff)); }
        if self.long_steps > 12 { v.push(format!("--long-steps {} (must be 0..=12 extra passes)", self.long_steps)); }
        if self.field_quad < 0.0 || self.field_quad > 0.2 { v.push(format!("--field-quad {} (bimolecular field dissipation must be in [0, 0.2])", self.field_quad)); }
        if self.long_decay < 0.0 || self.long_decay > 0.01 { v.push(format!("--long-decay {} (long-range decay override must be in [0, 0.01], 0=keep world decay)", self.long_decay)); }
        if self.write_frac == 0.0 { v.push("--write-frac 0 (Fraser writes spend a fraction of cell energy = 1)".into()); }
        if self.e_cap != 0.0 { v.push(format!("--e-cap {} (Fraser has uncapped energy = 0)", self.e_cap)); }
        if self.think_every != 1 { v.push(format!("--think-every {} (Fraser thinks every tick = 1)", self.think_every)); }
        if self.lifespan != 0 { v.push(format!("--lifespan {} (Fraser uses evolved ageing --age-rate, not fixed lifespan)", self.lifespan)); }
        ban_f(&mut v, "noise", self.noise, "Fraser has zero movement noise");
        ban_f(&mut v, "sense-noise", self.sense_noise, "Fraser has zero sensory noise");
        // Direct particle interactions & morphology hacks
        ban_f(&mut v, "steric", self.steric, "non-Fraser direct/head-count repulsion");
        ban_f(&mut v, "steric-blur", self.steric_blur, "non-Fraser steric blur");
        ban_f(&mut v, "crowd-max", self.crowd_max, "non-Fraser crowd cap");
        ban_f(&mut v, "cohere", self.cohere, "non-Fraser head-count cohesion");
        ban_f(&mut v, "kin-cohere", self.kin_cohere, "non-Fraser kin cohesion");
        ban_f(&mut v, "wake-align", self.wake_align, "non-Fraser wake alignment");
        ban_f(&mut v, "predation", self.predation, "non-Fraser direct predation");
        ban_f(&mut v, "kin-bite", self.kin_bite, "non-Fraser kin bite");
        ban_f(&mut v, "bite-ahead", self.bite_ahead, "non-Fraser predation");
        ban_f(&mut v, "bite-tax", self.bite_tax, "non-Fraser predation");
        ban_f(&mut v, "pain", self.pain, "non-Fraser predation pain");
        ban_f(&mut v, "nn-motor", self.nn_motor, "Fraser has no NN motor outputs; motion is field-absorption only");
        ban_f(&mut v, "nn-motor-body", self.nn_motor_body, "Fraser has no NN motor outputs");
        // Non-Fraser force & gate overrides
        if self.field_force < 0.0 || self.field_force > 8.0 { v.push(format!("--field-force {} (admitted gradient phoresis K must be in [0, 8])", self.field_force)); }
        ban_f(&mut v, "push-prop", self.push_prop, "non-Fraser force override (use --push-absorb 1)");
        ban_f(&mut v, "push-lin", self.push_lin, "non-Fraser force override (use --push-absorb 1)");
        ban_f(&mut v, "push-free", self.push_free, "non-Fraser force override (use --push-absorb 1)");
        ban_f(&mut v, "push-signed", self.push_signed, "non-Fraser signed push");
        ban_f(&mut v, "push-grad", self.push_grad, "divides push by (val + floor), crushing weak cell-written gradients quadratically");
        ban_f(&mut v, "gate-softmax", self.gate_softmax, "non-Fraser 1-hot gate softmax (blinds 31/32 channels)");
        ban_f(&mut v, "gate-cost", self.gate_cost, "pays cells to close gates on cell-written channels, blinding them to morphogens");
        ban_f(&mut v, "gate-after", self.gate_after, "non-Fraser gate-after");
        ban_f(&mut v, "gate-static", self.gate_static, "non-Fraser static gate ablation");
        ban_u(&mut v, "absorb-r", self.absorb_r, "non-Fraser multi-cell absorption radius");
        ban_f(&mut v, "sense-self", self.sense_self, "overwrites 32/64 gradient inputs with hardcoded static evc cheat-sheet");
        ban_f(&mut v, "sense-inv", self.sense_inv, "collapses 2D (gx, gy) into 1D dot(grad, v_hat), blinding stationary cells");
        if self.rate_min >= 0.99 {
            v.push(format!("--rate-min {} (disables all 32 heritable absorption-rate genes; use < 0.99, e.g. 0.0)", self.rate_min));
        }
        ban_f(&mut v, "res-layers", self.res_layers, "non-Fraser residual layer shortcut");
        if self.conserve > 2.0 { v.push(format!("--conserve {} (valid values: 0=sink, 1=1st-law, 2=1st+2nd-law non-self exhaust)", self.conserve)); }
        // Non-Fraser chemistry, waste & metabolism crutches (pure 1st/2nd-law --conserve 0/1/2 + dissipative --excrete <= 0.35 under --conserve 2, --write-smooth, --gate-budget allowed)
        ban_u(&mut v, "waste-mode", self.waste_mode, "non-Fraser waste routing");
        if self.excrete != 0.0 && !(self.conserve >= 1.5 && self.excrete > 0.0 && self.excrete <= 0.35) {
            v.push(format!("--excrete {} (non-Fraser passive excretion; only allowed in (0, 0.35] as a dissipative 2nd-Law fraction under --conserve 2)", self.excrete));
        }
        if self.corpse != 0.0 && !(self.corpse > 0.0 && self.corpse <= 1.0 && self.corpse_ch == -2) {
            v.push(format!("--corpse {} --corpse-ch {} (hardcoded single-channel corpse; under --strict-fraser 1 only species-specific 1st-Law biomass --corpse (0..1] --corpse-ch -2 is allowed)", self.corpse, self.corpse_ch));
        }
        ban_f(&mut v, "poop", self.poop, "non-Fraser poop gut");
        if self.balance < 0.0 || self.balance > 0.75 { v.push(format!("--balance {} (admitted stoichiometric balance B must be in [0, 0.75])", self.balance)); }
        if self.balance_pass < 0.0 || self.balance_pass > 1.0 { v.push(format!("--balance-pass {} (must be in [0, 1])", self.balance_pass)); }
        ban_f(&mut v, "recycle", self.recycle, "non-Fraser global pool recycling");
        if self.mineral_frac != 0.0 && (self.mineral_frac < 0.05 || self.mineral_frac > 0.75) { v.push(format!("--mineral-frac {} (admitted mineral source fraction must be 0 or in [0.05, 0.75])", self.mineral_frac)); }
        if self.mineral_frac > 0.0 {
            if self.n_src == 0 { v.push("--mineral-frac requires --n-src > 0 (sources feed the mineral channel)".into()); }
            if self.mineral_div <= 0.0 || self.mineral_div > 0.5 { v.push(format!("--mineral-div {} (must be in (0, 0.5])", self.mineral_div)); }
            if self.mineral_amp < 0.1 || self.mineral_amp > 4.0 { v.push(format!("--mineral-amp {} (must be in [0.1, 4])", self.mineral_amp)); }
            if self.mineral_leak < 0.0 || self.mineral_leak > 0.2 { v.push(format!("--mineral-leak {} (must be in [0, 0.2])", self.mineral_leak)); }
            if self.mineral_tax < 0.0 || self.mineral_tax > 1.0 { v.push(format!("--mineral-tax {} (must be in [0, 1])", self.mineral_tax)); }
            if self.mineral_diff > 0.15 { v.push(format!("--mineral-diff {} (must be <= 0.15)", self.mineral_diff)); }
            if self.mineral_decay > 0.05 { v.push(format!("--mineral-decay {} (must be <= 0.05)", self.mineral_decay)); }
            if self.sun_channels as u32 > self.min_ch() { v.push(format!("--sun-channels {} overlaps mineral channel {}", self.sun_channels, self.min_ch())); }
        }
        ban_u(&mut v, "soil", self.soil, "non-Fraser soil");
        ban_f(&mut v, "sky-sink", self.sky_sink, "non-Fraser sky sink");
        ban_f(&mut v, "store-leak", self.store_leak, "non-Fraser storage leak");
        ban_f(&mut v, "goldilocks", self.goldilocks, "non-Fraser Goldilocks potential");
        // Extracellular enzyme lability (admitted 2026-12-30): the last S of the 32 channels are
        // non-energy enzyme fields that cells secrete at a private energy cost (--signal-cost);
        // uptake of food channel c is multiplied by 1 + K * e/(e + H), where e is the local enzyme
        // field (F - S + c % S). Universal catalysis law (extracellular digestion), morphology-
        // agnostic, field-mediated, conservation-safe (enzyme channels are never absorbed and
        // secreting them burns energy). Bounded: S in 1..=8, K in [0, 4], H in [0.005, 1],
        // signal-cost in [0.01, 1], signal-decay in [0, 0.05]; write-all must stay 0.
        if self.signals > 8 {
            v.push(format!("--signals {} (enzyme-lability mode allows 1..=8 non-energy enzyme channels under --strict-fraser 1; {} food channels remain)", self.signals, 32u32.saturating_sub(self.signals)));
        }
        if self.catalyst < 0.0 || self.catalyst > 4.0 {
            v.push(format!("--catalyst {} (enzyme uptake multiplier K allowed in [0, 4] under --strict-fraser 1; max boost 1+K, recommended 0.5..2.0)", self.catalyst));
        }
        if self.catalyst > 0.0 && self.signals == 0 {
            v.push(format!("--catalyst {} requires --signals 1..8 (enzyme channels) under --strict-fraser 1", self.catalyst));
        }
        if self.signals > 0 && self.write_all != 0 {
            v.push(format!("--write-all {} with --signals {} (enzyme secretion uses the write gate into enzyme channels; keep --write-all 0)", self.write_all, self.signals));
        }
        if self.signals > 0 && (self.signal_cost < 0.01 || self.signal_cost > 1.0) {
            v.push(format!("--signal-cost {} (enzyme secretion must cost energy under --strict-fraser 1: keep in [0.01, 1.0])", self.signal_cost));
        }
        if self.catalyst > 0.0 && (self.catalyst_half < 0.005 || self.catalyst_half > 1.0) {
            v.push(format!("--catalyst-half {} (keep enzyme half-saturation in [0.005, 1.0])", self.catalyst_half));
        }
        if self.catalyst_pool != 0.0 && self.catalyst_pool != 1.0 {
            v.push(format!("--catalyst-pool {} (0 = per-channel enzyme pairing, 1 = pooled enzyme activity; only 0 or 1)", self.catalyst_pool));
        }
        if self.catalyst_pool != 0.0 && (self.signals == 0 || self.catalyst <= 0.0) {
            v.push(format!("--catalyst-pool 1 requires --signals 1..8 and --catalyst > 0 (signals {} catalyst {})", self.signals, self.catalyst));
        }
        if self.convert_rate < 0.0 || self.convert_rate > 1.0 {
            v.push(format!("--convert-rate {} must be in [0, 1] (0 = off)", self.convert_rate));
        }
        if self.convert_rate > 0.0 {
            let nfood = (F as u32).saturating_sub(self.signals);
            if self.signals == 0 || self.catalyst <= 0.0 {
                v.push(format!("--convert-rate > 0 requires --signals 1..8 and --catalyst > 0 (signals {} catalyst {})", self.signals, self.catalyst));
            }
            if self.convert_src < self.sun_channels || self.convert_dst < self.sun_channels {
                v.push(format!("--convert-src {} --convert-dst {} must be non-sun food channels (>= sun_channels {})", self.convert_src, self.convert_dst, self.sun_channels));
            }
            if self.convert_src >= nfood || self.convert_dst >= nfood || self.convert_src == self.convert_dst {
                v.push(format!("--convert-src {} --convert-dst {} must be distinct food channels in [sun_channels, {})", self.convert_src, self.convert_dst, nfood));
            }
        }
        if self.sorb_kon < 0.0 || self.sorb_kon > 0.5 || self.sorb_koff < 0.0 || self.sorb_koff > 0.25 {
            v.push(format!("--sorb-kon {} --sorb-koff {} must satisfy kon in [0, 0.5], koff in [0, 0.25]", self.sorb_kon, self.sorb_koff));
        }
        if (self.sorb_kon > 0.0 || self.sorb_koff > 0.0) && (self.sorb_kon <= 0.0 || self.sorb_koff < 0.0005 || self.sorb_kon + self.sorb_koff > 0.5) {
            v.push(format!("--sorb requires kon in (0, 0.5], koff in [0.0005, 0.25] and kon + koff <= 0.5 (got kon {} koff {})", self.sorb_kon, self.sorb_koff));
        }
        if self.noxious_push < 0.0 || self.noxious_push > 2.0 {
            v.push(format!("--noxious-push {} must be in [0, 2] (extra repulsion from evc<0 channels)", self.noxious_push));
        }
        if self.signal_decay < 0.0 || self.signal_decay > 0.05 {
            v.push(format!("--signal-decay {} (keep enzyme decay in [0, 0.05]; 0 = use the channel's random decay)", self.signal_decay));
        }
        if self.coop_abs < 0.0 || self.coop_abs > 4.0 { v.push(format!("--coop-abs {} (Hill-2 cooperative uptake K must be in [0, 4])", self.coop_abs)); }
        if self.coop_half < 0.02 || self.coop_half > 64.0 { v.push(format!("--coop-half {} (Hill half-saturation must be in [0.02, 64] for field- and density-driven Hill uptake)", self.coop_half)); }
        ban_f(&mut v, "coop-pair", self.coop_pair, "non-Fraser paired cooperative absorption (pool mode only; keep 0)");
        if self.coop_rho != 0.0 && self.coop_rho != 1.0 { v.push(format!("--coop-rho {} (must be 0 or 1)", self.coop_rho)); }
        if self.mm_abs < 0.0 || self.mm_abs > 2.0 { v.push(format!("--mm-abs {} (Monod saturation half-constant must be in [0, 2])", self.mm_abs)); }
        if self.mm_org != 0.0 && self.mm_org != 1.0 { v.push(format!("--mm-org {} (must be 0 or 1)", self.mm_org)); }
        if self.jam < 0.0 || self.jam > 64.0 { v.push(format!("--jam {} (crowding friction scale must be in [0, 64] cells/px)", self.jam)); }
        if self.phase_sep < 0.0 || self.phase_sep > 0.1 { v.push(format!("--phase-sep {} (Cahn-Hilliard mobility must be in [0, 0.1])", self.phase_sep)); }
        if self.phase_ch > 8 { v.push(format!("--phase-ch {} (phase separation applies to 0..=8 organic channels)", self.phase_ch)); }
        if self.phase_hi < 0.01 || self.phase_hi > 4.0 { v.push(format!("--phase-hi {} (dense-phase concentration must be in [0.01, 4])", self.phase_hi)); }
        if self.phase_kappa < 0.0 || self.phase_kappa > 8.0 { v.push(format!("--phase-kappa {} (interface coefficient must be in [0, 8])", self.phase_kappa)); }
        if self.phase_blk < 1 || self.phase_blk > 8 { v.push(format!("--phase-blk {} (Cahn-Hilliard block size must be in 1..=8)", self.phase_blk)); }
        // (--signals / --catalyst are admitted above as bounded extracellular enzyme lability)
        ban_f(&mut v, "sig-wave", self.sig_wave, "non-Fraser wave channels");
        ban_f(&mut v, "signed-sig", self.signed_sig, "non-Fraser signed signals");
        ban_f(&mut v, "signed-writes", self.signed_writes, "non-Fraser digging writes");
        ban_f(&mut v, "aim-signed", self.aim_signed, "non-Fraser signed aim");
        ban_f(&mut v, "aim-hard", self.aim_hard, "non-Fraser hard argmax aim");
        ban_f(&mut v, "aim-l2", self.aim_l2, "non-Fraser L2 aim (Fraser uses unit-vector softmax aim)");
        ban_f(&mut v, "waste-trail", self.waste_trail, "non-Fraser waste trail");
        ban_f(&mut v, "write-force", self.write_force, "non-Fraser forced writes");
        ban_f(&mut v, "recoil", self.recoil, "non-Fraser write recoil");
        ban_f(&mut v, "e-move", self.e_move, "non-Fraser e-move");
        ban_f(&mut v, "poison-leak", self.poison_leak, "non-Fraser poison leak");
        ban_f(&mut v, "heat-immune", self.heat_immune, "non-Fraser heat immunity");
        // Fick's-law membrane permeability floor: universal transport law, morphology-agnostic,
        // field-mediated, conservation-safe (all four gatekeeping tests). Admitted 2026-12-30 as a
        // bounded floor so the NN gate can modulate but never fully close uptake/push on any channel.
        if self.passive_abs < 0.0 || self.passive_abs > 0.20 {
            v.push(format!("--passive-abs {} (Fick membrane-permeability floor is allowed under --strict-fraser 1 only in [0, 0.20]; recommended 0.05..0.10)", self.passive_abs));
        }
        ban_f(&mut v, "satiety", self.satiety, "non-Fraser satiety");
        ban_f(&mut v, "focus", self.focus, "non-Fraser generalist focus tax");
        ban_u(&mut v, "diet-k", self.diet_k, "non-Fraser diet-k clamp");
        // Non-Fraser evolutionary & environment shortcuts
        ban_f(&mut v, "div-reg", self.div_reg, "non-Fraser diversity regulator");
        ban_f(&mut v, "div-local", self.div_local, "non-Fraser local division cap");
        ban_f(&mut v, "hgt", self.hgt, "non-Fraser horizontal gene transfer");
        ban_f(&mut v, "merge", self.merge, "non-Fraser cell merge");
        ban_f(&mut v, "kin-share", self.kin_share, "non-Fraser kin sharing");
        ban_u(&mut v, "share-evo", self.share_evo, "non-Fraser evolved sharing");
        ban_f(&mut v, "macro-p", self.macro_p, "non-Fraser macro jumps");
        ban_f(&mut v, "plast", self.plast, "non-Fraser Hebbian plasticity");
        ban_f(&mut v, "clock", self.clock, "non-Fraser evolved clock");
        ban_f(&mut v, "tempo", self.tempo, "non-Fraser evolved tempo");
        ban_f(&mut v, "season-flip", self.season_flip, "non-Fraser binary season flip");
        ban_f(&mut v, "biome", self.biome, "non-Fraser static biome map");
        if self.ladder != 1.0 { v.push(format!("--ladder {} (non-Fraser strip ladder)", self.ladder)); }
        ban_f(&mut v, "flow-x", self.flow_x, "non-Fraser advection current");
        ban_f(&mut v, "flow-y", self.flow_y, "non-Fraser advection current");
        ban_f(&mut v, "drift", self.drift, "non-Fraser current drift");
        if self.sun_base > 0.05 || self.sun_base < 0.0 {
            v.push(format!("--sun-base {} (outside [0, 0.05] gentle edge-to-edge ambient background range)", self.sun_base));
        }
        ban_f(&mut v, "sun-diff", self.sun_diff, "non-Fraser sun diffusion override");
        ban_f(&mut v, "sun-decay", self.sun_decay, "non-Fraser sun decay override");
        if (self.sun_elong - 1.0).abs() > 1e-4 { v.push(format!("--sun-elong {} (non-Fraser elongated suns)", self.sun_elong)); }
        if self.n_src > 0 && self.sun_radius < 0.16 {
            v.push(format!(
                "--sun-radius {} (tiny Gaussian spotlights < 0.16 dictate 1x geometry and herd cells into circular spotlight clouds; require --sun-radius >= 0.16)",
                self.sun_radius
            ));
        }
        if self.n_src > 0 {
            let one_sun = (std::f32::consts::PI * (1.517 * self.sun_radius).powi(2) / 4.0).min(0.99);
            let sun_cov = 1.0 - (1.0 - one_sun).powi(self.n_src as i32);
            if sun_cov > 0.99 {
                v.push(format!(
                    "--n-src {} with --sun-radius {} covers ~{:.1}% of the map (> 99%: wall-to-wall uniform light erases all gradients; reduce --sun-radius or --n-src)",
                    self.n_src, self.sun_radius, sun_cov * 100.0
                ));
            }
        }
        let sun_px_per_tick = 0.2 * self.sun_speed * (self.res as f32);
        if self.n_src > 0 && sun_px_per_tick > 0.45 {
            v.push(format!(
                "--sun-speed {} at --res {} (mean {:.3} px/tick > 0.45: suns move faster than cells and smear colonies into trailing wakes; require 0.2 * sun_speed * res <= 0.45)",
                self.sun_speed, self.res, sun_px_per_tick
            ));
        }
        if self.sun_channels > 12 {
            v.push(format!(
                "--sun-channels {} (> 12 sun channels crowds out the 32-channel cell-morphogen substrate; require --sun-channels <= 12)",
                self.sun_channels
            ));
        }
        if self.decay_min > 0.005 {
            v.push(format!(
                "--decay-min {} (> 0.005 caps diffusion length L <= ~7 px, making Fraser-scale R=25-40 px halos mathematically impossible; require --decay-min <= 0.005)",
                self.decay_min
            ));
        }
        if self.res > 0 {
            let dens = (self.n_max as f32) / ((self.res * self.res) as f32);
            if dens < 1.5 {
                v.push(format!(
                    "--particles {} at --res {} ({:.2} cells/px < 1.5: too sparse for Fraser cellular density; match ~2.5-3.0 cells/px, e.g. 576^2 x 1M, 384^2 x 440k, or 320^2 x 300k)",
                    self.n_max, self.res, dens
                ));
            }
        }
        ban_f(&mut v, "cull", self.cull, "non-Fraser random extrinsic cull");
        v
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) ^ self.0) as u32
    }
    fn f(&mut self) -> f32 {
        (self.next() >> 8) as f32 / (1u32 << 24) as f32
    }
}

/// Same hash as the shader's `pcg`, so the renderer can colour channels alike.
fn pcg(v: u32) -> u32 {
    let s = v.wrapping_mul(747796405).wrapping_add(2891336453);
    let w = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277803737);
    (w >> 22) ^ w
}

fn channel_rgb(c: usize) -> [f32; 3] {
    let h = (pcg((c as u32).wrapping_mul(0x632BE5AB)) & 1023) as f32 / 1023.0 * std::f32::consts::TAU;
    [0.5 + 0.5 * h.cos(), 0.5 + 0.5 * (h - 2.094).cos(), 0.5 + 0.5 * (h + 2.094).cos()]
}

/// The world's fixed, seeded physics: channel rates and sunlight sources.
struct World {
    diff: [f32; F],
    decay: [f32; F],
    src: Vec<([f32; 2], [f32; 4], u32)>, // centre, (ax, ay, wx, wy) drift, channel
    phase: Vec<f32>,
    /// --sun-spread S>1: per-source bitmask of sun channels fed (0 when S=1).
    mask: Vec<u32>,
}

/// Channel subset fed by sun source `s` when `--sun-spread S` > 1: S seed-chosen channels of
/// 0..sun_channels, total light split 1/S (unchanged total supply). S=1 returns 0 (old path).
fn sun_mask(c: &Cfg, s: usize, ch: u32) -> u32 {
    if c.sun_spread <= 1 || ch >= c.sun_channels {
        return 0;
    }
    let mut h = (if c.sun_seed != 0 { c.sun_seed } else { c.seed } as u64)
        ^ ((s as u64) << 32)
        ^ 0xA5A5_5A5A_1234_5678u64;
    let mut nx = || {
        h = h.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = h;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) >> 32
    };
    let mut pool: Vec<u32> = (0..c.sun_channels).collect();
    let k = (c.sun_spread as usize).min(pool.len());
    let mut m = 0u32;
    for i in 0..k {
        let j = i + (nx() as usize) % (pool.len() - i);
        pool.swap(i, j);
        m |= 1u32 << pool[i];
    }
    m
}

impl World {
    fn new(c: &Cfg) -> Self {
        let pick = |s: u32| Rng(0xF1E1D ^ (((if s != 0 { s } else { c.seed }) as u64) << 20));
        let mut r = pick(c.chem_seed);
        let mut diff = [0f32; F];
        let mut decay = [0f32; F];
        let max_d = if c.diff_multi != 0.0 { 2.5 } else { 0.24 };
        let diff_max = c.diff_max.min(max_d);
        for k in 0..F {
            if c.diff_log != 0.0 {
                let d0 = c.diff_min.max(1e-5);
                let d1 = diff_max.max(d0);
                let k0 = c.decay_min.max(1e-5);
                let k1 = c.decay_max.max(k0);
                diff[k] = d0 * (d1 / d0).powf(r.f());
                decay[k] = k0 * (k1 / k0).powf(r.f());
            } else {
                diff[k] = c.diff_min + r.f() * (diff_max - c.diff_min);
                decay[k] = c.decay_min + r.f() * (c.decay_max - c.decay_min);
            }
            if c.signal_decay > 0.0 && k >= F - c.signals as usize {
                decay[k] = c.signal_decay;
            }
            // --poop-ch: dung is a slow channel (least diffusion, least decay), so droppings stay put as pellets.
            if c.poop > 0.0 && c.dung_ch() >= 0 && k == c.dung_ch() as usize {
                diff[k] = c.diff_min.min(0.002).max(1e-5);
                decay[k] = c.poop_decay.max(1e-6);
            }
            if c.sun_diff > 0.0 && k < c.sun_channels as usize {
                diff[k] = c.sun_diff;
            }
            // --diff-cap D: no channel diffuses faster than D per tick. Above 0.125 the explicit step overshoots on the
            // finest (checkerboard) mode and clamping at 0 rectifies it into a persistent checker pattern.
            if c.diff_cap > 0.0 {
                diff[k] = diff[k].min(c.diff_cap);
            }
        }
        if c.n_mineral() > 0 {
            let m = c.min_ch() as usize;
            if c.mineral_diff >= 0.0 { diff[m] = c.mineral_diff; }
            if c.mineral_decay >= 0.0 { decay[m] = c.mineral_decay; }
        }
        // the suns' own stream, past the channels' draws: with both seeds at 0 this is the same stream as before
        let mut r = pick(c.sun_seed);
        for _ in 0..2 * F {
            r.f();
        }
        let mut src = Vec::new();
        let mut phase = Vec::new();
        let mut mask = Vec::new();
        for s in 0..c.n_src as usize {
            // at scale s: centres reach to 0.3/s of the edge, wander 1/s as far (same for s = 1)
            let (ws, cr) = (c.world_scale, if c.wrap != 0.0 { 1.0 } else { 1.0 - 0.3 / c.world_scale });
            let centre = [r.f() * (2.0 * cr) - cr, r.f() * (2.0 * cr) - cr];
            let drift = [(0.2 + r.f() * 0.4) / ws, (0.2 + r.f() * 0.4) / ws, (0.5 + r.f()) * c.sun_speed, (0.5 + r.f()) * c.sun_speed];
            let ch = if s >= c.n_src as usize - c.n_mineral() { c.min_ch() } else { (s as u32) % c.sun_channels };
            src.push((centre, drift, ch));
            phase.push(r.f() * std::f32::consts::TAU);
            mask.push(sun_mask(c, s, ch));
        }
        Self { diff, decay, src, phase, mask }
    }
}

const BIN_SIDE: u64 = 64;

struct SpatialOrder {
    count: wgpu::ComputePipeline,
    prefix: wgpu::ComputePipeline,
    scatter: wgpu::ComputePipeline,
    bin_offset: u64,
    indirect: wgpu::Buffer,
}

impl SpatialOrder {
    fn encode(&self, enc: &mut wgpu::CommandEncoder, bind: &wgpu::BindGroup, jobs: &wgpu::Buffer, slots: u32) {
        enc.clear_buffer(jobs, self.bin_offset, None);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("order live slots"), timestamp_writes: None,
            });
            pass.set_bind_group(0, bind, &[]);
            pass.set_pipeline(&self.count);
            pass.dispatch_workgroups(slots.div_ceil(128), 1, 1);
            pass.set_pipeline(&self.prefix);
            pass.dispatch_workgroups((self.indirect.size() / 12) as u32, 1, 1);
            pass.set_pipeline(&self.scatter);
            pass.dispatch_workgroups(slots.div_ceil(128), 1, 1);
        }
        let bytes = self.indirect.size();
        enc.copy_buffer_to_buffer(jobs, jobs.size() - bytes, &self.indirect, 0, bytes);
    }
}

pub struct Engine {
    gpu: Gpu,
    pub cfg: Cfg,
    world: World,
    pub tick: u32,
    per_buf: u32,
    lay: Lay,
    tiled_weights: bool,
    params: wgpu::Buffer,
    particles: wgpu::Buffer,
    hidden: wgpu::Buffer,
    act: wgpu::Buffer,
    field: wgpu::Buffer,
    field_next: wgpu::Buffer,
    delta: wgpu::Buffer,
    stats: wgpu::Buffer,
    jobs: wgpu::Buffer,
    assay_offset: u64,
    genomes: Vec<wgpu::Buffer>,
    bind: wgpu::BindGroup,
    agent_binds: Vec<wgpu::BindGroup>,
    reverse_field: wgpu::BindGroup,
    reverse_agents: Vec<wgpu::BindGroup>,
    swap_fields: bool,
    sync_loaded_field: bool,
    p_seed: wgpu::ComputePipeline,
    p_field: wgpu::ComputePipeline,
    p_channels: Option<(wgpu::ComputePipeline, u64)>,
    p_recycle: wgpu::ComputePipeline,
    /// --recycle: float index of the pool plane in the field
    recycle_off: u64,
    /// --sorb: word offset and length of the immobile bound organic plane (0 when sorption off)
    bound_off: u64,
    bound_words: u64,
    p_diffuse: wgpu::ComputePipeline,
    p_diffuse_long: wgpu::ComputePipeline,
    p_phase: wgpu::ComputePipeline,
    p_phase_coarse: wgpu::ComputePipeline,
    p_spawn: wgpu::ComputePipeline,
    p_agents: wgpu::ComputePipeline,
    p_fraser: Option<wgpu::ComputePipeline>,
    fraser_defaults: bool,
    p_divide: wgpu::ComputePipeline,
    p_copy: wgpu::ComputePipeline,
    p_demand: wgpu::ComputePipeline,
    spatial: Option<SpatialOrder>,
    p_hgt_pick: wgpu::ComputePipeline,
    p_hgt_copy: wgpu::ComputePipeline,
    p_merge_pick: wgpu::ComputePipeline,
    p_merge_copy: wgpu::ComputePipeline,
    p_free: wgpu::ComputePipeline,
    free_off: u64,
    local_off: u64,
    /// colour mode 6: population mean (row 0) and 1/sd (row 1) of the genome projection
    gnorm: [[f32; 4]; 2],
    dreg: [[f32; 4]; 16],
}

#[derive(Debug, Default, Clone)]
pub struct Stats {
    pub alive: u32,
    pub births: u32,
    pub deaths: u32,
    pub spawns: u32,
    pub energy: f32,
    pub hidden: f32,
    pub write: f32,
    pub speed: f32,
    pub gain: f32,
    pub range: f32,
    pub fidelity: f32,
    pub split: f32,
    /// field dug out per cell per tick (signed writes)
    pub dig: f32,
    /// energy gained by biting, per cell per tick
    pub eat: f32,
    /// --steer-probe: mean actual push, and mean best push along a random direction by gating
    pub steer_now: f32,
    pub steer_best: f32,
    /// --hgt: gene swaps per cell per tick
    pub swaps: f32,
    /// --merge: merges per cell per tick
    pub merges: f32,
    /// --merge: mean heritable merge willingness (0..1)
    pub merge_will: f32,
    pub lost: f32,
    /// --macro: big jumps per cell per tick
    pub macros: f32,
    /// mean turning angle per tick of moving cells (degrees), and the share of cells moving
    pub turn: f32,
    pub moving: f32,
    /// speed distribution over all alive cells (grid squares/tick): bins <0.005, 0.005-0.01, 0.01-0.02,
    /// 0.02-0.04, 0.04-0.08, 0.08-0.16, >=0.16; share above 0.02 this tick; axis alignment cos(4*theta)
    /// among movers (+1 on 0/90-degree axes, -1 on diagonals); mean |acc| (post 1-clamp)
    pub speed_hist: [f32; 7],
    pub fast_now: f32,
    pub axis: f32,
    pub acc_mean: f32,
    /// fixed-point writes near the i32 limit this tick (energy accounting overflow)
    pub ovf: u32,
    /// --gate-static 3: live cells in the frozen half of the lineages
    pub frozen: u32,
    /// --gate-static 5/6: births and deaths of the odd (frozen) slots this tick
    pub frozen_births: u32,
    pub frozen_deaths: u32,
    /// --clock / --tempo / --plast histograms (counts)
    pub clock_h: [u32; 5],
    pub tempo_h: [u32; 5],
    pub plast_h: [u32; 4],
    /// --poop: lumps dropped per cell per tick
    pub poops: f32,
    /// mean net inputs a cell has (100 without --sense-mut) and mean brain parameters
    pub senses: f32,
    pub params: f32,
    /// living-cost multiplier of the commonest genome kind (--div-reg) and the effective number of kinds (1 / sum f^2, max 64)
    pub dreg_max: f32,
    pub kinds: f32,
}

pub fn neural_shader(nbuf: u32, segmented: bool) -> String {
    shader_source(nbuf, segmented, false)
}

fn with_bounded_tanh(source: &str) -> String {
    let mut bounded = source.replace("tanh(", "bounded_tanh(");
    bounded.push_str("\nfn bounded_tanh(x: f32) -> f32 { return tanh(clamp(x, -16.0, 16.0)); }\n");
    bounded
}

fn shader_source(nbuf: u32, segmented: bool, simd: bool) -> String {
    let element = if simd { "array<u32, GW>" } else { "u32" };
    let single_read = if simd { "g0[slot - agent_offset][w]" } else { "g0[(slot - agent_offset) * GW + w]" };
    let single_write = if simd { "g0[slot][w]" } else { "g0[slot * GW + w]" };
    let mut buffers = String::new();
    let mut reads = String::new();
    let mut writes = String::new();
    for i in 0..nbuf {
        let binding = FIRST_GENOME_BINDING + i;
        buffers.push_str(&format!("@group(0) @binding({binding}) var<storage, read_write> g{i}: array<{element}>;\n"));
        let arm = if i + 1 == nbuf { "default".to_string() } else { format!("case {i}u") };
        let word = if simd { "g0[slot - agent_offset][w]".to_string() } else { format!("g{i}[o]") };
        reads.push_str(&format!("{arm}: {{ return {word}; }}\n"));
        writes.push_str(&format!("{arm}: {{ {word} = v; }}\n"));
    }
    let source = include_str!("neural.wgsl")
        .replace("{{AGENT_LANE}}", if simd { "subgroup_invocation_id" } else { "local_invocation_index" })
        .replace("{{CHANNEL_TOTAL}}", if simd { include_str!("channel_simd.wgsl") } else { include_str!("channel_total.wgsl") })
        .replace("{{ONE_GBUF}}", if nbuf == 1 { "true" } else { "false" })
        .replace("{{AGENT_OFFSET}}", if segmented { "var<immediate> agent_offset: u32;" } else { "const agent_offset: u32 = 0u;" })
        .replace("{{SINGLE_READ}}", single_read)
        .replace("{{SINGLE_WRITE}}", single_write)
        .replace("{{GENOME_BUFFERS}}", &buffers)
        .replace("{{GENOME_READ}}", &reads)
        .replace("{{GENOME_WRITE}}", &writes);
    if !simd {
        return source;
    }
    source
        .replace("p.sense_noise", "0.0")
        .replace("p.noise", "0.0")
        .replace("p.brain_cost", "0.0")
        .replace("p.excrete", "0.0")
        .replace("p.lifespan", "0u")
        .replace("p.gate_static", "0.0")
        .replace("p.absorb_ctl", "1.0")
        .replace("p.signed_writes", "0.0")
}

impl Engine {
    pub fn new(cfg: Cfg) -> Result<Self> {
        cfg.assay.validate(&cfg)?;
        let gpu = Gpu::new(Backend::Auto)?;
        let device = &gpu.device;
        let queue = &gpu.queue;
        let n = cfg.n_max as u64;
        let cells = (cfg.res as u64) * (cfg.res as u64);
        let lim = device.limits();
        let mut cap = (lim.max_storage_buffer_binding_size as u64).min(lim.max_buffer_size);
        // ALIFE_GBUF_CAP=bytes: smaller genome buffers (to test the many-buffer path on a small world)
        if let Some(c) = std::env::var("ALIFE_GBUF_CAP").ok().and_then(|v| v.parse::<u64>().ok()) {
            cap = cap.min(c);
        }
        let lay = Lay::new(cfg.brain_width as usize);
        let gwl = lay.gw;
        let per_buf = (cap / (gwl as u64 * 4)).min(n).max(1);
        let nbuf = n.div_ceil(per_buf);
        let max_buffers = NBUF
            .min(lim.max_storage_buffers_per_shader_stage.saturating_sub(FIRST_GENOME_BINDING - 1))
            .min(lim.max_buffers_and_acceleration_structures_per_shader_stage.saturating_sub(FIRST_GENOME_BINDING));
        if nbuf == 0 || nbuf > max_buffers as u64 {
            bail!("{} slots need {} genome buffers (max {max_buffers}); adjust --particles", n, nbuf);
        }
        println!(
            "genomes: {} slots x {} B = {:.1} GB in {} buffers; field {}x{}x{}",
            n,
            gwl * 4,
            (n * gwl as u64 * 4) as f64 / 1e9,
            nbuf,
            cfg.res,
            cfg.res,
            F
        );
        let mut genomes = Vec::new();
        for b in 0..nbuf {
            let slots = per_buf.min(n - b * per_buf);
            genomes.push(storage_init(device, queue, &format!("genomes{b}"), &[], slots * gwl as u64 * 4));
        }
        // F channels + head count per cell; crowd_share 2 adds last tick's demand per channel
        let extra = if cfg.crowd_share >= 2 { F as u64 } else { 0 };
        let channel_clear_bytes = cells * (F as u64 + 1 + extra) * 4;
        // predation: per square, the energy held there and the bite demand
        let extra = extra + if cfg.predation > 0.0 { 2 } else { 0 };
        // kin-aware predation: biters' summed marker (2) and energy-weighted marker (2)
        let extra = extra + if cfg.predation > 0.0 && cfg.kin_bite > 0.0 { 4 } else { 0 };
        // kin sharing: per square, 8 lineage buckets x (energy given, minerals given, head count)
        let extra = extra + if cfg.kin_share > 0.0 { 3 * cfg.share_bins as u64 } else { 0 };
        // kin-selective liquid cohesion (--kin-cohere): 4 blurred hue harmonic planes
        let bound_off = cells * (F as u64 + 1 + extra);
        let extra = extra + if cfg.sorb_kon > 0.0 { F as u64 } else { 0 };
        let kin_cohere_off = cells * (F as u64 + 1 + extra);
        let extra = extra + if cfg.kin_cohere > 0.0 { 4 } else { 0 };
        // hydrodynamic fluid slipstream (--wake-align): 3 viscous momentum/mass planes (px, py, m)
        let wake_off = cells * (F as u64 + 1 + extra);
        let extra = extra + if cfg.wake_align > 0.0 { 3 } else { 0 };
        // --recycle: one more plane; its first words are the energy pool and the sun payout factor
        let recycle_off = cells * (F as u64 + 1 + extra);
        let extra = extra + if cfg.recycle > 0.0 { 1 } else { 0 };
        let fsize = cells * (F as u64 + 1 + extra) * 4;
        let particles = storage_init(device, queue, "particles", &[], n * 32);
        let hidden = storage_init(device, queue, "hidden", &[], n * (NL * lay.h) as u64 * 4);
        // cached outputs, then 4 energy-source averages (--sources), 2 mineral slots, 2 RNN motor slots (not checkpointed)
        // --plast: then PLW (112) floats per cell of learned state
        if (cfg.clock != 0.0 || cfg.tempo > 0.0 || cfg.plast > 0.0) && cfg.sense_ch != 0.0 {
            bail!("--clock/--tempo/--plast keep their genes in the sense-range words: they need --sense-ch 0");
        }
        let act = storage_init(device, queue, "act", &[], n * (ACT as u64 + 10 + if cfg.plast > 0.0 { 112 } else { 0 }) * 4);
        let field = storage_init(device, queue, "field", &[], fsize);
        let field_next = storage_init(device, queue, "field_next", &[], fsize);
        let delta = storage_init(device, queue, "delta", &[], fsize);
        let stats = storage_init(device, queue, "stats", &[], STATS as u64 * 4);
        // division jobs: count + 3 pad, then 4 words per job (MAX_JOBS = 65536 in the shader)
        // gene swap (--hgt): then 3 words per swap job, then a donor key per grid square
        const MAX_JOBS: u64 = 65536;
        let hgt_don = 4 + MAX_JOBS * 4 + 16384 * 3;
        // merging (--merge): receiver keys after the donor keys, then 2 words per merge job
        let mrg_jobs = hgt_don + 2 * cells;
        let jobs_base = if cfg.merge > 0.0 { mrg_jobs + 16384 * 2 } else if cfg.hgt > 0.0 { hgt_don + cells } else { 4 + MAX_JOBS * 4 };
        let use_free = cfg.div_free != 0.0 || cfg.div_local > 0.0;
        anyhow::ensure!(cfg.div_local <= 0.0 || cfg.n_max < (1 << 23),
            "--div-local requires --particles < 8388608");
        let free_off = jobs_base;
        let local_off = if use_free { free_off + 2 + cfg.n_max as u64 } else { jobs_base };
        let assay_offset = if cfg.div_local > 0.0 { local_off + cells } else { local_off };
        let jobs_words = assay_offset + n * match cfg.assay {
            Assay::Decisions => 98,
            Assay::Feedback | Assay::Sham => 1,
            _ => 0,
        };
        anyhow::ensure!(jobs_words * 4 <= (lim.max_storage_buffer_binding_size as u64).min(lim.max_buffer_size),
            "jobs buffer exceeds device limits, reduce --particles");
        let segmented = nbuf > 1
            && device.features().contains(wgpu::Features::IMMEDIATES)
            && lim.max_immediate_size >= 4
            && std::env::var("ALIFE_SEGMENTED_AGENTS").as_deref() != Ok("0");
        let random_inputs = segmented && lay.h == H && cfg.init_w == 1.0 && cfg.xavier_init == 0.0
            && (jobs_words + n) * 4 <= lim.max_storage_buffer_binding_size as u64
            && gpu.adapter.get_info().name == "Apple M5 Max"
            && std::env::var("ALIFE_RANDOM_INPUTS").as_deref() != Ok("0");
        let tiled_weights = segmented && lay.h == H && cfg.plast == 0.0
            && gpu.adapter.get_info().name == "Apple M5 Max"
            && std::env::var("ALIFE_TILE_WEIGHTS").as_deref() != Ok("0");
        if tiled_weights { log::info!("agents: tiled deep and output weights"); }
        let key_words = if random_inputs { n } else { 0 };
        let slot_start = jobs_words + key_words;
        let bin_words = nbuf * BIN_SIDE * BIN_SIDE;
        let job_limit = (lim.max_storage_buffer_binding_size as u64).min(lim.max_buffer_size) / 4;
        let mark_slots = tiled_weights && cfg.n_init < cfg.n_max / 2
            && cfg.tempo == 0.0 && !use_free
            && slot_start + n + bin_words + n + 3 * nbuf <= job_limit
            && std::env::var("ALIFE_SLOT_MARKS").as_deref() != Ok("0");
        let bin_start = slot_start + if mark_slots { n } else { 0 };
        let live_start = bin_start + bin_words;
        let sorted_words = live_start + n + 3 * nbuf;
        let sort_slots = segmented && gpu.adapter.get_info().backend == wgpu::Backend::Metal
            && sorted_words <= job_limit
            && n.div_ceil(128) <= lim.max_compute_workgroups_per_dimension as u64
            && std::env::var("ALIFE_SPATIAL_ORDER").as_deref() != Ok("0");
        let words = if sort_slots { sorted_words } else { slot_start };
        let jobs = storage_init(device, queue, "jobs", &[], words * 4);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("neural-params"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let vis = wgpu::ShaderStages::COMPUTE;
        let mut entries = vec![uniform_entry(0, vis)];
        for b in 1..(FIRST_GENOME_BINDING + nbuf as u32) {
            entries.push(storage_entry(b, b == 4, vis));
        }
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("neural"), entries: &entries });
        let mut be = vec![
            wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: particles.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: hidden.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: act.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: field.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: field_next.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: delta.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: stats.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 8, resource: jobs.as_entire_binding() },
        ];
        for (b, g) in genomes.iter().enumerate() {
            let bi = FIRST_GENOME_BINDING + b as u32;
            be.push(wgpu::BindGroupEntry { binding: bi, resource: g.as_entire_binding() });
        }
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("neural"), layout: &layout, entries: &be });
        let mut reversed = be.clone();
        reversed[4].resource = field_next.as_entire_binding();
        reversed[5].resource = field.as_entire_binding();
        let reverse_field = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("reverse field"), layout: &layout, entries: &reversed,
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("neural"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        // brain width: the shader derives every genome offset from H
        let want = cfg.coop == 1 || (cfg.coop == 2 && lay.h > 32 && cfg.plast == 0.0);
        let coop = want && gpu.subgroup32;
        anyhow::ensure!(!coop || cfg.assay != Assay::Feedback, "feedback trials require --coop 0");
        anyhow::ensure!(!coop || cfg.plast == 0.0, "--plast requires --coop 0");
        if want && !coop {
            eprintln!("--coop: this GPU has no 32-wide subgroups; using the per-lane brain");
        }
        let make_source = |count, segmented, simd| {
            let src = shader_source(count, segmented, simd).replacen("const H: u32 = 32u;", &format!("const H: u32 = {}u;", lay.h), 1);
            let src = if cfg.bounded_tanh { with_bounded_tanh(&src) } else { src };
            if coop {
                src.replacen("fn lane_sum(v: f32) -> f32 { return v; }", "fn lane_sum(v: f32) -> f32 { return subgroupAdd(v); }", 1)
            } else {
                src
            }
        };
        let module = gpu.shader("neural", &make_source(nbuf as u32, false, false));
        // Pipeline constants: features compiled in only when on, so runs without them keep their
        // exact old arithmetic.
        let consts: Vec<(&str, f64)> = vec![
            ("SENSE_CH", if cfg.sense_ch != 0.0 { 1.0 } else { 0.0 }),
            ("WRITE_FRAC", if cfg.write_frac != 0.0 { 1.0 } else { 0.0 }),
            ("PUSH_ABSORB", if cfg.push_absorb != 0.0 { 1.0 } else { 0.0 }),
            ("WRITE_FORCE", if cfg.write_force != 0.0 { 1.0 } else { 0.0 }),
            ("WRITE_SMOOTH", if cfg.write_smooth != 0.0 { 1.0 } else { 0.0 }),
            ("PASSIVE_ABS", cfg.passive_abs as f64),
            ("XAVIER_INIT", if cfg.xavier_init != 0.0 { 1.0 } else { 0.0 }),
            ("FREEZE_ALL", if cfg.gate_static >= 2.0 && cfg.gate_static < 3.0 { 1.0 } else { 0.0 }),
            ("FREEZE_HALF", if cfg.gate_static >= 3.0 { 1.0 } else { 0.0 }),
            ("FREEZE_SHAM", if cfg.gate_static == 4.0 || cfg.gate_static == 6.0 { 1.0 } else { 0.0 }),
            ("FREEZE_PARITY", if cfg.gate_static >= 5.0 { 1.0 } else { 0.0 }),
            ("SEASON_FLIP", if cfg.season_flip > 0.0 { 1.0 } else { 0.0 }),
            ("PREDATION", if cfg.predation > 0.0 { 1.0 } else { 0.0 }),
            ("BITE_MAX", cfg.predation as f64),
            ("BITE_EFF", cfg.bite_eff as f64),
            ("PRED_OFF", (cfg.res as u64 * cfg.res as u64 * (F as u64 + 1 + if cfg.crowd_share >= 2 { F as u64 } else { 0 })) as f64),
            ("HGT", if cfg.hgt > 0.0 { 1.0 } else { 0.0 }),
            ("HGT_P", cfg.hgt as f64),
            ("HGT_LEN", cfg.hgt_len.clamp(1, gwl as u32) as f64),
            ("HGT_DON", hgt_don as f64),
            ("MERGE", if cfg.merge > 0.0 { 1.0 } else { 0.0 }),
            ("AGE_DEATH", if cfg.age_death > 0.0 { 1.0 } else { 0.0 }),
            ("AGE_DEATH_AT", if cfg.age_death > 0.0 { cfg.age_death as f64 } else { 0.05 }),
            ("RECOIL", if cfg.recoil > 0.0 { 1.0 } else { 0.0 }),
            ("RECOIL_K", if cfg.recoil > 0.0 { cfg.recoil as f64 } else { 1.0 }),
            ("KIN_PRED", if cfg.kin_bite > 0.0 && cfg.predation > 0.0 { 1.0 } else { 0.0 }),
            ("KIN_BITE_COST", if cfg.kin_bite > 0.0 { cfg.kin_bite as f64 } else { 0.0 }),
            ("SATIETY", cfg.satiety.max(0.0) as f64),
            ("BALANCE", cfg.balance as f64),
            ("BAL_PASS", cfg.balance_pass as f64),
            ("COOP", coop as u32 as f64),
            ("SPAWN_REPLACE", cfg.spawn_replace as f64),
            ("SPAWN_RESERVE", cfg.spawn_reserve.min(cfg.n_max) as f64),
            ("SPAWN_POOL", cfg.spawn_pool as f64),
            ("SPAWN_PUSH", cfg.spawn_push as f64),
            ("SPAWN_SPREAD", cfg.spawn_push_spread as f64),
            ("FIELD_FORCE", cfg.field_force as f64),
            ("MACRO_P", cfg.macro_p as f64),
            ("SOURCES", if cfg.sources != 0 { 1.0 } else { 0.0 }),
            ("SUN_CH", cfg.sun_channels as f64),
            ("SUN_SPREAD", cfg.sun_spread.max(1) as f64),
            ("GRAD_CROSS", if cfg.grad_cross != 0 { 1.0 } else { 0.0 }),
            ("WASTE_ORG", if cfg.waste_org != 0 { 1.0 } else { 0.0 }),
            ("COST_COUPLING", cfg.cost_coupling.max(0.0) as f64),
            ("CATALYST", if cfg.signals > 0 { cfg.catalyst as f64 } else { 0.0 }),
            ("CAT_HALF", cfg.catalyst_half.max(1e-4) as f64),
            ("CATALYST_POOL", if cfg.catalyst_pool != 0.0 { 1.0 } else { 0.0 }),
            ("CONVERT_RATE", cfg.convert_rate as f64),
            ("CONVERT_SRC", cfg.convert_src as f64),
            ("CONVERT_DST", cfg.convert_dst as f64),
            ("SORB", if cfg.sorb_kon > 0.0 { 1.0 } else { 0.0 }),
            ("BOUND_OFF", if cfg.sorb_kon > 0.0 { bound_off as f64 } else { 0.0 }),
            ("SORB_KON", cfg.sorb_kon as f64),
            ("SORB_KOFF", cfg.sorb_koff as f64),
            ("NOXIOUS_PUSH", cfg.noxious_push as f64),
            ("SUN_ELONG", cfg.sun_elong as f64),
            ("INHERIT", if cfg.inherit != 0 { 1.0 } else { 0.0 }),
            ("CORPSE", cfg.corpse as f64),
            ("CORPSE_CH", (if cfg.corpse_ch >= 0 { cfg.corpse_ch as usize } else { F - (cfg.signals as usize).min(F - 2) - 1 }) as f64),
            ("CORPSE_AIM", if cfg.corpse_ch == -2 { 1.0 } else { 0.0 }),
            ("BITE_TAX", cfg.bite_tax as f64),
            ("FOCUS", cfg.focus as f64),
            ("FOCUS_REF", cfg.focus_ref as f64),
            ("FOCUS_RAMP", cfg.focus_ramp as f64),
            ("DIET_K", cfg.diet_k as f64),
            ("MINERAL", if cfg.mineral_frac > 0.0 { 1.0 } else { 0.0 }),
            ("MIN_CH", cfg.min_ch() as f64),
            ("N_DIV", cfg.mineral_div as f64),
            ("N_LEAK", cfg.mineral_leak as f64),
            ("N_TAX", cfg.mineral_tax as f64),
            ("WRITE_ALL", if cfg.write_all != 0 { 1.0 } else { 0.0 }),
            ("KIN_SHARE", cfg.kin_share as f64),
            ("SKY_SINK", cfg.sky_sink as f64),
            ("WRITE_TRAIL", cfg.write_trail as f64),
            ("POOP", cfg.poop.max(0.0) as f64),
            ("POOP_DIST", cfg.poop_dist as f64),
            ("FLOW_X", cfg.flow_x.clamp(-0.45, 0.45) as f64),
            ("FLOW_Y", cfg.flow_y.clamp(-0.45, 0.45) as f64),
            ("DRIFT", cfg.drift as f64),
            ("BIOME", cfg.biome as f64),
            ("BIOME_K", cfg.biome_k.round().max(1.0) as f64),
            ("BIOME_ROUND", if cfg.biome_round != 0 { 1.0 } else { 0.0 }),
            ("POOP_CH", cfg.dung_ch().min(F as i32 - 1) as f64),
            ("BIN_SIDE", BIN_SIDE as f64),
            ("SLOT_START", if sort_slots && mark_slots { slot_start as f64 } else { 0.0 }),
            ("BIN_START", bin_start as f64),
            ("LIVE_START", if sort_slots { live_start as f64 } else { 0.0 }),
            ("TILE_WEIGHTS", tiled_weights as u32 as f64),
            ("RANDOM_KEYS", if random_inputs { jobs_words as f64 } else { 0.0 }),
            ("GUT_OFF", (n * (ACT as u64 + 8)) as f64),
            ("CULL", cfg.cull as f64),
            ("LADDER", cfg.ladder as f64),
            ("STRIPS", cfg.strips as f64),
            ("LADDER_GEO", if cfg.ladder_geo != 0 { 1.0 } else { 0.0 }),
            ("CONSERVE", if cfg.conserve != 0.0 { 1.0 } else { 0.0 }),
            ("CONSERVE_2ND", if cfg.conserve >= 1.5 { 1.0 } else { 0.0 }),
            ("STORE_LEAK", cfg.store_leak as f64),
            ("PUSH_GRAD", cfg.push_grad as f64),
            ("ABSORB_R", cfg.absorb_r as f64),
            ("ABSORB_SMOOTH", cfg.absorb_smooth as f64),
            ("AIM_HARD", if cfg.aim_hard != 0.0 { 1.0 } else { 0.0 }),
            ("FADE_ONCE", if cfg.fade_once != 0.0 { 1.0 } else { 0.0 }),
            ("GATE_BUDGET", cfg.gate_budget as f64),
            ("GATE_AFTER", if cfg.gate_after != 0.0 { 1.0 } else { 0.0 }),
            ("GATE_SOFTMAX", cfg.gate_softmax as f64),
            ("REC_SCALE", cfg.rec_scale as f64),
            ("WRITE_BILINEAR", if cfg.write_bilinear != 0.0 { 1.0 } else { 0.0 }),
            ("MLP_START", if cfg.mlp_start != 0.0 { 1.0 } else { 0.0 }),
            ("SUN_DECAY", cfg.sun_decay as f64),
            ("WASTE_NONSELF", if cfg.waste_mode == 2 || cfg.waste_mode == 3 { 1.0 } else { 0.0 }),
            ("RES_LAYERS", if cfg.res_layers != 0.0 { 1.0 } else { 0.0 }),
            ("AIM_SIGNED", if cfg.aim_signed != 0.0 { 1.0 } else { 0.0 }),
            ("FF_VAL", if cfg.field_force_val != 0.0 { 1.0 } else { 0.0 }),
            ("DIV_FREE", if use_free { 1.0 } else { 0.0 }),
            ("DIV_LOCAL", cfg.div_local.max(0.0) as f64),
            ("LOCAL_OFF", local_off as f64),
            ("PUSH_BASIN", cfg.push_basin.max(0.0) as f64),
            ("DIFF_MULTI", if cfg.diff_multi != 0.0 { 1.0 } else { 0.0 }),
            ("DIFF_SUBS", cfg.field_substeps as f64),
            ("LONG_N", cfg.long_range as f64),
            ("LONG_D", cfg.long_diff.clamp(0.0, 0.15) as f64),
            ("LONG_K", cfg.long_decay.max(0.0) as f64),
            ("QUAD_K", cfg.field_quad.max(0.0) as f64),
            ("GRAD_GAIN", cfg.grad_gain as f64),
            ("ASSAY_BASE", if cfg.assay.active() { assay_offset as f64 } else { 0.0 }),
            ("ASSAY_ROTATION", cfg.assay_rotation as f64),
            ("ASSAY_ARMS", cfg.assay_arms as f64),
            ("TEST_DECISIONS", (cfg.assay == Assay::Decisions) as u8 as f64),
            ("TEST_FEEDBACK", (cfg.assay == Assay::Feedback) as u8 as f64),
            ("FREE_OFF", free_off as f64),
            ("POISON_LEAK", cfg.poison_leak as f64),
            ("SUN_BASE", cfg.sun_base as f64),
            ("PUSH_PROP", cfg.push_prop as f64),
            ("PUSH_SIGNED", if cfg.push_signed != 0.0 { 1.0 } else { 0.0 }),
            ("PUSH_SHARP", cfg.push_sharp as f64),
            ("PUSH_LIN", cfg.push_lin as f64),
            ("PUSH_FREE", cfg.push_free as f64),
            ("ACC_CAP", cfg.acc_cap.max(1e-3) as f64),
            ("WRAP_POS", if cfg.wrap != 0.0 { 1.0 } else { 0.0 }),
            ("NN_MOTOR", cfg.nn_motor as f64),
            ("NN_MOTOR_BODY", if cfg.nn_motor_body != 0.0 { 1.0 } else { 0.0 }),
            ("SIGNED_SIG", if cfg.signed_sig != 0.0 { 1.0 } else { 0.0 }),
            ("SIG_WAVE", cfg.sig_wave as f64),
            ("CHEM_PUSH", cfg.chem_push as f64),
            ("AIM_L2", if cfg.aim_l2 != 0.0 { 1.0 } else { 0.0 }),
            ("HEAT_IMMUNE", if cfg.heat_immune != 0.0 { 1.0 } else { 0.0 }),
            ("COOP_ABS", cfg.coop_abs as f64),
            ("COOP_HALF", cfg.coop_half as f64),
            ("COOP_PAIR", if cfg.coop_pair != 0.0 { 1.0 } else { 0.0 }),
            ("COOP_RHO", if cfg.coop_rho != 0.0 { 1.0 } else { 0.0 }),
            ("MM_ABS", cfg.mm_abs as f64),
            ("MM_ORG", if cfg.mm_org != 0.0 { 1.0 } else { 0.0 }),
            ("JAM", cfg.jam as f64),
            ("PHASE_SEP", cfg.phase_sep as f64),
            ("PHASE_CH", cfg.phase_ch as f64),
            ("PHASE_HI", cfg.phase_hi as f64),
            ("PHASE_KAPPA", cfg.phase_kappa as f64),
            ("PHASE_BLK", cfg.phase_blk.max(1) as f64),
            ("ABS_BIAS_ZERO", if cfg.abs_bias_zero != 0.0 { 1.0 } else { 0.0 }),
            ("SENSE_INV", cfg.sense_inv as f64),
            ("INPUT_NOISE", cfg.input_noise as f64),
            ("SENSE_SELF", cfg.sense_self as f64),
            ("MUT_DRAKE", cfg.mut_drake as f64),
            ("GATE_COST", cfg.gate_cost as f64),
            ("STERIC", cfg.steric as f64),
            ("STERIC_R", cfg.steric_r.max(1) as f64),
            ("STERIC_BLUR", cfg.steric_blur as f64),
            ("PUSH_R", cfg.push_r as f64),
            ("E_MOVE", cfg.e_move as f64),
            ("KIN_COHERE", if cfg.cohere != 0.0 { cfg.kin_cohere as f64 } else { 0.0 }),
            ("KIN_COHERE_OFF", kin_cohere_off as f64),
            ("WASTE_TRAIL", cfg.waste_trail as f64),
            ("WAKE_ALIGN", cfg.wake_align as f64),
            ("WAKE_OFF", wake_off as f64),
            ("FID_RATE", cfg.fid_rate as f64),
            ("RECYCLE", if cfg.recycle > 0.0 { 1.0 } else { 0.0 }),
            ("RECYCLE_OFF", if cfg.recycle > 0.0 { recycle_off as f64 } else { 0.0 }),
            ("RECYCLE_KMAX", (cfg.sun_cap / cfg.sun_amp.max(cfg.sun_base).max(1e-6)).clamp(1.0, 20.0) as f64),
            ("RECYCLE_RATE", cfg.recycle_rate.clamp(0.0, 1.0) as f64),
            ("RECYCLE_WASTE", cfg.recycle_waste.clamp(0.0, 1.0) as f64),
            ("STRICT_ENERGY", cfg.strict_energy as f64),
            ("RECYCLE_REG", if cfg.recycle > 0.0 { cfg.recycle_regions as f64 } else { 1.0 }),
            ("BITE_AHEAD", cfg.bite_ahead as f64),
            ("CLOCK", if cfg.clock != 0.0 { 1.0 } else { 0.0 }),
            ("TEMPO", cfg.tempo.max(0.0) as f64),
            ("PLAST", cfg.plast.max(0.0) as f64),
            ("PLAST_OFF", if cfg.plast > 0.0 { (n * (ACT as u64 + 10)) as f64 } else { 0.0 }),
            ("PLAST_DECAY", cfg.plast_decay as f64),
            ("PLAST_NOISE", cfg.plast_noise as f64),
            ("PLAST_LAMBDA", cfg.plast_lambda.clamp(0.0, 0.99) as f64),
            ("PAIN", if cfg.pain != 0.0 && cfg.predation > 0.0 { 1.0 } else { 0.0 }),
            ("GOLDILOCKS", cfg.goldilocks as f64),
            ("SHARE_EVO", if cfg.share_evo != 0 { 1.0 } else { 0.0 }),
            ("SHARE_BINS", cfg.share_bins as f64),
            ("SHARE_PIPE", if cfg.share_evo == 2 { 1.0 } else { 0.0 }),
            ("SHARE_OFF", (cfg.res as u64 * cfg.res as u64 * (F as u64 + 1 + if cfg.crowd_share >= 2 { F as u64 } else { 0 } + if cfg.predation > 0.0 { 2 } else { 0 } + if cfg.predation > 0.0 && cfg.kin_bite > 0.0 { 4 } else { 0 })) as f64),
            ("N_FOOD", (F as u32 - cfg.signals.min(F as u32 - 2)) as f64),
            ("MERGE_P", cfg.merge as f64),
            ("MRG_JOBS", mrg_jobs as f64),
            ("STEER_PROBE", if cfg.steer_probe != 0.0 { 1.0 } else { 0.0 }),
            ("NO_ECAP", if cfg.e_cap == 0.0 { 1.0 } else { 0.0 }),
            ("SENSE_MUT", cfg.sense_mut as f64),
            ("SENSE_COST", cfg.sense_cost as f64),
            ("GROW", cfg.grow as f64),
            ("GROW_STEP", cfg.grow_step as f64),
            ("UNITS_LO", cfg.units_lo as f64),
            ("UNITS_HI", cfg.units_hi as f64),
            ("DIV_REG", cfg.div_reg as f64),
            ("DIV_REG_W", cfg.div_reg_w as f64),
            ("FIELD_COMPETE", if cfg.crowd_share >= 2 { 1.0 } else { 0.0 }),
        ];
        let mk = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions { constants: &consts, ..Default::default() },
                cache: None,
            })
        };
        let p_seed = mk("seed_pass");
        let p_field = mk("field_step");
        let p_channels = (cfg.recycle == 0.0
            && gpu.adapter.get_info().backend == wgpu::Backend::Metal
            && std::env::var("ALIFE_FIELD_CHANNELS").as_deref() != Ok("0"))
            .then(|| (mk("field_channels"), channel_clear_bytes));
        let spatial = sort_slots.then(|| {
            log::info!("agents: spatial order with indirect dispatch");
            SpatialOrder {
                count: mk("count_live"),
                prefix: mk("prefix_live"),
                scatter: mk("order_live"),
                bin_offset: bin_start * 4,
                indirect: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("live dispatch sizes"),
                    size: 12 * nbuf,
                    usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
            }
        });
        let p_recycle = mk(if cfg.recycle_regions > 1 { "recycle_step_reg" } else { "recycle_step" });
        let p_diffuse = mk("field_diffuse");
        let p_diffuse_long = mk("field_diffuse_long");
        let p_phase = mk("field_phase");
        let p_phase_coarse = mk("field_phase_coarse");
        let p_spawn = mk("spawn");
        let mut agent_binds = Vec::new();
        let mut reverse_agents = Vec::new();
        let swap_fields = cfg.recycle == 0.0
            && gpu.adapter.get_info().backend == wgpu::Backend::Metal
            && std::env::var("ALIFE_SWAP_FIELDS").as_deref() != Ok("0");
        let fraser_defaults = cfg.fraser_defaults() && tiled_weights
            && device.features().contains(crate::gpu::SIMD_FEATURES)
            && std::env::var("ALIFE_SIMD_TOTAL").as_deref() != Ok("0");
        let (p_agents, p_demand, p_fraser) = if segmented {
            if random_inputs { log::info!("agents: regenerate random input weights"); }
            log::info!("agents: one dispatch per genome buffer ({nbuf})");
            let first = FIRST_GENOME_BINDING as usize;
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("agents"), entries: &entries[..=first],
            });
            be.truncate(first + 1);
            reversed.truncate(first + 1);
            for g in &genomes {
                be[first].resource = g.as_entire_binding();
                if swap_fields {
                    reversed[first].resource = g.as_entire_binding();
                    reverse_agents.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("reverse agents"), layout: &layout, entries: &reversed,
                    }));
                }
                agent_binds.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("agents"), layout: &layout, entries: &be,
                }));
            }
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("agents"), bind_group_layouts: &[Some(&layout)], immediate_size: 4,
            });
            let module = gpu.shader("agents", &make_source(1, true, false));
            let per_genome = |module: &wgpu::ShaderModule, name: &str, constants: &[(&str, f64)]| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&layout),
                module,
                entry_point: Some(name),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants,
                    zero_initialize_workgroup_memory: false,
                },
                cache: None,
            });
            let p_fraser = (cfg.fraser_modes()
                && gpu.adapter.get_info().name == "Apple M5 Max"
                && std::env::var("ALIFE_FRASER_MODES").as_deref() != Ok("0"))
                .then(|| {
                    let mut modes = consts.clone();
                    modes.push(("FRASER_MODES", 1.0));
                    if fraser_defaults {
                        let shader = gpu.shader("simd agents", &make_source(1, true, true));
                        let pipeline = per_genome(&shader, "agents", &modes);
                        if pipeline.get_subgroup_size() == Some(32) {
                            log::info!("agents: 32-lane channel reduction");
                            return pipeline;
                        }
                    }
                    per_genome(&module, "agents", &modes)
                });
            (per_genome(&module, "agents", &consts), per_genome(&module, "demand", &consts), p_fraser)
        } else {
            (mk("agents"), mk("demand"), None)
        };
        let p_divide = mk("divide");
        let p_copy = mk("divide_copy");
        let p_hgt_pick = mk("hgt_pick");
        let p_hgt_copy = mk("hgt_copy");
        let p_merge_pick = mk("merge_pick");
        let p_merge_copy = mk("merge_copy");
        let p_free = mk("free_collect");
        let world = World::new(&cfg);
        let sorb_words = if cfg.sorb_kon > 0.0 { cells * F as u64 } else { 0 };
        let mut eng = Self {
            gpu,
            cfg,
            world,
            tick: 0,
            per_buf: per_buf as u32,
            lay,
            tiled_weights,
            params,
            particles,
            hidden,
            act,
            field,
            field_next,
            delta,
            stats,
            jobs,
            genomes,
            bind,
            agent_binds,
            reverse_field,
            reverse_agents,
            swap_fields,
            sync_loaded_field: false,
            p_seed,
            p_field,
            p_channels,
            p_recycle,
            recycle_off,
            bound_off,
            bound_words: sorb_words,
            p_diffuse,
            p_diffuse_long,
        p_phase,
        p_phase_coarse,
            p_spawn,
            p_agents,
            p_fraser,
            fraser_defaults,
            p_divide,
            p_copy,
            p_demand,
            spatial,
            p_hgt_pick,
            p_hgt_copy,
            p_merge_pick,
            p_merge_copy,
            p_free,
            free_off,
            local_off,
            assay_offset,
            gnorm: [[0.0; 4], [1.0, 1.0, 1.0, 0.0]],
            dreg: [[1.0; 4]; 16],
        };
        if let Some(path) = eng.cfg.load.clone() {
            eng.load(&path)?;
            if eng.cfg.assay.active() {
                let ids: Vec<u32> = (0..eng.cfg.n_max).collect();
                eng.gpu.queue.write_buffer(&eng.jobs, assay_offset * 4, bytemuck::cast_slice(&ids));
            }
            eng.sync_loaded_field = true;
            // a checkpoint from a run without --recycle has no pool yet: start it full
            if eng.cfg.recycle > 0.0 && eng.pool()[0] == 0.0 {
                eng.init_pool();
            }
        } else {
            eng.init_pool();
            eng.seed();
        }
        Ok(eng)
    }

    fn params(&self, tick: u32) -> Params {
        let c = &self.cfg;
        let w = &self.world;
        let mut src = [[0f32; 4]; N_SRC];
        let mut src_ch = [[0u32; 4]; N_SRC / 4];
        let mut src_mask = [[0u32; 4]; N_SRC / 4];
        let mut src_dir = [[0f32; 4]; N_SRC / 2];
        let t = tick as f32;
        for (s, (centre, d, ch)) in w.src.iter().enumerate() {
            let ph = w.phase[s];
            let mut x = centre[0] + d[0] * (d[2] * t + ph).sin();
            let mut y = centre[1] + d[1] * (d[3] * t + ph * 1.7).cos();
            if c.wrap != 0.0 {
                x = (x + 1.0).rem_euclid(2.0) - 1.0;
                y = (y + 1.0).rem_euclid(2.0) - 1.0;
            } else {
                x = x.clamp(-0.95, 0.95);
                y = y.clamp(-0.95, 0.95);
            }
            // --sun-jump K: random injection (Fraser: "field injection is random"). Each source
            // sits at a random spot for K ticks, then jumps; sources are staggered so the world
            // gets a steady trickle of new drops that cells cannot settle on.
            if c.sun_jump > 0 {
                let off = (ph / std::f32::consts::TAU * c.sun_jump as f32) as u32;
                let epoch = (tick + off) / c.sun_jump;
                let mut h = (if c.sun_seed != 0 { c.sun_seed } else { c.seed } as u64) ^ ((s as u64) << 32) ^ ((epoch as u64) << 8) ^ 0x9E37_79B9_7F4A_7C15;
                let mut nx = || {
                    h = h.wrapping_add(0x9E37_79B9_7F4A_7C15);
                    let mut z = h;
                    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
                };
                x = nx() * 1.9 - 0.95;
                y = nx() * 1.9 - 0.95;
            }
            // Seasons: each source waxes and wanes on its own slow cycle.
            let mut amp = c.sun_amp * (0.6 + 0.4 * (d[2] * 3.1 * t + ph * 2.3).sin()) / c.sun_elong;
            if c.n_mineral() > 0 && *ch == c.min_ch() { amp *= c.mineral_amp; }
            // --soil 1: sky and soil. Suns stay in the top half, mineral sources in the bottom half.
            if c.soil != 0 {
                let u = ((y + 0.95) / 1.9).clamp(0.0, 1.0) * c.soil_depth;
                y = if c.n_mineral() > 0 && *ch == c.min_ch() { -u } else { u };
            }
            src[s] = [x, y, c.sun_radius, amp];
            // direction of motion: the derivative of the drift above
            let (vx, vy) = (d[0] * d[2] * (d[2] * t + ph).cos(), -d[1] * d[3] * (d[3] * t + ph * 1.7).sin());
            let vl = (vx * vx + vy * vy).sqrt();
            let (ux, uy) = if vl > 1e-12 { (vx / vl, vy / vl) } else { (1.0, 0.0) };
            src_dir[s / 2][(s % 2) * 2] = ux;
            src_dir[s / 2][(s % 2) * 2 + 1] = uy;
            src_ch[s / 4][s % 4] = *ch;
            src_mask[s / 4][s % 4] = w.mask[s];
        }
        let mut diff = [[0f32; 4]; 8];
        let mut decay = [[0f32; 4]; 8];
        for k in 0..F {
            diff[k / 4][k % 4] = w.diff[k];
            decay[k / 4][k % 4] = w.decay[k];
        }
        Params {
            n: c.n_max,
            res: c.res,
            tick,
            seed: c.seed,
            cell: 2.0 / c.res as f32,
            noise: c.noise,
            max_speed: c.max_speed,
            damping: c.damping,
            move_gain: c.move_gain,
            absorb_max: c.absorb_max,
            absorb_eff: c.absorb_eff,
            upkeep: c.upkeep,
            brain_cost: c.brain_cost,
            move_cost: c.move_cost,
            write_max: c.write_max,
            write_eff: c.write_eff,
            div_min: c.div_min,
            div_cost: c.div_cost,
            fid_cost: c.fid_cost,
            mut_rate: c.mut_rate,
            mut_scale: c.mut_scale,
            init_w: c.init_w,
            sun_cap: c.sun_cap,
            lifespan: c.lifespan,
            spawn_n: c.spawn_n,
            spawn_e: c.spawn_e,
            think_every: c.think_every,
            per_buf: self.per_buf,
            n_src: c.n_src,
            field_scale: c.field_scale,
            range_max: c.range_max,
            init_n: c.n_init,
            floor: c.floor,
            push_scale: c.push_scale,
            excrete: c.excrete,
            sense_noise: c.sense_noise,
            crowd_share: c.crowd_share,
            ev_norm: c.ev_norm,
            rate_min: c.rate_min,
            aim_gain: c.aim_gain,
            colour_mode: c.colour_mode,
            waste_mode: if c.waste_mode == 1 { 1 } else { 0 },
            phys: c.phys,
            poison_gain: c.poison_gain,
            crowd_max: c.crowd_max,
            cohere: c.cohere,
            cohere_bias: c.cohere_bias,
            cohere_r: c.cohere_r,
            push_mode: c.push_mode,
            max_layers: c.brain_layers,
            signals: c.signals,
            signal_cost: c.signal_cost,
            signal_pull: c.signal_pull,
            absorb_ctl: c.absorb_ctl,
            age_rate: c.age_rate,
            gate_static: if c.gate_static >= 3.0 { 0.0 } else { c.gate_static },
            signed_writes: c.signed_writes,
            sense_ch: c.sense_ch,
            season: c.season_at(tick),
            _q: [0.0; 1],
            gnorm: self.gnorm,
            src,
            src_ch,
            src_mask,
            diff,
            decay,
            src_dir,
            dreg: self.dreg,
        }
    }

    fn seed(&mut self) {
        let queue = &self.gpu.queue;
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&self.params(0)));
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &self.bind, &[]);
            pass.set_pipeline(&self.p_seed);
            let founders = self.cfg.n_init.min(self.cfg.n_max);
            pass.dispatch_workgroups(founders.min(65535), founders.div_ceil(65535), 1);
        }
        queue.submit([enc.finish()]);
        // Let the sunlight build up before anyone eats: a few hundred field-only ticks.
        for _ in 0..15 {
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            for _ in 0..10 {
                self.field_only(&mut enc, &self.bind);
                self.field_only(&mut enc, &self.reverse_field);
            }
            queue.submit([enc.finish()]);
        }
    }

    fn init_pool(&self) {
        if self.cfg.recycle > 0.0 {
            // the founders bring spawn_e and their --corpse reserve each; the pool starts with the rest of the budget
            // (the ledger settles the remainder, but only every 5 reports)
            let founders = self.cfg.n_init.min(self.cfg.n_max) as f32 * (self.cfg.spawn_e + self.cfg.corpse);
            let pool = (self.cfg.recycle * (self.cfg.res * self.cfg.res) as f32 - founders).max(0.0);
            self.gpu.queue.write_buffer(&self.field, self.recycle_off * 4, bytemuck::cast_slice(&[pool, 0.0f32, 0.0, 0.0]));
            let nr = (self.cfg.recycle_regions * self.cfg.recycle_regions) as usize;
            if nr > 1 {
                let regs: Vec<f32> = (0..nr).flat_map(|_| [pool / nr as f32, 0.0]).collect();
                self.gpu.queue.write_buffer(&self.field, (self.recycle_off + 8) * 4, bytemuck::cast_slice(&regs));
            }
        }
    }

    pub fn set_pool(&self, v: f32) {
        let nr = (self.cfg.recycle_regions * self.cfg.recycle_regions) as usize;
        if nr > 1 {
            // spread the correction evenly over the region pools
            let mut regs: Vec<f32> = bytemuck::cast_slice(&self.read_at(&self.field, (self.recycle_off + 8) * 4, (nr * 8) as u64)).to_vec();
            let d = (v - (0..nr).map(|r| regs[2 * r]).sum::<f32>()) / nr as f32;
            for r in 0..nr {
                regs[2 * r] += d;
            }
            self.gpu.queue.write_buffer(&self.field, (self.recycle_off + 8) * 4, bytemuck::cast_slice(&regs));
        }
        self.gpu.queue.write_buffer(&self.field, self.recycle_off * 4, bytemuck::cast_slice(&[v]));
    }

    /// --recycle: [pool, sun payout factor k, energy removed last tick, energy paid out last tick]
    pub fn pool(&self) -> [f32; 4] {
        if self.cfg.recycle <= 0.0 {
            return [0.0; 4];
        }
        let v: Vec<f32> = bytemuck::cast_slice(&self.read_at(&self.field, self.recycle_off * 4, 16)).to_vec();
        [v[0], v[1], v[2], v[3]]
    }

    fn field_only(&self, enc: &mut wgpu::CommandEncoder, bind: &wgpu::BindGroup) {
        let cells = self.cfg.res * self.cfg.res;
        // --recycle sums this tick's removals and payouts in stats
        enc.clear_buffer(&self.stats, 0, None);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, bind, &[]);
            pass.set_pipeline(&self.p_field);
            pass.dispatch_workgroups(cells.div_ceil(64), 1, 1);
            if self.cfg.recycle > 0.0 {
                pass.set_pipeline(&self.p_recycle);
                pass.dispatch_workgroups(1, 1, 1);
            }
        }
    }

    fn dispatch_agents(&self, pass: &mut wgpu::ComputePass<'_>, pipeline: &wgpu::ComputePipeline) {
        pass.set_pipeline(pipeline);
        if self.agent_binds.is_empty() {
            pass.set_bind_group(0, &self.bind, &[]);
            pass.dispatch_workgroups(self.cfg.n_max.min(65535), self.cfg.n_max.div_ceil(65535), 1);
        } else {
            for (index, bind) in self.agent_binds.iter().enumerate() {
                let offset = index as u32 * self.per_buf;
                let count = self.per_buf.min(self.cfg.n_max - offset);
                pass.set_bind_group(0, bind, &[]);
                pass.set_immediates(0, bytemuck::bytes_of(&offset));
                if let Some(order) = &self.spatial {
                    pass.dispatch_workgroups_indirect(&order.indirect, index as u64 * 12);
                } else {
                    pass.dispatch_workgroups(count.min(65535), count.div_ceil(65535), 1);
                }
            }
        }
    }

    fn advance_field(&mut self, enc: &mut wgpu::CommandEncoder) {
        if self.swap_fields && !self.sync_loaded_field {
            std::mem::swap(&mut self.field, &mut self.field_next);
            std::mem::swap(&mut self.bind, &mut self.reverse_field);
            std::mem::swap(&mut self.agent_binds, &mut self.reverse_agents);
        } else {
            enc.copy_buffer_to_buffer(&self.field_next, 0, &self.field, 0, self.field.size());
            self.sync_loaded_field = false;
        }
    }

    /// One tick's commands. With a query set, pass k writes timestamps 2k (start) and 2k+1 (end):
    /// 0 field, 1 spawn, 2 agents, 3 divide, 4 genome copies.
    fn encode_tick(&mut self, enc: &mut wgpu::CommandEncoder, qs: Option<&wgpu::QuerySet>) {
        let cells = self.cfg.res * self.cfg.res;
        let desc = |k: u32| wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: qs.map(|q| wgpu::ComputePassTimestampWrites {
                query_set: q,
                beginning_of_pass_write_index: Some(2 * k),
                end_of_pass_write_index: Some(2 * k + 1),
            }),
        };
        enc.clear_buffer(&self.stats, 0, None);
        enc.clear_buffer(&self.jobs, 0, Some(16));
        let use_free = self.cfg.div_free != 0.0 || self.cfg.div_local > 0.0;
        if use_free {
            enc.clear_buffer(&self.jobs, self.free_off * 4, Some(8));
        }
        if self.cfg.div_local > 0.0 {
            let cells = self.cfg.res as u64 * self.cfg.res as u64;
            enc.clear_buffer(&self.jobs, self.local_off * 4, Some(cells * 4));
        }
        if self.cfg.hgt > 0.0 || self.cfg.merge > 0.0 {
            // donor (and merge receiver) keys, one per grid square
            let cells = self.cfg.res as u64 * self.cfg.res as u64;
            let n = if self.cfg.merge > 0.0 { 2 * cells } else { cells };
            enc.clear_buffer(&self.jobs, (4 + 65536 * 4 + 16384 * 3) * 4, Some(n * 4));
        }
        let cleared = self.p_channels.as_ref().filter(|_| self.tick != 0).map_or(0, |(_, bytes)| *bytes);
        {
            let p_f = self.p_channels.as_ref().filter(|_| self.tick != 0).map_or(&self.p_field, |(pipeline, _)| pipeline);
            let mut pass = enc.begin_compute_pass(&desc(0));
            pass.set_bind_group(0, &self.bind, &[]);
            pass.set_pipeline(p_f);
            pass.dispatch_workgroups(cells.div_ceil(64), 1, 1);
            if self.cfg.recycle > 0.0 {
                pass.set_pipeline(&self.p_recycle);
                pass.dispatch_workgroups(1, 1, 1);
            }
        }
        self.advance_field(enc);
        // Always run extra diffusion substeps AFTER p_field adds fresh delta (for both diff_multi=0 and 1)
        // so fresh writes/absorptions smooth out before particles sample local gradients (no 1-pixel self-spikes).
        for _ in 0..self.cfg.field_substeps {
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("diffuse"), timestamp_writes: None });
                pass.set_bind_group(0, &self.bind, &[]);
                pass.set_pipeline(&self.p_diffuse);
                pass.dispatch_workgroups(cells.div_ceil(64), 1, 1);
            }
            self.advance_field(enc);
        }
        // --long-range K: extra diffusion passes restricted to the first K organic channels.
        if self.cfg.long_range > 0 && self.cfg.long_steps > 0 {
            for _ in 0..self.cfg.long_steps {
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("diffuse_long"), timestamp_writes: None });
                    pass.set_bind_group(0, &self.bind, &[]);
                    pass.set_pipeline(&self.p_diffuse_long);
                    pass.dispatch_workgroups(cells.div_ceil(64), 1, 1);
                }
                self.advance_field(enc);
            }
        }
        if self.cfg.phase_sep > 0.0 && self.cfg.phase_ch > 0 {
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("phase"), timestamp_writes: None });
                pass.set_bind_group(0, &self.bind, &[]);
                if self.cfg.phase_blk > 1 {
                    pass.set_pipeline(&self.p_phase_coarse);
                } else {
                    pass.set_pipeline(&self.p_phase);
                }
                pass.dispatch_workgroups(cells.div_ceil(64), 1, 1);
            }
            self.advance_field(enc);
        }
        if cleared < self.delta.size() {
            enc.clear_buffer(&self.delta, cleared, None);
        }
        if self.cfg.spawn_n > 0 {
            let mut pass = enc.begin_compute_pass(&desc(1));
            pass.set_bind_group(0, &self.bind, &[]);
            pass.set_pipeline(&self.p_spawn);
            // one workgroup per spawn attempt
            pass.dispatch_workgroups(self.cfg.spawn_n, 1, 1);
        }
        if let Some(order) = &self.spatial {
            order.encode(enc, &self.bind, &self.jobs, self.cfg.n_max);
        }
        {
            if self.cfg.crowd_share >= 2 || self.cfg.predation > 0.0 || self.cfg.hgt > 0.0 || self.cfg.merge > 0.0 || self.cfg.kin_share > 0.0 {
                // field-only competition / predation: register this tick's demand before anyone absorbs
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("demand"), timestamp_writes: None });
                self.dispatch_agents(&mut pass, &self.p_demand);
            }
        }
        {
            let mut pass = enc.begin_compute_pass(&desc(2));
            let agents = self.p_fraser.as_ref().filter(|_| {
                self.cfg.fraser_modes() && (!self.fraser_defaults || self.cfg.fraser_defaults())
            }).unwrap_or(&self.p_agents);
            self.dispatch_agents(&mut pass, agents);
        }
        if use_free {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("free_collect"), timestamp_writes: None });
            pass.set_bind_group(0, &self.bind, &[]);
            pass.set_pipeline(&self.p_free);
            pass.dispatch_workgroups(self.cfg.n_max.div_ceil(64), 1, 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&desc(3));
            pass.set_bind_group(0, &self.bind, &[]);
            pass.set_pipeline(&self.p_divide);
            pass.dispatch_workgroups(self.cfg.n_max.div_ceil(64), 1, 1);
        }
        {
            // genome copies for this tick's divisions (workgroups loop over the job list)
            let mut pass = enc.begin_compute_pass(&desc(4));
            pass.set_bind_group(0, &self.bind, &[]);
            pass.set_pipeline(&self.p_copy);
            pass.dispatch_workgroups(256, 1, 1);
        }
        if self.cfg.hgt > 0.0 {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("hgt"), timestamp_writes: None });
            pass.set_bind_group(0, &self.bind, &[]);
            pass.set_pipeline(&self.p_hgt_pick);
            pass.dispatch_workgroups(self.cfg.n_max.div_ceil(64), 1, 1);
            pass.set_pipeline(&self.p_hgt_copy);
            pass.dispatch_workgroups(256, 1, 1);
        }
        if self.cfg.merge > 0.0 {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("merge"), timestamp_writes: None });
            pass.set_bind_group(0, &self.bind, &[]);
            pass.set_pipeline(&self.p_merge_pick);
            pass.dispatch_workgroups(self.cfg.n_max.div_ceil(64), 1, 1);
            pass.set_pipeline(&self.p_merge_copy);
            pass.dispatch_workgroups(256, 1, 1);
        }
    }

    /// Time n ticks: wall clock with the normal pipelining, then GPU timestamps per kernel
    /// (each tick submitted and waited on alone, so the per-tick gap shows CPU/submit overhead).
    pub fn profile(&mut self, n: u32) -> String {
        let t0 = Instant::now();
        self.step(n);
        let _ = self.gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        let wall = t0.elapsed().as_secs_f64() * 1e3 / n as f64;
        let device = self.gpu.device.clone();
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return format!("profile: {wall:.3} ms/tick wall ({:.0} t/s); no GPU timestamps on this device", 1e3 / wall);
        }
        let qs = device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("prof"), ty: wgpu::QueryType::Timestamp, count: 10 });
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("prof-resolve"),
            size: 80,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let back = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("prof-back"),
            size: 80 * n as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let t1 = Instant::now();
        for t in 0..n {
            self.tick += 1;
            self.gpu.queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&self.params(self.tick)));
            let mut enc = device.create_command_encoder(&Default::default());
            self.encode_tick(&mut enc, Some(&qs));
            enc.resolve_query_set(&qs, 0..10, &resolve, 0);
            enc.copy_buffer_to_buffer(&resolve, 0, &back, 80 * t as u64, 80);
            let idx = self.gpu.queue.submit([enc.finish()]);
            let _ = device.poll(wgpu::PollType::Wait { submission_index: idx, timeout: None });
        }
        let synced = t1.elapsed().as_secs_f64() * 1e3 / n as f64;
        let slice = back.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        let ts: Vec<u64> = bytemuck::cast_slice(&slice.get_mapped_range().expect("mapped")).to_vec();
        back.unmap();
        let ns = self.gpu.queue.get_timestamp_period() as f64 / 1e6; // -> ms
        let mut k = [0f64; 5];
        let mut span = 0f64;
        for t in 0..n as usize {
            let q = &ts[t * 10..t * 10 + 10];
            for (p, kk) in k.iter_mut().enumerate() {
                if q[2 * p + 1] > q[2 * p] {
                    *kk += (q[2 * p + 1] - q[2 * p]) as f64 * ns / n as f64;
                }
            }
            span += (q[9].saturating_sub(q[0])) as f64 * ns / n as f64;
        }
        format!(
            "profile over {n} ticks (pop {}): wall {wall:.3} ms/tick ({:.0} t/s pipelined), {synced:.3} ms/tick submitted one by one\n  GPU per tick: field {:.3}  spawn {:.3}  agents {:.3}  divide {:.3}  copy {:.3}  first-start..last-end {:.3} ms",
            self.stats().alive,
            1e3 / wall,
            k[0],
            k[1],
            k[2],
            k[3],
            k[4],
            span
        )
    }

    pub fn step(&mut self, n: u32) {
        let device = self.gpu.device.clone();
        let queue = self.gpu.queue.clone();
        let mut pending: Option<wgpu::SubmissionIndex> = None;
        for t in 0..n {
            self.tick += 1;
            queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&self.params(self.tick)));
            let mut enc = device.create_command_encoder(&Default::default());
            self.encode_tick(&mut enc, None);
            let idx = queue.submit([enc.finish()]);
            // Colour mode 6: re-centre and re-scale the genome projection against the population
            // every 32 ticks (stats hold this tick's sums of d = proj - mean and d^2).
            if self.cfg.colour_mode == 6 && (self.tick < 8 || self.tick % 32 == 0) {
                self.gnorm = self.next_gnorm();
            }
            // --div-reg: a kind with share f of the population pays (1 + K f) x living costs (this tick's counts)
            if self.cfg.div_reg > 0.0 && self.tick % 32 == 0 {
                let raw = self.read_at(&self.stats, 64 * 4, 64 * 4);
                let cnt: &[u32] = bytemuck::cast_slice(&raw);
                let tot = cnt.iter().map(|&x| x as f64).sum::<f64>().max(1.0);
                for b in 0..64 {
                    self.dreg[b / 4][b % 4] = 1.0 + self.cfg.div_reg * (cnt[b] as f64 / tot) as f32;
                }
            }
            if t % 16 == 15 {
                if let Some(p) = pending.take() {
                    let _ = device.poll(wgpu::PollType::Wait { submission_index: Some(p), timeout: None });
                }
                pending = idx;
            }
        }
    }

    fn read_at(&self, buf: &wgpu::Buffer, off: u64, size: u64) -> Vec<u8> {
        let device = &self.gpu.device;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buf, off, &staging, 0, size);
        self.gpu.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        let out = slice.get_mapped_range().expect("mapped").to_vec();
        staging.unmap();
        staging.destroy();
        out
    }

    fn read(&self, buf: &wgpu::Buffer) -> Vec<u8> {
        // Large buffers come back in 256 MB pieces.
        let size = buf.size();
        if size <= 256 << 20 {
            return self.read_at(buf, 0, size);
        }
        let mut out = Vec::with_capacity(size as usize);
        let mut off = 0;
        while off < size {
            let n = (size - off).min(256 << 20);
            out.extend(self.read_at(buf, off, n));
            off += n;
        }
        out
    }

    fn next_gnorm(&self) -> [[f32; 4]; 2] {
        let mut g = self.gnorm;
        let raw = self.read(&self.stats);
        let s: &[u32] = bytemuck::cast_slice(&raw);
        let n = s[0].max(1) as f32;
        for k in 0..3 {
            let m1 = (s[19 + k] as i32) as f32 / 256.0 / n;
            let m2 = s[22 + k] as f32 / 256.0 / n;
            let sd = (m2 - m1 * m1).max(1e-8).sqrt();
            g[0][k] += m1;
            g[1][k] = 1.0 / sd;
        }
        g
    }

    pub fn stats(&self) -> Stats {
        let raw = self.read(&self.stats);
        let s: &[u32] = bytemuck::cast_slice(&raw);
        let a = s[0].max(1) as f32;
        Stats {
            alive: s[0],
            births: s[1],
            deaths: s[2],
            spawns: s[3],
            energy: s[4] as f32 / 100.0 / a,
            hidden: s[5] as f32 / a,
            write: s[6] as f32 / 100000.0 / a,
            speed: s[7] as f32 / 100.0 / a,
            gain: s[8] as f32 / 100000.0 / a,
            range: s[9] as f32 / 100.0 / a,
            fidelity: s[10] as f32 / 100.0 / a,
            split: s[11] as f32 / 100.0 / a,
            dig: s[12] as f32 / 100000.0 / a,
            eat: s[13] as f32 / 100000.0 / a,
            steer_now: s[14] as f32 / 1000.0 / a,
            steer_best: s[15] as f32 / 1000.0 / a,
            swaps: s[16] as f32 / a,
            merges: s[17] as f32 / a,
            merge_will: s[18] as f32 / 1000.0 / a,
            lost: s[25] as f32 / 100000.0 / a,
            macros: s[26] as f32 / a,
            turn: s[27] as f32 / 10.0 / s[28].max(1) as f32,
            moving: s[28] as f32 / a,
            speed_hist: [0usize, 1, 2, 3, 4, 5, 6].map(|k| s[54 + k] as f32 / a),
            fast_now: s[61] as f32 / a,
            axis: if s[28] > 0 { (s[62] as f32 / 10000.0 / s[28] as f32) * 2.0 - 1.0 } else { 0.0 },
            acc_mean: s[63] as f32 / 10000.0 / a,
            ovf: s[29],
            frozen: s[33],
            frozen_births: s[34],
            frozen_deaths: s[35],
            clock_h: [s[36], s[37], s[38], s[39], s[40]],
            tempo_h: [s[41], s[42], s[43], s[44], s[45]],
            plast_h: [s[46], s[47], s[48], s[49]],
            poops: s[50] as f32 / a,
            senses: if self.cfg.sense_mut > 0.0 { s[52] as f32 / a } else { 99.0 },
            params: s[53] as f32 * 16.0 / a,
            dreg_max: { let t = s[64..128].iter().map(|&x| x as f32).sum::<f32>().max(1.0); 1.0 + self.cfg.div_reg * s[64..128].iter().map(|&x| x as f32 / t).fold(0.0, f32::max) },
            kinds: { let t = s[64..128].iter().map(|&x| x as f32).sum::<f32>().max(1.0); 1.0 / s[64..128].iter().map(|&x| (x as f32 / t).powi(2)).sum::<f32>().max(1e-9) },
        }
    }

    /// One particle's hidden state (NL x H) and cached net outputs (ACT), for --trace.
    pub fn brain_of(&self, k: usize) -> (Vec<f32>, Vec<f32>) {
        let h = self.lay.h as u64 * NL as u64;
        let hid = bytemuck::cast_slice(&self.read_at(&self.hidden, k as u64 * h * 4, h * 4)).to_vec();
        let act = bytemuck::cast_slice(&self.read_at(&self.act, k as u64 * ACT as u64 * 4, ACT as u64 * 4)).to_vec();
        (hid, act)
    }

    pub fn particles(&self) -> Vec<Particle> {
        bytemuck::cast_slice(&self.read(&self.particles)).to_vec()
    }

    /// Brain activity: mean |hidden unit| per layer over live cells, and the share of units near zero (<0.05).
    pub fn brain_activity(&self, parts: &[Particle]) -> Vec<(f32, f32)> {
        self.brain_activity_from(parts, bytemuck::cast_slice(&self.read(&self.hidden)))
    }

    fn brain_activity_from(&self, parts: &[Particle], hid: &[f32]) -> Vec<(f32, f32)> {
        let h = self.lay.h as usize;
        let nl = NL as usize;
        (0..nl)
            .map(|l| {
                let (mut s, mut z, mut n) = (0.0f64, 0usize, 0usize);
                for (i, p) in parts.iter().enumerate() {
                    if p.alive == 0 {
                        continue;
                    }
                    for u in 0..h {
                        let v = hid[(i * nl + l) * h + u].abs();
                        s += v as f64;
                        if v < 0.05 {
                            z += 1;
                        }
                        n += 1;
                    }
                }
                ((s / n.max(1) as f64) as f32, z as f32 / n.max(1) as f32)
            })
            .collect()
    }

    /// Per-cell RNN activity spread: p10/p50/p90 of cell mean |h|, plus mean |h| for slow vs fast cells.
    pub fn brain_spread(&self, parts: &[Particle]) -> (f32, f32, f32, f32, f32) {
        self.brain_spread_from(parts, bytemuck::cast_slice(&self.read(&self.hidden)))
    }

    fn brain_spread_from(&self, parts: &[Particle], hid: &[f32]) -> (f32, f32, f32, f32, f32) {
        let h = self.lay.h as usize;
        let nl = NL as usize;
        let bl = (self.cfg.brain_layers as usize).clamp(1, nl);
        let mut vals = Vec::with_capacity(parts.len());
        let (mut slow_s, mut slow_n, mut fast_s, mut fast_n) = (0.0f64, 0usize, 0.0f64, 0usize);
        let mut spds = Vec::with_capacity(parts.len());
        for p in parts {
            if p.alive != 0 {
                spds.push((p.vel[0] * p.vel[0] + p.vel[1] * p.vel[1]).sqrt());
            }
        }
        if spds.is_empty() {
            return (0.0, 0.0, 0.0, 0.0, 0.0);
        }
        let midpoint = spds.len() / 2;
        let med_spd = *spds.select_nth_unstable_by(midpoint, f32::total_cmp).1;
        for (i, p) in parts.iter().enumerate() {
            if p.alive == 0 {
                continue;
            }
            let mut s = 0.0f32;
            for l in 0..bl {
                for u in 0..h {
                    s += hid[(i * nl + l) * h + u].abs();
                }
            }
            let m = s / (bl * h) as f32;
            vals.push(m);
            let spd = (p.vel[0] * p.vel[0] + p.vel[1] * p.vel[1]).sqrt();
            if spd <= med_spd {
                slow_s += m as f64;
                slow_n += 1;
            } else {
                fast_s += m as f64;
                fast_n += 1;
            }
        }
        let n = vals.len();
        let [p10, p50, p90] = [n / 10, n / 2, n * 9 / 10]
            .map(|rank| *vals.select_nth_unstable_by(rank, f32::total_cmp).1);
        (
            p10, p50, p90,
            (slow_s / slow_n.max(1) as f64) as f32,
            (fast_s / fast_n.max(1) as f64) as f32,
        )
    }

    /// Share of live cells standing in sunlight (the strongest sun's Gaussian > 0.1 at their spot, same shape as the
    /// shader's). Low = the population lives off the food patches, on structures it makes itself.
    pub fn on_sun(&self, parts: &[Particle]) -> f32 {
        let pr = self.params(self.tick);
        let (mut n, mut on) = (0u32, 0u32);
        for q in parts.iter().filter(|q| q.alive != 0) {
            n += 1;
            let mut best = 0f32;
            for s in 0..self.cfg.n_src as usize {
                let src = pr.src[s];
                let (mut dx, mut dy) = (q.pos[0] - src[0], q.pos[1] - src[1]);
                if self.cfg.wrap != 0.0 { dx -= (dx * 0.5).round() * 2.0; dy -= (dy * 0.5).round() * 2.0; }
                let r2 = src[2] * src[2];
                let g = if self.cfg.sun_elong != 1.0 {
                    let dv = pr.src_dir[s / 2];
                    let (ux, uy) = if s & 1 == 1 { (dv[2], dv[3]) } else { (dv[0], dv[1]) };
                    let a = dx * ux + dy * uy;
                    let b = dx * uy - dy * ux;
                    (-(a * a / (self.cfg.sun_elong * self.cfg.sun_elong) + b * b) / r2).exp()
                } else {
                    (-(dx * dx + dy * dy) / r2).exp()
                };
                best = best.max(g);
            }
            if best > 0.1 { on += 1; }
        }
        on as f32 / n.max(1) as f32
    }

    pub fn field(&self) -> Vec<f32> {
        let cells = (self.cfg.res * self.cfg.res) as u64;
        bytemuck::cast_slice(&self.read_at(&self.field, 0, cells * F as u64 * 4)).to_vec()
    }

    // --- checkpoints: header, particles, hidden, act, field, then each live genome ---
    pub fn save(&self, path: &str) -> Result<()> {
        let parts = self.particles();
        let capture = self.cfg.assay == Assay::Capture;
        let file = if capture { std::fs::File::create_new(path)? } else { std::fs::File::create(path)? };
        let mut f = std::io::BufWriter::new(file);
        // v7 = brain with 2D RNN motor rows (stores width in header); v8 = + sense genes
        f.write_all(if capture { b"ASSAY001" } else { b"NEUR0008" })?;
        for v in [self.cfg.n_max, self.cfg.res, self.tick, self.per_buf] {
            f.write_all(&v.to_le_bytes())?;
        }
        f.write_all(&(self.lay.h as u32).to_le_bytes())?;
        let gwl = self.lay.gw;
        f.write_all(bytemuck::cast_slice(&parts))?;
        f.write_all(&self.read(&self.hidden))?;
        if capture {
            f.write_all(&self.act.size().to_le_bytes())?;
            f.write_all(&self.read(&self.act))?;
        } else {
            f.write_all(&self.read_at(&self.act, 0, self.cfg.n_max as u64 * ACT as u64 * 4))?;
        }
        f.write_all(&self.read(&self.field))?;
        let per = self.per_buf as usize;
        let mut row = vec![0u8; gwl * 4];
        for (b, g) in self.genomes.iter().enumerate() {
            let lo = b * per;
            if lo >= parts.len() {
                break;
            }
            let hi = (lo + per).min(parts.len());
            if !parts[lo..hi].iter().any(|p| p.alive != 0) {
                continue;
            }
            let raw = self.read_at(g, 0, ((hi - lo) * gwl * 4) as u64);
            for s in lo..hi {
                if parts[s].alive != 0 {
                    let genome = &raw[(s - lo) * gwl * 4..(s - lo + 1) * gwl * 4];
                    if self.tiled_weights {
                        self.lay.unpack_weights(genome, &mut row);
                        f.write_all(&row)?;
                    } else {
                        f.write_all(genome)?;
                    }
                }
            }
        }
        f.flush()?;
        Ok(())
    }

    fn load(&mut self, path: &str) -> Result<()> {
        let mut f = std::io::BufReader::new(std::fs::File::open(path).with_context(|| format!("open {path}"))?);
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)?;
        // v1 (NEUR0001): one hidden layer of state and 2776-word genomes; both are padded
        // with zeros, which the v2 shader treats as "no deeper layers" (the same brain).
        // v2 (NEUR0002): 4891-word genomes and 36 cached outputs; padded with zeros too.
        let capture = &magic == b"ASSAY001";
        anyhow::ensure!(capture == self.cfg.assay.active(), "assay trials require a capture and normal runs require a neural checkpoint");
        let ver = match &magic {
            b"ASSAY001" => 8,
            b"NEUR0001" => 1,
            b"NEUR0002" => 2,
            b"NEUR0003" => 3,
            b"NEUR0004" => 4,
            b"NEUR0005" => 5,
            b"NEUR0006" => 6,
            b"NEUR0007" => 7,
            b"NEUR0008" => 8,
            _ => bail!("{path} is not a neural checkpoint"),
        };
        let v1 = ver == 1;
        let mut hdr = [0u32; 4];
        for h in hdr.iter_mut() {
            let mut b = [0u8; 4];
            f.read_exact(&mut b)?;
            *h = u32::from_le_bytes(b);
        }
        // per_buf (hdr[3]) only described the writer's buffer split; genomes are stored in
        // slot order, so it need not match (it differs between v1 and v2 genome sizes).
        if hdr[0] != self.cfg.n_max || hdr[1] != self.cfg.res {
            bail!("checkpoint is n {} res {}; run with the same --particles/--res", hdr[0], hdr[1]);
        }
        let width = if ver >= 6 {
            let mut b = [0u8; 4];
            f.read_exact(&mut b)?;
            u32::from_le_bytes(b) as usize
        } else {
            H
        };
        if width != self.lay.h {
            bail!("checkpoint has brain width {width}; run with --brain-width {width}");
        }
        let gwl = self.lay.gw;
        self.tick = hdr[2];
        let q = &self.gpu.queue;
        let take = |buf: &wgpu::Buffer, f: &mut dyn std::io::Read| -> Result<Vec<u8>> {
            let mut v = vec![0u8; buf.size() as usize];
            f.read_exact(&mut v)?;
            q.write_buffer(buf, 0, &v);
            Ok(v)
        };
        let praw = take(&self.particles, &mut f)?;
        if v1 {
            let n = self.cfg.n_max as usize;
            let mut old = vec![0u8; n * H * 4];
            f.read_exact(&mut old)?;
            let mut new = vec![0u8; n * NL * H * 4];
            for s in 0..n {
                new[s * NL * H * 4..(s * NL * H + H) * 4].copy_from_slice(&old[s * H * 4..(s + 1) * H * 4]);
            }
            q.write_buffer(&self.hidden, 0, &new);
        } else {
            take(&self.hidden, &mut f)?;
        }
        if capture {
            let mut size = [0; 8];
            f.read_exact(&mut size)?;
            anyhow::ensure!(u64::from_le_bytes(size) == self.act.size(), "assay action state size mismatch, check --plast");
            take(&self.act, &mut f)?;
        } else if ver < 5 {
            // older checkpoints cached fewer outputs per particle: pad with zeros
            let n = self.cfg.n_max as usize;
            let oa = if ver < 3 { ACT_V2 } else { ACT_V3 };
            let mut old = vec![0u8; n * oa * 4];
            f.read_exact(&mut old)?;
            let mut new = vec![0u8; n * ACT * 4];
            for s in 0..n {
                new[s * ACT * 4..(s * ACT + oa) * 4].copy_from_slice(&old[s * oa * 4..(s + 1) * oa * 4]);
            }
            q.write_buffer(&self.act, 0, &new);
        } else {
            let mut v = vec![0u8; self.cfg.n_max as usize * ACT * 4];
            f.read_exact(&mut v)?;
            q.write_buffer(&self.act, 0, &v);
        }
        let parts: Vec<Particle> = bytemuck::cast_slice(&praw).to_vec();
        let l2w = self.lay.h / 2 + 1;
        // genomes from before v8 load with zero sense genes = every input on
        let g7 = gwl - SENSE_GENE_WORDS;
        let stored = [0, GW_V1, GW_V2, GW_V3, GW_V4, GW_V5, g7 - 2 * l2w, g7, gwl][ver];
        // The field's extra planes (demand, predation) depend on the run's options and are rebuilt every tick:
        // a checkpoint written with fewer planes loads into the leading planes, the rest start at zero.
        {
            use std::io::Seek;
            let alive = parts.iter().filter(|p| p.alive != 0).count() as u64;
            let left = std::fs::metadata(path)?.len() - f.stream_position()?;
            let fbytes = left.saturating_sub(alive * stored as u64 * 4);
            let want = self.field.size();
            if fbytes > want || fbytes % ((self.cfg.res as u64) * (self.cfg.res as u64) * 4) != 0 {
                bail!("{path}: field of {fbytes} bytes does not fit this run's {want}");
            }
            let mut v = vec![0u8; want as usize];
            f.read_exact(&mut v[..fbytes as usize])?;
            if fbytes < want {
                eprintln!("load: field has {} of {} planes (the rest are rebuilt each tick)",
                    fbytes / (self.cfg.res as u64 * self.cfg.res as u64 * 4), want / (self.cfg.res as u64 * self.cfg.res as u64 * 4));
            }
            q.write_buffer(&self.field, 0, &v);
        }
        let per = self.per_buf as usize;
        let mut row = vec![0u8; gwl * 4];
        let mut packed = vec![0u8; gwl * 4];
        for (s, p) in parts.iter().enumerate() {
            if p.alive != 0 {
                f.read_exact(&mut row[..stored * 4])?;
                let genome = if self.tiled_weights {
                    self.lay.pack_weights(&row, &mut packed);
                    &packed
                } else {
                    &row
                };
                q.write_buffer(&self.genomes[s / per], ((s % per) * gwl * 4) as u64, genome);
            }
        }
        Ok(())
    }
}

impl Engine {
    /// What the chemistry has evolved to, over the live cells among the first
    /// `sample` slots: pull toward the cell's own writes, pull toward sunlit
    /// channels, energy from written (non-sun) channels, and how many write.
    /// The 48 chemistry words (energy value, push, rate per channel, as f16 pairs) of the given slots.
    fn read_chem(&self, slots: &[usize]) -> Vec<u32> {
        const CW: usize = 48;
        if slots.is_empty() {
            return Vec::new();
        }
        let device = &self.gpu.device;
        let size = (slots.len() * CW * 4) as u64;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("chem readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let per = self.per_buf as usize;
        let mut enc = device.create_command_encoder(&Default::default());
        for (j, &s) in slots.iter().enumerate() {
            let src = ((s % per) * self.lay.gw + self.lay.off_chem) as u64 * 4;
            enc.copy_buffer_to_buffer(&self.genomes[s / per], src, &staging, (j * CW * 4) as u64, (CW * 4) as u64);
        }
        self.gpu.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        let out: Vec<u32> = bytemuck::cast_slice(&slice.get_mapped_range().expect("mapped")).to_vec();
        staging.unmap();
        staging.destroy();
        out
    }

    /// Ways of life (--sources): each cell's recent energy income (moving averages kept by the shader) from the sun
    /// channels, from the other channels (what cells write and excrete) and from bites. A cell lives one way when
    /// that source gives >= 60% of its income, else it is mixed. Bodies with >= 20% of their cells in each of two
    /// or more ways divide the work.
    pub fn sources_line(&self, parts: &[Particle], g: &Groups) -> String {
        let n = self.cfg.n_max as usize;
        let raw = self.read_at(&self.act, n as u64 * ACT as u64 * 4, n as u64 * 16);
        let src: &[f32] = bytemuck::cast_slice(&raw);
        let mut cnt = [0usize; 4];
        let mut inc = [0f64; 3];
        let mut per_body = vec![[0u32; 4]; g.bodies.len()];
        for (i, p) in parts.iter().enumerate() {
            if p.alive == 0 || p.age < 300 {
                continue;
            }
            let v = [src[i * 4].max(0.0), src[i * 4 + 1].max(0.0), src[i * 4 + 2].max(0.0)];
            let t = v[0] + v[1] + v[2];
            if t < 1e-7 {
                continue;
            }
            for k in 0..3 {
                inc[k] += v[k] as f64;
            }
            let way = (0..3).find(|&k| v[k] >= 0.6 * t).unwrap_or(3);
            cnt[way] += 1;
            let b = g.label[body_cell(p)];
            if b != u32::MAX {
                per_body[b as usize][way] += 1;
            }
        }
        let tot = cnt.iter().sum::<usize>().max(1) as f32;
        let sh: Vec<f32> = cnt.iter().map(|&c| c as f32 / tot).collect();
        let eff = (-sh.iter().filter(|&&x| x > 0.0).map(|x| x * x.ln()).sum::<f32>()).exp();
        let it = inc.iter().sum::<f64>().max(1e-12);
        let (mut mixed_bodies, mut nb) = (0, 0);
        for b in &per_body {
            let t: u32 = b.iter().sum();
            if t < 20 {
                continue;
            }
            nb += 1;
            if b.iter().filter(|&&c| c as f32 >= 0.2 * t as f32).count() >= 2 {
                mixed_bodies += 1;
            }
        }
        let mut minl = String::new();
        if self.cfg.n_mineral() > 0 {
            // Roots: cells whose mineral uptake would pay a division every ~500 ticks. Leaves: sun-living cells with
            // under a tenth of that. Bodies with both: roots and leaves each >= 10% of the body's cells.
            let rawn = self.read_at(&self.act, n as u64 * (ACT as u64 + 4) * 4, n as u64 * 8);
            let nv: &[f32] = bytemuck::cast_slice(&rawn);
            let nd = self.cfg.mineral_div.max(1e-6);
            let (mut roots, mut leaves, mut alive, mut ready) = (0usize, 0usize, 0usize, 0usize);
            let mut rb = vec![[0u32; 3]; g.bodies.len()];
            for (i, p) in parts.iter().enumerate() {
                if p.alive == 0 || p.age < 300 {
                    continue;
                }
                alive += 1;
                if nv[i * 2] >= nd {
                    ready += 1;
                }
                let r = nv[i * 2 + 1] * 500.0 / nd;
                let k = if r >= 0.5 { roots += 1; 0 } else if r < 0.1 { leaves += 1; 1 } else { 2 };
                let b = g.label[body_cell(p)];
                if b != u32::MAX {
                    rb[b as usize][k] += 1;
                }
            }
            let (mut both, mut big) = (0, 0);
            for b in &rb {
                let t: u32 = b.iter().sum();
                if t < 20 {
                    continue;
                }
                big += 1;
                if b[0] as f32 >= 0.1 * t as f32 && b[1] as f32 >= 0.1 * t as f32 {
                    both += 1;
                }
            }
            let a = alive.max(1) as f32;
            minl = format!(
                "
  minerals: roots {:.0}%  leaves {:.0}%  ready to divide {:.0}%  bodies with roots+leaves {}/{}",
                roots as f32 / a * 100.0, leaves as f32 / a * 100.0, ready as f32 / a * 100.0, both, big
            );
        }
        format!(
            "ways of life: sun {:.0}%  waste {:.0}%  prey {:.0}%  mixed {:.0}% (eff {:.2})  income sun/waste/prey {:.0}/{:.0}/{:.0}%  bodies dividing work {}/{}{}",
            sh[0] * 100.0, sh[1] * 100.0, sh[2] * 100.0, sh[3] * 100.0, eff,
            inc[0] / it * 100.0, inc[1] / it * 100.0, inc[2] / it * 100.0, mixed_bodies, nb, minl
        )
    }
    /// Creature types: bodies grouped by their cells' chemistry (what each channel is worth
    /// as food and how hard it pushes). Bodies whose mean chemistries are closer than twice the
    /// typical spread inside one body are merged (centroid linkage). Reports the number of types
    /// holding >= 5% of the cells in bodies, the effective number exp(entropy), and the largest types.
    pub fn types_line(&self, parts: &[Particle], g: &Groups) -> String {
        use chemistry::{D, T, dist};
        const PER: usize = 80;
        let nb = g.bodies.len();
        if nb == 0 {
            return "types 0".into();
        }
        let mut per_body: Vec<Vec<usize>> = vec![Vec::new(); nb];
        for (s, p) in parts.iter().enumerate() {
            if p.alive == 0 || p.age < 2 {
                continue;
            }
            let b = g.label[body_cell(p)];
            if b != u32::MAX && per_body[b as usize].len() < PER {
                per_body[b as usize].push(s);
            }
        }
        let slots: Vec<usize> = per_body.iter().flatten().copied().collect();
        let raw = self.read_chem(&slots);
        let half = |j: usize, h: usize| -> f32 {
            let w = raw[j * 48 + h / 2];
            half::f16::from_bits(if h % 2 == 0 { w as u16 } else { (w >> 16) as u16 }).to_f32()
        };
        let rmin = self.cfg.rate_min;
        let evn = self.cfg.ev_norm;
        let pg = self.cfg.poison_gain;
        let feat = |j: usize| -> [f32; D] {
            let mut ev = [0f32; F];
            for (c, x) in ev.iter_mut().enumerate() {
                *x = half(j, c).clamp(-1.0, 1.0);
            }
            if evn == 1 {
                let mean = ev.iter().sum::<f32>() / F as f32;
                let nrm = ev.iter().map(|x| (x - mean).powi(2)).sum::<f32>().max(1e-6).sqrt();
                ev.iter_mut().for_each(|x| *x = (*x - mean) / nrm);
            } else if evn == 2 {
                let mean = ev.iter().sum::<f32>() / F as f32;
                let mx = ev.iter().map(|x| (*x - mean).abs()).fold(1e-6f32, f32::max);
                ev.iter_mut().for_each(|x| *x = (*x - mean) / mx);
            } else if evn == 3 {
                let s_lim = F - self.cfg.signals as usize;
                let dz = 0.20f32;
                for x in ev[..s_lim].iter_mut() {
                    if x.abs() <= dz { *x = 0.0; } else { *x = x.signum() * (x.abs() - dz) / (1.0 - dz); }
                }
                let psum: f32 = ev[..s_lim].iter().map(|x| x.max(0.0)).sum();
                let psum2: f32 = ev[..s_lim].iter().map(|x| x.max(0.0).powi(2)).sum();
                let nsum: f32 = ev[..s_lim].iter().map(|x| (-x).max(0.0)).sum();
                let psc = (nsum / psum.max(4.0)).min(1.0) / psum2.sqrt().max(1.0);
                for x in ev[..s_lim].iter_mut() {
                    if *x > 0.0 { *x *= psc; }
                }
            }
            let mut f = [0f32; D];
            for c in 0..F {
                let rate = rmin + (1.0 - rmin) / (1.0 + (-half(j, 64 + c)).exp());
                let e = if ev[c] < 0.0 { ev[c] * pg } else { ev[c] };
                f[c] = e * rate;
                f[F + c] = half(j, 32 + c).clamp(-2.0, 2.0) * rate;
            }
            f
        };
        // 1. Cell chemistries -> chemistry types. Leader clustering (radius T/2), then centroid
        //    linkage of the leaders up to distance T. T is absolute: kin inside one lineage sit
        //    ~0.2-0.5 apart, unrelated lineages ~2.
        let fs: Vec<[f32; D]> = (0..slots.len()).map(feat).collect();
        let (mut cen, of) = chemistry::leaders(&fs);
        // merge leaders: root[k] = chemistry type of leader k
        // (guard O(K^3) linkage when early random soup produces >300 unique leaders)
        let mut root: Vec<usize> = (0..cen.len()).collect();
        let mut live: Vec<usize> = (0..cen.len()).collect();
        while live.len() <= 300 {
            let mut best = (f32::MAX, 0, 0);
            for a in 0..live.len() {
                for b in a + 1..live.len() {
                    let d = dist(&cen[live[a]].0, &cen[live[b]].0);
                    if d < best.0 {
                        best = (d, a, b);
                    }
                }
            }
            if best.0 >= T {
                break;
            }
            let (ka, kb) = (live[best.1], live[best.2]);
            let (cb, wb) = cen[kb];
            let ca = &mut cen[ka];
            let w = ca.1 + wb;
            for d in 0..D {
                ca.0[d] = (ca.0[d] * ca.1 + cb[d] * wb) / w;
            }
            ca.1 = w;
            for r in root.iter_mut() {
                if *r == kb {
                    *r = ka;
                }
            }
            live.swap_remove(best.2);
        }
        let mut type_index = vec![0usize; cen.len()];
        for (index, &leader) in live.iter().enumerate() {
            type_index[leader] = index;
        }
        let ty: Vec<usize> = of.iter().map(|&k| type_index[root[k]]).collect();
        let nt = live.len();
        // chemistry types weighted by the cells they stand for (each sample = its body's size / samples)
        let mut tw = vec![0f32; nt];
        // 2. Bodies -> kinds: the set of chemistry types making up >= 25% of the body.
        let mut kinds: std::collections::HashMap<Vec<usize>, (f32, usize, usize)> = Default::default();
        // Layering (Fraser's bodies have a distinct membrane): in a body of 2+ chemistry types, the
        // gap between the outermost and innermost type's mean distance from the centre (0..1, as a
        // share of the body's radius). Layered = gap >= 0.25.
        let (mut lay_cells, mut lay_n, mut multi_cells, mut gap_sum) = (0f32, 0usize, 0f32, 0f32);
        // Rim contrast (his bodies have a rim of a different genome colour, even within one lineage):
        // distance between the mean chemistry of rim cells (r >= 0.7 of the body radius) and core
        // cells (r <= 0.5), over the pooled spread inside each. >= 1 = a distinct rim.
        let (mut rim_cells, mut rim_sum, mut rim_hi) = (0f32, 0f32, 0f32);
        let mut j = 0;
        for (b, list) in per_body.iter().enumerate() {
            let k = list.len();
            if k == 0 {
                continue;
            }
            let w = g.bodies[b].0 as f32 / k as f32;
            let mut share = vec![0usize; nt];
            for i in j..j + k {
                share[ty[i]] += 1;
                tw[ty[i]] += w;
            }
            j += k;
            if k < 5 {
                continue;
            }
            let mut sig: Vec<usize> = (0..nt).filter(|&t| share[t] * 4 >= k).collect();
            if sig.is_empty() {
                // Multi-type carpet where no single chemistry reaches 25%: report the top 2 types
                // instead of collapsing diverse mixed bodies into empty `{}`.
                let mut by_cnt: Vec<(usize, usize)> = (0..nt).filter(|&t| share[t] > 0).map(|t| (share[t], t)).collect();
                by_cnt.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
                for &(_, t) in by_cnt.iter().take(2) {
                    sig.push(t);
                }
            }
            sig.sort();
            if k >= 20 {
                let ps: Vec<[f32; 2]> = (j - k..j).map(|i| parts[slots[i]].pos).collect();
                let cx = ps.iter().map(|p| p[0]).sum::<f32>() / k as f32;
                let cy = ps.iter().map(|p| p[1]).sum::<f32>() / k as f32;
                let r: Vec<f32> = ps.iter().map(|p| ((p[0] - cx).powi(2) + (p[1] - cy).powi(2)).sqrt()).collect();
                let rmax = r.iter().cloned().fold(1e-9f32, f32::max);
                let rim: Vec<usize> = (0..k).filter(|&q| r[q] / rmax >= 0.7).map(|q| j - k + q).collect();
                let core: Vec<usize> = (0..k).filter(|&q| r[q] / rmax <= 0.5).map(|q| j - k + q).collect();
                if rim.len() >= 4 && core.len() >= 4 {
                    let mean = |s: &[usize]| -> [f32; D] {
                        let mut m = [0f32; D];
                        for &i in s {
                            for d in 0..D {
                                m[d] += fs[i][d] / s.len() as f32;
                            }
                        }
                        m
                    };
                    let (mr_, mc_) = (mean(&rim), mean(&core));
                    let spread = |s: &[usize], m: &[f32; D]| s.iter().map(|&i| dist(&fs[i], m).powi(2)).sum::<f32>() / s.len() as f32;
                    let pooled = ((spread(&rim, &mr_) + spread(&core, &mc_)) / 2.0).sqrt().max(1e-6);
                    let c = dist(&mr_, &mc_) / pooled;
                    let cells = g.bodies[b].0 as f32;
                    rim_cells += cells;
                    rim_sum += c * cells;
                    if c >= 1.0 {
                        rim_hi += cells;
                    }
                }
            }
            if sig.len() >= 2 && k >= 20 {
                let ps: Vec<[f32; 2]> = (j - k..j).map(|i| parts[slots[i]].pos).collect();
                let cx = ps.iter().map(|p| p[0]).sum::<f32>() / k as f32;
                let cy = ps.iter().map(|p| p[1]).sum::<f32>() / k as f32;
                let r: Vec<f32> = ps.iter().map(|p| ((p[0] - cx).powi(2) + (p[1] - cy).powi(2)).sqrt()).collect();
                let rmax = r.iter().cloned().fold(1e-9f32, f32::max);
                let mut mr: Vec<f32> = sig
                    .iter()
                    .map(|&t| {
                        let v: Vec<f32> = (j - k..j).filter(|&i| ty[i] == t).map(|i| r[i - (j - k)] / rmax).collect();
                        v.iter().sum::<f32>() / v.len().max(1) as f32
                    })
                    .collect();
                mr.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let gap = mr[mr.len() - 1] - mr[0];
                let cells = g.bodies[b].0 as f32;
                multi_cells += cells;
                gap_sum += gap * cells;
                if gap >= 0.25 {
                    lay_cells += cells;
                    lay_n += 1;
                }
            }
            let e = kinds.entry(sig).or_default();
            e.0 += g.bodies[b].0 as f32;
            e.1 += 1;
            e.2 += g.bodies[b].1 as usize;
        }
        let eff = |w: &mut dyn Iterator<Item = f32>| -> (usize, f32) {
            let v: Vec<f32> = w.collect();
            let tot: f32 = v.iter().sum::<f32>().max(1e-9);
            let big = v.iter().filter(|&&x| x / tot >= 0.05).count();
            (big, (-v.iter().map(|x| x / tot).filter(|&q| q > 0.0).map(|q| q * q.ln()).sum::<f32>()).exp())
        };
        let (ct, ce) = eff(&mut tw.iter().copied());
        let (kt, ke) = eff(&mut kinds.values().map(|v| v.0));
        let ktot: f32 = kinds.values().map(|v| v.0).sum::<f32>().max(1.0);
        let mut kl: Vec<_> = kinds.into_iter().collect();
        kl.sort_by(|a, b| b.1 .0.partial_cmp(&a.1 .0).unwrap());
        let top: Vec<String> = kl
            .iter()
            .take(5)
            .map(|(sig, (cells, n, sw))| {
                let s: Vec<String> = sig.iter().map(|t| t.to_string()).collect();
                format!("{{{}}} {:.0}%/{}b/{:.0}c/{:.0}%sw", s.join("+"), 100.0 * cells / ktot, n, cells / *n as f32, 100.0 * *sw as f32 / *n as f32)
            })
            .collect();
        let multi: f32 = kl.iter().filter(|(sig, _)| sig.len() >= 2).map(|(_, v)| v.0).sum();
        format!("types: chem {} (eff {:.1})  kinds {} (eff {:.1})  mixed {:.0}%  layered {} ({:.0}% of bodied, gap {:.2})  rim {:.2} ({:.0}% >= 1)  top [{}]", ct, ce, kt, ke, (100.0 * multi / ktot).max(0.0), lay_n, 100.0 * lay_cells / ktot, gap_sum / multi_cells.max(1.0), rim_sum / rim_cells.max(1.0), 100.0 * rim_hi / ktot, top.join("  "))
    }

    pub fn chem_line(&self, parts: &[Particle], sample: usize) -> String {
        let per = self.per_buf as usize;
        // Pick the genome buffer with the most alive particles so free-list runs never sample an empty prefix.
        let mut best_b = 0usize;
        let mut best_cnt = 0usize;
        for b in 0..self.genomes.len() {
            let lo = b * per;
            if lo >= parts.len() { break; }
            let hi = (lo + per).min(parts.len());
            let cnt = parts[lo..hi].iter().filter(|p| p.alive != 0 && p.age >= 2).count();
            if cnt > best_cnt {
                best_cnt = cnt;
                best_b = b;
            }
        }
        let b_lo = best_b * per;
        let b_hi = (b_lo + per).min(parts.len());
        let first_alive = parts[b_lo..b_hi].iter().position(|p| p.alive != 0 && p.age >= 2).unwrap_or(0);
        let k = sample.min(b_hi - b_lo - first_alive);
        let s0 = b_lo + first_alive;
        let raw = self.read_at(&self.genomes[best_b], (first_alive * self.lay.gw * 4) as u64, (k * self.lay.gw * 4) as u64);
        let words: &[u32] = bytemuck::cast_slice(&raw);
        let actraw = self.read_at(&self.act, (s0 * ACT * 4) as u64, (k * ACT * 4) as u64);
        let act: &[f32] = bytemuck::cast_slice(&actraw);
        let parts = &parts[s0..s0 + k];
        let half = |s: usize, h: usize| -> f32 {
            let w = words[s * self.lay.gw + h / 2];
            half::f16::from_bits(if h % 2 == 0 { w as u16 } else { (w >> 16) as u16 }).to_f32()
        };
        let off = self.lay.off_chem * 2; // OFF_CHEM in halves
        let rmin = self.cfg.rate_min;
        let evn = self.cfg.ev_norm;
        let pg = self.cfg.poison_gain;
        // Per slot: (energy value, absorption rate) per channel, as the shader sees them.
        let chem: Vec<[(f32, f32); F]> = (0..k)
            .map(|s| {
                let mut e = [(0f32, 0f32); F];
                for c in 0..F {
                    e[c] = (half(s, off + c).clamp(-1.0, 1.0), rmin + (1.0 - rmin) / (1.0 + (-half(s, off + 64 + c)).exp()));
                }
                if evn == 1 {
                    let mean = e.iter().map(|x| x.0).sum::<f32>() / F as f32;
                    let nrm = e.iter().map(|x| (x.0 - mean).powi(2)).sum::<f32>().max(1e-6).sqrt();
                    for x in e.iter_mut() {
                        x.0 = (x.0 - mean) / nrm;
                    }
                } else if evn == 2 {
                    let mean = e.iter().map(|x| x.0).sum::<f32>() / F as f32;
                    let mx = e.iter().map(|x| (x.0 - mean).abs()).fold(1e-6f32, f32::max);
                    for x in e.iter_mut() {
                        x.0 = (x.0 - mean) / mx;
                    }
                } else if evn == 3 {
                    let s_lim = F - self.cfg.signals as usize;
                    let dz = 0.20f32;
                    for x in e[..s_lim].iter_mut() {
                        if x.0.abs() <= dz { x.0 = 0.0; } else { x.0 = x.0.signum() * (x.0.abs() - dz) / (1.0 - dz); }
                    }
                    let psum: f32 = e[..s_lim].iter().map(|x| x.0.max(0.0)).sum();
                    let psum2: f32 = e[..s_lim].iter().map(|x| x.0.max(0.0).powi(2)).sum();
                    let nsum: f32 = e[..s_lim].iter().map(|x| (-x.0).max(0.0)).sum();
                    let psc = (nsum / psum.max(4.0)).min(1.0) / psum2.sqrt().max(1.0);
                    for x in e[..s_lim].iter_mut() {
                        if x.0 > 0.0 { x.0 *= psc; }
                    }
                }
                for x in e.iter_mut() {
                    if x.0 < 0.0 {
                        x.0 *= pg;
                    }
                }
                e
            })
            .collect();
        let sunc = self.cfg.sun_channels as usize;
        let wm = self.cfg.waste_mode == 1 || self.cfg.waste_mode == 2;
        let c2 = self.cfg.conserve >= 1.5 && !wm;
        let s_lim = F - self.cfg.signals as usize;
        let min_c = if self.cfg.mineral_frac > 0.0 { Some(self.cfg.min_ch() as usize) } else { None };
        let ag = self.cfg.aim_gain;
        // What particle o puts into the field: its aim, waste_mode exhaust, or --conserve 2 non-self exhaust.
        let out_dir = |o: usize| -> [f32; F] {
            let mut d = [0f32; F];
            if wm {
                let mut z = 0f32;
                for c in 0..s_lim {
                    d[c] = (-ag * chem[o][c].0).exp();
                    z += d[c];
                }
                if z > 1e-9 { d.iter_mut().for_each(|x| *x /= z); }
            } else if c2 {
                let a = &act[o * ACT + 4..o * ACT + 4 + F];
                let (mut ws, mut ns, mut ls) = (0f32, 0f32, 0f32);
                for c in 0..s_lim {
                    if min_c == Some(c) { continue; }
                    let ev = chem[o][c].0;
                    if ev <= 0.0 {
                        let av = a[c].max(0.0);
                        d[c] = av;
                        ws += av;
                        ns += 1.0;
                    }
                    ls += (-ev.clamp(-1.0, 1.0) * 4.0).exp();
                }
                if ws > 1e-9 {
                    for x in d[..s_lim].iter_mut() { *x /= ws; }
                } else if ns > 0.5 {
                    for c in 0..s_lim {
                        if min_c == Some(c) { continue; }
                        d[c] = if chem[o][c].0 <= 0.0 { 1.0 / ns } else { 0.0 };
                    }
                } else {
                    for c in 0..s_lim {
                        if min_c == Some(c) { continue; }
                        d[c] = (-chem[o][c].0.clamp(-1.0, 1.0) * 4.0).exp() / ls.max(1e-9);
                    }
                }
            } else {
                d.copy_from_slice(&act[o * ACT + 4..o * ACT + 4 + F]);
            }
            d
        };
        let (mut n, mut selfp, mut sunp, mut eatw, mut writers, mut sun_e, mut selff, mut peak) = (0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32);
        for s in 0..k {
            if parts[s].alive == 0 || parts[s].age < 2 {
                continue;
            }
            n += 1.0;
            let a = &act[s * ACT..(s + 1) * ACT];
            let od = out_dir(s);
            let is_writer = if self.cfg.write_smooth != 0.0 {
                a[2] * a[2] * a[3] > 0.01
            } else {
                a[2] > 0.5
            };
            if is_writer {
                writers += 1.0;
            }
            peak += od.iter().cloned().fold(0f32, f32::max);
            for c in 0..F {
                let (ev, rate) = chem[s][c];
                let pv = half(s, off + 32 + c).tanh();
                selfp += od[c] * pv * rate;
                selff += od[c] * ev * rate;
                if c < sunc {
                    sunp += pv * rate;
                    sun_e += ev * rate;
                } else {
                    eatw += (ev * rate).max(0.0);
                }
            }
        }
        let n1 = n.max(1.0);
        // How each particle reacts to what a spatial neighbour writes, against a random
        // particle's writes: positive "nbr - rnd" pull/food means the ecology is coupled.
        #[allow(non_snake_case)]
        let CG = (128.0 * self.cfg.world_scale).round() as usize;
        let cell = |p: &Particle| {
            let x = (((p.pos[0] + 1.0) * 0.5 * CG as f32) as usize).min(CG - 1);
            let y = (((p.pos[1] + 1.0) * 0.5 * CG as f32) as usize).min(CG - 1);
            y * CG + x
        };
        let mut bucket: std::collections::HashMap<usize, Vec<usize>> = Default::default();
        for s in 0..k {
            if parts[s].alive != 0 && parts[s].age >= 2 {
                bucket.entry(cell(&parts[s])).or_default().push(s);
            }
        }
        let react = |s: usize, o: usize| -> (f32, f32) {
            let a = out_dir(o);
            let (mut pull, mut food) = (0f32, 0f32);
            for c in 0..F {
                let (ev, rate) = chem[s][c];
                pull += a[c] * half(s, off + 32 + c).tanh() * rate;
                food += a[c] * ev * rate;
            }
            (pull, food)
        };
        let alive: Vec<usize> = bucket.values().flatten().copied().collect();
        let (mut np, mut nf, mut rp, mut rf, mut m) = (0f32, 0f32, 0f32, 0f32, 0f32);
        let mut h = 0x9E3779B9u32;
        for list in bucket.values() {
            for (j, &s) in list.iter().enumerate() {
                if list.len() < 2 {
                    continue;
                }
                let o = list[(j + 1) % list.len()];
                h = h.wrapping_mul(1664525).wrapping_add(1013904223);
                let r = alive[(h as usize >> 4) % alive.len()];
                let (a, b) = react(s, o);
                let (c, d) = react(s, r);
                np += a;
                nf += b;
                rp += c;
                rf += d;
                m += 1.0;
            }
        }
        let m1 = m.max(1.0);
        // Evolved physics: log2 multipliers of damping and movement gain + field coupling
        // (absorb/push/write), all times --phys.
        let (mut dsum, mut dsq, mut gsum, mut gsq, mut pn) = (0f32, 0f32, 0f32, 0f32, 0f32);
        let (mut casum, mut casq, mut cpsum, mut cpsq, mut cwsum, mut cwsq) = (0f32, 0f32, 0f32, 0f32, 0f32, 0f32);
        let (mut cla, mut clp, mut clw, mut cpay) = (0f32, 0f32, 0f32, 0f32);
        let mut csum = 0f32;
        for &s in &alive {
            csum += self.cfg.cohere_bias + half(s, (self.lay.off_trait + 3) * 2).clamp(-2.0, 2.0);
            let d = half(s, (self.lay.off_trait + 2) * 2).clamp(-3.0, 3.0) * self.cfg.phys;
            let g = half(s, (self.lay.off_trait + 2) * 2 + 1).clamp(-3.0, 3.0) * self.cfg.phys;
            let ca0 = half(s, (self.lay.off_trait + 4) * 2);
            let cp0 = half(s, (self.lay.off_trait + 4) * 2 + 1);
            let cw0 = half(s, (self.lay.off_trait + 5) * 2);
            let ca = ca0.clamp(-3.0, 3.0) * self.cfg.phys;
            let cp = cp0.clamp(-3.0, 3.0) * self.cfg.phys;
            let cw = cw0.clamp(-3.0, 3.0) * self.cfg.phys;
            if ca0.abs() >= 3.0 { cla += 1.0; }
            if cp0.abs() >= 3.0 { clp += 1.0; }
            if cw0.abs() >= 3.0 { clw += 1.0; }
            cpay += (ca.exp2().max(1.0) - 1.0) + (cp.exp2().max(1.0) - 1.0);
            dsum += d;
            dsq += d * d;
            gsum += g;
            gsq += g * g;
            casum += ca; casq += ca * ca;
            cpsum += cp; cpsq += cp * cp;
            cwsum += cw; cwsq += cw * cw;
            pn += 1.0;
        }
        let pn = pn.max(1.0);
        let (dm, gm) = (dsum / pn, gsum / pn);
        let (cam, cpm, cwm) = (casum / pn, cpsum / pn, cwsum / pn);
        let mut phys = format!(
            "  phys: damp x{:.2} (log2 sd {:.2})  gain x{:.2} (log2 sd {:.2})  cohere {:+.2}  coupling abs x{:.2} (sd {:.2}) push x{:.2} (sd {:.2}) write x{:.2} (sd {:.2})  clamp>3 abs/push/write {:.0}/{:.0}/{:.0}%{}",
            dm.exp2(),
            (dsq / pn - dm * dm).max(0.0).sqrt(),
            gm.exp2(),
            (gsq / pn - gm * gm).max(0.0).sqrt(),
            csum / pn,
            cam.exp2(),
            (casq / pn - cam * cam).max(0.0).sqrt(),
            cpm.exp2(),
            (cpsq / pn - cpm * cpm).max(0.0).sqrt(),
            cwm.exp2(),
            (cwsq / pn - cwm * cwm).max(0.0).sqrt(),
            100.0 * cla / pn,
            100.0 * clp / pn,
            100.0 * clw / pn,
            if self.cfg.cost_coupling > 0.0 { format!("  coupling_cost {:.4}/t", self.cfg.cost_coupling * cpay / pn) } else { String::new() }
        );
        if self.cfg.absorb_ctl != 0.0 {
            // Absorb gates over the channels a cell actually tastes (rate > 0.3): mean, spread
            // across those channels, and on its foods vs its poisons.
            let (mut gm, mut gsd, mut gf, mut nf, mut gp, mut np, mut gn) = (0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32);
            for &s in &alive {
                let a = &act[s * ACT + 36..s * ACT + 36 + F];
                let raw_sum: f32 = a.iter().sum();
                // Report the effective gate the shader actually uses: --gate-budget scales all gates
                // down by min(1, budget / sum(raw gates)), then --passive-abs blends in its floor.
                let scale = if self.cfg.gate_budget > 0.0 {
                    (self.cfg.gate_budget / raw_sum.max(1e-6)).min(1.0)
                } else {
                    1.0
                };
                let eff = |v: f32| self.cfg.passive_abs + (1.0 - self.cfg.passive_abs) * v * scale;
                let (mut m, mut m2, mut c) = (0f32, 0f32, 0f32);
                for ch in 0..F {
                    let (ev, rate) = chem[s][ch];
                    if rate < 0.3 {
                        continue;
                    }
                    let g = eff(a[ch]);
                    m += g;
                    m2 += g * g;
                    c += 1.0;
                    if ev > 0.0 {
                        gf += g;
                        nf += 1.0;
                    } else {
                        gp += g;
                        np += 1.0;
                    }
                }
                if c > 0.0 {
                    gm += m / c;
                    gsd += (m2 / c - (m / c).powi(2)).max(0.0).sqrt();
                    gn += 1.0;
                }
            }
            let gn = gn.max(1.0);
            phys += &format!(
                "  gates: mean {:.2}  spread {:.2}  food {:.2}  poison {:.2}",
                gm / gn,
                gsd / gn,
                gf / nf.max(1.0),
                gp / np.max(1.0)
            );
        }
        if self.cfg.season_flip > 0.0 {
            // Season-flip test: the absorb gate on the flipping channels (1, 3) of cells that taste them,
            // split by the sign of their own energy value. A net that tracks the season opens the
            // ev+ gate in the + season and the ev- gate in the - season.
            let (mut gp, mut np, mut gm, mut nm) = (0f32, 0f32, 0f32, 0f32);
            for &s in &alive {
                for ch in [1usize, 3] {
                    let (ev, rate) = chem[s][ch];
                    if rate < 0.3 || ev.abs() < 0.1 {
                        continue;
                    }
                    let g = if self.cfg.absorb_ctl != 0.0 { act[s * ACT + 36 + ch] } else { 1.0 };
                    if ev > 0.0 {
                        gp += g;
                        np += 1.0;
                    } else {
                        gm += g;
                        nm += 1.0;
                    }
                }
            }
            phys += &format!(
                "  flip: season {:+}  gate ev+ {:.2} (n {})  ev- {:.2} (n {})",
                self.cfg.season_at(self.tick),
                gp / np.max(1.0),
                np,
                gm / nm.max(1.0),
                nm
            );
        }
        if self.cfg.sense_ch != 0.0 {
            // Per-channel sense ranges over the channels a cell tastes (rate > 0.3): mean, spread
            // across those channels, and on its foods vs its poisons.
            let (mut rm, mut rsd, mut rf, mut nf, mut rp, mut np, mut rn) = (0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32);
            for &s in &alive {
                let (mut m, mut m2, mut c) = (0f32, 0f32, 0f32);
                for ch in 0..F {
                    let (ev, rate) = chem[s][ch];
                    if rate < 0.3 {
                        continue;
                    }
                    let r = 0.5 + self.cfg.range_max / (1.0 + (-half(s, self.lay.off_sense * 2 + ch)).exp());
                    m += r;
                    m2 += r * r;
                    c += 1.0;
                    if ev > 0.0 {
                        rf += r;
                        nf += 1.0;
                    } else {
                        rp += r;
                        np += 1.0;
                    }
                }
                if c > 0.0 {
                    rm += m / c;
                    rsd += (m2 / c - (m / c).powi(2)).max(0.0).sqrt();
                    rn += 1.0;
                }
            }
            let rn = rn.max(1.0);
            phys += &format!(
                "  senses: range {:.2}  spread {:.2}  food {:.2}  poison {:.2}",
                rm / rn,
                rsd / rn,
                rf / nf.max(1.0),
                rp / np.max(1.0)
            );
        }
        if self.cfg.age_rate > 0.0 {
            // Evolved ageing: mean rate, its half-life, mean age, and how faded the average net is.
            let (mut rs, mut ages, mut fade, mut an) = (0f32, 0f32, 0f32, 0f32);
            for &s in &alive {
                let r = self.cfg.age_rate / (1.0 + (-half(s, (self.lay.off_t2 + 2) * 2 + 1)).exp());
                let age = parts[s].age as f32;
                rs += r;
                ages += age;
                fade += (-r * age).exp();
                an += 1.0;
            }
            let an = an.max(1.0);
            phys += &format!(
                "  ageing: rate {:.5} (half-life {:.0})  age {:.0}  net strength {:.2}",
                rs / an,
                std::f32::consts::LN_2 / (rs / an).max(1e-9),
                ages / an,
                fade / an
            );
        }
        format!(
            "chem (n {}): writers {:.0}%  aim-peak {:.2}  self-pull {:+.3}  self-food {:+.3}  sun-pull {:+.2}  sun-food {:+.2}  eats-writes {:.2}  nbr-pull {:+.3} (rnd {:+.3})  nbr-food {:+.3} (rnd {:+.3})",
            n as u32,
            100.0 * writers / n1,
            peak / n1,
            selfp / n1,
            selff / n1,
            sunp / n1,
            sun_e / n1,
            eatw / n1,
            np / m1,
            rp / m1,
            nf / m1,
            rf / m1
        ) + &phys
    }
}

// --- analysis: how clumped is the population? ------------------------------------

#[derive(Debug, Default)]
pub struct Groups {
    pub n: usize,
    pub mean: f32,
    pub largest: usize,
    pub in_groups: f32,
    pub centres: Vec<(f32, f32, usize)>,
    /// Size-weighted mean polarisation |sum v| / sum |v| over groups (1 = swims as one body).
    pub pol: f32,
    /// Groups that swim as one (pol > 0.5) and groups that also are elongated (axis ratio > 2).
    pub swimmers: usize,
    pub comets: usize,
    /// Swimmers shaped like a tadpole or a jellyfish: long along the heading, a wide head in front and a thin tail
    /// trailing behind (see `tadpole_score`).
    pub tadpoles: usize,
    pub tadpole: Vec<(f32, f32, usize)>,
    /// The most tadpole-like swimmer's score, 0..1 (1 = passes every test).
    pub tadpole_best: f32,
    /// Centres of groups that move as one (pol > 0.5), largest first.
    pub swim: Vec<(f32, f32, usize)>,
    /// Centres of the elongated swimmers (comets), for --follow 2.
    pub comet: Vec<(f32, f32, usize)>,
    /// Body index per 512^2 grid cell (u32::MAX = not in a body), and per body (size, swims, comet).
    pub label: Vec<u32>,
    pub bodies: Vec<(usize, bool, bool)>,
}

/// Side of the body grid: 512, times --world-scale (so a body is the same size in cells).
static BODY_G: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(512);

fn body_g() -> usize {
    BODY_G.load(std::sync::atomic::Ordering::Relaxed)
}

/// Grid cell of a particle in the body grid.
pub fn body_cell(p: &Particle) -> usize {
    let g = body_g();
    #[allow(non_snake_case)]
    let G = g;
    let x = (((p.pos[0] + 1.0) * 0.5 * G as f32) as usize).min(G - 1);
    let y = (((p.pos[1] + 1.0) * 0.5 * G as f32) as usize).min(G - 1);
    y * G + x
}

/// A swimming body with a head and a tail: measured along its direction of travel, it is at least twice as long as it
/// is wide, the part behind the centre reaches at least 1.4x as far as the part in front (a trailing tail), and the
/// front half is at least 1.4x as wide as the back half (a round head, thin string behind).
fn tadpole_score(members: &[usize], cnt: &[u32], g: usize, mx: f32, my: f32, vx: f32, vy: f32) -> f32 {
    let n = (vx * vx + vy * vy).sqrt();
    if n < 1e-9 {
        return 0.0;
    }
    let (ux, uy) = (vx / n, vy / n);
    let (mut w, mut sa, mut sp) = (0f32, 0f32, 0f32);
    let (mut front, mut back) = (0f32, 0f32);
    let (mut wf, mut wb, mut pf, mut pb) = (0f32, 0f32, 0f32, 0f32);
    for &c in members {
        let k = cnt[c] as f32;
        let (dx, dy) = ((c % g) as f32 - mx, (c / g) as f32 - my);
        let (a, p) = (dx * ux + dy * uy, -dx * uy + dy * ux);
        w += k;
        sa += a * a * k;
        sp += p * p * k;
        if a >= 0.0 {
            front = front.max(a);
            wf += k;
            pf += p * p * k;
        } else {
            back = back.max(-a);
            wb += k;
            pb += p * p * k;
        }
    }
    if wf < 1.0 || wb < 1.0 {
        return 0.0;
    }
    // Each test as a fraction of its threshold; the body's score is the weakest one, capped at 1 (1 = a tadpole).
    let long = (sa / w).sqrt() / (2.0 * (sp / w).sqrt().max(0.5));
    let tail = back / (1.4 * front.max(1.0));
    let head = (pf / wf).sqrt() / (1.4 * (pb / wb).sqrt().max(0.3));
    if std::env::var_os("ALIFE_TADPOLE_DEBUG").is_some() {
        eprintln!("tadpole? size {:.0} long {:.2} tail {:.2} head {:.2}", w, (sa / w).sqrt() / (sp / w).sqrt().max(0.5),
                  back / front.max(1.0), (pf / wf).sqrt() / (pb / wb).sqrt().max(0.3));
    }
    long.min(tail).min(head).min(1.0)
}

/// Connected clusters of particles on a 512^2 grid (cells holding >= 2).
pub fn groups(parts: &[Particle]) -> Groups {
    #[allow(non_snake_case)]
    let G = body_g();
    let mut cnt = vec![0u32; G * G];
    let mut vel = vec![[0f32; 3]; G * G];
    let mut alive = 0usize;
    for p in parts.iter().filter(|p| p.alive != 0) {
        let x = (((p.pos[0] + 1.0) * 0.5 * G as f32) as usize).min(G - 1);
        let y = (((p.pos[1] + 1.0) * 0.5 * G as f32) as usize).min(G - 1);
        cnt[y * G + x] += 1;
        let v = &mut vel[y * G + x];
        v[0] += p.vel[0];
        v[1] += p.vel[1];
        v[2] += (p.vel[0] * p.vel[0] + p.vel[1] * p.vel[1]).sqrt();
        alive += 1;
    }
    let mut seen = vec![false; G * G];
    let mut out = Groups::default();
    out.label = vec![u32::MAX; G * G];
    let mut grouped = 0usize;
    let mut stack = Vec::new();
    let mut members = Vec::new();
    for s in 0..G * G {
        if seen[s] || cnt[s] < 2 {
            continue;
        }
        let (mut size, mut sx, mut sy) = (0usize, 0f32, 0f32);
        let (mut vx, mut vy, mut vs) = (0f32, 0f32, 0f32);
        let (mut sxx, mut syy, mut sxy) = (0f32, 0f32, 0f32);
        stack.push(s);
        seen[s] = true;
        members.clear();
        while let Some(c) = stack.pop() {
            members.push(c);
            let k = cnt[c] as usize;
            size += k;
            sx += (c % G) as f32 * k as f32;
            sy += (c / G) as f32 * k as f32;
            let (fx, fy) = ((c % G) as f32, (c / G) as f32);
            sxx += fx * fx * k as f32;
            syy += fy * fy * k as f32;
            sxy += fx * fy * k as f32;
            vx += vel[c][0];
            vy += vel[c][1];
            vs += vel[c][2];
            let (x, y) = ((c % G) as i32, (c / G) as i32);
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || ny < 0 || nx >= G as i32 || ny >= G as i32 {
                    continue;
                }
                let nc = ny as usize * G + nx as usize;
                if !seen[nc] && cnt[nc] >= 2 {
                    seen[nc] = true;
                    stack.push(nc);
                }
            }
        }
        if size >= 30 {
            out.n += 1;
            grouped += size;
            out.largest = out.largest.max(size);
            let f = size as f32;
            let pol = (vx * vx + vy * vy).sqrt() / vs.max(1e-9);
            let (mx, my) = (sx / f, sy / f);
            let (cxx, cyy, cxy) = (sxx / f - mx * mx, syy / f - my * my, sxy / f - mx * my);
            let tr = cxx + cyy;
            let disc = ((cxx - cyy) * (cxx - cyy) * 0.25 + cxy * cxy).sqrt();
            let ratio = ((tr * 0.5 + disc) / (tr * 0.5 - disc).max(1e-3)).sqrt();
            out.pol += pol * f;
            let id = out.bodies.len() as u32;
            for &c in &members {
                out.label[c] = id;
            }
            out.bodies.push((size, pol > 0.5, pol > 0.5 && ratio > 2.0));
            if pol > 0.5 {
                out.swimmers += 1;
                out.swim.push((sx / f / G as f32 * 2.0 - 1.0, sy / f / G as f32 * 2.0 - 1.0, size));
                if ratio > 2.0 {
                    out.comet.push((sx / f / G as f32 * 2.0 - 1.0, sy / f / G as f32 * 2.0 - 1.0, size));
                    out.comets += 1;
                }
                let tp = if size >= 60 { tadpole_score(&members, &cnt, G, mx, my, vx, vy) } else { 0.0 };
                out.tadpole_best = out.tadpole_best.max(tp);
                if tp >= 1.0 {
                    out.tadpoles += 1;
                    out.tadpole.push((mx / G as f32 * 2.0 - 1.0, my / G as f32 * 2.0 - 1.0, size));
                }
            }
            out.centres.push((sx / f / G as f32 * 2.0 - 1.0, sy / f / G as f32 * 2.0 - 1.0, size));
        }
    }
    out.mean = if out.n > 0 { grouped as f32 / out.n as f32 } else { 0.0 };
    out.in_groups = grouped as f32 / alive.max(1) as f32;
    out.pol /= grouped.max(1) as f32;
    out.centres.sort_by(|a, b| b.2.cmp(&a.2));
    out.swim.sort_by(|a, b| b.2.cmp(&a.2));
    out
}

/// Honest low-dimensional morphology line on the actual field lattice (res x res pixels).
/// Replaces the old deprecated `groups ... swimmers ... comets ... tadpoles` line, which counted
/// connected components of a fixed 512^2 sub-pixel grid (so at res=128 any soft density blob split
/// or merged with the mesh, and a blob drifting up a sun gradient passed as a "swimmer"/"comet").
/// What matters at Fraser scale: is the population one space-filling sheet or separate sheets,
/// how packed are occupied pixels, and are there enclosed cell-free clearings (empty components
/// not touching the border)?
fn sheet_line(parts: &[Particle], res: usize) -> String {
    let g = res.max(8);
    let mut cnt = vec![0u32; g * g];
    let mut alive = 0usize;
    for p in parts.iter().filter(|p| p.alive != 0) {
        let x = (((p.pos[0] + 1.0) * 0.5 * g as f32) as isize).clamp(0, g as isize - 1) as usize;
        let y = (((p.pos[1] + 1.0) * 0.5 * g as f32) as isize).clamp(0, g as isize - 1) as usize;
        cnt[y * g + x] += 1;
        alive += 1;
    }
    let nb = |c: usize| -> [(usize, usize); 4] {
        let (x, y) = ((c % g) as isize, (c / g) as isize);
        [
            (x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1),
        ]
        .map(|(a, b)| (a.clamp(0, g as isize - 1) as usize, b.clamp(0, g as isize - 1) as usize))
    };
    let mut seen = vec![false; g * g];
    let mut stack = Vec::new();
    let (mut occ_n, mut sheets, mut largest_cells, mut largest_px) = (0usize, 0usize, 0usize, 0usize);
    for s in 0..g * g {
        if seen[s] || cnt[s] == 0 { continue; }
        seen[s] = true;
        stack.push(s);
        let (mut area, mut cells, mut edge) = (0usize, 0usize, false);
        while let Some(c) = stack.pop() {
            area += 1;
            cells += cnt[c] as usize;
            let (x, y) = (c % g, c / g);
            if x == 0 || y == 0 || x == g - 1 || y == g - 1 { edge = true; }
            for (nx, ny) in nb(c) {
                let nc = ny * g + nx;
                if !seen[nc] && cnt[nc] > 0 { seen[nc] = true; stack.push(nc); }
            }
        }
        let _ = edge;
        occ_n += area;
        largest_px = largest_px.max(area);
        if area >= 16 { sheets += 1; }
        largest_cells = largest_cells.max(cells);
    }
    let mut v: Vec<u32> = cnt.iter().filter(|&&c| c > 0).copied().collect();
    v.sort_unstable();
    let pct = |q: f32| -> u32 {
        if v.is_empty() { 0 } else { v[((v.len() - 1) as f32 * q).round() as usize] }
    };
    // enclosed cell-free clearings: empty 4-connected components that do not touch the border.
    // NOTE: `clearings(>=4px)` still counts ragged cracks/bays; `round(>=12px,rnd>=.4)` is the honest
    // compact-hole sub-count: area >= 12 px (min diameter ~4), fill >= 0.35, 4*pi*A/P^2 >= 0.40.
    let mut seene = vec![false; g * g];
    let (mut clear_n, mut clear_largest, mut clear_area) = (0usize, 0usize, 0usize);
    let (mut round_n, mut round_largest) = (0usize, 0usize);
    for s in 0..g * g {
        if seene[s] || cnt[s] > 0 { continue; }
        seene[s] = true;
        stack.push(s);
        let (mut area, mut border) = (0usize, false);
        let (mut minx, mut maxx, mut miny, mut maxy) = (g, 0usize, g, 0usize);
        let mut perim = 0usize;
        while let Some(c) = stack.pop() {
            area += 1;
            let (x, y) = (c % g, c / g);
            minx = minx.min(x); maxx = maxx.max(x); miny = miny.min(y); maxy = maxy.max(y);
            if x == 0 || y == 0 || x == g - 1 || y == g - 1 { border = true; }
            for (nx, ny) in nb(c) {
                let nc = ny * g + nx;
                if cnt[nc] > 0 { perim += 1; }
                else if !seene[nc] { seene[nc] = true; stack.push(nc); }
            }
        }
        if !border && area >= 4 {
            clear_n += 1;
            clear_largest = clear_largest.max(area);
            clear_area += area;
            let bw = (maxx + 1 - minx) as f32;
            let bh = (maxy + 1 - miny) as f32;
            let fill = area as f32 / (bw * bh).max(1.0);
            let rnd = if perim > 0 { 4.0 * std::f32::consts::PI * area as f32 / (perim * perim) as f32 } else { 0.0 };
            if area >= 12 && fill >= 0.35 && rnd >= 0.40 {
                round_n += 1;
                round_largest = round_largest.max(area);
            }
        }
    }
    format!(
        "sheet: occ {:.1}%  comps>=16px {}  largest {:.1}% pop/{:.1}% occ  cells/px p50/90/max {}/{}/{}  clearings(>=4px) {} (max {}px, {:.2}% area)  round(>=12px,rnd>=.4) {} (max {}px)",
        100.0 * occ_n as f32 / (g * g) as f32,
        sheets,
        100.0 * largest_cells as f32 / alive.max(1) as f32,
        100.0 * largest_px as f32 / occ_n.max(1) as f32,
        pct(0.5), pct(0.9), v.last().copied().unwrap_or(0),
        clear_n,
        clear_largest,
        100.0 * clear_area as f32 / (g * g) as f32,
        round_n,
        round_largest
    )
}

// --- rendering: Voronoi tiles around particles, over the field's own colours -----

#[derive(Clone, Copy)]
pub struct View {
    pub cx: f32,
    pub cy: f32,
    pub zoom: f32,
}

pub fn render(cfg: &Cfg, parts: &[Particle], field: &[f32], view: &View, w: usize, h: usize) -> Vec<u8> {
    let half = 1.0 / view.zoom;
    let scale = w as f32 / (2.0 * half);
    let rmax = (cfg.cell_r * 2.0 / cfg.res as f32 * scale).max(1.2);
    let tissue = cfg.render == 1;
    // tissue: tiles reach much further, so empty space between cells is still tiled (pale, large tiles)
    let rv = if tissue { rmax * 2.5 } else { rmax };
    let bs = rv.ceil().max(2.0) as usize;
    let (bw, bh) = (w / bs + 1, h / bs + 1);
    // Bucket the visible particles by pixel position.
    let mut head = vec![u32::MAX; bw * bh];
    let mut next = vec![u32::MAX; parts.len()];
    let mut px = vec![[0f32; 2]; parts.len()];
    for (i, p) in parts.iter().enumerate() {
        if p.alive == 0 {
            continue;
        }
        let x = (p.pos[0] - (view.cx - half)) * scale;
        let y = (p.pos[1] - (view.cy - half)) * scale;
        if x < -rv || y < -rv || x >= w as f32 + rv || y >= h as f32 + rv {
            continue;
        }
        px[i] = [x, y];
        let bx = (x.max(0.0) as usize / bs).min(bw - 1);
        let by = (y.max(0.0) as usize / bs).min(bh - 1);
        next[i] = head[by * bw + bx];
        head[by * bw + bx] = i as u32;
    }
    let res = cfg.res as usize;
    let crgb: Vec<[f32; 3]> = (0..F).map(channel_rgb).collect();
    let mut img = vec![0u8; w * h * 4];
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    let rows_per = h.div_ceil(threads);
    std::thread::scope(|sc| {
        for (ti, chunk) in img.chunks_mut(rows_per * w * 4).enumerate() {
            let (head, next, px, crgb) = (&head, &next, &px, &crgb);
            sc.spawn(move || {
                for (ry, row) in chunk.chunks_mut(w * 4).enumerate() {
                    let y = ti * rows_per + ry;
                    let fy = y as f32 + 0.5;
                    let by = (y / bs).min(bh - 1) as i32;
                    for x in 0..w {
                        let fx = x as f32 + 0.5;
                        let bx = (x / bs).min(bw - 1) as i32;
                        let (mut d1, mut d2, mut best) = (f32::MAX, f32::MAX, u32::MAX);
                        for oy in -1..=1 {
                            for ox in -1..=1 {
                                let (nx, ny) = (bx + ox, by + oy);
                                if nx < 0 || ny < 0 || nx >= bw as i32 || ny >= bh as i32 {
                                    continue;
                                }
                                let mut k = head[ny as usize * bw + nx as usize];
                                while k != u32::MAX {
                                    let q = px[k as usize];
                                    let d = (q[0] - fx).powi(2) + (q[1] - fy).powi(2);
                                    if d < d1 {
                                        d2 = d1;
                                        d1 = d;
                                        best = k;
                                    } else if d < d2 {
                                        d2 = d;
                                    }
                                    k = next[k as usize];
                                }
                            }
                        }
                        let o = x * 4;
                        let (r1, r2) = (d1.sqrt(), d2.sqrt());
                        let rgb = if tissue {
                            // pale ground, faintly tinted (darkened) by the chemistry under it
                            let wx = (view.cx - half) + fx / scale;
                            let wy = (view.cy - half) + fy / scale;
                            let gx = (((wx + 1.0) * 0.5 * res as f32) as usize).min(res - 1);
                            let gy = (((wy + 1.0) * 0.5 * res as f32) as usize).min(res - 1);
                            let cell = &field[(gy * res + gx) * F..(gy * res + gx + 1) * F];
                            let mut bg = [0.95f32, 0.93, 0.88];
                            for (k, v) in cell.iter().enumerate() {
                                let v = (v.max(0.0) * 0.025).min(0.05);
                                for j in 0..3 {
                                    bg[j] -= (1.0 - crgb[k][j]) * v;
                                }
                            }
                            if best != u32::MAX && r1 < rv {
                                let c = parts[best as usize].colour;
                                let base = [(c & 255) as f32 / 255.0, ((c >> 8) & 255) as f32 / 255.0, ((c >> 16) & 255) as f32 / 255.0];
                                // tile colour: strong near the particle, fading into the ground at the tile's reach
                                let t = r1 / rv;
                                let a = 0.8 * (1.0 - t) * (1.0 - t);
                                let mut col = [0f32; 3];
                                for j in 0..3 {
                                    col[j] = bg[j] + (base[j] * 0.9 - bg[j]) * a;
                                }
                                // Voronoi edge between two particles: a thin dark line. Packed particles = many lines =
                                // dark (nucleus, membrane); sparse ones = few lines = light (cytoplasm).
                                // packing: the closer the neighbours, the darker (keeps the hue), so dense cores and
                                // rims read as nuclei and membranes even when tiles are too small to see
                                let pack = (r2.min(rv) / (1.3 * rmax)).clamp(0.0, 1.0);
                                for j in 0..3 {
                                    col[j] *= 0.5 + 0.5 * pack;
                                }
                                // Voronoi walls once tiles are big enough on screen (zoomed in)
                                let ew = 0.8f32;
                                if r2 > 3.0 && r1 < 0.8 * rmax && r2 < 1.6 * rmax && r2 - r1 < ew {
                                    let e = 0.30 + 0.70 * (r2 - r1) / ew;
                                    for j in 0..3 {
                                        col[j] *= e;
                                    }
                                }
                                // the particle itself: a small dark dot (zoomed in)
                                if rmax > 4.0 && r1 < 0.3 * rmax {
                                    for j in 0..3 {
                                        col[j] *= 0.55;
                                    }
                                }
                                col
                            } else {
                                bg
                            }
                        } else if best != u32::MAX && r1 < rmax {
                            let c = parts[best as usize].colour;
                            let base = [(c & 255) as f32 / 255.0, ((c >> 8) & 255) as f32 / 255.0, ((c >> 16) & 255) as f32 / 255.0];
                            // Squishy cell: bright middle, dark Voronoi border and outer rim.
                            let t = r1 / rmax;
                            let mut s = 1.05 - 0.45 * t * t;
                            if r2 - r1 < 0.9 {
                                s *= 0.45 + 0.55 * (r2 - r1) / 0.9;
                            }
                            if t > 0.8 {
                                s *= 1.0 - (t - 0.8) * 3.0;
                            }
                            [base[0] * s, base[1] * s, base[2] * s]
                        } else {
                            // Background: the field, each channel in its own hue.
                            let wx = (view.cx - half) + fx / scale;
                            let wy = (view.cy - half) + fy / scale;
                            let gx = (((wx + 1.0) * 0.5 * res as f32) as usize).min(res - 1);
                            let gy = (((wy + 1.0) * 0.5 * res as f32) as usize).min(res - 1);
                            let cell = &field[(gy * res + gx) * F..(gy * res + gx + 1) * F];
                            let mut a = [0.02f32, 0.025, 0.04];
                            for (k, v) in cell.iter().enumerate() {
                                let v = (v.max(0.0) * 0.25).min(0.5);
                                a[0] += crgb[k][0] * v;
                                a[1] += crgb[k][1] * v;
                                a[2] += crgb[k][2] * v;
                            }
                            let mut a = [a[0].min(0.55), a[1].min(0.55), a[2].min(0.55)];
                            // --poop with --poop-ch: the dung channel is drawn as brown pellets over the field.
                            if cfg.poop > 0.0 && cfg.dung_ch() >= 0 {
                                // a pellet = a dung spike above its surroundings (old dung spreads into a flat haze)
                                let dc = (cfg.dung_ch() as usize).min(F - 1);
                                let at = |x: i32, y: i32| {
                                    let (x, y) = (x.rem_euclid(res as i32) as usize, y.rem_euclid(res as i32) as usize);
                                    field[(y * res + x) * F + dc].max(0.0)
                                };
                                // Each local dung peak is a round pellet up to 3 squares wide (bigger lump, bigger
                                // pellet), darker towards its rim; the nearest/biggest pellet wins at each pixel.
                                let (fxg, fyg) = ((wx + 1.0) * 0.5 * res as f32, (wy + 1.0) * 0.5 * res as f32);
                                let (mut t, mut rr) = (0.0f32, 1.0f32);
                                for oy in -1..=1 {
                                    for ox in -1..=1 {
                                        let (ix, iy) = (gx as i32 + ox, gy as i32 + oy);
                                        let v = at(ix, iy);
                                        if v < at(ix + 1, iy) || v < at(ix - 1, iy) || v < at(ix, iy + 1) || v < at(ix, iy - 1) {
                                            continue; // not a peak
                                        }
                                        let ring = (at(ix + 2, iy) + at(ix - 2, iy) + at(ix, iy + 2) + at(ix, iy - 2)) * 0.25;
                                        let s = ((v - ring - 0.06 * cfg.poop) / (0.15 * cfg.poop)).clamp(0.0, 1.0);
                                        if s <= 0.0 {
                                            continue;
                                        }
                                        let (ux, uy) = (fxg - ix as f32 - 0.5, fyg - iy as f32 - 0.5);
                                        let r = (ux * ux + uy * uy).sqrt() / (0.6 + 0.9 * s);
                                        let cov = (1.0 - r).clamp(0.0, 0.15) / 0.15;
                                        if cov > t {
                                            t = cov;
                                            rr = r;
                                        }
                                    }
                                }
                                let shade = 1.2 - 0.6 * rr.min(1.0);
                                let brown = [0.42 * shade, 0.25 * shade, 0.09 * shade];
                                for k in 0..3 {
                                    a[k] += (brown[k] - a[k]) * t;
                                }
                            }
                            a
                        };
                        row[o] = (rgb[0].clamp(0.0, 1.0) * 255.0) as u8;
                        row[o + 1] = (rgb[1].clamp(0.0, 1.0) * 255.0) as u8;
                        row[o + 2] = (rgb[2].clamp(0.0, 1.0) * 255.0) as u8;
                        row[o + 3] = 255;
                    }
                }
            });
        }
    });
    img
}

fn write_png(path: &str, buf: &[u8], w: usize, h: usize) -> Result<()> {
    let file = std::fs::File::create(path)?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w as u32, h as u32);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()?.write_image_data(buf)?;
    Ok(())
}

fn hud(buf: &mut [u8], w: usize, h: usize, line: &str) {
    crate::video::panel(buf, w, h, 0, 0, line.len() * 12 + 16, 26, [0, 0, 0], 0.6);
    crate::video::text(buf, w, h, 8, 6, 2, line, [230, 230, 230], 1.0);
}

fn focus(g: &Groups, zoom: f32) -> View {
    let lim = 1.0 - 1.0 / zoom.max(1.0);
    match g.centres.first() {
        Some(&(x, y, _)) if zoom > 1.0 => View { cx: x.clamp(-lim, lim), cy: y.clamp(-lim, lim), zoom },
        _ => View { cx: 0.0, cy: 0.0, zoom: zoom.max(1.0) },
    }
}

// --- driver ------------------------------------------------------------------------

pub fn run(args: impl Iterator<Item = String>) -> Result<()> {
    let argv: Vec<String> = args.collect();
    println!(
        "build: alife {} stamp {}",
        env!("CARGO_PKG_VERSION"),
        option_env!("ALIFE_BUILD_ID").unwrap_or("dev")
    );
    println!("argv: {}", argv.join(" "));
    let cfg = Cfg::parse(argv.into_iter())?;
    println!("neural: {:?}", cfg);
    cfg.warn_known_traps();
    BODY_G.store((512.0 * cfg.world_scale).round() as usize, std::sync::atomic::Ordering::Relaxed);
    let mut eng = Engine::new(cfg.clone())?;
    println!(
        "sun map: {}",
        eng.world
            .src
            .iter()
            .enumerate()
            .map(|(s, (_, _, ch))| format!("s{s}->c{ch}(mask {:#x})", eng.world.mask[s]))
            .collect::<Vec<_>>()
            .join(" ")
    );
    let t0 = Instant::now();
    let end = eng.tick + cfg.ticks;
    let mut last = Instant::now();
    let mut last_tick = eng.tick;
    let start = eng.tick;
    let mut trial = assay::Trial::start(&eng)?;
    // ticks at which to record replay frames during the run, ascending
    let mut shots: std::collections::VecDeque<u32> = std::collections::VecDeque::new();
    let mut rw = match (&cfg.replay, cfg.replay_during) {
        (Some(out), true) => {
            if cfg.replay_bursts == 0 {
                shots.extend((0..=cfg.ticks / cfg.frame_every).map(|k| start + k * cfg.frame_every));
            } else {
                let b = cfg.replay_bursts;
                let span = (cfg.frames.max(1) - 1) * cfg.frame_every;
                for j in 1..=b {
                    let seg_end = start + (cfg.ticks as u64 * j as u64 / b as u64) as u32;
                    let s0 = seg_end.saturating_sub(span).max(start);
                    shots.extend((0..cfg.frames).map(|k| s0 + k * cfg.frame_every).filter(|&t| t <= seg_end));
                }
            }
            Some(ReplayWriter::open(&cfg, out)?)
        }
        _ => None,
    };
    let mut vw = match (&cfg.video, cfg.video_during) {
        (Some(out), true) => {
            if shots.is_empty() {
                shots.extend((0..=cfg.ticks / cfg.frame_every).map(|k| start + k * cfg.frame_every));
            }
            Some(VideoWriter::open(&cfg, out)?)
        }
        _ => None,
    };
    if rw.is_some() || vw.is_some() {
        while shots.front() == Some(&eng.tick) {
            shots.pop_front();
            if let Some(w) = rw.as_mut() {
                w.frame(&eng)?;
            }
            if let Some(v) = vw.as_mut() {
                v.frame(&eng)?;
            }
        }
    }
    const STALL_TICKS: f32 = 50_000.0;
    let mut slow = 0u32;
    let mut gens = 0f64;
    while eng.tick < end {
        let n = cfg.report_every.min(end - eng.tick);
        if rw.is_some() || vw.is_some() {
            // step to each shot inside this report interval
            let stop = eng.tick + n;
            while eng.tick < stop {
                let next = shots.front().copied().unwrap_or(u32::MAX).min(stop);
                eng.step(next - eng.tick);
                while shots.front() == Some(&eng.tick) {
                    shots.pop_front();
                    if let Some(w) = rw.as_mut() {
                        w.frame(&eng)?;
                    }
                    if let Some(v) = vw.as_mut() {
                        v.frame(&eng)?;
                    }
                }
            }
        } else {
            eng.step(n);
        }
        if let Some(trial) = &mut trial { trial.sample(&eng)?; }
        let s = eng.stats();
        let dt = last.elapsed().as_secs_f32();
        // Generation time = ticks for the births to replace the population (last tick's births; noisy at small pops).
        // Generations so far: each report interval adds interval x births / population.
        let gen_t = if s.births > 0 { s.alive as f32 / s.births as f32 } else { f32::INFINITY };
        gens += n as f64 * s.births as f64 / s.alive.max(1) as f64;
        let brain = format!("  gen {:.0}t ({:.1} gens)  params {:.0}{}{}", gen_t, gens, s.params,
            if cfg.sense_mut > 0.0 { format!("  senses {:.1}", s.senses) } else { String::new() },
            if cfg.div_reg > 0.0 { format!("  kinds {:.1} dreg-max {:.2}", s.kinds, s.dreg_max) } else { String::new() });
        println!(
            "tick {:>7}  pop {:>8}  born {:>5}  died {:>5}  spawn {:>4}  E {:.2}  gain {:.4}  write {:.4}  dig {:.1e}  eat {:.1e}  speed {:.2}  hid {:.1}  range {:.1}  fid {:.2}  split {:.2}  {:.0} t/s  turn {:.0}deg ({:.0}% moving) ovf {}{}{}",
            eng.tick, s.alive, s.births, s.deaths, s.spawns, s.energy, s.gain, s.write, s.dig, s.eat, s.speed, s.hidden, s.range, s.fidelity, s.split,
            (eng.tick - last_tick) as f32 / dt, s.turn, s.moving * 100.0, s.ovf, brain,
            if cfg.steer_probe != 0.0 { format!("  steer now {:.3} best {:.3}", s.steer_now, s.steer_best) } else { String::new() } + &if cfg.hgt > 0.0 { format!("  swaps {:.1e}", s.swaps) } else { String::new() } + &if cfg.poop > 0.0 { format!("  poops {:.1e}", s.poops) } else { String::new() } + &if cfg.merge > 0.0 { format!("  merges {:.1e} will {:.3}", s.merges, s.merge_will) } else if cfg.share_evo != 0 { format!("  share {:.3}", s.merge_will) } else { String::new() } + &if cfg.balance > 0.0 { format!("  lost {:.4} ({:.0}% of food)", s.lost, 100.0 * s.lost / (s.gain + s.lost).max(1e-9)) } else { String::new() } + &if cfg.macro_p > 0.0 { format!("  jumps {:.1e}", s.macros) } else { String::new() } + &if cfg.gate_static >= 3.0 { format!("  frozen-half {:.1}% fb {} fd {}", 100.0 * s.frozen as f32 / s.alive.max(1) as f32, s.frozen_births, s.frozen_deaths) } else { String::new() }
        );
        {
            let h = s.speed_hist;
            println!(
                "  motion: speed bins% <005 {:.1} 005-01 {:.1} 01-02 {:.1} 02-04 {:.1} 04-08 {:.1} 08-16 {:.1} >=16 {:.1}  fast>0.02 now {:.1}%  axis cos4 {:+.3}  |acc| {:.3}",
                h[0] * 100.0, h[1] * 100.0, h[2] * 100.0, h[3] * 100.0, h[4] * 100.0, h[5] * 100.0, h[6] * 100.0,
                s.fast_now * 100.0, s.axis, s.acc_mean
            );
        }
        if cfg.ladder != 1.0 {
            // cells and mean energy per strip, easiest first
            let k = cfg.strips as usize;
            let mut c = vec![(0u32, 0f32); k];
            for q in eng.particles().iter().filter(|q| q.alive != 0) {
                let b = (((q.pos[0] + 1.0) * 0.5 * k as f32) as usize).min(k - 1);
                c[b].0 += 1;
                c[b].1 += q.energy;
            }
            let j = |v: Vec<String>| v.join(" ");
            println!("  strips {}  energy {}", j(c.iter().map(|x| x.0.to_string()).collect()), j(c.iter().map(|x| format!("{:.2}", x.1 / x.0.max(1) as f32)).collect()));
        }
        last = Instant::now();
        last_tick = eng.tick;
        // Turnover watchdog. born/died above are counts for the LAST TICK only; say it in units that cannot be
        // misread, and shout when evolution has (nearly) stopped: too few births to replace the population.
        {
            let replace = if s.births > 0 { s.alive as f32 / s.births as f32 } else { f32::INFINITY };
            slow = if replace > STALL_TICKS { slow + 1 } else { 0 };
            if slow == 3 || (slow > 3 && slow % 10 == 0) {
                println!(
                    "  STALL: {} births/tick for {} cells = population replaced every {:.0} ticks (> {}) for {} reports; evolution has nearly stopped",
                    s.births, s.alive, replace, STALL_TICKS, slow
                );
            }
        }
        if s.alive == 0 && cfg.spawn_n == 0 {
            println!("extinct");
            break;
        }
        if eng.tick % (cfg.report_every * 5) == 0 || eng.tick >= end {
            let parts = eng.particles();
            let g = groups(&parts);
            // `g` still feeds the camera/types-line; the old `groups/swimmers/comets/tadpoles` print was
            // deprecated 2026-12-30: it was sub-pixel density clusters, not bodies, and misled the report.
            println!("  {}", sheet_line(&parts, cfg.res as usize));
            println!("  on-sun {:.1}%", 100.0 * eng.on_sun(&parts));
            println!("  {}", eng.types_line(&parts, &g));
            println!("  {}", eng.chem_line(&parts, 20000));
            if cfg.clock != 0.0 || cfg.tempo > 0.0 || cfg.plast > 0.0 {
                let pc = |h: &[u32]| { let t = h.iter().sum::<u32>().max(1) as f32; h.iter().map(|&x| format!("{:.0}", 100.0 * x as f32 / t)).collect::<Vec<_>>().join("/") };
                println!("  rates %: think every 1/2/4/8/16 [{}]  tempo slow..fast [{}]  learn none/low/mid/high [{}]", pc(&s.clock_h), pc(&s.tempo_h), pc(&s.plast_h));
            }
            if cfg.sources != 0 {
                println!("  {}", eng.sources_line(&parts, &g));
            }
            let fld = eng.field();
            {
                // Energy ledger: what the cells hold + what the field holds on the food channels.
                let sq = (cfg.res * cfg.res) as usize;
                let nf = F - cfg.signals as usize;
                let fe: f64 = (0..sq.min(fld.len() / F)).map(|q| (0..nf).map(|k| fld[q * F + k].max(0.0) as f64).sum::<f64>()).sum();
                // --sorb: immobile bound organic mass lives after the main lanes; include it in the ledger
                // (it is not visible to absorption/senses, so mobile field alone understates total energy).
                let bound: f64 = if eng.bound_words > 0 {
                    let raw = eng.read_at(&eng.field, eng.bound_off * 4, eng.bound_words * 4);
                    let vals: &[f32] = bytemuck::cast_slice(&raw);
                    vals.iter().map(|&v| (v.max(0.0)) as f64).sum()
                } else {
                    0.0
                };
                let ce: f64 = parts.iter().filter(|p| p.alive != 0).map(|p| p.energy.max(0.0) as f64).sum();
                let neg: f64 = (0..sq.min(fld.len() / F)).map(|q| (0..nf).map(|k| fld[q * F + k].min(0.0) as f64).sum::<f64>()).sum();
                // each live cell also carries its --corpse reserve (paid at birth, dropped at death)
                let ce = ce + cfg.corpse as f64 * parts.iter().filter(|p| p.alive != 0).count() as f64;
                let pl = eng.pool();
                // --recycle: hold the total fixed; small leaks (cells that die in debt, rounding) are settled through the pool
                let fix = if cfg.recycle > 0.0 {
                    let tot = ce + fe + pl[0] as f64;
                    let want = cfg.recycle as f64 * (cfg.res as f64 * cfg.res as f64);
                    eng.set_pool(pl[0] + (want - tot) as f32);
                    format!("  (pool corrected by {:+.1})", want - tot)
                } else {
                    String::new()
                };
                println!("  ledger: cells {:.1}  field {:.1}{}  pool {:.1}  total {:.1}  negative field {:.1}{}", ce, fe,
                    if bound > 0.0 { format!("  bound {:.1}", bound) } else { String::new() },
                    pl[0], ce + fe + bound + pl[0] as f64, neg,
                    if cfg.recycle > 0.0 { format!("  | sun payout k {:.3}, decayed {:.1}/tick, paid {:.1}/tick{fix}", pl[1], pl[2], pl[3]) } else { String::new() });
                let hidden = eng.read(&eng.hidden);
                let hid = bytemuck::cast_slice(&hidden);
                let ba = eng.brain_activity_from(&parts, hid);
                let (p10, p50, p90, s_h, f_h) = eng.brain_spread_from(&parts, hid);
                println!("  brain: {}  | cell|h| p10/50/90 {p10:.2}/{p50:.2}/{p90:.2} (slow {s_h:.2} vs fast {f_h:.2})", ba.iter().enumerate().map(|(l, (m, z))| {
                    let act_frac = (1.0 - z).max(0.0);
                    let m_act = if act_frac > 1e-4 { m / act_frac } else { 0.0 };
                    format!("L{l} mean|h| {m:.2} ({:.0}% active, act|h| {m_act:.2})", act_frac * 100.0)
                }).collect::<Vec<_>>().join("  "));
            }
            {
                let cells = fld.len() / F;
                let mut mean = [0f32; F];
                let mut max = [0f32; F];
                for c in 0..cells {
                    for k in 0..F {
                        let v = fld[c * F + k];
                        mean[k] += v / cells as f32;
                        max[k] = max[k].max(v);
                    }
                }
                let sun: Vec<String> = (0..cfg.sun_channels as usize).map(|k| format!("{:.3}/{:.2}", mean[k], max[k])).collect();
                let other: f32 = mean[cfg.sun_channels as usize..].iter().sum();
                let nfood = F - cfg.signals as usize;
                let food: f32 = mean[cfg.sun_channels as usize..nfood.max(cfg.sun_channels as usize)].iter().sum();
                let enz: f32 = if nfood < F { mean[nfood..].iter().sum() } else { 0.0 };
                println!("  field sun mean/max [{}]  other channels total mean {:.4}  organic-food mean {:.4}  enzyme mean {:.4}", sun.join(" "), other, food, enz);
                let org: Vec<String> = (cfg.sun_channels as usize..F).map(|k| format!("c{}:{:.3}", k, mean[k])).collect();
                println!("  field organic means {}", org.join(" "));
                let orgm: Vec<String> = (cfg.sun_channels as usize..F).filter(|&k| max[k] > 0.5).map(|k| format!("c{}:{:.1}", k, max[k])).collect();
                println!("  field organic max>0.5 {}", orgm.join(" "));
                if cfg.phase_sep > 0.0 && cfg.phase_ch > 0 {
                    // Phase-separation telemetry: pixels in the low (<0.2D), spinodal/mid, and high (>0.8D) bands.
                    let d = cfg.phase_hi.max(1e-3);
                    let (lo_b, hi_b) = (0.2 * d, 0.8 * d);
                    let mut ps: Vec<String> = Vec::new();
                    let c1 = ((cfg.sun_channels + cfg.phase_ch) as usize).min(F);
                    for c in cfg.sun_channels as usize..c1 {
                        let (mut nlo, mut nmid, mut nhi) = (0usize, 0usize, 0usize);
                        let (mut s, mut s2) = (0f64, 0f64);
                        for q in 0..cells {
                            let v = fld[q * F + c];
                            if v < lo_b { nlo += 1; } else if v > hi_b { nhi += 1; } else { nmid += 1; }
                            s += v as f64; s2 += (v as f64) * (v as f64);
                        }
                        let m = s / cells as f64;
                        let sd = ((s2 / cells as f64) - m * m).max(0.0).sqrt();
                        ps.push(format!("c{}: mean {:.3} sd {:.3} low {:.0}% mid {:.0}% high {:.0}%", c, m, sd,
                            100.0 * nlo as f64 / cells as f64, 100.0 * nmid as f64 / cells as f64, 100.0 * nhi as f64 / cells as f64));
                    }
                    println!("  phase [D={:.3}] {}", d, ps.join("  "));
                }
            }
            if let Some(snap) = &cfg.snap {
                let mut img = render(&eng.cfg, &parts, &fld, &View { cx: 0.0, cy: 0.0, zoom: 1.0 }, 900, 900);
                hud(&mut img, 900, 900, &format!("tick {}  pop {}", eng.tick, s.alive));
                write_png(&snap.replace("{t}", &eng.tick.to_string()), &img, 900, 900)?;
                if cfg.snap_zoom > 1.0 {
                    let v = focus(&g, cfg.snap_zoom);
                    let mut z = render(&eng.cfg, &parts, &fld, &v, 900, 900);
                    hud(&mut z, 900, 900, &format!("tick {}  zoom {:.0}x", eng.tick, v.zoom));
                    write_png(&snap.replace("{t}", &format!("{}-zoom", eng.tick)), &z, 900, 900)?;
                }
            }
        }
    }
    println!("ran {} ticks in {:.1}s", cfg.ticks, t0.elapsed().as_secs_f32());
    if cfg.profile > 0 {
        println!("{}", eng.profile(cfg.profile));
    }
    if cfg.osc_probe > 1 {
        println!("{}", osc_probe(&mut eng, cfg.osc_probe));
    }
    if let Some(path) = &cfg.save {
        eng.save(path)?;
        println!("saved {path}");
    }
    if let Some(mut v) = vw.take() {
        for _ in 0..cfg.video_tail {
            eng.step(3);
            v.frame(&eng)?;
        }
        v.finish()?;
    } else if let Some(out) = cfg.video.clone() {
        record(&mut eng, &out)?;
    }
    if let Some(w) = rw.take() {
        w.finish()?;
    } else if let Some(out) = cfg.replay.clone() {
        record_replay(&mut eng, &out)?;
    }
    Ok(())
}

/// Writes .alr replays (format below) one frame at a time.
struct ReplayWriter {
    f: std::io::BufWriter<std::fs::File>,
    out: String,
    res: usize,
    fres: usize,
    skip: usize,
    crgb: Vec<[f32; 3]>,
    frames: u32,
    bytes: usize,
}

impl ReplayWriter {
    fn open(cfg: &Cfg, out: &str) -> Result<Self> {
        use std::io::Write;
        let res = cfg.res as usize;
        // keep the field near full resolution (fine chemistry: membranes, trails), at most 512 across;
        // step = res / fres must divide res exactly or the stored field is cropped
        let fres = res / res.div_ceil(512);
        let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
        f.write_all(b"ALR1")?;
        for v in [1u32, cfg.res, cfg.cell_r.to_bits(), fres as u32] {
            f.write_all(&v.to_le_bytes())?;
        }
        let skip = if cfg.replay_life != 0 { cfg.sun_channels as usize } else { 0 };
        Ok(Self { f, out: out.to_string(), res, fres, skip, crgb: (0..F).map(channel_rgb).collect(), frames: 0, bytes: 0 })
    }

    fn frame(&mut self, eng: &Engine) -> Result<()> {
        use std::io::Write;
        let (res, fres) = (self.res, self.fres);
        let parts = eng.particles();
        let fld = eng.field();
        let alive: Vec<&Particle> = parts.iter().filter(|p| p.alive != 0).collect();
        let mut buf = Vec::with_capacity(8 + fres * fres * 3 + alive.len() * 8);
        buf.extend_from_slice(&eng.tick.to_le_bytes());
        buf.extend_from_slice(&(alive.len() as u32).to_le_bytes());
        let step = res / fres;
        for gy in 0..fres {
            for gx in 0..fres {
                // average the field over the stepÃ—step block, coloured like render()'s background
                let mut a = [0.0f32; 3];
                for sy in 0..step {
                    for sx in 0..step {
                        let c = (gy * step + sy) * res + gx * step + sx;
                        for (k, v) in fld[c * F..(c + 1) * F].iter().enumerate().skip(self.skip) {
                            let v = (v.max(0.0) * 0.25).min(0.5);
                            for j in 0..3 {
                                a[j] += self.crgb[k][j] * v;
                            }
                        }
                    }
                }
                let n = (step * step) as f32;
                for j in 0..3 {
                    let v = (0.02 + 0.005 * j as f32 + a[j] / n).min(0.55);
                    buf.push((v * 255.0) as u8);
                }
            }
        }
        for p in alive {
            let q = |v: f32| (((v + 1.0) * 0.5).clamp(0.0, 1.0) * 65535.0) as u16;
            buf.extend_from_slice(&q(p.pos[0]).to_le_bytes());
            buf.extend_from_slice(&q(p.pos[1]).to_le_bytes());
            let c = p.colour;
            buf.extend_from_slice(&[(c & 255) as u8, ((c >> 8) & 255) as u8, ((c >> 16) & 255) as u8]);
            buf.push((p.energy * 127.5).clamp(0.0, 255.0) as u8);
        }
        self.bytes += buf.len();
        self.frames += 1;
        self.f.write_all(&buf)?;
        Ok(())
    }

    fn finish(mut self) -> Result<()> {
        use std::io::Write;
        self.f.flush()?;
        println!("wrote {} ({} frames, {:.0} MB)", self.out, self.frames, self.bytes as f64 / 1e6);
        Ok(())
    }
}

/// Particle-level recording for `tools/replay.html`. Little-endian:
///   header: b"ALR1", u32 version (1), u32 res, f32 cell_r, u32 field_res
///   frame:  u32 tick, u32 n, field_resÂ² Ã— RGB u8 (field background),
///           n Ã— { u16 x, u16 y (0..65535 over -1..1), u8 r, g, b, u8 energy (0..2 â†’ 0..255) }
fn record_replay(eng: &mut Engine, out: &str) -> Result<()> {
    let cfg = eng.cfg.clone();
    let mut w = ReplayWriter::open(&cfg, out)?;
    for fi in 0..cfg.frames {
        if fi > 0 {
            eng.step(cfg.frame_every);
        }
        w.frame(eng)?;
    }
    w.finish()
}

fn record(eng: &mut Engine, out: &str) -> Result<()> {
    let cfg = eng.cfg.clone();
    let (w, h) = (cfg.size as usize, cfg.size as usize);
    let mut child = Command::new(crate::video::ffmpeg_cmd())
        .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s"])
        .arg(format!("{w}x{h}"))
        .args(["-r", "30", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium"]).args(["-crf", &cfg.crf.to_string()])
        .arg(out)
        .stdin(Stdio::piped())
        .spawn()
        .context("starting ffmpeg")?;
    let stdin = child.stdin.as_mut().context("ffmpeg stdin")?;
    let parts = eng.particles();
    let mut view = focus(&groups(&parts), cfg.zoom);
    if cfg.follow != 0 && cfg.zoom > 1.0 {
        // Start on the biggest group that moves as one body.
        let g = groups(&parts);
        let first = if cfg.follow == 4 && !g.tadpole.is_empty() {
            g.tadpole.iter().max_by_key(|c| c.2)
        } else if (cfg.follow == 2 || cfg.follow == 4) && !g.comet.is_empty() {
            g.comet.iter().max_by_key(|c| c.2)
        } else {
            g.swim.first()
        };
        if let Some(&(x, y, _)) = first {
            let lim = 1.0 - 1.0 / cfg.zoom;
            view.cx = x.clamp(-lim, lim);
            view.cy = y.clamp(-lim, lim);
        }
    }
    // Smooth camera: the target is re-picked every few frames, but the view glides toward it
    // with eased, speed-limited steps, and small target wobble (group centroids jitter as
    // members come and go) is ignored, so the picture never jerks.
    let fixed = !cfg.look[0].is_nan() && !cfg.look[1].is_nan();
    if fixed {
        let lim = 1.0 - 1.0 / cfg.zoom.max(1.0);
        view.cx = cfg.look[0].clamp(-lim, lim);
        view.cy = cfg.look[1].clamp(-lim, lim);
    }
    let (mut tx, mut ty) = (view.cx, view.cy);
    let (mut vx, mut vy) = (0f32, 0f32);
    let screen = 2.0 / cfg.zoom.max(1.0); // view width in world units
    // --follow 3: follow one being: a fast cell in a small clump outside the big bodies (re-picked if it dies)
    let mut track: Option<usize> = None;
    let mut trace = match &cfg.trace {
        Some(p) => Some(std::io::BufWriter::new(std::fs::File::create(p).context("trace file")?)),
        None => None,
    };
    let pick =|parts: &[Particle], salt: u64| -> Option<usize> {
        let g = groups(parts);
        let gg = body_g();
        let mut cnt = vec![0u16; gg * gg];
        for p in parts.iter().filter(|p| p.alive != 0) {
            let c = body_cell(p);
            cnt[c] = cnt[c].saturating_add(1);
        }
        let mut c: Vec<(f32, usize)> = parts.iter().enumerate()
            .filter(|(_, p)| { p.alive != 0 && p.age > 30 && cnt[body_cell(p)] >= 2 && g.label[body_cell(p)] == u32::MAX })
            .map(|(k, p)| (p.vel[0].hypot(p.vel[1]), k)).collect();
        c.sort_by(|a, b| b.0.total_cmp(&a.0));
        c.truncate(25);
        if c.is_empty() { return None; }
        let h = (salt ^ 0x9E37_79B9_7F4A_7C15).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 33;
        Some(c[(h as usize) % c.len()].1)
    };
    for f in 0..cfg.frames {
        if f > 0 {
            eng.step(cfg.frame_every);
        }
        let parts = eng.particles();
        if cfg.follow == 3 && cfg.zoom > 1.0 {
            if track.map_or(true, |k| parts[k].alive == 0) {
                track = pick(&parts, cfg.seed as u64 ^ eng.tick as u64);
                if let Some(k) = track {
                    if f == 0 { view.cx = parts[k].pos[0]; view.cy = parts[k].pos[1]; }
                }
            }
            if let Some(k) = track {
                let lim = 1.0 - 1.0 / cfg.zoom;
                tx = parts[k].pos[0].clamp(-lim, lim);
                ty = parts[k].pos[1].clamp(-lim, lim);
            }
        }
        let every = if cfg.follow != 0 { 5 } else { 30 };
        if cfg.zoom > 1.0 && cfg.follow != 3 && !fixed && f % every == every - 1 {
            // Follow the nearest big group (with --follow 1: the nearest swimmer).
            let g = groups(&parts);
            // --follow 4: tadpole-shaped swimmers (head + tail), else comets, else swimmers.
            let pool = if cfg.follow == 4 && !g.tadpole.is_empty() {
                &g.tadpole
            } else if (cfg.follow == 2 || cfg.follow == 4) && !g.comet.is_empty() {
                &g.comet
            } else if cfg.follow != 0 {
                &g.swim
            } else {
                &g.centres
            };
            let min = if cfg.follow != 0 { 30 } else { 100 };
            if let Some(&(x, y, _)) = pool.iter().filter(|c| c.2 >= min).min_by(|a, b| {
                ((a.0 - tx).powi(2) + (a.1 - ty).powi(2)).total_cmp(&((b.0 - tx).powi(2) + (b.1 - ty).powi(2)))
            }) {
                let lim = 1.0 - 1.0 / cfg.zoom;
                let (nx, ny) = (x.clamp(-lim, lim), y.clamp(-lim, lim));
                if ((nx - tx).powi(2) + (ny - ty).powi(2)).sqrt() > 0.08 * screen {
                    tx = nx;
                    ty = ny;
                }
            }
        }
        if cfg.zoom > 1.0 {
            // critically damped spring toward the target, top speed 0.6% of the view per frame
            // --follow 2 (comets): a stiffer, faster camera that keeps up with a swimming body
            let (k, d) = if cfg.follow >= 2 { (0.012, 0.18) } else { (0.004, 0.13) };
            vx = vx * (1.0 - d) + (tx - view.cx) * k;
            vy = vy * (1.0 - d) + (ty - view.cy) * k;
            let sp = (vx * vx + vy * vy).sqrt();
            let max = if cfg.follow >= 2 { 0.02 } else { 0.006 } * screen;
            if sp > max {
                vx *= max / sp;
                vy *= max / sp;
            }
            view.cx += vx;
            view.cy += vy;
        }
        let fld = eng.field();
        if let (Some(tw), Some(k)) = (trace.as_mut(), track) {
            let p = &parts[k];
            let r = cfg.res as usize;
            let gx = (((p.pos[0] + 1.0) * 0.5 * r as f32) as usize).min(r - 1);
            let gy = (((p.pos[1] + 1.0) * 0.5 * r as f32) as usize).min(r - 1);
            let at = |x: usize, y: usize, c: usize| fld[(y * r + x) * F as usize + c];
            let (xm, xp, ym, yp) = ((gx + r - 1) % r, (gx + 1) % r, (gy + r - 1) % r, (gy + 1) % r);
            let val: Vec<f32> = (0..F as usize).map(|c| at(gx, gy, c)).collect();
            let gxv: Vec<f32> = (0..F as usize).map(|c| 0.5 * (at(xp, gy, c) - at(xm, gy, c))).collect();
            let gyv: Vec<f32> = (0..F as usize).map(|c| 0.5 * (at(gx, yp, c) - at(gx, ym, c))).collect();
            let (hid, act) = eng.brain_of(k);
            let js = |v: &[f32]| v.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(",");
            writeln!(tw, "{{\"f\":{f},\"tick\":{},\"id\":{k},\"pos\":[{:.5},{:.5}],\"vel\":[{:.5},{:.5}],\"e\":{:.4},\"age\":{},\"colour\":{},\"view\":[{:.5},{:.5},{:.3}],\"val\":[{}],\"gx\":[{}],\"gy\":[{}],\"hid\":[{}],\"act\":[{}]}}",
                eng.tick, p.pos[0], p.pos[1], p.vel[0], p.vel[1], p.energy, p.age, p.colour, view.cx, view.cy, view.zoom,
                js(&val), js(&gxv), js(&gyv), js(&hid), js(&act))?;
        }
        let alive = parts.iter().filter(|p| p.alive != 0).count();
        let mut img = render(&cfg, &parts, &fld, &view, w, h);
        if cfg.hud != 0 { hud(&mut img, w, h, &format!("tick {}  pop {}  zoom {:.1}x", eng.tick, alive, view.zoom)); }
        stdin.write_all(&img)?;
    }
    drop(child.stdin.take());
    if !child.wait()?.success() {
        bail!("ffmpeg failed");
    }
    println!("wrote {out}");
    Ok(())
}

/// Streams rendered Voronoi frames straight to ffmpeg during a run (compact tick 0 -> end timelapses).
struct VideoWriter {
    child: std::process::Child,
    out: String,
    w: usize,
    h: usize,
    frames: u32,
}

impl VideoWriter {
    fn open(cfg: &Cfg, out: &str) -> Result<Self> {
        let (w, h) = (cfg.size as usize, cfg.size as usize);
        let child = Command::new(crate::video::ffmpeg_cmd())
            .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s"])
            .arg(format!("{w}x{h}"))
            .args([
                "-r", "30", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-preset", "slow", "-movflags", "+faststart", "-crf",
            ])
            .arg(cfg.crf.to_string())
            .arg(out)
            .stdin(Stdio::piped())
            .spawn()
            .context("starting ffmpeg for --video-during")?;
        Ok(Self { child, out: out.to_string(), w, h, frames: 0 })
    }

    fn frame(&mut self, eng: &Engine) -> Result<()> {
        let parts = eng.particles();
        let fld = eng.field();
        let alive = parts.iter().filter(|p| p.alive != 0).count();
        let view = View { cx: 0.0, cy: 0.0, zoom: 1.0 };
        let mut img = render(&eng.cfg, &parts, &fld, &view, self.w, self.h);
        if eng.cfg.hud != 0 { hud(&mut img, self.w, self.h, &format!("tick {}  pop {}", eng.tick, alive)); }
        let stdin = self.child.stdin.as_mut().context("ffmpeg stdin closed")?;
        stdin.write_all(&img)?;
        self.frames += 1;
        Ok(())
    }

    fn finish(mut self) -> Result<()> {
        drop(self.child.stdin.take());
        if !self.child.wait()?.success() {
            bail!("ffmpeg failed");
        }
        println!("wrote {} ({} frames)", self.out, self.frames);
        Ok(())
    }
}

/// Velocity autocorrelation over `n` ticks of every particle alive throughout, each particle's mean
/// velocity removed (so steady swimming does not count). A seesaw in an energy basin makes C(k)
/// negative near half its period; damped or noisy motion only decays towards 0.
fn osc_probe(eng: &mut Engine, n: u32) -> String {
    let n = n as usize;
    let mut vel: Vec<Vec<[f32; 2]>> = Vec::with_capacity(n);
    let mut ok: Vec<bool> = Vec::new();
    let mut last_pos: Vec<[f32; 2]> = Vec::new();
    // ALIFE_OSC_DUMP=path.csv: write the paths of the 40 strongest beaters (tick, id, x, y) for plotting
    let dump = std::env::var("ALIFE_OSC_DUMP").ok();
    let mut hist: Vec<Vec<[f32; 2]>> = Vec::new();
    let mut all_out = std::env::var("ALIFE_OSC_DUMP_ALL").ok()
        .and_then(|p| std::fs::File::create(p).ok()).map(std::io::BufWriter::new);
    for _ in 0..n {
        eng.step(1);
        let p = eng.particles();
        if ok.is_empty() { ok = p.iter().map(|q| q.alive != 0).collect(); }
        for (o, q) in ok.iter_mut().zip(&p) { *o &= q.alive != 0; }
        vel.push(p.iter().map(|q| q.vel).collect());
        last_pos = p.iter().map(|q| q.pos).collect();
        hist.push(last_pos.clone());  // paths: for the dump and the cross-body slosh below
        if let Some(f) = all_out.as_mut() {
            // ALIFE_OSC_DUMP_ALL: every particle every tick, f32 x, y (NaN when dead)
            use std::io::Write;
            let mut b = Vec::with_capacity(p.len() * 8);
            for q in &p {
                let (x, y) = if q.alive != 0 { (q.pos[0], q.pos[1]) } else { (f32::NAN, f32::NAN) };
                b.extend_from_slice(&x.to_le_bytes()); b.extend_from_slice(&y.to_le_bytes());
            }
            let _ = f.write_all(&b);
        }
    }
    let idx: Vec<usize> = (0..ok.len()).filter(|&i| ok[i]).collect();
    let slosh_line = slosh(&hist, &idx, eng.cfg.res as usize);
    let kmax = (n / 2).min(160);
    let mut num = vec![0f64; kmax + 1];
    let mut den = vec![0f64; kmax + 1];
    let (mut rockers, mut mean_sp, mut res_sp) = (0usize, 0f64, 0f64);
    let mut flippers = 0usize;
    let mut r = vec![[0f32; 2]; n];
    let mut beaters: Vec<(f64, usize, [f32; 2], f64, usize)> = Vec::new();
    for &i in &idx {
        let (mut mx, mut my) = (0f32, 0f32);
        for t in 0..n { mx += vel[t][i][0]; my += vel[t][i][1]; }
        mx /= n as f32; my /= n as f32;
        mean_sp += ((mx * mx + my * my) as f64).sqrt();
        let mut e = 0f64;
        for t in 0..n { r[t] = [vel[t][i][0] - mx, vel[t][i][1] - my]; e += (r[t][0] * r[t][0] + r[t][1] * r[t][1]) as f64; }
        res_sp += (e / n as f64).sqrt();
        let mut best = 0f64;
        for k in 1..=kmax {
            let mut s = 0f64;
            for t in 0..n - k { s += (r[t][0] * r[t + k][0] + r[t][1] * r[t + k][1]) as f64; }
            num[k] += s;
            den[k] += e * (n - k) as f64 / n as f64;
            if e > 0.0 { best = best.min(s / (e * (n - k) as f64 / n as f64)); }
        }
        if best < -0.3 && (e / n as f64).sqrt() > 0.02 { rockers += 1; }
        // flipper: velocity reverses from one tick to the next (a step-level seesaw: each step overshoots the basin)
        if e > 0.0 {
            let mut s1 = 0f64;
            for t in 0..n - 1 { s1 += (r[t][0] * r[t + 1][0] + r[t][1] * r[t + 1][1]) as f64; }
            if s1 / (e * (n - 1) as f64 / n as f64) < -0.3 && (e / n as f64).sqrt() > 0.02 { flippers += 1; }
        }
        // Per-particle beat: a tail can be a few % of the cells, which the pooled C above averages away. A beater's
        // own C dips (< -0.35), swings back positive by the full period (> +0.15) and dips again at 1.5 periods.
        // Noise or milling rarely does all three.
        if e > 0.0 && kmax >= 50 {
            let ci = |k: usize| -> f64 {
                let mut s = 0f64;
                for t in 0..n - k { s += (r[t][0] * r[t + k][0] + r[t][1] * r[t + k][1]) as f64; }
                s / (e * (n - k) as f64 / n as f64)
            };
            let cc: Vec<f64> = (1..=50).map(ci).collect();
            let sm = |j: usize| (cc[j.saturating_sub(1)] + cc[j] + cc[(j + 1).min(cc.len() - 1)]) / 3.0;
            for j in 2..16 {
                let (a, b) = (sm(j), sm(j + 1));
                if a < -0.35 && a <= sm(j - 1) && a <= b {
                    let h = j + 1;  // half period in ticks
                    let up = (h + h / 2..(2 * h + h / 2).min(49)).map(sm).fold(f64::MIN, f64::max);
                    let dn = (2 * h + h / 2..(3 * h + h / 2).min(49)).map(sm).fold(f64::MAX, f64::min);
                    let sw = (e / n as f64).sqrt() * (2 * h) as f64 / std::f64::consts::TAU;
                    if up > 0.15 && dn < -0.1 && sw > 0.3 {
                        // flat: smaller / larger axis of the residual-velocity spread (0 = a straight
                        // side-to-side swing, 1 = going round in a circle)
                        let (mut sxx, mut syy, mut sxy) = (0f64, 0f64, 0f64);
                        for t in 0..n { sxx += (r[t][0] * r[t][0]) as f64; syy += (r[t][1] * r[t][1]) as f64; sxy += (r[t][0] * r[t][1]) as f64; }
                        let (tr, dt) = (sxx + syy, sxx * syy - sxy * sxy);
                        let disc = (tr * tr / 4.0 - dt).max(0.0).sqrt();
                        let flat = ((tr / 2.0 - disc).max(0.0) / (tr / 2.0 + disc).max(1e-12)).sqrt();
                        beaters.push((sw, 2 * h, last_pos[i], flat, i));
                    }
                    break;
                }
            }
        }
    }
    let m = idx.len().max(1) as f64;
    let c: Vec<f64> = (1..=kmax).map(|k| if den[k] > 0.0 { num[k] / den[k] } else { 0.0 }).collect();
    let (kmin, cmin) = c.iter().enumerate().fold((0, 0f64), |a, (j, &v)| if v < a.1 { (j + 1, v) } else { a });
    let line: Vec<String> = c.iter().enumerate().filter(|(j, _)| j % 4 == 3).map(|(_, v)| format!("{v:+.2}")).collect();
    // beat: the first dip below zero of the (3-tap smoothed) correlation and how far it swings back up within one
    // more half period. Cells milling in a patch dip and stay flat (beat ~0); a rhythm dips and rebounds.
    let s: Vec<f64> = (0..c.len()).map(|j| (c[j.saturating_sub(1)] + c[j] + c[(j + 1).min(c.len() - 1)]) / 3.0).collect();
    let (mut beat, mut bper) = (0f64, 0usize);
    for j in 1..s.len().saturating_sub(1).min(32) {  // periods up to 64 ticks: tail beats, not slow drift
        if s[j] < 0.0 && s[j] <= s[j - 1] && s[j] <= s[j + 1] {
            let up = s[j..(2 * j + 2).min(s.len())].iter().cloned().fold(f64::MIN, f64::max) - s[j];
            beat = up.min(-s[j]);
            bper = 2 * (j + 1);
            break;
        }
    }
    // swing: how far a rocking particle goes each way, in grid squares (rms residual speed x period / 2 pi). Crowd
    // jitter in a jammed body rings too but moves ~0.1 square; a tail beat moves several.
    let amp = res_sp / m * bper as f64 / std::f64::consts::TAU;
    beaters.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    if let Some(path) = &dump {
        let mut s = String::from("t,id,x,y\n");
        for b in beaters.iter().take(40) {
            for (t, h) in hist.iter().enumerate() { s += &format!("{t},{},{},{}\n", b.4, h[b.4][0], h[b.4][1]); }
        }
        let _ = std::fs::write(path, s);
    }
    let nb = beaters.len() as f64;
    let (bsw, bpd) = if nb > 0.0 {
        (beaters.iter().map(|b| b.0).sum::<f64>() / nb, beaters.iter().map(|b| b.1 as f64).sum::<f64>() / nb)
    } else { (0.0, 0.0) };
    let bfl = if nb > 0.0 { beaters.iter().map(|b| b.3).sum::<f64>() / nb } else { 0.0 };
    let lines_n = beaters.iter().filter(|b| b.3 < 0.5).count();
    let at: Vec<String> = beaters.iter().take(8).map(|b| format!("({:.3},{:.3}) sw {:.2} T {} flat {:.2}", b.2[0], b.2[1], b.0, b.1, b.3)).collect();
    format!(
        "{slosh_line}\nflippers {:.2}%  C(1,2,3) {:+.2} {:+.2} {:+.2}\nbeaters {:.2}% n {} line-swingers {} period {bpd:.1} swing {bsw:.2} flat {bfl:.2} | {}\nbeat",
        100.0 * flippers as f64 / m, c[0], c[1], c[2], 100.0 * nb / m, beaters.len(), lines_n, at.join("; ")
    ) + &format!(
        " {beat:.3} period {bper} swing {amp:.2}\nosc-probe"
    ) + &format!(
        " {n} ticks, {} particles: min C {cmin:+.3} at lag {kmin} (period ~{}), rockers {:.1}%  mean |v| {:.3}  residual {:.3}\n  C(4,8,12..) {}",
        idx.len(), 2 * kmin, 100.0 * rockers as f64 / m, mean_sp / m, res_sp / m, line.join(" ")
    )
}
/// Cross-body slosh (Fraser's slow-motion clip: inside a dense rod, particles slide from one side to the other and
/// back while the rod keeps its shape). Bodies = cells chained within ~1 square at the middle tick; for each rod
/// (>= 3:1 and >= 0.5 square wide, so single-file chains that only jitter don't count) every member's position
/// ACROSS the rod's own axis is followed over the window. Reports how many cells are in such rods, how often they
/// cross the axis, how far they swing relative to the rod's width, and whether the sideways motion is smooth
/// (lag-1 correlation of sideways velocity > 0: a slide) or tick-to-tick jitter (< 0).
fn slosh(hist: &[Vec<[f32; 2]>], idx: &[usize], res: usize) -> String {
    let t_n = hist.len();
    if t_n < 32 || idx.is_empty() { return "slosh 0.000 rods 0".into(); }
    let half = res as f32 / 2.0;
    let mid = &hist[t_n / 2];
    let cell = |p: [f32; 2]| -> (usize, usize) {
        let x = (((p[0] + 1.0) * half) as isize).rem_euclid(res as isize) as usize;
        let y = (((p[1] + 1.0) * half) as isize).rem_euclid(res as isize) as usize;
        (x, y)
    };
    let mut occ = vec![false; res * res];
    for &i in idx { let (x, y) = cell(mid[i]); occ[y * res + x] = true; }
    // label 8-connected occupied squares, wrapping at the edges, with a 1-square gap allowed (dilation by 1)
    let mut lab = vec![u32::MAX; res * res];
    let mut nb = 0u32;
    for s in 0..res * res {
        if !occ[s] || lab[s] != u32::MAX { continue; }
        let mut st = vec![s];
        lab[s] = nb;
        while let Some(c) = st.pop() {
            let (cx, cy) = ((c % res) as isize, (c / res) as isize);
            for dy in -2..=2isize { for dx in -2..=2isize {
                let (x, y) = ((cx + dx).rem_euclid(res as isize) as usize, (cy + dy).rem_euclid(res as isize) as usize);
                let k = y * res + x;
                if occ[k] && lab[k] == u32::MAX { lab[k] = nb; st.push(k); }
            }}
        }
        nb += 1;
    }
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); nb as usize];
    for &i in idx { let (x, y) = cell(mid[i]); members[lab[y * res + x] as usize].push(i); }
    let wrap = |d: f32| -> f32 { let w = 2.0; d - w * (d / w).round() };
    let (mut rod_cells, mut n_rods) = (0usize, 0usize);
    let (mut s_cross, mut s_rel, mut s_c1, mut s_w) = (0f64, 0f64, 0f64, 0f64);
    for mem in members.iter().filter(|m| m.len() >= 25) {
        let m = mem.len();
        let anchor = mem[0];
        let mut lat = vec![vec![0f32; m]; t_n];
        let (mut elong, mut width) = (Vec::with_capacity(t_n), Vec::with_capacity(t_n));
        let mut prev: Option<[f32; 2]> = None;
        for t in 0..t_n {
            let a = hist[t][anchor];
            let d: Vec<[f32; 2]> = mem.iter().map(|&i| [wrap(hist[t][i][0] - a[0]) * half, wrap(hist[t][i][1] - a[1]) * half]).collect();
            let (mx, my) = d.iter().fold((0f32, 0f32), |s, p| (s.0 + p[0], s.1 + p[1]));
            let (mx, my) = (mx / m as f32, my / m as f32);
            let (mut sxx, mut syy, mut sxy) = (0f32, 0f32, 0f32);
            for p in &d { let (x, y) = (p[0] - mx, p[1] - my); sxx += x * x; syy += y * y; sxy += x * y; }
            let (sxx, syy, sxy) = (sxx / m as f32, syy / m as f32, sxy / m as f32);
            let tr = sxx + syy; let det = sxx * syy - sxy * sxy;
            let disc = (tr * tr / 4.0 - det).max(0.0).sqrt();
            let (l1, l2) = (tr / 2.0 + disc, (tr / 2.0 - disc).max(1e-6));
            let mut u = if sxy.abs() > 1e-9 { [l1 - syy, sxy] } else if sxx >= syy { [1.0, 0.0] } else { [0.0, 1.0] };
            let ul = (u[0] * u[0] + u[1] * u[1]).sqrt().max(1e-9); u = [u[0] / ul, u[1] / ul];
            if let Some(pv) = prev { if u[0] * pv[0] + u[1] * pv[1] < 0.0 { u = [-u[0], -u[1]]; } }
            prev = Some(u);
            elong.push((l1 / l2).sqrt()); width.push(l2.sqrt());
            for (j, p) in d.iter().enumerate() { lat[t][j] = -(p[0] - mx) * u[1] + (p[1] - my) * u[0]; }
        }
        let med = |v: &mut Vec<f32>| { v.sort_by(|a, b| a.total_cmp(b)); v[v.len() / 2] };
        let (el, wd) = (med(&mut elong), med(&mut width));
        if el < 3.0 || wd < 0.5 { continue; }
        n_rods += 1; rod_cells += m;
        let (mut cross, mut rel, mut c1n, mut c1d) = (0f64, 0f64, 0f64, 0f64);
        for j in 0..m {
            let mean = (0..t_n).map(|t| lat[t][j]).sum::<f32>() / t_n as f32;
            let sd = ((0..t_n).map(|t| (lat[t][j] - mean).powi(2)).sum::<f32>() / t_n as f32).sqrt();
            rel += (sd / wd) as f64;
            cross += (1..t_n).filter(|&t| (lat[t][j] > 0.0) != (lat[t - 1][j] > 0.0)).count() as f64;
            let v: Vec<f32> = (1..t_n).map(|t| lat[t][j] - lat[t - 1][j]).collect();
            let vm = v.iter().sum::<f32>() / v.len() as f32;
            for k in 1..v.len() { c1n += ((v[k] - vm) * (v[k - 1] - vm)) as f64; }
            c1d += v.iter().map(|x| ((x - vm) * (x - vm)) as f64).sum::<f64>();
        }
        s_cross += cross / (t_n as f64 / 64.0); s_rel += rel; s_c1 += if c1d > 0.0 { c1n / c1d * m as f64 } else { 0.0 };
        s_w += wd as f64 * m as f64;
    }
    if rod_cells == 0 { return "slosh 0.000 rods 0".into(); }
    let rc = rod_cells as f64;
    let (cross, rel, c1, w) = (s_cross / rc, s_rel / rc, s_c1 / rc, s_w / rc);
    // full marks: >= 5% of cells in thick rods, crossing >= 4 times per 64 ticks, swinging >= 0.3 rod widths,
    // smoothly (a slide, not jitter)
    let frac = rc / idx.len() as f64;
    let score = (frac / 0.05).min(1.0) * (cross / 4.0).min(1.0) * (rel / 0.3).min(1.0) * (0.25 + 0.75 * c1.clamp(0.0, 1.0));
    format!("slosh {score:.3} rods {n_rods} cells {:.1}% width {w:.2} cross {cross:.1}/64t swing {rel:.2} widths smooth {c1:+.2}", 100.0 * frac)
}

#[cfg(test)]
mod shader_variants {
    use super::*;

    #[test]
    fn bounded_activation_validates_for_each_layout() {
        for (count, segmented, simd) in [(2, false, false), (1, true, false), (1, true, true)] {
            let base = shader_source(count, segmented, simd);
            assert!(!base.contains("bounded_tanh("));
            let guarded = with_bounded_tanh(&base);
            assert!(guarded.matches("bounded_tanh(").count() > 1);
            for src in [base, guarded] {
                let module = naga::front::wgsl::parse_str(&src).unwrap();
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module).unwrap();
            }
        }
    }

    #[test]
    fn known_traps_catch_footguns_without_false_positives() {
        // Healthy pure-field production config should produce zero warnings.
        let clean = Cfg::parse([
            "--fraser", "1", "--strict-energy", "1", "--crowd-share", "2", "--conserve", "1",
            "--push-absorb", "0", "--push-scale", "0", "--field-force", "2.0", "--field-force-val", "1",
            "--diff-max", "0.06", "--waste-mode", "2", "--aim-hard", "1", "--fade-once", "1",
            "--age-rate", "0.006", "--age-death", "0.15", "--mut-rate", "0.04", "--mut-scale", "0.18",
            "--gate-softmax", "1.5", "--xavier-init", "0", "--sun-channels", "24", "--n-src", "0",
            "--sun-base", "0.0185", "--res", "512", "--particles", "180000",
        ].into_iter().map(String::from)).unwrap();
        assert!(clean.known_traps().is_empty(), "unexpected warnings: {:?}", clean.known_traps());

        // High-severity silent shader bugs & dead settings must fire.
        let cases: &[(&[&str], &str)] = &[
            (&["--conserve", "1", "--crowd-share", "1"], "strict-energy"),
            (&["--goldilocks", "1.0", "--push-free", "0"], "0.25x"),
            (&["--aim-hard", "1", "--signals", "4", "--write-all", "0"], "zeroes aim"),
            (&["--diff-multi", "0", "--diff-max", "0.2"], "checkerboard"),
            (&["--diff-multi", "1", "--field-substeps", "2", "--diff-max", "0.16", "--field-force", "2.0"], "dilutes local morphogen"),
            (&["--push-absorb", "1", "--gate-softmax", "1.5", "--field-force", "0"], "force-blind"),
            (&["--n-src", "0", "--sun-base", "0.02", "--sun-channels", "4", "--crowd-share", "2", "--ev-norm", "1"], "confetti"),
            (&["--n-src", "0", "--sun-channels", "24", "--res", "512", "--particles", "240000"], "wall-to-wall"),
            (&["--e-cap", "1", "--move-gain", "0.35", "--max-speed", "3.0"], "outrun their own morphogen"),
            (&["--assay", "decisions", "--age-rate", "0.008"], "artificial immortality"),
            (&["--grad-gain", "0.4", "--field-force", "2.0", "--sun-channels", "24"], "s_x[97]"),
            (&["--replay-bursts", "6"], "replay-during"),
            (&["--biome", "0.5", "--biome-round", "0"], "45-degree"),
            (&["--ladder", "4.0", "--wrap", "1"], "Strip-1"),
            (&["--n-src", "0", "--sun-base", "0"], "heat death"),
            (&["--corpse", "0.5", "--corpse-ch", "30", "--signals", "4"], "signal channel"),
            (&["--mineral-frac", "0.2", "--corpse", "0.5"], "mineral channel"),
            (&["--focus", "0.8", "--focus-ref", "1.0"], "focus-ramp"),
            (&["--e-cap", "1", "--div-min", "0.2", "--div-cost", "1.0", "--corpse", "0.8"], "impossible"),
            (&["--gate-static", "5", "--think-every", "2", "--report-every", "1000"], "odd --report-every"),
            (&["--brain-layers", "3", "--age-rate", "0.01", "--fade-once", "0"], "fade-once"),
            (&["--div-reg", "0.002"], "monoculture"),
            (&["--kin-cohere", "0.5", "--cohere", "1.0", "--steric-blur", "0"], "steric-blur"),
            (&["--signed-sig", "1", "--signals", "4", "--aim-l2", "0"], "aim-l2"),
            (&["--predation", "0.5", "--pain", "1", "--nn-motor-body", "0"], "nn-motor-body"),
            (&["--xavier-init", "1", "--absorb-ctl", "1", "--gate-softmax", "1.0"], "starvation"),
            (&["--absorb-max", "0.4"], "silently clipped to 0.25"),
            (&["--n-src", "8", "--sun-radius", "0.12"], "circular spotlight clouds"),
            (&["--n-src", "12", "--sun-radius", "0.45"], "wall-to-wall sunlight"),
            (&["--n-src", "8", "--sun-speed", "0.005", "--res", "576"], "trailing wakes"),
            (&["--decay-min", "0.012"], "R=25-40 px halos"),
            (&["--diff-multi", "1", "--field-substeps", "0", "--diff-max", "0.8"], "clamps all diffusion to 0.15"),
            (&["--conserve", "2", "--waste-mode", "1"], "silently overridden by --waste-mode"),
            (&["--conserve", "2", "--ev-norm", "0"], "all-positive evc"),
            (&["--fraser", "1", "--conserve", "2", "--decay-min", "0.001"], "nutrient bath"),
            (&["--fraser", "1", "--div-min", "2.0", "--upkeep", "0.006"], "glacial generation"),
            (&["--fraser", "1", "--mut-drake", "120"], "throttles multi-layer brain"),
            (&["--fraser", "1", "--res", "1024", "--particles", "400000"], "sparse Fraser density"),
            (&["--fraser", "1", "--gate-budget", "6.0", "--upkeep", "0.006"], "scales 32 initial random gates"),
            (&["--fraser", "1", "--sun-channels", "4", "--n-src", "16", "--sun-radius", "0.26", "--sun-base", "0"], "circular Gaussian spotlight cages"),
            (&["--fraser", "1", "--n-src", "0", "--sun-base", "0.012", "--sun-channels", "4", "--upkeep", "0.008"], "super-packing starvation ceiling"),
        ];
        for (args, needle) in cases {
            let cfg = Cfg::parse(args.iter().map(|s| s.to_string())).unwrap();
            let traps = cfg.known_traps();
            assert!(
                traps.iter().any(|m| m.contains(needle)),
                "args {:?} missed expected warning containing {:?}; got {:?}",
                args, needle, traps
            );
        }
    }

    #[test]
    fn strict_fraser_enforces_minimal_core() {
        // Bare --fraser 1 --strict-energy 1 --strict-fraser 1 with no extra flags must pass cleanly
        // and must not self-trigger the explicit checkerboard diffusion warning.
        let bare = Cfg::parse([
            "--fraser", "1", "--strict-energy", "1", "--strict-fraser", "1",
        ].into_iter().map(String::from)).unwrap();
        assert!(bare.fraser_violations().is_empty(), "unexpected violations on bare --fraser 1: {:?}", bare.fraser_violations());
        assert!(!bare.known_traps().iter().any(|m| m.contains("checkerboard")), "bare --fraser 1 triggered checkerboard trap: {:?}", bare.known_traps());

        // Full clean Fraser config (zero circular spotlight cages via --n-src 0 --sun-base 0.015,
        // super-packing-safe --upkeep 0.001, dissipative 2nd-Law --conserve 2 --excrete 0.15,
        // --ev-norm 3, Wave 22-23 brain settings, and smooth multi-substep diffusion)
        // must have zero violations AND zero known_traps warnings.
        let ok = Cfg::parse([
            "--fraser", "1", "--strict-energy", "1", "--strict-fraser", "1",
            "--diff-multi", "1", "--field-substeps", "3", "--diff-log", "1", "--diff-max", "0.45",
            "--decay-min", "0.003", "--decay-max", "0.03", "--write-bilinear", "1", "--write-smooth", "1",
            "--fade-once", "0", "--age-rate", "0.0015", "--age-death", "0.12",
            "--init-w", "1.5", "--abs-bias-zero", "1", "--div-free", "1",
            "--div-min", "0.35", "--div-cost", "0.04", "--upkeep", "0.001",
            "--mut-rate", "0.015", "--mut-scale", "0.25", "--mut-drake", "0",
            "--sun-channels", "4", "--n-src", "0", "--sun-base", "0.015",
            "--sense-mut", "0.7", "--aim-gain", "8.0", "--ev-norm", "3",
            "--conserve", "2", "--excrete", "0.15", "--corpse", "0.15", "--corpse-ch", "-2",
            "--wrap", "1", "--push-scale", "20.0", "--floor", "0.002",
            "--input-noise", "0.05",
        ].into_iter().map(String::from)).unwrap();
        assert!(ok.fraser_violations().is_empty(), "unexpected violations: {:?}", ok.fraser_violations());
        assert!(ok.known_traps().is_empty(), "unexpected warnings: {:?}", ok.known_traps());

        // Mass-action absorption (--crowd-share 3: full-field uptake quota, per-cell cap = field value)
        // is admitted to strict-fraser alongside demand-proportional sharing 2 (admitted 2026-12-30).
        let mut ma = ok.clone();
        ma.crowd_share = 3;
        assert!(ma.fraser_violations().is_empty(), "crowd-share 3 must be strict-legal: {:?}", ma.fraser_violations());
        assert!(ma.known_traps().is_empty(), "crowd-share 3 must not warn: {:?}", ma.known_traps());
        let mut bad_cs = ok.clone();
        bad_cs.crowd_share = 4;
        assert!(!bad_cs.fraser_violations().is_empty(), "crowd-share 4 must be rejected");

        // Fick membrane-permeability floor (--passive-abs) is admitted in [0, 0.20]: 0.05..0.10
        // must pass strict-fraser cleanly with no trap warnings (admitted 2026-12-30).
        let mut pa_args: Vec<String> = vec![
            "--fraser", "1", "--strict-energy", "1", "--strict-fraser", "1",
            "--diff-multi", "1", "--field-substeps", "3", "--diff-log", "1", "--diff-max", "0.45",
            "--decay-min", "0.003", "--decay-max", "0.03", "--write-bilinear", "1", "--write-smooth", "1",
            "--fade-once", "0", "--age-rate", "0.0015", "--age-death", "0.12",
            "--init-w", "1.5", "--abs-bias-zero", "1", "--div-free", "1",
            "--div-min", "0.35", "--div-cost", "0.04", "--upkeep", "0.001",
            "--mut-rate", "0.015", "--mut-scale", "0.25", "--mut-drake", "0",
            "--sun-channels", "4", "--n-src", "0", "--sun-base", "0.015",
            "--sense-mut", "0.7", "--aim-gain", "8.0", "--ev-norm", "3",
            "--conserve", "2", "--excrete", "0.15", "--corpse", "0.15", "--corpse-ch", "-2",
            "--wrap", "1", "--push-scale", "20.0", "--floor", "0.002",
            "--input-noise", "0.05", "--passive-abs", "0.10",
        ].into_iter().map(String::from).collect();
        let pa = Cfg::parse(pa_args.drain(..)).unwrap();
        assert!(pa.fraser_violations().is_empty(), "passive-abs 0.10 must be strict-legal: {:?}", pa.fraser_violations());
        assert!(pa.known_traps().is_empty(), "passive-abs 0.10 must not warn: {:?}", pa.known_traps());

        // Extracellular enzyme lability (--signals 1..8 + --catalyst K, bounded) is strict-legal.
        let mut enz_args: Vec<String> = vec![
            "--fraser", "1", "--strict-energy", "1", "--strict-fraser", "1",
            "--diff-multi", "1", "--field-substeps", "3", "--diff-log", "1", "--diff-max", "0.45",
            "--decay-min", "0.003", "--decay-max", "0.03", "--write-bilinear", "1", "--write-smooth", "1",
            "--fade-once", "0", "--age-rate", "0.0015", "--age-death", "0.12",
            "--init-w", "1.5", "--abs-bias-zero", "1", "--div-free", "1",
            "--div-min", "0.35", "--div-cost", "0.04", "--upkeep", "0.001",
            "--mut-rate", "0.015", "--mut-scale", "0.25", "--mut-drake", "0",
            "--sun-channels", "4", "--n-src", "0", "--sun-base", "0.015",
            "--sense-mut", "0.7", "--aim-gain", "8.0", "--ev-norm", "3",
            "--conserve", "2", "--excrete", "0.15", "--corpse", "0.15", "--corpse-ch", "-2",
            "--wrap", "1", "--push-scale", "20.0", "--floor", "0.002",
            "--input-noise", "0.05", "--signals", "1", "--catalyst", "2.0",
            "--catalyst-half", "0.05", "--signal-cost", "0.05",
        ].into_iter().map(String::from).collect();
        let enz = Cfg::parse(enz_args.drain(..)).unwrap();
        assert!(enz.fraser_violations().is_empty(), "enzyme lability must be strict-legal: {:?}", enz.fraser_violations());
        assert!(enz.known_traps().is_empty(), "enzyme lability must not warn: {:?}", enz.known_traps());
        let mut enzp = enz.clone();
        enzp.catalyst_pool = 1.0;
        assert!(enzp.fraser_violations().is_empty(), "pooled enzyme activity must be strict-legal: {:?}", enzp.fraser_violations());
        assert!(enzp.known_traps().is_empty(), "pooled enzyme activity must not warn: {:?}", enzp.known_traps());
        let mut enzbad = enz.clone();
        enzbad.catalyst_pool = 2.0;
        assert!(!enzbad.fraser_violations().is_empty(), "catalyst-pool 2 must be rejected");
        let mut conv = enz.clone();
        conv.convert_rate = 0.1;
        conv.convert_src = 5;
        conv.convert_dst = 4;
        assert!(conv.fraser_violations().is_empty(), "conversion must be strict-legal: {:?}", conv.fraser_violations());
        assert!(conv.known_traps().is_empty(), "conversion must not warn: {:?}", conv.known_traps());
        let mut convbad = conv.clone();
        convbad.convert_src = 4;
        assert!(!convbad.fraser_violations().is_empty(), "conversion src==dst must be rejected");
        let mut sorb = ok.clone();
        sorb.sorb_kon = 0.2;
        sorb.sorb_koff = 0.02;
        assert!(sorb.fraser_violations().is_empty(), "sorption must be strict-legal: {:?}", sorb.fraser_violations());
        assert!(sorb.known_traps().is_empty(), "sorption must not warn: {:?}", sorb.known_traps());
        let mut sorbbad = sorb.clone();
        sorbbad.sorb_kon = 0.6;
        assert!(!sorbbad.fraser_violations().is_empty(), "sorb-kon 0.6 must be rejected");
        let mut nox = ok.clone();
        nox.noxious_push = 0.5;
        assert!(nox.fraser_violations().is_empty(), "noxious push must be strict-legal: {:?}", nox.fraser_violations());
        let mut noxbad = nox.clone();
        noxbad.noxious_push = 3.0;
        assert!(!noxbad.fraser_violations().is_empty(), "noxious push 3 must be rejected");
        // Hill cooperative uptake (pool only), Monod uptake, crowding friction and Cahn-Hilliard bounds.
        let mut hill = ok.clone();
        hill.coop_abs = 2.0;
        hill.coop_half = 1.0;
        assert!(hill.fraser_violations().is_empty(), "Hill-2 cooperative uptake must be fraser-gate legal: {:?}", hill.fraser_violations());
        let mut hillbad = hill.clone();
        hillbad.coop_abs = 5.0;
        assert!(!hillbad.fraser_violations().is_empty(), "coop-abs 5 must be rejected");
        let mut hillpair = ok.clone();
        hillpair.coop_pair = 1.0;
        assert!(!hillpair.fraser_violations().is_empty(), "coop-pair must stay rejected");
        let mut mm = ok.clone();
        mm.mm_abs = 0.1;
        assert!(mm.fraser_violations().is_empty(), "Monod mm-abs must be fraser-gate legal: {:?}", mm.fraser_violations());
        mm.mm_abs = 3.0;
        assert!(!mm.fraser_violations().is_empty(), "mm-abs 3 must be rejected");
        let mut jm = ok.clone();
        jm.jam = 8.0;
        assert!(jm.fraser_violations().is_empty(), "jam must be fraser-gate legal: {:?}", jm.fraser_violations());
        jm.jam = 100.0;
        assert!(!jm.fraser_violations().is_empty(), "jam 100 must be rejected");
        let mut ph = ok.clone();
        ph.phase_sep = 0.01;
        ph.phase_ch = 4;
        assert!(ph.fraser_violations().is_empty(), "phase-sep must be fraser-gate legal: {:?}", ph.fraser_violations());
        ph.phase_ch = 9;
        assert!(!ph.fraser_violations().is_empty(), "phase-ch 9 must be rejected");
        // Gradient-only phoresis re-admitted 2027-01-01 (bounded [0, 8]).
        let mut ff = ok.clone();
        ff.field_force = 2.0;
        assert!(ff.fraser_violations().is_empty(), "field-force 2 must be fraser-gate legal: {:?}", ff.fraser_violations());
        ff.field_force = 9.0;
        assert!(!ff.fraser_violations().is_empty(), "field-force 9 must be rejected");
        // Stoichiometric balance re-admitted (bounded [0, 0.75]); conservation-safe with --balance-pass 1.
        let mut bal = ok.clone();
        bal.balance = 0.5;
        bal.balance_pass = 1.0;
        assert!(bal.fraser_violations().is_empty(), "balance .5 pass 1 must be fraser-gate legal: {:?}", bal.fraser_violations());
        bal.balance = 0.9;
        assert!(!bal.fraser_violations().is_empty(), "balance .9 must be rejected");
        // Mineral resource channel re-admitted (bounded fraction, div, amp, leak, tax).
        let mut minr = ok.clone();
        minr.n_src = 8;
        minr.mineral_frac = 0.25;
        minr.mineral_div = 0.05;
        assert!(minr.fraser_violations().is_empty(), "mineral-frac .25 must be fraser-gate legal: {:?}", minr.fraser_violations());
        minr.mineral_frac = 0.9;
        assert!(!minr.fraser_violations().is_empty(), "mineral-frac .9 must be rejected");
        // Absorption-proportional basin force re-admitted 2026-12-30 (bounded [0, 64]).
        let mut pb = ok.clone();
        pb.push_basin = 8.0;
        assert!(pb.fraser_violations().is_empty(), "push-basin 8 must be fraser-gate legal: {:?}", pb.fraser_violations());
        let mut pbbad = ok.clone();
        pbbad.push_basin = 100.0;
        assert!(!pbbad.fraser_violations().is_empty(), "push-basin 100 must be rejected");
        let mut pbbad2 = ok.clone();
        pbbad2.push_basin = -1.0;
        assert!(!pbbad2.fraser_violations().is_empty(), "negative push-basin must be rejected");
        // --fraser-gate is the canonical name; --strict-fraser remains a legacy alias.
        let fg = Cfg::parse([
            "--fraser", "1", "--strict-energy", "1", "--fraser-gate", "1",
        ].into_iter().map(String::from)).unwrap();
        assert!(fg.strict_fraser && fg.fraser_violations().is_empty());
        // Solar-spectrum world property and coupling-maintenance cost are fraser-gate legal within bounds.
        let mut ss = ok.clone();
        ss.sun_spread = 2;
        assert!(ss.fraser_violations().is_empty(), "sun-spread 2 must be fraser-gate legal: {:?}", ss.fraser_violations());
        let mut ssbad = ok.clone();
        ssbad.sun_spread = 5;
        assert!(!ssbad.fraser_violations().is_empty(), "sun-spread 5 > sun-channels 4 must be rejected");
        let mut cc = ok.clone();
        cc.cost_coupling = 0.0005;
        assert!(cc.fraser_violations().is_empty(), "cost-coupling 0.0005 must be fraser-gate legal: {:?}", cc.fraser_violations());
        let mut ccbad = ok.clone();
        ccbad.cost_coupling = 0.05;
        assert!(!ccbad.fraser_violations().is_empty(), "cost-coupling 0.05 must be rejected");
        // Wake advection of emitted chemistry (--write-trail D) re-admitted bounded [0, 2].
        let mut wt = ok.clone();
        wt.write_trail = 1.0;
        assert!(wt.fraser_violations().is_empty(), "write-trail 1 must be fraser-gate legal: {:?}", wt.fraser_violations());
        let mut wtbad = ok.clone();
        wtbad.write_trail = 5.0;
        assert!(!wtbad.fraser_violations().is_empty(), "write-trail 5 must be rejected");
        // Long-range organic channels: 0..=8, per-pass diff <= 0.15, steps <= 12, decay override <= 0.01.
        let mut lr = ok.clone();
        lr.long_range = 4;
        lr.long_diff = 0.15;
        lr.long_steps = 4;
        lr.long_decay = 0.001;
        assert!(lr.fraser_violations().is_empty(), "long-range config must be fraser-gate legal: {:?}", lr.fraser_violations());
        let mut lrbad = ok.clone();
        lrbad.long_range = 20;
        assert!(!lrbad.fraser_violations().is_empty(), "long-range 20 must be rejected");
        let mut lrbad2 = ok.clone();
        lrbad2.long_diff = 0.2;
        assert!(!lrbad2.fraser_violations().is_empty(), "long-diff 0.2 must be rejected");
        let mut fq = ok.clone(); fq.field_quad = 0.02;
        assert!(fq.fraser_violations().is_empty(), "field-quad 0.02 must be legal");
        let mut fqbad = ok.clone(); fqbad.field_quad = 0.5;
        assert!(!fqbad.fraser_violations().is_empty(), "field-quad 0.5 must be rejected");

        let banned: &[(&[&str], &str)] = &[
            (&["--fraser", "1", "--strict-energy", "1", "--strict-fraser", "1", "--push-lin", "18.0"], "--push-lin"),
            (&["--fraser", "1", "--strict-energy", "1", "--strict-fraser", "1", "--gate-softmax", "1.5"], "--gate-softmax"),
            (&["--fraser", "1", "--strict-energy", "1", "--strict-fraser", "1", "--corpse", "0.25"], "--corpse"),
            (&["--fraser", "1", "--strict-energy", "1", "--strict-fraser", "1", "--poison-leak", "0.14"], "--poison-leak"),
            (&["--fraser", "1", "--strict-energy", "1", "--strict-fraser", "1", "--steric", "0.1"], "--steric"),
            (&["--fraser", "1", "--strict-energy", "1", "--strict-fraser", "1", "--sun-base", "0.08"], "--sun-base"),
            (&["--fraser", "1", "--strict-energy", "1", "--strict-fraser", "1", "--nn-motor", "1.0"], "--nn-motor"),
            (&["--fraser", "1", "--strict-energy", "1", "--strict-fraser", "1", "--goldilocks", "0.5"], "--goldilocks"),
            // Spotlight herding, wall-to-wall light, racing suns, sun-dominated spectrum, and short-range decay traps
            (&["--fraser", "1", "--strict-energy", "1", "--strict-fraser", "1", "--sun-radius", "0.12"], "--sun-radius"),
            (&["--fraser", "1", "--strict-energy", "1", "--strict-fraser", "1", "--n-src", "12", "--sun-radius", "0.45"], "wall-to-wall"),
            (&["--fraser", "1", "--strict-energy", "1", "--strict-fraser", "1", "--sun-speed", "0.005", "--res", "576"], "--sun-speed"),
            (&["--fraser", "1", "--strict-energy", "1", "--strict-fraser", "1", "--sun-channels", "20"], "--sun-channels"),
            (&["--fraser", "1", "--strict-energy", "1", "--strict-fraser", "1", "--decay-min", "0.012"], "--decay-min"),
            // Non-Fraser sensory, chemistry, push, and layer overrides
            (&["--fraser", "1", "--strict-energy", "1", "--strict-fraser", "1", "--sense-self", "1"], "--sense-self"),
            (&["--fraser", "1", "--strict-energy", "1", "--strict-fraser", "1", "--sense-inv", "3"], "--sense-inv"),
            (&["--fraser", "1", "--strict-energy", "1", "--strict-fraser", "1", "--rate-min", "1"], "--rate-min"),
            (&["--fraser", "1", "--strict-energy", "1", "--strict-fraser", "1", "--gate-cost", "0.0004"], "--gate-cost"),
            (&["--fraser", "1", "--strict-energy", "1", "--strict-fraser", "1", "--push-grad", "4"], "--push-grad"),
            (&["--fraser", "1", "--strict-energy", "1", "--strict-fraser", "1", "--res-layers", "1"], "--res-layers"),
            (&["--fraser", "1", "--strict-energy", "1", "--strict-fraser", "1", "--passive-abs", "0.25"], "--passive-abs"),
            (&["--fraser", "1", "--strict-energy", "1", "--strict-fraser", "1", "--signals", "12"], "--signals"),
            (&["--fraser", "1", "--strict-energy", "1", "--strict-fraser", "1", "--signals", "1", "--catalyst", "5"], "--catalyst"),
            (&["--fraser", "1", "--strict-energy", "1", "--strict-fraser", "1", "--signals", "1", "--catalyst", "1", "--signal-cost", "0"], "--signal-cost"),
            (&["--fraser", "1", "--strict-energy", "1", "--strict-fraser", "1", "--conserve", "3"], "--conserve"),
            (&["--fraser", "1", "--strict-energy", "1", "--strict-fraser", "1", "--excrete", "0.2"], "--excrete"),
            (&["--fraser", "1", "--strict-energy", "1", "--strict-fraser", "1", "--conserve", "2", "--excrete", "0.6"], "--excrete"),
            (&["--fraser", "1", "--strict-energy", "1", "--strict-fraser", "1", "--res", "1024", "--particles", "400000"], "cells/px"),
        ];
        for (args, needle) in banned {
            let err = Cfg::parse(args.iter().map(|s| s.to_string())).unwrap_err();
            let msg = err.to_string();
            assert!(
                msg.contains("--strict-fraser 1 rejected") && msg.contains(needle),
                "expected strict-fraser error containing {:?} for {:?}, got: {}",
                needle, args, msg
            );
        }
    }
}
