//! Guards the one thing the size assert cannot: PARAM_FIELDS order.
//!
//! The WGSL `Params` struct is generated from PARAM_FIELDS, so if the list and
//! the Rust struct disagree about order, every shader silently reads the wrong
//! values. That happened: `toxin_threshold` sat before `signal_rate` in the
//! struct but after `lifespan` in the list, so `p.lifespan` read the bits of
//! `attack_cost` (~1.03e9 ticks) and ageing never ran. Total size still matched,
//! so the compile-time assert passed.
//!
//! These checks pin a few sentinel fields on both sides of the old break.

use alife::config::{SimParams, PARAM_FIELDS};

fn wgsl_offset(name: &str) -> usize {
    let mut off = 0usize;
    for (n, t) in PARAM_FIELDS {
        if *n == name {
            return off;
        }
        off += match *t {
            "f32" | "u32" => 4,
            _ => 16,
        };
    }
    panic!("{name} is not in PARAM_FIELDS");
}

#[test]
fn param_list_order_matches_struct() {
    macro_rules! check {
        ($($f:ident),* $(,)?) => {
            $(
                assert_eq!(
                    wgsl_offset(stringify!($f)),
                    std::mem::offset_of!(SimParams, $f),
                    concat!("PARAM_FIELDS order disagrees with SimParams at ", stringify!($f)),
                );
            )*
        };
    }
    check!(
        dt,
        force_scale,
        sun_rate,
        repro_energy,
        toxin_rate,
        toxin_damage,
        toxin_threshold,
        signal_rate,
        signal_cost,
        half_sat,
        predate_rate,
        predate_efficiency,
        attack_cost,
        lifespan,
        signal_attract,
        bud_density,
        crawl_ramp,
        diffusion_extra,
        source_amp,
        source_speed,
        ch_mobility,
        ch_lambda,
        phase_deposit,
        phase_seed,
        membrane_gain,
        ring_phi,
        clade_decay,
    );
}
