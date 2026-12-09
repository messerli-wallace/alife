//! Parses every WGSL module with naga and reports precise errors.
//!
//! Catches shader typos in `cargo test` instead of at pipeline creation, where
//! wgpu only says "parsing error". Both genome element types are covered,
//! because the f16 path is only exercised on hardware that supports it.

use alife::sim::shader_source;

fn parse(name: &str, src: &str) {
    match naga::front::wgsl::parse_str(src) {
        Err(e) => panic!("shader `{name}` failed to parse:\n{}", e.emit_to_string(src)),
        Ok(m) => {
            let mut v = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            );
            if let Err(e) = v.validate(&m) {
                panic!("shader `{name}` failed validation:\n{e:?}");
            }
        }
    }
}

#[test]
fn compute_shaders_parse_and_validate() {
    for name in [
        "hash",
        "interaction",
        "integrate",
        "life",
        "gc",
        "field_step",
        "field_sense",
        "phase_sum",
        "prep",
    ] {
        parse(name, &shader_source(name, false, 64));
    }
}

#[test]
fn genome_shaders_validate_for_both_element_types() {
    // The genome pool is either f16 or f32 depending on adapter support, so both
    // variants have to compile.
    for f16 in [false, true] {
        for name in ["brain", "reproduce"] {
            parse(&format!("{name}(f16={f16})"), &shader_source(name, f16, 64));
        }
    }
}

#[test]
fn render_shaders_parse_and_validate() {
    for (name, src) in [
        ("sprite", include_str!("../src/shaders/sprite.wgsl")),
        ("field_vis", include_str!("../src/shaders/field_vis.wgsl")),
    ] {
        parse(name, src);
    }
}

