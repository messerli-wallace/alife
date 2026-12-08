//! Parses every WGSL module with naga and reports precise errors.
//!
//! Catches shader typos in `cargo test` instead of at pipeline creation, where
//! wgpu only says "parsing error".

use alife::sim::wgsl;

fn check(name: &str, body: &str) {
    let src = format!("{}{}", wgsl::prelude(), body);
    let module = naga::front::wgsl::parse_str(&src);
    match module {
        Err(e) => {
            let msg = e.emit_to_string(&src);
            panic!("shader `{name}` failed to parse:\n{msg}");
        }
        Ok(m) => {
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            );
            if let Err(e) = validator.validate(&m) {
                panic!("shader `{name}` failed validation:\n{e:?}");
            }
        }
    }
}

#[test]
fn shaders_parse_and_validate() {
    check("hash", include_str!("../src/shaders/hash.wgsl"));
    check("interaction", include_str!("../src/shaders/interaction.wgsl"));
    check("brain", include_str!("../src/shaders/brain.wgsl"));
    check("integrate", include_str!("../src/shaders/integrate.wgsl"));
    check("life", include_str!("../src/shaders/life.wgsl"));
    check("reproduce", include_str!("../src/shaders/reproduce.wgsl"));
    check("gc", include_str!("../src/shaders/gc.wgsl"));
    check("field_step", include_str!("../src/shaders/field_step.wgsl"));
    check("field_sense", include_str!("../src/shaders/field_sense.wgsl"));
    check("prep", include_str!("../src/shaders/prep.wgsl"));
}

#[test]
fn render_shaders_parse_and_validate() {
    for (name, src) in [
        ("sprite", include_str!("../src/shaders/sprite.wgsl")),
        ("field_vis", include_str!("../src/shaders/field_vis.wgsl")),
    ] {
        let module = naga::front::wgsl::parse_str(src);
        match module {
            Err(e) => panic!("{name} shader failed to parse:\n{}", e.emit_to_string(src)),
            Ok(m) => {
                let mut v = naga::valid::Validator::new(
                    naga::valid::ValidationFlags::all(),
                    naga::valid::Capabilities::all(),
                );
                if let Err(e) = v.validate(&m) {
                    panic!("{name} shader failed validation:\n{e:?}");
                }
            }
        }
    }
}
