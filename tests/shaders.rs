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
    check("prep", include_str!("../src/shaders/prep.wgsl"));
}

#[test]
fn sprite_parses_and_validates() {
    let src = include_str!("../src/shaders/sprite.wgsl");
    let module = naga::front::wgsl::parse_str(src);
    match module {
        Err(e) => panic!("sprite shader failed to parse:\n{}", e.emit_to_string(src)),
        Ok(m) => {
            let mut v = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            );
            if let Err(e) = v.validate(&m) {
                panic!("sprite shader failed validation:\n{e:?}");
            }
        }
    }
}
