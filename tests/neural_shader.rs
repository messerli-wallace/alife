//! The neural engine's shader must parse and validate (a broken shader makes
//! every dispatch a silent no-op, which reads like an extinction).

#[test]
fn neural_wgsl_validates() {
    validate(&alife::neural::neural_shader(1, true));
    for count in [1, 2, 20, 32] {
        validate(&alife::neural::neural_shader(count, false));
    }
}

fn validate(src: &str) {
    let module = match naga::front::wgsl::parse_str(src) {
        Ok(m) => m,
        Err(e) => panic!("neural.wgsl does not parse:\n{}", e.emit_to_string(src)),
    };
    let mut v = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    if let Err(e) = v.validate(&module) {
        panic!("neural.wgsl does not validate:\n{}", e.emit_to_string(src));
    }
}
