//! The neural engine's shader must parse and validate (a broken shader makes
//! every dispatch a silent no-op, which reads like an extinction).

#[test]
fn neural_wgsl_validates() {
    let src = include_str!("../src/neural/neural.wgsl");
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
