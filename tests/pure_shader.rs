//! The pure engine's shader must parse and validate. A parse error does not
//! crash the run: wgpu logs it and every dispatch becomes a no-op, which reads
//! exactly like an extinction. This catches that before a run is wasted.

#[test]
fn pure_wgsl_validates() {
    let src = include_str!("../src/pure/pure.wgsl");
    let module = match naga::front::wgsl::parse_str(src) {
        Ok(m) => m,
        Err(e) => panic!("pure.wgsl does not parse:\n{}", e.emit_to_string(src)),
    };
    let mut v = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    if let Err(e) = v.validate(&module) {
        panic!("pure.wgsl does not validate:\n{}", e.emit_to_string(src));
    }
}
