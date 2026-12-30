use naga::valid::{Capabilities, ValidationFlags, Validator};
use sub_seriespack_gpu::{
    DECODE_F32_NATIVE_WGSL, DECODE_F64_EXACT_WGSL, DECODE_F64_TO_F32_WGSL,
    DECODE_TIMESTAMPS_DOD_WGSL, SHADER_MODULES,
};

#[test]
fn all_wgsl_modules_parse_and_validate_with_baseline_capabilities() {
    assert_eq!(SHADER_MODULES.len(), 4);
    for (expected_name, expected_src) in [
        ("decode_f64_exact.wgsl", DECODE_F64_EXACT_WGSL),
        ("decode_f64_to_f32.wgsl", DECODE_F64_TO_F32_WGSL),
        ("decode_f32_native.wgsl", DECODE_F32_NATIVE_WGSL),
        ("decode_timestamps_dod.wgsl", DECODE_TIMESTAMPS_DOD_WGSL),
    ] {
        assert!(
            SHADER_MODULES
                .iter()
                .any(|&(name, src)| name == expected_name && src == expected_src),
            "SHADER_MODULES must include {expected_name}"
        );
    }

    // Strict baseline validation: zero GPU extensions (no SHADER_F64, no subgroups, no int64).
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    for &(name, src) in SHADER_MODULES {
        let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|err| {
            panic!("WGSL parse failed for {name}:\n{}", err.emit_to_string(src))
        });
        let info = validator.validate(&module).unwrap_or_else(|err| {
            panic!(
                "WGSL baseline validation failed for {name}:\n{}",
                err.emit_to_string(src)
            )
        });
        assert_eq!(
            module.entry_points.len(),
            1,
            "{name} must define exactly one compute entry point"
        );
        let ep = &module.entry_points[0];
        assert_eq!(
            ep.stage,
            naga::ShaderStage::Compute,
            "{name}::{} must be a compute shader",
            ep.name
        );
        let _ = info.get_entry_point(0);
    }
}
