#![cfg(target_os = "macos")]

use std::{fs, process::Command};

#[test]
#[ignore = "requires a Metal GPU with immediate data support"]
fn segmented_agents_match_portable_checkpoint() {
    let run_layout = |mode: &str,
                      tile: &str,
                      swap: &str,
                      spatial: &str,
                      ticks: &str,
                      substeps: &str,
                      options: &[&str]| {
        let path =
            std::env::temp_dir().join(format!("alife-agents-{}-{mode}.bin", std::process::id()));
        let output = Command::new(env!("CARGO_BIN_EXE_alife"))
            .env("RUST_LOG", "alife=info")
            .env("ALIFE_SEGMENTED_AGENTS", mode)
            .env("ALIFE_SWAP_FIELDS", swap)
            .env("ALIFE_FIELD_CHANNELS", mode)
            .env("ALIFE_FRASER_MODES", mode)
            .env("ALIFE_SIMD_TOTAL", mode)
            .env("ALIFE_TILE_WEIGHTS", tile)
            .env("ALIFE_RANDOM_INPUTS", "1")
            .env("ALIFE_SPATIAL_ORDER", spatial)
            .env("ALIFE_GBUF_CAP", "5663040")
            .args([
                "neural",
                "--fraser",
                "1",
                "--res",
                "64",
                "--particles",
                "1024",
                "--n-init",
                "1024",
                "--ticks",
                ticks,
                "--field-substeps",
                substeps,
            ])
            .args(options)
            .arg("--save")
            .arg(&path)
            .output()
            .unwrap();
        let log = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success() && !log.contains("ERROR"), "{log}");
        assert_eq!(log.contains("one dispatch per genome buffer"), mode == "1");
        assert_eq!(
            log.contains("spatial order with indirect dispatch"),
            mode == "1" && spatial == "1"
        );
        if log.contains("adapter: Apple M5 Max") {
            assert_eq!(log.contains("regenerate random input weights"), mode == "1");
            if options.is_empty() {
                assert_eq!(
                    log.contains("32-lane channel reduction"),
                    mode == "1" && tile == "1"
                );
            }
            assert_eq!(
                log.contains("tiled deep and output weights"),
                mode == "1" && tile == "1" && !options.contains(&"--plast")
            );
        }
        let state = fs::read(&path).unwrap();
        fs::remove_file(path).unwrap();
        assert_eq!(&state[..8], b"NEUR0008");
        assert_eq!(u32::from_le_bytes(state[20..24].try_into().unwrap()), 255);
        state
    };
    let run = |mode, swap, spatial, ticks, substeps, options: &[&str]| {
        run_layout(mode, mode, swap, spatial, ticks, substeps, options)
    };
    for (ticks, substeps) in [("12", "0"), ("13", "0"), ("5", "1"), ("5", "2")] {
        let reference = run("0", "0", "0", ticks, substeps, &[]);
        for (mode, swap, spatial) in [
            ("1", "0", "0"),
            ("0", "1", "0"),
            ("1", "0", "1"),
            ("1", "1", "1"),
        ] {
            assert!(
                reference == run(mode, swap, spatial, ticks, substeps, &[]),
                "checkpoint differs at tick {ticks}, substeps {substeps}, segmented {mode}, swap {swap}, spatial {spatial}"
            );
        }
    }
    for options in [
        &["--n-init", "96", "--think-every", "3"][..],
        &["--n-init", "96", "--spawn-n", "0"],
        &["--seed", "789", "--spawn-replace", "1"],
        &["--hgt", "0.7"],
        &["--merge", "0.7"],
        &[
            "--nn-motor",
            "0.45",
            "--nn-motor-body",
            "1",
            "--predation",
            "0.3",
        ],
        &["--signals", "4", "--sig-wave", "0.1"],
        &["--season-flip", "1"],
        &["--n-src", "57", "--sun-elong", "2"],
        &["--sun-channels", "3", "--n-src", "11"],
        &["--mineral-frac", "0.25"],
        &["--push-mode", "1"],
        &["--lifespan", "6"],
        &["--sense-ch", "0", "--tempo", "1"],
        &["--noise", "0.01", "--sense-noise", "0.2"],
        &["--brain-cost", "0.0001", "--excrete", "0.2"],
        &["--waste-mode", "1"],
        &["--brain-layers", "2"],
        &["--rec-scale", "0", "--seed", "839"],
        &["--rec-scale", "2", "--units-hi", "31"],
        &["--mlp-start", "1"],
        &["--units-hi", "1"],
        &["--units-hi", "9", "--seed", "37"],
        &["--units-hi", "17", "--hgt", "0.5"],
        &["--units-hi", "8", "--res-layers", "1", "--inherit", "1"],
        &["--crowd-share", "1"],
        &[
            "--predation",
            "0.2",
            "--kin-bite",
            "0.1",
            "--kin-share",
            "0.2",
            "--kin-cohere",
            "0.3",
        ],
        &["--recycle", "1"],
        &["--signals", "4", "--signed-sig", "1", "--aim-l2", "1"],
        &["--colour-mode", "4", "--gate-softmax", "1"],
        &["--ev-norm", "1", "--balance", "0.1", "--conserve", "1"],
        &["--mineral-frac", "0.25", "--mineral-amp", "1"],
        &["--coop-abs", "0.6", "--res-layers", "1", "--inherit", "1"],
    ] {
        assert!(
            run("0", "0", "0", "13", "0", options) == run("1", "1", "1", "13", "0", options),
            "checkpoint differs with {options:?}"
        );
    }

    let division = ["--n-init", "128", "--div-min", "0.75", "--spawn-n", "4"];
    assert!(
        run("0", "0", "0", "160", "0", &division) == run("1", "1", "1", "160", "0", &division),
        "division differs after repeated slot reuse"
    );

    let plastic = ["--sense-ch", "0", "--plast", "1"];
    for mode in ["0", "1"] {
        assert!(
            run_layout(mode, "0", mode, mode, "13", "0", &plastic)
                == run_layout(mode, "1", mode, mode, "13", "0", &plastic),
            "plasticity must keep the original layout for dispatch mode {mode}"
        );
    }

    let checkpoint = std::env::temp_dir().join(format!("alife-resume-{}.bin", std::process::id()));
    fs::write(&checkpoint, run("1", "1", "1", "16", "0", &[])).unwrap();
    let options = ["--load", checkpoint.to_str().unwrap()];
    let reference = run("0", "0", "0", "12", "0", &options);
    let resumed = run("1", "1", "1", "12", "0", &options);
    fs::remove_file(checkpoint).unwrap();
    assert!(reference == resumed, "checkpoint differs after resume");
}
