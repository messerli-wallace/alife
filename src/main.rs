use anyhow::Result;

fn main() -> Result<()> {
    env_logger::Builder::from_env(
        env_logger::Env::default().default_filter_or("wgpu_core=warn,alife=info"),
    )
    .init();

    if std::env::args().nth(1).as_deref() == Some("pure") {
        return alife::pure::run(std::env::args().skip(2));
    }
    if std::env::args().nth(1).as_deref() == Some("neural") {
        return alife::neural::run(std::env::args().skip(2));
    }
    if std::env::args().nth(1).as_deref() == Some("flowlenia") {
        return alife::flowlenia::run(std::env::args().skip(2));
    }
    if std::env::args().nth(1).as_deref() == Some("plenia") {
        return alife::plenia::run(std::env::args().skip(2));
    }
    if std::env::args().nth(1).as_deref() == Some("bonds") {
        return alife::bonds::run(std::env::args().skip(2));
    }
    if std::env::args().nth(1).as_deref() == Some("pfield") {
        return alife::pfield::run(std::env::args().skip(2));
    }
    let args = alife::cli::Args::parse(std::env::args().skip(1))?;
    if args.help {
        println!("{}", alife::cli::HELP);
        return Ok(());
    }

    let cfg = args.config();
    if args.video.is_some() {
        alife::video::run(cfg, &args)
    } else if args.headless {
        alife::headless::run(cfg, &args)
    } else {
        alife::render::run(cfg, &args)
    }
}
