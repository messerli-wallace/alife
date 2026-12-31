fn main() {
    // Unique build stamp so every engine log says exactly which binary produced it.
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    println!("cargo:rustc-env=ALIFE_BUILD_ID={secs}");
}
