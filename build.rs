//! Собирает свой движок GigaAM на C (native/gigaam) в статическую библиотеку.

fn main() {
    println!("cargo:rerun-if-changed=native/gigaam/gigaam.c");
    println!("cargo:rerun-if-changed=native/gigaam/gigaam.h");
    // Счёт целиком в этом файле, поэтому оптимизация всегда полная, даже в
    // отладочной сборке: без неё распознавание медленнее в десятки раз.
    cc::Build::new()
        .file("native/gigaam/gigaam.c")
        .opt_level(3)
        .flag_if_supported("-ffp-contract=fast")
        .warnings(true)
        .compile("gigaam_native");
}
