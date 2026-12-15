fn main() {
    use std::{env, process::Command};
    println!("cargo:rerun-if-changed=src/AneListener.swift");
    println!("cargo:rerun-if-changed=src/Wave.swift");
    let out = env::var("OUT_DIR").unwrap();
    let lib = format!("{out}/libAneListener.dylib");
    assert!(Command::new("swiftc")
        .args([
            "-O",
            "-emit-library",
            "src/AneListener.swift",
            "src/Wave.swift",
            "-o",
            &lib,
            "-Xlinker",
            "-install_name",
            "-Xlinker",
            "@rpath/libAneListener.dylib"
        ])
        .status()
        .unwrap()
        .success());
    println!("cargo:rustc-link-search=native={out}");
    println!("cargo:rustc-link-lib=dylib=AneListener");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{out}");
}
