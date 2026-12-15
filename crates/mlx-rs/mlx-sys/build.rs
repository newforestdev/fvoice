extern crate cmake;

use std::{env, fs, path::PathBuf, process::Command};

fn copy_beside_executable(src: &PathBuf, name: &str) {
    if !src.exists() {
        return;
    }
    // OUT_DIR is like <workspace>/target/release/build/mlx-sys-<hash>/out;
    // walk up to <workspace>/target/release/.
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let mut dir = out_dir.as_path();
    while let Some(parent) = dir.parent() {
        if dir.file_name().map(|f| f == "build").unwrap_or(false) {
            let dest = parent.join(name);
            let src_len = fs::metadata(src).map(|m| m.len()).unwrap_or(0);
            let dst_len = fs::metadata(&dest).map(|m| m.len()).unwrap_or(0);
            if !dest.exists() || src_len != dst_len {
                println!("cargo:warning=Copying {} to {}", name, dest.display());
                let _ = fs::copy(src, &dest);
            }
            return;
        }
        dir = parent;
    }
    println!(
        "cargo:warning=Could not determine target directory for {}",
        name
    );
}

fn copy_metallib_to_target_dir(metallib_src: &PathBuf) {
    if !metallib_src.exists() {
        return;
    }

    // OUT_DIR is like: <workspace>/target/release/build/mlx-sys-<hash>/out
    // We want: <workspace>/target/release/
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let mut dir = out_dir.as_path();

    while let Some(parent) = dir.parent() {
        if dir.file_name().map(|f| f == "build").unwrap_or(false) {
            for folder in [
                parent.to_owned(),
                parent.join("deps"),
                parent.join("examples"),
            ] {
                fs::create_dir_all(&folder).expect("create executable directory");
                fs::copy(metallib_src, folder.join("mlx.metallib")).expect("stage Metal kernels");
            }
            return;
        }
        dir = parent;
    }

    println!("cargo:warning=Could not determine target directory for mlx.metallib placement");
}

// ─── Linking ─────────────────────────────────────────────────────

fn link_prebuilt(prebuilt_dir: &PathBuf) {
    println!("cargo:rustc-link-search=native={}", prebuilt_dir.display());

    // MLX may be supplied either as a static archive or as a dylib. The dylib
    // form is what ships in the official `mlx-metal` wheel, which is the only
    // way to obtain a build of MLX's Metal kernels without the Metal compiler
    // (it lives in full Xcode, not the Command Line Tools).
    if prebuilt_dir.join("libmlx.dylib").exists() {
        println!("cargo:rustc-link-lib=dylib=mlx");
        if prebuilt_dir.join("libjaccl.dylib").exists() {
            println!("cargo:rustc-link-lib=dylib=jaccl");
        }
        // Stage the dylibs beside the executable, as is already done for the
        // metallib, so the build output is self-contained.
        //
        // Their install names are @rpath-relative, so the executable still needs
        // an rpath. Cargo ignores `rustc-link-arg` from a *dependency's* build
        // script, so this crate cannot add it — the top-level build must pass
        //     RUSTFLAGS="-C link-arg=-Wl,-rpath,@loader_path"
        // which resolves against the executable's own directory.
        for lib in ["libmlx.dylib", "libjaccl.dylib"] {
            let src = prebuilt_dir.join(lib);
            if src.exists() {
                copy_beside_executable(&src, lib);
            }
        }
    } else {
        println!("cargo:rustc-link-lib=static=mlx");
    }

    println!("cargo:rustc-link-lib=static=mlxc");

    // gguflib may or may not be a separate archive
    if prebuilt_dir.join("libgguflib.a").exists() {
        println!("cargo:rustc-link-lib=static=gguflib");
    }

    let metallib = prebuilt_dir.join("mlx.metallib");
    copy_metallib_to_target_dir(&metallib);
}

/// Patch the MLX source files to work around macOS Tahoe beta issues
fn patch_metal_version(out_dir: &PathBuf) {
    // Patch device.cpp to force Metal 3.2
    let device_cpp = out_dir.join("build/_deps/mlx-src/mlx/backend/metal/device.cpp");
    if device_cpp.exists() {
        if let Ok(content) = fs::read_to_string(&device_cpp) {
            if !content.contains("// PATCHED: Force Metal 3.2") {
                let old_code = r#"auto get_metal_version() {
  auto get_metal_version_ = []() {
    if (__builtin_available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)) {
      return MTL::LanguageVersion4_0;
    } else if (__builtin_available(macOS 15, iOS 18, tvOS 18, visionOS 2, *)) {
      return MTL::LanguageVersion3_2;
    } else {
      return MTL::LanguageVersion3_1;
    }
  };
  static auto metal_version_ = get_metal_version_();
  return metal_version_;
}"#;

                let new_code = r#"// PATCHED: Force Metal 3.2 to work around Xcode beta Metal 4.0 issues
auto get_metal_version() {
  auto get_metal_version_ = []() {
    // Force Metal 3.2 - Metal 4.0 not supported in current Xcode beta
    if (__builtin_available(macOS 15, iOS 18, tvOS 18, visionOS 2, *)) {
      return MTL::LanguageVersion3_2;
    } else {
      return MTL::LanguageVersion3_1;
    }
  };
  static auto metal_version_ = get_metal_version_();
  return metal_version_;
}"#;

                if content.contains(old_code) {
                    let patched = content.replace(old_code, new_code);
                    if fs::write(&device_cpp, patched).is_ok() {
                        println!("cargo:warning=Patched MLX device.cpp to force Metal 3.2");
                    }
                }
            }
        }
    }

    // Patch device.h to disable NAX (uses __builtin_available for macOS 26.2)
    let device_h = out_dir.join("build/_deps/mlx-src/mlx/backend/metal/device.h");
    if device_h.exists() {
        if let Ok(content) = fs::read_to_string(&device_h) {
            if !content.contains("// PATCHED: Disable NAX") {
                let old_code = r#"inline bool is_nax_available() {
  auto _check_nax = []() {
    bool can_use_nax = false;
    if (__builtin_available(
            macOS 26.2, iOS 26.2, tvOS 26.2, visionOS 26.2, *)) {
      can_use_nax = true;
    }
    can_use_nax &=
        metal::device(mlx::core::Device::gpu).get_architecture_gen() >= 17;
    return can_use_nax;
  };
  static bool is_nax_available_ = _check_nax();
  return is_nax_available_;
}"#;

                let new_code = r#"// PATCHED: Disable NAX - __builtin_available for macOS 26.2 causes link errors
inline bool is_nax_available() {
  // NAX is not available on current Xcode beta
  return false;
}"#;

                if content.contains(old_code) {
                    let patched = content.replace(old_code, new_code);
                    if fs::write(&device_h, patched).is_ok() {
                        println!("cargo:warning=Patched MLX device.h to disable NAX");
                    }
                }
            }
        }
    }
}

fn build_from_source() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let build_dir = out_dir.join("build");

    fs::create_dir_all(&build_dir).ok();

    let src_dir = PathBuf::from("src/mlx-c").canonicalize().unwrap();

    let mut cmake_args = vec![
        format!("-S{}", src_dir.display()),
        format!("-B{}", build_dir.display()),
        "-DCMAKE_INSTALL_PREFIX=.".to_string(),
        "-DMLX_C_BUILD_EXAMPLES=OFF".to_string(),
    ];

    #[cfg(debug_assertions)]
    cmake_args.push("-DCMAKE_BUILD_TYPE=Debug".to_string());

    #[cfg(not(debug_assertions))]
    cmake_args.push("-DCMAKE_BUILD_TYPE=Release".to_string());

    #[cfg(feature = "metal")]
    cmake_args.push("-DMLX_BUILD_METAL=ON".to_string());

    #[cfg(not(feature = "metal"))]
    cmake_args.push("-DMLX_BUILD_METAL=OFF".to_string());

    #[cfg(feature = "accelerate")]
    cmake_args.push("-DMLX_BUILD_ACCELERATE=ON".to_string());

    #[cfg(not(feature = "accelerate"))]
    cmake_args.push("-DMLX_BUILD_ACCELERATE=OFF".to_string());

    cmake_args.push("-DCMAKE_METAL_COMPILER=/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/metal".to_string());

    // Honor MLX_MACOSX_DEPLOYMENT_TARGET if set (e.g. "14.0" for macOS 14
    // targets like the mini4 host), otherwise default to 15.0 for parity
    // with the upstream prebuilt artifacts. MLX upstream supports >= 14.0.
    let deployment_target =
        std::env::var("MLX_MACOSX_DEPLOYMENT_TARGET").unwrap_or_else(|_| "15.0".to_string());
    cmake_args.push(format!("-DCMAKE_OSX_DEPLOYMENT_TARGET={deployment_target}"));

    std::env::set_var("MACOSX_DEPLOYMENT_TARGET", &deployment_target);

    let status = Command::new("cmake")
        .args(&cmake_args)
        .status()
        .expect("Failed to run cmake configure");

    if !status.success() {
        panic!("CMake configure failed");
    }

    // Apply Metal version patch after CMake fetches the sources
    patch_metal_version(&out_dir);

    let status = Command::new("cmake")
        .args([
            "--build",
            &build_dir.to_string_lossy(),
            "--config",
            "Release",
            "-j",
        ])
        .status()
        .expect("Failed to run cmake build");

    if !status.success() {
        panic!("CMake build failed");
    }

    // Link the libraries
    println!("cargo:rustc-link-search=native={}", build_dir.display());
    println!(
        "cargo:rustc-link-search=native={}/_deps/mlx-build",
        build_dir.display()
    );
    println!("cargo:rustc-link-lib=static=mlx");
    println!("cargo:rustc-link-lib=static=mlxc");

    // Link gguflib if present
    let gguflib_dir = build_dir.join("_deps/mlx-build/mlx/io");
    if gguflib_dir.join("libgguflib.a").exists() {
        println!("cargo:rustc-link-search=native={}", gguflib_dir.display());
        println!("cargo:rustc-link-lib=static=gguflib");
    }

    // Copy metallib to target directory for runtime discovery
    let metallib = build_dir.join("_deps/mlx-build/mlx/backend/metal/kernels/mlx.metallib");
    copy_metallib_to_target_dir(&metallib);
}

fn link_system_frameworks() {
    println!("cargo:rustc-link-lib=c++");
    println!("cargo:rustc-link-lib=dylib=objc");
    println!("cargo:rustc-link-lib=framework=Foundation");

    #[cfg(feature = "metal")]
    {
        println!("cargo:rustc-link-lib=framework=Metal");
    }

    #[cfg(feature = "accelerate")]
    {
        println!("cargo:rustc-link-lib=framework=Accelerate");
    }
}

// ─── Main ────────────────────────────────────────────────────────

fn main() {
    println!("cargo:rerun-if-env-changed=MLX_PREBUILT_PATH");
    println!("cargo:rerun-if-env-changed=MLX_MACOSX_DEPLOYMENT_TARGET");

    // Honor MLX_MACOSX_DEPLOYMENT_TARGET if set (e.g. "14.0" for macOS 14
    // targets like the mini4 host), otherwise default to 15.0 for parity
    // with the upstream prebuilt artifacts.
    let deployment_target =
        std::env::var("MLX_MACOSX_DEPLOYMENT_TARGET").unwrap_or_else(|_| "15.0".to_string());
    std::env::set_var("MACOSX_DEPLOYMENT_TARGET", &deployment_target);
    println!("cargo:rustc-link-arg=-mmacosx-version-min={deployment_target}");

    let local = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../.mlx-native");
    if let Some(path) = env::var_os("MLX_PREBUILT_PATH")
        .map(PathBuf::from)
        .or_else(|| local.join("libmlxc.a").is_file().then_some(local))
    {
        println!("cargo:rerun-if-changed={}", path.display());
        link_prebuilt(&path);
    } else {
        build_from_source();
    }

    link_system_frameworks();

    // Generate bindings (works in all modes — headers are local)
    let bindings = bindgen::Builder::default()
        .rust_target("1.73.0".parse().expect("rust-version"))
        .header("src/mlx-c/mlx/c/mlx.h")
        .header("src/mlx-c/mlx/c/linalg.h")
        .header("src/mlx-c/mlx/c/error.h")
        .header("src/mlx-c/mlx/c/transforms_impl.h")
        .clang_arg("-Isrc/mlx-c")
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .generate()
        .expect("Unable to generate bindings");

    let out_path = PathBuf::from(env::var("OUT_DIR").unwrap());
    bindings
        .write_to_file(out_path.join("bindings.rs"))
        .expect("Couldn't write bindings!");
}
