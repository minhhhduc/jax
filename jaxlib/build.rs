use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let source_dir = manifest.join("native").join("config");
    let cache_dir = manifest.join("native").join("cache");
    let guard_dir = manifest.join("native").join("guard");
    let sources = [
        source_dir.join("config_core.cc"),
        source_dir.join("config_c_api.cc"),
        cache_dir.join("cache_core.cc"),
        cache_dir.join("cache_c_api.cc"),
        guard_dir.join("guard_core.cc"),
    ];
    for source in &sources {
        println!("cargo:rerun-if-changed={}", source.display());
    }
    for directory in [&source_dir, &cache_dir, &guard_dir] {
        for entry in fs::read_dir(directory).expect("read native source directory") {
            let path = entry.expect("read native directory entry").path();
            if path.extension().and_then(|extension| extension.to_str()) == Some("h") {
                println!("cargo:rerun-if-changed={}", path.display());
            }
        }
    }
    println!("cargo:rerun-if-env-changed=CXX");

    let compiler = env::var_os("CXX").unwrap_or_else(|| {
        OsString::from(
            if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
                "g++"
            } else {
                "c++"
            },
        )
    });
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let target_os = env::var("CARGO_CFG_TARGET_OS").expect("CARGO_CFG_TARGET_OS");
    let library_name = match target_os.as_str() {
        "windows" => "config_native.dll",
        "macos" => "libconfig_native.dylib",
        _ => "libconfig_native.so",
    };
    let library = out_dir.join(library_name);

    let mut command = Command::new(&compiler);
    command
        .arg("-std=c++17")
        .arg("-shared")
        .arg("-I")
        .arg(&source_dir)
        .arg("-I")
        .arg(&cache_dir)
        .arg("-I")
        .arg(&guard_dir);
    if target_os != "windows" {
        command.arg("-fPIC");
    } else {
        command.arg("-static-libgcc").arg("-static-libstdc++");
    }
    command.args(&sources).arg("-o").arg(&library);
    let output = command
        .output()
        .unwrap_or_else(|error| panic!("failed to run C++ compiler {:?}: {error}", compiler));
    if !output.status.success() {
        panic!(
            "native config/cache C++ build failed with {:?} ({}):\n{}",
            compiler,
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
    }

    let library = fs::canonicalize(&library).unwrap_or(library);
    println!(
        "cargo:rustc-env=JAXLIB_CONFIG_LIBRARY={}",
        library.display()
    );
    println!(
        "cargo:warning=using Python-free native config/cache ABI at {}",
        library.display()
    );
}
