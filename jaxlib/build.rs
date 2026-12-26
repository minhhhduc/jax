use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn prefixed_path(prefix: &str, path: &Path) -> OsString {
    let mut arg = OsString::from(prefix);
    arg.push(path.as_os_str());
    arg
}

fn copy_dir(source: &std::path::Path, destination: &std::path::Path) {
    fs::create_dir_all(destination).expect("create dependency copy");
    for entry in fs::read_dir(source).expect("read dependency source") {
        let entry = entry.expect("read dependency entry");
        let source_path = entry.path();
        let destination_path = destination.join(entry.file_name());
        if source_path.is_dir() {
            copy_dir(&source_path, &destination_path);
        } else {
            fs::copy(&source_path, &destination_path).expect("copy dependency file");
        }
    }
}

fn find_abseil_source(manifest: &std::path::Path) -> PathBuf {
    if let Some(path) = env::var_os("JAXLIB_ABSEIL_SOURCE") {
        return PathBuf::from(path);
    }
    let vendored = manifest
        .join("native")
        .join("third_party")
        .join("abseil-cpp-20260526.0");
    if vendored.join("absl").is_dir() {
        return vendored;
    }
    let mut current = manifest;
    loop {
        let candidate = current
            .join(".gitnexus")
            .join("native-deps")
            .join("abseil-cpp-20260526.0");
        if candidate.join("absl").is_dir() {
            return candidate;
        }
        current = current
            .parent()
            .expect("Abseil 20260526.0 source not found; set JAXLIB_ABSEIL_SOURCE");
    }
}

fn patch_abseil(copy: &std::path::Path, workspace: &std::path::Path) {
    let btree = copy.join("absl/container/internal/btree.h");
    if btree.exists() {
        let mut btree_text = fs::read_to_string(&btree).expect("read btree header");
        let btree_old = "using iterator = std::conditional_t<\n      is_map_container::value,\n      btree_iterator<normal_node, normal_reference, normal_pointer>,\n      btree_iterator<normal_node, const_reference, const_pointer>>;";
        let btree_new =
            "using iterator =\n      btree_iterator<normal_node, normal_reference, normal_pointer>;";
        if btree_text.contains(btree_old) {
            btree_text = btree_text.replace(btree_old, btree_new);
            fs::write(&btree, btree_text).expect("patch btree header");
        }
    }
    let raw_hash = copy.join("absl/container/internal/raw_hash_set.h");
    if raw_hash.exists() {
        let mut raw_text = fs::read_to_string(&raw_hash).expect("read raw hash header");
        let raw_old = "#ifdef __BMI2__\n#include <bmi2intrin.h>\n#endif  // __BMI2__";
        let raw_new = "#if defined(__i386__) || defined(__x86_64__)\n#include <immintrin.h>\n#endif";
        if raw_text.contains(raw_old) {
            raw_text = raw_text.replace(raw_old, raw_new);
            fs::write(&raw_hash, raw_text).expect("patch raw hash header");
        }
    }
    for patch in [
        workspace
            .join("jax")
            .join("third_party")
            .join("absl")
            .join("btree.patch"),
        workspace
            .join("jax")
            .join("third_party")
            .join("absl")
            .join("raw_hash_set.patch"),
    ] {
        if patch.exists() {
            println!("cargo:rerun-if-changed={}", patch.display());
        }
    }
}
fn main() {
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let source_dir = manifest.join("native").join("config");
    let workspace = manifest.parent().expect("workspace root").to_path_buf();
    let cache_dir = manifest.join("native").join("cache");
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let abseil_source = find_abseil_source(&manifest);
    let abseil_copy = out_dir.join("abseil-cpp");
    if !abseil_copy.join("absl").is_dir() {
        copy_dir(&abseil_source, &abseil_copy);
    }
    patch_abseil(&abseil_copy, &workspace);
    let guard_dir = manifest.join("native").join("guard");
    let sources = [
        source_dir.join("config_core.cc"),
        source_dir.join("config_c_api.cc"),
        cache_dir.join("cache_core.cc"),
        cache_dir.join("weak_cache_core.cc"),
        cache_dir.join("cache_c_api.cc"),
        abseil_copy
            .join("absl")
            .join("hash")
            .join("internal")
            .join("city.cc"),
        abseil_copy
            .join("absl")
            .join("hash")
            .join("internal")
            .join("hash.cc"),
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
    println!("cargo:rerun-if-env-changed=JAXLIB_ABSEIL_SOURCE");
    println!("cargo:rerun-if-env-changed=CXX");
    println!("cargo:rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");
    println!("cargo:rerun-if-env-changed=RUSTFLAGS");
    println!("cargo:rerun-if-env-changed=CXXFLAGS");
    println!(
        "cargo:rustc-check-cfg=cfg(jax_sanitizer, values(\"address\", \"memory\", \"thread\"))"
    );
    let sanitizer_flags = [
        env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default(),
        env::var("RUSTFLAGS").unwrap_or_default(),
        env::var("CXXFLAGS").unwrap_or_default(),
    ]
    .join(" ");
    for name in ["address", "memory", "thread"] {
        let enabled = sanitizer_flags
            .split(|c: char| c.is_ascii_whitespace() || c == '\x1f')
            .any(|arg| {
                arg.strip_prefix("-Zsanitizer=")
                    .or_else(|| arg.strip_prefix("sanitizer="))
                    .or_else(|| arg.strip_prefix("-fsanitize="))
                    .is_some_and(|vals| vals.split(',').any(|v| v == name))
            });
        if enabled {
            println!("cargo:rustc-cfg=jax_sanitizer=\"{name}\"");
        }
    }

    let target_os = env::var("CARGO_CFG_TARGET_OS").expect("CARGO_CFG_TARGET_OS");
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let compiler = env::var_os("CXX").unwrap_or_else(|| {
        OsString::from(if target_os == "windows" && target_env == "msvc" {
            "cl.exe"
        } else if target_os == "windows" {
            "g++"
        } else {
            "c++"
        })
    });
    let is_msvc_compiler = Path::new(&compiler)
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.eq_ignore_ascii_case("cl") || name.eq_ignore_ascii_case("cl.exe"));
    let library_name = match target_os.as_str() {
        "windows" => "config_native.dll",
        "macos" => "libconfig_native.dylib",
        _ => "libconfig_native.so",
    };
    let library = out_dir.join(library_name);

    let mut command = Command::new(&compiler);
    if is_msvc_compiler {
        command
            .current_dir(&out_dir)
            .args(["/nologo", "/std:c++17", "/EHsc", "/LD"])
            .arg(prefixed_path("/I", &source_dir))
            .arg(prefixed_path("/I", &cache_dir))
            .arg(prefixed_path("/I", &abseil_copy))
            .arg(prefixed_path("/I", &guard_dir))
            .args(&sources)
            .arg(prefixed_path("/Fe:", &library));
    } else {
        command
            .arg("-std=c++17")
            .arg("-shared")
            .arg("-I")
            .arg(&source_dir)
            .arg("-I")
            .arg(&cache_dir)
            .arg("-I")
            .arg(&abseil_copy)
            .arg("-I")
            .arg(&guard_dir);
        if target_os != "windows" {
            command.arg("-fPIC");
        } else if target_env != "msvc" {
            command.arg("-static-libgcc").arg("-static-libstdc++");
        }
        command.args(&sources).arg("-o").arg(&library);
    }
    let output = command
        .output()
        .unwrap_or_else(|error| panic!("failed to run C++ compiler {:?}: {error}", compiler));
    if !output.status.success() {
        panic!(
            "native config/cache C++ build failed with {:?} ({}):\n{}{}",
            compiler,
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    let library = fs::canonicalize(&library).unwrap_or(library);
    println!(
        "cargo:rustc-env=JAXLIB_CONFIG_LIBRARY={}",
        library.display()
    );
}
