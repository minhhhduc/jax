#[path = "../build/tools/command.rs"]
#[allow(dead_code)]
mod command;
#[path = "../build/tools/utils.rs"]
#[allow(dead_code)]
mod utils;

use std::fs;

#[test]
fn command_builder_and_dry_run_preserve_source_contract() {
    let mut builder = command::CommandBuilder::new("bazel");
    builder.append("build").append("//jax:all");
    assert_eq!(builder.get_command_as_string(), "bazel build //jax:all");
    assert_eq!(
        builder.get_command_as_list(),
        vec!["bazel".to_owned(), "build".to_owned(), "//jax:all".to_owned()]
    );

    let executor = command::SubprocessExecutor::new(Some(std::collections::BTreeMap::new()));
    let result = executor.run("echo ignored", true, false).unwrap();
    assert_eq!(result.return_code, 0);
    assert!(result.end_time.is_none());
}

#[test]
fn build_utils_preserve_paths_booleans_and_copy_contracts() {
    assert!(utils::is_linux("linux"));
    assert!(utils::is_linux_x86_64("x86_64", "linux"));
    assert!(!utils::is_linux_aarch64("x86_64", "linux"));
    assert_eq!(utils::parse_string_as_bool("TRUE").unwrap(), true);
    assert_eq!(utils::parse_string_as_bool("false").unwrap(), false);
    assert!(utils::parse_string_as_bool("maybe").is_err());
    assert_eq!(
        utils::get_jax_configure_bazel_options(&["--batch".into(), "build".into(), "--cpu=host".into()])
            .unwrap(),
        "build --cpu=host\n"
    );

    let root = std::env::temp_dir().join(format!("rust-jax-build-tools-{}", std::process::id()));
    let src = root.join("src");
    let nested = src.join("nested");
    let dst = root.join("dst");
    let selected = root.join("selected");
    fs::create_dir_all(&nested).unwrap();
    fs::write(src.join("one.txt"), b"one").unwrap();
    fs::write(src.join("two.rs"), b"two").unwrap();
    fs::write(nested.join("three.txt"), b"three").unwrap();
    utils::copy_dir_recursively(&src, &dst).unwrap();
    assert_eq!(fs::read(dst.join("nested/three.txt")).unwrap(), b"three");
    assert_eq!(utils::copy_individual_files(&src, &selected, "*.txt").unwrap(), 1);
    assert_eq!(fs::read(selected.join("one.txt")).unwrap(), b"one");
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn bazel_metadata_preserves_pinned_release_contract() {
    assert!(utils::BAZEL_BASE_URI.ends_with("9.3.1/"));
    assert!(utils::BAZEL_PACKAGES.iter().any(|((os, arch), package)| {
        *os == "Windows" && *arch == "AMD64" && package.file.ends_with(".exe")
    }));
    assert_eq!(utils::download_and_verify_bazel().unwrap(), None);
}
