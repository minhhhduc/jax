use jax::_src::sphinxext::{
    jax_extensions::{doi_role, jax_issue_role, setup as extension_setup},
    jax_list_config_options::{ConfigOption, ConfigOptionDirective, ConfigOptionType, DEPRECATIONS},
    jax_portpicker::PortpickerProvisioner,
    source_include::{get_tagged_block, parse_lines_spec, setup as source_setup, tagged_block},
};

#[test]
fn roles_and_setup_match_source_contracts() {
    let issue = jax_issue_role("raw", "##42").unwrap();
    assert_eq!(issue.title, "#42");
    assert_eq!(issue.refuri, "https://github.com/jax-ml/jax/issues/42");
    assert!(jax_issue_role("raw", "x").is_err());

    let doi = doi_role("Paper <10.1234/example>");
    assert_eq!(doi.title, "Paper");
    assert_eq!(doi.refuri, "https://doi.org/10.1234/example");
    assert_eq!(extension_setup().directives, ["legacy"]);
    assert_eq!(source_setup(), ("0.1", true, true, "tagged-block"));
}

#[test]
fn config_directive_sorts_and_skips_deprecated_options() {
    assert_eq!(DEPRECATIONS, &["jax_serialization_version"]);
    let options = [
        ConfigOption { name: "jax_z".into(), option_type: ConfigOptionType::Named("bool".into()), default_repr: "True".into(), help: None },
        ConfigOption { name: "jax_serialization_version".into(), option_type: ConfigOptionType::Named("int".into()), default_repr: "9".into(), help: None },
        ConfigOption { name: "jax_a_mode".into(), option_type: ConfigOptionType::Enum(vec!["fast".into(), "safe".into()]), default_repr: "fast".into(), help: Some("mode help".into()) },
    ];
    let sections = ConfigOptionDirective.run(&options);
    assert_eq!(sections.iter().map(|section| section.name.as_str()).collect::<Vec<_>>(), ["jax_a_mode", "jax_z"]);
    assert_eq!(sections[0].title, "A Mode");
    assert_eq!(sections[0].fields[0].content, "Enum values: 'fast', 'safe'");
    assert_eq!(sections[0].help.as_deref(), Some("mode help"));
}

#[test]
fn portpicker_allocates_all_five_ports_and_rejects_reuse() {
    let mut next = 10_000;
    let plan = PortpickerProvisioner.pre_launch(|| {
        let port = next;
        next += 1;
        Some(port)
    }).unwrap();
    assert_eq!([plan.shell_port, plan.iopub_port, plan.stdin_port, plan.heartbeat_port, plan.control_port], [10_000, 10_001, 10_002, 10_003, 10_004]);
    assert!(plan.ports_cached);
    assert!(PortpickerProvisioner.pre_launch(|| Some(1)).is_err());
}

#[test]
fn tagged_source_selection_and_highlights_match_source_contracts() {
    let path = std::env::temp_dir().join(format!("rust-jax-sphinxext-{}", std::process::id()));
    std::fs::write(&path, "# tag: block\n    first\n    second\n    third\n# tag: block\n").unwrap();
    assert_eq!(parse_lines_spec("1-3,5").unwrap(), [1, 2, 3, 5]);
    assert_eq!(get_tagged_block(&path, "block", Some("0:2")), "first\nsecond");
    assert_eq!(get_tagged_block(&path, "block", Some("::-1")), "third\nsecond\nfirst");
    assert_eq!(get_tagged_block(&path, "block", Some("[2,0]")), "third\nfirst");
    let block = tagged_block(&path, "block", Some("1"), Some("1-2"));
    assert_eq!(block.code, "second");
    assert_eq!(block.language, "python");
    assert_eq!(block.highlight_lines, [1, 2]);
    std::fs::remove_file(path).unwrap();
}
