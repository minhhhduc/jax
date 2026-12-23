use jax::_src::environment_info::print_environment_info;

#[test]
fn print_environment_info_returns_formatted_report() {
    let report = print_environment_info(true).expect("return_string=true returns Some");
    assert!(report.contains("jax:"), "{report}");
    assert!(report.contains("platform:"), "{report}");
}
