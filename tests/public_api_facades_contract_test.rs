use jax::_src::core::CoreIrError;
use jax::{sharding, stages, tree, tree_util};

#[test]
fn public_sharding_and_stage_facades_match_source_names() {
    assert!(sharding::has_sharding_export("NamedSharding"));
    assert!(sharding::has_sharding_export("use_abstract_mesh"));
    assert!(stages::has_stages_export("CompilerOptions"));
    assert!(stages::has_stages_export("ArgInfo"));

    let _: Option<sharding::UnreducedKind> = None;
    let _: Option<stages::CompilerOptions> = None;
}

#[test]
fn public_tree_facades_expose_real_rust_tree_types() {
    assert!(tree::has_tree_export("flatten_with_path"));
    assert!(tree_util::has_tree_util_export("tree_map"));
    assert!(tree_util::has_tree_util_export("Partial"));

    let _: Option<tree_util::RustTreeDef> = None;
    let _: Option<tree_util::KeyPath> = None;
}

#[test]
fn unsupported_public_names_remain_explicit_native_boundaries() {
    assert!(matches!(
        sharding::native_boundary("use_abstract_mesh"),
        CoreIrError::UnsupportedProvider {
            operation: "use_abstract_mesh"
        }
    ));
    assert!(matches!(
        tree::native_boundary("static"),
        CoreIrError::UnsupportedProvider { operation: "static" }
    ));
}
