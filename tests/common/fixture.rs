use serde_json::Value;
use std::sync::LazyLock;

pub fn load_fixture() -> &'static Value {
    static ROOT: LazyLock<Value> = LazyLock::new(read);
    &ROOT
}

fn read() -> Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/jax_goldens_v1.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|error| {
        panic!(
            "jax golden fixture {} is unavailable ({error}); it is generated from pinned JAX 0.12.1 \
             by tools/generate_jax_goldens.py and must never be produced by Rust",
            path.display()
        )
    });
    serde_json::from_str(&text).unwrap_or_else(|error| {
        panic!(
            "jax golden fixture {} is not valid JSON ({error}); non-finite values must be encoded as \
             the strings \"NaN\", \"Infinity\" and \"-Infinity\"",
            path.display()
        )
    })
}
