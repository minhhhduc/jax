extern crate jax;

#[jax::_src::core::dataclass(
    frozen,
    slots,
    init = preserve,
    eq = preserve,
    hash = preserve,
    repr = preserve,
)]
struct Generic<'a, T> {
    value: &'a T,
}

fn main() {
    let value = 1_u8;
    let _ = Generic { value: &value };
}
