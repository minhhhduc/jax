extern crate jax;

struct Invalid;

#[jax::_src::linear_util::property]
fn free_function(_: &Invalid) {}

fn main() {}
