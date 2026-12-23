extern crate jax;

struct Invalid;

impl Invalid {
    #[jax::_src::linear_util::property]
    async fn getter(&self) {}
}

fn main() {}
