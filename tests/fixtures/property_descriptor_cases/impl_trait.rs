extern crate jax;

struct Invalid;

impl Invalid {
    #[jax::_src::linear_util::property]
    fn getter(&self) -> impl Copy {
        1_u8
    }
}

fn main() {}
