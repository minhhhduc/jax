extern crate jax;

struct Invalid;

#[jax::_src::linear_util::property(extra)]
fn free_function(_: &Invalid) {}

impl Invalid {
    #[jax::_src::linear_util::property]
    fn by_value(self) {}

    #[jax::_src::linear_util::property]
    fn mutable(&mut self) {}

    #[jax::_src::linear_util::property]
    fn typed(self: Box<Self>) {}

    #[jax::_src::linear_util::property]
    fn extra(&self, _: usize) {}

    #[jax::_src::linear_util::property]
    unsafe fn unsafe_getter(&self) {}

    #[jax::_src::linear_util::property]
    async fn async_getter(&self) {}

    #[jax::_src::linear_util::property]
    fn generic<T>(&self) {}

    #[jax::_src::linear_util::property]
    fn opaque(&self) -> impl Copy {
        1_u8
    }
}

fn main() {}
