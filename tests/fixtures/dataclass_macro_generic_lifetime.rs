extern crate jax;

#[jax::_src::deprecations::dataclass(init = generated, eq = derive)]
struct Referenced<'a, T>
where
    T: 'a,
{
    value: &'a T,
}

fn main() {
    let value = 1_u8;
    let left = Referenced::new(&value);
    let right = Referenced::new(&value);
    assert!(left == right);
}
