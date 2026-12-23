extern crate jax;

type Borrowed<'a> = &'a str;

struct Valid<'owner> {
    value: &'owner str,
}

impl<'owner> Valid<'owner> {
    #[inline]
    #[jax::_src::linear_util::property]
    pub fn value<'call>(&'call self) -> Borrowed<'call>
    where
        'owner: 'call,
    {
        self.value
    }
}

fn main() {
    let owner = Valid { value: "fixture" };
    let descriptor = Valid::__jax_property_value();
    let getter = jax::_src::util::_original_func(descriptor.as_callable()).unwrap();
    assert_eq!(getter(&owner), "fixture");
}
