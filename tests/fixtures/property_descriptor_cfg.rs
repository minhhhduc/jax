extern crate jax;

struct Conditional<'a> {
    value: &'a str,
}

impl<'a> Conditional<'a> {
    #[cfg(any())]
    #[jax::_src::linear_util::property]
    fn disabled(&self) -> &str {
        self.value
    }

    #[cfg_attr(all(), cfg(any()))]
    #[jax::_src::linear_util::property]
    fn nested_disabled(&self) -> &str {
        self.value
    }

    #[jax::_src::linear_util::property]
    #[cfg(any())]
    fn disabled_after(&self) -> &str {
        self.value
    }

    #[jax::_src::linear_util::property]
    #[cfg_attr(all(), cfg(any()))]
    fn nested_disabled_after(&self) -> &str {
        self.value
    }

    #[cfg_attr(all(), inline)]
    #[jax::_src::linear_util::property]
    fn enabled<'b>(&'b self) -> &'b str
    where
        'a: 'b,
    {
        self.value
    }
}

fn main() {
    let value = Conditional { value: "conditional" };
    let descriptor = Conditional::__jax_property_enabled();
    let getter = jax::_src::util::_original_func(descriptor.as_callable()).unwrap();
    assert_eq!(getter(&value), "conditional");
}
