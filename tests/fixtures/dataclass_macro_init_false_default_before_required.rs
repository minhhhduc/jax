extern crate jax;

#[jax::_src::deprecations::dataclass(init = generated, eq = derive)]
struct InitFalseDefaultBeforeRequired {
    #[dataclass(init = false, default = false)]
    hidden: bool,
    required: bool,
}

fn main() {
    let value = InitFalseDefaultBeforeRequired::new(true);
    assert!(!value.hidden);
    assert!(value.required);
}
