extern crate jax;

#[jax::_src::deprecations::dataclass(slots, init = generated, eq = derive, repr = source_bool)]
#[derive(Clone, Copy)]
struct FixtureState {
    #[dataclass(default = false)]
    accelerated: bool,
}

fn main() {
    let state = FixtureState::new();
    assert!(!state.accelerated);
    assert_eq!(state.source_repr(), "FixtureState(accelerated=False)");
    assert_eq!(FixtureState::with_all(true).accelerated, true);
}
