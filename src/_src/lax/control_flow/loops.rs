//! Port of `jax/_src/lax/control_flow/loops.py`.

/// Host `lax.fori_loop(lower, upper, body_fun, init_val)`.
pub fn fori_loop<T, F>(lower: isize, upper: isize, body_fun: F, mut init_val: T) -> T
where
    F: Fn(isize, T) -> T,
{
    let mut i = lower;
    while i < upper {
        init_val = body_fun(i, init_val);
        i += 1;
    }
    init_val
}

/// Host `lax.while_loop(cond_fun, body_fun, init_val)`.
pub fn while_loop<T, C, B>(cond_fun: C, body_fun: B, mut init_val: T) -> T
where
    C: Fn(&T) -> bool,
    B: Fn(T) -> T,
{
    while cond_fun(&init_val) {
        init_val = body_fun(init_val);
    }
    init_val
}

/// Host `lax.scan(f, init, xs)`.
pub fn scan<C, X, Y, F>(f: F, mut carry: C, xs: impl IntoIterator<Item = X>) -> (C, Vec<Y>)
where
    F: Fn(C, X) -> (C, Y),
{
    let mut ys = Vec::new();
    for x in xs {
        let (next_carry, y) = f(carry, x);
        carry = next_carry;
        ys.push(y);
    }
    (carry, ys)
}
