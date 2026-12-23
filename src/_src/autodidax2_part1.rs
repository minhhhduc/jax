//! Frontend contracts from `jax/docs/autodidax2_part1.py`.
//!
//! This keeps the tutorial's context-sensitive interpreter, forward-mode JVP,
//! and untyped staging IR. Backend compilation is intentionally out of scope.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::fmt;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Op {
    Add,
    Mul,
}

impl Op {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Mul => "mul",
        }
    }
}

impl fmt::Display for Op {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "Op.{}", self.name())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ErrorKind {
    TypeError,
    ValueError,
    UnknownOp,
    ArityError,
    MissingVariable,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Autodidax2Error {
    pub kind: ErrorKind,
    pub message: String,
}

impl Autodidax2Error {
    fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self { kind, message: message.into() }
    }
}

impl fmt::Display for Autodidax2Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for Autodidax2Error {}

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Float(f64),
    Tagged(TaggedDualNumber),
    Var(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct TaggedDualNumber {
    pub interpreter_id: usize,
    pub primal: Box<Value>,
    pub tangent: Box<Value>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DualNumber {
    pub primal: f64,
    pub tangent: f64,
}

pub trait Interpreter {
    fn id(&self) -> usize;
    fn interpret_op(&self, op: Op, args: &[Value]) -> Result<Value, Autodidax2Error>;
}

pub type InterpreterRef = Rc<dyn Interpreter>;

#[derive(Debug, Default)]
pub struct EvalInterpreter;

impl EvalInterpreter {
    pub const fn new() -> Self {
        Self
    }
}

impl Interpreter for EvalInterpreter {
    fn id(&self) -> usize {
        0
    }

    fn interpret_op(&self, op: Op, args: &[Value]) -> Result<Value, Autodidax2Error> {
        let [Value::Float(x), Value::Float(y)] = args else {
            return Err(Autodidax2Error::new(
                ErrorKind::TypeError,
                "evaluating interpreter expects two float arguments",
            ));
        };
        match op {
            Op::Add => Ok(Value::Float(x + y)),
            Op::Mul => Ok(Value::Float(x * y)),
        }
    }
}

thread_local! {
    static CURRENT_INTERPRETER: RefCell<InterpreterRef> = RefCell::new(Rc::new(EvalInterpreter));
}

pub fn current_interpreter() -> InterpreterRef {
    CURRENT_INTERPRETER.with(|current| Rc::clone(&current.borrow()))
}

pub struct InterpreterGuard {
    previous: Option<InterpreterRef>,
}

impl Drop for InterpreterGuard {
    fn drop(&mut self) {
        if let Some(previous) = self.previous.take() {
            CURRENT_INTERPRETER.with(|current| {
                current.replace(previous);
            });
        }
    }
}

/// Temporarily install an interpreter; dropping the guard restores the prior one.
pub fn set_interpreter(interpreter: InterpreterRef) -> InterpreterGuard {
    let previous = CURRENT_INTERPRETER.with(|current| current.replace(interpreter));
    InterpreterGuard { previous: Some(previous) }
}

pub fn add(x: Value, y: Value) -> Result<Value, Autodidax2Error> {
    current_interpreter().interpret_op(Op::Add, &[x, y])
}

pub fn mul(x: Value, y: Value) -> Result<Value, Autodidax2Error> {
    current_interpreter().interpret_op(Op::Mul, &[x, y])
}

pub fn add_dual(x: DualNumber, y: DualNumber) -> DualNumber {
    DualNumber { primal: x.primal + y.primal, tangent: x.tangent + y.tangent }
}

pub fn mul_dual(x: DualNumber, y: DualNumber) -> DualNumber {
    DualNumber {
        primal: x.primal * y.primal,
        tangent: x.primal * y.tangent + x.tangent * y.primal,
    }
}

pub fn foo_dual(x: DualNumber) -> DualNumber {
    mul_dual(x, add_dual(x, DualNumber { primal: 3.0, tangent: 0.0 }))
}

/// The tutorial's user function, expressed against dispatching primitives.
pub fn foo(x: Value) -> Result<Value, Autodidax2Error> {
    let shifted = add(x.clone(), Value::Float(3.0))?;
    mul(x, shifted)
}

static NEXT_INTERPRETER_ID: AtomicUsize = AtomicUsize::new(1);

pub struct JVPInterpreter {
    id: usize,
    prev_interpreter: InterpreterRef,
}

impl JVPInterpreter {
    pub fn new(prev_interpreter: InterpreterRef) -> Rc<Self> {
        Rc::new(Self {
            id: NEXT_INTERPRETER_ID.fetch_add(1, Ordering::Relaxed),
            prev_interpreter,
        })
    }

    pub fn lift(&self, value: Value) -> TaggedDualNumber {
        match value {
            Value::Tagged(dual) if dual.interpreter_id == self.id => dual,
            value => TaggedDualNumber {
                interpreter_id: self.id,
                primal: Box::new(value),
                tangent: Box::new(Value::Float(0.0)),
            },
        }
    }

    fn dual_result(&self, primal: Value, tangent: Value) -> Value {
        Value::Tagged(TaggedDualNumber {
            interpreter_id: self.id,
            primal: Box::new(primal),
            tangent: Box::new(tangent),
        })
    }
}

impl Interpreter for JVPInterpreter {
    fn id(&self) -> usize {
        self.id
    }

    fn interpret_op(&self, op: Op, args: &[Value]) -> Result<Value, Autodidax2Error> {
        let [x, y] = args else {
            return Err(Autodidax2Error::new(
                ErrorKind::ArityError,
                "JVP primitive expects two arguments",
            ));
        };
        let x = self.lift(x.clone());
        let y = self.lift(y.clone());
        let _guard = set_interpreter(Rc::clone(&self.prev_interpreter));
        match op {
            Op::Add => Ok(self.dual_result(
                add((*x.primal).clone(), (*y.primal).clone())?,
                add((*x.tangent).clone(), (*y.tangent).clone())?,
            )),
            Op::Mul => Ok(self.dual_result(
                mul((*x.primal).clone(), (*y.primal).clone())?,
                add(
                    mul((*x.primal).clone(), (*y.tangent).clone())?,
                    mul((*x.tangent).clone(), (*y.primal).clone())?,
                )?,
            )),
        }
    }
}

pub fn jvp<F>(f: F, primal: Value, tangent: Value) -> Result<(Value, Value), Autodidax2Error>
where
    F: Fn(Value) -> Result<Value, Autodidax2Error>,
{
    let jvp_interpreter = JVPInterpreter::new(current_interpreter());
    let dual_in = jvp_interpreter.lift(primal);
    let dual_in = Value::Tagged(TaggedDualNumber {
        interpreter_id: jvp_interpreter.id,
        primal: dual_in.primal,
        tangent: Box::new(tangent),
    });
    let interpreter: InterpreterRef = jvp_interpreter.clone();
    let _guard = set_interpreter(interpreter);
    let result = f(dual_in)?;
    let dual_out = jvp_interpreter.lift(result);
    Ok(((*dual_out.primal).clone(), (*dual_out.tangent).clone()))
}

pub fn derivative<F>(f: F, x: Value) -> Result<Value, Autodidax2Error>
where
    F: Fn(Value) -> Result<Value, Autodidax2Error>,
{
    Ok(jvp(f, x, Value::Float(1.0))?.1)
}

pub fn nth_order_derivative<F>(n: usize, f: F, x: Value) -> Result<Value, Autodidax2Error>
where
    F: Fn(Value) -> Result<Value, Autodidax2Error> + Copy,
{
    if n == 0 {
        f(x)
    } else {
        derivative(|value| nth_order_derivative(n - 1, f, value), x)
    }
}

pub type Var = String;

#[derive(Clone, Debug, PartialEq)]
pub enum Atom {
    Var(Var),
    Float(f64),
}

impl fmt::Display for Atom {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Var(var) => formatter.write_str(var),
            Self::Float(value) => write!(formatter, "{value}"),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Equation {
    pub var: Var,
    pub op: Op,
    pub args: Vec<Atom>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Jaxpr {
    pub parameters: Vec<Var>,
    pub equations: Vec<Equation>,
    pub return_val: Atom,
}

impl fmt::Display for Jaxpr {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(formatter, "{} ->", self.parameters.join(", "))?;
        for equation in &self.equations {
            let args = equation.args.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ");
            writeln!(formatter, "  {} = {}({args})", equation.var, equation.op)?;
        }
        write!(formatter, "{}", self.return_val)
    }
}

pub struct StagingInterpreter {
    id: usize,
    equations: RefCell<Vec<Equation>>,
    name_counter: Cell<usize>,
}

impl StagingInterpreter {
    pub fn new() -> Rc<Self> {
        Rc::new(Self {
            id: NEXT_INTERPRETER_ID.fetch_add(1, Ordering::Relaxed),
            equations: RefCell::new(Vec::new()),
            name_counter: Cell::new(0),
        })
    }

    pub fn fresh_var(&self) -> Var {
        let next = self.name_counter.get() + 1;
        self.name_counter.set(next);
        format!("v_{next}")
    }
}

impl Interpreter for StagingInterpreter {
    fn id(&self) -> usize {
        self.id
    }

    fn interpret_op(&self, op: Op, args: &[Value]) -> Result<Value, Autodidax2Error> {
        let atoms = args
            .iter()
            .map(|value| match value {
                Value::Var(var) => Ok(Atom::Var(var.clone())),
                Value::Float(value) => Ok(Atom::Float(*value)),
                Value::Tagged(_) => Err(Autodidax2Error::new(
                    ErrorKind::TypeError,
                    "staging accepts variables and float literals",
                )),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let binder = self.fresh_var();
        self.equations.borrow_mut().push(Equation {
            var: binder.clone(),
            op,
            args: atoms,
        });
        Ok(Value::Var(binder))
    }
}

fn atom(value: Value) -> Result<Atom, Autodidax2Error> {
    match value {
        Value::Var(var) => Ok(Atom::Var(var)),
        Value::Float(value) => Ok(Atom::Float(value)),
        Value::Tagged(_) => Err(Autodidax2Error::new(
            ErrorKind::TypeError,
            "staged return value must be a variable or float literal",
        )),
    }
}

pub fn build_jaxpr<F>(f: F, num_args: usize) -> Result<Jaxpr, Autodidax2Error>
where
    F: Fn(&[Value]) -> Result<Value, Autodidax2Error>,
{
    let interpreter = StagingInterpreter::new();
    let parameters = (0..num_args)
        .map(|_| interpreter.fresh_var())
        .collect::<Vec<_>>();
    let inputs = parameters.iter().cloned().map(Value::Var).collect::<Vec<_>>();
    let interpreter_ref: InterpreterRef = interpreter.clone();
    let result = {
        let _guard = set_interpreter(interpreter_ref);
        f(&inputs)?
    };
    let equations = interpreter.equations.borrow().clone();
    Ok(Jaxpr {
        parameters,
        equations,
        return_val: atom(result)?,
    })
}

fn eval_atom(atom: &Atom, env: &HashMap<String, Value>) -> Result<Value, Autodidax2Error> {
    match atom {
        Atom::Float(value) => Ok(Value::Float(*value)),
        Atom::Var(var) => env.get(var).cloned().ok_or_else(|| {
            Autodidax2Error::new(ErrorKind::MissingVariable, format!("unknown variable: {var}"))
        }),
    }
}

pub fn eval_jaxpr(jaxpr: &Jaxpr, args: &[Value]) -> Result<Value, Autodidax2Error> {
    if args.len() != jaxpr.parameters.len() {
        return Err(Autodidax2Error::new(
            ErrorKind::ArityError,
            format!("expected {} arguments, got {}", jaxpr.parameters.len(), args.len()),
        ));
    }
    let mut env = jaxpr.parameters.iter().cloned().zip(args.iter().cloned()).collect::<HashMap<_, _>>();
    for equation in &jaxpr.equations {
        let args = equation
            .args
            .iter()
            .map(|arg| eval_atom(arg, &env))
            .collect::<Result<Vec<_>, _>>()?;
        env.insert(equation.var.clone(), current_interpreter().interpret_op(equation.op, &args)?);
    }
    eval_atom(&jaxpr.return_val, &env)
}
