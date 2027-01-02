#!/usr/bin/env python3
"""Regenerate the pinned-JAX golden fixture for the elementwise ufunc pilot (issue #1025).

Offline generator and the single narrow R-07 exception in this repository: run

    python3 tools/generate_jax_goldens.py

from the repository root with JAX and jaxlib 0.12.1. No Rust build, test, CI,
benchmark or runtime step invokes it, and no other Python produces or checks
Rust expectations.

The manifest ``tests/fixtures/jax_goldens_manifest_v1.json`` is validated and
every case is recorded before ``tests/fixtures/jax_goldens_v1.json`` is
replaced. Each entry records what pinned JAX produces: values, every top-level
``jax.make_jaxpr`` primitive in equation order, the reverse-mode gradient
``jax.grad(lambda x: jnp.sum(op(x, *rest)))(inputs[0])`` for regular cases, and
for validation failures the verbatim exception class and message. Nothing is
hand-written and nothing is post-processed to fit current Rust behaviour;
tolerances are never encoded here.
"""

from __future__ import annotations

import json
import math
import os
import sys
import zlib
from pathlib import Path

# CPU only, and before `import jax`: the fixture must not depend on an accelerator.
os.environ["JAX_PLATFORMS"] = "cpu"

import jax
import jax.numpy as jnp
import jaxlib.version
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "tests" / "fixtures" / "jax_goldens_manifest_v1.json"
OUTPUT = ROOT / "tests" / "fixtures" / "jax_goldens_v1.json"
JAX_VERSION = jax.__version__
JAXLIB_VERSION = jaxlib.version.__version__

SCHEMA_VERSION = 1
SEED = 1025
PINNED_JAX_VERSION = "0.12.1"
PINNED_JAXLIB_VERSION = "0.12.1"
# The v1 schema records float32 elementwise cases only; anything else would
# silently depend on x64 defaults.
ALLOWED_DTYPES = ("float32",)
MANIFEST_KEYS = {"schema_version", "jax_version", "jaxlib_version", "seed", "output", "cases", "atol"}
CASE_KEYS = {"id", "op", "kind", "expect", "gradient", "options", "inputs"}
INPUT_KEYS = {"shape", "dtype", "sampler"}
# kind -> expected outcome; regular cases are the only ones with a gradient.
KIND_EXPECT = {"regular": "value", "edge": "value", "error": "error"}
ERROR_CHECKING_FLAGS = (
    "jax_error_checking_behavior_nan",
    "jax_error_checking_behavior_divide",
    "jax_error_checking_behavior_oob",
)
# The 14 pilot ops of issue #1025. Their input arrays come from the manifest
# only, so no expected data is duplicated here.
REQUIRED_OPS = (
    "add", "subtract", "multiply", "true_divide", "maximum", "minimum",
    "negative", "abs", "square", "positive", "sin", "log", "sqrt", "floor",
)


class GenerationError(RuntimeError):
    """The manifest, the environment or a case violates the fixture contract."""


def fail(message: str) -> None:
    raise GenerationError(message)


def _fields(
    obj: object, allowed: set[str], where: str, required: set[str] | tuple[str, ...] = ()
) -> dict:
    """Reject a non-object, unknown keys and missing keys from `required`."""
    if not isinstance(obj, dict):
        fail(f"{where} must be a JSON object, got {type(obj).__name__}")
    unknown = sorted(set(obj) - allowed)
    if unknown:
        fail(f"{where} has unknown keys {unknown}; allowed {sorted(allowed)}")
    missing = sorted(set(required) - set(obj))
    if missing:
        fail(f"{where} is missing {missing}")
    return obj


def _json_number(value: float) -> float | str:
    """Emit a JSON number, or the schema's string form for non-finite values."""
    number = float(value)
    if math.isnan(number):
        return "NaN"
    if math.isinf(number):
        return "Infinity" if number > 0 else "-Infinity"
    return number


def _array_record(array: object, where: str) -> dict:
    data = np.asarray(array)
    if data.dtype.name not in ALLOWED_DTYPES:
        fail(f"{where}: recorded dtype {data.dtype.name} is not in {ALLOWED_DTYPES}")
    values = [_json_number(value) for value in data.reshape(-1).tolist()]
    return {"shape": list(data.shape), "dtype": data.dtype.name, "values": values}


def _check_environment(manifest: dict) -> None:
    if JAX_VERSION != manifest["jax_version"]:
        fail(f"gold JAX must be {manifest['jax_version']}, found {JAX_VERSION}")
    if JAXLIB_VERSION != manifest["jaxlib_version"]:
        fail(f"gold jaxlib must be {manifest['jaxlib_version']}, found {JAXLIB_VERSION}")
    if jax.config.jax_enable_x64:
        fail("jax_enable_x64 must stay off; the v1 schema records float32 only")
    if jax.config.jax_numpy_rank_promotion != "allow":
        fail(
            "jax_numpy_rank_promotion must stay 'allow' so broadcast failures are "
            "recorded as broadcast errors"
        )
    for flag in ERROR_CHECKING_FLAGS:
        if getattr(jax.config, flag) != "ignore":
            fail(f"{flag} must stay 'ignore'; unset that environment override")
    backend = jax.default_backend()
    if backend != "cpu":
        fail(f"only the CPU backend is allowed, found {backend!r}")
    platforms = sorted({device.platform for device in jax.devices()})
    if platforms != ["cpu"]:
        fail(f"only CPU devices are allowed, found {platforms}")


def _rng(name, seed=SEED):
    # Match JaxTestCase's per-method RandomState with the manifest seed as namespace.
    return np.random.RandomState(zlib.adler32(f"{seed}:{name}".encode()))


def _sample(rng, shape, dtype, sampler):
    # lax_numpy_operators_test.py uses jtu.rand_fullrange and rand_int(high=8).
    if sampler == "fullrange":
        size = np.dtype(dtype).itemsize * int(np.prod(shape))
        return rng.randint(0, np.iinfo(np.uint8).max, size, dtype=np.uint8).view(dtype).reshape(shape)
    if sampler == "shift":
        return rng.randint(0, 8, size=shape, dtype=np.dtype(dtype))
    if sampler in ("bits", "choices"):
        return rng.randint(0, 2, size=shape, dtype=np.uint8 if sampler == "bits" else np.int32)
    # Floating-point branches of JAX test_util.rand_default, rand_positive
    # and rand_nonzero. Force the named edge on small arrays deterministically.
    if sampler == "zeros":
        return np.zeros(shape, dtype)
    if sampler == "identity":
        return np.broadcast_to(np.eye(shape[-1], dtype=dtype), shape)
    if sampler == "positive":
        return np.asarray(2 * rng.rand(*shape), dtype=dtype) + 1
    x = np.asarray(3 * rng.randn(*shape), dtype=dtype)
    if sampler == "exponents":
        return rng.randint(-3, 4, size=shape, dtype=np.int32)
    if sampler == "unit":
        x.flat[0] = 0
        return np.tanh(x / 3)
    if sampler == "acosh":
        x.flat[0] = 0
        return np.abs(x) + 1
    if sampler == "halfway":
        return np.floor(x) + 0.5
    if sampler == "phase":
        return np.copysign(rng.uniform(2, np.pi, shape), (-1.) ** np.arange(x.size)).astype(dtype)
    if sampler == "default":
        return x
    if sampler == "nonzero":
        return np.where(x == 0, np.ones_like(x), x)
    if sampler in ("mixed_sign", "signed_zero"):
        x.flat[0] = -abs(x.flat[0])
        x.flat[1] = abs(x.flat[1])
        if sampler == "signed_zero":
            x.flat[-1] = 0
    elif sampler == "specials":
        x.flat[1:] = np.nan, np.inf, -np.inf
    elif sampler == "tied_max":
        x.sort()
        x.flat[1:] = x[-1], x[-1], x[1]
    elif sampler == "nan_middle":
        x.flat[x.size // 2] = np.nan
    elif sampler in ("nan", "nan_last"):
        x.flat[0 if sampler == "nan" else -1] = np.nan
    elif sampler == "nan_inf":
        x.flat[0], x.flat[1] = np.nan, -np.inf
    elif sampler == "infinities":
        x.flat[0], x.flat[1] = np.inf, -np.inf
    elif sampler in ("pos_inf", "neg_inf", "neg_inf_last"):
        x.flat[-1] = np.inf if sampler == "pos_inf" else -np.inf
    else:
        fail(f"unknown sampler {sampler}")
    return x


def _materialize_input(case_id, index, spec, rng):
    where = f"{case_id}.inputs[{index}]"
    _fields(spec, INPUT_KEYS, where, INPUT_KEYS)
    if spec["dtype"] not in ALLOWED_DTYPES:
        fail(f"{where}: unsupported dtype")
    shape = spec["shape"]
    if not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape):
        fail(f"{where}: invalid shape")
    return jnp.asarray(_sample(rng, shape, spec["dtype"], spec["sampler"]))


def _primitives(op, arrays: list) -> list[str]:
    """Every top-level `jax.make_jaxpr` primitive name, in equation order."""
    # Pinned 0.12.1 returns a Jaxpr (not a ClosedJaxpr).
    jaxpr = jax.make_jaxpr(op)(*arrays)
    if not isinstance(getattr(jaxpr, "eqns", None), list):
        fail(f"jax.make_jaxpr returned {type(jaxpr).__name__} without an eqns list")
    names: list[str] = []
    for equation in jaxpr.eqns:
        nested = sorted({"call_jaxpr", "jaxpr"} & set(equation.params))
        if nested:
            fail(
                f"jaxpr equation {equation.primitive.name} carries a nested {nested}; "
                "the v1 record covers top-level primitives only"
            )
        name = equation.primitive.name
        if not isinstance(name, str) or not name:
            fail(f"primitive name {name!r} is not a non-empty string")
        # Positional record: repeated primitives stay repeated.
        names.append(name)
    return names


def _gradient_record(case_id: str, op, arrays: list) -> dict:
    """`jax.grad(lambda x: jnp.sum(op(x, *rest)))(inputs[0])`."""
    first, rest = arrays[0], tuple(arrays[1:])

    def loss(x):
        return jnp.sum(op(x, *rest))

    record = _array_record(jax.grad(loss)(first), f"{case_id}.gradient")
    if record["shape"] != list(first.shape):
        fail(f"{case_id}.gradient shape {record['shape']} does not match inputs[0] {list(first.shape)}")
    return record


def _capture_error(case_id: str, op, arrays: list) -> dict:
    """Record the real validation failure class and message, verbatim."""
    try:
        result = op(*arrays)
    except (TypeError, ValueError, IndexError, NotImplementedError) as error:
        recorded = {"class": type(error).__name__, "message": str(error)}
    except Exception as error:  # noqa: BLE001 - any other class breaks the contract
        fail(f"{case_id}: expected a source validation error, got {type(error).__name__}: {error}")
    else:
        fail(f"{case_id}: expected an error, but the op returned {np.asarray(result).shape}")
    try:
        jax.make_jaxpr(op)(*arrays)
    except (TypeError, ValueError, IndexError, NotImplementedError):
        pass
    else:
        fail(f"{case_id}: expected jax.make_jaxpr to reject the same inputs")
    if not recorded["message"].strip():
        fail(f"{case_id}: recorded an empty error message")
    return recorded


def _run_case(case: dict, rng: np.random.RandomState) -> dict:
    case_id, op_name = case["id"], case["op"]
    op = getattr(jnp, op_name, None)
    if not callable(op):
        fail(f"{case_id}: jax.numpy has no callable {op_name!r}")
    # Every pilot op is positional-only in the pinned source, so options stay empty.
    _fields(case["options"], set(), f"{case_id}.options")
    specs = case["inputs"]
    if not isinstance(specs, list) or not specs:
        fail(f"{case_id}.inputs must be a non-empty list")
    arrays = [_materialize_input(case_id, index, spec, rng) for index, spec in enumerate(specs)]
    entry = {
        "id": case_id,
        "op": op_name,
        "inputs": [
            _array_record(array, f"{case_id}.inputs[{index}]")
            for index, array in enumerate(arrays)
        ],
        "options": dict(case["options"]),
    }
    if case["expect"] == "error":
        entry["output"] = None
        entry["error"] = _capture_error(case_id, op, arrays)
        entry["primitives"] = []
        entry["gradient"] = None
        return entry
    record = _array_record(op(*arrays), f"{case_id}.output")
    expected = list(np.broadcast_shapes(*[tuple(array.shape) for array in arrays]))
    if record["shape"] != expected:
        fail(f"{case_id}: output shape {record['shape']} differs from broadcast shape {expected}")
    entry["output"] = record
    entry["error"] = None
    entry["primitives"] = _primitives(op, arrays)
    entry["gradient"] = _gradient_record(case_id, op, arrays) if case["gradient"] else None
    return entry


def _load_manifest() -> dict:
    if not MANIFEST.is_file():
        fail(f"missing manifest {MANIFEST}")
    try:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        fail(f"{MANIFEST.name} is not valid JSON: {error}")
    _fields(manifest, MANIFEST_KEYS, "manifest", MANIFEST_KEYS)
    if manifest["schema_version"] != SCHEMA_VERSION:
        fail(f"manifest schema_version must be {SCHEMA_VERSION}, found {manifest['schema_version']!r}")
    if manifest["seed"] != SEED:
        fail(f"manifest seed must be {SEED}, found {manifest['seed']!r}")
    for key, pinned in (
        ("jax_version", PINNED_JAX_VERSION),
        ("jaxlib_version", PINNED_JAXLIB_VERSION),
    ):
        if manifest[key] != pinned:
            fail(f"manifest {key} must be {pinned!r}, found {manifest[key]!r}")
    if (ROOT / manifest["output"]).resolve() != OUTPUT.resolve():
        fail(f"manifest output must be {OUTPUT.relative_to(ROOT).as_posix()!r}")
    cases = manifest["cases"]
    if not isinstance(cases, list) or not cases:
        fail("manifest cases must be a non-empty list")
    seen: set[str] = set()
    for index, case in enumerate(cases):
        where = f"cases[{index}]"
        _fields(case, CASE_KEYS, where, CASE_KEYS)
        case_id = case["id"]
        if not isinstance(case_id, str) or not case_id:
            fail(f"{where}.id must be a non-empty string")
        if case_id in seen:
            fail(f"duplicate case id {case_id!r}")
        seen.add(case_id)
        if not isinstance(case["op"], str) or not case["op"]:
            fail(f"{where}.op must be a non-empty string")
        kind = case["kind"]
        if kind not in KIND_EXPECT:
            fail(f"{where}.kind {kind!r} is not one of {sorted(KIND_EXPECT)}")
        if case["expect"] != KIND_EXPECT[kind]:
            fail(f"{where}: kind {kind!r} requires expect {KIND_EXPECT[kind]!r}")
        if not isinstance(case["gradient"], bool):
            fail(f"{where}.gradient must be a boolean")
        if case["gradient"] != (kind == "regular"):
            fail(f"{where}: regular cases record a gradient, edge and error cases never do")
    return manifest


def _check_required_ops(cases: list[dict]) -> None:
    """Every pilot op of issue #1025 must have a recorded value case."""
    covered = {case["op"] for case in cases if case["error"] is None}
    missing = sorted(set(REQUIRED_OPS) - covered)
    if missing:
        fail(f"no recorded value case for required pilot ops {missing}")


def _operators():
    from jax._src.literals import TypedFloat, TypedInt

    rng = _rng("core_ops")
    n, m = rng.randint(3, 9, 2).tolist()
    with jax.enable_x64(True):
        def sample(*shape):
            return jnp.asarray(_sample(rng, shape, "float32", "nonzero"))

        x, y = sample(n), sample(n)
        matrix, bad = sample(m, n), sample(m+1, n+1)
        d = jnp.asarray(rng.randn(m), dtype=jnp.float64)
        k = jnp.asarray(rng.randint(-64, 64, size=m), dtype=jnp.int64)
        p, q, r, s = rng.choice(np.arange(1, 17), 4, replace=False).tolist()
        u, v = rng.choice(np.arange(1, 17), 2, replace=False).tolist()
        i, j = rng.choice(np.arange(1, 17), 2, replace=False).tolist()
        inputs = dict(x=x, y=y, d=d, k=k, matrix=matrix, bad=bad, other=sample(m, n))
        outputs = dict(product=(x+y)*x, neg_sum=-(x+y), difference=y-x, quotient=y/x,
                       product_diff=(x+y)*(y-x), scaled=q*(x+p), sub_left=r-x, div_left=s/x,
                       double=(d+u)*v, integer=-(i*(k-j)), sub_div=(y-x)/x, neg=-x, sin=jnp.sin(x))
        record = dict(inputs={a: _record_array(b) for a, b in inputs.items()},
                      output={a: _record_array(b) for a, b in outputs.items()},
                      f32=[p,q,r,s], f64=[u,v], i64=[i,j], atol=1e-6,
                      error=_capture_error("core_ops", jnp.add, [matrix, bad]))
    p, q, r, s = (TypedFloat(a, x.dtype) for a in record["f32"])
    for mode in ("x32", "x64"):
        with jax.enable_x64(mode == "x64"):
            record[mode] = {
                "add_mul": _primitives(lambda a, b: (a+b)*a, [x, y]),
                "broadcast": _primitives(lambda a, b: a+b, [matrix, x]),
                "five_ops": _primitives(lambda a, b: -(((a+b)-a)*(b/a)), [x, y]),
                "f32": _primitives(lambda a: (q*(a+p)-r)/s, [x]),
                "f64": _primitives(lambda a: TypedFloat(v, d.dtype)/(TypedFloat(u, d.dtype)+a), [d]),
                "i64": _primitives(lambda a: TypedInt(i, k.dtype)*(a+TypedInt(j, k.dtype)), [k]),
                "tracer": _primitives(lambda a: q*(a+p), [x]),
            }
    return record


def _comparison_outputs(x, y):
    left, right = x > y, x < y
    return dict(equal=x == y, not_equal=x != y, less=right, less_equal=x <= y,
                greater=left, greater_equal=x >= y, logical_not=jnp.logical_not(left),
                logical_or=jnp.logical_or(left, right), logical_and=jnp.logical_and(left, right))


def _layout_outputs(x, narrow, vector, scalar, a, b, *, target, infer, invalid, expand, axis):
    try:
        jnp.reshape(x, invalid)
    except (TypeError, ValueError) as exc:
        error = {"class": type(exc).__name__, "message": str(exc)}
    else:
        fail("invalid reshape unexpectedly succeeded")
    return dict(reshape=jnp.reshape(x, target), inferred=jnp.reshape(x, infer),
                invalid=error, transpose=x.T, squeeze=jnp.squeeze(narrow),
                expand=jnp.expand_dims(vector, expand), broadcast=jnp.broadcast_to(scalar, x.shape),
                concatenate=jnp.concatenate([x, x], axis), stack=jnp.stack([a, b], axis))


def _reduction_outputs(x, *, columns, rows):
    mask = x > jnp.mean(x)
    return dict(total=x.sum(), columns=x.sum(columns), rows=x.sum(rows, keepdims=True),
                prod=x.prod(), mean=x.mean(), max=x.max(), min=x.min(),
                any=mask.any(), all=mask.all())


def _record_array(x):
    values = x.ravel().tolist()
    if np.issubdtype(x.dtype, np.complexfloating):
        values = [[_json_number(z.real), _json_number(z.imag)] for z in values]
    if jnp.issubdtype(x.dtype, jnp.floating):
        values = [_json_number(v) for v in values]
    return {"shape": list(x.shape), "dtype": x.dtype.name, "values": values}


def _call(inputs, call):
    op, *names = call
    opts = dict(names.pop()) if names and isinstance(names[-1], dict) else {}
    invalid = opts.pop("error", False)
    args = [inputs[n] for n in names]
    if op == "interp":
        for side in ("left", "right"):
            opts[side] = float(inputs[opts[side]])
    if op == "histogram":
        opts["range"] = (float(args[0].min()), float(args[0].max()))
    kwargs = dict(opts)
    if op == "astype":
        args.append(kwargs.pop("dtype"))
    if op == "put":
        args.insert(1, jnp.asarray(kwargs.pop("indices")))
    if op == "average" and len(args) > 1:
        kwargs["weights"] = args.pop()
    if op == "broadcast_shapes":
        args = [tuple(s) for s in kwargs.pop("shapes")]
    if op == "arange":
        opts = {key: _json_number(value) for key, value in opts.items()}
        kwargs["dtype"] = jnp.float32
    if op == "where":
        args = [jnp.greater(*args[:2]), *args[2:]]
    if op == "clip" and "side" in opts:
        kwargs = {opts["side"]: args.pop()}
    if op == "delete":
        kwargs["obj"] = jnp.asarray(opts["obj"])
    if op == "insert":
        kwargs["values"] = args.pop()
    if op == "choose":
        args = [args[0], args[1:]]
    if op == "take":
        x, = args
        n = x.shape[opts["axis"]] if "axis" in opts else x.size
        indices = {"ends": [n-1, 0], "negative": [-1], "last": [n-1],
                   "reverse_stride": list(range(n-1, -1, -2)), "outside": [n+2]}
        opts["indices"] = indices[opts["indices"]]
        kwargs["indices"] = jnp.asarray(opts["indices"])
    if op == "pad":
        kwargs["constant_values"] = args.pop()
    if op == "gradient":
        args.append(kwargs.pop("spacing"))
    if op in ("hstack", "vstack", "column_stack", "dstack", "ravel_multi_index", "concatenate"):
        args = [args]
    entry = dict(op=op, args=names, options=opts)
    try:
        if "indices" in op or op in ("flatnonzero", "count_nonzero"):
            with jax.enable_x64(True):
                result = getattr(jnp, op)(*args, **kwargs)
                entry["outputs_x64"] = [_record_array(x) for x in jax.tree.leaves(result)]
        use_x64 = op not in ("argmax", "argmin", "digitize", "float_power", "flatnonzero", "true_divide",
                             "count_nonzero", "bincount", "ravel_multi_index", "nanargmax", "nanargmin")
        with jax.enable_x64(use_x64 and "indices" not in op):
            if op == "packbits":
                packed = jnp.packbits(*args, **kwargs)
                result = packed, jnp.unpackbits(packed, **kwargs)
            elif op == "ravel_multi_index":
                flat = jnp.ravel_multi_index(*args, **kwargs)
                result = flat, *jnp.unravel_index(flat, kwargs["dims"])
            elif op.startswith("linalg."):
                result = getattr(jnp.linalg, op.removeprefix("linalg."))(*args, **kwargs)
            else:
                result = getattr(jnp, op)(*args, **kwargs)
    except (TypeError, ValueError, IndexError, OverflowError, ZeroDivisionError, NotImplementedError) as exc:
        if not invalid:
            raise
        return dict(entry, error={"class": type(exc).__name__, "message": str(exc)})
    if invalid:
        fail(f"invalid {op} case unexpectedly succeeded")
    # tests/linalg_test.py testQr and testSVD, expressed as absolute limits.
    if op in ("linalg.qr", "linalg.svd"):
        a, = args
        eps = float(np.finfo(a.dtype).eps)
        if op == "linalg.qr":
            scale = max(a.shape) * eps
            entry["limits"] = dict(residual=60*scale, orthogonality=10*scale)
        else:
            entry["limits"] = dict(residual=200*eps*float(jnp.linalg.norm(a)), unitary=300*eps)

    def record(x):
        out = _record_array(x)
        # New comparisons for formerly shape-only factors. Scale by float32
        # epsilon as in tests/linalg_test.py testQr and testSVD.
        if op in ("linalg.qr", "linalg.svd", "linalg.eigh", "linalg.eigvalsh", "linalg.cholesky"):
            out["rtol"] = float(args[0].shape[-1] * np.finfo(args[0].dtype).eps)
        return out
    if op in ("shape", "size", "ndim", "broadcast_shapes", "isscalar"):
        return dict(entry, metadata=result)
    if isinstance(result, (tuple, list)):
        return dict(entry, outputs=[record(x) for x in result])
    return dict(entry, output=record(result))


def _generated_groups(seed):
    def calls(names, *args):
        return [[op, *args] for op in names.split()]

    # lax_numpy_test.py: vary compatible dimensions while retaining edge cases.
    rng = _rng("numpy_shapes", seed)
    n, m = rng.randint(2, 5, 2).tolist()
    k = n + 1
    square = [n, n]
    def group(shapes, *ops, **options):
        return dict(dtype="float32", shapes=shapes, calls=ops, **options)

    yield "triangles", group(dict(matrix=[k,k], vector=[k], left=[m]),
        *[[op, "matrix", dict(k=d)] for op, step in (("triu", 1), ("tril", -1)) for d in (0, step)],
        *[["diag", x, dict(k=d)] for x in ("vector", "matrix") for d in (0, 1, -1)],
        *[["diag", "matrix", dict(k=d)] for d in (k-1, k)],
        ["trace", "matrix"], ["outer", "left", "vector"], atol=1e-6)
    yield "predicates", group(dict(x=[4]), *calls("isnan isinf isfinite", "x"), sampler="specials")
    yield "ranks", group(dict(scalar=[], vector=[k], matrix=square, a=[m], b=[m]),
        *[[f"atleast_{rank}d", key] for i, key in enumerate(("scalar", "vector", "matrix"))
          for rank in range(i+1, 4)],
        *calls("hstack vstack", "a", "b"), ["hstack", "matrix", "matrix"], ["vstack", dict(error=True)])
    yield "extrema", group(dict(ties=[4], matrix=[n,k], nan=[k], empty=[0]),
        *calls("argmax argmin", "ties"), ["argmax", "matrix", dict(axis=0)],
        *calls("argmax argmin", "matrix", dict(axis=1)), *calls("argmax argmin", "nan", dict(axis=0)),
        ["argmax", "empty", dict(axis=0, error=True)], ["argmax", "ties", dict(axis=k, error=True)],
        ["argmin", "empty", dict(error=True)], ["argmin", "matrix", dict(axis=-3, error=True)],
        ["argmin", "matrix", dict(axis=-1)], samplers=dict(ties="tied_max", nan="nan_middle"))
    yield "products", group(dict(matrix=square, other=square, vector=[n], batched=[1,n,n], identity=[1,n,n]),
        ["matmul", "matrix", "other"], ["dot", "matrix", "vector"], ["dot", "vector", "matrix"],
        ["dot", "vector", "vector"], ["matmul", "batched", "identity"], samplers=dict(identity="identity"), atol=1e-6)
    width = [[n-1, 0]]
    yield "padding", group(dict(vector=[m], cell=[1,1], fill=[], zero=[]),
        ["pad", "vector", "fill", dict(pad_width=width)], ["pad", "cell", "zero", dict(pad_width=[[1,1]]*2)],
        ["pad", "cell", "fill", dict(pad_width=width)], ["eye", dict(N=k, dtype="float32")],
        ["pad", "vector", "zero", dict(pad_width=width*2, error=True)], samplers=dict(zero="zeros"), atol=1e-6)
    yield "scans", group(dict(vector=[k], matrix=[n,m]),
        *calls("cumsum cumprod", "vector", dict(axis=0)),
        *[["cumsum", "matrix", dict(axis=i)] for i in range(2)], ["cumsum", "matrix"],
        ["cumsum", "vector", dict(axis=0, dtype="float64")],
        ["cumsum", "vector", dict(axis=2, error=True)], atol=1e-6)
    yield "replication", group(dict(vector=[n], matrix=[n,m]),
        ["repeat", "vector", dict(repeats=m, axis=0)], ["repeat", "matrix", dict(repeats=m, axis=1)],
        ["repeat", "matrix", dict(repeats=m)], ["tile", "vector", dict(reps=[n])],
        ["tile", "vector", dict(reps=[m,n])], ["tile", "matrix", dict(reps=[m,1])],
        ["repeat", "vector", dict(repeats=0, axis=0)], atol=1e-6)
    yield "moves", group(dict(vector=[k], matrix=[n,m], cube=[n,1,m]),
        *[["take", "vector", dict(axis=0, indices=i)] for i in ("ends", "negative", "outside")],
        ["ravel", "matrix"], ["take", "matrix", dict(axis=1, indices="last")],
        ["take", "matrix", dict(indices="reverse_stride")], ["swapaxes", "matrix", dict(axis1=0, axis2=1)],
        ["moveaxis", "cube", dict(source=0, destination=2)])
    if seed == SEED:
        length = 2*n-1
        yield "comparisons", dict(dtype="float32", shapes=dict(left=[length], right=[length]), sampler="ordered_pairs")
        yield "layout", dict(dtype="float32", shapes=dict(matrix=[n,m], narrow=[1,k,1], vector=[k],
                             scalar=[], left=[m], right=[m]), target=[n*m], infer=[-1], invalid=[-1,-1], expand=1, axis=0)
        yield "reductions", dict(dtype="float32", shapes=dict(x=[n,m]), columns=0, rows=1, atol=1e-6)
        yield "transpose", dict(dtype="float64", shapes=dict(x=[n,m]))
        yield "broadcast_to", dict(dtype="float64", shapes=dict(x=[m]), shape=[n,m])
        yield "expm", dict(dtype="float64", shapes=dict(x=square), sampler="zeros", atol=1e-12)
        yield "trace", dict(dtype="float64", shapes=dict(x=square), atol=1e-12)
        yield "norm", dict(dtype="float64", shapes=dict(x=[m]), atol=1e-12)
        yield "outer", dict(dtype="float64", shapes=dict(left=[m], right=[n]))
        yield "svd", dict(dtype="float32", shapes=dict(x=square), full_matrices=False, compute_uv=True, atol=1e-5)

    rng = _rng("creation", seed)
    n, m = rng.randint(3, 8, 2).tolist()
    start, stop = sorted(rng.uniform(-1, 1, 2).tolist())
    step = float(rng.uniform(0.25, 1))
    end = start + step * (n + 0.5)
    def arange(a, b, delta, error=False):
        return ["arange", dict(start=float(np.float32(a)), stop=float(np.float32(b)),
                               step=float(np.float32(delta)), error=error)]

    yield "creation", dict(dtype="float32", shapes=dict(x=[n]), atol=1e-6, calls=[
        ["zeros", dict(shape=[n, m], dtype="float32")], ["ones", dict(shape=[n], dtype="float32")],
        ["full", dict(shape=[m], fill_value=float(np.float32(stop)), dtype="float32")],
        ["array", "x"], arange(start, end, step), arange(end, start, -step),
        arange(0., 1., 1/n), arange(start, end, 0., True)])
    yield "double_linear", dict(dtype="float64", shapes={}, calls=[
        ["linspace", dict(start=start, stop=stop, num=3, endpoint=True, dtype="float64")]])
    yield "double_log", dict(dtype="float64", shapes={}, atol=1e-3, calls=[
        ["logspace", dict(start=start, stop=float(rng.uniform(10, 11)), num=2, base=10.,
                          endpoint=True, dtype="float64")]])
    yield "invalid_ranges", dict(dtype="float32", shapes={}, calls=[
        arange(np.inf, end, step, True), arange(start, -np.inf, -step, True),
        arange(start, end, np.nan, True)])
    yield "spaces", dict(dtype="float32", shapes={}, atol=1e-6, calls=[
        *[["linspace", dict(start=start, stop=stop, num=count, endpoint=endpoint, dtype=dtype)]
          for count, endpoint, dtype in ((n, True, "float32"), (m, False, "float32"),
                                         (1, True, "float32"), (0, True, "float32"), (2, True, "float64"))],
        ["logspace", dict(start=start, stop=stop, num=n, base=10., endpoint=True, dtype="float32")]])

    rng = _rng("templates", seed)
    n = 2 * int(rng.randint(1, 3))
    lo, hi = sorted(rng.uniform(0.5, 3, 2).tolist())
    yield "templates", dict(
        dtype="float32", atol=1e-6, shapes=dict(matrix=[n, n], x=[n], y=[n], cube=[1, n, 2]),
        calls=[
            ["zeros_like", "matrix"], ["ones_like", "matrix", dict(dtype="int32")],
            ["full_like", "matrix", dict(fill_value=lo)],
            *[["geomspace", dict(start=a, stop=b, num=n+1, endpoint=True, dtype="float32")]
              for a, b in ((lo, hi), (-lo, -hi), (0., hi), (-lo, hi))],
            ["identity", dict(n=n, dtype="float32")], ["empty", dict(shape=(n, n+1), dtype="float32")],
            *calls("empty_like flipud fliplr matrix_transpose", "matrix"), ["fliplr", "x", dict(error=True)],
            ["diagflat", "matrix", dict(k=0)], ["tri", dict(N=n, M=n+1, k=0, dtype="float32")],
            *calls("vstack column_stack dstack append", "x", "y"),
            *[["rot90", "matrix", dict(k=k, axes=(0, 1))] for k in range(1, 5)],
            *calls("vsplit hsplit", "matrix", dict(indices_or_sections=2)),
            ["dsplit", "cube", dict(indices_or_sections=2)],
            ["split", "matrix", dict(indices_or_sections=n+1, axis=0, error=True)]])

    rng = _rng("contract_shapes", seed)
    a, b, c = rng.choice(np.arange(2, 7), 3, replace=False).tolist()
    yield "namespace", dict(dtype="float32", shapes=dict(x=[a], y=[a]), atol=1e-6,
        calls=[["add", "x", "y"], ["reshape", "x", dict(shape=(1, a))], ["sum", "y"]])
    yield "casts", dict(dtype="float32", shapes=dict(x=[a]),
        calls=[["astype", "x", dict(dtype="float64")],
               ["broadcast_to", "x", dict(shape=(b, b), error=True)],
               ["transpose", "x", dict(axes=(0, 1), error=True)],
               ["concatenate", dict(axis=0, error=True)]])
    yield "axes", dict(dtype="float32", shapes=dict(x=[a, b]),
        calls=[["sum", "x", dict(axis=(0, -2), error=True)],
               ["var", "x", dict(axis=(0, 3), ddof=0, error=True)],
               ["sum", "x", dict(axis=(-1,))]])
    yield "contractions", dict(dtype="float32", shapes=dict(x=[a, b], y=[b, c], z=[c, a], s=[a, a]),
        calls=[["tensordot", "x", "y", dict(axes=((1,), (0,)))],
               ["tensordot", "x", "z", dict(axes=((1,), (0,)), error=True)],
               ["tensordot", "x", "y", dict(axes=((2,), (0,)), error=True)],
               ["tensordot", "s", "s", dict(axes=((0, 0), (0, 1)), error=True)],
               ["matmul", "x", "y"], ["matmul", "x", "z", dict(error=True)]])

    rng = _rng("indexing_shapes", seed)
    n = int(rng.randint(4, 9))
    yield "updates", dict(
        dtype="float32", atol=1e-6,
        shapes=dict(x=[n], values=[3], matrix=[n, n], column=[n, 1], real=[n], imag=[n]),
        calls=[
            *[["put", "x", "values", dict(indices=[0, n-2 if mode == "clip" else n-1, n+1], mode=mode, inplace=False,
                                          error=mode in ("raise", "bogus", "drop"))]
              for mode in ("raise", "bogus", "drop", None, "clip", "wrap")],
            ["place", "x", "mask", "values", dict(inplace=False)],
            ["put_along_axis", "matrix", "idx", "column", dict(axis=1, inplace=False)],
            ["true_divide", "infinite", "divisor"], ["true_divide", "den", "other"],
            *calls("remainder mod divmod", "neg", "den"),
            ["linspace", dict(start=-n, stop=0, num=n+2, endpoint=True, dtype="int32")],
            ["quantile", "complex", dict(q=0.5, error=True)],
            ["roots", "coeffs", dict(strip_zeros=True)]])

    rng = _rng("stats_shapes", seed)
    n = int(rng.randint(5, 9))
    dims = rng.randint(2, 6, 2).tolist()
    yield "stats", dict(
        dtype="float32", atol=1e-6,
        dims=dims, shapes=dict(x=[n], y=[n], kernel=[n-1], a=[3], b=[3], nan=[n], samples=[2, n], empty=[0]),
        samplers=dict(nan="nan_middle"),
        calls=[
            *calls("union1d intersect1d setdiff1d setxor1d", "left", "right"),
            ["isin", "left", "right", dict(invert=False)], ["median", "x"],
            ["quantile", "x", dict(q=0.25)], ["percentile", "x", dict(q=75.)],
            *calls("nanmedian nanargmax nanargmin", "nan"),
            ["convolve", "x", "kernel", dict(mode="full")],
            *calls("convolve correlate", "kernel", "x", dict(mode="same")),
            ["convolve", "x", "empty", dict(mode="full", error=True)],
            ["correlate", "samples", "x", dict(mode="valid", error=True)],
            ["convolve", "x", "kernel", dict(mode="invalid", error=True)],
            ["correlate", "x", "y", dict(mode="valid")], ["cross", "a", "b"],
            ["bincount", "counts", dict(minlength=0)],
            ["histogram", "x", dict(bins=2)],
            ["ravel_multi_index", "rows", "cols", dict(dims=dims)],
            ["meshgrid", "x", "kernel", dict(indexing="xy")],
            ["gradient", "x", dict(spacing=1.)], ["cov", "samples", dict(ddof=1)],
            ["corrcoef", "samples"]])

    n = 2 if seed == SEED else int(_rng("linalg_shape", seed).randint(2, 5))
    yield "linalg", dict(
        dtype="float32", atol=1e-6,
        shapes=dict(matrix=[n, n], eye=[n, n], x=[3], y=[3]), samplers=dict(eye="identity"),
        calls=[
            *calls("linalg.cholesky linalg.eigh linalg.eigvalsh linalg.slogdet linalg.trace", "spd"),
            ["linalg.qr", "spd", dict(mode="reduced")],
            ["linalg.svd", "spd", dict(full_matrices=False, compute_uv=True)],
            ["linalg.diagonal", "spd", dict(offset=0)], ["linalg.matrix_transpose", "matrix"],
            *calls("linalg.cross linalg.outer linalg.vecdot vecdot", "x", "y"),
            ["tensordot", "matrix", "eye", dict(axes=((1,), (0,)))]])

    rng = _rng("filter_shapes", seed)
    n, m = rng.randint(2, 6, 2).tolist()
    yield "filters", dict(
        dtype="float32", atol=1e-6, sampler="nonzero",
        shapes=dict(scalar=[], singleton=[1], x=[n*m], matrix=[n, n], rows=[n]),
        calls=[["isscalar", "scalar"], ["isscalar", "singleton"],
               *calls("iscomplex isreal ediff1d", "x"),
               *calls("flatnonzero count_nonzero", "mask"),
               ["indices", dict(dimensions=(n, m))], ["diag_indices_from", "matrix"],
               *calls("triu_indices_from tril_indices_from", "matrix", dict(k=0)),
               ["trim_zeros", "padded", dict(trim="fb")], ["extract", "mask", "x"],
               ["compress", "rows", "matrix", dict(axis=0)]])

    rng = _rng("math_shapes", seed)
    a, b, c = rng.randint(2, 5, 3).tolist()
    n = a+b
    limit = float(rng.uniform(1, 10))
    yield "math", dict(
        dtype="float32", atol=1e-6,
        shapes=dict(x=[n], y=[n], weights=[n], special=[4], half=[1],
                    matrix=[a, a], eye=[a, a], cube=[a, b, c]),
        samplers=dict(x="signed_zero", y="mixed_sign", weights="positive",
                      special="specials", eye="identity"),
        calls=[
            *calls("deg2rad radians", "x"), *calls("rad2deg degrees", "rad"),
            *calls("hypot fmax fmin vdot inner kron copysign", "x", "y"),
            ["logaddexp2", "x", "x"], ["log10", "weights"], ["kron", "eye", "matrix"],
            *calls("fabs absolute signbit sinc trunc ptp average", "x"),
            ["average", "x", "weights"], ["heaviside", "x", "half"],
            ["nan_to_num", "special", dict(nan=0., posinf=limit, neginf=-limit)],
            ["isclose", "x", "mixed", dict(atol=1e-5, rtol=1e-5)],
            ["allclose", "x", "near", dict(atol=1e-5, rtol=1e-5)],
            ["broadcast_shapes", dict(shapes=[[a, 1, c], [b, 1]])],
            ["broadcast_shapes", dict(shapes=[[a, b], [a+1, b]], error=True)],
            ["rollaxis", "cube", dict(axis=2, start=0)],
            *calls("shape ndim size", "cube"), ["size", "cube", dict(axis=-1)]])

    rng = _rng("bitwise_shapes", seed)
    shape = rng.randint(2, 9, size=rng.randint(1, 3)).tolist()
    yield "bitwise", dict(
        dtype="int32", shapes=dict(x=shape, y=shape, shift=shape),
        sampler="fullrange", samplers=dict(shift="shift"),
        calls=calls("bitwise_and bitwise_or bitwise_xor", "x", "y")
              + calls("invert bitwise_not bitwise_invert", "x")
              + calls("left_shift right_shift", "x", "shift"))

    n = int(_rng("decomposition_shape", seed).randint(3, 9))
    yield "decomposition", dict(
        dtype="float32", shapes=dict(x=[n], y=[n], z=[n+1]),
        samplers=dict(x="signed_zero", y="mixed_sign"),
        calls=[*calls("modf frexp", "x"), ["nextafter", "y", "x"],
               ["spacing", "y"], ["spacing", "x"], ["ix_", "x", "z"]])

    n = int(_rng("clip_shape", seed).randint(5, 10))
    yield "selection", dict(
        dtype="float32", shapes=dict(x=[n], y=[n], special=[4]),
        sampler="clip_bounds", samplers=dict(special="specials"),
        calls=[["where", "x", "reverse", "x", "y"], ["clip", "x", "lo", "hi"],
               ["isfinite", "special"]])
    yield "single_bounds", dict(
        dtype="float32", shapes=dict(x=[n], ints=[n]), sampler="clip_bounds",
        samplers=dict(ints="exponents"),
        calls=[["clip", "x", "lo", dict(side="min")], ["clip", "x", "hi", dict(side="max")],
               ["clip", "ints", "zero", dict(side="min")], ["clip", "x"]])

    rng = _rng("shape_bits", seed)
    n = int(rng.randint(4, 10))
    pos = int(rng.randint(1, n-1))
    bounds = sorted(rng.uniform(-3, 3, size=2).tolist())
    yield "shape_bits", dict(
        dtype="float32", atol=1e-6,
        shapes=dict(x=[n], y=[n], v=[2], bits=[8], choices=[n], ties=[n, 2]),
        samplers=dict(bits="bits", choices="choices", ties="choices"),
        calls=[
            ["histogram_bin_edges", "x", dict(bins=2, range=bounds)],
            ["resize", "v", dict(new_shape=(2, n))],
            ["vander", "v", dict(N=3, increasing=True)],
            *[["packbits", "bits", dict(bitorder=order)] for order in ("big", "little")],
            ["delete", "x", dict(obj=[pos, -1])], ["insert", "x", "v", dict(obj=pos)],
            ["choose", "choices", "x", "y"],
            *calls("partition argpartition", "x", dict(kth=n//2, axis=0)),
            *calls("partition argpartition", "ties", dict(kth=-2, axis=0))])

    rng = _rng("helper_shapes", seed)
    rows, cols = rng.randint(2, 5, size=2).tolist()
    n = int(rng.randint(4, 9))
    yield "helpers", dict(
        dtype="float32", atol=1e-6, sampler="ordered_bins",
        shapes=dict(x=[n], acosh=[n], left=[], right=[], unit=[n], positive=[n],
                    den=[1], exp=[n], half=[2*n], row=[1, cols], col=[rows, 1],
                    v=[2*cols-1], m=[rows, cols], bins=[cols+1], y=[cols+1],
                    phase=[n], nan=[4]),
        samplers=dict(x="mixed_sign", acosh="acosh", unit="unit", positive="positive",
                      den="positive", exp="exponents", half="halfway", phase="phase", nan="nan_middle"),
        calls=[
            *calls("arcsinh arctanh", "unit"), ["arccosh", "acosh"], ["arctan2", "unit", "den"],
            *calls("real imag conj conjugate", "x"), *calls("floor_divide fmod divmod", "x", "den"),
            ["ldexp", "x", "exp"], ["rint", "half"], ["float_power", "positive", "den"],
            ["round", "x", dict(decimals=2)], ["around", "x", dict(decimals=1)],
            *[["angle", "x", dict(deg=deg)] for deg in (False, True)],
            ["broadcast_arrays", "row", "col"], ["array_split", "v", dict(indices_or_sections=cols, axis=0)],
            ["unstack", "m", dict(axis=0)], ["trapezoid", "y", dict(dx=1.)],
            ["diag_indices", dict(n=cols, ndim=2)], *calls("triu_indices tril_indices", dict(n=rows, k=0)),
            *([op, dict(n=i, m=j, k=k)]
              for i in (_rng("triangle", seed).permutation(5).tolist() if seed == SEED else ())
              for j in range(5) for k in range(-5, 6)
              for op in ("triu_indices", "tril_indices")),
            ["digitize", "query", "bins", dict(right=False)],
            ["interp", "query", "bins", "y", dict(left="left", right="right")],
            ["unwrap", "phase", dict(period=2*np.pi)],
            *calls("nansum nanprod nanmin nanmax nanmean", "nan"),
            *calls("nanvar nanstd", "nan", dict(ddof=0)), *calls("nancumsum nancumprod", "nan", dict(axis=0))])


def _transform_cases(record, reject):
    from jax.scipy import fft, ndimage, signal
    from jax.scipy.spatial.transform import Rotation
    from itertools import product

    rng = _rng("scipy_transforms")
    def sample(*shape):
        return jnp.asarray(rng.randint(-8, 9, size=shape), dtype=jnp.float32)

    short, long, matrix = sample(2), sample(4), sample(2, 2)
    for op in ("convolve", "correlate"):
        record(op+"_swap", getattr(signal, op)(short, long, "same"), x=short, y=long, options=dict(mode="same"))
    for mode in ("valid", "same", "full"):
        record("direct_"+mode, signal.convolve(long[:-1], short, mode),
               x=long[:-1], y=short, options=dict(mode=mode))
    record("matrix_conv", signal.convolve(matrix, matrix, "valid"), x=matrix, y=matrix, options=dict(mode="valid"))
    for name, x, y, mode in (
            ("conv_incomparable", short[None,:], short[:,None], "valid"),
            ("conv_rank", short[:1], short[0], "full"), ("conv_empty", short[:0], short[:1], "same"),
            ("conv_bad_mode", short[:0], short[:0], "bad")):
        reject(name, lambda x,y: signal.convolve(x, y, mode), dict(mode=mode), x=x, y=y)

    def coords(name, x, points, order, mode, cval=0., error=False):
        args = {f"axis{i}": jnp.asarray(v, dtype=jnp.float32) for i,v in enumerate(points)}
        opts = dict(order=order, mode=mode, cval=cval)
        def apply(a, *cs):
            return ndimage.map_coordinates(a, cs, **opts)
        opts_record = dict(opts, coordinates=list(args))
        if error:
            reject(name, apply, opts_record, x=x, **args)
        else:
            record(name, apply(x, *args.values()), options=opts_record, x=x, **args)

    coords("sample_count", short[:1], [], 3, "bad", error=True)
    coords("sample_order", short[:1], [[0]], 2, "constant", error=True)
    coords("sample_broadcast", matrix, [[[0],[.5]], [0,.5,1]], 1, "nearest")
    coords("sample_cast", jnp.zeros(1, jnp.int32), [[-.4]], 1, "constant", 1.9)
    coords("sample_ties", jnp.arange(-1,2,dtype=jnp.int32), [[.5,1.5]], 1, "nearest")
    points = [[-.5, 0, .5, 1.5, 2.5]]
    for mode in ("nearest", "constant"):
        coords("linear_"+mode, long[:-1], points, 1, mode)
    coords("nearest_pixel", long[:-1], [[.4, .6, 2.9]], 0, "nearest")
    coords("bilinear", matrix, [[.5, 1], [.5, 0]], 1, "reflect")
    coords("mirrored", matrix, [[-1], [0]], 0, "mirror")
    coords("unsupported_order", long[:-1], points, 3, "constant", error=True)
    # A normalized Gaussian preserves a constant signal, including the boundaries.
    constant = jnp.full((int(rng.randint(8, 16)),), rng.uniform(1, 8), dtype=jnp.float64)
    sigma = float(rng.uniform(1, 2))
    record("gaussian_constant", constant, x=constant, atol=1e-12,
           options=dict(sigma=sigma, zero=0., invalid=-sigma, mode="nearest", cval=0.))
    for mode in ("nearest", "constant", "wrap", "mirror", "reflect"):
        coords("edge_"+mode, long[:-1], [[-.5,2.5]], 0, mode, float(rng.randint(9, 16)))

    for name, op, opts in (
            ("dct_type_first", fft.dct, dict(type=1, axis=-1, norm="bad")),
            ("dct_rank", fft.dctn, dict(type=2, s=(1,1))),
            *((op+"_norm", getattr(fft,op), dict(type=2, norm="forward", **({} if op.endswith("n") else dict(axis=-1))))
              for op in ("dct", "idct", "dctn", "idctn"))):
        reject(name, lambda x: op(x, **opts), opts, x=short[:1])

    zero = jnp.zeros(4, dtype=jnp.float64)
    record("zero_quat", Rotation.from_quat(zero).quat, x=zero)
    for seq in ("yz", "xYz", "xxz"):
        reject("euler_"+seq, lambda: Rotation.identity().as_euler(seq), dict(seq=seq))
    for axes in product("xyz", repeat=3):
        if axes[0] == axes[1] or axes[1] == axes[2]:
            continue
        seq = "".join(axes)
        angles = jnp.asarray(rng.uniform([-70, 10, 10], [-10, 70, 70]))
        for order in (seq, seq.upper()):
            for degrees in (True, False):
                a = angles if degrees else jnp.deg2rad(angles)
                r = Rotation.from_euler(order, a, degrees=degrees)
                record(f"euler_{order}_{degrees}", r.as_euler(order, degrees=degrees), x=a,
                       options=dict(seq=order, degrees=degrees), atol=1e-9)
    for seq, mid in (("xyz", 90.), ("ZYX", -90.), ("zxz", 0.), ("XYX", 180.)):
        a = angles.at[1].set(mid)
        r = Rotation.from_euler(seq, a, degrees=True)
        out = r.as_euler(seq, degrees=True)
        restored = Rotation.from_euler(seq, out, degrees=True)
        record("lock_"+seq, jnp.append(out, (r.inv()*restored).magnitude()), x=a, options=dict(seq=seq), atol=1e-9)
    for i, theta in enumerate((1e-12, .00099, .001, .00101, rng.uniform(2.8, 3.0))):
        vec = jnp.array([theta, 0., 0.])
        neg = Rotation.from_quat(-Rotation.from_rotvec(vec).quat)
        record(f"opposite_{i}", jnp.concatenate([neg.as_rotvec(), neg.as_mrp()]), x=vec, atol=1e-12)


def _ordering_cases(record, reject):
    rng = _rng("ordering")
    setops = _rng("ordering_setops")
    x = jnp.asarray(rng.choice(30, 3, replace=False), dtype=jnp.int32)
    repeated = jnp.append(x,x[:1])
    # `equal_nan` keeps a NaN pair as one value; without it each NaN is distinct.
    with_nan = jnp.append(repeated, jnp.full((2,), np.float32(np.nan)))
    # Rows 0 and 2 coincide, so `axis=0` collapses this to two slices.
    rows = jnp.stack([x[:2], x[1:], x[:2]])
    other = jnp.asarray(setops.choice(30, 3, replace=False), dtype=jnp.int32)
    wide = jnp.asarray(setops.uniform(1, 3, 3))
    for mode in ("x32", "x64"):
        with jax.enable_x64(mode == "x64"):
            def unique_case(name, ar, *, flags=(True, True, True), axis=None,
                            equal_nan=True, size=None, fill=None):
                options = dict(return_index=flags[0], return_inverse=flags[1],
                               return_counts=flags[2], axis=axis, equal_nan=equal_nan, size=size)
                out = jnp.unique(ar, *flags, axis=axis, equal_nan=equal_nan,
                                 size=size, fill_value=fill)
                values, *metadata = out if isinstance(out, tuple) else (out,)
                extra = {} if fill is None else dict(fill=jnp.int32(fill))
                record(name, values, x=ar, options=options, **extra)
                wanted = [attr for attr, flag in
                          zip(("indices","inverse","counts"), flags, strict=True) if flag]
                for attr, result in zip(wanted, metadata, strict=True):
                    record(f"{attr}_{name}", result)

            unique_case(f"unique_{mode}_matrix", repeated.reshape(2,2))
            unique_case(f"unique_{mode}_pad", repeated, size=5)
            unique_case(f"unique_{mode}_explicit_pad", repeated, size=5,
                        flags=(False, False, False), fill=int(setops.randint(-9, 0)))
            unique_case(f"unique_{mode}_empty_counts", x[:0], flags=(False, False, True))
            unique_case(f"unique_{mode}_truncate", repeated, size=2)
            unique_case(f"unique_{mode}_empty", x[:0], size=2, fill=int(rng.randint(1,10)))
            unique_case(f"unique_{mode}_values", repeated, flags=(False, False, False))
            unique_case(f"unique_{mode}_nan", with_nan)
            unique_case(f"unique_{mode}_nan_distinct", with_nan, equal_nan=False)
            unique_case(f"unique_{mode}_axis", rows, axis=0, flags=(True, False, True))
            reject(f"unique_{mode}_missing_fill",
                   lambda ar: jnp.unique(ar, True, True, True, size=2),
                   dict(return_index=True, return_inverse=True, return_counts=True,
                        axis=None, equal_nan=True, size=2), x=x[:0])
            # Set constructors promote their inputs instead of round-tripping a host dtype.
            for op in ("union1d", "intersect1d", "setdiff1d", "setxor1d"):
                record(f"setops_{mode}_{op}_int32", getattr(jnp,op)(x, other), x=x, y=other,
                       options=dict(op=op))
            record(f"setops_{mode}_setdiff1d_float64", jnp.setdiff1d(wide, wide[:1]),
                   x=wide, y=wide[:1], options=dict(op="setdiff1d"))
            beta = float(rng.uniform(3,5))
            for op in ("hamming","hanning","blackman","bartlett","kaiser"):
                opts = dict(beta=beta) if op == "kaiser" else {}
                for length in range(33):
                    result = getattr(jnp,op)(length, **opts)
                    record(f"window_{mode}_{op}_{length}", result, options=dict(op=op, length=length, **opts),
                           atol=1e-6)

    z = jnp.asarray(rng.uniform(1,2) + 1j * x, dtype=jnp.complex64)
    a, b = z[:2], z[1:]
    for op in ("partition", "argpartition"):
        opts = dict(kth=0, axis=-1)
        reject("complex_"+op, lambda a: getattr(jnp,op)(a, **opts), opts, x=a)
    for invert in (False, True):
        record(f"membership_{invert}", jnp.isin(a,b,invert=invert), x=a, y=b, options=dict(invert=invert))
    for op in ("intersect1d","setdiff1d","setxor1d"):
        record("complex_"+op, getattr(jnp,op)(a,b), x=a, y=b)
    y = x[1:2].astype(jnp.float32)
    record("mixed_setdiff", jnp.setdiff1d(x,y), x=x, y=y)


def _sorting_cases(record, reject):
    rng = _rng("numpy_sorting")
    n = int(rng.randint(5, 10))
    grid = jnp.asarray(rng.permutation(2*n).reshape(2,n), dtype=jnp.float32)
    x = grid[0].at[-1].set(grid[0,0])
    keys = x.astype(jnp.int32)
    primary = jnp.asarray(rng.randint(0, 2, n), dtype=jnp.int32)
    for mode in ("x32", "x64"):
        with jax.enable_x64(mode == "x64"):
            for desc in (False, True):
                opts = dict(axis=-1, stable=True, descending=desc)
                record(f"argsort_{mode}_{desc}", jnp.argsort(x, **opts), x=x, options=opts)
            flat = jnp.stack([keys, keys])
            opts = dict(axis=None, stable=True, descending=True)
            record(f"argsort_{mode}_flat", jnp.argsort(flat, **opts), x=flat, options=opts)
            for batch in (1, 2):
                opts = dict(axis=-1, batch_size=batch)
                record(f"lexsort_{mode}_batch{batch}", jnp.lexsort([keys,primary], **opts),
                       x=keys, y=primary, options=opts)
            for name, seq in (("single", [keys]), ("pair", [keys, primary]), ("scalar", [keys[0]])):
                opts = dict(axis=-1, batch_size=16)
                record(f"lexsort_{mode}_{name}", jnp.lexsort(seq, **opts), x=seq[0],
                       options=opts, **({"y": seq[1]} if len(seq)>1 else {}))
    for key, batch in (("empty", 1), ("zero", 0)):
        opts = dict(axis=-1, batch_size=batch)
        reject("lexsort_"+key, lambda: jnp.lexsort([], **opts), opts)
    opts = dict(axis=-1, batch_size=16)
    reject("lexsort_shapes", lambda x,y: jnp.lexsort([x,y], **opts), opts, x=keys, y=primary[:-1])

    for name, a, axis, desc in (("asc", x, -1, False), ("desc", x, -1, True),
                                ("flat", grid, None, False), ("rows", grid, 1, False),
                                ("cols", grid, 0, False), ("bad", grid, grid.ndim+2, False)):
        opts = dict(axis=axis, stable=True, descending=desc)
        if name == "bad":
            reject("sort_"+name, lambda a: jnp.sort(a, **opts), opts, x=a)
        else:
            record("sort_"+name, jnp.sort(a, **opts), x=a, options=opts)

    for desc in (False, True):
        a = x.at[1].set(jnp.nan)
        opts = dict(axis=-1, stable=True, descending=desc)
        record(f"sort_nan_{desc}", jnp.sort(a, **opts), x=a, options=opts)

    ordered = jnp.sort(keys)
    q = jnp.arange(ordered.min()-1, ordered.max()+2, dtype=jnp.int32)
    for name, a in (("rank", grid), ("side", keys)):
        reject("searchsorted_"+name, lambda a,v: jnp.searchsorted(a,v,side="bad"),
               dict(side="bad"), x=a, query=q)
    sorter = jnp.argsort(keys, dtype=jnp.int32)
    for name, a, side, order in (("left", ordered, "left", None), ("right", ordered, "right", None),
                                 ("permuted", keys, "left", sorter), ("permuted_right", keys, "right", sorter), ("short", keys, "left", sorter[:-1]),
                                 ("wrapped", keys, "left", sorter-n), ("invalid", keys, "left", sorter.astype(jnp.float32))):
        args = dict(x=a, query=q)
        if order is not None:
            args["sorter"] = order
        if name == "invalid":
            reject("searchsorted_"+name, lambda a,q,s: jnp.searchsorted(a,q,side,s), dict(side=side), **args)
        else:
            record("searchsorted_"+name, jnp.searchsorted(a,q,side,order), options=dict(side=side), **args)

    outside = jnp.array([-1, 0, n+1], dtype=jnp.int32)
    for name, a, idx, axis, mode, fill in (
        ("ordered", grid, jnp.argsort(grid, dtype=jnp.int32), 1, "fill", None),
        ("wrap", x, outside[:2], 0, "fill", None), ("fill", x, outside, 0, "fill", None),
        ("clip", x, outside, 0, "clip", None), ("hot", keys, sorter, 0, "one_hot", None),
        ("broadcast", grid.astype(jnp.int32), outside[None,:], 1, "fill", -int(rng.randint(1,n))),
    ):
        opts = dict(axis=axis, mode=mode, wrap_negative_indices=True)
        extra = {} if fill is None else dict(fill=jnp.int32(fill))
        record("take_along_"+name, jnp.take_along_axis(a, idx, fill_value=fill, **opts),
               options=opts, x=a, indices=idx, **extra)


def _numpy_index_cases(record, reject):
    rng = _rng("numpy_index")
    n, m = rng.randint(4, 8, 2).tolist()
    grid = jnp.asarray(rng.randint(-9, 10, (n, m)), dtype=jnp.int32)
    x = grid[0]
    mask = (grid > 0).astype(jnp.int32)
    count = int(mask.sum())
    assert 0 < count < mask.size
    for mode in ("x32", "x64"):
        with jax.enable_x64(mode == "x64"):
            for key, opts in (("plain", {}), ("padded", dict(size=count+1, fill_value=-int(rng.randint(1, 9))))):
                indices = jnp.nonzero(mask, **opts)
                record(f"nonzero_{mode}_{key}", jnp.stack(indices), x=mask, options=dict(axis=0, **opts))
            for key, a in (("mask", mask), ("zero", mask.min()), ("one", mask.max())):
                record(f"argwhere_{mode}_{key}", jnp.argwhere(a), x=a)
            reject(f"nonzero_{mode}_scalar", jnp.nonzero, {}, x=mask.max())

    def diff(key, a, order, axis, **extra):
        opts = dict(n=order, axis=axis)
        record("diff_"+key, jnp.diff(a, **opts, **extra), x=a, options=opts, **extra)
    diff("first", x, 1, -1)
    diff("second", x, 2, -1)
    diff("rows", grid, 1, 0)
    diff("prepend", x, 1, -1, prepend=grid[-1,:1])
    diff("scalar", grid, 1, 1, prepend=grid[-1,0])
    diff("zero", x, 0, 0, prepend=grid[-1,:1], append=grid[-1,-1:])
    for order in range(x.size, x.size+3):
        diff(f"past_{order}", x, order, -1)
    diff("boolean", mask.ravel().astype(bool), 1, 0)
    diff("unsigned", jnp.sort(mask.ravel().astype(jnp.uint8), descending=True), 1, 0)
    for key, a, shift, axis in (("forward", x, int(rng.randint(1,m)), None),
                                 ("back", x, -int(rng.randint(1,m)), None),
                                 ("rows", grid, int(rng.randint(1,n)), (0,)),
                                 ("flat", grid, int(rng.randint(1,m)), None),
                                 ("scalar", x[0], int(rng.randint(1,m)), None),
                                 ("broadcast", grid, int(rng.randint(1,min(n,m))), (0,1))):
        record("roll_"+key, jnp.roll(a, (shift,), axis), x=a, options=dict(shift=[shift], axis=axis))
    for key, axis in (("all", None), ("columns", (1,)), ("last", (-1,))):
        record("flip_"+key, jnp.flip(grid, axis), x=grid, options=dict(axis=axis))


def _numpy_extras_cases(records, record):
    """Values for `jax/_src/numpy/{einsum,index_tricks,util,array_constructors}.py`.

    Dyadic operands keep contractions, concatenations and arange exact in both
    dtype configurations, so no tolerance is recorded. Rejections raised by the
    Rust-only helpers (`slice_range`, `c_concat`, shape-size overflow) are
    recorded with their operands only: their diagnostics do not exist upstream.
    The error-checking contracts come from the pinned helpers, which only record
    an error code: `error_checking_behavior` enables one category and
    `raise_if_error` turns that record into the error the Rust helpers mirror.
    """
    from jax._src import core, dtypes, error_check
    from jax._src import util as jax_util
    from jax._src.numpy import error as jnp_error, util as jnp_util

    rng = _rng("numpy_extras")
    n, k = rng.randint(2, 4, 2).tolist()

    def dyadic(*shape):
        return rng.randint(-8, 9, shape) / 2.0

    for mode in ("x32", "x64"):
        with jax.enable_x64(mode == "x64"):
            matrix, kernel = jnp.asarray(dyadic(n, k)), jnp.asarray(dyadic(k, n + 1))
            square = jnp.asarray(dyadic(n, n))
            record(f"numpy_extras_einsum_{mode}_matmul", jnp.einsum("ij,jk->ik", matrix, kernel),
                   x=matrix, y=kernel, options=dict(subscripts="ij,jk->ik"))
            record(f"numpy_extras_einsum_{mode}_trace", jnp.einsum("ii->", square),
                   x=square, options=dict(subscripts="ii->"))
    for key, subscripts in (("expression", ""), ("operands", "ij->ij")):
        name = f"numpy_extras_einsum_invalid_{key}"
        records[name] = dict(
            inputs={}, subscripts=subscripts,
            error=_capture_error(name, lambda subscripts=subscripts: jnp.einsum(subscripts), []))

    left = jnp.asarray(dyadic(int(rng.randint(2, 5))))
    right = jnp.asarray(dyadic(int(left.size) + int(rng.randint(1, 4))))
    record("numpy_extras_r_concat", jnp.r_[left, right], x=left, y=right)
    rows = int(rng.randint(2, 5))
    parts = [jnp.asarray(dyadic(rows)) for _ in range(int(rng.randint(3, 5)))]
    record("numpy_extras_c_concat", jnp.c_[tuple(parts)], **dict(zip("abcdef", parts)))
    records["numpy_extras_c_concat_mismatch"] = dict(
        inputs=dict(a=_record_array(parts[0]), b=_record_array(jnp.asarray(dyadic(rows + 1)))))

    step = rng.randint(1, 6) / 4.0
    start = rng.randint(-8, 9) / 4.0
    stop = start + step * int(rng.randint(4, 9))
    record("numpy_extras_slice_range", jnp.arange(start, stop, step),
           options=dict(start=start, stop=stop, step=step))
    record("numpy_extras_slice_range_reverse", jnp.arange(stop, start, -step),
           options=dict(start=stop, stop=start, step=-step))
    # The four rejections `slice_range` documents: a non-finite bound at either
    # end, a NaN stop and a zero step, on seeded finite neighbours.
    records["numpy_extras_slice_bounds_invalid"] = dict(inputs=dict(x=_record_array(jnp.asarray([
        [np.inf, start, step], [-np.inf, start, step],
        [start, np.nan, step], [start, stop, 0.0]]))))

    rank = int(rng.randint(2, 4))
    target = rng.choice([2, 3], size=rank).tolist()
    widths = (rank, int(rng.randint(1, rank - 1)))
    shapes = [list(target)] + [
        [1 if rng.rand() < .5 else dim for dim in target[rank - width:]]
        for width in widths]
    records["numpy_extras_broadcast_shapes"] = dict(
        inputs={}, shapes=shapes,
        metadata=[int(dim) for dim in jnp.broadcast_shapes(*[tuple(s) for s in shapes])])
    wide = int(rng.randint(2, 4))
    incompatible = [[wide, 2], [wide + 1, 2]]
    records["numpy_extras_broadcast_shapes_incompatible"] = dict(
        inputs={}, shapes=incompatible,
        error=_capture_error("numpy_extras_broadcast_shapes_incompatible",
                             lambda: jnp.broadcast_shapes(*incompatible), []))

    shape = rng.choice([1, 2, 3], size=int(rng.randint(1, 4))).tolist()
    records["numpy_extras_shape_size"] = dict(
        inputs={}, shape=shape, metadata=int(jnp.zeros(shape, dtype=jnp.float32).size))
    # `usize` is 64 bits wide here: `bits // count + 1` per dimension overflows.
    count = int(rng.randint(4, 7))
    overflow = [2 ** (64 // count + 1)] * count
    records["numpy_extras_shape_size_overflow"] = dict(inputs={}, shape=overflow)

    pairs = [[int(rng.randint(-ndim, ndim)), ndim] for ndim in rng.randint(1, 6, 4).tolist()]
    records["numpy_extras_canonicalize_axis"] = dict(
        inputs={}, pairs=pairs, axes=[jax_util.canonicalize_axis(*pair) for pair in pairs])
    ndim = int(rng.randint(1, 4))
    for key, axis in (("low", -ndim - 1), ("high", ndim)):
        name = f"numpy_extras_canonicalize_axis_{key}"
        records[name] = dict(
            inputs={}, axis=axis, ndim=ndim,
            error=_capture_error(name,
                                 lambda a=axis, d=ndim: jax_util.canonicalize_axis(a, d), []))

    extent = [int(rng.randint(2, 4)), int(rng.randint(2, 4))]
    values = jnp.asarray(_sample(rng, extent, "float32", "default"))
    record("numpy_extras_array_with_shape", jnp.reshape(values, extent), x=values,
           options=dict(shape=extent))
    records["numpy_extras_array_with_shape_mismatch"] = dict(
        inputs=dict(x=_record_array(values)), shape=[int(values.size) + 1])
    records["numpy_extras_array_with_shape_overflow"] = dict(
        inputs=dict(x=_record_array(jnp.zeros((0,), jnp.float32))), shape=overflow)

    def verdict(name, behavior, call, **fields):
        """Record the verdict of `call` and, when it raises, JAX's own error."""
        records[name] = dict(fields, behavior=behavior)
        try:
            call()
        except ValueError as error:
            records[name]["error"] = {"class": type(error).__name__, "message": str(error)}

    nan_values = jnp.asarray(dyadic(int(rng.randint(2, 6))))
    nan_hit = nan_values.at[int(rng.randint(nan_values.size))].set(jnp.nan)
    denominators = jnp.asarray(rng.randint(1, 9, int(rng.randint(2, 6))) / 2.0)
    zero_hit = denominators.at[int(rng.randint(denominators.size))].set(0.0)
    for check_category, check, candidates in (
            ("nan", jnp_error._set_error_if_nan,
             (("clean", nan_values), ("hit", nan_hit))),
            ("divide", jnp_error._set_error_if_divide_by_zero,
             (("clean", denominators), ("hit", zero_hit)))):
        for key, candidate in candidates:
            for behavior in ("ignore", "raise"):
                def call(candidate=candidate, behavior=behavior, check=check,
                         check_category=check_category):
                    with jnp_error.error_checking_behavior(**{check_category: behavior}):
                        check(candidate)
                        error_check.raise_if_error()
                verdict(f"numpy_extras_check_{check_category}_{key}_{behavior}", behavior, call,
                        inputs=dict(x=_record_array(candidate)))

    gather_dim = int(rng.randint(3, 7))
    inside = np.sort(rng.choice(gather_dim, size=int(rng.randint(1, gather_dim)), replace=False))
    for key, indices in (
            ("inside", inside),
            ("high", np.append(inside[1:], gather_dim)),
            ("low", np.append(inside[1:], -gather_dim - 1)),
            ("empty", np.asarray([], dtype=np.int64))):
        recorded = jnp.asarray(indices, dtype=jnp.int64)
        for behavior in ("ignore", "raise"):
            def call(recorded=recorded, behavior=behavior):
                with jnp_error.error_checking_behavior(oob=behavior):
                    jnp_error._check_precondition_oob_gather((gather_dim,), recorded)
                    error_check.raise_if_error()
            verdict(f"numpy_extras_check_oob_{key}_{behavior}", behavior, call,
                    inputs=dict(indices=_record_array(recorded)), shape=[gather_dim])

    base = ("ignore", "raise")[int(rng.randint(2))]
    other = "raise" if base == "ignore" else "ignore"
    overridden = ("nan", "divide", "oob")[int(rng.randint(3))]
    for slug, settings in (
            ("all", dict(all=base)),
            ("all_override", dict(all=base, **{overridden: other})),
            ("category", {overridden: base}),
            ("empty", {})):
        resolved = jnp_error.error_checking_behavior(**settings).new_settings
        records[f"numpy_extras_error_settings_{slug}"] = dict(
            inputs={}, settings={key: settings.get(key) for key in ("all", "nan", "divide", "oob")},
            resolved={key: resolved.get(key) for key in ("nan", "divide", "oob")})

    promoted = [jnp.asarray(dyadic(int(rng.randint(2, 5)))),
                jnp.asarray(dyadic(int(rng.randint(2, 4)), int(rng.randint(2, 5))))]
    name = "numpy_extras_rank_promotion"
    with jax.numpy_rank_promotion("raise"):
        records[name] = dict(
            inputs={}, shapes=[list(operand.shape) for operand in promoted],
            fun_name=jnp.add.__name__, error=_capture_error(name, jnp.add, promoted))

    # `_ref_arg_error` is raised from inside a numpy call, so the position and the
    # Ref aval come out of the pinned message rather than from this generator.
    ref = core.new_ref(jnp.asarray(dyadic(int(rng.randint(2, 5)))))
    for key, op, args in (("first", jnp.sin, (ref,)),
                          ("second", jnp.add, (promoted[0], ref)),
                          ("array", jnp.asarray, (ref,))):
        name = f"numpy_extras_ref_arg_{key}"
        error = _capture_error(name, op, list(args))
        fun_name, _, tail = error["message"].partition(" got a Ref of type ")
        ref_type, _, _ = tail.partition(", but a Ref")
        pos = None
        if " at position " in ref_type:
            ref_type, _, position = ref_type.partition(" at position ")
            pos = int(position)
        records[name] = dict(inputs={}, fun_name=fun_name, ref_type=ref_type, pos=pos, error=error)

    dtype_pool = ("bool", "int32", "float64")
    dtypes_by_name = dict(zip(dtype_pool, (jnp.bool_, jnp.int32, jnp.float64)),
                          float0=dtypes.float0)
    clean = sorted(rng.choice(dtype_pool, int(rng.randint(1, 4)), replace=False).tolist())
    fun_name = jnp.add.__name__
    for key, recorded_dtypes in (("clean", clean), ("float0", clean[:1] + ["float0"])):
        name = f"numpy_extras_check_float0_{key}"
        args = [dtypes.dtype(dtypes_by_name[index]) for index in recorded_dtypes]
        records[name] = dict(inputs={}, fun_name=fun_name, dtypes=recorded_dtypes)
        if "float0" in recorded_dtypes:
            records[name]["error"] = _capture_error(
                name, lambda *args: jnp_util.check_no_float0s(fun_name, *args), args)
        else:
            jnp_util.check_no_float0s(fun_name, *args)


def _indexing_conv_cases(record, reject):
    lax = jax.lax
    rng = _rng("indexing_conv")
    n, m = rng.randint(3, 8, 2).tolist()

    def sample(*shape):
        return jnp.asarray(rng.randint(1, 9, shape), dtype=jnp.float32)

    for name, channels, inputs, outputs, groups, stride, pad in (
        ("valid", 1, 1, 1, 1, 1, 0), ("padded", 1, 1, 1, 1, 1, 1),
        ("mix", 2, 2, 1, 1, 1, 0), ("groups", 2, 1, 2, 2, 1, 0),
        ("stride", 1, 1, 1, 1, 2, 0), ("bad_divisor", 1, 1, 1, 3, 1, 0),
        ("bad_zero", 1, 1, 1, 0, 1, 0), ("bad_inputs", 2, 2, 2, 2, 1, 0),
        ("bad_outputs", 2, 1, 1, 2, 1, 0),
    ):
        x = sample(1, n, channels)
        y = sample(2, inputs, outputs)
        opts = dict(window_strides=(stride,), padding=((pad, pad),), lhs_dilation=(1,),
                    rhs_dilation=(1,), dimension_numbers=("N0C", "0IO", "N0C"),
                    feature_group_count=groups)
        def conv(x, y):
            return lax.conv_general_dilated(x, y, **opts)
        if name.startswith("bad_"):
            reject("lax_conv_"+name, conv, opts, x=x, y=y)
        else:
            record("lax_conv_"+name, conv(x,y), options=opts, x=x, y=y)

    vector, matrix = sample(n), sample(n,m)
    rows = jnp.asarray(rng.choice(n, 2, replace=False)[:, None], dtype=jnp.int32)
    outside = jnp.asarray([[n+rng.randint(n)], [-rng.randint(1,n)]], dtype=jnp.int32)
    promise = "promise_in_bounds"

    def gather(name, x, indices, mode=promise, bad_rank=False, batch=()):
        dims = lax.GatherDimensionNumbers((indices.ndim-1,) if x.ndim > 1 else (),
                                          (0,), (0,), batch, batch)
        sizes = (1, 1) if bad_rank else (1, *x.shape[1:])
        opts = dict(mode=mode, slice_sizes=sizes, **dims._asdict())
        def op(x, indices):
            return lax.gather(x, indices, dims, sizes, mode=mode)
        if bad_rank or batch:
            reject("lax_gather_"+name, op, opts, x=x, indices=indices)
        else:
            record("lax_gather_"+name, op(x, indices), options=opts, x=x, indices=indices)

    gather("rows", matrix, rows)
    gather("scalar", vector, rows)
    gather("take", matrix, jnp.stack([rows, rows[::-1]]))
    for mode in ("clip", "fill", promise):
        gather(mode, vector, outside, mode)
    gather("int_fill", vector.astype(jnp.int32), outside, "fill")
    gather("rank", vector, rows[:1], bad_rank=True)
    gather("batch", vector, rows[:1], batch=(0,))

    def scatter(name, x, indices, op=lax.scatter, mode=promise):
        dims = lax.ScatterDimensionNumbers((1,) if x.ndim > 1 else (), (0,), (0,))
        updates = sample(len(indices), *x.shape[1:])
        result = op(x, indices, updates, dims, mode=mode)
        record("lax_scatter_"+name, result, x=x, indices=indices, updates=updates,
               options=dict(op=op.__name__, mode=mode, **dims._asdict()))

    scatter("rows", matrix, rows)
    repeated = jnp.repeat(rows[:1], 2, axis=0)
    scatter("add", vector, repeated, lax.scatter_add)
    scatter("mul", vector, repeated, lax.scatter_mul)
    scatter("last", vector, outside[:1], mode="clip")
    for mode in ("clip", "fill", "drop", promise):
        scatter(mode, vector, outside, mode=mode)


def _window_cases(record, reject):
    from jax._src.lax import windowed_reductions as wr

    lax = jax.lax
    rng = _rng("lax_window")
    n = int(rng.randint(7, 13))
    m = int(rng.randint(5, 9))
    w = int(rng.randint(2, 4))
    stride = int(rng.randint(1, 3))
    same_w = int(rng.randint(2, 5))
    same_s = int(rng.randint(2, 4))
    pad_lo, pad_hi = rng.randint(1, 3, 2).tolist()
    base_dil, win_dil = rng.randint(2, 4, 2).tolist()

    def int_f32(size):
        arr = rng.randint(-8, 9, size=size).astype(np.float32)
        arr[0], arr[1] = -int(rng.randint(1, 9)), int(rng.randint(1, 9))
        return jnp.asarray(arr)

    def shape_opts(shape, wd, ws, pad, bd, wdil):
        return dict(
            operand_shape=list(shape),
            window_dimensions=list(wd),
            window_strides=list(ws),
            padding=[list(p) for p in pad],
            base_dilation=None if bd is None else list(bd),
            window_dilation=None if wdil is None else list(wdil),
        )

    x = int_f32(n)
    chooser = jnp.asarray(_sample(rng, [m], "float32", "mixed_sign"))
    padded = int_f32(m)

    for key, op, arr, pad, bd, wdil in (
        ("sum", "sum", x, ((0, 0),), None, None),
        ("max", "max", chooser, ((0, 0),), None, None),
        ("min", "min", chooser, ((0, 0),), None, None),
        ("max_padded", "max", padded, ((pad_lo, pad_hi),), None, None),
        ("sum_dilated", "sum", padded, ((0, 0),), (base_dil,), (win_dil,)),
    ):
        fn = getattr(wr, "_reduce_window_" + op)
        opts = dict(
            op=op,
            window_dimensions=[w],
            window_strides=[1],
            padding=[list(p) for p in pad],
            base_dilation=None if bd is None else list(bd),
            window_dilation=None if wdil is None else list(wdil),
        )
        record("lax_window_op_" + key, fn(arr, (w,), (1,), pad, bd, wdil), x=arr, options=opts)

    for key, op_name, init, wd, pad in (
        ("add_same", "add", 0.0, same_w, "SAME"),
        ("max_valid", "max", -np.inf, same_w + 1, "VALID"),
        ("min_same_lower", "min", np.inf, same_w, "SAME_LOWER"),
    ):
        op = getattr(lax, op_name)
        init_val = np.float32(init)
        opts = dict(
            computation=op_name,
            window_dimensions=[wd],
            window_strides=[same_s],
            padding=pad,
            primitives=[
                eqn.primitive.name
                for eqn in jax.make_jaxpr(
                    lambda a: lax.reduce_window(a, init_val, op, (wd,), (same_s,), pad)
                )(x).eqns
            ],
        )
        record(
            "lax_window_dispatch_" + key,
            lax.reduce_window(x, init_val, op, (wd,), (same_s,), pad),
            x=x,
            init=init_val,
            options=opts,
        )

    init_nonzero = jnp.float32(int(rng.randint(1, 9)))
    nonid_opts = dict(computation="add", window_dimensions=[w], window_strides=None, padding="VALID")
    for op_name in ("add", "max", "min"):
        op = getattr(lax, op_name)
        opts = dict(
            nonid_opts,
            computation=op_name,
            primitives=[
                eqn.primitive.name
                for eqn in jax.make_jaxpr(
                    lambda a, iv: lax.reduce_window(a, iv, op, (w,), None, "VALID")
                )(x, init_nonzero).eqns
            ],
        )
        record(
            "lax_window_nonidentity_" + op_name,
            lax.reduce_window(x, init_nonzero, op, (w,), None, "VALID"),
            x=x,
            init=init_nonzero,
            options=opts,
        )
    for key, bad_init in (
        ("bad_dtype", init_nonzero.astype(jnp.int32)),
        ("nonscalar_init", x[:w]),
    ):
        reject(
            "lax_window_nonidentity_" + key,
            lambda a, iv: lax.reduce_window(a, iv, lax.add, (w,), None, "VALID"),
            nonid_opts,
            x=x,
            init=bad_init,
        )
    reject(
        "lax_window_empty",
        lambda: lax.reduce_window([], [], lax.add, (w,), None, "VALID"),
        nonid_opts,
    )

    for key, shape, wd, ws, pad, bd, wdil in (
        ("strided", (n,), (same_w,), (same_s,), ((0, pad_hi),), None, None),
        ("dilated", (m,), (w,), (1,), ((0, 0),), (base_dil,), (win_dil,)),
    ):
        out = lax.reduce_window_shape_tuple(shape, wd, ws, pad, bd, wdil)
        record(
            "lax_window_shape_" + key,
            jnp.asarray(out, dtype=jnp.int32),
            options=shape_opts(shape, wd, ws, pad, bd, wdil),
        )

    for key, shape, wd, ws, pad, bd, wdil in (
        ("rank", (m, m), (w,), (1,), ((0, 0),), (1,), (1,)),
        ("zero_window", (m,), (0,), (1,), ((0, 0),), (1,), (1,)),
        ("bad_dilation", (m,), (w,), (1,), ((0, 0),), (1,), (1, 1)),
    ):
        reject(
            "lax_window_rule_" + key,
            lambda shape=shape, wd=wd, ws=ws, pad=pad, bd=bd, wdil=wdil: wr._common_reduce_window_shape_rule(
                jax.core.ShapedArray(shape, np.float32), wd, ws, pad, bd, wdil
            ),
            shape_opts(shape, wd, ws, pad, bd, wdil),
        )

    bool_x = jnp.asarray(rng.randint(0, 2, size=[m]), dtype=jnp.bool_)
    reject(
        "lax_window_abstract_bool",
        lambda a: wr._reduce_window_sum(a, (w,), (1,), ((0, 0),)),
        dict(window_dimensions=[w], window_strides=[1], padding=[[0, 0]]),
        x=bool_x,
    )

    f_shape, f_wd, f_ws, f_pad = (m,), (w,), (stride,), ((0, 0),)
    record(
        "lax_facade_reduce_window_shape",
        jnp.asarray(lax.reduce_window_shape_tuple(f_shape, f_wd, f_ws, f_pad), dtype=jnp.int32),
        options=dict(
            operand_shape=list(f_shape),
            window_dimensions=list(f_wd),
            window_strides=list(f_ws),
            padding=[list(p) for p in f_pad],
        ),
    )

    pads = lax.padtype_to_pads((n, m), (same_w, w), (same_s, stride), "SAME")
    record(
        "lax_facade_padtype_to_pads",
        jnp.asarray(pads, dtype=jnp.int32),
        options=dict(
            in_shape=[n, m],
            window_shape=[same_w, w],
            window_strides=[same_s, stride],
            padding="SAME",
        ),
    )

    axis_size = int(rng.randint(2, 6))
    psum_x = int_f32(m)
    psum_out = jax.vmap(
        lambda _, y: lax.psum(y, "i"), in_axes=(0, None), out_axes=None, axis_name="i"
    )(jnp.arange(axis_size), psum_x)
    record("lax_facade_psum", psum_out, x=psum_x, options=dict(axis_name="i", axis_size=axis_size))

    channels = int(rng.randint(1, 3))
    patch_w = int(rng.randint(4, 8))
    filt = int(rng.randint(2, min(4, patch_w)))
    patch_stride = int(rng.randint(1, 3))
    lhs_patches = jnp.asarray(_sample(rng, [1, channels, patch_w], "float32", "default"))
    record(
        "lax_facade_conv_patches",
        lax.conv_general_dilated_patches(lhs_patches, (filt,), (patch_stride,), "VALID"),
        x=lhs_patches,
        options=dict(filter_shape=[filt], window_strides=[patch_stride], padding="VALID"),
    )

    sd_m, sd_k, sd_n = rng.randint(2, 5, 3).tolist()
    sd_lhs = jnp.asarray(_sample(rng, [sd_m, sd_k], "float32", "default"))
    sd_rhs = jnp.asarray(_sample(rng, [sd_k, sd_n], "float32", "default"))
    record(
        "lax_facade_scaled_dot",
        lax.scaled_dot(sd_lhs, sd_rhs),
        x=sd_lhs,
        rhs=sd_rhs,
        atol=float(jnp.finfo(jnp.bfloat16).eps),
    )


def _reduction_cases(record, reject):
    # jax/_src/numpy/reductions.py: identities, canonical axes, ddof,
    # cumulative dtype selection, and quantile gather clipping.
    rng = _rng("numpy_reductions")
    step = int(rng.randint(2, 6))
    rows = jnp.asarray(np.arange(3) * step + np.array([[0], [-1]]), jnp.int32)
    x = jnp.asarray(rng.choice(20, 4, replace=False), jnp.float32)
    missing = x.at[-1].set(jnp.nan)
    z = complex(*rng.randint(1, 5, 2))
    nonfinite = jnp.asarray([z, -z, complex(np.nan, z.imag)], jnp.complex64)
    for mode in ("x32", "x64"):
        with jax.enable_x64(mode == "x64"):
            def add(tag, ops, a, **kwargs):
                for op in ops.split():
                    result = getattr(jnp, op)(a, **kwargs)
                    options = dict(kwargs, op=op)
                    if "dtype" in options:
                        options["out_dtype"] = options.pop("dtype")
                    if "q" in options:
                        options["q"] = _json_number(options["q"])
                    record(f"reduce_{mode}_{op}_{tag}", result, x=a, options=options)

            ops = "sum prod mean min max ptp any all count_nonzero nansum nanprod nanmax nanmin nanmean"
            for axis, keep in ((1, True), (-1, False)):
                add(f"rows{axis}", ops, rows, axis=(axis,), keepdims=keep)
            add("sample", "var std nanvar nanstd", rows, axis=(-1,), ddof=1, keepdims=True)
            add("empty", "sum prod any all", rows[:, :0], axis=(1,))
            axes = (0, -1)
            reject(f"reduce_{mode}_sum_duplicate", lambda a: jnp.sum(a, axis=axes),
                   dict(op="sum", axis=axes), x=rows[0])
            add("missing", "nansum nanprod nanmean nanmin nanmax", jnp.full_like(x, jnp.nan))
            add("complex", "nanvar", nonfinite, ddof=0)
            add("zero_df", "nanvar nanstd", missing, ddof=x.size-1)
            add("negative_df", "nanvar", missing, ddof=x.size)
            for op, dtype, limit, target in (
                ("cumsum", jnp.int8, np.iinfo(np.int8).max, "int32"),
                ("cumprod", jnp.uint8, np.iinfo(np.uint8).max // 2 + 1, "uint32"),
            ):
                values = jnp.asarray([limit, rng.randint(1, 4) if op == "cumsum" else 2], dtype)
                add("overflow", op, values)
                add("wide", op, values, dtype=target)
            add("cancel", "cumsum", jnp.asarray([-step, step], jnp.int32), dtype="bool")
            add("integer", "nancumsum nancumprod", rows[1])
            add("nan", "nancumsum nancumprod", x.at[::2].set(jnp.nan))
            for tag, q in (("low", -rng.rand()), ("high", 1+rng.rand())):
                add(tag, "quantile", rows[0], q=q)
                add(tag, "nanpercentile", missing, q=q*100)
            add("nan", "quantile", x, q=np.nan)
            add("mixed", "median nanmedian", jnp.append(x, jnp.float32(jnp.nan)))
            add("empty", "nanmedian", x[:0])
            add("infinite", "median", x[:2].at[0].set(-jnp.inf))


def _lax_utility_cases(records, record, reject):
    from jax._src import core
    from jax._src.lax import other as lax_other, utils as lax_utils
    from jax._src.lax.scaled_dot import _scaled_dot_validate_inputs
    from jax._src.partition_spec import PartitionSpec as P

    rng = _rng("lax_utility")

    # logaddexp: singleton (preserving original [1] f32), mixed/signed-zero vector,
    # overflow-avoiding large magnitudes, and NaN/infinity select edges.
    n = int(rng.randint(4, 9))
    for tag, x, y in (
        (
            "singleton",
            jnp.asarray(_sample(rng, [1], "float32", "default")),
            jnp.asarray(_sample(rng, [1], "float32", "default")),
        ),
        (
            "vector",
            jnp.asarray(_sample(rng, [n], "float32", "mixed_sign")),
            jnp.asarray(_sample(rng, [n], "float32", "signed_zero")),
        ),
        (
            "overflow",
            jnp.asarray(rng.uniform(500.0, 1000.0, size=[n]), dtype=jnp.float32),
            jnp.asarray(rng.uniform(-1000.0, -500.0, size=[n]), dtype=jnp.float32),
        ),
    ):
        record(f"lax_util_logaddexp_{tag}", lax_other.logaddexp(x, y), x=x, y=y, atol=1e-5)

    sx = _sample(rng, [5], "float32", "default")
    sy = _sample(rng, [5], "float32", "default")
    sx[0], sy[0] = np.inf, np.inf
    sx[1], sy[1] = -np.inf, -np.inf
    sx[2], sy[2] = np.inf, -np.inf
    sx[3] = np.nan
    sy[4] = np.nan
    sx, sy = jnp.asarray(sx), jnp.asarray(sy)
    record("lax_util_logaddexp_specials", lax_other.logaddexp(sx, sy), x=sx, y=sy, atol=1e-5)

    # scaled_dot_validate_inputs: valid subchannel layout + upstream TypeError contracts.
    batch = int(rng.randint(2, 6))
    scale_k = int(rng.randint(1, 4))
    subchannel = int(rng.randint(2, 5))
    k = scale_k * subchannel
    batched_dims = (((1,), (1,)), ((0,), (0,)))
    plain_dims = (((1,), (1,)), ((), ()))

    def sd_aval(shape):
        return None if shape is None else core.ShapedArray(tuple(shape), np.float32)

    for tag, lhs_s, rhs_s, ls_s, rs_s, dnums, error in (
        ("valid", [batch, k], [batch, k], [batch, scale_k], [batch, scale_k], batched_dims, False),
        ("contracting_mismatch", [batch, k - 1], [batch, k], [batch, k - 1], [batch, k], batched_dims, True),
        ("rank_mismatch", [batch, k, 1], [batch, k], None, None, batched_dims, True),
        ("batch_count", [batch, k], [batch, k], [batch, scale_k], [batch, scale_k], (((1,), (1,)), ((0,), ())), True),
        ("contracting_count", [batch, k], [batch, k], [batch, scale_k], [batch, scale_k], (((0, 1), (1,)), ((), ())), True),
        ("batch_size", [batch, k], [batch + 1, k], [batch, scale_k], [batch + 1, scale_k], batched_dims, True),
        ("scale_divisibility", [batch, k + 1], [batch, k + 1], [batch, k], [batch, k], batched_dims, True),
        ("scale_ratio", [batch, k], [batch, k], [batch, k], [batch, scale_k], batched_dims, True),
        ("scale_non_contracting", [batch, k], [batch, k], [batch, scale_k], [batch + 1, scale_k], plain_dims, True),
    ):
        opts = dict(
            lhs_shape=lhs_s,
            rhs_shape=rhs_s,
            lhs_scale_shape=ls_s,
            rhs_scale_shape=rs_s,
            dimension_numbers=[[list(c) for c in dnums[0]], [list(b) for b in dnums[1]]],
        )
        call = (
            lambda lhs_s=lhs_s, rhs_s=rhs_s, ls_s=ls_s, rs_s=rs_s, dnums=dnums: _scaled_dot_validate_inputs(
                sd_aval(lhs_s),
                sd_aval(rhs_s),
                sd_aval(ls_s),
                sd_aval(rs_s),
                dimension_numbers=dnums,
                preferred_element_type=None,
            )
        )
        name = f"lax_util_scaled_dot_{tag}"
        if error:
            reject(name, call, opts)
        else:
            assert call() is None
            records[name] = dict(inputs={}, **opts)

    # jax._src.lax.utils: int_dtype_for_dim, int_dtype_for_shape, index_dtype_for_axis_size.
    small = int(rng.randint(2, 64))
    small2 = int(rng.randint(2, 64))
    i32_max = int(np.iinfo(np.int32).max)
    large = i32_max + 1
    u32_over = int(np.iinfo(np.uint32).max) + 1

    for tag, dim, signed in (
        ("small_signed", small, True),
        ("i32_max_signed", i32_max, True),
        ("large_signed", large, True),
        ("large_unsigned", large, False),
        ("u32_over_unsigned", u32_over, False),
    ):
        out = lax_utils.int_dtype_for_dim(dim, signed=signed)
        records[f"lax_util_int_dtype_dim_{tag}"] = dict(
            inputs={}, dim=dim, signed=signed, expected=out.name
        )

    for tag, shape, signed in (
        ("unsigned_within_u32", [small, large], False),
        ("signed_over_i32", [small, large], True),
        ("signed_small", [small, small2], True),
        ("unsigned_over_u32", [small, u32_over], False),
    ):
        out = lax_utils.int_dtype_for_shape(tuple(shape), signed=signed)
        records[f"lax_util_int_dtype_shape_{tag}"] = dict(
            inputs={}, shape=shape, signed=signed, expected=out.name
        )

    for tag, idx_dtype, axis_size, wrap in (
        ("signed_large_wrap", "int32", large, True),
        ("unsigned_large_wrap", "uint32", large, True),
        ("signed_small_wrap", "int32", small, True),
        ("signed_large_nowrap", "int32", large, False),
    ):
        out = lax_utils.index_dtype_for_axis_size(np.dtype(idx_dtype), axis_size, wrap)
        records[f"lax_util_index_dtype_{tag}"] = dict(
            inputs={},
            indices_dtype=idx_dtype,
            axis_size=axis_size,
            wrap_negative_indices=wrap,
            expected=out.name,
        )

    # input_dtype, _argnum_weak_type, ensure_shaped.
    aval_shape = [int(rng.randint(2, 8))]
    weak = core.ShapedArray(tuple(aval_shape), np.dtype("int32"), weak_type=True)
    strong = core.ShapedArray(tuple(aval_shape), np.dtype("int32"), weak_type=False)
    aval_specs = [
        dict(shape=list(a.shape), dtype=a.dtype.name, weak_type=bool(a.weak_type))
        for a in (weak, strong)
    ]

    for tag, out_dt in (("default", None), ("override", "float32")):
        out = lax_utils.input_dtype(weak, out_dtype=None if out_dt is None else np.dtype(out_dt))
        records[f"lax_util_input_dtype_{tag}"] = dict(
            inputs={}, aval=aval_specs[0], out_dtype=out_dt, expected=out.name
        )

    for tag, argnums in (("weak", [0]), ("strong", [1]), ("both", [0, 1])):
        out = bool(lax_utils._argnum_weak_type(*argnums)(weak, strong))
        records[f"lax_util_argnum_weak_{tag}"] = dict(
            inputs={}, argnums=argnums, avals=aval_specs, expected=out
        )

    shaped = lax_utils.ensure_shaped(weak, strong)
    assert len(shaped) == 2 and shaped[0] is weak and shaped[1] is strong
    records["lax_util_ensure_shaped_ok"] = dict(inputs={}, avals=aval_specs)
    for tag, items, specs in (
        ("token", (core.abstract_token,), ["token"]),
        ("mixed", (weak, core.abstract_token), [aval_specs[0], "token"]),
    ):
        reject(
            f"lax_util_ensure_shaped_{tag}",
            lambda items=items: lax_utils.ensure_shaped(*items),
            dict(avals=specs),
        )

    # _axis_pos on a seeded PartitionSpec.
    a0, a1, missing = rng.choice(["a", "b", "c", "x", "y", "z"], size=3, replace=False).tolist()
    pspec = P(None, (a0, a1))
    partitions = [None, [a0, a1]]
    for tag, axis in (("subaxis", a1), ("first_subaxis", a0), ("missing", missing)):
        pos = lax_utils._axis_pos(pspec, axis)
        expected = None if pos is None else [int(pos[0]), list(pos[1])]
        records[f"lax_util_axis_pos_{tag}"] = dict(
            inputs={}, partitions=partitions, axis=axis, expected=expected
        )


def _sparse_solve_cases(record, reject):
    from inspect import signature
    from jax.scipy.sparse import linalg

    rng = _rng("sparse_solve")
    defaults = {key: p.default for key, p in signature(linalg.gmres).parameters.items()
                if key in ("tol", "atol", "maxiter", "restart", "solve_method")}
    for mode in ("x32", "x64"):
        with jax.enable_x64(mode == "x64"):
            for op in ("cg", "bicgstab", "gmres"):
                solve = getattr(linalg, op)
                n = 3 if op == "gmres" else 2
                raw = jnp.asarray(rng.normal(size=(n, n)), jnp.float32)
                a = (raw.T @ raw if op == "cg" else raw) + n * jnp.eye(n, dtype=raw.dtype)
                b = a @ jnp.asarray(rng.uniform(.5, 2., n), a.dtype)
                prefix = f"sparse_{mode}_{op}_"
                base = {key: defaults[key] for key in ("tol", "atol", "maxiter")}
                def run(tag, **kwargs):
                    name = prefix + tag
                    opts = dict(base, **kwargs)
                    x, info = solve(a, b, **opts)
                    if info is not None:
                        record("info_" + name, info)
                    record(name, x, x=a, b=b, atol=1e-4,
                           options=dict(op=op, params=opts, info="info_" + name if info is not None else None,
                                        residual=op == "cg" and opts["maxiter"] is None))
                    return x

                run("solve", tol=1e-7, **({"restart": n} if op == "gmres" else {}))
                run("default")
                run("array", tol=1e-6, **({"restart": n} if op == "gmres" else {}))
                if op == "cg":
                    partial = run("partial", tol=1e-12, maxiter=1)
                    full = run("full", tol=1e-12)
                    assert not jnp.allclose(partial, full, atol=2e-4)

                def invalid(tag, matrix, rhs, **kwargs):
                    opts = dict(base, **kwargs)
                    reject(prefix + tag, lambda x, y: solve(x, y, **opts),
                           dict(op=op, params=opts), x=matrix, b=rhs)

                invalid("rhs", a, jnp.append(b, b[:1]))
                if op != "bicgstab":
                    invalid("rectangular", a[:, :-1], b)
                if op == "gmres":
                    invalid("restart", a, b, restart=0)
                    invalid("method", a, b, solve_method="other")
                    record("gmres_defaults_" + mode, jnp.asarray(min(defaults["restart"], n)),
                           options=dict(params=defaults, size=n))


def _distribution_cases(record, reject):
    # jax/tests/scipy_stats_test.py: draw parameters inside each support;
    # boundaries, poles and nonintegral counts are separate source contracts.
    from jax.scipy import special, stats

    rng = _rng("scipy_distributions")
    loc, scale, a, b = rng.uniform(1.25, 2.5, 4)
    p = rng.uniform(.25, .75)
    k = int(rng.randint(1, 4))
    midpoint = loc + scale / 2
    shifted = loc + scale
    extreme = rng.uniform(19, 22)
    with jax.enable_x64(False):
        def emit(group, ops, *args, tag="", **kwargs):
            module = special if group == "special" else getattr(stats, group)
            args = [jnp.asarray(x, dtype=jnp.float32) if np.isscalar(x) else x for x in args]
            inputs = dict(zip("xyzwv"[:len(args)], args, strict=True))
            for op in ops.split():
                name = f"dist_{group}_{op}{tag}"
                opts = dict(op=op, **kwargs)
                fun = getattr(module, op)
                if kwargs.get("exact") or "allow_singular" in kwargs or any(jnp.iscomplexobj(x) for x in args):
                    reject(name, lambda *xs: fun(*xs, **kwargs), opts, **inputs)
                else:
                    record(name, fun(*args, **kwargs), atol=2e-6,
                           options=dict(opts, rtol=2e-5), **inputs)

        for group, args in dict(
            bernoulli=(k+1, p, k), betabinom=(k, k+2, a, b, 0),
            binom=(k, k+2, p, 0), geom=(k, p, 0), nbinom=(k, a, p, 0),
            poisson=(k+1, a, 1),
        ).items():
            emit(group, "pmf logpmf", *args)
            if group in ("geom", "nbinom", "poisson"):
                emit(group, "pmf", args[0]+.5, *args[1:], tag="_fractional")
        emit("bernoulli", "cdf", 0, p)
        emit("bernoulli", "ppf", 1-p, p)
        emit("poisson", "cdf", 0, a, 0)
        for tag, offset in (("_base", 0), ("_shift", k)):
            emit("poisson", "entropy", a, offset, tag=tag)

        for group, args in dict(
            beta=(midpoint, a, b, loc, scale), cauchy=(shifted, loc, scale),
            chi2=(a, b, 0, 1), expon=(shifted, loc, scale),
            gamma=(shifted, a, loc, scale), gennorm=(a, b),
            gumbel_l=(loc, loc, scale), gumbel_r=(loc, loc, scale),
            laplace=(shifted, loc, scale), logistic=(loc, loc, scale),
            norm=(loc, loc, scale), pareto=(loc+2*scale, a, loc, scale),
            t=(loc, a, loc, scale), truncnorm=(0, -a, a, 0, 1),
            uniform=(midpoint, loc, scale), vonmises=(a, 0), wrapcauchy=(0, p),
        ).items():
            emit(group, "pdf logpdf", *args)
            if group in ("beta", "cauchy", "chi2", "expon", "gamma", "gumbel_l",
                         "gumbel_r", "norm", "pareto", "truncnorm"):
                x = {"norm": shifted, "beta": loc+scale/4}.get(group, args[0])
                emit(group, "cdf logcdf sf logsf", x, *args[1:])
            if group in ("norm", "cauchy", "logistic"):
                emit(group, "ppf isf", .5, loc, scale)
            if group in ("expon", "uniform", "gumbel_l", "gumbel_r", "pareto"):
                emit(group, "ppf", p, *args[1:])
        emit("gennorm", "cdf", 0, b)
        emit("uniform", "cdf", midpoint, loc, scale)
        emit("laplace", "cdf", loc, loc, scale)
        emit("logistic", "cdf sf", loc, loc, scale)
        emit("norm", "logcdf", -extreme, 0, 1, tag="_extreme")
        emit("norm", "logsf", extreme, 0, 1, tag="_extreme")

        alpha = jnp.asarray(rng.uniform(1, 2, 3))
        coords = jnp.asarray(rng.dirichlet(alpha))
        emit("dirichlet", "pdf logpdf", coords, alpha)
        emit("dirichlet", "pdf logpdf", coords[:-1], alpha, tag="_implicit")
        probs = jnp.asarray([p, 1-p])
        counts = jnp.asarray(rng.randint(1, 4, 2), dtype=jnp.int32)
        emit("multinomial", "pmf", counts, counts.sum(), probs)
        emit("multinomial", "logpmf", counts, counts.sum()+1, probs)
        origin = jnp.zeros_like(probs)
        cov = jnp.eye(origin.size)
        emit("multivariate_normal", "pdf logpdf", origin, origin, cov)
        for flag in (False, True):
            emit("multivariate_normal", "logpdf", origin, origin, cov,
                 tag=f"_{flag}", allow_singular=flag)

        for op, values in dict(
            logit=[0, 1], expit=[-extreme**3], ndtr=[0], ndtri=[1], log_ndtr=[-extreme],
            erf=[0], erfc=[0], erfinv=[-1], gamma=[k+2, 0., -0., -1, -2, -3, -.5, jnp.int32(k+2)],
            gammaln=[k+2], digamma=[1], entr=[-a, 0, p, jnp.int32(-k)],
        ).items():
            for i, x in enumerate(values):
                emit("special", op, x, tag=f"_{i}")
        emit("special", "beta betaln", a, b)
        emit("special", "betainc", a, b, p)
        emit("special", "gammainc gammaincc", a, a)
        for i, (x, y) in enumerate([(-.5, 1), (1, -1.5), (-0., k+1), (-1, k+.5)]):
            emit("special", "beta", x, y, tag=f"_edge{i}")
        for i, x in enumerate([np.inf, a]):
            emit("special", "betaln", x, np.inf, tag=f"_inf{i}")
        for i, (x, y) in enumerate([(0, -a), (0, np.nan), (jnp.int32(0), np.nan)]):
            emit("special", "xlogy xlog1py", x, y, tag=f"_{i}")
        for i, x in enumerate([-k, k+1, -.5, 0]):
            emit("special", "factorial", x, exact=x == 0, tag=f"_{i}")
        for i, (n, r) in enumerate([(k, k+1), (np.nan, k), (k, np.nan)]):
            emit("special", "comb", n, r, repetition=False, tag=f"_{i}")
        emit("special", "comb", k, k+1, repetition=True, tag="_repeat")
        for i, (n, r) in enumerate([(0, 0), (0, 1), (1, k+1), (k+1, k), (-k, 0)]):
            emit("special", "comb", jnp.int32(n), jnp.int32(r), repetition=True, tag=f"_int{i}")
        z = jnp.asarray([complex(a, b)])
        emit("special", "beta betaln", z, a, tag="_complex")
        emit("special", "entr", z, tag="_complex")

    data, points = jnp.array([-a, a]), jnp.array([-shifted, shifted])
    kde = stats.gaussian_kde(data)
    record("kde_pdf", kde.pdf(points), x=data, points=points, atol=1e-12)
    bounds = jnp.array([-jnp.inf, data.mean()])
    record("kde_box", kde.integrate_box_1d(*bounds), x=data, bounds=bounds, atol=1e-10)
    for op in ("xlogy", "xlog1py", "kl_div"):
        pairs = [(0., np.nan)]
        if op == "kl_div":
            pairs += [(np.nan, a), (0., 0.), (0., b), (a, 0.), (-a, b), (b, b),
                      (1. + 2.**-int(rng.randint(29, 32)), 1.)]
        for i, pair in enumerate(pairs):
            x, y = map(jnp.float64, pair)
            tol = dict(atol=0., options=dict(rtol=1e-8)) if x > y > 0 else {}
            record(f"helper_{op}_{i}", getattr(special, op)(x, y), x=x, y=y, **tol)


def _stats_core_cases(record, reject):
    from jax.scipy import stats

    rng = _rng("scipy_stats_core")
    n = int(rng.randint(4, 7))
    distinct = rng.choice(np.arange(-20, 21), size=n, replace=False).astype(np.float32)
    ordered = np.sort(distinct[:4])
    x = jnp.asarray(distinct[:3], dtype=jnp.float32)
    tied = jnp.asarray(
        rng.permutation([ordered[0], ordered[1], ordered[1], ordered[2]]), dtype=jnp.float32
    )
    with_nan = jnp.asarray(_sample(rng, [n], "float32", "nan_middle"))
    matrix = jnp.asarray(_sample(rng, [2, n], "float32", "default"))
    sem_int = jnp.asarray(rng.randint(-10, 11, size=n), dtype=jnp.int32)

    pool = rng.choice(np.arange(-10, 11), size=4, replace=False).astype(np.float32)
    x_mode = jnp.asarray(rng.permutation(np.repeat(pool, [2, 2, 2, 3])), dtype=jnp.float32)
    tied_mode = jnp.asarray(rng.permutation(np.repeat(pool[:3], [2, 2, 1])), dtype=jnp.float32)
    mat_mode = jnp.asarray(
        [rng.permutation([pool[0], pool[1], pool[1]]), np.repeat(pool[2], 3)], dtype=jnp.float32
    )
    nan_mode = jnp.asarray(rng.permutation([pool[0], np.nan, np.nan]), dtype=jnp.float32)
    lanes = jnp.asarray([[pool[1], pool[2]], [pool[0], pool[2]], [pool[1], pool[0]]], jnp.int32)
    nan_lane = jnp.stack([x, x[::-1]]).at[0, 1].set(jnp.nan)

    for mode in ("x32", "x64"):
        with jax.enable_x64(mode == "x64"):
            for key, a, method, axis in (
                ("basic", x, "average", None),
                *((f"tied_{m}", tied, m, None) for m in ("average", "min", "max", "dense", "ordinal")),
                ("nan", with_nan, "average", None),
                ("axis", matrix, "average", 1),
                ("int", sem_int, "average", None),
                ("nan_lane", nan_lane, "average", -1),
                *((f"lanes_{m}_{axis}", lanes, m, axis) for axis in (0, -2)
                  for m in ("average", "ordinal", "dense", "max", "min")),
            ):
                opts = dict(method=method, axis=axis)
                record(f"stats_rankdata_{mode}_{key}", stats.rankdata(a, **opts), x=a, options=opts)
            opts = dict(method="bogus", axis=None)
            reject(
                f"stats_rankdata_{mode}_bad_method",
                lambda a, o=opts: stats.rankdata(a, **o),
                opts,
                x=x,
            )

            reject(f"stats_rankdata_{mode}_scalar_axis", lambda a: stats.rankdata(a, axis=0),
                   dict(method="average", axis=0), x=x[0])
            for key, a, axis, keepdims in (
                ("empty", lanes[:, :0], -1, True),
                ("nan_tie", x.at[0].set(jnp.nan), None, False),
                ("int_keep", jnp.tile(lanes[:, 0][:2], (2, 1)), None, True),
                ("flat_nan", nan_mode, None, False),
                ("flat_tied", tied, None, False),
                ("vec", x_mode, 0, False),
                ("tie", tied_mode, 0, False),
                ("rows", mat_mode, 1, False),
                ("rows_keep", mat_mode, 1, True),
                ("flat", mat_mode, None, False),
                ("flat_keep", mat_mode, None, True),
                ("scalar", x_mode[0], 0, False),
                ("nan", nan_mode, 0, False),
                ("int", x_mode.astype(jnp.int32), 0, False),
            ):
                opts = dict(axis=axis, nan_policy="propagate", keepdims=keepdims)
                out = stats.mode(a, **opts)
                name = f"stats_mode_{mode}_{key}"
                count = f"count_{name}"
                record(name, out.mode, x=a, options=dict(opts, count=count))
                record(count, out.count)
            for key, a, axis, policy in (
                ("bad_axis", mat_mode, 2, "propagate"),
                ("omit", x_mode, 0, "omit"),
                *((f"scalar_{policy}", x[0], -2, policy)
                  for policy in ("propagate", "bad", "omit", "raise")),
            ):
                opts = dict(axis=axis, nan_policy=policy, keepdims=False)
                reject(
                    f"stats_mode_{mode}_{key}",
                    lambda a, o=opts: stats.mode(a, **o),
                    opts,
                    x=a,
                )

    sem_vec = jnp.asarray(_sample(rng, [n + 3], "float32", "default"))
    sem_rows = jnp.asarray(_sample(rng, [2, n], "float32", "default"))
    sem_f64 = jnp.asarray(_sample(rng, [n], "float64", "default"))
    with jax.enable_x64(False):
        for key, a, axis, policy, keepdims in (
            ("full", sem_vec, None, "propagate", False),
            ("rows", sem_rows, 1, "propagate", False),
            ("rows_keep", sem_rows, 1, "propagate", True),
            ("nan_propagate", with_nan, None, "propagate", False),
            ("nan_omit", with_nan, None, "omit", False),
            ("int", sem_int, None, "propagate", False),
        ):
            opts = dict(axis=axis, ddof=1, nan_policy=policy, keepdims=keepdims)
            record("stats_sem_" + key, stats.sem(a, **opts), x=a, options=opts, atol=1e-5)
        for key, a, ddof, policy in (
            ("zero_df", x[:2], 2, "propagate"),
            ("omit_zero_df", nan_lane[0], 2, "omit"),
            ("negative_df", jnp.repeat(sem_int[:1], 2), 3, "propagate"),
            ("all_nan", jnp.full_like(x, jnp.nan), 1, "omit"),
        ):
            opts = dict(axis=None, ddof=ddof, nan_policy=policy, keepdims=False)
            record("stats_sem_" + key, stats.sem(a, **opts), x=a, options=opts)
        for policy in ("propagate", "omit"):
            opts = dict(axis=None, ddof=1, nan_policy=policy, keepdims=False)
            record("stats_sem_pair_" + policy, stats.sem(nan_lane[0], **opts),
                   x=nan_lane[0], options=dict(opts, rtol=2e-5), atol=2e-6)
    opts = dict(axis=None, ddof=1, nan_policy="propagate", keepdims=False)
    record("stats_sem_f64", stats.sem(sem_f64, **opts), x=sem_f64, options=opts, atol=1e-12)
    opts = dict(axis=None, ddof=1, nan_policy="raise", keepdims=False)
    reject("stats_sem_raise", lambda a, o=opts: stats.sem(a, **o), opts, x=sem_rows)


def _hijax_cases(record, reject):
    from jax._src.numpy import hijax, util

    rng = _rng("hijax")
    n, m = rng.randint(2, 6, 2).tolist()
    def sample(*shape):
        return jnp.asarray(_sample(rng, shape, "float32", "default"))

    for batch, side, invalid in ((0, "left", "middle"), (1, "right", "bad")):
        prefix = "batched_" if batch else ""
        shape = (n,) if batch else ()
        x = jnp.sort(sample(*shape, m))
        q = sample(*shape, 1 if batch else n)
        opts = dict(dimension=batch, batch_dims=batch, method="scan")
        def search(x, q, side):
            return hijax.SearchSorted(jax.typeof(x), jax.typeof(q), side=side,
                                      out_dtype=np.dtype("int32"), **opts)
        search_spec = search(x, q, side)
        result = jax.vmap(lambda a,b: jnp.searchsorted(a,b,side=side))(x,q) if batch else jnp.searchsorted(x,q,side=side)
        assert result.shape == search_spec.out_aval.shape
        record(prefix+"search", result, x=x, query=q, options=dict(opts, side=side))
        reject(prefix+"bad_side", lambda: search(x,q,invalid), dict(side=invalid))

        a = sample(n,m).at[:, 1:].set(0)
        fill = jnp.int32(-rng.randint(1, 9))
        axes = tuple(range(-a.ndim, 0)) if batch else None
        normalized = util.canonicalize_axis_tuple(axes, a.ndim) if batch else tuple(range(a.ndim))
        size = n + 2 - batch
        def nonzero(axes, *fills):
            return hijax.Nonzero(jax.typeof(a), *fills, size=size, axes=axes, out_dtype=fill.dtype)
        nz = nonzero(normalized, *(jax.typeof(fill) for _ in normalized))
        record(prefix+"nonzero", jnp.nonzero(a, size=size, fill_value=fill)[0], x=a, fill=fill,
               options=dict(size=size, axes=axes, normalized=nz.params["axes"]))
        if not batch:
            duplicate = (normalized[0],)*2
            reject("duplicate_axes", lambda: nonzero(duplicate), dict(axes=duplicate))

        subs = "ij,jk->ik" if batch else "ij, jk -> ik"
        left, right = (jnp.asarray(rng.randint(-8, 9, shape), dtype=jnp.float64)
                       for shape in ((n,m), (m,n)))
        eq = hijax.Einsum(jax.typeof(left), jax.typeof(right), subscripts=subs)
        record(prefix+"einsum", jnp.einsum(subs, left, right), x=left, y=right,
               options=dict(subscripts=subs, normalized=eq.subscripts))

    coeff = jnp.asarray(rng.randint(-8, 9, 2), dtype=jnp.float64)
    point = float(rng.randint(1, 8))
    record("polyval", jnp.polyval(coeff, point), x=coeff, options=dict(point=point))
    x = sample(m)
    record("add_zeros", jnp.add(x, jnp.zeros_like(x)), x=x,
           options=dict(nin=jnp.add.nin, nout=jnp.add.nout, nargs=jnp.add.nargs))
    for mode in ("x32", "x64"):
        with jax.enable_x64(mode == "x64"):
            record("blackman_"+mode, jnp.blackman(n+m), options=dict(length=n+m), atol=1e-6)


def _creation_index_cases(record, reject):
    """Array creation, spacing and update contracts of jax.numpy (issue #1025)."""
    rng = _rng("creation_index")
    n, m = rng.randint(2, 5, 2).tolist()
    fill = float(rng.randint(1, 4)) + 0.75
    with jax.enable_x64(False):
        # lax_numpy_test.py::testZerosOnes: shape and dtype are the whole contract
        # of `zeros`/`ones` and their `_like` forms, while `empty` leaves buffer
        # contents backend-defined. testFullLike pins the cast of `fill_value`.
        for key, shape in (("scalar", ()), ("matrix", (n, m)), ("empty", (n, 0, m))):
            opts = dict(shape=list(shape))
            for name in ("bool", "int8", "int16", "int32", "uint8", "uint16",
                         "uint32", "float32", "complex64"):
                dtype = np.dtype(name)
                proto = jnp.zeros(shape, dtype)
                tail = f"{key}_{name}"
                record(f"creation_zeros_{tail}", jnp.zeros(shape, dtype), options=opts)
                record(f"creation_ones_{tail}", jnp.ones(shape, dtype), options=opts)
                record(f"creation_like_zeros_{tail}", jnp.zeros_like(proto), x=proto)
                record(f"creation_like_ones_{tail}", jnp.ones_like(proto), x=proto)
                record(f"creation_like_full_{tail}", jnp.full_like(proto, fill), x=proto,
                       options=dict(fill=fill))
        # testZerosOnesLike: an explicit dtype retypes the prototype, so the
        # request is recorded next to the call instead of being read back from the
        # golden output.
        proto = jnp.zeros((n, m), np.dtype("int32"))
        record("creation_like_ones_override_bool", jnp.ones_like(proto, dtype=bool), x=proto,
               options=dict(dtype_override="bool"))
        record("creation_like_zeros_override_float32", jnp.zeros_like(proto, dtype=np.float32),
               x=proto, options=dict(dtype_override="float32"))
        for name in ("bool", "int32", "uint8", "float32", "complex64"):
            size = int(rng.randint(2, 5))
            record(f"creation_identity_{name}", jnp.identity(size, np.dtype(name)),
                   options=dict(n=size))

        span = int(rng.randint(1, 3))
        div = 1 << span
        lo = int(rng.randint(1, 4))
        hi = lo + div

        def arange(tag, start, stop, step):
            opts = dict(start=float(start), stop=float(stop), step=float(step))
            record(f"creation_arange_{tag}", jnp.arange(**opts), options=opts)

        # testArangeRandomValues: forward, reversed, stepped and sign-mismatched
        # ranges over exactly representable integers.
        arange("forward", lo, hi, 1)
        arange("reversed", hi, lo - 1, -1)
        arange("step", lo, hi + div, 2)
        arange("empty", hi, lo - 1, 1)
        arange("single", lo, lo + 1, 1)

        def spacing(family, tag, op, *, dtype=None, **kwargs):
            options = dict(kwargs) if dtype is None else dict(kwargs, dtype_override=dtype)
            record(f"creation_{family}_{tag}", op(dtype=dtype, **kwargs), options=options)

        # testLinspace: `_linspace` interpolates `start*(1-t) + (stop/div)*t` in the
        # computation dtype, so integral bounds with a power-of-two `div` keep every
        # float32 sample exact and no tolerance is recorded.
        spacing("linspace", "endpoint", jnp.linspace, start=float(lo), stop=float(hi),
                num=2 * div + 1, endpoint=True)
        spacing("linspace", "open", jnp.linspace, start=float(lo), stop=float(hi),
                num=2 * div, endpoint=False)
        spacing("linspace", "singleton", jnp.linspace, start=float(lo), stop=float(hi),
                num=1, endpoint=True)
        spacing("linspace", "singleton_open", jnp.linspace, start=float(lo), stop=float(hi),
                num=1, endpoint=False)
        spacing("linspace", "empty", jnp.linspace, start=float(lo), stop=float(hi),
                num=0, endpoint=True)
        spacing("linspace", "empty_open", jnp.linspace, start=float(lo), stop=float(hi),
                num=0, endpoint=False)
        # testLinspaceInteger: the computation dtype floors before the cast, so the
        # half-integral grid pins the rounding direction.
        spacing("linspace", "integer", jnp.linspace, start=0., stop=float(div),
                num=2 * div + 1, endpoint=True, dtype="int32")

        # testLogspace: the exponents come from `linspace` and are raised to `base`,
        # so integral exponents over an exactly representable base are the only
        # tolerance-free goldens.
        first = int(rng.randint(0, 2))
        gap = int(rng.randint(1, 3))
        spacing("logspace", "base_two", jnp.logspace, start=float(first),
                stop=float(first + 2 * gap), num=3, base=2., endpoint=True)
        spacing("logspace", "decades", jnp.logspace, start=0., stop=float(gap),
                num=gap + 1, base=10., endpoint=True)
        # `endpoint=False` divides the span by `num` rather than `num - 1`, so a
        # power-of-two sample count of at least four keeps the exponents integral,
        # leaves interior samples, and lands the excluded `stop` bound on a
        # representable power of two.
        samples = 1 << int(rng.randint(2, 4))
        spacing("logspace", "base_two_open", jnp.logspace, start=float(first),
                stop=float(first + gap * samples), num=samples, base=2., endpoint=False)
        # testGeomspace: sign handling, including the real-dtype all-NaN interior of
        # opposite signs, again restricted to exact powers of ten.
        power = gap + 1
        spacing("geomspace", "positive", jnp.geomspace, start=1., stop=10. ** power,
                num=power + 1, endpoint=True)
        spacing("geomspace", "negative", jnp.geomspace, start=-1., stop=-(10. ** power),
                num=power + 1, endpoint=True)
        # Opposite signs: `sign(start)` is fixed for the whole result and
        # `log10(stop/sign)` is NaN, so every sample is NaN. The magnitude is one of
        # the exact powers of ten above and `num >= 3` keeps a sample strictly
        # between the two endpoints, which `num == 2` does not.
        magnitude = 10. ** int(rng.randint(0, power + 1))
        spacing("geomspace", "opposite_signs", jnp.geomspace, start=magnitude,
                stop=-magnitude, num=int(rng.randint(3, 6)), endpoint=True)

        # testPut/testPlace: unique in-bounds targets only, because a repeated
        # index keeps an implementation-defined winner in both libraries.
        size = int(rng.randint(4, 9))
        base = jnp.asarray(rng.randint(-9, 10, size), dtype=jnp.int32)
        picks = [int(i) for i in rng.permutation(size)]

        def values(count):
            return jnp.asarray(rng.randint(-9, 10, count), dtype=jnp.int32)

        def put(tag, a, ind, v, mode=None, error=False):
            targets = jnp.asarray(ind, dtype=jnp.int32)

            def op(a, v):
                return jnp.put(a, targets, v, mode=mode, inplace=False)

            options = dict(indices=[int(i) for i in ind], mode=mode)
            if error:
                reject(f"update_put_{tag}", op, options, x=a, v=v)
            else:
                record(f"update_put_{tag}", op(a, v), x=a, v=v, options=options)

        put("unique", base, picks[:3], values(3))
        put("tiles_values", base, picks, values(2))
        put("drops_values", base, picks[:2], values(4))
        # The default mode runs `unravel_index`, which clips out-of-bound flats.
        put("clips_default", base, [size + int(rng.randint(1, 3))], values(1))
        put("clip", base, [size + int(rng.randint(1, 3)), -int(rng.randint(1, size))],
            values(2), mode="clip")
        # `wrap` folds both out-of-bound ends onto in-bounds positions that stay
        # distinct by construction.
        folded = int(rng.randint(1, 3))
        wrapped = int(rng.choice([i for i in range(size) if i != folded]))
        put("wrap", base, [size + folded, wrapped - size], values(2), mode="wrap")
        grid_rows, grid_cols = (int(v) for v in rng.randint(3, 5, 2))
        grid = jnp.asarray(rng.randint(-9, 10, (grid_rows, grid_cols)), dtype=jnp.int32)
        put("flattens", grid, [int(i) for i in rng.permutation(grid.size)[:3]], values(3))
        # Empty operands return the input before `mode` is validated, so an empty
        # value array returns `base` unchanged under `raise` and under a bad mode,
        # while a non-empty update with either mode is rejected below.
        put("empty_values", base, picks[:2], values(0), mode="raise")
        put("empty_values_bad_mode", base, picks[:2], values(0), mode="bogus")
        put("empty_indices", base, [], values(3))
        put("empty_array", base[:0], picks[:2], values(2))
        put("bad_mode", base, picks[:2], values(2), mode="bogus", error=True)
        put("raise_mode", base, picks[:2], values(2), mode="raise", error=True)

        mask = jnp.zeros(size, dtype=bool).at[jnp.asarray(picks[:3], dtype=jnp.int32)].set(True)

        def place(tag, a, m, v, error=False):
            def op(a, m, v):
                return jnp.place(a, m, v, inplace=False)

            if error:
                reject(f"update_place_{tag}", op, {}, x=a, mask=m, v=v)
            else:
                record(f"update_place_{tag}", op(a, m, v), x=a, mask=m, v=v)

        place("repeats_values", base, mask, values(2))
        place("truncates_values", base, mask, values(5))
        place("scalar_value", base, mask, jnp.asarray(rng.randint(-9, 10), dtype=jnp.int32))
        place("integer_mask", base, mask.astype(jnp.int32), values(2))
        place("empty_array", base[:0], mask[:0], values(2))
        place("mask_size", base, mask[:-1], values(2), error=True)
        place("empty_values", base, mask, values(0), error=True)
        place("size_before_values", base, mask[:-1], values(0), error=True)

        # testPutAlongAxis: rows and columns broadcast, the indexed axis is
        # parametric and `values` only has to be broadcastable to `indices`.
        def along(tag, a, ind, v, axis, error=False):
            def op(a, ind, v):
                return jnp.put_along_axis(a, ind, v, axis=axis, inplace=False)

            options = dict(axis=axis)
            if error:
                reject(f"update_along_axis_{tag}", op, options, x=a, indices=ind, v=v)
            else:
                record(f"update_along_axis_{tag}", op(a, ind, v), x=a, indices=ind, v=v,
                       options=options)

        # Every row targets a distinct subset of its own columns, taken from a
        # permutation so no column is written twice; `grid_cols >= 3` keeps at least
        # two distinct targets per row and leaves the rest untouched.
        width = grid_cols - 1
        rows = jnp.asarray([rng.permutation(grid_cols)[:width] for _ in range(grid_rows)],
                           dtype=jnp.int32)
        row_values = values(grid_rows).reshape(grid_rows, 1)
        along("row_broadcast", grid, rows, row_values, 1)
        along("negative_axis", grid, rows, row_values, -1)
        columns = jnp.asarray(np.stack([rng.permutation(grid_rows) for _ in range(grid_cols)],
                                      axis=1), dtype=jnp.int32)
        along("column_axis", grid, columns, values(grid_cols).reshape(1, grid_cols), 0)
        length = int(rng.randint(3, 6))
        vector = values(length)
        scatter = [int(i) for i in rng.permutation(length)[:2]]
        targets = jnp.asarray([scatter[0] - length, scatter[1]], dtype=jnp.int32)
        along("scalar_values", vector, targets,
              jnp.asarray(rng.randint(-9, 10), dtype=jnp.int32), 0)
        along("row_values", vector, targets, values(1), 0)
        along("unbroadcastable", vector, jnp.asarray(scatter, dtype=jnp.int32), values(3), 0,
              error=True)
        along("rank_mismatch", grid, jnp.asarray(scatter, dtype=jnp.int32), values(2), 0,
              error=True)


def _tensor_contractions_cases(record, reject):
    """Tensor contraction, einsum and numpy.linalg contracts (issue #1025)."""
    la = jnp.linalg
    rng = _rng("tensor_contractions")
    n = int(rng.randint(2, 5))
    m = n + 1
    b = int(rng.randint(2, 4))

    def dyadic(*shape):
        return rng.randint(-4, 5, shape) / 2.0

    # Reuse the `numpy_extras_einsum_{mode}_` group exercised by tests/numpy_extras_test.rs.
    for mode in ("x32", "x64"):
        with jax.enable_x64(mode == "x64"):
            rect_e = jnp.asarray(dyadic(n, m))
            sq_e = jnp.asarray(dyadic(n, n))
            vec_e = jnp.asarray(dyadic(n))
            sc_e = jnp.asarray(dyadic())
            col_e = jnp.asarray(dyadic(n, 1))
            row_e = jnp.asarray(dyadic(1, m))
            for tag, subs, args in (
                ("transpose", "ij->ji", (rect_e,)),
                ("ellipsis", "...i,i->...", (sq_e, vec_e)),
                ("diagonal", "ii->i", (sq_e,)),
                ("implicit_trace", "ii", (sq_e,)),
                ("scalar_identity", "", (sc_e,)),
                ("broadcast_named", "ij,ij->ij", (col_e, row_e)),
            ):
                inputs = dict(zip(("x", "y"), args))
                record(
                    f"numpy_extras_einsum_{mode}_{tag}",
                    jnp.einsum(subs, *args),
                    options=dict(subscripts=subs),
                    **inputs,
                )

    with jax.enable_x64(False):
        def f32(*shape):
            return jnp.asarray(dyadic(*shape), dtype=jnp.float32)

        scalar = f32()
        vector = f32(n)
        vector2 = f32(n)
        short = f32(1)
        matrix = f32(n, n)
        matrix2 = f32(n, n)
        flat = f32(n * n)
        bx = f32(b, 1, n)
        by = f32(b, n, 1)
        empty_l = jnp.zeros((n, 0), dtype=jnp.float32)
        empty_r = jnp.zeros((0, m), dtype=jnp.float32)

        # Tensor contractions (dyadic float32 keeps every contraction exact).
        record("tc_dot_scalar_left", jnp.dot(scalar, matrix), x=scalar, y=matrix)
        record("tc_dot_scalar_right", jnp.dot(vector, scalar), x=vector, y=scalar)
        record("tc_dot_stacks_batch", jnp.dot(bx, by), x=bx, y=by)
        record("tc_matmul_batch", jnp.matmul(bx, by), x=bx, y=by)
        record("tc_matmul_broadcast_batch", jnp.matmul(matrix, by), x=matrix, y=by)
        record("tc_matmul_vec_vec", jnp.matmul(vector, vector2), x=vector, y=vector2)
        record("tc_matmul_vec_mat", jnp.matmul(vector, matrix), x=vector, y=matrix)
        record("tc_matmul_mat_vec", jnp.matmul(matrix, vector), x=matrix, y=vector)
        record("tc_matmul_empty_contract", jnp.matmul(empty_l, empty_r), x=empty_l, y=empty_r)
        reject("tc_matmul_scalar_left", jnp.matmul, {}, x=scalar, y=vector)
        reject("tc_matmul_scalar_right", jnp.matmul, {}, x=vector, y=scalar)
        record("tc_outer_flatten", jnp.outer(matrix, scalar), x=matrix, y=scalar)
        record("tc_inner_last_axes", jnp.inner(matrix, matrix2), x=matrix, y=matrix2)
        record("tc_vdot_unequal_ranks", jnp.vdot(matrix, flat), x=matrix, y=flat)
        record("tc_vecdot_broadcast", jnp.vecdot(matrix, vector), x=matrix, y=vector)
        reject("tc_vecdot_mismatch", jnp.vecdot, {}, x=vector, y=short)
        record("tc_linalg_vecdot_rows", la.vecdot(matrix, matrix2), x=matrix, y=matrix2)
        cvec = jnp.asarray(
            rng.choice([-1, 1], n) * rng.randint(1, 5, n)
            + 1j * (rng.choice([-1, 1], n) * rng.randint(1, 5, n)),
            dtype=jnp.complex64,
        )
        record("tc_linalg_vecdot_complex", la.vecdot(cvec, cvec), x=cvec, y=cvec)
        record("tc_kron_prepend", jnp.kron(vector, matrix), x=vector, y=matrix)
        record("tc_kron_scalar", jnp.kron(scalar, vector), x=scalar, y=vector)
        for tag, a_op, b_op, ax_a, ax_b, err in (
            ("order", matrix, matrix2, [0, 1], [1, 0], False),
            ("empty", vector, vector2, [], [], False),
            ("mismatch", matrix, matrix2, [0, 1], [0], True),
        ):
            opts = dict(axes_a=ax_a, axes_b=ax_b)
            fn = lambda a, b, aa=tuple(ax_a), ab=tuple(ax_b): jnp.tensordot(a, b, axes=(aa, ab))
            if err:
                reject(f"tc_tensordot_{tag}", fn, opts, x=a_op, y=b_op)
            else:
                record(f"tc_tensordot_{tag}", fn(a_op, b_op), x=a_op, y=b_op, options=opts)

        # numpy.linalg submodule cases.
        batch = f32(b, n, n)
        # Rectangular matrix with seeded positive integer singular values and a zero row
        # so spectral/least-singular/nuclear/min-row norms and SVD stay exact.
        s_vals = np.sort(rng.choice(np.arange(1, 9), size=2, replace=False)).astype(np.float32)
        rect_np = np.zeros((3, 2), dtype=np.float32)
        rect_np[0, 0], rect_np[1, 1] = s_vals[0], s_vals[1]
        rect = jnp.asarray(rect_np)
        # Diagonally dominant rectangular matrix keeps Householder QR factors well-conditioned.
        qr_rect = f32(m, n) + jnp.eye(m, n, dtype=jnp.float32) * 4.0

        record("nl_trace_batch", la.trace(batch), x=batch)
        for tag, offset in (("pos", 1), ("neg", -1)):
            record(
                f"nl_diagonal_{tag}",
                la.diagonal(batch, offset=offset),
                x=batch,
                options=dict(offset=offset),
            )
        reject("nl_diagonal_vec_error", lambda a: la.diagonal(a, offset=0), dict(offset=0), x=vector)
        record("nl_matrix_transpose_batch", la.matrix_transpose(batch), x=batch)
        reject("nl_matrix_transpose_rank_error", la.matrix_transpose, {}, x=vector)
        reject("nl_outer_rank_error", la.outer, {}, x=matrix, y=vector)

        record("nl_matrix_power_zero", la.matrix_power(batch, 0), x=batch, options=dict(n=0))
        # Seeded unit upper-triangular matrix has exact inverse and powers in float32.
        shear = float(int(rng.choice([-1, 1])) * int(rng.randint(1, 4)))
        unimodular = jnp.asarray([[1.0, shear], [0.0, 1.0]], dtype=jnp.float32)
        for exp in (-5, -2, -1, 1, 2, 5):
            tag = f"neg{abs(exp)}" if exp < 0 else f"pos{exp}"
            record(
                f"nl_matrix_power_{tag}",
                la.matrix_power(unimodular, exp),
                x=unimodular,
                options=dict(n=exp),
            )
        cmat = jnp.asarray(
            [[complex(0.0, float(int(rng.choice([-1, 1])) * int(rng.randint(1, 5))))]],
            dtype=jnp.complex64,
        )
        record("nl_matrix_power_complex", la.matrix_power(cmat, 2), x=cmat, options=dict(n=2))
        reject("nl_matrix_power_rank_error", lambda a: la.matrix_power(a, 0), dict(n=0), x=vector)
        reject("nl_matrix_power_square_error", lambda a: la.matrix_power(a, 1), dict(n=1), x=rect)

        scale_c = int(rng.randint(1, 5))
        c_pyth = jnp.asarray([[complex(3 * scale_c, 4 * scale_c)]], dtype=jnp.complex64)
        record(
            "nl_norm_complex",
            la.norm(c_pyth),
            x=c_pyth,
            options=dict(ord=None, axis=None, keepdims=False),
        )
        scale_i = int(rng.randint(1, 5))
        i_pyth = jnp.asarray([3 * scale_i, 4 * scale_i], dtype=jnp.int32)
        record(
            "nl_norm_int32",
            la.norm(i_pyth),
            x=i_pyth,
            options=dict(ord=None, axis=None, keepdims=False),
        )
        for tag, py_ord, rust_ord in (("one", 1, "1"), ("inf", np.inf, "inf")):
            record(
                f"nl_norm_mat_{tag}",
                la.norm(matrix, ord=py_ord, keepdims=True),
                x=matrix,
                options=dict(ord=rust_ord, axis=None, keepdims=True),
            )
        for tag, py_ord, rust_ord in (
            ("spectral", 2, "2"),
            ("least_singular", -2, "-2"),
            ("nuclear", "nuc", "nuc"),
            ("min_col", -1, "-1"),
            ("min_row", -np.inf, "-inf"),
        ):
            record(
                f"nl_norm_rect_{tag}",
                la.norm(rect, ord=py_ord, axis=(0, 1), keepdims=False),
                x=rect,
                options=dict(ord=rust_ord, axis=[0, 1], keepdims=False),
            )
        reject(
            "nl_norm_invalid_order",
            lambda a: la.norm(a, ord="bad", axis=None, keepdims=False),
            dict(ord="bad", axis=None, keepdims=False),
            x=matrix,
        )

        # Asymmetric matrices whose symmetric part (A + A^T)/2 is exact SPD / symmetric.
        l00, l11 = (int(v) for v in rng.randint(1, 5, size=2))
        l10 = int(rng.choice([-1, 1])) * int(rng.randint(1, 4))
        skew_c = int(rng.choice([-1, 1])) * int(rng.randint(1, 5))
        spd_off = l00 * l10
        chol_asym = jnp.asarray(
            [[l00 * l00, spd_off + skew_c], [spd_off - skew_c, l10 * l10 + l11 * l11]],
            dtype=jnp.float32,
        )
        record("nl_cholesky_symmetrizes", la.cholesky(chol_asym), x=chol_asym)

        diag_e = int(rng.randint(2, 7))
        off_e = int(rng.randint(1, 4))
        skew_e = int(rng.choice([-1, 1])) * int(rng.randint(1, 4))
        eigh_asym = jnp.asarray(
            [[diag_e, off_e + skew_e], [off_e - skew_e, diag_e]],
            dtype=jnp.float32,
        )
        record("nl_eigvalsh_symmetrizes", la.eigvalsh(eigh_asym), x=eigh_asym, atol=1e-5)

        reject("nl_inv_shape_error", la.inv, {}, x=rect)
        reject("nl_cholesky_shape_error", la.cholesky, {}, x=rect)
        reject("nl_eigh_shape_error", la.eigh, {}, x=rect)

        unit_imag = jnp.asarray(
            [[complex(0.0, float(rng.choice([-1, 1])))]],
            dtype=jnp.complex64,
        )
        sign_c, log_c = la.slogdet(unit_imag)
        record(
            "nl_slogdet_complex",
            sign_c,
            x=unit_imag,
            options=dict(second="nl_slogdet_complex_log"),
        )
        record("nl_slogdet_complex_log", log_c)

        exp_big = int(rng.randint(18, 22))
        big_diag = jnp.diag(
            jnp.asarray(
                rng.choice([-1.0, 1.0], size=3)
                * rng.choice([1.0, 2.0, 4.0], size=3)
                * (10.0 ** exp_big),
                dtype=jnp.float32,
            )
        )
        sign_b, log_b = la.slogdet(big_diag)
        record(
            "nl_slogdet_large",
            sign_b,
            x=big_diag,
            options=dict(second="nl_slogdet_large_log"),
        )
        record("nl_slogdet_large_log", log_b, atol=1e-4)

        reject("nl_solve_vec_lhs", la.solve, {}, x=vector, y=vector2)
        legacy_a = f32(n + 1, n, n)
        legacy_b = f32(n + 1, n)
        reject("nl_solve_legacy_batched", la.solve, {}, x=legacy_a, y=legacy_b)
        scales = (2.0 ** rng.randint(0, 3, size=b)).astype(np.float32)
        lhs_solve = jnp.asarray(scales[:, None, None] * np.eye(n, dtype=np.float32))
        record(
            "nl_solve_broadcast_shared_vec",
            la.solve(lhs_solve, vector),
            x=lhs_solve,
            y=vector,
        )

        # QR tuple outputs: record both factors so values, shapes and dtypes are verified.
        qr_rtol = float(qr_rect.shape[-1] * np.finfo(np.float32).eps)
        q_full, r_full = la.qr(qr_rect, mode="full")
        record(
            "nl_qr_full",
            q_full,
            x=qr_rect,
            atol=1e-6,
            options=dict(mode="full", second="nl_qr_full_r", rtol=qr_rtol),
        )
        record("nl_qr_full_r", r_full, atol=1e-6, options=dict(rtol=qr_rtol))

        h_raw, tau_raw = la.qr(qr_rect, mode="raw")
        record(
            "nl_qr_raw",
            h_raw,
            x=qr_rect,
            atol=1e-6,
            options=dict(mode="raw", second="nl_qr_raw_tau", rtol=qr_rtol),
        )
        record("nl_qr_raw_tau", tau_raw, atol=1e-6, options=dict(rtol=qr_rtol))

        reject(
            "nl_qr_invalid_mode",
            lambda a: la.qr(a, mode="economic"),
            dict(mode="economic"),
            x=matrix,
        )

        record(
            "nl_svd_values_only",
            la.svd(rect, full_matrices=False, compute_uv=False),
            x=rect,
            options=dict(full_matrices=False, compute_uv=False),
        )


def _linalg_options_cases(records, record, reject):
    """`lax.linalg.{eigh,svd}` keyword option contracts (issue #1025)."""
    import re

    rng = _rng("linalg_options")
    n = int(rng.randint(3, 6))
    eigh_stop = int(rng.randint(1, n))
    svd_n = int(rng.randint(2, 5))
    svd_m = svd_n + int(rng.randint(1, 3))
    svd_stop = int(rng.randint(1, svd_n))

    def out_avals(fn, x):
        return [[list(a.shape), a.dtype.name] for a in jax.make_jaxpr(fn)(x).out_avals]

    def lapack_target(fn, x):
        text = jax.jit(fn).lower(x).as_text()
        match = re.search(r"lapack_[a-z]+_ffi\b", text)
        if not match:
            fail(f"expected a LAPACK FFI custom call in lowered MLIR:\n{text}")
        return "@" + match.group(0)

    def lower_error(name, fn, x):
        try:
            jax.jit(fn).lower(x)
        except (TypeError, ValueError, NotImplementedError) as error:
            return {"class": type(error).__name__, "message": str(error)}
        fail(f"{name}: expected CPU lowering to fail")

    with jax.enable_x64(False):
        raw = _sample(rng, [n, n], "float32", "default")
        sym = jnp.asarray((raw + raw.T) * np.float32(0.5), dtype=jnp.float32)
        rect = jnp.asarray(_sample(rng, [svd_m, svd_n], "float32", "default"), dtype=jnp.float32)

        eigh_full_fn = lambda a: jax.lax.linalg.eigh(
            a, lower=True, symmetrize_input=True, sort_eigenvalues=True, subset_by_index=(0, n)
        )
        _, eigh_def_w = jax.lax.linalg.eigh(
            sym, lower=True, symmetrize_input=True, sort_eigenvalues=True, subset_by_index=None
        )
        eigh_sub_v, eigh_sub_w = eigh_full_fn(sym)
        eigh_recon = (eigh_sub_v * eigh_sub_w) @ eigh_sub_v.T
        assert jnp.allclose(eigh_recon, sym, atol=1e-4)
        record(
            "linalg_opt_eigh_full",
            eigh_sub_w,
            x=sym,
            atol=1e-4,
            options=dict(
                lower=True,
                symmetrize_input=True,
                sort_eigenvalues=True,
                subset_by_index=[0, n],
                out_avals=out_avals(eigh_full_fn, sym),
                target=lapack_target(eigh_full_fn, sym),
                delta="linalg_opt_eigh_full_delta",
                recon="linalg_opt_eigh_full_recon",
            ),
        )
        record("linalg_opt_eigh_full_delta", eigh_sub_w - eigh_def_w, atol=1e-4)
        record("linalg_opt_eigh_full_recon", eigh_recon, atol=1e-3)

        eigh_unsorted_fn = lambda a: jax.lax.linalg.eigh(
            a, lower=True, symmetrize_input=True, sort_eigenvalues=False, subset_by_index=None
        )
        records["linalg_opt_eigh_sort_false"] = dict(
            inputs=dict(x=_record_array(sym)),
            lower=True,
            symmetrize_input=True,
            sort_eigenvalues=False,
            subset_by_index=None,
            out_avals=out_avals(eigh_unsorted_fn, sym),
        )

        eigh_partial_fn = lambda a: jax.lax.linalg.eigh(
            a, lower=True, symmetrize_input=True, sort_eigenvalues=True, subset_by_index=(0, eigh_stop)
        )
        records["linalg_opt_eigh_partial"] = dict(
            inputs=dict(x=_record_array(sym)),
            lower=True,
            symmetrize_input=True,
            sort_eigenvalues=True,
            subset_by_index=[0, eigh_stop],
            out_avals=out_avals(eigh_partial_fn, sym),
            error=lower_error("linalg_opt_eigh_partial", eigh_partial_fn, sym),
        )

        svd_full_fn = lambda a: jax.lax.linalg.svd(
            a, full_matrices=False, compute_uv=True, subset_by_index=(0, svd_n)
        )
        _, svd_def_s, _ = jax.lax.linalg.svd(
            rect, full_matrices=False, compute_uv=True, subset_by_index=None
        )
        svd_sub_u, svd_sub_s, svd_sub_vt = svd_full_fn(rect)
        svd_recon = (svd_sub_u * svd_sub_s) @ svd_sub_vt
        assert jnp.allclose(svd_recon, rect, atol=1e-4)
        record(
            "linalg_opt_svd_full",
            svd_sub_s,
            x=rect,
            atol=1e-4,
            options=dict(
                full_matrices=False,
                compute_uv=True,
                subset_by_index=[0, svd_n],
                out_avals=out_avals(svd_full_fn, rect),
                target=lapack_target(svd_full_fn, rect),
                delta="linalg_opt_svd_full_delta",
                recon="linalg_opt_svd_full_recon",
            ),
        )
        record("linalg_opt_svd_full_delta", svd_sub_s - svd_def_s, atol=1e-4)
        record("linalg_opt_svd_full_recon", svd_recon, atol=1e-3)

        svd_partial_fn = lambda a: jax.lax.linalg.svd(
            a, full_matrices=False, compute_uv=True, subset_by_index=(0, svd_stop)
        )
        records["linalg_opt_svd_partial"] = dict(
            inputs=dict(x=_record_array(rect)),
            full_matrices=False,
            compute_uv=True,
            subset_by_index=[0, svd_stop],
            out_avals=out_avals(svd_partial_fn, rect),
            error=lower_error("linalg_opt_svd_partial", svd_partial_fn, rect),
        )

        reject(
            "linalg_opt_svd_full_matrices_partial",
            lambda a: jax.lax.linalg.svd(
                a, full_matrices=True, compute_uv=True, subset_by_index=(0, svd_stop)
            ),
            dict(full_matrices=True, compute_uv=True, subset_by_index=[0, svd_stop]),
            x=rect,
        )


def _one_hot_cases(record):
    rng = _rng("one_hot")
    n = int(rng.randint(3, 7))
    for tag, labels, classes in (
        ("facade", rng.permutation(n).astype(np.int32), n),
        ("fractional", rng.randint([0, -1], [n - 1, 0]).astype(np.float32) + np.float32(.5), n),
        ("empty", rng.randint(1, n, (2, 1), dtype=np.int32) * np.int32([[-1], [1]]), 0),
        ("outside", rng.permutation(np.arange(-1, n + 1, dtype=np.int32)), n),
    ):
        for mode in ("x32", "x64"):
            with jax.enable_x64(mode == "x64"):
                x = jnp.asarray(labels)
                record(f"one_hot_{mode}_{tag}", jax.nn.one_hot(x, classes),
                       x=x, options=dict(classes=classes))


def _public_cases():
    """Small public API checks using test_util-style samples and explicit edge conditions."""
    from jax.scipy import linalg, signal, special

    rng = _rng("public_api")
    n = int(rng.randint(3, 7))
    records = {}

    def record(name, result, *, atol=None, options=None, **inputs):
        records[name] = dict(dtype=result.dtype.name, output=_record_array(result), atol=atol,
                             inputs={k: _record_array(v) for k, v in inputs.items()}, **(options or {}))

    with jax.enable_x64(True):
        x = jnp.asarray(_sample(rng, [n], "float32", "default"))
        record("device_get", jax.device_get(jax.block_until_ready(jax.device_put(x))), x=x)
        x = jnp.sort(jnp.asarray(_sample(rng, [n], "float64", "default")))
        x = x.at[0].set(-abs(x[0])).at[1].set(0).at[-1].set(abs(x[-1]))
        record("square", jnp.square(x), x=x)
        record("isfinite", jnp.isfinite(x), x=x)
        a = jnp.asarray(_sample(rng, [n], "float64", "positive"))
        for op in ("sum", "prod", "min", "max", "mean"):
            record("reduce_" + op, getattr(jnp, op)(a), x=a, atol=1e-12)

        p = rng.uniform(0.01, 0.49)
        prob = jnp.asarray([p, 0.5, 1-p])
        record("ndtr_roundtrip", special.ndtr(special.ndtri(prob)), x=prob, atol=1e-8)
        zero = jnp.zeros_like(prob[:1])
        for op in ("bessel_i0e", "bessel_i1e"):
            record(op, getattr(jax.lax, op)(zero), x=zero, atol=1e-10)

        matrix = jnp.asarray(_sample(rng, [n,n], "float64", "default"))
        sym = matrix @ matrix.T
        opts = dict(lower=True, eigvals_only=True)
        record("eigh", linalg.eigh(sym, **opts), x=sym, options=opts, atol=1e-9)
        diag = jnp.diag(jnp.sort(a))
        opts = dict(mode="full", pivoting=False)
        record("qr_diag", abs(linalg.qr(diag, **opts)[1]), x=diag, options=opts, atol=1e-9)
        opts = dict(full_matrices=False, compute_uv=True)
        record("svd_diag", linalg.svd(diag, **opts)[1], x=diag, options=opts, atol=1e-9)

        # Dyadic inputs keep the convolution exact across accumulation orders.
        x, y = jnp.asarray(rng.randint(-8, 9, (2, n)), dtype=jnp.float32) / 2
        y = y.at[0].set(0)
        for mode in ("full", "same", "valid"):
            record("convolve_" + mode, signal.convolve(x, y, mode), x=x, y=y, options=dict(mode=mode))
        record("correlate_full", signal.correlate(x, y, "full"), x=x, y=y, options=dict(mode="full"))
        mode = "invalid"
        records["convolve_invalid"] = dict(mode=mode, error=_capture_error(
            "convolve_invalid", lambda a, b: signal.convolve(a, b, mode), [x,y]))
        slope, intercept = rng.randn(2)
        line = slope * jnp.arange(n+2) + intercept
        record("detrend", signal.detrend(line, type="linear"), x=line, atol=1e-12)

        def reject(name, op, options, **inputs):
            records[name] = dict(error=_capture_error(name, op, list(inputs.values())),
                                 inputs={k: _record_array(v) for k, v in inputs.items()}, **options)

        _reduction_cases(record, reject)
        _sparse_solve_cases(record, reject)
        b = matrix[0]
        shape = [1, n]
        expanded = jnp.reshape(a, shape)
        record("squeeze", jnp.squeeze(expanded, axis=0), x=a, options=dict(shape=shape, axes=[0]))
        record("expand", jnp.expand_dims(a, axis=0), x=a, options=dict(axis=0))
        for name in ("concatenate", "stack"):
            record(name, getattr(jnp, name)([a,b], axis=0), x=a, y=b, options=dict(axis=0))
        axes = (0, 0)
        reject("transpose_duplicate", lambda x: jnp.transpose(x, axes), dict(axes=axes), x=matrix)
        reject("squeeze_duplicate", lambda x: jnp.squeeze(x, axes), dict(axes=axes), x=matrix)
        reject("concatenate_invalid", lambda x,y: jnp.concatenate([x,y], axis=0), dict(axis=0),
               x=matrix, y=matrix[:,:-1])
        opts = dict(shift=[int(rng.randint(1, n))], axis=[0])
        record("roll", jnp.roll(a, **opts), x=a, options=opts)
        idx = jnp.asarray(rng.randint(n, size=(n,1)), dtype=jnp.int32)
        def put(x, indices, values):
            return jnp.put_along_axis(x, indices, values, axis=1, inplace=False)
        reject("put_float", put, dict(axis=1), x=matrix, indices=idx.astype(jnp.float32), values=a[:,None])
        reject("put_empty", put, dict(axis=1), x=matrix, indices=idx, values=a[:0])

        pair = b.at[0].set(0)
        record("logaddexp", jnp.logaddexp(pair, pair), x=pair, atol=1e-5)
        record("positive", jnp.positive(pair), x=pair)
        special_values = jnp.array([jnp.nan, jnp.inf, -jnp.inf, p])
        for op in ("isnan", "isinf"):
            record(op, getattr(jnp, op)(special_values), x=special_values)
        left, right = a * 1e200, abs(b) * 1e200
        record("hypot", jnp.hypot(left, right), x=left, y=right, atol=0, options=dict(rtol=1e-15))
        reject("hypot_complex", jnp.hypot, {}, x=(a + 1j*b).astype(jnp.complex64), y=left)

        from jax.scipy.cluster.vq import vq
        from jax.scipy.integrate import trapezoid

        rng = _rng("cluster")
        book = jnp.asarray(rng.randn(4, 3), dtype=jnp.float32)
        obs = book[::3] + jnp.asarray(rng.normal(scale=.05, size=(2, 3)), dtype=jnp.float32)
        for mode in ("x32", "x64"):
            with jax.enable_x64(mode == "x64"):
                for key, opts in (("vq", {}), ("vq_unchecked", dict(check_finite=False))):
                    codes, distances = vq(obs, book, **opts)
                    name = f"{key}_{mode}"
                    record(name, codes, x=obs, book=book, options=opts)
                    record(name+"_distance", distances, atol=1e-4)
        reject("vq_rank", vq, {}, x=obs[0], book=book)

        # Rust-only helpers: two separated clusters with a constant feature.
        centers = jnp.asarray(rng.uniform(5, 10, 2)) * jnp.array([-1., 1.])
        offsets = jnp.asarray(rng.uniform(.1, .9, 2))
        data = jnp.stack([centers-offsets, centers+offsets], axis=1).ravel()
        data = jnp.stack([data, jnp.zeros_like(data)], axis=1)
        std = data.std(axis=0)
        record("whiten", data / jnp.where(std == 0, 1, std), x=data, atol=1e-12)
        initial = data[::2]
        labels, _ = vq(data, initial)
        means = jnp.stack([data[labels == i].mean(axis=0) for i in range(len(initial))])
        record("centroids", means, initial=initial, options=dict(max_iter=20), atol=1e-12)
        record("distortion", vq(data, means)[1].mean(), atol=1e-12)

        rng = _rng("integrate")
        y, matrix = (jnp.asarray(rng.randint(-8, 9, shape), dtype=jnp.float32)
                     for shape in ((7,), (2,3)))
        for name, values, axis, dx, irregular in (
                ("regular", y, -1, 1., False), ("irregular", y, -1, 1., True),
                ("rows", matrix, -1, 1., False), ("columns", matrix, 0, 2., False),
                ("full_rank", matrix, -1, 1., True)):
            grid = jnp.asarray(rng.randint(1, 8, values.shape), dtype=jnp.float32).cumsum(axis=-1)
            args = dict(grid=grid) if irregular else {}
            opts = dict(dx=dx, axis=axis)
            record("trap_"+name, trapezoid(values, args.get("grid"), **opts), x=values, options=opts, **args)
        for key, values in (("spacing", y), ("singleton", y[:1])):
            grid = jnp.arange(2, dtype=y.dtype)
            record("trap_"+key, trapezoid(values, grid), x=values, grid=grid, options=dict(axis=-1, dx=1.))
        reject("trap_invalid", trapezoid, dict(axis=-1, dx=1.), x=y, grid=y[:3])
        # Simpson is exact for a quadratic. Integrate the polynomial with JAX.
        dx = float(rng.uniform(.5, 1.5))
        grid = jnp.arange(5) * dx
        poly = jnp.asarray(rng.randn(3))
        integral = jnp.polyint(poly)
        record("simpson", jnp.polyval(integral, grid[-1])-jnp.polyval(integral, grid[0]),
               x=jnp.polyval(poly, grid), options=dict(dx=dx), atol=1e-12)
        for key, size in (("one", 1), ("two", 2)):
            record("simpson_"+key, trapezoid(y[:size], dx=.5), x=y[:size], options=dict(dx=.5))
        records["simpson_empty"] = dict(inputs=dict(x=_record_array(y[:0])), dx=dx)

        _one_hot_cases(record)
        rng_avg = _rng("average_axis")
        shape = tuple(rng_avg.randint(2, 6, size=2))
        values = rng_avg.randint(-8, 9, size=shape, dtype=np.int32)
        weights = rng_avg.permutation(np.arange(1, shape[0] + 1, dtype=np.int32))
        for mode in ("x32", "x64"):
            with jax.enable_x64(mode == "x64"):
                x, w = jnp.asarray(values), jnp.asarray(weights)
                record(f"average_axis_{mode}", jnp.average(x, axis=0, weights=w),
                       x=x, weights=w, options=dict(axis=[0]))
        _window_cases(record, reject)
        _lax_utility_cases(records, record, reject)
        _stats_core_cases(record, reject)
        _distribution_cases(record, reject)
        _hijax_cases(record, reject)
        _indexing_conv_cases(record, reject)
        _numpy_index_cases(record, reject)
        _numpy_extras_cases(records, record)
        _sorting_cases(record, reject)
        _ordering_cases(record, reject)
        _transform_cases(record, reject)
        _creation_index_cases(record, reject)
        _tensor_contractions_cases(record, reject)
        _linalg_options_cases(records, record, reject)
        host = _sample(_rng("array_metadata"), (2, 3), "float32", "default")
        for name, device in (("default_array", None), ("placed_array", jax.devices()[0])):
            arr = jax.device_put(host, device).block_until_ready()
            meta = dict(size=arr.size, ndim=arr.ndim, nbytes=arr.nbytes, length=len(arr),
                        committed=arr.committed, addressable=arr.is_fully_addressable,
                        replicated=arr.is_fully_replicated, deleted=arr.is_deleted())
            arr.delete()
            meta["after_delete"] = arr.is_deleted()
            records[name] = dict(inputs=dict(x=_record_array(host)), **meta)
        reject("scalar_len", len, {}, x=jnp.asarray(host[0,0]))
        from jax.scipy import fft as spfft
        rng = _rng("fft")
        n = 2 ** int(rng.randint(2, 4))
        def signal_input(*shape):
            return jnp.asarray(_sample(rng, shape, "float32", "default"))

        x = signal_input(n)
        matrix = signal_input(2, n)
        for name, data, kind in (("lax_rfft", x, "RFFT"), ("lax_fft", matrix, "FFT")):
            record(name, jax.lax.fft(data, kind, data.shape), x=data, atol=1e-5,
                   options=dict(lengths=data.shape))
        for name, data, kind, lengths in (
                ("fft_bad_length", x, "FFT", (n-1,)), ("fft_bad_rank", x, "FFT", matrix.shape),
                ("rfft_bad_length", x, "RFFT", (n+1,)), ("irfft_bad_length", matrix, "IRFFT", (n,n)),
                ("rfft_complex", jax.lax.complex(x, x), "RFFT", x.shape)):
            reject(name, lambda a: jax.lax.fft(a, kind, lengths), dict(lengths=lengths), x=data)
        record("fft_rank_zero", jax.lax.fft(x, "FFT", ()), x=x, options=dict(lengths=[]), atol=1e-5)
        norm = "backward"
        for op in ("fft", "rfft"):
            spectrum = getattr(jnp.fft, op)(x, norm=norm)
            record(op, spectrum, x=x, atol=1e-4, options=dict(norm=norm))
            size = n if op == "rfft" else None
            record("i"+op, getattr(jnp.fft, "i"+op)(spectrum, n=size, norm=norm),
                   x=x, atol=1e-4, options=dict(norm=norm, n=size))
        for mode in ("x32", "x64"):
            with jax.enable_x64(mode == "x64"):
                values = jnp.asarray(np.asarray(x, dtype=np.float64))
                for norm in ("forward", "ortho"):
                    restored = jnp.fft.ifft(jnp.fft.fft(values, norm=norm), norm=norm)
                    record(f"ifft_{norm}_{mode}", restored, x=values, atol=1e-6, options=dict(norm=norm))
                for op in ("fftfreq", "rfftfreq"):
                    opts = dict(n=n, d=1/n)
                    record(f"{op}_{mode}", getattr(jnp.fft, op)(**opts), options=opts)
        reject("fft_bad_norm", lambda a: jnp.fft.fft(a, norm="bogus"), dict(norm="bogus"), x=values)
        odd = signal_input(n+1)
        shifted = jnp.fft.fftshift(odd)
        record("fftshift", shifted, x=odd)
        record("ifftshift", jnp.fft.ifftshift(shifted), x=odd)
        for op in ("fftshift", "ifftshift"):
            record(op+"_scalar", getattr(jnp.fft, op)(x[0]), x=x[0])

        for suffix, data, norm in (("", x, None), ("_ortho", x, "ortho"), ("_long", signal_input(2*n), "ortho")):
            opts = dict(type=2, axis=-1, norm=norm)
            coeffs = spfft.dct(data, **opts)
            record("dct"+suffix, coeffs, x=data, options=opts, atol=1e-4)
            record("idct"+suffix, spfft.idct(coeffs, **opts), x=data, options=opts, atol=1e-4)
        for key, size in (("short", n//2), ("padded", n+n//2)):
            opts = dict(type=2, axis=-1, n=size)
            record("dct_"+key, spfft.dct(x, **opts), x=x, options=opts, atol=1e-4)
        for key, kind, norm in (("type", 3, None), ("norm", 2, "bogus"), ("none", 2, "none")):
            opts = dict(type=kind, axis=-1, norm=norm)
            reject("dct_bad_"+key, lambda a: spfft.dct(a, **opts), opts, x=x)
        matrix = signal_input(2, n-1)
        coeffs = spfft.dctn(matrix, type=2)
        record("dctn", coeffs, x=matrix, options=dict(type=2), atol=1e-4)
        record("idctn", spfft.idctn(coeffs, type=2), x=matrix, options=dict(type=2), atol=1e-4)
    return records


def _numeric_cases(seed=SEED) -> dict:
    import jax.scipy.linalg as la

    ops = {"transpose": jnp.transpose, "broadcast_to": jnp.broadcast_to,
           "expm": la.expm, "trace": jnp.trace, "norm": jnp.linalg.norm,
           "outer": jnp.outer, "svd": la.svd, "comparisons": _comparison_outputs,
           "layout": _layout_outputs, "reductions": _reduction_outputs}
    records = {}
    with jax.enable_x64(True):
        for name, spec in _generated_groups(seed):
            rng = _rng(name, seed)
            sampler = spec.get("sampler", "default")
            default = "default" if sampler in ("ordered_pairs", "ordered_bins", "clip_bounds") else sampler
            inputs = {k: jnp.asarray(_sample(rng, shape, spec["dtype"],
                                             spec.get("samplers", {}).get(k, default)))
                      for k, shape in spec["shapes"].items()}
            if sampler == "clip_bounds":
                ordered = jnp.sort(inputs["x"])
                inputs.update(lo=ordered[1], hi=ordered[-2])
                if "ints" in inputs:
                    inputs["zero"] = jnp.zeros((), dtype=jnp.int32)
                else:
                    inputs.update(x=ordered, reverse=ordered[::-1])
            if name == "updates":
                n = inputs["x"].size
                den = int(rng.randint(3, 10))
                roots = np.sort(rng.choice(np.arange(1, 10), 3, replace=False))
                inputs.update(
                    coeffs=jnp.poly(jnp.asarray(roots, dtype=jnp.float64)),
                    idx=jnp.asarray(rng.randint(n, size=(n, 1), dtype=np.int32)),
                    mask=jnp.asarray(np.arange(n) % 2, dtype=jnp.float32),
                    complex=jax.lax.complex(inputs["real"], inputs["imag"]),
                    infinite=jnp.asarray(complex(rng.randn(), np.inf), dtype=jnp.complex64),
                    divisor=jnp.float32(den),
                    neg=jnp.int32(-den*n-1), den=jnp.int32(den), other=jnp.int32(den-1))
            if name == "stats":
                x = inputs["x"]
                counts = rng.randint(0, x.size, x.size, dtype=np.int32)
                counts[-1] = counts[0]
                inputs.update(left=jnp.append(x[:-1], x[1]), right=x[1:], counts=jnp.asarray(counts))
                for key, dim in zip(("rows", "cols"), spec["dims"]):
                    inputs[key] = jnp.asarray(rng.randint(dim, size=x.size, dtype=np.int32))
            if name == "linalg":
                m = inputs["matrix"]
                inputs["spd"] = m @ m.T + inputs["eye"]
            if name == "filters":
                x = inputs["x"]
                inputs.update(mask=x.at[::2].set(0), rows=inputs["rows"].at[::2].set(0),
                              padded=jnp.pad(x, int(rng.randint(1, 4))))
            if name == "math":
                x = inputs["x"]
                near = x + np.float32(rng.uniform(1e-7, 1e-6))
                inputs.update(rad=jnp.deg2rad(x), near=near, mixed=near.at[-1].add(1))
            if sampler == "ordered_pairs":
                # Include less, equal and greater outcomes even for tiny shapes.
                x = jnp.sort(inputs["left"])
                inputs = dict(left=x, right=x[::-1])
            if sampler == "ordered_bins":
                bins = jnp.sort(inputs["bins"])
                inputs.update(bins=bins, query=jnp.concatenate((bins[:1]-1, (bins[:-1]+bins[1:])/2, bins[-1:]+1, bins[1:2])))
            records[name] = dict(dtype=spec["dtype"], atol=spec.get("atol"),
                                 inputs={k: _record_array(x) for k, x in inputs.items()})
            if "calls" in spec:
                records[name]["calls"] = [_call(inputs, call) for call in spec["calls"]]
                continue
            options = {k: v for k, v in spec.items() if k not in ("shapes", "dtype", "atol", "sampler")}
            result = ops[name](*inputs.values(), **options)
            if name == "svd":
                result = result[1]
            output = {k: v if isinstance(v, dict) else _record_array(v)
                      for k, v in result.items()} if isinstance(result, dict) else _record_array(result)
            records[name].update(options, output=output)
    return records


def main() -> int:
    if len(sys.argv) != 1:
        fail("this generator takes no arguments: python3 tools/generate_jax_goldens.py")
    manifest = _load_manifest()
    _check_environment(manifest)
    cases: list[dict] = []
    for case in manifest["cases"]:
        # One stream per case: seeded values depend on neither case order nor count.
        rng = _rng(case["id"])
        try:
            cases.append(_run_case(case, rng))
        except GenerationError:
            raise
        except Exception as error:  # noqa: BLE001 - report the offending case
            raise GenerationError(f"{case['id']}: unexpected {type(error).__name__}: {error}") from error
    _check_required_ops(cases)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "jax_version": JAX_VERSION,
        "jaxlib_version": JAXLIB_VERSION,
        "seed": SEED,
        "cases": cases,
        "atol": manifest["atol"],
        "numeric": {**_numeric_cases(), **_public_cases()},
        "randomized": [_numeric_cases(seed)
            for seed in np.random.RandomState(SEED).randint(0, 2**31, size=2)],
        "operator_primitives": _operators(),
    }
    # allow_nan=False: non-finite values must already be the schema's strings.
    text = json.dumps(payload, allow_nan=False, ensure_ascii=True, separators=(",", ":")) + "\n"
    temporary = OUTPUT.with_name(OUTPUT.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, OUTPUT)
    print(
        f"wrote {OUTPUT.relative_to(ROOT).as_posix()}: {len(cases)} cases, "
        f"jax {JAX_VERSION}, jaxlib {JAXLIB_VERSION}, seed {SEED}"
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except GenerationError as error:
        print(f"generate_jax_goldens: {error}", file=sys.stderr)
        sys.exit(1)
