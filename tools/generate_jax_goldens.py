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
import random
import sys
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
SPECIAL_VALUES = {"NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf}
MANIFEST_KEYS = {"schema_version", "jax_version", "jaxlib_version", "seed", "output", "cases"}
CASE_KEYS = {"id", "op", "kind", "expect", "gradient", "options", "inputs"}
INPUT_KEYS = {"shape", "dtype", "values", "random"}
RANDOM_KEYS = {"distribution", "low", "high"}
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


def _parse_value(value: object, where: str) -> float:
    if isinstance(value, str):
        if value not in SPECIAL_VALUES:
            fail(f"{where}: value {value!r} is not one of {sorted(SPECIAL_VALUES)}")
        return SPECIAL_VALUES[value]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        fail(f"{where}: value {value!r} is not a JSON number or special value")
    return float(value)


def _random_values(where: str, spec: object, size: int, rng: random.Random) -> list[float]:
    _fields(spec, RANDOM_KEYS, where, RANDOM_KEYS)
    if spec["distribution"] != "uniform":
        fail(f"{where}.distribution {spec['distribution']!r} is unsupported; only 'uniform'")
    low, high = float(spec["low"]), float(spec["high"])
    if not (math.isfinite(low) and math.isfinite(high) and low < high):
        fail(f"{where} needs finite low < high, got {low} and {high}")
    return [low + (high - low) * rng.random() for _ in range(size)]


def _materialize_input(case_id: str, index: int, spec: object, rng: random.Random):
    where = f"{case_id}.inputs[{index}]"
    _fields(spec, INPUT_KEYS, where, ("shape", "dtype"))
    shape = spec["shape"]
    if not isinstance(shape, list) or any(
        isinstance(dim, bool) or not isinstance(dim, int) or dim < 0 for dim in shape
    ):
        fail(f"{where}.shape must be a list of non-negative integers, got {shape!r}")
    dtype = spec["dtype"]
    if dtype not in ALLOWED_DTYPES:
        fail(f"{where}.dtype {dtype!r} is not in {ALLOWED_DTYPES}")
    np_dtype = np.dtype(dtype)
    size = math.prod(shape)
    has_values, has_random = "values" in spec, "random" in spec
    if has_values == has_random:
        fail(f"{where} must have exactly one of 'values' and 'random'")
    if has_values:
        if not isinstance(spec["values"], list):
            fail(f"{where}.values must be a list")
        values = [_parse_value(value, where) for value in spec["values"]]
    else:
        values = _random_values(f"{where}.random", spec["random"], size, rng)
    if len(values) != size:
        fail(f"{where} needs {size} values for shape {shape}, got {len(values)}")
    array = jnp.asarray(np.array(values, dtype=np_dtype).reshape(shape))
    if array.dtype != np_dtype:
        fail(f"{where}: jax.numpy produced {array.dtype}, expected {np_dtype}")
    if array.shape != tuple(shape):
        fail(f"{where}: jax.numpy produced shape {array.shape}, expected {tuple(shape)}")
    return array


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
    except (TypeError, ValueError) as error:
        recorded = {"class": type(error).__name__, "message": str(error)}
    except Exception as error:  # noqa: BLE001 - any other class breaks the contract
        fail(f"{case_id}: expected a TypeError/ValueError, got {type(error).__name__}: {error}")
    else:
        fail(f"{case_id}: expected an error, but the op returned {np.asarray(result).shape}")
    try:
        jax.make_jaxpr(op)(*arrays)
    except (TypeError, ValueError):
        pass
    else:
        fail(f"{case_id}: expected jax.make_jaxpr to reject the same inputs")
    if not recorded["message"].strip():
        fail(f"{case_id}: recorded an empty error message")
    return recorded


def _run_case(case: dict, rng: random.Random) -> dict:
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


def _operator_primitives(x64: bool) -> dict[str, list[str]]:
    """Trace the typed operands from core_ops_test in both x64 modes."""
    from jax._src.literals import TypedFloat, TypedInt

    # The Rust test supplies pre-existing, strongly typed abstract inputs.
    with jax.enable_x64(True):
        x = jnp.ones(4, dtype=jnp.float32)
        y = jnp.ones(3, dtype=jnp.float64)
        z = jnp.ones(3, dtype=jnp.int64)
    one, two, three, four = (TypedFloat(i, x.dtype) for i in range(1, 5))
    with jax.enable_x64(x64):
        return {
            "five_ops": _primitives(lambda a, b: -(((a + b) - a) * (b / a)), [x, x]),
            "f32": _primitives(lambda a: (two * (a + one) - three) / four, [x]),
            "f64": _primitives(lambda a: TypedFloat(10, y.dtype) / (TypedFloat(1, y.dtype) + a), [y]),
            "i64": _primitives(lambda a: TypedInt(2, z.dtype) * (a + TypedInt(3, z.dtype)), [z]),
            "tracer": _primitives(lambda a: two * (a + one), [x]),
        }


def main() -> int:
    if len(sys.argv) != 1:
        fail("this generator takes no arguments: python3 tools/generate_jax_goldens.py")
    manifest = _load_manifest()
    _check_environment(manifest)
    cases: list[dict] = []
    for case in manifest["cases"]:
        # One stream per case: seeded values depend on neither case order nor count.
        rng = random.Random(SEED)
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
        "operator_primitives": {"x32": _operator_primitives(False), "x64": _operator_primitives(True)},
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
