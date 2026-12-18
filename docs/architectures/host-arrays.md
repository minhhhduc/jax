[Index](README.md) | [Requirements](../requirements.md)

# Host arrays for reference and test layers

Status: approved extension of R-21, 2026-12-16 (user decision). Scope: the
external-NumPy operations in `jax/_src/hashable_array.py`, `jax/_src/lax_reference.py`
and `jax/_src/public_test_util.py` (R-19/R-20 boundary before translation).

## Decision

Use Rust `ndarray`-free, dtype-erased host arrays in
`src/_src/host_array.rs` as the substrate for JAX modules that operate on
external NumPy host values for *reference and test* purposes. The module
provides the NumPy behavior those modules rely on: NumPy promotion, NumPy
float/integer edge semantics (signed zero, integer floor division, overflow
wrapping, NaN-propagating `maximum`/`minimum`), broadcasting, reductions,
indexing-free `where`/`take`, `concatenate`/`stack` and `matmul`.

Like R-21 this boundary does not port NumPy, does not replace `jax.numpy` and
does not implement a traced JAX array or a native backend. It is an internal
host-value engine, not an execution path for `jax.jit`: JAX device execution
still requires the real PJRT backend (Task 3/6).

## Coverage

Supported dtypes: `bool`, `int8/16/32/64`, `uint8/16/32/64`, `float32`,
`float64`, `complex64`, `complex128`. Every other JAX dtype (1/2/4-bit
integers, 4/6/8-bit floats, `bfloat16`, `float16`, `complex32`, `float0`,
strings) reports an explicit `UnsupportedDtype` error from the layer instead of
silently widening or reinterpreting values; modules that need them stay active.

Integration points:

* `hashable_array.rs` wraps a copied, read-only host array and hashes
  `(shape, dtype, tobytes())`, matching the source.
* `lax_reference.py` additionally imports `opt_einsum` and `scipy.special`;
  those two external dependencies are a separate unresolved decision and are
  not covered by this boundary.
* `public_test_util.py` is translated against this layer where its operations
  are in the covered set; anything outside it stays an explicit provider error.

## Semantics that must be preserved

* Promotion follows NumPy `result_type` for the supported set (bool < integer <
  floating < complex, integer width pairs, unsigned/signed widening and the
  `int64`/`uint64` + float promotion to `float64`).
* Mixed int/float promotion uses NumPy's mantissa rule (`int16 + float32 ->
  float32`, `int32 + float32 -> float64`).
* Integer arithmetic wraps, integer true division produces `float64`, integer
  floor division follows Python floor semantics, remainder takes the divisor's
  sign, and float `maximum`/`minimum` propagate NaN.
* Bool arithmetic matches NumPy: `+` is logical or, `*` is logical and, `-`
  raises the NumPy "boolean subtract" `TypeError`.
* Broadcasts are materialized; the layer is a reference substrate, not a
  performance-critical kernel library. Documented allocations are preferable to
  aliasing bugs in test/reference code.
* `tobytes()` uses little-endian C order, matching the source `HashableArray`
  hash input on the supported targets.

## Delivery and evidence

Tests live in `tests/host_array_test.rs` and assert the behaviors above,
including the explicit `UnsupportedDtype` errors. `hashable_array` tests live in
`tests/hashable_array_test.rs`.

## Reference-layer external dependencies

User decision (2026-12-16): for `jax/_src/lax_reference.py`, use Rust crates
instead of reimplementing existing functions.

* `scipy.special` → **`so-special` 0.4.0** (audited pure-Rust special functions,
  MIT/Apache-2.0, `rust-version = 1.97`; toolchain here is `rustc 1.100.1`). It
  covers every function the reference needs: `betainc`, `lgamma`, `digamma`,
  `gammainc`/`gammaincc`, `erf`, `erfc`, `erfinv`, `bessel_i0e`, `bessel_i1e`.
  The crate computes in `f64`; the port casts `f32` inputs to `f64` and back,
  so `f32` results are at least as accurate as the source's `float32` path
  (verified against known values in `tests/lax_reference_test.rs`). NaN/Inf
  propagation is inherited from the crate's `f64` math.
* `opt_einsum` → **`ndarray-einsum` 0.9.0** (Apache-2.0, `rust-version = 1.65`),
  which depends on **ndarray 0.17** — the same major version this workspace
  already uses, so no duplicate ndarray engine is pulled in. `dot_general`
  builds einsum subscripts from the dimension numbers. Integer operands are
  contracted in `f64` and cast back (documented narrowing); complex operands
  report `UnsupportedOperation` until a verified complex path exists.

Deferred kernels that need host-array work rather than external crates:
`reduce_window`, `conv*`, `ragged_dot`, `select_and_gather_add`.

## Eager `jax.numpy` layer

`src/numpy/lax_numpy.rs` translates the elementwise and shape operations of
`jax/_src/numpy/lax_numpy.py` on top of the same `lax` primitives. Because no
PJRT/XLA lowering exists yet, these functions call
`lax::eval::eval_primitive_host`, the port-specific seam that binds one
translated primitive over `HostArray` values and unpacks its result. The seam
reuses the provider's parameter decoding and shape/type rules, so eager results
match `eval_jaxpr` results for the same primitive; it is not a substitute for
native lowering, and primitives without host kernels keep reporting the
provider error.

The public `lax` bindings in `src/_src/lax/lax.rs` (`lax.abs/add/sub/mul/div/
pow/max/min/.../reshape/transpose/broadcast_in_dim/concatenate/squeeze/slice/
rev/clamp/select/convert_element_type`) use the same host seam, with source
argument order (`clamp(min, x, max)`). Trace-context dispatch will replace the
eager seam when the API layer lands; the primitive rules and diagnostics are
shared either way.

Source-facing signatures are preserved where the representation allows:
`jnp.reshape/transpose/squeeze/expand_dims/broadcast_to/concatenate/stack/
astype` keep their argument order and diagnostics (`ValueError` for
out-of-bounds axes, rank mismatches, and non-broadcastable shapes).
Comparisons and `logical_*` return bool arrays; `logical_not` therefore expects
a boolean operand, matching the source's `lax.not` rule. Reductions
(`sum/prod/max/min/mean/any/all`) apply the `HostArray` kernels for the same
values; creation helpers (`zeros/ones/full/array/arange`) follow the source's
shape/range rules (including one inferred `-1` in `reshape`). `where_` and
`clip` lower to `select_n`/`clamp`, and `isfinite` to `is_finite`. `dot`/
`matmul` cover rank-1/rank-2 operands through `lax.dot_general`, whose shape and
dtype rules validate eagerly before the host kernel runs; N-D/batched
contractions report `NotImplementedError` rather than computing a different
contraction. The shared `lax.dot_general` binding also backs `lax.dot`'s
default dimension numbers for simple matrix/vector products. `lax.pad`/
`lax.iota` and `jnp.pad` (constant mode) / `jnp.eye` use the same seam;
`jnp.pad` currently exposes only the constant padding form, and non-constant
modes remain untranslated. Indexing helpers `jnp.take` (constant index lists,
with `axis=None` flattening), `ravel`, `swapaxes`, and `moveaxis` use the
`HostArray::take` kernel plus the translated transpose/reshape rules;
array-valued indices and the `mode` argument remain part of the gather
lowering. `jnp.linspace`/`logspace` build their samples in `f64` then materialize the
requested dtype by casting (endpoint and `num<=1` rules follow NumPy);
`logspace` reuses `power` with a scalar base.
`jnp.triu`/`tril` build index grids with `iota`/comparisons and `select`;
`jnp.diag` builds (padded vector + `broadcast_in_dim` + mask) or extracts the
main diagonal, `jnp.trace` sums that diagonal, and `jnp.outer` reshapes to a
column times a row.
`jnp.atleast_1d/2d/3d`, `hstack`, and `vstack` are built from `reshape`,
`expand_dims`, and `concatenate` rather than new kernels.
`jnp.cumsum`/`cumprod` use the host cumulative kernel (exact integer sums,
`f64`/complex arithmetic otherwise), with `axis=None` flattening and optional
dtype promotion through `convert_element_type`.
`jnp.argmax`/`argmin` use the host arg-reduction kernel with NumPy tie
(first occurrence) and NaN rules (a NaN wins both reductions); the lax
`argmin`/`argmax` primitives validate axis/index-dtype eagerly.
`jnp.repeat` builds its index list through `take`; `jnp.tile` inserts
unit axes and merges them through `broadcast_in_dim` + `reshape`, so both reuse
the translated rules; the host
`select_n` dispatch maps a boolean predicate to `case[0]` when true, matching
`lax.select`.

Tests live in `tests/numpy_lax_test.rs`: reference values for binary/unary
ufuncs, bool comparison/logical arrays, layout-preserving shape operations, and
the diagnostics for invalid shapes and empty concatenation.

## ## `jax.scipy.sparse.linalg`

`src/scipy/sparse/linalg.rs` translates `cg` and `bicgstab` with the dense host
matrix as the linear operator (`A @ x`), zero initial guesses, the source's
`max(square(tol) * <b,b>, square(atol))` stopping rule and its breakdown checks
for `bicgstab`; both return `(x, None)` like the source. Callable operators are
a representation seam and are rejected by the shape checks.

## `jax.scipy.fft`

`src/scipy/fft.rs` translates the type-2 DCT family: `dct`/`idct` (axis, `n`
truncation/zero-padding, `norm=None`/`"backward"`/`"ortho"`, complex inputs
transformed per component) and `dctn`/`idctn` (composing 1-D transforms over the
requested axes). The source evaluates the transform through `jnp.fft.rfft`;
here the equivalent direct cosine sum `y_k = 2 sum_n x_n cos(pi k (2n+1)/2N)`
is used, with the orthonormal pair derived from it.

## `jax.numpy.linalg`

`src/_src/numpy/linalg.rs` provides `norm` (vector orders `None`/`2`/`1`/`inf`/
`-inf`/`0`/general `p`, matrix Frobenius/`1`/`inf`, arbitrary axes and
`keepdims`; matrix `2`/`nuc` report `NotImplementedError` because they need an
SVD), `det`, `inv`, `solve` (delegating to the translated
`jax.scipy.linalg`) and `matrix_power` (repeated squaring, negative exponents
via `inv`, `n=0` yields the identity).

## `jax.scipy.linalg`

`src/scipy/linalg.rs` covers `cholesky`, `solve`, `inv`, `det`,
`solve_triangular`, `lu`/`lu(permute_l=True)`, `eigh`, `qr`, `svd`, `expm` and
`sqrtm` over host arrays, with batch
axes in front of the last two matrix axes. `cholesky` returns NaN when the
matrix is not positive definite (XLA semantics), `solve`/`inv`/`det` share a
partial-pivoting LU, `solve_triangular` handles lower/upper, transposed and unit
diagonal forms, and `lu` returns `(P, L, U)` matching `_lu`'s permutation-matrix
construction (`A = P @ L @ U`). `eigh` uses Jacobi rotations on the requested
triangle and supports the generalized problem through the Cholesky reduction
`C = L^-1 A L^-T` (eigenvectors map back with `L^-T`); `qr` uses Householder
reflections with `full`/`economic`/`r` modes and reports pivoting as
`NotImplementedError`. `svd` uses one-sided Jacobi rotations with economic
shapes (descending singular values, `compute_uv` optional) and rejects
`full_matrices=True`; `expm` is scaling-and-squaring with the degree-13 Padé
approximant; `sqrtm` uses the Denman-Beavers iteration. Compute runs in `f64`
and is cast back.

## `jax.scipy.stats`

`src/scipy/stats/bernoulli.rs` translates `bernoulli.logpmf`, `pmf`, `cdf`, and
`ppf` from the source formulas (`xlogy`/`xlog1py`, support mask via `rem`,
`select` for the CDF ladder, NaN/invalid-parameter handling). The functions
operate on host arrays and assume the caller has already promoted operands to
an inexact dtype, matching the layer below `promote_args_inexact`.
`src/scipy/stats/laplace.rs` translates `laplace.{logpdf,pdf,cdf}`; the CDF
uses the source's `0.5*exp(-|diff|)` split around `loc`.
`src/scipy/stats/uniform.rs` translates `uniform.{logpdf,pdf,cdf,ppf}`;
the density's `select` ladder preserves the source's NaN default, and `cdf`
relies on `clip` propagating NaN from any argument.
`src/scipy/stats/t.rs` translates `t.logpdf`/`pdf` from the source's `betaln`
normalization and `log1p` quadratic term (the source only defines these two
functions in this module).
`src/scipy/stats/chi2.rs` translates `chi2.{logpdf,pdf,cdf,logcdf,sf,logsf}`
with the source's `df/2` shape and `2*scale` normalization; CDF/SF use
`gammainc`/`gammaincc` over a clamped argument.
`src/scipy/stats/cauchy.rs` translates the cauchy density/CDF family
(`logpdf/pdf/cdf/logcdf/sf/logsf`); `ppf`/`isf` still need a `tanpi` primitive
to match the source's precision-preserving implementation.
`src/scipy/stats/gamma.rs` translates `gamma.{logpdf,pdf,cdf,logcdf,sf,logsf}`;
the density uses the source's safe `y` substitution below `loc`, and the
CDF/SF use `gammainc`/`gammaincc` with the source's clamps.
`src/scipy/stats/poisson.rs` translates `poisson.logpmf`/`pmf`/`cdf`; the
integral-support predicate uses `floor(x)==x` (equivalent to the source's
`round(x)!=x` test), and the CDF uses `gammaincc(floor(1+x), mu)`.
`src/scipy/stats/beta.rs` translates `beta.{logpdf,pdf,cdf,logcdf,sf,logsf}`;
the CDF/SF use `betainc` with a clamped normalized argument, and invalid
shape/scale parameters (or out-of-support inputs) map to NaN/-inf as in the
source.
`src/scipy/stats/binom.rs` translates `binom.logpmf`/`pmf` with the source's
`gammaln` combination/linear terms, `y_n_cond` zero adjustment, and integral
support mask (`rem(y,1)==0`, `loc <= k < loc+n+1`).
`src/scipy/stats/expon.rs` translates `expon.{logpdf,pdf,cdf,logcdf,logsf,sf,ppf}`
and uses the translated `nn.functions.log1mexp` (stable `log(1-exp(-x))`;
the scipy-special `log1mexp` has different semantics and is not used here).
`src/scipy/stats/norm.rs` translates `norm.{logpdf,pdf,cdf,logcdf,ppf,logsf,sf,
isf}` from the source expressions; `ndtr`/`log_ndtr`/`ndtri` come from the
`so-special` normal kernels (`norm_cdf`, `log_ndtr`, `norm_ppf`), so the log-CDF
tail stays finite.

`src/scipy/stats/betabinom.rs` translates `betabinom.logpmf`/`pmf` with the
source's `betaln` combination/beta terms, the `y==0 & n==0` zero case, integral
support mask, and NaN for invalid `n`/`a`/`b`.
`src/scipy/stats/multinomial.rs` translates `multinomial.logpmf`/`pmf` over the
trailing category axis (`gammaln(n+1) + sum(xlogy(x,p) - gammaln(x+1), axis=-1)`)
with the support check summing the same axis, so batched rows are supported.
`src/scipy/stats/dirichlet.rs` translates `dirichlet.logpdf`/`pdf`: the optional
trailing simplex component is reconstructed from `1 - sum`, `alpha` is broadcast
over batch columns, and the support check is `all(x>0) & |sum(x)-1| < 1e-6`.
`src/scipy/stats/gennorm.rs` translates `gennorm.logpdf`/`cdf`/`pdf` (the cdf
uses the regularized lower incomplete gamma).
`src/scipy/stats/vonmises.rs` translates `vonmises.logpdf`/`pdf`; the source's
`lax.bessel_i0e` maps to the translated `scipy.special.bessel_i0e` kernel, and
`kappa < 0` yields NaN.
`src/scipy/stats/wrapcauchy.rs` translates `wrapcauchy.logpdf`/`pdf` with the
`c in (0,1)` NaN branch and the `[0, 2*pi]` support mask.

## `jax.scipy.special`

`src/scipy/special.rs` exposes `gammaln`, `gamma`, `digamma`, `betaln`, `beta`,
`betainc`, `gammainc`, `gammaincc`, `erf`, `erfc`, `erfinv`, `bessel_i0e`,
`bessel_i1e`, `xlogy`, `xlog1py`, `factorial`, `comb`, and `entr` over host
arrays. `xlogy`/`xlog1py` preserve NaN propagation for a zero `x`, `factorial`
rejects `exact=True`, and `comb` follows the source's safe-argument 0/exp(gammaln)
construction. The kernels are the translated
`lax_reference` implementations (the `so-special` dependency documented above);
`gamma`/`beta` are computed as `exp` of their log forms for real operands.
Rank-0 and rank-N inputs follow the broadcast/shape rules of the kernels.

## `jax.random`

`src/random/` translates the threefry2x32 PRNG. Keys are carried as plain
`uint32` host arrays of shape `keys_shape + [2]`; the source's `key<fry>`
extended dtype (`prng.KeyTyRules.base_arr_shape_to_keys_shape`) is exposed as
`random::key_shape`/`random::keys_shape`/`random::base_arr_shape_to_keys_shape`,
and any value without a trailing axis of size 2 or without `uint32` storage is
rejected as an invalid key. `random::random_seed`, `split`, `fold_in` and
`random_bits` follow the original, non-partitionable threefry stream
(`jax_threefry_partitionable=False`); that is the stream with recorded reference
values, and its bit values differ from the partitionable default. The host
kernel reproduces the Random123 known answers and the recorded
`random_test.py` split/fold-in constants.

`random::uniform` applies the legacy mantissa-bitcast construction
(`jax_legacy_random_uniform=True`) for `float32`/`float64`, and `random::randint`
follows the two-key `2 * nbits` scheme including the source's
`lax.rem(x, 0) == x` span-wraparound case. `random::exponential`, `laplace`,
`logistic`, `cauchy`, `pareto`, `gumbel` (`low`/`high`), `bernoulli`,
`rademacher`, `normal` (via `scipy.special.erfinv`) and `maxwell` cover the
samplers that need only uniforms and inverse-CDF functions.
`random::truncated_normal` covers the default `low` mode; `high`/`highest` and
`gumbel`'s `highest` mode need the two-word fixed-point path and report an
explicit `NotImplementedError` instead of falling back. `random::bits` returns
1/2/4 independent streams using the `_raw_bits_to_random_bits` subkey logic, and
`random::key_data`/`random::wrap_key_data` expose and validate the physical key
buffer.

`random::gamma`/`loggamma` implement Marsaglia-Tsang (`_gamma_one`) with the
source's squeeze/log acceptance loop and the alpha < 1 log-space boost;
`chisquare`, `t`, `beta` and `dirichlet` compose those draws the way the source
does (`2*gamma(df/2)`, normal/sqrt(gamma), normalized exponentials, softmax of
log-gamma). Gamma-family samples are computed at `f64` precision and cast to the
requested dtype.

`random::shuffle`/`permutation` reproduce `_shuffle`: `ceil(3*ln(size)/ln(2**32-1))`
rounds of stable random-key sorts along the axis, implemented per column so any
axis works; non-independent permutations on arrays of rank > 1 shuffle an index
vector and then take along the axis, preserving column pairing.

`lax.sort` (`src/_src/lax/lax.rs` + `host_sort` in `eval.rs`) implements XLA's
total order per lane: ascending, `-0.0 == 0.0`, NaN last, complex lexicographic
`(re, im)`, and lexicographic multi-key sorts for `num_keys > 1`; `sort_key_val`
carries payload operands with the key permutation. The eager binding validates
equal shapes, `num_keys` bounds and the axis in the host provider, because
`Primitive.bind`'s abstract rule is bypassed on that path.
`jnp.sort`/`jnp.argsort` (`src/_src/numpy/sorting.rs`) follow the source: `axis=None`
flattens, descending reverses the ascending result (NaNs first), and stable
descending `argsort` reverses array and iota before the sort.

`lax.conv_general_dilated` (`host_conv`) follows the source specs (`N`/`B`,
`C`, `O`, `I`, digits for spatial axes): dilated windows with explicit low/high
pads, `window_strides`, `lhs_dilation`/`rhs_dilation`, and
`feature_group_count` channel grouping; `batch_group_count != 1` reports an
explicit provider error. `conv_output_shape` computes the same shape for the
abstract rule.

`jnp.nonzero`/`argwhere` (with `size`/`fill_value` padding), `jnp.diff`
(`prepend`/`append` via `lax.concatenate`), `jnp.roll` and `jnp.flip` (via
`lax.rev`) extend the host indexing surface.

`jnp.lexsort`, `jnp.take_along_axis` and `jnp.searchsorted` build on those
primitives: lexsort sorts the reversed key sequence with `num_keys = len(keys)`
(last key primary, `batch_size` validated), take_along_axis indexes host buffers
directly with `_normalize_index` semantics (only negative indices shift by one
period) and `fill`/`clip` out-of-bounds handling, and searchsorted scans the
`a[sorter]` ordering with the shared total-order comparator.

`lax.reduce_window` folds the reducer jaxpr over each window through
`eval_host_jaxpr`: operands arrive first and `init_values` second (matching the
source's bind order), the shape follows the dilated XLA formula
`floor(((size-1)*base_dil + 1 + pad - ((window-1)*window_dil + 1))/stride) + 1`,
out-of-range window positions contribute the init value, and `SAME` padding
triples are resolved into explicit low/high pads.

`lax.cond`/`lax.while_loop` (`cond_p`/`while_p`) execute the branch and
cond/body jaxprs through `eval_host_jaxpr` with the host provider. `while`
splits operands into `cond_nconsts`, `body_nconsts` and the carry and iterates
until the cond jaxpr returns false (XLA's semantics, no iteration cap); `cond`
selects the branch by the integer index operand and reports out-of-range
indices as a `ValueError`.

`lax.gather` (`src/_src/lax/lax.rs` + `host_gather`) implements the XLA gather
for empty operand/start-index batching dims: output shape follows
`_gather_shape_computation` (offset dims take the next non-collapsed slice size,
other output positions take the next index dimension), start indices map through
`start_index_map`, and `promise_in_bounds`/`clip`/`fill` modes are supported
(`drop` and batching dims report an explicit provider error). Collapsed slice
dims contribute their base coordinate with no offset.

`lax.scatter`/`scatter_add`/`scatter_mul` (`host_scatter`) mirror the XLA
scatter: updates rank is the index-space rank plus the window rank, window dims
map to the non-inserted operand dims (the full extent, so non-inserted mapped
dims must start at 0), inserted dims take the start index directly, and
`promise_in_bounds`/`clip`/`fill`/`drop` modes are supported (batching dims are
an explicit provider error). Duplicate indices combine in scatter order.

`scipy.stats.mode`, `rankdata` and `sem` (`src/scipy/stats/core.rs`) follow
`_core.py`: mode computes per-lane most-frequent values/counts (with the
`nan_policy` errors), rankdata implements the sort/`cumsum` rank ladder for
`average`/`min`/`max`/`dense`/`ordinal` (NaN propagates to every entry, and
`axis` ranks each lane), and sem is the lane-wise
`sqrt(sum((x-mean)^2)/(n-ddof))/sqrt(n)` with `propagate`/`omit`.
`jnp.var`/`jnp.std` (`src/_src/numpy/reductions.rs`) use a two-pass centered
moment computation with `ddof` and `keepdims`.

`jnp.unique` (`src/_src/numpy/setops.rs`) mirrors `_unique`/`_unique_sorted_mask`:
slices are lexicographically sorted with `lax.sort` (payload = iota) to obtain
the permutation, the first-occurrence mask is built from `lax.ne` with the
`equal_nan` adjustment, and values/indices/inverse/counts follow the source
formulas, including `size` truncation, `fill_value` padding and the
`axis=None` inverse reshape. `host_sort` returns its inputs unchanged for an
empty lane (`rest == 0`), which empty inputs rely on.

`src/random/philox.rs` translates `philox2x32` (1-word key) and `philox4x32`
(2-word key): 10 Random123 rounds with `mulhilo`, the seed/fold-in hash mixing,
`split` (counters from the 64-bit iota), raw bit streams, and the
`_raw_bits_to_random_bits` folding for one stream. Both reproduce the
`random_impl_test.py` known-answer vectors; key validation uses the same explicit
`uint32`-shape seam as threefry.

`random::multivariate_normal` supports the default `cholesky` method: it
validates `mean.ndim >= 1`, `cov.shape[-2:] == (n, n)` and broadcast
compatibility with the requested shape, factorizes each `n x n` block itself,
and maps `normal` draws with `mean + L z` (batch fields broadcast per dimension).
The `svd`/`eigh` methods need `lax.linalg` factorizations and report an explicit
`NotImplementedError`.

`random::choice` samples indices with `randint` (with replacement) or a
`permutation` prefix (without), and for probability vectors uses the source's
`cumsum` + left `searchsorted` (replacement) or Gumbel top-k (no replacement);
a population array is sampled with `take` along axis 0.

`random::poisson` follows `_poisson_one_key`: Knuth's product-of-uniforms for
`lam < 10` (or non-finite), Hormann transformed rejection above it, `lam == 0`
pinned to zero, and `lam` narrowed to `float32` first, as `_poisson` does.
