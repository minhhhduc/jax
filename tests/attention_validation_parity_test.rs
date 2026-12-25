//! Frontend validation in ragged_paged_attention/kernel.py and fused_attention_stablehlo.py.
use jax::_src::core::{CoreIrError, SourceErrorClass};
use jax::_src::cudnn::fused_attention_stablehlo::{
    AttentionLayout, TensorSpec, check_is_flash_attention,
};
use jax::_src::dtypes::DType::{Float32, Int32};
use jax::experimental::pallas::ops::tpu::ragged_paged_attention::kernel::{
    dynamic_validate_inputs, static_validate_inputs,
};

#[track_caller]
fn error(result: Result<(), CoreIrError>, class: SourceErrorClass, message: &str) {
    let CoreIrError::Source(e) = result.unwrap_err() else {
        panic!("expected a source error")
    };
    assert_eq!((e.class, e.message.as_str()), (class, message));
}

struct Inputs {
    heads: usize,
    kv: (usize, usize, usize, usize),
    lens: &'static [usize],
    cumulative: &'static [usize],
    count: &'static [usize],
    index_dtype: jax::_src::dtypes::DType,
    window: Option<isize>,
    cap: Option<f64>,
    pages: Option<usize>,
    queries: Option<isize>,
    memory: Option<isize>,
}
const VALID: Inputs = Inputs {
    heads: 4,
    kv: (4, 8, 4, 64),
    lens: &[2],
    cumulative: &[3],
    count: &[1],
    index_dtype: Int32,
    window: None,
    cap: None,
    pages: None,
    queries: None,
    memory: None,
};
fn check_static(x: Inputs) -> Result<(), CoreIrError> {
    static_validate_inputs(
        (8, x.heads, 64),
        x.kv,
        x.lens,
        Int32,
        (2, 4),
        x.index_dtype,
        x.cumulative,
        Int32,
        x.count,
        x.window,
        x.cap,
        x.pages,
        x.queries,
        x.memory,
    )
}
macro_rules! invalid {
 ($name:ident,$message:literal,$($field:ident:$v:expr),+ $(,)?) => {
 #[test] fn $name(){
 error(check_static(Inputs{$($field:$v,)+..VALID}),SourceErrorClass::ValueError,$message);
 }
 }
}
invalid!(count_shape,"num_seqs.shape=() must be (1,)",count:&[]);
invalid!(head_size,"Q head_dim 64 must be the same as that of K/V 32.",kv:(4,8,4,32));
invalid!(kv_shape,"Expected kv_lens.shape=(1,) to be (2,) where `max_num_seqs` is `page_indices.shape[0]`.",lens:&[1]);
invalid!(cumulative_shape,"Expected cu_q_lens.shape=(2,) to be (3,)  where `max_num_seqs` is `page_indices.shape[0]`.",cumulative:&[2]);
invalid!(head_count,"num_q_heads=3 must be divisible by num_kv_heads=2",heads:3);
invalid!(window,"sliding_window=0 must be positive.",window:Some(0));
invalid!(cap,"soft_cap=0.0 must not be 0.0.",cap:Some(0.));
invalid!(negative_zero_cap,"soft_cap=-0.0 must not be 0.0.",cap:Some(-0.));
invalid!(min_pages,"num_kv_pages_per_block=0 must be in range (0, 4].",pages:Some(0));
invalid!(max_pages,"num_kv_pages_per_block=5 must be in range (0, 4].",pages:Some(5));
invalid!(queries,"num_queries_per_block=-1 must be positive.",queries:Some(-1));
invalid!(memory,"vmem_limit_bytes=0 must be positive.",memory:Some(0));
invalid!(validation_order,"num_seqs.shape=(2,) must be (1,)",count:&[2],kv:(4,8,0,64));
invalid!(dtype_order,"The dtype of `kv_lens`, `page_indices`, and `cu_q_lens` must be int32. Got kv_lens.dtype=dtype('int32'), page_indices.dtype=dtype('float32'), cu_q_lens.dtype=dtype('int32').",heads:3,index_dtype:Float32);
#[test]
fn odd_combined_heads() {
    let e = check_static(Inputs {
        kv: (4, 8, 3, 64),
        ..VALID
    })
    .unwrap_err();
    assert_eq!(e.source_class(), Some(SourceErrorClass::AssertionError));
}
#[test]
fn inclusive_limits() {
    check_static(Inputs {
        window: Some(1),
        cap: Some(-1.),
        pages: Some(4),
        queries: Some(1),
        memory: Some(1),
        ..VALID
    })
    .unwrap();
    dynamic_validate_inputs(8, 8, 2, 4, &[32, 4], &[0, 4, 8], 2).unwrap();
}
#[test]
fn dynamic_constraints() {
    for (lens, q, n, ok) in [
        ([32, 4], [0, 0, 0], 0, true),
        ([32, 4], [0, 4, 8], 3, false),
        ([32, 33], [0, 4, 4], 1, false),
        ([32, 5], [0, 4, 9], 2, false),
        ([32, 3], [0, 4, 8], 2, false),
        ([32, 3], [0, 4, 8], 1, true),
    ] {
        assert_eq!(
            dynamic_validate_inputs(8, 8, 2, 4, &lens, &q, n).is_ok(),
            ok,
            "{lens:?} {q:?} {n}"
        );
    }
}

#[test]
fn flash_attention_limits_in_both_layouts() {
    use AttentionLayout::{Bnth, Btnh};
    for layout in [Btnh, Bnth] {
        let spec = |t, h| {
            TensorSpec::new(
                if layout == Btnh {
                    vec![1, t, 2, h]
                } else {
                    vec![1, 2, t, h]
                },
                "float16",
            )
        };
        let check = |t, s, h, v, cap, version, bias, train, packed, fp8, score| {
            check_is_flash_attention(
                &spec(t, h),
                &spec(s, v),
                layout,
                version,
                bias,
                train,
                packed,
                false,
                fp8,
                score,
                Some(cap),
            )
        };
        let unsupported = SourceErrorClass::NotImplementedError;
        let ampere = (8, 0);
        let hopper = (9, 0);
        error(
            check(1, 1, 7, 7, (10, 3), 91099, false, false, false, true, false),
            unsupported,
            "Compute capability 10.3 requires cuDNN version >= 9.11.",
        );
        check(
            128,
            128,
            128,
            128,
            (10, 3),
            91100,
            false,
            true,
            false,
            true,
            false,
        )
        .unwrap();
        for (t, s, h) in [(127, 128, 128), (128, 127, 128), (128, 128, 64)] {
            error(
                check(t, s, h, h, hopper, 91100, false, true, false, true, false),
                unsupported,
                &format!("Unsupported sequence length Q {t}, KV {s} and head dim {h} for FP8."),
            );
        }
        for (h, ok) in [(16, true), (24, false), (256, true), (272, false)] {
            assert_eq!(
                check(1, 1, h, h, hopper, 91100, false, false, false, true, false).is_ok(),
                ok
            );
        }
        for (cap, max) in [(ampere, 128), (hopper, 256)] {
            check(1, 1, max, max, cap, 91000, true, false, false, false, false).unwrap();
            for h in [max - 1, max + 8] {
                error(
                    check(1, 1, h, h, cap, 91000, true, true, false, false, false),
                    unsupported,
                    &format!("The head dim must be <= {max} and a multiple of 8, but got {h}."),
                );
            }
        }
        error(
            check(2, 3, 64, 64, hopper, 91000, true, true, false, false, false),
            unsupported,
            "Unsupported sequence length Q 2, KV 3.",
        );
        error(
            check(2, 2, 64, 64, ampere, 91000, false, true, true, false, false),
            unsupported,
            "Packed layout requires a GPU with at least Hopper architecture.",
        );
        error(
            check(
                2, 2, 64, 32, hopper, 90999, false, true, false, false, false,
            ),
            unsupported,
            "mla requires cudnn version >= 9.10 and at least hopper arch.",
        );
        error(
            check(2, 2, 64, 64, ampere, 91000, false, true, false, false, true),
            unsupported,
            "score_mod (flex attention) requires a GPU with at least Hopper architecture.",
        );
        check(2, 2, 64, 32, hopper, 91000, true, true, true, false, true).unwrap();
    }
}
