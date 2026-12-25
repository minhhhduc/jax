//! Port of `jax/_src/cache_key.py` (compilation cache key flag prefixes and hashing).

use std::sync::{LazyLock, Mutex};

static EXTRA_FLAG_PREFIXES: LazyLock<Mutex<Vec<String>>> = LazyLock::new(|| Mutex::new(Vec::new()));

/// XLA flags which affect diagnostics or dumping, but not the compiled result.
pub const XLA_FLAGS_TO_EXCLUDE_FROM_CACHE_KEY: &[&str] = &[
    "--xla_dump_compress_protos",
    "--xla_dump_module_metadata",
    "--xla_dump_max_hlo_modules",
    "--xla_dump_include_timestamp",
    "--xla_dump_hlo_pass_re",
    "--xla_dump_hlo_module_re",
    "--xla_dump_hlo_snapshots",
    "--xla_dump_fusion_visualization",
    "--xla_dump_hlo_as_url",
    "--xla_dump_hlo_as_proto",
    "--xla_dump_hlo_as_text",
    "--xla_dump_hlo_as_long_text",
    "--xla_dump_hlo_as_html",
    "--xla_dump_hlo_as_dot",
    "--xla_dump_to",
    "--xla_force_host_platform_device_count",
    "--xla_dump_disable_metadata",
    "--xla_dump_hlo_pipeline_re",
    "--xla_tpu_sdc_checker_streamz_metric",
    "--xla_tpu_sdc_checker_enable_sdc_event_callbacks",
    "--xla_tpu_sdc_checker_enable_coresweep_ng_callbacks",
    "--xla_tpu_sdc_checker_no_logging_if_callbacks_are_present",
    "--xla_gpu_cuda_data_dir",
    "--xla_gpu_experimental_autotune_cache_mode",
    "--xla_gpu_per_fusion_autotune_cache_dir",
    "--xla_tpu_compiler_variant",
];

pub fn add_flag_prefixes<I, S>(prefixes: I)
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let mut guard = EXTRA_FLAG_PREFIXES.lock().unwrap_or_else(|e| e.into_inner());
    guard.extend(prefixes.into_iter().map(Into::into));
}

pub fn clear_flag_prefixes() {
    EXTRA_FLAG_PREFIXES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
}

pub fn get_flag_prefixes() -> Vec<String> {
    EXTRA_FLAG_PREFIXES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

fn is_excluded_flag(flag: &str) -> bool {
    let name = flag.split('=').next().unwrap_or(flag);
    XLA_FLAGS_TO_EXCLUDE_FROM_CACHE_KEY.contains(&name)
}

/// Return the source-compatible XLA flags that should enter a cache key.
pub fn filtered_xla_flags(flags: &[String]) -> Vec<String> {
    flags
        .iter()
        .filter(|flag| !is_excluded_flag(flag))
        .cloned()
        .collect()
}

/// Read XLA flags from the process environment and command line.
pub fn xla_flags(extra_flag_prefixes: &[String]) -> Vec<String> {
    let mut flags = Vec::new();
    for name in ["XLA_FLAGS", "LIBTPU_INIT_ARGS"] {
        if let Ok(value) = std::env::var(name) {
            flags.extend(value.split_whitespace().map(str::to_owned));
        }
    }
    flags.extend(std::env::args().filter(|arg| {
        arg.starts_with("--xla") || extra_flag_prefixes.iter().any(|prefix| arg.starts_with(prefix))
    }));
    flags.sort();
    filtered_xla_flags(&flags)
}

fn extract_module_name(module_text: &str) -> &str {
    let Some(rest) = module_text.trim_start().strip_prefix("module") else {
        return "module";
    };
    let rest = rest.trim_start();
    let Some(rest) = rest.strip_prefix('@') else {
        return "module";
    };
    if let Some(quoted) = rest.strip_prefix('"') {
        return quoted.split('"').next().unwrap_or("module");
    }
    rest.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '.' || c == '$'))
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or("module")
}

fn sha256_constants() -> ([u32; 8], [u32; 64]) {
    let mut primes = Vec::with_capacity(64);
    let mut candidate = 2u32;
    while primes.len() < 64 {
        if primes.iter().all(|&p| candidate % p != 0) {
            primes.push(candidate);
        }
        candidate += 1;
    }
    let scale = (1u64 << 32) as f64;
    let mut h = [0u32; 8];
    for (slot, &p) in h.iter_mut().zip(&primes[..8]) {
        *slot = ((p as f64).sqrt().fract() * scale) as u32;
    }
    let mut k = [0u32; 64];
    for (slot, &p) in k.iter_mut().zip(&primes) {
        *slot = ((p as f64).cbrt().fract() * scale) as u32;
    }
    (h, k)
}

fn sha256(input: &[u8]) -> [u8; 32] {
    let (mut h, k) = sha256_constants();
    let bit_len = (input.len() as u64) * 8;
    let mut data = input.to_vec();
    data.push(0x80);
    while (data.len() + 8) % 64 != 0 {
        data.push(0);
    }
    data.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in data.chunks_exact(64) {
        for (i, word) in w[..16].iter_mut().enumerate() {
            let base = i * 4;
            *word = u32::from_be_bytes([
                chunk[base],
                chunk[base + 1],
                chunk[base + 2],
                chunk[base + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn push_field(buf: &mut Vec<u8>, value: &str) {
    buf.extend_from_slice(&(value.len() as u64).to_be_bytes());
    buf.extend_from_slice(value.as_bytes());
}

/// Deterministic SHA-256 cache key matching upstream `{module_name}-{hex64}` format.
pub fn compute_cache_key(module_text: &str, device_kind: &str, custom_hook: &str) -> String {
    let mut payload = Vec::new();
    push_field(&mut payload, module_text);
    push_field(&mut payload, device_kind);
    push_field(&mut payload, custom_hook);
    let prefixes = get_flag_prefixes();
    payload.extend_from_slice(&(prefixes.len() as u64).to_be_bytes());
    for prefix in &prefixes {
        push_field(&mut payload, prefix);
    }
    let flags = xla_flags(&prefixes);
    payload.extend_from_slice(&(flags.len() as u64).to_be_bytes());
    for flag in &flags {
        push_field(&mut payload, flag);
    }
    let digest = sha256(&payload);
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    format!("{}-{hex}", extract_module_name(module_text))
}
