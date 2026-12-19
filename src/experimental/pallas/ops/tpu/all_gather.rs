//! Source translation of `jax/experimental/pallas/ops/tpu/all_gather.py`
//! (`get_neighbor` and bidirectional ring all-gather host simulation).

pub const KERNEL_NAME: &str = "all_gather";

/// Exact translation of `get_neighbor`.
pub fn get_neighbor(idx: usize, axis_size: usize, direction: &str) -> usize {
    assert!(axis_size > 0);
    if direction == "right" {
        (idx + 1) % axis_size
    } else if idx == 0 {
        axis_size - 1
    } else {
        idx - 1
    }
}

/// Bidirectional ring all-gather host reference matching `ag_kernel`'s split-half strategy.
pub fn all_gather_ring(shards: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = shards.len();
    if n == 0 {
        return Vec::new();
    }
    let shard_len = shards[0].len();
    let half = shard_len / 2;
    let mut out = vec![vec![0.0; n * shard_len]; n];
    // Initial local copy
    for (d, s) in shards.iter().enumerate() {
        out[d][d * shard_len..(d + 1) * shard_len].copy_from_slice(s);
    }
    // Bidirectional ring propagation
    for i in 0..n.saturating_sub(1) {
        let prev = out.clone();
        for my_id in 0..n {
            let right_nbr = get_neighbor(my_id, n, "right");
            let right_slot = (my_id + n - i) % n;
            let r_base = right_slot * shard_len + half;
            out[right_nbr][r_base..r_base + (shard_len - half)]
                .copy_from_slice(&prev[my_id][r_base..r_base + (shard_len - half)]);

            let left_nbr = get_neighbor(my_id, n, "left");
            let left_slot = (my_id + i) % n;
            let l_base = left_slot * shard_len;
            out[left_nbr][l_base..l_base + half]
                .copy_from_slice(&prev[my_id][l_base..l_base + half]);
        }
    }
    out
}
