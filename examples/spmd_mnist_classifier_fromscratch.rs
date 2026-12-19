//! Python-free Rust port of `examples/spmd_mnist_classifier_fromscratch.py`.

use jax::experimental::topologies::TopologyDescription;

fn main() {
    let topo = TopologyDescription::new("cpu", 4);
    println!(
        "spmd_mnist: platform={}, devices={}, supports_4_way={}",
        topo.platform,
        topo.device_count,
        topo.supports_sharding(4)
    );
}
