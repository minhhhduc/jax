use jaxlib::utils::{
    Mutex, TopologicalNode, UtilsError, absl_set_global_vlog_level, absl_set_min_log_level,
    absl_set_stderr_threshold, absl_set_vlog_level, foreach, install_failure_signal_handler,
    safe_map, safe_zip, topological_sort,
};

#[test]
fn strict_collection_contracts_validate_lengths_and_apply_rows() {
    let left = [1, 2, 3];
    let right = [4, 5, 6];
    assert_eq!(
        safe_map(|row| row[0] + row[1], &[&left, &right]).unwrap(),
        [5, 7, 9]
    );

    let mut seen = Vec::new();
    foreach(|row| seen.push(row[0] * 2), &[&left]).unwrap();
    assert_eq!(seen, [2, 4, 6]);

    assert_eq!(
        safe_zip(&[&left, &right]).unwrap(),
        vec![vec![1, 4], vec![2, 5], vec![3, 6]]
    );
    let short = [7, 8];
    assert_eq!(
        safe_zip(&[&left, &short]).unwrap_err(),
        UtilsError::LengthMismatch {
            operation: "safe_zip",
            argument: 1,
            expected: 3,
            actual: 2,
            lengths: vec![3, 2],
        }
    );
    let no_inputs: &[&[i32]] = &[];
    assert_eq!(
        safe_map(|_| (), no_inputs).unwrap_err().to_string(),
        "safe_map requires at least 2 arguments"
    );
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct Node {
    id: usize,
    parents: Vec<Node>,
}

impl TopologicalNode for Node {
    type Id = usize;

    fn topological_id(&self) -> Self::Id {
        self.id
    }

    fn topological_parents(&self) -> Vec<Self> {
        self.parents.clone()
    }
}

#[test]
fn topological_sort_and_mutex_follow_native_contracts() {
    let a = Node {
        id: 1,
        parents: vec![],
    };
    let b = Node {
        id: 2,
        parents: vec![a.clone()],
    };
    let c = Node {
        id: 3,
        parents: vec![a.clone()],
    };
    let d = Node {
        id: 4,
        parents: vec![b.clone(), c.clone()],
    };
    let sorted = topological_sort([d]);
    assert_eq!(
        sorted.iter().map(|node| node.id).collect::<Vec<_>>(),
        [1, 2, 3, 4]
    );

    let mutex = Mutex::new();
    mutex.lock();
    mutex.assert_held();
    mutex.unlock();
    mutex.reader_lock();
    mutex.assert_reader_held();
    mutex.reader_unlock();
    mutex.writer_lock();
    mutex.assert_held();
    mutex.writer_unlock();

    absl_set_min_log_level(1);
    assert_eq!(absl_set_global_vlog_level(2), 0);
    assert_eq!(absl_set_vlog_level("jax", 3), 2);
    absl_set_stderr_threshold(1);
    install_failure_signal_handler(true);
}
