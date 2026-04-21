use hnsw::{Hnsw, Label};

fn print_separator(title: &str) {
    println!("\n{}", "=".repeat(60));
    println!("  {title}");
    println!("{}", "=".repeat(60));
}

fn print_results(results: &[(Option<Label>, usize, f32)]) {
    if results.is_empty() {
        println!("[results] (empty)");
    }
    for (label, node_id, dist) in results.iter() {
        println!(
            "[results] label={label:?}  node_id={node_id}  dist={dist:.6}"
        );
    }
}

#[test]
fn demo_x_axis_search() {
    print_separator("demo_x_axis_search");

    let mut index = Hnsw::new(3, 6, 2);
    for i in 1..=10u64 {
        let v = vec![i as f32, 0.0];
        index.insert(Some(i as Label), v).unwrap();
    }
    println!("INDEX:\n {index:?}");

    for query in [[3.1f32, 0.0], [0.0, 0.0], [7.5, 0.0], [11.0, 0.0]] {
        println!("\n[query] vec={query:?}  k=3  ef=20");
        let results = index.search_knn(&query, 3, 20).unwrap();
        print_results(&results);
    }
}

/// 2-D grid of 5x5 points, multiple queries.
#[test]
fn demo_2d_grid() {
    print_separator("demo_2d_grid");

    let mut index = Hnsw::new(3, 6, 2);

    let mut label: Label = 0;
    for x in 0..5i32 {
        for y in 0..5i32 {
            let v = vec![x as f32, y as f32];
            index.insert(Some(label), v).unwrap();
            label += 1;
        }
    }
    println!("INDEX:\n {index:?}");

    for query in [
        [2.0f32, 2.0],
        [0.1, 0.1],
        [4.9, 4.9],
        [2.5, 2.5],
    ] {
        println!("\n[query] vec={query:?}  k=5  ef=30");
        let results = index.search_knn(&query, 5, 30).unwrap();
        print_results(&results);
    }
}

#[test]
fn demo_random_vectors() {
    print_separator("demo_random_vectors");

    let n = 50usize;
    let dim = 8usize;
    let mut index = Hnsw::new(3, 8, dim);

    let mut state: u64 = 42;
    let lcg = |s: &mut u64| -> f32 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*s >> 33) as f32) / (u32::MAX as f32)
    };

    let mut vecs: Vec<Vec<f32>> = Vec::new();
    for i in 0..n {
        let v: Vec<f32> = (0..dim).map(|_| lcg(&mut state)).collect();
        let rounded: Vec<f32> = v.iter().map(|x| (x * 100.0).round() / 100.0).collect();
        index.insert(Some(i as Label), v.clone()).unwrap();
        vecs.push(v);
    }
    println!("INDEX:\n {index:?}");

    for query_idx in [0, 10, 25, 49] {
        let query = &vecs[query_idx];
        let rounded_q: Vec<f32> = query.iter().map(|x| (x * 100.0).round() / 100.0).collect();
        println!("\n[query] idx={query_idx}  vec={rounded_q:?}  k=3  ef=30");

        let hnsw_results = index.search_knn(query, 3, 30).unwrap();
        println!("[hnsw results]");
        print_results(&hnsw_results);
    }
}