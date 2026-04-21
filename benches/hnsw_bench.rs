use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use hnsw::Hnsw;
use std::time::Duration;

// ── constants ────────────────────────────────────────────────────────────────

const DIM: usize = 16;

/// (label, M, ef_construction)
///
/// Chosen to span meaningfully different trade-offs:
///   m4_ef20   — minimal graph: fastest inserts, lowest quality
///   m8_ef50   — light: good for high-throughput ingestion
///   m16_ef100 — balanced (paper default, most practical)
///   m32_ef200 — quality: denser highways, slower inserts, best recall
const CONFIGS: &[(&str, usize, usize)] = &[
    ("m4_ef20", 4, 20),
    ("m8_ef50", 8, 50),
    ("m16_ef100", 16, 100),
    ("m32_ef200", 32, 200),
];

const SIZES: &[usize] = &[100, 1_000, 10_000, 500_000];

// ── helpers ──────────────────────────────────────────────────────────────────

/// Deterministic LCG vector generator — no rand crate dep in benchmarks.
fn make_vectors(n: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            (0..DIM)
                .map(|_| {
                    s = s
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    (s >> 33) as f32 / u32::MAX as f32
                })
                .collect()
        })
        .collect()
}

fn build_index(m: usize, ef: usize, vectors: &[Vec<f32>]) -> Hnsw {
    let mut idx = Hnsw::new(m, ef, DIM);
    for v in vectors {
        idx.insert(None, v.clone()).unwrap();
    }
    idx
}

// ── build benchmark ───────────────────────────────────────────────────────────
//
// Measures total time to insert N vectors into a fresh index.
// Throughput is reported in elements/s for easy comparison across sizes.
//
// Expected wall-clock per full suite run:
//   n ≤ 10k   → seconds
//   n = 100k  → tens of seconds
//   n = 1M+   → minutes (especially for the denser configs)

fn bench_build(c: &mut Criterion) {
    for &n in SIZES {
        let vectors = make_vectors(n, 42);

        let mut group = c.benchmark_group(format!("build/n={n}"));
        group.throughput(Throughput::Elements(n as u64));
        group.sample_size(10);
        group.warm_up_time(Duration::from_millis(500));
        // Give large sizes enough room; criterion stops early if it has enough samples.
        group.measurement_time(match n {
            n if n >= 100_000 => Duration::from_secs(90),
            _ => Duration::from_secs(30),
        });

        for &(name, m, ef) in CONFIGS {
            group.bench_with_input(BenchmarkId::new(name, n), &vectors, |b, vecs| {
                b.iter(|| black_box(build_index(m, ef, vecs)));
            });
        }

        group.finish();
    }
}

// ── search benchmark ──────────────────────────────────────────────────────────
//
// Builds each index once (outside timing), then measures single-query latency.
// 200 query vectors are cycled to avoid branch-prediction bias on one vector.

fn bench_search(c: &mut Criterion) {
    let queries = make_vectors(200, 99);

    for &n in SIZES {
        let vectors = make_vectors(n, 42);

        let mut group = c.benchmark_group(format!("search/n={n}"));
        group.throughput(Throughput::Elements(1)); // 1 query per iteration
        group.sample_size(10);
        group.warm_up_time(Duration::from_millis(500));
        group.measurement_time(Duration::from_secs(10));

        for &(name, m, ef) in CONFIGS {
            // Build once — this setup cost is NOT measured by criterion.
            let idx = build_index(m, ef, &vectors);
            let mut qi = 0usize;

            group.bench_function(BenchmarkId::new(name, n), |b| {
                b.iter(|| {
                    qi = qi.wrapping_add(1);
                    black_box(idx.search_knn(&queries[qi % queries.len()], 10, ef).unwrap())
                });
            });
        }

        group.finish();
    }
}

// ── registration ─────────────────────────────────────────────────────────────

criterion_group!(benches, bench_build, bench_search);
criterion_main!(benches);
