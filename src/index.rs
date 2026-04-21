use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

/// User-defined label for vector
pub type Label = u64;

/// Using 'usize' might not be a good idea, because of per-platform behaviour,
/// but dont care at this stage really, as it makes code more readable
type NodeId = usize;

/// Max-heap -> BinaryHeap<Candidate>
/// Min-heap -> BinaryHeap<Reverse<Candidate>>
#[derive(Debug, Clone, PartialEq, Copy)]
struct Candidate {
    dist: f32,
    id: NodeId,
}

impl Eq for Candidate {}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.dist
            .partial_cmp(&other.dist)
            .unwrap_or(std::cmp::Ordering::Equal) // treat NaN as equal
    }
}

struct Node {
    label: Option<Label>,
    data: Vec<f32>,
    /// max_layer is the highest layer this node appears in (debugging purpose)
    _max_layer: usize,
    /// neighbors[layer] is the list of connections in that layer
    /// neighbors[0] capacity = Mmax0 = M * 2
    /// neighbors[1..] capacity = M
    neighbors: Vec<Vec<NodeId>>,
}

impl Node {
    fn new(label: Option<Label>, data: Vec<f32>, max_layer: usize, m: usize) -> Self {
        let mut neighbors = Vec::with_capacity(max_layer + 1);
        for layer in 0..=max_layer {
            neighbors.push(Vec::with_capacity(if layer == 0 { m * 2 } else { m }));
        }
        Self {
            label,
            data,
            _max_layer: max_layer,
            neighbors,
        }
    }
}

/// https://arxiv.org/pdf/1603.09320
pub struct Hnsw {
    nodes: Vec<Node>,
    // Debugging purposes only
    _label_to_id: HashMap<Label, NodeId>,

    /// Common entry point for all searches
    /// None means the index is empty.
    entry_point: Option<NodeId>,

    /// Current maximum layer
    max_layer: usize,

    /// Mmax: maximum number of connections for each element per layer (layer > 0)
    m: usize,

    /// Mmax0: maximum number of connections for each element at layer 0.
    /// Basically 'Mmax0 = 2Mmax' (as stated in paper)
    m_max0: usize,

    /// efConstruction: size of the dynamic candidate list
    /// Higher == better graph quality at the cost of slower inserts.
    ef_construction: usize,

    /// mL: normalization factor for level generation
    ml: f64,

    /// support a unified vector size as qdrant does.
    /// For both better optimization possibilities and to avoid bugs related to distance calculations
    vector_size: usize,
}

impl Hnsw {
    pub fn new(m: usize, ef_construction: usize, vector_size: usize) -> Self {
        assert!(
            ef_construction >= m,
            "ef_construction ({ef_construction}) must be >= m ({m})"
        );
        Self {
            nodes: Vec::new(),
            _label_to_id: HashMap::new(),
            entry_point: None,
            max_layer: 0,
            m,
            m_max0: m * 2,
            ef_construction,
            ml: 1.0 / (m as f64).ln(),
            vector_size,
        }
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Sample a random layer for a new node.
    /// `l <- floor(-ln(unif(0..1)) * mL)`
    ///   M=16: P(l=0) ~93.75%, P(l=1) ~5.86%, P(l=2) ~0.37%
    ///   M= 4: P(l=0) ~75.00%, P(l=1) ~18.75%, P(l=2) ~4.69%
    fn random_level(&self) -> usize {
        let r: f64 = loop {
            let x = rand::random();
            if x > 0.0 {
                break x;
            }
        };
        (-r.ln() * self.ml) as usize
    }

    /// Search for the `ef` nearest neighbors of `query` within a single layer.
    /// Algorithm 2 `SEARCH-LAYER`
    fn search_layer(
        &self,
        query_element: &[f32],
        entry_points: &[NodeId],
        ef: usize,
        layer: usize,
    ) -> Vec<Candidate> {
        let mut visited: HashSet<NodeId> = HashSet::new();
        let mut candidates: BinaryHeap<Reverse<Candidate>> = BinaryHeap::new();
        let mut results: BinaryHeap<Candidate> = BinaryHeap::new();

        for &ep in entry_points {
            let candidate = Candidate {
                dist: self.dist_to_node(query_element, ep),
                id: ep,
            };
            candidates.push(Reverse(candidate));
            results.push(candidate);
            visited.insert(ep);
        }

        while let Some(Reverse(current)) = candidates.pop() {
            let worst_result_dist = results.peek().map(|c| c.dist).unwrap_or(f32::MAX);
            if current.dist > worst_result_dist && results.len() >= ef {
                break;
            }

            let neighbors = self.nodes[current.id].neighbors[layer].clone();
            for neighbor_id in neighbors {
                if !visited.insert(neighbor_id) {
                    continue;
                }

                let d = self.dist_to_node(query_element, neighbor_id);
                let worst = results.peek().map(|c| c.dist).unwrap_or(f32::MAX);

                if d < worst || results.len() < ef {
                    let candidate = Candidate {
                        dist: d,
                        id: neighbor_id,
                    };
                    candidates.push(Reverse(candidate));
                    results.push(candidate);

                    if results.len() > ef {
                        results.pop();
                    }
                }
            }
        }

        results.into_sorted_vec()
    }

    /// Select up to `m` diverse neighbors from candidates.
    /// Algorithm 4 `SELECT-NEIGHBORS-HEURISTIC`
    /// candidates must be in ascending distance order.
    fn select_neighbors_heuristic(
        &self,
        _query: &[f32],
        candidates: &[Candidate],
        m: usize,
    ) -> Vec<NodeId> {
        if candidates.len() <= m {
            return candidates.iter().map(|c| c.id).collect();
        }

        let mut selected: Vec<NodeId> = Vec::with_capacity(m);

        'outer: for candidate in candidates {
            if selected.len() >= m {
                break;
            }

            let candidate_data = &self.nodes[candidate.id].data;

            for &selected_id in &selected {
                let selected_data = &self.nodes[selected_id].data;
                let dist_to_selected = self.dist(candidate_data, selected_data);
                let dist_to_query = candidate.dist;

                if dist_to_selected < dist_to_query {
                    continue 'outer;
                }
            }

            selected.push(candidate.id);
        }

        selected
    }

    /// Wire up mutual connections between `new_id` and each of `neighbors` at `layer`.
    /// Prunes any neighbor that now exceeds Mmax (or Mmax0).
    fn connect_bidirectional(&mut self, new_id: NodeId, neighbors: &[NodeId], layer: usize) {
        let max_conns = self.obtain_m(layer);

        for &neighbor_id in neighbors {
            self.nodes[new_id].neighbors[layer].push(neighbor_id);
            self.nodes[neighbor_id].neighbors[layer].push(new_id);

            if self.nodes[neighbor_id].neighbors[layer].len() > max_conns {
                let neighbor_data = self.nodes[neighbor_id].data.clone();
                let neighbors_of_neighbor: Vec<NodeId> =
                    self.nodes[neighbor_id].neighbors[layer].clone();

                let mut candidates: Vec<Candidate> = neighbors_of_neighbor
                    .iter()
                    .map(|&id| Candidate {
                        dist: self.dist(&neighbor_data, &self.nodes[id].data),
                        id,
                    })
                    .collect();
                candidates.sort();

                self.nodes[neighbor_id].neighbors[layer] =
                    self.select_neighbors_heuristic(&neighbor_data, &candidates, max_conns);
            }
        }
    }

    pub fn batch_insert(&mut self, items: Vec<Vec<f32>>) -> Result<(), String> {
        for item in items {
            self.insert(None, item)?;
        }
        Ok(())
    }

    /// Returns `Err` if vector length does not match the index's vector_size.
    pub fn insert(&mut self, label: Option<Label>, data: Vec<f32>) -> Result<(), String> {
        self.assert_vector_size(&data)?;

        let new_level = self.random_level();
        let new_id: NodeId = self.nodes.len();
        self.nodes.push(Node::new(label, data, new_level, self.m));
        if let Some(label) = label {
            self._label_to_id.insert(label, new_id);
        }

        if self.entry_point.is_none() {
            self.entry_point = Some(new_id);
            self.max_layer = new_level;
            return Ok(());
        }

        let ep = self.entry_point.expect("BUG: entry point should be set");
        let current_max = self.max_layer;
        let mut entry_points = vec![ep];

        if current_max > new_level {
            for layer in (new_level + 1..=current_max).rev() {
                let results = self.search_layer(
                    &self.nodes[new_id].data.clone(),
                    &entry_points,
                    1,
                    layer,
                );
                entry_points = results.into_iter().map(|c| c.id).collect();
                if entry_points.is_empty() {
                    entry_points = vec![ep];
                }
            }
        }

        for layer in (0..=new_level.min(current_max)).rev() {
            let candidates = self.search_layer(
                &self.nodes[new_id].data.clone(),
                &entry_points,
                self.ef_construction,
                layer,
            );

            let selected = self.select_neighbors_heuristic(
                &self.nodes[new_id].data.clone(),
                &candidates,
                self.obtain_m(layer),
            );

            self.connect_bidirectional(new_id, &selected, layer);

            entry_points = candidates.into_iter().map(|c| c.id).collect();
        }

        if new_level > current_max {
            self.entry_point = Some(new_id);
            self.max_layer = new_level;
        }

        Ok(())
    }

    /// Find the k nearest neighbors of `query`. Based on paper's algorithm 5.
    pub fn search_knn(
        &self,
        query: &[f32],
        k: usize,
        ef: usize,
    ) -> Result<Vec<(Option<Label>, NodeId, f32)>, String> {
        self.assert_vector_size(query)?;

        let ep = match self.entry_point {
            Some(id) => id,
            None => return Ok(vec![]),
        };

        let ef = ef.max(k);
        let mut entry_points = vec![ep];

        for layer in (1..=self.max_layer).rev() {
            let results = self.search_layer(query, &entry_points, 1, layer);
            entry_points = results.into_iter().map(|c| c.id).collect();
            if entry_points.is_empty() {
                entry_points = vec![ep];
            }
        }

        let results = self.search_layer(query, &entry_points, ef, 0);

        Ok(results
            .into_iter()
            .take(k)
            .map(|c| (self.nodes[c.id].label, c.id, c.dist))
            .collect())
    }

    fn assert_vector_size(&self, data: &[f32]) -> Result<(), String> {
        if data.len() != self.vector_size {
            return Err(format!(
                "vector length mismatch: expected {}, got {}",
                self.vector_size,
                data.len()
            ));
        }
        Ok(())
    }

    fn obtain_m(&self, layer: usize) -> usize {
        if layer == 0 {
            self.m_max0
        } else {
            self.m
        }
    }

    fn dist(&self, a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f32>()
            .sqrt()
    }

    fn dist_to_node(&self, query: &[f32], node_id: NodeId) -> f32 {
        self.dist(query, &self.nodes[node_id].data)
    }
}

// TESTIN DEBUG
impl std::fmt::Debug for Hnsw {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        fn fmt_slice_f32(v: &[f32]) -> String {
            let inner: Vec<String> = v.iter().map(|x| format!("{x:.3}")).collect();
            format!("[{}]", inner.join(", "))
        }

        fn fmt_neighbors(layers: &[Vec<NodeId>]) -> String {
            let parts: Vec<String> = layers
                .iter()
                .map(|layer| {
                    let ids: Vec<String> = layer.iter().map(|id| id.to_string()).collect();
                    format!("[{}]", ids.join(", "))
                })
                .collect();
            format!("[{}]", parts.join(", "))
        }

        writeln!(f, "Hnsw {{")?;
        writeln!(
            f,
            "    vector_size={}  m={}  m_max0={}  ef_construction={}  ml={:.4}  max_layer={}  entry_point={:?}",
            self.vector_size, self.m, self.m_max0, self.ef_construction,
            self.ml, self.max_layer, self.entry_point,
        )?;

        // label_to_id — one k-v per line, sorted for deterministic output
        writeln!(f, "    label_to_id ({}):", self._label_to_id.len())?;
        let mut pairs: Vec<_> = self._label_to_id.iter().collect();
        pairs.sort_by_key(|(k, _)| *k);
        for (label, node_id) in pairs {
            writeln!(f, "        {label} => {node_id}")?;
        }

        // nodes — one per line, inner vecs compact
        writeln!(f, "    nodes ({}):", self.nodes.len())?;
        for (id, node) in self.nodes.iter().enumerate() {
            let data = fmt_slice_f32(&node.data);
            let neighbors = fmt_neighbors(&node.neighbors);
            writeln!(
                f,
                "        [{id}] label={:?}  max_layer={}  data={}  neighbors={}",
                node.label, node._max_layer, data, neighbors,
            )?;
        }

        write!(f, "}}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_distribution_is_exponential() {
        let idx = Hnsw::new(16, 200, 1);
        let n = 10_000;
        let mut counts = vec![0usize; 64];

        for _ in 0..n {
            let level = idx.random_level();
            counts[level] += 1;
        }

        // With M=16: P(l=0) ~93.75%, P(l=1) ~5.86%
        let p0 = counts[0] as f64 / n as f64;
        let p1 = counts[1] as f64 / n as f64;

        assert!(p0 > 0.90 && p0 < 0.97, "P(level=0) was {p0:.3}, expected ~0.9375");
        assert!(p1 > 0.03 && p1 < 0.09, "P(level=1) was {p1:.3}, expected ~0.0586");

        println!("Layer distribution (n={n}):");
        for (i, &c) in counts.iter().enumerate().take(5) {
            println!("  layer {i}: {} ({:.1}%)", c, 100.0 * c as f64 / n as f64);
        }
    }

    #[test]
    fn insert_single_element_returns_itself_with_zero_distance() {
        let mut idx = Hnsw::new(4, 20, 3);
        idx.insert(Some(42), vec![1.0, 2.0, 3.0]).unwrap();

        assert_eq!(idx.len(), 1);
        assert_eq!(idx.entry_point, Some(0));

        let results = idx.search_knn(&[1.0, 2.0, 3.0], 1, 1).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, Some(42));
        assert!(results[0].2 < 1e-6, "distance to self should be ~0");
    }

    #[test]
    fn nearest_neighbor_of_each_point_is_itself() {
        let mut idx = Hnsw::new(4, 50, 2);

        let points: Vec<Vec<f32>> = (0..10).map(|i| vec![i as f32 * 10.0, 0.0]).collect();

        for (label, p) in points.iter().enumerate() {
            idx.insert(Some(label as Label), p.clone()).unwrap();
        }

        for (label, p) in points.iter().enumerate() {
            let results = idx.search_knn(p, 1, 10).unwrap();
            assert!(!results.is_empty(), "search returned nothing for label {label}");
            assert_eq!(
                results[0].0,
                Some(label as Label),
                "nearest neighbor of point {label} should be itself"
            );
            assert!(results[0].2 < 1e-6, "distance to self should be ~0");
        }
    }

    #[test]
    fn search_results_are_ordered_by_ascending_distance() {
        let mut idx = Hnsw::new(4, 50, 2);

        for i in 1..=5u64 {
            idx.insert(Some(i), vec![i as f32, 0.0]).unwrap();
        }

        let results = idx.search_knn(&[0.0, 0.0], 5, 10).unwrap();
        assert_eq!(results.len(), 5);

        for (i, (label, _node_id, dist)) in results.iter().enumerate() {
            assert_eq!(*label, Some((i + 1) as Label), "wrong ordering at position {i}");
            let expected_dist = (i + 1) as f32;
            assert!(
                (dist - expected_dist).abs() < 1e-5,
                "wrong distance at position {i}: got {dist}, expected {expected_dist}"
            );
        }
    }

    #[test]
    fn recall_at_1_exceeds_90_percent_on_random_vectors() {
        use std::collections::HashMap;

        let n = 200usize;
        let dim = 16usize;
        let mut idx = Hnsw::new(16, 200, dim);

        let mut state: u64 = 12345;
        let lcg = |s: &mut u64| -> f32 {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((*s >> 33) as f32) / (u32::MAX as f32)
        };

        let mut all_vecs: HashMap<Label, Vec<f32>> = HashMap::new();
        for i in 0..n {
            let v: Vec<f32> = (0..dim).map(|_| lcg(&mut state)).collect();
            all_vecs.insert(i as Label, v.clone());
            idx.insert(Some(i as Label), v).unwrap();
        }

        let brute_force_nn = |query: &[f32]| -> Label {
            all_vecs
                .iter()
                .map(|(&label, v)| {
                    let d: f32 = query
                        .iter()
                        .zip(v)
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum::<f32>();
                    (d, label)
                })
                .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap())
                .unwrap()
                .1
        };

        let mut correct = 0;
        for (label, v) in &all_vecs {
            let results = idx.search_knn(v, 1, 50).unwrap();
            if !results.is_empty() {
                let gt = brute_force_nn(v);
                if results[0].0 == Some(gt) || results[0].0 == Some(*label) {
                    correct += 1;
                }
            }
        }

        let recall = correct as f32 / n as f32;
        println!("Recall@1 on {n} random {dim}-d vectors: {recall:.3}");
        assert!(recall >= 0.90, "recall too low: {recall:.3} (expected >= 0.90)");
    }
}
