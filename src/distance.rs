use simsimd::SpatialSimilarity;

pub trait DistanceCalculator {
    /// Vectors are guaranteed to have the same length
    fn calculate(&self, v1: &[f32], v2: &[f32]) -> f32;
}

/// L2 or Euclidean (same)
pub struct L2Distance;

impl DistanceCalculator for L2Distance {
    fn calculate(&self, v1: &[f32], v2: &[f32]) -> f32 {
        f32::l2(v1, v2).unwrap_or(f64::NAN) as f32
    }
}

pub struct CosineDistance;

impl DistanceCalculator for CosineDistance {
    fn calculate(&self, v1: &[f32], v2: &[f32]) -> f32 {
        f32::cosine(v1, v2).unwrap_or(f64::NAN) as f32
    }
}

pub struct DotProductDistance;

impl DistanceCalculator for DotProductDistance {
    fn calculate(&self, v1: &[f32], v2: &[f32]) -> f32 {
        f32::dot(v1, v2).unwrap_or(f64::NAN) as f32
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Metric {
    L2,
    Cosine,
    DotProduct,
}

impl Metric {
    pub fn compute(&self, a: &[f32], b: &[f32]) -> f32 {
        match self {
            Metric::L2 => L2Distance.calculate(a, b),
            Metric::Cosine => CosineDistance.calculate(a, b),
            Metric::DotProduct => DotProductDistance.calculate(a, b),
        }
    }
}