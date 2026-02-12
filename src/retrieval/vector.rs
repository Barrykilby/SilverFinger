//! Vector similarity search using cosine similarity

use crate::storage::Storage;
use anyhow::Result;

/// Vector search using cosine similarity
pub struct VectorSearch<'a> {
    storage: &'a Storage,
}

impl<'a> VectorSearch<'a> {
    pub fn new(storage: &'a Storage) -> Self {
        Self { storage }
    }

    /// Search for similar vectors using DuckDB-side cosine similarity.
    /// Returns (card_id, similarity_score) pairs sorted by score descending.
    pub fn search(&self, query_embedding: &[f32], limit: usize) -> Result<Vec<(String, f32)>> {
        // Use SQL-side similarity search - no need to load all embeddings into RAM
        self.storage.find_similar_ids(query_embedding, limit, 0.0)
    }
}

/// Compute cosine similarity between two vectors
/// Assumes vectors are already normalized (returns dot product)
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }

    // For normalized vectors, cosine similarity = dot product
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Normalize a vector to unit length
pub fn normalize(v: &mut [f32]) {
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cosine_similarity() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![1.0, 0.0, 0.0];
        assert!((cosine_similarity(&a, &b) - 1.0).abs() < 0.001);

        let c = vec![0.0, 1.0, 0.0];
        assert!((cosine_similarity(&a, &c) - 0.0).abs() < 0.001);

        let d = vec![-1.0, 0.0, 0.0];
        assert!((cosine_similarity(&a, &d) - (-1.0)).abs() < 0.001);
    }

    #[test]
    fn test_normalize() {
        let mut v = vec![3.0, 4.0];
        normalize(&mut v);

        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 0.001);
    }
}
