//! Embedding cache for avoiding redundant computations

use std::collections::HashMap;
use std::sync::{Arc, RwLock};

/// Simple in-memory embedding cache
pub struct EmbeddingCache {
    cache: Arc<RwLock<HashMap<String, Vec<f32>>>>,
    max_size: usize,
}

impl EmbeddingCache {
    /// Create a new cache with the given maximum size
    pub fn new(max_size: usize) -> Self {
        Self {
            cache: Arc::new(RwLock::new(HashMap::with_capacity(max_size))),
            max_size,
        }
    }

    /// Get an embedding from the cache
    pub fn get(&self, text: &str) -> Option<Vec<f32>> {
        let cache = self.cache.read().ok()?;
        cache.get(text).cloned()
    }

    /// Insert an embedding into the cache
    pub fn insert(&self, text: String, embedding: Vec<f32>) {
        if let Ok(mut cache) = self.cache.write() {
            // Simple eviction: clear half when full
            if cache.len() >= self.max_size {
                let keys_to_remove: Vec<_> = cache
                    .keys()
                    .take(self.max_size / 2)
                    .cloned()
                    .collect();
                for key in keys_to_remove {
                    cache.remove(&key);
                }
            }
            cache.insert(text, embedding);
        }
    }

    /// Get the current cache size
    pub fn len(&self) -> usize {
        self.cache.read().map(|c| c.len()).unwrap_or(0)
    }

    /// Check if cache is empty
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Clear the cache
    pub fn clear(&self) {
        if let Ok(mut cache) = self.cache.write() {
            cache.clear();
        }
    }
}

impl Default for EmbeddingCache {
    fn default() -> Self {
        Self::new(10000)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cache_operations() {
        let cache = EmbeddingCache::new(100);

        assert!(cache.get("test").is_none());

        cache.insert("test".to_string(), vec![1.0, 2.0, 3.0]);

        let retrieved = cache.get("test");
        assert!(retrieved.is_some());
        assert_eq!(retrieved.unwrap(), vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_cache_eviction() {
        let cache = EmbeddingCache::new(10);

        // Fill cache
        for i in 0..10 {
            cache.insert(format!("key{}", i), vec![i as f32]);
        }

        assert_eq!(cache.len(), 10);

        // Trigger eviction
        cache.insert("overflow".to_string(), vec![100.0]);

        // Should have evicted half
        assert!(cache.len() <= 6);
    }
}
