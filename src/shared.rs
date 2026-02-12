//! Shared utilities used across multiple modules

use std::collections::HashSet;
use std::sync::LazyLock;

/// Shared stop word set for keyword filtering (O(1) lookup via HashSet)
pub static STOP_WORDS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    [
        // Articles & determiners
        "a", "an", "the", "this", "that", "these", "those",
        // Pronouns
        "i", "me", "my", "we", "us", "our", "you", "your", "he", "him", "his",
        "she", "her", "it", "its", "they", "them", "their",
        // Prepositions
        "in", "on", "at", "to", "for", "of", "with", "by", "from", "up", "down",
        "into", "onto", "about", "after", "before", "between", "under", "over",
        // Conjunctions
        "and", "or", "but", "so", "if", "then", "because", "while", "although",
        // Common verbs (auxiliaries)
        "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
        "do", "does", "did", "will", "would", "could", "should", "may", "might",
        "can", "must", "shall",
        // Adverbs & misc
        "not", "no", "yes", "just", "only", "also", "very", "too", "more", "most",
        "now", "here", "there", "when", "where", "why", "how", "what", "which",
        "who", "whom", "whose",
        // Conversational filler
        "say", "said", "like", "know", "think", "want", "need", "get", "got",
        "let", "make", "see", "go", "going", "come", "take", "give",
        // Additional words from clustering/handler lists
        "that", "such", "some", "other", "than", "through", "during", "each",
        "using", "used", "uses", "made", "needs",
    ]
    .into_iter()
    .collect()
});

/// Check if a word is a stop word (O(1) HashSet lookup)
pub fn is_stop_word(word: &str) -> bool {
    STOP_WORDS.contains(word)
}

/// Compute cosine similarity between two vectors.
///
/// This is the canonical implementation used across the codebase.
/// Handles unnormalized vectors (computes full norms).
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }

    let mut dot = 0.0f32;
    let mut norm_a = 0.0f32;
    let mut norm_b = 0.0f32;

    for i in 0..a.len() {
        dot += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }

    let denom = (norm_a.sqrt() * norm_b.sqrt()).max(1e-10);
    dot / denom
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stop_words_hashset() {
        assert!(is_stop_word("the"));
        assert!(is_stop_word("and"));
        assert!(is_stop_word("using"));
        assert!(!is_stop_word("rust"));
        assert!(!is_stop_word("database"));
    }

    #[test]
    fn test_cosine_similarity_identical() {
        let a = vec![1.0, 0.0, 0.0];
        assert!((cosine_similarity(&a, &a) - 1.0).abs() < 0.001);
    }

    #[test]
    fn test_cosine_similarity_orthogonal() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![0.0, 1.0, 0.0];
        assert!(cosine_similarity(&a, &b).abs() < 0.001);
    }

    #[test]
    fn test_cosine_similarity_opposite() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![-1.0, 0.0, 0.0];
        assert!((cosine_similarity(&a, &b) + 1.0).abs() < 0.001);
    }

    #[test]
    fn test_cosine_similarity_different_lengths() {
        assert_eq!(cosine_similarity(&[1.0], &[1.0, 2.0]), 0.0);
    }

    #[test]
    fn test_cosine_similarity_zero_vector() {
        assert_eq!(cosine_similarity(&[0.0, 0.0], &[1.0, 0.0]), 0.0);
    }
}
