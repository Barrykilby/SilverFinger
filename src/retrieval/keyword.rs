//! Keyword-based search using simple text matching

use crate::storage::Storage;
use anyhow::Result;
use std::collections::HashSet;

use super::fuzzy::generate_fuzzy_variants;

use crate::shared::is_stop_word;

/// Keyword search using simple text matching
/// Falls back to LIKE queries since DuckDB FTS requires extension
pub struct KeywordSearch<'a> {
    storage: &'a Storage,
}

impl<'a> KeywordSearch<'a> {
    pub fn new(storage: &'a Storage) -> Self {
        Self { storage }
    }

    /// Search for items matching the query keywords
    /// Returns (item_id, relevance_score) pairs
    pub fn search(&self, query: &str, limit: usize) -> Result<Vec<(String, f32)>> {
        // Extract query terms with stop word filtering
        let query_terms: HashSet<_> = tokenize(query.to_owned())
            .filter(|t| !is_stop_word(t))
            .collect();

        // Expand query terms with fuzzy variants for typo tolerance
        let expanded_terms: Vec<String> = query_terms
            .iter()
            .flat_map(|term| generate_fuzzy_variants(term))
            .collect();

        // Build fuzzy query from expanded terms
        let fuzzy_query = expanded_terms.join(" ");

        // Get items from storage using LIKE search with expanded terms
        let items = self.storage.search_items_keyword(&fuzzy_query, None, limit * 2)?;

        let mut scored: Vec<(String, f32)> = items
            .into_iter()
            .map(|item| {
                let score = compute_keyword_score(&item.content, &query_terms);
                (item.id, score)
            })
            .filter(|(_, score)| *score > 0.0)
            .collect();

        // Sort by score descending
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        // Take top-k
        scored.truncate(limit);

        Ok(scored)
    }
}

/// Simple tokenization: lowercase and split on whitespace/punctuation
/// Takes owned String to enable lazy iteration without lifetime issues
fn tokenize(text: String) -> impl Iterator<Item = String> {
    TokenIterator::new(text)
}

/// Iterator that lazily produces lowercase tokens from a string
struct TokenIterator {
    text: String,
    pos: usize,
}

impl TokenIterator {
    fn new(text: String) -> Self {
        Self { text, pos: 0 }
    }
}

impl Iterator for TokenIterator {
    type Item = String;

    fn next(&mut self) -> Option<Self::Item> {
        let bytes = self.text.as_bytes();

        // Skip non-alphanumeric characters
        while self.pos < bytes.len() {
            let c = self.text[self.pos..].chars().next()?;
            if c.is_alphanumeric() {
                break;
            }
            self.pos += c.len_utf8();
        }

        if self.pos >= bytes.len() {
            return None;
        }

        // Collect alphanumeric token
        let start = self.pos;
        let mut token = String::new();

        for c in self.text[start..].chars() {
            if c.is_alphanumeric() {
                // Lowercase as we collect - avoids separate to_lowercase() allocation
                for lc in c.to_lowercase() {
                    token.push(lc);
                }
                self.pos += c.len_utf8();
            } else {
                break;
            }
        }

        // Filter tokens shorter than 2 chars
        if token.len() >= 2 {
            Some(token)
        } else {
            // Recursively get next valid token
            self.next()
        }
    }
}

/// Compute a simple BM25-like score based on term frequency
fn compute_keyword_score(content: &str, query_terms: &HashSet<String>) -> f32 {
    // tokenize() handles lowercasing internally, so pass content directly
    let content_terms: Vec<_> = tokenize(content.to_owned()).collect();

    if content_terms.is_empty() || query_terms.is_empty() {
        return 0.0;
    }

    let content_term_set: HashSet<_> = content_terms.iter().cloned().collect();

    // Count matching terms
    let matches: usize = query_terms
        .iter()
        .filter(|term| content_term_set.contains(*term))
        .count();

    if matches == 0 {
        return 0.0;
    }

    // Simple TF-IDF-like score
    // Score = (matching_terms / query_terms) * (1 / log(1 + content_length))
    let term_coverage = matches as f32 / query_terms.len() as f32;
    let length_factor = 1.0 / (1.0 + (content_terms.len() as f32).ln());

    term_coverage * length_factor
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tokenize() {
        let tokens: Vec<_> = tokenize("Hello, World! This is a test.".to_owned()).collect();
        assert!(tokens.contains(&"hello".to_string()));
        assert!(tokens.contains(&"world".to_string()));
        assert!(tokens.contains(&"test".to_string()));
        // Single-char words filtered
        assert!(!tokens.contains(&"a".to_string()));
    }

    #[test]
    fn test_keyword_score() {
        let query_terms: HashSet<_> = ["rust", "memory", "system"]
            .iter()
            .map(|s| s.to_string())
            .collect();

        let high_match = "Rust memory management system for efficient memory usage";
        let low_match = "Python web framework for building websites";

        let high_score = compute_keyword_score(high_match, &query_terms);
        let low_score = compute_keyword_score(low_match, &query_terms);

        assert!(high_score > low_score);
        assert!(high_score > 0.0);
    }
}
