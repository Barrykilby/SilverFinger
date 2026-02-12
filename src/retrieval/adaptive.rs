//! Adaptive weighting for hybrid search
//!
//! Adjusts vector/keyword weights based on query characteristics:
//! - Default: 70/30 vector/keyword (semantic bias)
//! - Named entities: 50/50 (balanced for exact matches)
//! - Short specific queries: 50/50 (likely looking for something specific)
//! - Long natural queries: 70/30 (semantic understanding)
//! - Numeric/date queries: 40/60 (keyword precision)

use regex::Regex;
use std::sync::LazyLock;

/// Weight configuration for hybrid search
#[derive(Debug, Clone, Copy)]
pub struct SearchWeights {
    pub vector_weight: f32,
    pub keyword_weight: f32,
}

impl SearchWeights {
    pub fn new(vector: f32, keyword: f32) -> Self {
        Self {
            vector_weight: vector,
            keyword_weight: keyword,
        }
    }

    /// Default semantic-biased weights (70/30)
    pub fn default_semantic() -> Self {
        Self::new(0.70, 0.30)
    }

    /// Balanced weights for entity queries (50/50)
    pub fn balanced() -> Self {
        Self::new(0.50, 0.50)
    }

    /// Keyword-biased for numeric/date queries (40/60)
    pub fn keyword_biased() -> Self {
        Self::new(0.40, 0.60)
    }

    /// Strong semantic for noisy keyword results (80/20)
    pub fn strong_semantic() -> Self {
        Self::new(0.80, 0.20)
    }
}

impl Default for SearchWeights {
    fn default() -> Self {
        Self::default_semantic()
    }
}

/// Query characteristics that influence weight selection
#[derive(Debug, Default)]
pub struct QueryCharacteristics {
    pub word_count: usize,
    pub has_named_entity: bool,
    pub has_numeric: bool,
    pub has_date: bool,
    pub has_project_name: bool,
    pub is_question: bool,
    pub avg_word_length: f32,
}

// Regex patterns compiled once
static DATE_PATTERN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b\d{4}[-/]\d{2}[-/]\d{2}\b|\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b").unwrap()
});

static NUMERIC_PATTERN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b\d+(\.\d+)?\b").unwrap()
});

/// Known project names (could be loaded from DB in future)
const KNOWN_PROJECTS: &[&str] = &[
    "johnny", "miyagi", "kestral", "liam", "bruce", "neo", "indy",
    "truenas", "putioarr", "tangleml", "freetime", "leisurehub",
    "mark", "reddit-brain-slug", "ipmi-viewer",
];

/// Known tool/library names that should get balanced weight
const KNOWN_ENTITIES: &[&str] = &[
    "rust", "python", "typescript", "javascript", "docker", "traefik",
    "caddy", "duckdb", "sqlite", "tokio", "claude", "git", "cargo",
    "npm", "react", "vue", "angular", "postgres", "redis", "nginx",
];

/// Analyze query and determine characteristics
pub fn analyze_query(query: &str) -> QueryCharacteristics {
    let query_lower = query.to_lowercase();
    let words: Vec<&str> = query_lower
        .split_whitespace()
        .filter(|w| w.len() > 1)
        .collect();

    let word_count = words.len();
    let avg_word_length = if word_count > 0 {
        words.iter().map(|w| w.len()).sum::<usize>() as f32 / word_count as f32
    } else {
        0.0
    };

    // Check for project names
    let has_project_name = KNOWN_PROJECTS.iter().any(|p| query_lower.contains(p));

    // Check for known entities (tools, libraries)
    let has_named_entity = has_project_name
        || KNOWN_ENTITIES.iter().any(|e| query_lower.contains(e))
        || is_likely_proper_noun(query);

    // Check for dates
    let has_date = DATE_PATTERN.is_match(query);

    // Check for numbers (but not if they're part of a date)
    let has_numeric = !has_date && NUMERIC_PATTERN.is_match(query);

    // Check if it's a question
    let is_question = query.trim().ends_with('?')
        || query_lower.starts_with("what ")
        || query_lower.starts_with("how ")
        || query_lower.starts_with("why ")
        || query_lower.starts_with("where ")
        || query_lower.starts_with("when ")
        || query_lower.starts_with("who ")
        || query_lower.starts_with("which ");

    QueryCharacteristics {
        word_count,
        has_named_entity,
        has_numeric,
        has_date,
        has_project_name,
        is_question,
        avg_word_length,
    }
}

/// Check if query looks like a proper noun (capitalized single word, or PascalCase)
fn is_likely_proper_noun(query: &str) -> bool {
    let trimmed = query.trim();
    let words: Vec<&str> = trimmed.split_whitespace().collect();

    // Single capitalized word (likely a name)
    if words.len() == 1 {
        let word = words[0];
        if word.len() >= 2 {
            let first_char = word.chars().next().unwrap();
            if first_char.is_uppercase() {
                return true;
            }
        }
    }

    // Check for PascalCase or camelCase (likely code/project names)
    if words.len() == 1 {
        let word = words[0];
        let has_mixed_case = word.chars().any(|c| c.is_uppercase())
            && word.chars().any(|c| c.is_lowercase());
        if has_mixed_case && word.len() >= 3 {
            return true;
        }
    }

    false
}

/// Determine optimal search weights based on query characteristics
pub fn determine_weights(chars: &QueryCharacteristics) -> SearchWeights {
    // Priority 1: Dates and numbers need keyword precision
    if chars.has_date || chars.has_numeric {
        return SearchWeights::keyword_biased();
    }

    // Priority 2: Named entities (projects, tools) need balanced search
    if chars.has_named_entity || chars.has_project_name {
        return SearchWeights::balanced();
    }

    // Priority 3: Very short queries (1-2 words) are likely specific lookups
    if chars.word_count <= 2 && !chars.is_question {
        return SearchWeights::balanced();
    }

    // Priority 4: Questions benefit from semantic understanding
    if chars.is_question {
        return SearchWeights::default_semantic();
    }

    // Priority 5: Long queries (5+ words) benefit from semantic
    if chars.word_count >= 5 {
        return SearchWeights::default_semantic();
    }

    // Default
    SearchWeights::default_semantic()
}

/// Convenience function: analyze query and return weights
pub fn get_adaptive_weights(query: &str) -> SearchWeights {
    let chars = analyze_query(query);
    determine_weights(&chars)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_short_entity_query() {
        let weights = get_adaptive_weights("Liam");
        assert_eq!(weights.vector_weight, 0.50);
        assert_eq!(weights.keyword_weight, 0.50);
    }

    #[test]
    fn test_project_name_query() {
        let weights = get_adaptive_weights("johnny memory system");
        assert_eq!(weights.vector_weight, 0.50);
        assert_eq!(weights.keyword_weight, 0.50);
    }

    #[test]
    fn test_date_query() {
        let weights = get_adaptive_weights("changes on 2024-01-15");
        assert_eq!(weights.vector_weight, 0.40);
        assert_eq!(weights.keyword_weight, 0.60);
    }

    #[test]
    fn test_numeric_query() {
        let weights = get_adaptive_weights("error code 500");
        assert_eq!(weights.vector_weight, 0.40);
        assert_eq!(weights.keyword_weight, 0.60);
    }

    #[test]
    fn test_question_query() {
        let weights = get_adaptive_weights("How does the daemon handle connections?");
        assert_eq!(weights.vector_weight, 0.70);
        assert_eq!(weights.keyword_weight, 0.30);
    }

    #[test]
    fn test_long_natural_query() {
        let weights = get_adaptive_weights("I need to understand the architecture of the memory system");
        assert_eq!(weights.vector_weight, 0.70);
        assert_eq!(weights.keyword_weight, 0.30);
    }

    #[test]
    fn test_capitalized_name() {
        let weights = get_adaptive_weights("Bruce");
        assert_eq!(weights.vector_weight, 0.50);
        assert_eq!(weights.keyword_weight, 0.50);
    }

    #[test]
    fn test_tool_name() {
        let weights = get_adaptive_weights("docker compose");
        assert_eq!(weights.vector_weight, 0.50);
        assert_eq!(weights.keyword_weight, 0.50);
    }
}
