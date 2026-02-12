//! Fuzzy matching using Levenshtein-based edit operations
//!
//! Generates spelling variants for typo-tolerant search by applying
//! single-character edits: deletions, transpositions, and substitutions.

use std::collections::HashSet;

/// Maximum word length for generating fuzzy variants (performance limit)
const MAX_FUZZY_LENGTH: usize = 12;

/// Minimum word length for fuzzy matching (short words have too many false positives)
const MIN_FUZZY_LENGTH: usize = 4;

/// Generate fuzzy variants of a word using edit distance 1 operations
/// Returns the original word plus variants from deletions, transpositions, and substitutions
pub fn generate_fuzzy_variants(word: &str) -> Vec<String> {
    let word_lower = word.to_lowercase();
    let mut variants = HashSet::new();

    // Always include the original
    variants.insert(word_lower.clone());

    // Skip fuzzy for very short or very long words
    if word_lower.len() < MIN_FUZZY_LENGTH || word_lower.len() > MAX_FUZZY_LENGTH {
        return variants.into_iter().collect();
    }

    let chars: Vec<char> = word_lower.chars().collect();

    // Generate deletions (what if user added an extra char?)
    // e.g., "Collson" → "Colson" (which should match "Coulson" variants)
    for i in 0..chars.len() {
        let variant: String = chars[..i].iter().chain(&chars[i + 1..]).collect();
        if variant.len() >= 3 {
            variants.insert(variant);
        }
    }

    // Generate transpositions (swapped adjacent chars)
    // e.g., "Cuolson" → "Coulson"
    for i in 0..chars.len().saturating_sub(1) {
        let mut transposed = chars.clone();
        transposed.swap(i, i + 1);
        variants.insert(transposed.into_iter().collect());
    }

    // Generate insertions (what if user missed a char?)
    // e.g., "Colson" → "Coulson" (missing 'u')
    // We insert common vowels and the chars that appear in the word
    let insert_chars: HashSet<char> = "aeiou".chars()
        .chain(chars.iter().copied())
        .collect();

    for i in 0..=chars.len() {
        for &c in &insert_chars {
            let mut inserted = chars.clone();
            inserted.insert(i, c);
            variants.insert(inserted.into_iter().collect());
        }
    }

    // Generate single-char substitutions for vowels (common typos)
    // e.g., "Colson" where 'o' could be 'ou' pattern
    let vowels = ['a', 'e', 'i', 'o', 'u'];
    for i in 0..chars.len() {
        if vowels.contains(&chars[i]) {
            for &v in &vowels {
                if v != chars[i] {
                    let mut substituted = chars.clone();
                    substituted[i] = v;
                    variants.insert(substituted.into_iter().collect());
                }
            }
        }
    }

    variants.into_iter().collect()
}

/// Calculate Levenshtein distance between two strings
pub fn levenshtein_distance(a: &str, b: &str) -> usize {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();

    let m = a_chars.len();
    let n = b_chars.len();

    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }

    // Use two rows instead of full matrix for memory efficiency
    let mut prev_row: Vec<usize> = (0..=n).collect();
    let mut curr_row = vec![0; n + 1];

    for i in 1..=m {
        curr_row[0] = i;

        for j in 1..=n {
            let cost = if a_chars[i - 1] == b_chars[j - 1] { 0 } else { 1 };

            curr_row[j] = (prev_row[j] + 1) // deletion
                .min(curr_row[j - 1] + 1)   // insertion
                .min(prev_row[j - 1] + cost); // substitution
        }

        std::mem::swap(&mut prev_row, &mut curr_row);
    }

    prev_row[n]
}

/// Check if two words are similar within a given edit distance threshold
pub fn is_similar(a: &str, b: &str, max_distance: usize) -> bool {
    let a_lower = a.to_lowercase();
    let b_lower = b.to_lowercase();

    // Quick length check - can't be within distance if lengths differ too much
    let len_diff = (a_lower.len() as isize - b_lower.len() as isize).unsigned_abs();
    if len_diff > max_distance {
        return false;
    }

    levenshtein_distance(&a_lower, &b_lower) <= max_distance
}

/// Expand a list of query terms with their fuzzy variants
pub fn expand_query_terms(terms: &[String]) -> Vec<String> {
    let mut expanded = HashSet::new();

    for term in terms {
        for variant in generate_fuzzy_variants(term) {
            expanded.insert(variant);
        }
    }

    expanded.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_levenshtein_distance() {
        assert_eq!(levenshtein_distance("", ""), 0);
        assert_eq!(levenshtein_distance("abc", ""), 3);
        assert_eq!(levenshtein_distance("", "abc"), 3);
        assert_eq!(levenshtein_distance("abc", "abc"), 0);
        assert_eq!(levenshtein_distance("abc", "abd"), 1);
        assert_eq!(levenshtein_distance("abc", "adc"), 1);
        assert_eq!(levenshtein_distance("abc", "abcd"), 1);
        assert_eq!(levenshtein_distance("colson", "coulson"), 1);
        assert_eq!(levenshtein_distance("kitten", "sitting"), 3);
    }

    #[test]
    fn test_fuzzy_variants_colson() {
        let variants = generate_fuzzy_variants("colson");

        // Should include original
        assert!(variants.contains(&"colson".to_string()));

        // Should include insertion of 'u' (coulson)
        assert!(variants.contains(&"coulson".to_string()));

        // Should include vowel substitutions
        assert!(variants.contains(&"calson".to_string()));
        assert!(variants.contains(&"celson".to_string()));
    }

    #[test]
    fn test_is_similar() {
        assert!(is_similar("colson", "coulson", 1));
        assert!(is_similar("Colson", "Coulson", 1));
        assert!(!is_similar("colson", "smith", 1));
        // Note: "teh" → "the" is distance 2 in standard Levenshtein
        // (transposition = delete + insert, not a single operation)
        assert!(is_similar("teh", "the", 2));
        assert!(!is_similar("teh", "the", 1));
        // Single char difference
        assert!(is_similar("test", "best", 1));
    }

    #[test]
    fn test_short_words_no_fuzzy() {
        // Words shorter than MIN_FUZZY_LENGTH shouldn't get variants
        let variants = generate_fuzzy_variants("cat");
        assert_eq!(variants.len(), 1);
        assert!(variants.contains(&"cat".to_string()));
    }

    #[test]
    fn test_expand_query_terms() {
        let terms = vec!["colson".to_string()];
        let expanded = expand_query_terms(&terms);

        // Should contain original and variants
        assert!(expanded.contains(&"colson".to_string()));
        assert!(expanded.contains(&"coulson".to_string()));
    }
}
