//! Hybrid retrieval combining vector and keyword search

use crate::config::Config;
use crate::embeddings::EmbeddingModel;
use crate::storage::{SearchResult, Storage};
use anyhow::Result;
use std::collections::{HashMap, HashSet};

use super::spreading::{self, SpreadingConfig};
use super::{expand_query_terms, get_adaptive_weights, CrossEncoder, KeywordSearch, Reranker, RerankConfig, VectorSearch};

/// Parameter overrides for tuning experiments
#[derive(Debug, Clone)]
pub struct TuneOverrides {
    /// Fixed vector/keyword weights (bypasses adaptive weighting)
    pub fixed_weights: Option<(f32, f32)>,
    /// Custom rerank config
    pub rerank_config: Option<RerankConfig>,
    /// Override candidate pool size
    pub candidate_pool: Option<usize>,
}

impl Default for TuneOverrides {
    fn default() -> Self {
        Self {
            fixed_weights: None,
            rerank_config: None,
            candidate_pool: None,
        }
    }
}

/// Hybrid retriever combining vector and keyword search with score fusion
pub struct HybridRetriever<'a> {
    storage: &'a Storage,
    embedding_model: &'a EmbeddingModel,
    cross_encoder: Option<&'a CrossEncoder>,
    vector_weight: f32,
    keyword_weight: f32,
    candidate_pool: usize,
}

impl<'a> HybridRetriever<'a> {
    /// Create a new hybrid retriever
    pub fn new(storage: &'a Storage, embedding_model: &'a EmbeddingModel, config: &Config) -> Self {
        Self {
            storage,
            embedding_model,
            cross_encoder: None,
            vector_weight: config.retrieval.vector_weight,
            keyword_weight: config.retrieval.keyword_weight,
            candidate_pool: config.retrieval.candidate_pool,
        }
    }

    /// Add a cross-encoder for second-stage reranking
    pub fn with_cross_encoder(mut self, cross_encoder: &'a CrossEncoder) -> Self {
        self.cross_encoder = Some(cross_encoder);
        self
    }

    /// Search for relevant memories using hybrid retrieval
    pub fn search(&self, query: &str, limit: usize) -> Result<Vec<SearchResult>> {
        // Use same query for both vector and keyword (legacy behavior)
        self.search_with_rerank(query, query, limit, None)
    }

    /// Search with collection context for boosting
    pub fn search_with_collection(
        &self,
        query: &str,
        limit: usize,
        collection: Option<&str>,
    ) -> Result<Vec<SearchResult>> {
        self.search_with_rerank(query, query, limit, collection)
    }

    /// Search with separate queries for precision vs recall
    ///
    /// - `current_query`: The user's current prompt (used for keyword search - precision)
    /// - `enriched_query`: Current + recent context (used for vector search - recall)
    ///
    /// Uses adaptive weighting based on query characteristics:
    /// - Named entities, project names: 50/50 balanced
    /// - Dates, numbers: 40/60 keyword-biased
    /// - Questions, long queries: 70/30 semantic-biased
    pub fn search_with_context(
        &self,
        current_query: &str,
        enriched_query: &str,
        limit: usize,
    ) -> Result<Vec<SearchResult>> {
        self.search_with_rerank(current_query, enriched_query, limit, None)
    }

    /// Full search with weighted fusion, MMR reranking, collection boosting, and cluster limits
    ///
    /// RRF was tested and rejected — it discards raw scores which contain valuable signal
    /// for a small corpus. Min-max normalization + weighted sum preserves score semantics
    /// and benchmarks significantly better (0.922 vs 0.740 nDCG@5).
    pub fn search_with_rerank(
        &self,
        current_query: &str,
        enriched_query: &str,
        limit: usize,
        collection: Option<&str>,
    ) -> Result<Vec<SearchResult>> {
        let vector_weight = self.vector_weight;
        let keyword_weight = self.keyword_weight;

        // Generate embedding from enriched context (broader semantic recall)
        let query_embedding = self.embedding_model.embed(enriched_query)?;

        // Vector search uses enriched context for better recall
        let vector_search = VectorSearch::new(self.storage);
        let vector_results = vector_search.search(&query_embedding, self.candidate_pool)?;

        // Keyword search uses current query only for precision on exact matches
        let keyword_search = KeywordSearch::new(self.storage);
        let keyword_results = keyword_search.search(current_query, self.candidate_pool)?;

        // Min-max normalize scores to [0, 1] then weighted sum
        let vector_scores = normalize_scores(&vector_results);
        let keyword_scores = normalize_scores(&keyword_results);

        let mut fused_scores: HashMap<String, (f32, Option<f32>, Option<f32>)> = HashMap::new();

        for (id, score) in &vector_scores {
            let entry = fused_scores.entry(id.clone()).or_insert((0.0, None, None));
            entry.0 += score * vector_weight;
            entry.1 = Some(*score);
        }

        for (id, score) in &keyword_scores {
            let entry = fused_scores.entry(id.clone()).or_insert((0.0, None, None));
            entry.0 += score * keyword_weight;
            entry.2 = Some(*score);
        }

        // Sort by fused score
        let mut ranked: Vec<_> = fused_scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1 .0.partial_cmp(&a.1 .0).unwrap_or(std::cmp::Ordering::Equal));

        // Spreading activation: expand candidate pool with graph-connected cards
        let seed_count = ranked.len().min(20);
        let seeds: Vec<(String, f32)> = ranked[..seed_count]
            .iter()
            .map(|(id, (score, _, _))| (id.clone(), *score))
            .collect();
        let activated = spreading::activate(self.storage, &seeds, &SpreadingConfig::default())?;

        // Merge activated cards into ranked list (don't override existing entries)
        let mut existing_ids: HashSet<String> = ranked.iter().map(|(id, _)| id.clone()).collect();
        for (id, activation_score) in &activated {
            if !existing_ids.contains(id) {
                // Scale activation scores — they're supplementary candidates
                ranked.push((id.clone(), (*activation_score * 0.5, None, None)));
                existing_ids.insert(id.clone());
            }
        }

        // Re-sort after adding activated cards
        ranked.sort_by(|a, b| b.1 .0.partial_cmp(&a.1 .0).unwrap_or(std::cmp::Ordering::Equal));

        // Get candidates for reranking (3x limit or at least candidate_pool)
        let rerank_pool = (limit * 3).max(self.candidate_pool);
        ranked.truncate(rerank_pool);
        let ids: Vec<String> = ranked.iter().map(|(id, _)| id.clone()).collect();

        // Batch fetch all items in a single query
        let items = self.storage.get_items_batch(&ids)?;
        let item_map: HashMap<String, _> = items.into_iter().map(|c| (c.id.clone(), c)).collect();

        // Build candidate results for reranking
        let mut candidates = Vec::with_capacity(ranked.len());
        for (id, (score, vector_score, keyword_score)) in ranked {
            if let Some(item) = item_map.get(&id) {
                candidates.push(SearchResult {
                    item: item.clone(),
                    score,
                    vector_score,
                    keyword_score,
                });
            }
        }

        // Compute fusion confidence BEFORE cross-encoder (which normalizes everything)
        let fusion_confidence = {
            let top_n = candidates.len().min(3);
            if top_n > 0 {
                candidates[..top_n].iter().map(|c| c.score).sum::<f32>() / top_n as f32
            } else {
                0.0
            }
        };

        // Cross-encoder reranking: rescore top candidates with query-doc pair scoring
        let mut candidates = if let Some(cross_encoder) = self.cross_encoder {
            cross_encoder_rescore(cross_encoder, current_query, candidates)?
        } else {
            candidates
        };

        // Adaptive query expansion: if initial results have low confidence,
        // broaden the search with fuzzy keyword variants to find related memories.
        // "Drawing on experiences of other things" when lacking direct knowledge.
        candidates = self.maybe_expand_search(
            current_query,
            candidates,
            fusion_confidence,
        )?;

        // Apply reranking with MMR, collection boosting, cluster limits
        let reranker = Reranker::new(self.storage);
        let results = reranker.rerank(
            candidates,
            limit,
            collection,
            Some(&query_embedding),
        )?;

        Ok(results)
    }

    /// Search with tunable parameter overrides (for hyperparameter tuning)
    ///
    /// Like `search_with_rerank` but accepts overrides for weights, rerank config, and pool size.
    /// Skips access timestamp updates to avoid mutating the database during tuning.
    pub fn search_tuned(
        &self,
        current_query: &str,
        enriched_query: &str,
        limit: usize,
        collection: Option<&str>,
        overrides: &TuneOverrides,
    ) -> Result<Vec<SearchResult>> {
        let (vector_weight, keyword_weight) = if let Some((vw, kw)) = overrides.fixed_weights {
            (vw, kw)
        } else {
            let weights = get_adaptive_weights(current_query);
            (weights.vector_weight, weights.keyword_weight)
        };

        let pool = overrides.candidate_pool.unwrap_or(self.candidate_pool);

        let query_embedding = self.embedding_model.embed(enriched_query)?;

        let vector_search = VectorSearch::new(self.storage);
        let vector_results = vector_search.search(&query_embedding, pool)?;

        let keyword_search = KeywordSearch::new(self.storage);
        let keyword_results = keyword_search.search(current_query, pool)?;

        let vector_scores = normalize_scores(&vector_results);
        let keyword_scores = normalize_scores(&keyword_results);

        let mut fused_scores: HashMap<String, (f32, Option<f32>, Option<f32>)> = HashMap::new();

        for (id, score) in &vector_scores {
            let entry = fused_scores.entry(id.clone()).or_insert((0.0, None, None));
            entry.0 += score * vector_weight;
            entry.1 = Some(*score);
        }

        for (id, score) in &keyword_scores {
            let entry = fused_scores.entry(id.clone()).or_insert((0.0, None, None));
            entry.0 += score * keyword_weight;
            entry.2 = Some(*score);
        }

        // Keyword top-2 boosting
        let keyword_top: Vec<_> = keyword_scores.iter().take(2).map(|(id, _)| id.clone()).collect();
        let fused_lookup = fused_scores.clone();

        let mut ranked: Vec<_> = fused_scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1 .0.partial_cmp(&a.1 .0).unwrap_or(std::cmp::Ordering::Equal));

        let mut top_k: Vec<_> = ranked.into_iter().take(limit + 2).collect();

        let mut insert_pos = 1;
        for kw_id in keyword_top {
            if let Some(current_pos) = top_k.iter().position(|(id, _)| id == &kw_id) {
                if current_pos > insert_pos {
                    let entry = top_k.remove(current_pos);
                    top_k.insert(insert_pos, entry);
                    insert_pos += 1;
                } else {
                    insert_pos = current_pos + 1;
                }
            } else if let Some(entry) = fused_lookup.get(&kw_id) {
                top_k.insert(insert_pos, (kw_id, *entry));
                insert_pos += 1;
            }
        }

        let rerank_pool = (limit * 3).max(pool);
        top_k.truncate(rerank_pool);
        let ids: Vec<String> = top_k.iter().map(|(id, _)| id.clone()).collect();

        let items = self.storage.get_items_batch(&ids)?;
        let item_map: HashMap<String, _> = items.into_iter().map(|c| (c.id.clone(), c)).collect();

        let mut candidates = Vec::with_capacity(top_k.len());
        for (id, (score, vector_score, keyword_score)) in top_k {
            if let Some(item) = item_map.get(&id) {
                candidates.push(SearchResult {
                    item: item.clone(),
                    score,
                    vector_score,
                    keyword_score,
                });
            }
        }

        // Cross-encoder reranking (same as search_with_rerank)
        let candidates = if let Some(cross_encoder) = self.cross_encoder {
            cross_encoder_rescore(cross_encoder, current_query, candidates)?
        } else {
            candidates
        };

        let rerank_config = overrides.rerank_config.clone().unwrap_or_default();
        let reranker = Reranker::with_config(self.storage, rerank_config);
        let results = reranker.rerank(
            candidates,
            limit,
            collection,
            Some(&query_embedding),
        )?;

        Ok(results)
    }

    /// Search using only vector similarity
    pub fn search_vector(&self, query: &str, limit: usize) -> Result<Vec<SearchResult>> {
        let query_embedding = self.embedding_model.embed(query)?;
        let vector_search = VectorSearch::new(self.storage);
        let vector_results = vector_search.search(&query_embedding, limit)?;

        // Collect IDs and scores
        let ids: Vec<String> = vector_results.iter().map(|(id, _)| id.clone()).collect();

        // Batch fetch all items
        let items = self.storage.get_items_batch(&ids)?;

        // Build a map of id -> item for efficient lookup
        let item_map: HashMap<String, _> = items.into_iter().map(|c| (c.id.clone(), c)).collect();

        // Build results maintaining the ranked order
        let mut results = Vec::with_capacity(vector_results.len());
        for (id, score) in vector_results {
            if let Some(item) = item_map.get(&id) {
                results.push(SearchResult {
                    item: item.clone(),
                    score,
                    vector_score: Some(score),
                    keyword_score: None,
                });
            }
        }

        Ok(results)
    }

    /// Search using only keyword matching
    pub fn search_keyword(&self, query: &str, limit: usize) -> Result<Vec<SearchResult>> {
        let keyword_search = KeywordSearch::new(self.storage);
        let keyword_results = keyword_search.search(query, limit)?;

        // Collect IDs and scores
        let ids: Vec<String> = keyword_results.iter().map(|(id, _)| id.clone()).collect();

        // Batch fetch all items
        let items = self.storage.get_items_batch(&ids)?;

        // Build a map of id -> item for efficient lookup
        let item_map: HashMap<String, _> = items.into_iter().map(|c| (c.id.clone(), c)).collect();

        // Build results maintaining the ranked order
        let mut results = Vec::with_capacity(keyword_results.len());
        for (id, score) in keyword_results {
            if let Some(item) = item_map.get(&id) {
                results.push(SearchResult {
                    item: item.clone(),
                    score,
                    vector_score: None,
                    keyword_score: Some(score),
                });
            }
        }

        Ok(results)
    }

    /// Confidence-gated query expansion.
    ///
    /// If the pre-cross-encoder fusion scores are low, the initial retrieval didn't find
    /// strong matches. In this case, expand the keyword search with fuzzy variants to find
    /// related memories that might use different terminology.
    ///
    /// Uses fusion scores (not cross-encoder scores) for confidence because cross-encoder
    /// uses min-max normalization within the batch, making the "best" result always ~1.0.
    /// Fusion scores represent actual cosine similarity + keyword overlap.
    ///
    /// Only triggers on the slow path (low confidence) — fast path exits immediately.
    fn maybe_expand_search(
        &self,
        query: &str,
        mut candidates: Vec<SearchResult>,
        fusion_confidence: f32,
    ) -> Result<Vec<SearchResult>> {
        // Fusion scores are weighted sums of normalized vector + keyword scores.
        // A good match typically has fusion score > 0.5.
        // Threshold 0.35 = "the top-3 results barely match"
        const EXPANSION_THRESHOLD: f32 = 0.35;

        if fusion_confidence >= EXPANSION_THRESHOLD {
            return Ok(candidates); // Fast path: results look good
        }

        // Slow path: expand keyword search with fuzzy variants
        let query_words: Vec<String> = query
            .split_whitespace()
            .map(|w| w.to_lowercase())
            .filter(|w| w.len() >= 3) // Skip very short words
            .collect();

        if query_words.is_empty() {
            return Ok(candidates);
        }

        let expanded_terms = expand_query_terms(&query_words);
        let expanded_query = expanded_terms.join(" ");

        // Run expanded keyword search
        let keyword_search = KeywordSearch::new(self.storage);
        let expanded_results = keyword_search.search(&expanded_query, self.candidate_pool)?;

        // Find new candidates not already in the pool
        let existing_ids: HashSet<String> = candidates.iter().map(|c| c.item.id.clone()).collect();
        let new_ids: Vec<(String, f32)> = expanded_results
            .into_iter()
            .filter(|(id, _)| !existing_ids.contains(id))
            .collect();

        if new_ids.is_empty() {
            return Ok(candidates);
        }

        // Fetch items for new candidates
        let fetch_ids: Vec<String> = new_ids.iter().map(|(id, _)| id.clone()).collect();
        let items = self.storage.get_items_batch(&fetch_ids)?;
        let item_map: HashMap<String, _> = items.into_iter().map(|c| (c.id.clone(), c)).collect();

        let mut new_candidates: Vec<SearchResult> = Vec::new();
        for (id, kw_score) in &new_ids {
            if let Some(item) = item_map.get(id) {
                // Scale expansion results below the main results
                let scaled_score = kw_score * 0.3 * self.keyword_weight;
                new_candidates.push(SearchResult {
                    item: item.clone(),
                    score: scaled_score,
                    vector_score: None,
                    keyword_score: Some(*kw_score),
                });
            }
        }

        // Score new candidates with cross-encoder if available
        if let Some(cross_encoder) = self.cross_encoder {
            if !new_candidates.is_empty() {
                new_candidates = cross_encoder_rescore(cross_encoder, query, new_candidates)?;
                // Scale cross-encoder scores down since these are expansion results
                for c in &mut new_candidates {
                    c.score *= 0.7;
                }
            }
        }

        candidates.extend(new_candidates);
        candidates.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));

        Ok(candidates)
    }
}

/// Rescore candidates using a cross-encoder model.
///
/// Takes the top candidates (up to 20), scores each (query, doc.content) pair
/// with the cross-encoder, then replaces the fusion score with the cross-encoder score.
/// Candidates beyond the top 20 keep their original scores but are penalized
/// to sort below cross-encoder-scored results.
fn cross_encoder_rescore(
    cross_encoder: &CrossEncoder,
    query: &str,
    mut candidates: Vec<SearchResult>,
) -> Result<Vec<SearchResult>> {
    if candidates.is_empty() {
        return Ok(candidates);
    }

    // Only cross-encode top 20 candidates (latency constraint)
    let ce_count = candidates.len().min(20);

    let docs: Vec<&str> = candidates[..ce_count]
        .iter()
        .map(|c| c.item.content.as_str())
        .collect();

    let ce_scores = cross_encoder.score_batch(query, &docs)?;

    // Normalize cross-encoder scores to [0, 1]
    let ce_max = ce_scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let ce_min = ce_scores.iter().cloned().fold(f32::INFINITY, f32::min);
    let ce_range = ce_max - ce_min;

    for (i, ce_score) in ce_scores.into_iter().enumerate() {
        let normalized = if ce_range > 0.0 {
            (ce_score - ce_min) / ce_range
        } else {
            1.0
        };
        candidates[i].score = normalized;
    }

    // Penalize non-cross-encoded candidates so they sort below
    for c in candidates[ce_count..].iter_mut() {
        c.score *= 0.5; // Halve original score
    }

    // Re-sort by new scores
    candidates.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));

    Ok(candidates)
}

/// Normalize scores to [0, 1] range using min-max normalization
fn normalize_scores(scores: &[(String, f32)]) -> Vec<(String, f32)> {
    if scores.is_empty() {
        return Vec::new();
    }

    let max_score = scores
        .iter()
        .map(|(_, s)| *s)
        .fold(f32::NEG_INFINITY, f32::max);

    let min_score = scores
        .iter()
        .map(|(_, s)| *s)
        .fold(f32::INFINITY, f32::min);

    let range = max_score - min_score;

    if range <= 0.0 {
        // All scores are the same, return 1.0 for all
        return scores.iter().map(|(id, _)| (id.clone(), 1.0)).collect();
    }

    scores
        .iter()
        .map(|(id, score)| (id.clone(), (score - min_score) / range))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normalize_scores() {
        let scores = vec![
            ("a".to_string(), 0.5),
            ("b".to_string(), 0.8),
            ("c".to_string(), 0.2),
        ];

        let normalized = normalize_scores(&scores);

        // Find the entries
        let a = normalized.iter().find(|(id, _)| id == "a").unwrap().1;
        let b = normalized.iter().find(|(id, _)| id == "b").unwrap().1;
        let c = normalized.iter().find(|(id, _)| id == "c").unwrap().1;

        // b should be 1.0 (max), c should be 0.0 (min)
        assert!((b - 1.0).abs() < 0.001);
        assert!((c - 0.0).abs() < 0.001);
        assert!(a > c && a < b);
    }

    #[test]
    fn test_normalize_empty() {
        let scores: Vec<(String, f32)> = vec![];
        let normalized = normalize_scores(&scores);
        assert!(normalized.is_empty());
    }

    #[test]
    fn test_normalize_same_scores() {
        let scores = vec![
            ("a".to_string(), 0.5),
            ("b".to_string(), 0.5),
            ("c".to_string(), 0.5),
        ];

        let normalized = normalize_scores(&scores);

        for (_, score) in normalized {
            assert!((score - 1.0).abs() < 0.001);
        }
    }
}
