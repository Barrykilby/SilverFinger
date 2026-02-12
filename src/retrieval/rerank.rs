//! Reranking module for improved retrieval relevance
//!
//! Implements:
//! - MMR (Maximal Marginal Relevance) for result diversity
//! - Link-based boosting for graph-aware retrieval
//! - Collection/working directory boosting
//! - Cluster-based sampling for topic diversity

use crate::storage::{Item, SearchResult, Storage};
use anyhow::Result;
use chrono::Utc;
use std::collections::{HashMap, HashSet};

/// Configuration for the reranker
#[derive(Debug, Clone)]
pub struct RerankConfig {
    /// Lambda for MMR (0 = max diversity, 1 = max relevance)
    pub mmr_lambda: f32,
    /// Boost for items matching current collection
    pub collection_boost: f32,
    /// Boost for items linked to already-selected items
    pub link_boost: f32,
    /// Weight for freshness boost based on created_at (Ebbinghaus-inspired decay)
    /// Uses a fixed half-life. Based on creation time (immutable).
    pub freshness_weight: f32,
    /// Maximum items per cluster (0 = no limit)
    pub max_per_cluster: usize,
    /// Whether to enable link boosting
    pub enable_link_boost: bool,
    /// Whether to enable cluster limiting
    pub enable_cluster_limit: bool,
    /// Anti-forgetting: number of result slots reserved for "cold" items (0 = disabled)
    pub anti_forget_slots: usize,
    /// Anti-forgetting: minimum days since last update (not updated in N days) to qualify as "cold"
    pub anti_forget_min_days: f32,
    /// Anti-forgetting: minimum score ratio vs top result to be eligible (0.0-1.0)
    pub anti_forget_min_score_ratio: f32,
}

impl Default for RerankConfig {
    fn default() -> Self {
        Self {
            mmr_lambda: 0.5,          // Balance relevance vs diversity (tuned from 0.7)
            collection_boost: 0.2,    // +20% for matching collection
            link_boost: 0.0,          // Disabled — link boost hurts nDCG (tuned from 0.15)
            freshness_weight: 0.1,    // Ebbinghaus decay: newer items get slight boost
            max_per_cluster: 2,       // Max 2 per cluster
            enable_link_boost: false,  // Disabled — tested harmful (tuned from true)
            enable_cluster_limit: true,
            anti_forget_slots: 1,           // Reserve 1 slot for cold items
            anti_forget_min_days: 7.0,      // "Cold" = not updated in 7+ days
            anti_forget_min_score_ratio: 0.3, // Must score >= 30% of top result
        }
    }
}

/// Reranker that applies diversification and boosting to search results
pub struct Reranker<'a> {
    storage: &'a Storage,
    config: RerankConfig,
}

impl<'a> Reranker<'a> {
    pub fn new(storage: &'a Storage) -> Self {
        Self {
            storage,
            config: RerankConfig::default(),
        }
    }

    pub fn with_config(storage: &'a Storage, config: RerankConfig) -> Self {
        Self { storage, config }
    }

    /// Rerank results using MMR, link boosting, collection boosting, and cluster limiting
    ///
    /// # Arguments
    /// * `candidates` - Initial ranked candidates (more than final limit)
    /// * `limit` - Final number of results to return
    /// * `collection` - Current working collection (for boosting)
    /// * `query_embedding` - Query embedding for MMR similarity
    pub fn rerank(
        &self,
        candidates: Vec<SearchResult>,
        limit: usize,
        collection: Option<&str>,
        query_embedding: Option<&[f32]>,
    ) -> Result<Vec<SearchResult>> {
        if candidates.is_empty() {
            return Ok(Vec::new());
        }

        // Step 1: Apply freshness and collection boosts
        let mut boosted = self.apply_boosts(candidates, collection);

        // Step 2: Apply MMR selection with link boosting
        let mut selected = self.mmr_select(
            &mut boosted,
            limit,
            query_embedding,
        )?;

        // Step 3: Anti-forgetting — ensure cold items surface periodically
        if self.config.anti_forget_slots > 0 && !selected.is_empty() {
            self.inject_cold_memories(&mut selected, &mut boosted, limit);
        }

        Ok(selected)
    }

    /// Inject cold (not recently updated) items into results to prevent knowledge decay.
    ///
    /// After MMR selection, checks if any selected results are "cold" (not updated in
    /// `anti_forget_min_days`). If none are, replaces the last N slots with the highest-scoring
    /// cold candidates from the remaining pool. Only candidates scoring above
    /// `anti_forget_min_score_ratio` of the top result qualify.
    fn inject_cold_memories(
        &self,
        selected: &mut Vec<SearchResult>,
        remaining: &mut Vec<SearchResult>,
        limit: usize,
    ) {
        let now = Utc::now();
        let min_days = self.config.anti_forget_min_days;
        let slots = self.config.anti_forget_slots;

        // Check how many selected results are already "cold"
        let cold_count = selected.iter().filter(|r| {
            let days = now.signed_duration_since(r.item.updated_at).num_hours().max(0) as f32 / 24.0;
            days >= min_days
        }).count();

        if cold_count >= slots {
            // Already have enough cold items in results
            return;
        }

        let needed = slots - cold_count;

        // Minimum score threshold: ratio of top selected score
        let top_score = selected.first().map(|r| r.score).unwrap_or(0.0);
        let min_score = top_score * self.config.anti_forget_min_score_ratio;

        // Find cold candidates from remaining pool
        let mut cold_candidates: Vec<(usize, f32)> = remaining.iter().enumerate()
            .filter(|(_, r)| {
                let days = now.signed_duration_since(r.item.updated_at).num_hours().max(0) as f32 / 24.0;
                days >= min_days && r.score >= min_score
            })
            .map(|(idx, r)| (idx, r.score))
            .collect();

        // Sort by score descending (best cold candidates first)
        cold_candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        // Inject up to `needed` cold items, replacing from the end of selected
        let mut injected = 0;
        for (idx_offset, (orig_idx, _score)) in cold_candidates.iter().enumerate() {
            if injected >= needed { break; }
            if selected.len() <= 1 { break; } // Never replace the top result

            // Adjust index for previously removed items
            let adjusted_idx = orig_idx - idx_offset;
            if adjusted_idx >= remaining.len() { continue; }

            let cold_memory = remaining.remove(adjusted_idx);
            tracing::debug!(
                "Anti-forget: injecting item {} (score={:.3}, last_update={})",
                &cold_memory.item.id[..8.min(cold_memory.item.id.len())],
                cold_memory.score,
                cold_memory.item.updated_at.format("%Y-%m-%d"),
            );

            // Replace the last selected item (lowest ranked)
            if selected.len() >= limit {
                selected.pop();
            }
            selected.push(cold_memory);
            injected += 1;
        }

        if injected > 0 {
            tracing::debug!("Anti-forget: injected {} cold items into results", injected);
        }
    }

    /// Apply freshness and collection boosts before MMR selection
    ///
    /// - Recency: score += decay * weight (logarithmic decay on created_at, fixed half-life)
    /// - Collection: +20% for items matching current collection (primary or via collection:X tags)
    fn apply_boosts(
        &self,
        mut candidates: Vec<SearchResult>,
        collection: Option<&str>,
    ) -> Vec<SearchResult> {
        let now = Utc::now();

        for result in &mut candidates {
            // Freshness boost: Ebbinghaus-inspired decay based on creation time
            // Uses a fixed half-life of 14 days.
            // Based on created_at (immutable), NOT updated_at (feedback loop).
            //
            // Half-life: 14 days (fixed)
            // Examples: 1d: +0.098, 7d: +0.081, 30d: +0.046, 90d: +0.018
            if self.config.freshness_weight > 0.0 {
                let days_since_created = now
                    .signed_duration_since(result.item.created_at)
                    .num_hours()
                    .max(0) as f32
                    / 24.0;
                let half_life = 14.0;
                let decay = 1.0 / (1.0 + (days_since_created / half_life).powf(1.5));
                result.score += decay * self.config.freshness_weight;
            }
        }

        // Apply collection boost
        let Some(coll) = collection else {
            candidates.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
            return candidates;
        };

        let coll_lower = coll.to_lowercase();
        let collection_tag = format!("collection:{}", coll_lower);

        for result in &mut candidates {
            let primary_match = result.item.collection.to_lowercase() == coll_lower;

            let tag_match = result.item.tags.iter()
                .any(|t| t.to_lowercase() == collection_tag);

            if primary_match || tag_match {
                result.score += self.config.collection_boost;
                tracing::debug!(
                    "Collection boost +{:.2} for item {} ({})",
                    self.config.collection_boost,
                    &result.item.id[..8],
                    if primary_match { "primary" } else { "tag" }
                );
            }
        }

        // Re-sort after boosting
        candidates.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        candidates
    }

    /// MMR (Maximal Marginal Relevance) selection with link boosting and cluster limits
    ///
    /// MMR balances relevance and diversity:
    /// MMR(d) = lambda * Sim(d, query) - (1-lambda) * max(Sim(d, selected))
    fn mmr_select(
        &self,
        candidates: &mut Vec<SearchResult>,
        limit: usize,
        query_embedding: Option<&[f32]>,
    ) -> Result<Vec<SearchResult>> {
        let mut selected: Vec<SearchResult> = Vec::with_capacity(limit);
        let mut selected_ids: HashSet<String> = HashSet::new();
        let mut linked_ids: HashSet<String> = HashSet::new();
        let mut cluster_counts: HashMap<String, usize> = HashMap::new();

        // Pre-fetch cluster memberships for all candidates
        let cluster_map = self.get_cluster_memberships(candidates)?;

        while selected.len() < limit && !candidates.is_empty() {
            let mut best_idx = 0;
            let mut best_mmr_score = f32::NEG_INFINITY;

            for (idx, candidate) in candidates.iter().enumerate() {
                // Skip if cluster limit exceeded
                if self.config.enable_cluster_limit && self.config.max_per_cluster > 0 {
                    if let Some(clusters) = cluster_map.get(&candidate.item.id) {
                        let mut exceeds_limit = false;
                        for cluster_id in clusters {
                            let count = cluster_counts.get(cluster_id).copied().unwrap_or(0);
                            if count >= self.config.max_per_cluster {
                                exceeds_limit = true;
                                break;
                            }
                        }
                        if exceeds_limit {
                            continue;
                        }
                    }
                }

                // Calculate MMR score
                let relevance = candidate.score;

                // Calculate diversity penalty (similarity to already selected)
                let diversity_penalty = if selected.is_empty() {
                    0.0
                } else {
                    self.max_similarity_to_selected(&candidate.item, &selected, query_embedding)
                };

                // Link boost: if this candidate is linked to any selected item
                let link_bonus = if self.config.enable_link_boost && linked_ids.contains(&candidate.item.id) {
                    self.config.link_boost
                } else {
                    0.0
                };

                // MMR formula with link boost
                let mmr_score = self.config.mmr_lambda * (relevance + link_bonus)
                    - (1.0 - self.config.mmr_lambda) * diversity_penalty;

                if mmr_score > best_mmr_score {
                    best_mmr_score = mmr_score;
                    best_idx = idx;
                }
            }

            // Select the best candidate
            let chosen = candidates.remove(best_idx);
            let chosen_id = chosen.item.id.clone();

            // Update cluster counts
            if let Some(clusters) = cluster_map.get(&chosen_id) {
                for cluster_id in clusters {
                    *cluster_counts.entry(cluster_id.clone()).or_insert(0) += 1;
                }
            }

            // Fetch linked items and add to boost set
            if self.config.enable_link_boost {
                if let Ok(links) = self.storage.get_links_from(&chosen_id) {
                    for link in links {
                        if !selected_ids.contains(&link.to_id) {
                            linked_ids.insert(link.to_id);
                        }
                    }
                }
                if let Ok(links) = self.storage.get_links_to(&chosen_id) {
                    for link in links {
                        if !selected_ids.contains(&link.from_id) {
                            linked_ids.insert(link.from_id);
                        }
                    }
                }
            }

            selected_ids.insert(chosen_id);
            selected.push(chosen);
        }

        Ok(selected)
    }

    /// Calculate maximum cosine similarity between a candidate and selected items
    fn max_similarity_to_selected(
        &self,
        candidate: &Item,
        selected: &[SearchResult],
        _query_embedding: Option<&[f32]>,
    ) -> f32 {
        let Some(ref candidate_emb) = candidate.embedding else {
            return 0.0;
        };

        let mut max_sim = 0.0f32;

        for sel in selected {
            if let Some(ref sel_emb) = sel.item.embedding {
                let sim = cosine_similarity(candidate_emb, sel_emb);
                max_sim = max_sim.max(sim);
            }
        }

        max_sim
    }

    /// Get cluster memberships for all candidates
    fn get_cluster_memberships(
        &self,
        candidates: &[SearchResult],
    ) -> Result<HashMap<String, Vec<String>>> {
        let mut cluster_map: HashMap<String, Vec<String>> = HashMap::new();

        for candidate in candidates {
            if let Ok(clusters) = self.storage.get_item_clusters(&candidate.item.id) {
                let cluster_ids: Vec<String> = clusters.into_iter().map(|(id, _)| id).collect();
                cluster_map.insert(candidate.item.id.clone(), cluster_ids);
            }
        }

        Ok(cluster_map)
    }
}

/// Cosine similarity between two vectors
fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    crate::shared::cosine_similarity(a, b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration;

    fn make_result(id: &str, score: f32, days_since_update: i64) -> SearchResult {
        let now = Utc::now();
        let mut item = Item::new(format!("Content for {}", id), "test".to_string());
        item.id = id.to_string();
        item.embedding = None;
        item.created_at = now - Duration::days(days_since_update + 10);
        item.updated_at = now - Duration::days(days_since_update);
        SearchResult {
            item,
            score,
            vector_score: Some(score),
            keyword_score: None,
        }
    }

    #[test]
    fn test_cosine_similarity_identical() {
        let v = vec![1.0, 0.0, 0.0];
        assert!((cosine_similarity(&v, &v) - 1.0).abs() < 0.001);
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
    fn test_inject_cold_memories_replaces_last_slot() {
        let config = RerankConfig {
            anti_forget_slots: 1,
            anti_forget_min_days: 7.0,
            anti_forget_min_score_ratio: 0.3,
            ..Default::default()
        };

        // Build "selected" results: all recently updated (< 7 days)
        let mut selected = vec![
            make_result("hot1", 0.9, 0),
            make_result("hot2", 0.8, 1),
            make_result("hot3", 0.7, 2),
        ];

        // Remaining pool: one cold item (30 days old, decent score)
        let mut remaining = vec![
            make_result("cold1", 0.5, 30),
        ];

        let storage = Storage::open_in_memory().unwrap();
        let reranker = Reranker::with_config(&storage, config);

        reranker.inject_cold_memories(&mut selected, &mut remaining, 3);

        // Should have replaced last slot with cold item
        assert_eq!(selected.len(), 3);
        assert_eq!(selected[0].item.id, "hot1");
        assert_eq!(selected[1].item.id, "hot2");
        assert_eq!(selected[2].item.id, "cold1"); // Replaced hot3
    }

    #[test]
    fn test_inject_cold_memories_skips_if_already_cold() {
        let config = RerankConfig {
            anti_forget_slots: 1,
            anti_forget_min_days: 7.0,
            anti_forget_min_score_ratio: 0.3,
            ..Default::default()
        };

        // Selected already has a cold item
        let mut selected = vec![
            make_result("hot1", 0.9, 0),
            make_result("hot2", 0.8, 1),
            make_result("old1", 0.7, 14), // Already cold
        ];

        let mut remaining = vec![
            make_result("cold2", 0.5, 30),
        ];

        let storage = Storage::open_in_memory().unwrap();
        let reranker = Reranker::with_config(&storage, config);

        reranker.inject_cold_memories(&mut selected, &mut remaining, 3);

        // No injection needed — old1 is already cold
        assert_eq!(selected.len(), 3);
        assert_eq!(selected[2].item.id, "old1"); // Unchanged
        assert_eq!(remaining.len(), 1); // cold2 not consumed
    }

    #[test]
    fn test_inject_cold_memories_respects_min_score() {
        let config = RerankConfig {
            anti_forget_slots: 1,
            anti_forget_min_days: 7.0,
            anti_forget_min_score_ratio: 0.5, // Must score >= 50% of top
            ..Default::default()
        };

        let mut selected = vec![
            make_result("hot1", 1.0, 0),
            make_result("hot2", 0.8, 1),
            make_result("hot3", 0.7, 2),
        ];

        // Cold item scores 0.3, but min is 0.5 * 1.0 = 0.5
        let mut remaining = vec![
            make_result("cold_low", 0.3, 30),
        ];

        let storage = Storage::open_in_memory().unwrap();
        let reranker = Reranker::with_config(&storage, config);

        reranker.inject_cold_memories(&mut selected, &mut remaining, 3);

        // No injection — cold item's score too low
        assert_eq!(selected.len(), 3);
        assert_eq!(selected[2].item.id, "hot3"); // Unchanged
    }

    #[test]
    fn test_inject_cold_memories_disabled_when_zero_slots() {
        let config = RerankConfig {
            anti_forget_slots: 0,
            ..Default::default()
        };

        let mut selected = vec![
            make_result("hot1", 0.9, 0),
        ];
        let mut remaining = vec![
            make_result("cold1", 0.5, 30),
        ];

        let storage = Storage::open_in_memory().unwrap();
        let reranker = Reranker::with_config(&storage, config);

        reranker.inject_cold_memories(&mut selected, &mut remaining, 1);

        // Disabled — nothing should change
        assert_eq!(selected[0].item.id, "hot1");
    }
}
