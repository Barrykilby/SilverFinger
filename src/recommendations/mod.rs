//! Collaborative filtering recommendations using discorec
//!
//! Combines collaborative filtering scores with embedding similarity
//! for hybrid recommendations that handle cold-start users.

use anyhow::{Context, Result};
use discorec::{Dataset, Recommender};
use std::collections::HashMap;
use std::sync::Mutex;

use crate::storage::Storage;

/// A user interaction with an item
#[derive(Debug, Clone)]
pub struct Interaction {
    pub user_id: String,
    pub item_id: String,
    pub interaction_type: String,
    pub rating: Option<f32>,
}

/// Recommendation result
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Recommendation {
    pub item_id: String,
    pub score: f32,
    pub source: RecommendationSource,
}

/// Where a recommendation came from
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecommendationSource {
    Collaborative,
    Embedding,
    Hybrid,
}

/// Recommendation engine combining collaborative filtering with embedding similarity
pub struct RecommendationEngine {
    recommender: Mutex<Option<Recommender<String, String>>>,
}

impl RecommendationEngine {
    pub fn new() -> Self {
        Self {
            recommender: Mutex::new(None),
        }
    }

    /// Train the collaborative filtering model from interaction data.
    pub fn train(&self, interactions: &[Interaction]) -> Result<()> {
        if interactions.is_empty() {
            tracing::info!("No interactions to train on");
            return Ok(());
        }

        let mut dataset = Dataset::new();
        for interaction in interactions {
            let value = interaction.rating.unwrap_or(1.0);
            dataset.push(
                interaction.user_id.clone(),
                interaction.item_id.clone(),
                value,
            );
        }

        tracing::info!(
            "Training collaborative filter on {} interactions",
            interactions.len()
        );

        let recommender = if interactions.iter().all(|i| i.rating.is_some()) {
            Recommender::fit_explicit(&dataset)
        } else {
            Recommender::fit_implicit(&dataset)
        };

        *self
            .recommender
            .lock()
            .map_err(|_| anyhow::anyhow!("Failed to lock recommender"))? = Some(recommender);

        tracing::info!("Collaborative filter trained");
        Ok(())
    }

    /// Get recommendations for a user.
    ///
    /// If the collaborative model is trained and has data for this user,
    /// returns collaborative recommendations. Otherwise falls back to
    /// embedding-based recommendations from the storage layer.
    pub fn recommend(
        &self,
        user_id: &str,
        limit: usize,
        storage: &Storage,
        query_embedding: Option<&[f32]>,
    ) -> Result<Vec<Recommendation>> {
        let mut results = Vec::new();

        // Try collaborative filtering first
        let guard = self
            .recommender
            .lock()
            .map_err(|_| anyhow::anyhow!("Failed to lock recommender"))?;

        if let Some(ref rec) = *guard {
            let cf_recs = rec.user_recs(&user_id.to_string(), limit);
            for (item_id, score) in cf_recs {
                results.push(Recommendation {
                    item_id: item_id.clone(),
                    score: score as f32,
                    source: RecommendationSource::Collaborative,
                });
            }
        }

        drop(guard);

        // If collaborative filtering returned enough results, return them
        if results.len() >= limit {
            results.truncate(limit);
            return Ok(results);
        }

        // Cold-start fallback: use embedding similarity
        if let Some(embedding) = query_embedding {
            let remaining = limit - results.len();
            let existing_ids: std::collections::HashSet<String> =
                results.iter().map(|r| r.item_id.clone()).collect();

            let similar = storage.find_similar_ids(embedding, remaining + existing_ids.len(), 0.3)?;
            for (item_id, sim) in similar {
                if existing_ids.contains(&item_id) {
                    continue;
                }
                results.push(Recommendation {
                    item_id,
                    score: sim,
                    source: RecommendationSource::Embedding,
                });
                if results.len() >= limit {
                    break;
                }
            }
        }

        Ok(results)
    }

    /// Get hybrid recommendations: blend collaborative and embedding scores.
    pub fn recommend_hybrid(
        &self,
        user_id: &str,
        limit: usize,
        storage: &Storage,
        query_embedding: Option<&[f32]>,
        cf_weight: f32,
    ) -> Result<Vec<Recommendation>> {
        let emb_weight = 1.0 - cf_weight;
        let mut scores: HashMap<String, (f32, f32)> = HashMap::new(); // (cf_score, emb_score)

        // Collaborative scores
        let guard = self
            .recommender
            .lock()
            .map_err(|_| anyhow::anyhow!("Failed to lock recommender"))?;

        if let Some(ref rec) = *guard {
            for (item_id, score) in rec.user_recs(&user_id.to_string(), limit * 3) {
                scores
                    .entry(item_id.clone())
                    .or_insert((0.0, 0.0))
                    .0 = score as f32;
            }
        }

        drop(guard);

        // Embedding scores
        if let Some(embedding) = query_embedding {
            let similar = storage.find_similar_ids(embedding, limit * 3, 0.2)?;
            for (item_id, sim) in similar {
                scores.entry(item_id).or_insert((0.0, 0.0)).1 = sim;
            }
        }

        // Blend and sort
        let mut results: Vec<Recommendation> = scores
            .into_iter()
            .map(|(item_id, (cf, emb))| {
                let blended = cf * cf_weight + emb * emb_weight;
                Recommendation {
                    item_id,
                    score: blended,
                    source: RecommendationSource::Hybrid,
                }
            })
            .collect();

        results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        results.truncate(limit);

        Ok(results)
    }

    /// Check if the collaborative model is trained
    pub fn is_trained(&self) -> bool {
        self.recommender
            .lock()
            .map(|guard| guard.is_some())
            .unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_recommendation_engine_new() {
        let engine = RecommendationEngine::new();
        assert!(!engine.is_trained());
    }

    #[test]
    fn test_train_with_interactions() {
        let engine = RecommendationEngine::new();
        let interactions = vec![
            Interaction {
                user_id: "user1".into(),
                item_id: "item1".into(),
                interaction_type: "view".into(),
                rating: None,
            },
            Interaction {
                user_id: "user1".into(),
                item_id: "item2".into(),
                interaction_type: "view".into(),
                rating: None,
            },
            Interaction {
                user_id: "user2".into(),
                item_id: "item2".into(),
                interaction_type: "view".into(),
                rating: None,
            },
            Interaction {
                user_id: "user2".into(),
                item_id: "item3".into(),
                interaction_type: "view".into(),
                rating: None,
            },
        ];

        engine.train(&interactions).unwrap();
        assert!(engine.is_trained());
    }

    #[test]
    fn test_empty_training() {
        let engine = RecommendationEngine::new();
        engine.train(&[]).unwrap();
        assert!(!engine.is_trained());
    }
}
