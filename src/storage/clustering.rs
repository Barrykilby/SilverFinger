//! Clustering logic for topic grouping of items
//!
//! Implements incremental clustering where new items are assigned to existing
//! clusters or spawn new clusters when they're sufficiently different.

use chrono::Utc;
use std::collections::HashMap;

use super::schema::{Cluster, Entity, EntityType, Item};

/// Minimum similarity to assign a card to an existing cluster
const CLUSTER_ASSIGNMENT_THRESHOLD: f32 = 0.5;

/// Minimum cards needed to form a cluster
const MIN_CLUSTER_SIZE: usize = 3;

/// Calculate cosine similarity between two embeddings
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    crate::shared::cosine_similarity(a, b)
}

/// Calculate centroid (mean) of a set of embeddings
pub fn calculate_centroid(embeddings: &[Vec<f32>]) -> Option<Vec<f32>> {
    if embeddings.is_empty() {
        return None;
    }

    let dim = embeddings[0].len();
    let mut centroid = vec![0.0f32; dim];

    for emb in embeddings {
        for (i, val) in emb.iter().enumerate() {
            centroid[i] += val;
        }
    }

    let count = embeddings.len() as f32;
    for val in &mut centroid {
        *val /= count;
    }

    Some(centroid)
}

/// Find the best matching cluster for a card
pub fn find_best_cluster(
    card_embedding: &[f32],
    clusters: &[Cluster],
) -> Option<(String, f32)> {
    let mut best_match: Option<(String, f32)> = None;

    for cluster in clusters {
        if let Some(ref centroid) = cluster.centroid {
            let similarity = cosine_similarity(card_embedding, centroid);
            if similarity >= CLUSTER_ASSIGNMENT_THRESHOLD {
                if best_match.is_none() || similarity > best_match.as_ref().unwrap().1 {
                    best_match = Some((cluster.id.clone(), similarity));
                }
            }
        }
    }

    best_match
}

/// Generate a cluster name from its member cards using common keywords
pub fn generate_cluster_name(items: &[&Item]) -> String {
    // Extract common words from card content
    let mut word_counts: HashMap<String, usize> = HashMap::new();

    for item in items {
        let content_lower = item.content.to_lowercase();
        let words: Vec<&str> = content_lower
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| w.len() > 3)
            .collect();

        for word in words {
            // Skip common words
            if !is_stop_word(word) {
                *word_counts.entry(word.to_string()).or_insert(0) += 1;
            }
        }
    }

    // Get top 2-3 words that appear in multiple cards
    let min_count = (items.len() / 2).max(2);
    let mut common_words: Vec<_> = word_counts
        .into_iter()
        .filter(|(_, count)| *count >= min_count)
        .collect();
    common_words.sort_by(|a, b| b.1.cmp(&a.1));

    let top_words: Vec<_> = common_words.iter().take(3).map(|(w, _)| w.as_str()).collect();

    if top_words.is_empty() {
        format!("cluster_{}", &uuid::Uuid::new_v4().to_string()[..8])
    } else {
        top_words.join("_")
    }
}

use crate::shared::is_stop_word;

/// Simple entity extraction from text
/// Returns a list of (entity_name, entity_type) tuples
pub fn extract_entities(text: &str) -> Vec<(String, EntityType)> {
    let mut entities = Vec::new();
    let text_lower = text.to_lowercase();

    // Project detection (capitalized words followed by "project" or known project names)
    let known_projects = ["miyagi", "johnny", "truenas"];
    for project in known_projects {
        if text_lower.contains(project) {
            entities.push((project.to_string(), EntityType::Project));
        }
    }

    // Library/framework detection
    let known_libraries = [
        "rust", "tokio", "duckdb", "sqlite", "react", "typescript", "python",
        "serde", "anyhow", "clap", "axum", "actix", "diesel", "sqlx",
    ];
    for lib in known_libraries {
        if text_lower.contains(lib) {
            entities.push((lib.to_string(), EntityType::Library));
        }
    }

    // Tool detection
    let known_tools = [
        "claude", "git", "docker", "traefik", "caddy", "rsync", "ssh",
        "cargo", "npm", "pip", "brew",
    ];
    for tool in known_tools {
        if text_lower.contains(tool) {
            entities.push((tool.to_string(), EntityType::Tool));
        }
    }

    // Dedupe
    entities.sort_by(|a, b| a.0.cmp(&b.0));
    entities.dedup_by(|a, b| a.0 == b.0);

    entities
}

/// Create a new cluster
pub fn create_cluster(
    name: String,
    description: Option<String>,
    centroid: Option<Vec<f32>>,
    item_count: i32,
) -> Cluster {
    let now = Utc::now();
    Cluster {
        id: uuid::Uuid::new_v4().to_string(),
        name,
        description,
        collection: None,
        centroid,
        item_count,
        created_at: now,
        updated_at: now,
    }
}

/// Create a new entity
pub fn create_entity(name: String, entity_type: EntityType) -> Entity {
    let now = Utc::now();
    Entity {
        id: uuid::Uuid::new_v4().to_string(),
        name,
        entity_type,
        mention_count: 1,
        first_seen: now,
        last_seen: now,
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
    }

    #[test]
    fn test_calculate_centroid() {
        let embeddings = vec![
            vec![1.0, 0.0],
            vec![0.0, 1.0],
        ];
        let centroid = calculate_centroid(&embeddings).unwrap();
        assert!((centroid[0] - 0.5).abs() < 0.001);
        assert!((centroid[1] - 0.5).abs() < 0.001);
    }

    #[test]
    fn test_extract_entities() {
        let text = "Using Rust with tokio for async. The Miyagi project needs Docker.";
        let entities = extract_entities(text);

        assert!(entities.iter().any(|(n, t)| n == "rust" && *t == EntityType::Library));
        assert!(entities.iter().any(|(n, t)| n == "tokio" && *t == EntityType::Library));
        assert!(entities.iter().any(|(n, t)| n == "miyagi" && *t == EntityType::Project));
        assert!(entities.iter().any(|(n, t)| n == "docker" && *t == EntityType::Tool));
    }
}
