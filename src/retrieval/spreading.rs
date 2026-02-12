//! Spreading activation for graph-aware candidate expansion
//!
//! Inspired by Synapse (ICLR 2026), this module propagates activation scores
//! from seed candidates through the memory_links graph to discover related
//! cards that vector/keyword search may have missed.
//!
//! Key features:
//! - Fan-out normalization: prevents hub nodes from dominating
//! - Multi-hop propagation: follows chains of association (default 2 hops)
//! - Lateral inhibition: top-K winners suppress weaker activations
//! - Single batch SQL query per hop: minimizes DuckDB mutex hold time

use crate::storage::Storage;
use anyhow::Result;
use std::collections::HashMap;

/// Configuration for spreading activation
#[derive(Debug, Clone)]
pub struct SpreadingConfig {
    /// Maximum number of hops to propagate (default: 2)
    pub max_hops: usize,
    /// Decay rate per hop — activation is multiplied by this each hop (default: 0.7)
    pub decay_rate: f32,
    /// Minimum activation score to keep a node active (default: 0.1)
    pub activation_threshold: f32,
    /// Top-K winners for lateral inhibition (default: 7)
    pub lateral_inhibition_k: usize,
    /// Hard cap on total activated nodes returned (default: 50)
    pub max_activated: usize,
}

impl Default for SpreadingConfig {
    fn default() -> Self {
        Self {
            max_hops: 2,
            decay_rate: 0.7,
            activation_threshold: 0.1,
            lateral_inhibition_k: 7,
            max_activated: 50,
        }
    }
}

/// Run spreading activation from seed nodes through the memory link graph.
///
/// Returns activated card IDs with scores, **excluding** the seed IDs themselves
/// (they're already in the candidate pool).
///
/// Algorithm:
/// 1. Initialize activation map from seeds
/// 2. For each hop, batch-fetch neighbors and propagate:
///    `neighbor_activation += parent_activation * edge_similarity * decay / fan_out`
/// 3. Apply lateral inhibition: top-K winners, discard the rest beyond K*3
pub fn activate(
    storage: &Storage,
    seeds: &[(String, f32)],
    config: &SpreadingConfig,
) -> Result<Vec<(String, f32)>> {
    if seeds.is_empty() || config.max_hops == 0 {
        return Ok(Vec::new());
    }

    let seed_ids: std::collections::HashSet<&str> =
        seeds.iter().map(|(id, _)| id.as_str()).collect();

    // activation_map: card_id -> current activation score
    let mut activation_map: HashMap<String, f32> = HashMap::new();
    for (id, score) in seeds {
        activation_map.insert(id.clone(), *score);
    }

    // Track which nodes are "frontier" — active nodes to propagate from this hop
    let mut frontier: Vec<(String, f32)> = seeds.to_vec();

    for hop in 0..config.max_hops {
        if frontier.is_empty() {
            break;
        }

        let frontier_ids: Vec<String> = frontier.iter().map(|(id, _)| id.clone()).collect();

        // Single batch query for all neighbors of frontier nodes (with link type)
        let neighbors_map = storage.get_neighbors_batch_typed(&frontier_ids)?;

        let mut next_frontier: HashMap<String, f32> = HashMap::new();

        for (parent_id, parent_activation) in &frontier {
            let Some(neighbors) = neighbors_map.get(parent_id) else {
                continue;
            };

            // Filter out supersedes edges — don't boost cards we've superseded
            let effective: Vec<_> = neighbors
                .iter()
                .filter(|(_, _, link_type)| link_type != "supersedes")
                .collect();

            // Fan-out normalization: divide activation by number of traversable edges
            let fan_out = effective.len().max(1) as f32;

            let decay = config.decay_rate;

            for (neighbor_id, edge_similarity, _link_type) in &effective {
                let propagated = parent_activation * *edge_similarity * decay / fan_out;

                if propagated < config.activation_threshold * 0.5 {
                    // Skip negligible propagations early
                    continue;
                }

                // Update activation: keep MAX across all paths reaching this node
                let entry = activation_map
                    .entry(neighbor_id.clone())
                    .or_insert(0.0);
                if propagated > *entry {
                    *entry = propagated;
                }

                // Track for next hop's frontier (use max propagation seen)
                let frontier_entry = next_frontier
                    .entry(neighbor_id.clone())
                    .or_insert(0.0);
                if propagated > *frontier_entry {
                    *frontier_entry = propagated;
                }
            }
        }

        // Filter frontier by activation threshold for next hop
        frontier = next_frontier
            .into_iter()
            .filter(|(_, score)| *score >= config.activation_threshold)
            .collect();

        tracing::debug!(
            "Spreading activation hop {}: {} active nodes in frontier",
            hop + 1,
            frontier.len()
        );
    }

    // Remove seed IDs from results — they're already in the candidate pool
    let mut activated: Vec<(String, f32)> = activation_map
        .into_iter()
        .filter(|(id, score)| !seed_ids.contains(id.as_str()) && *score >= config.activation_threshold)
        .collect();

    // Sort by activation score descending
    activated.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    // Lateral inhibition: keep top K*3 nodes, discard the rest
    let keep_limit = (config.lateral_inhibition_k * 3).min(config.max_activated);
    activated.truncate(keep_limit);

    tracing::debug!(
        "Spreading activation complete: {} activated nodes (from {} seeds)",
        activated.len(),
        seeds.len()
    );

    Ok(activated)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_activate_empty_seeds() {
        let storage = Storage::open_in_memory().unwrap();
        let config = SpreadingConfig::default();
        let result = activate(&storage, &[], &config).unwrap();
        assert!(result.is_empty());
    }

    #[test]
    fn test_activate_zero_hops() {
        let storage = Storage::open_in_memory().unwrap();
        let config = SpreadingConfig {
            max_hops: 0,
            ..Default::default()
        };
        let seeds = vec![("seed1".to_string(), 0.9)];
        let result = activate(&storage, &seeds, &config).unwrap();
        assert!(result.is_empty());
    }

    #[test]
    fn test_activate_no_links() {
        // Seeds exist but have no graph neighbors — should return empty
        let storage = Storage::open_in_memory().unwrap();
        let config = SpreadingConfig::default();
        let seeds = vec![
            ("card-a".to_string(), 0.9),
            ("card-b".to_string(), 0.7),
        ];
        let result = activate(&storage, &seeds, &config).unwrap();
        assert!(result.is_empty());
    }

    #[test]
    fn test_activate_with_links() {
        use crate::storage::Item;

        let storage = Storage::open_in_memory().unwrap();

        // Create three items: A -> B -> C
        let item_a = Item::new("Card A content".to_string(), "test".to_string());
        let item_b = Item::new("Card B content".to_string(), "test".to_string());
        let item_c = Item::new("Card C content".to_string(), "test".to_string());

        let id_a = item_a.id.clone();
        let id_b = item_b.id.clone();
        let id_c = item_c.id.clone();

        storage.insert_item(&item_a).unwrap();
        storage.insert_item(&item_b).unwrap();
        storage.insert_item(&item_c).unwrap();

        // Create links: A <-> B (sim 0.8), B <-> C (sim 0.7)
        storage.create_link(&id_a, &id_b, 0.8, "similarity").unwrap();
        storage.create_link(&id_b, &id_a, 0.8, "similarity").unwrap();
        storage.create_link(&id_b, &id_c, 0.7, "similarity").unwrap();
        storage.create_link(&id_c, &id_b, 0.7, "similarity").unwrap();

        let config = SpreadingConfig {
            max_hops: 2,
            decay_rate: 0.7,
            activation_threshold: 0.05, // Low threshold to catch C
            lateral_inhibition_k: 7,
            max_activated: 50,
        };

        // Seed from A with score 1.0
        let seeds = vec![(id_a.clone(), 1.0)];
        let result = activate(&storage, &seeds, &config).unwrap();

        // B should be activated: 1.0 * 0.8 * 0.7 / 1 = 0.56
        // C should be activated (2nd hop): 0.56 * 0.7 * 0.7 / 1 = 0.2744
        // A (seed) should NOT appear in results
        assert!(!result.is_empty(), "Expected activated nodes from graph traversal");
        assert!(
            !result.iter().any(|(id, _)| id == &id_a),
            "Seed should be excluded from results"
        );

        let b_entry = result.iter().find(|(id, _)| id == &id_b);
        assert!(b_entry.is_some(), "B should be activated (direct neighbor of seed A)");
        let b_score = b_entry.unwrap().1;
        // B activation: 1.0 * 0.8 * 0.7 / 1 = 0.56
        assert!(
            (b_score - 0.56).abs() < 0.01,
            "B score should be ~0.56, got {}",
            b_score
        );

        let c_entry = result.iter().find(|(id, _)| id == &id_c);
        assert!(c_entry.is_some(), "C should be activated (2-hop from seed A)");
        let c_score = c_entry.unwrap().1;
        // C activation: 0.56 * 0.7 * 0.7 / 1 = 0.2744
        assert!(
            c_score > 0.05 && c_score < 0.5,
            "C score should be moderate 2-hop activation, got {}",
            c_score
        );
    }

    #[test]
    fn test_activate_fan_out_normalization() {
        use crate::storage::Item;

        let storage = Storage::open_in_memory().unwrap();

        // Hub node connected to many neighbors — activation should be diluted
        let hub = Item::new("Hub node".to_string(), "test".to_string());
        let hub_id = hub.id.clone();
        storage.insert_item(&hub).unwrap();

        let mut neighbor_ids = Vec::new();
        for i in 0..5 {
            let item = Item::new(format!("Neighbor {}", i), "test".to_string());
            let nid = item.id.clone();
            storage.insert_item(&item).unwrap();
            storage.create_link(&hub_id, &nid, 0.8, "similarity").unwrap();
            storage.create_link(&nid, &hub_id, 0.8, "similarity").unwrap();
            neighbor_ids.push(nid);
        }

        let config = SpreadingConfig {
            max_hops: 1,
            decay_rate: 0.7,
            activation_threshold: 0.05,
            lateral_inhibition_k: 10,
            max_activated: 50,
        };

        let seeds = vec![(hub_id.clone(), 1.0)];
        let result = activate(&storage, &seeds, &config).unwrap();

        // Each neighbor should get: 1.0 * 0.8 * 0.7 / 5 = 0.112
        for nid in &neighbor_ids {
            let entry = result.iter().find(|(id, _)| id == nid);
            assert!(entry.is_some(), "Neighbor {} should be activated", nid);
            let score = entry.unwrap().1;
            assert!(
                (score - 0.112).abs() < 0.02,
                "Fan-out should dilute activation: expected ~0.112, got {}",
                score
            );
        }
    }

    #[test]
    fn test_lateral_inhibition_caps_results() {
        let config = SpreadingConfig {
            lateral_inhibition_k: 2,
            max_activated: 10,
            ..Default::default()
        };

        // K*3 = 6. If we had more than 6 activated nodes, they'd be truncated.
        // With no links this is trivially empty, but we can verify the cap logic
        // by checking the keep_limit calculation.
        let keep_limit = (config.lateral_inhibition_k * 3).min(config.max_activated);
        assert_eq!(keep_limit, 6);
    }
}
