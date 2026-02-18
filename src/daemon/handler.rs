//! Request handler that dispatches JSON-RPC calls to Storage/Retrieval/Embedding layers

use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use serde_json::{json, Value};
use tokio::sync::RwLock;

use crate::classification::ZeroShotClassifier;
use crate::config::Config;
use crate::embeddings::EmbeddingModel;
use crate::retrieval::{CrossEncoder, HybridRetriever};
use crate::storage::Storage;

use super::protocol::{
    error_codes, methods, BackfillParams, BackfillResult, ClassificationScore, ClassifyParams,
    ClassifyResult, DeleteItemParams, DeleteItemResult, EmbedTextParams, EmbedTextResult,
    GetItemParams, GetItemResult, GetStatsResult, InsertItemParams, InsertItemWithDedupParams,
    InsertItemWithDedupResult, ListClustersParams, ListClustersResult, ListEntitiesParams,
    ListEntitiesResult, ListItemsParams, ListItemsResult, PingResult, Request, Response,
    SearchParams, SearchResponse, SearchWithContextParams, TriggerClusteringParams,
    TriggerClusteringResult,
};

/// Shared daemon state
pub struct DaemonState {
    pub storage: Storage,
    pub model: Option<EmbeddingModel>,
    pub cross_encoder: Option<CrossEncoder>,
    pub classifier: Option<ZeroShotClassifier>,
    pub config: Config,
    pub start_time: Instant,
}

impl DaemonState {
    pub fn new(config: Config) -> Result<Self> {
        // Ensure directories exist
        config.ensure_dirs()?;

        // Open storage
        let storage = Storage::open(&config.db_path).context("Failed to open database")?;

        // Try to load embedding model (optional - daemon works without it but can't search)
        let model = EmbeddingModel::load_model(&config.models_dir, &config.embedding_model).ok();

        if model.is_some() {
            tracing::info!("Embedding model loaded successfully");
        } else {
            tracing::warn!("Embedding model not available - search functionality disabled");
        }

        // Try to load cross-encoder for reranking (optional)
        let cross_encoder = CrossEncoder::load_from_dir(&config.models_dir).ok();
        if cross_encoder.is_some() {
            tracing::info!("Cross-encoder loaded for reranking");
        } else {
            tracing::debug!("Cross-encoder not available - using fusion scores only");
        }

        // Try to load zero-shot classifier (optional)
        let classifier = ZeroShotClassifier::load_from_dir(&config.models_dir).ok();
        if classifier.is_some() {
            tracing::info!("Zero-shot classifier loaded");
        } else {
            tracing::debug!("Classifier not available - classify functionality disabled");
        }

        Ok(Self {
            storage,
            model,
            cross_encoder,
            classifier,
            config,
            start_time: Instant::now(),
        })
    }
}

/// Request handler with shared state
pub struct Handler {
    state: Arc<RwLock<DaemonState>>,
}

impl Handler {
    pub fn new(state: Arc<RwLock<DaemonState>>) -> Self {
        Self { state }
    }

    /// Handle a JSON-RPC request and return a response
    pub async fn handle(&self, request: Request) -> Response {
        let id = request.id.clone();

        match self.dispatch(&request.method, request.params).await {
            Ok(result) => Response::success(id, result),
            Err(e) => Response::error(id, error_codes::INTERNAL_ERROR, e.to_string()),
        }
    }

    /// Dispatch request to appropriate handler
    async fn dispatch(&self, method: &str, params: Value) -> Result<Value> {
        match method {
            // Items
            methods::INSERT_ITEM => self.insert_item(params).await,
            methods::INSERT_ITEM_WITH_DEDUP => self.insert_item_with_dedup(params).await,
            methods::GET_ITEM => self.get_item(params).await,
            methods::DELETE_ITEM => self.delete_item(params).await,
            methods::LIST_ITEMS => self.list_items(params).await,

            // Statistics
            methods::GET_STATS => self.get_stats(params).await,

            // Search
            methods::SEARCH => self.search(params).await,
            methods::SEARCH_WITH_CONTEXT => self.search_with_context(params).await,
            methods::EMBED_TEXT => self.embed_text(params).await,

            // Clustering
            methods::TRIGGER_CLUSTERING => self.trigger_clustering(params).await,
            methods::LIST_CLUSTERS => self.list_clusters(params).await,
            methods::LIST_ENTITIES => self.list_entities(params).await,

            // Classification
            methods::CLASSIFY => self.classify(params).await,

            // Maintenance
            methods::BACKFILL => self.backfill(params).await,

            // Health
            methods::PING => self.ping(params).await,
            methods::SHUTDOWN => self.shutdown(params).await,

            _ => anyhow::bail!("Unknown method: {}", method),
        }
    }

    // ==================== Items ====================

    async fn insert_item(&self, params: Value) -> Result<Value> {
        let p: InsertItemParams = serde_json::from_value(params)?;
        let state = self.state.read().await;
        state.storage.insert_item(&p.item)?;
        Ok(json!({"success": true}))
    }

    async fn insert_item_with_dedup(&self, params: Value) -> Result<Value> {
        let p: InsertItemWithDedupParams = serde_json::from_value(params)?;
        let state = self.state.read().await;

        let result = state.storage.insert_item_with_links(
            &p.item,
            p.dedup_threshold,
            p.link_threshold,
        )?;

        let response = match result {
            crate::storage::InsertResult::Duplicate {
                existing_id,
                similarity: _,
            } => InsertItemWithDedupResult {
                inserted: false,
                item_id: None,
                duplicate_of: Some(existing_id),
                links_created: 0,
            },
            crate::storage::InsertResult::InsertedWithLinks { id, link_count } => {
                InsertItemWithDedupResult {
                    inserted: true,
                    item_id: Some(id),
                    duplicate_of: None,
                    links_created: link_count,
                }
            }
            crate::storage::InsertResult::Inserted { id } => InsertItemWithDedupResult {
                inserted: true,
                item_id: Some(id),
                duplicate_of: None,
                links_created: 0,
            },
        };

        Ok(serde_json::to_value(response)?)
    }

    async fn get_item(&self, params: Value) -> Result<Value> {
        let p: GetItemParams = serde_json::from_value(params)?;
        let state = self.state.read().await;
        let item = state.storage.get_item(&p.id)?;
        let result = GetItemResult { item };
        Ok(serde_json::to_value(result)?)
    }

    async fn delete_item(&self, params: Value) -> Result<Value> {
        let p: DeleteItemParams = serde_json::from_value(params)?;
        let state = self.state.read().await;
        let deleted = state.storage.delete_item(&p.id)?;
        let result = DeleteItemResult { deleted };
        Ok(serde_json::to_value(result)?)
    }

    async fn list_items(&self, params: Value) -> Result<Value> {
        let p: ListItemsParams = serde_json::from_value(params)?;
        let state = self.state.read().await;
        let items = state.storage.list_items(p.collection.as_deref(), p.limit)?;
        let result = ListItemsResult { items };
        Ok(serde_json::to_value(result)?)
    }

    // ==================== Statistics ====================

    async fn get_stats(&self, _params: Value) -> Result<Value> {
        let state = self.state.read().await;
        let stats = state.storage.get_stats()?;
        let result = GetStatsResult { stats };
        Ok(serde_json::to_value(result)?)
    }

    // ==================== Search ====================

    async fn search(&self, params: Value) -> Result<Value> {
        let p: SearchParams = serde_json::from_value(params)?;
        let state = self.state.read().await;

        let model = state
            .model
            .as_ref()
            .context("Embedding model not loaded - cannot perform search")?;

        let mut retriever = HybridRetriever::new(&state.storage, model, &state.config);
        if let Some(ref ce) = state.cross_encoder {
            retriever = retriever.with_cross_encoder(ce);
        }
        let results = retriever.search(&p.query, p.limit)?;

        let result = SearchResponse { results };
        Ok(serde_json::to_value(result)?)
    }

    /// Search with separate queries for precision vs recall
    ///
    /// Uses current_query for keyword search (precision on exact matches)
    /// Uses enriched_query for vector search (broader semantic recall)
    /// Applies reranking with MMR, link boosting, collection boosting, cluster limits
    async fn search_with_context(&self, params: Value) -> Result<Value> {
        let p: SearchWithContextParams = serde_json::from_value(params)?;
        let state = self.state.read().await;

        let model = state
            .model
            .as_ref()
            .context("Embedding model not loaded - cannot perform search")?;

        let mut retriever = HybridRetriever::new(&state.storage, model, &state.config);
        if let Some(ref ce) = state.cross_encoder {
            retriever = retriever.with_cross_encoder(ce);
        }
        let mut results = retriever.search_with_rerank(
            &p.current_query,
            &p.enriched_query,
            p.limit,
            p.collection.as_deref(),
        )?;

        // Strip embeddings from results to reduce serialization overhead (~3KB per item).
        // Embeddings were needed for MMR reranking (already done), not by the client.
        for r in &mut results {
            r.item.embedding = None;
        }

        let result = SearchResponse { results };
        Ok(serde_json::to_value(result)?)
    }

    async fn embed_text(&self, params: Value) -> Result<Value> {
        let p: EmbedTextParams = serde_json::from_value(params)?;
        let state = self.state.read().await;

        let model = state
            .model
            .as_ref()
            .context("Embedding model not loaded")?;

        let embedding = model.embed(&p.text)?;
        let result = EmbedTextResult { embedding };
        Ok(serde_json::to_value(result)?)
    }

    // ==================== Clustering ====================

    async fn trigger_clustering(&self, params: Value) -> Result<Value> {
        let p: TriggerClusteringParams = serde_json::from_value(params)?;
        let state = self.state.read().await;

        // Get recent items with embeddings (cap at 1000 to limit memory)
        let items = state.storage.list_items(None, 1000)?;
        let items_with_embeddings: Vec<_> = items
            .iter()
            .filter(|i| i.embedding.is_some())
            .collect();

        let mut entities_found = 0;
        let mut items_assigned = 0;
        let mut clusters_created = 0;

        // Extract entities from all items
        for item in &items {
            let entities = crate::storage::clustering::extract_entities(&item.content);
            for (name, entity_type) in entities {
                let entity = state.storage.get_or_create_entity(&name, entity_type)?;
                state.storage.link_item_entity(&item.id, &entity.id)?;
                entities_found += 1;
            }
        }

        // Simple clustering
        let mut clusters = state.storage.list_clusters()?;

        if p.rebuild {
            clusters.clear();
        }

        // Assign items to existing clusters
        let mut unassigned: Vec<_> = items_with_embeddings.clone();

        if !clusters.is_empty() {
            let mut still_unassigned = Vec::new();
            for item in unassigned {
                if let Some(embedding) = &item.embedding {
                    if let Some((cluster_id, score)) =
                        crate::storage::clustering::find_best_cluster(embedding, &clusters)
                    {
                        state
                            .storage
                            .assign_item_to_cluster(&item.id, &cluster_id, score)?;
                        items_assigned += 1;
                    } else {
                        still_unassigned.push(item);
                    }
                } else {
                    still_unassigned.push(item);
                }
            }
            unassigned = still_unassigned;
        }

        // Create new clusters from unassigned items (minimum 3 items per cluster)
        if unassigned.len() >= 3 {
            let mut used = vec![false; unassigned.len()];

            for i in 0..unassigned.len() {
                if used[i] {
                    continue;
                }

                let item_i = unassigned[i];
                let emb_i = item_i.embedding.as_ref().unwrap();

                let mut group = vec![i];
                for j in (i + 1)..unassigned.len() {
                    if used[j] {
                        continue;
                    }
                    if let Some(emb_j) = &unassigned[j].embedding {
                        let sim = crate::storage::clustering::cosine_similarity(emb_i, emb_j);
                        if sim >= 0.5 {
                            group.push(j);
                        }
                    }
                }

                if group.len() >= 3 {
                    let group_embeddings: Vec<_> = group
                        .iter()
                        .filter_map(|&idx| unassigned[idx].embedding.clone())
                        .collect();

                    let centroid =
                        crate::storage::clustering::calculate_centroid(&group_embeddings);

                    // Generate a name from the first few items' content
                    // directly to avoid coupling to clustering module.
                    let name = {
                        let sample_content: Vec<&str> = group
                            .iter()
                            .take(5)
                            .map(|&idx| unassigned[idx].content.as_str())
                            .collect();
                        generate_cluster_name_from_content(&sample_content)
                    };

                    let cluster = crate::storage::clustering::create_cluster(
                        name,
                        None,
                        centroid.clone(),
                        group.len() as i32,
                    );

                    state.storage.insert_cluster(&cluster)?;
                    clusters_created += 1;

                    for &idx in &group {
                        let item = unassigned[idx];
                        let score =
                            if let (Some(emb), Some(ref cent)) = (&item.embedding, &centroid) {
                                crate::storage::clustering::cosine_similarity(emb, cent)
                            } else {
                                0.8
                            };
                        state
                            .storage
                            .assign_item_to_cluster(&item.id, &cluster.id, score)?;
                        used[idx] = true;
                        items_assigned += 1;
                    }
                }
            }
        }

        Ok(serde_json::to_value(TriggerClusteringResult {
            clusters_created,
            items_assigned,
            entities_found,
        })?)
    }

    async fn list_clusters(&self, params: Value) -> Result<Value> {
        let p: ListClustersParams = serde_json::from_value(params)?;
        let state = self.state.read().await;
        let clusters = state.storage.list_clusters()?;
        let clusters: Vec<_> = clusters.into_iter().take(p.limit).collect();
        Ok(serde_json::to_value(ListClustersResult { clusters })?)
    }

    async fn list_entities(&self, params: Value) -> Result<Value> {
        let p: ListEntitiesParams = serde_json::from_value(params)?;
        let state = self.state.read().await;
        let entities = state.storage.list_entities(p.limit)?;
        Ok(serde_json::to_value(ListEntitiesResult { entities })?)
    }

    // ==================== Classification ====================

    async fn classify(&self, params: Value) -> Result<Value> {
        let p: ClassifyParams = serde_json::from_value(params)?;
        let state = self.state.read().await;

        let classifier = state
            .classifier
            .as_ref()
            .context("Classifier not loaded")?;

        let labels: Vec<&str> = p.labels.iter().map(|s| s.as_str()).collect();
        let results = classifier.classify(&p.text, &labels)?;

        let classifications: Vec<ClassificationScore> = results
            .into_iter()
            .map(|(label, score)| ClassificationScore { label, score })
            .collect();

        Ok(serde_json::to_value(ClassifyResult { classifications })?)
    }

    // ==================== Health ====================

    async fn ping(&self, _params: Value) -> Result<Value> {
        let state = self.state.read().await;
        let uptime = state.start_time.elapsed().as_secs();
        let result = PingResult {
            pong: true,
            uptime_secs: uptime,
        };
        Ok(serde_json::to_value(result)?)
    }

    async fn shutdown(&self, _params: Value) -> Result<Value> {
        tracing::info!("Shutdown requested via RPC");
        // Return success, actual shutdown is handled by server
        Ok(json!({"shutting_down": true}))
    }

    // ==================== Maintenance ====================

    async fn backfill(&self, params: Value) -> Result<Value> {
        let _p: BackfillParams = serde_json::from_value(params)?;

        // Silver Finger items are generic (no card_type/scope/importance fields),
        // so the Johnny-style backfill that reclassifies cards is not applicable.
        // Return a stub result indicating no work to do.
        let state = self.state.read().await;
        let stats = state.storage.get_stats()?;

        Ok(serde_json::to_value(BackfillResult {
            total_items: stats.total_items,
            changes: 0,
            message: "Backfill not applicable: Silver Finger items use generic metadata, no card_type/scope/importance to reclassify".to_string(),
        })?)
    }
}

/// Generate a cluster name from content strings using common keywords
fn generate_cluster_name_from_content(contents: &[&str]) -> String {
    use std::collections::HashMap;

    let mut word_counts: HashMap<String, usize> = HashMap::new();

    for content in contents {
        let content_lower = content.to_lowercase();
        let words: Vec<&str> = content_lower
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| w.len() > 3)
            .collect();

        for word in words {
            if !is_stop_word(word) {
                *word_counts.entry(word.to_string()).or_insert(0) += 1;
            }
        }
    }

    let min_count = (contents.len() / 2).max(2);
    let mut common_words: Vec<_> = word_counts
        .into_iter()
        .filter(|(_, count)| *count >= min_count)
        .collect();
    common_words.sort_by(|a, b| b.1.cmp(&a.1));

    let top_words: Vec<_> = common_words
        .iter()
        .take(3)
        .map(|(w, _)| w.as_str())
        .collect();

    if top_words.is_empty() {
        format!("cluster_{}", &uuid::Uuid::new_v4().to_string()[..8])
    } else {
        top_words.join("_")
    }
}

use crate::shared::is_stop_word;

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_handler_ping() {
        let config = Config::default();
        // Use in-memory storage for testing
        let storage = Storage::open_in_memory().unwrap();
        let state = Arc::new(RwLock::new(DaemonState {
            storage,
            model: None,
            cross_encoder: None,
            classifier: None,
            config,
            start_time: Instant::now(),
        }));

        let handler = Handler::new(state);
        let request = Request::new(methods::PING, json!({}));
        let response = handler.handle(request).await;

        assert!(response.is_success());
        let result = response.result.unwrap();
        assert!(result
            .get("pong")
            .and_then(|v| v.as_bool())
            .unwrap_or(false));
    }

    #[tokio::test]
    async fn test_handler_get_stats() {
        let config = Config::default();
        let storage = Storage::open_in_memory().unwrap();
        let state = Arc::new(RwLock::new(DaemonState {
            storage,
            model: None,
            cross_encoder: None,
            classifier: None,
            config,
            start_time: Instant::now(),
        }));

        let handler = Handler::new(state);
        let request = Request::new(methods::GET_STATS, json!({}));
        let response = handler.handle(request).await;

        assert!(response.is_success());
    }
}
