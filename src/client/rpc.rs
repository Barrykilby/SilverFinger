//! RPC client for daemon communication

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, BufWriter};
use tokio::net::UnixStream;
use tokio::sync::Mutex;

use crate::daemon::protocol::{
    methods, BackfillParams, BackfillResult, DeleteItemParams, DeleteItemResult, EmbedTextParams,
    EmbedTextResult, GetItemParams, GetItemResult, GetStatsResult, InsertItemParams,
    InsertItemWithDedupParams, InsertItemWithDedupResult, ListClustersParams, ListClustersResult,
    ListEntitiesParams, ListEntitiesResult, ListItemsParams, ListItemsResult, PingResult, Request,
    Response, SearchParams, SearchResponse, SearchWithContextParams,
    TriggerClusteringParams, TriggerClusteringResult,
};
use crate::storage::{Cluster, Entity, Item, SearchResult, Stats};

/// Client for communicating with the Silver Finger daemon
pub struct DaemonClient {
    stream: Mutex<(BufReader<tokio::net::unix::OwnedReadHalf>, BufWriter<tokio::net::unix::OwnedWriteHalf>)>,
    request_id: AtomicU64,
}

impl DaemonClient {
    /// Connect to daemon at the given socket path
    pub async fn connect(socket_path: &Path) -> Result<Self> {
        let stream = UnixStream::connect(socket_path)
            .await
            .context("Failed to connect to daemon")?;

        let (reader, writer) = stream.into_split();
        let reader = BufReader::new(reader);
        let writer = BufWriter::new(writer);

        Ok(Self {
            stream: Mutex::new((reader, writer)),
            request_id: AtomicU64::new(1),
        })
    }

    /// Send a request and receive a response
    async fn call(&self, method: &str, params: Value) -> Result<Value> {
        let id = self.request_id.fetch_add(1, Ordering::SeqCst);
        let request = Request::new(method, params).with_id(id);

        let request_json = serde_json::to_string(&request)?;

        let mut stream = self.stream.lock().await;
        let (reader, writer) = &mut *stream;

        // Send request
        writer.write_all(request_json.as_bytes()).await?;
        writer.write_all(b"\n").await?;
        writer.flush().await?;

        // Read response
        let mut line = String::new();
        reader.read_line(&mut line).await?;

        let response: Response = serde_json::from_str(&line)?;
        response.into_result().map_err(|e| anyhow::anyhow!("{}", e))
    }

    // ==================== Health ====================

    /// Ping the daemon
    pub async fn ping(&self) -> Result<PingResult> {
        let result = self.call(methods::PING, json!({})).await?;
        Ok(serde_json::from_value(result)?)
    }

    /// Request daemon shutdown
    pub async fn shutdown(&self) -> Result<()> {
        self.call(methods::SHUTDOWN, json!({})).await?;
        Ok(())
    }

    // ==================== Items ====================

    /// Insert an item
    pub async fn insert_item(&self, item: &Item) -> Result<()> {
        let params = InsertItemParams { item: item.clone() };
        self.call(methods::INSERT_ITEM, serde_json::to_value(params)?)
            .await?;
        Ok(())
    }

    /// Insert an item with deduplication
    pub async fn insert_item_with_dedup(
        &self,
        item: &Item,
        dedup_threshold: f32,
        link_threshold: f32,
    ) -> Result<InsertItemWithDedupResult> {
        let params = InsertItemWithDedupParams {
            item: item.clone(),
            dedup_threshold,
            link_threshold,
        };
        let result = self
            .call(methods::INSERT_ITEM_WITH_DEDUP, serde_json::to_value(params)?)
            .await?;
        let result: InsertItemWithDedupResult = serde_json::from_value(result)?;
        Ok(result)
    }

    /// Get an item by ID
    pub async fn get_item(&self, id: &str) -> Result<Option<Item>> {
        let params = GetItemParams { id: id.to_string() };
        let result = self
            .call(methods::GET_ITEM, serde_json::to_value(params)?)
            .await?;
        let result: GetItemResult = serde_json::from_value(result)?;
        Ok(result.item)
    }

    /// Delete an item
    pub async fn delete_item(&self, id: &str) -> Result<bool> {
        let params = DeleteItemParams { id: id.to_string() };
        let result = self
            .call(methods::DELETE_ITEM, serde_json::to_value(params)?)
            .await?;
        let result: DeleteItemResult = serde_json::from_value(result)?;
        Ok(result.deleted)
    }

    /// List items
    pub async fn list_items(&self, collection: Option<&str>, limit: usize) -> Result<Vec<Item>> {
        let params = ListItemsParams {
            collection: collection.map(String::from),
            limit,
        };
        let result = self
            .call(methods::LIST_ITEMS, serde_json::to_value(params)?)
            .await?;
        let result: ListItemsResult = serde_json::from_value(result)?;
        Ok(result.items)
    }

    // ==================== Statistics ====================

    /// Get storage statistics
    pub async fn get_stats(&self) -> Result<Stats> {
        let result = self.call(methods::GET_STATS, json!({})).await?;
        let result: GetStatsResult = serde_json::from_value(result)?;
        Ok(result.stats)
    }

    // ==================== Search ====================

    /// Perform hybrid search
    pub async fn search(&self, query: &str, limit: usize) -> Result<Vec<SearchResult>> {
        let params = SearchParams {
            query: query.to_string(),
            limit,
            collection: None,
        };
        let result = self
            .call(methods::SEARCH, serde_json::to_value(params)?)
            .await?;
        let result: SearchResponse = serde_json::from_value(result)?;
        Ok(result.results)
    }

    /// Perform hybrid search with separate queries for precision vs recall
    ///
    /// - `current_query`: Used for keyword search (precision on exact matches)
    /// - `enriched_query`: Used for vector search (broader semantic recall)
    /// - `collection`: Optional current collection for boosting relevant items
    ///
    /// Applies reranking with MMR (diversity), link boosting, collection boosting, cluster limits
    pub async fn search_with_context(
        &self,
        current_query: &str,
        enriched_query: &str,
        limit: usize,
    ) -> Result<Vec<SearchResult>> {
        self.search_with_context_and_collection(current_query, enriched_query, limit, None).await
    }

    /// Perform hybrid search with collection boosting
    ///
    /// Like `search_with_context` but also boosts items matching the current collection
    pub async fn search_with_context_and_collection(
        &self,
        current_query: &str,
        enriched_query: &str,
        limit: usize,
        collection: Option<&str>,
    ) -> Result<Vec<SearchResult>> {
        let params = SearchWithContextParams {
            current_query: current_query.to_string(),
            enriched_query: enriched_query.to_string(),
            limit,
            collection: collection.map(String::from),
        };
        let result = self
            .call(methods::SEARCH_WITH_CONTEXT, serde_json::to_value(params)?)
            .await?;
        let result: SearchResponse = serde_json::from_value(result)?;
        Ok(result.results)
    }

    /// Generate embedding for text
    pub async fn embed_text(&self, text: &str) -> Result<Vec<f32>> {
        let params = EmbedTextParams {
            text: text.to_string(),
        };
        let result = self
            .call(methods::EMBED_TEXT, serde_json::to_value(params)?)
            .await?;
        let result: EmbedTextResult = serde_json::from_value(result)?;
        Ok(result.embedding)
    }

    // ==================== Clustering ====================

    /// Trigger clustering and entity extraction
    pub async fn trigger_clustering(&self, rebuild: bool) -> Result<TriggerClusteringResult> {
        let params = TriggerClusteringParams { rebuild };
        let result = self
            .call(methods::TRIGGER_CLUSTERING, serde_json::to_value(params)?)
            .await?;
        Ok(serde_json::from_value(result)?)
    }

    /// List clusters
    pub async fn list_clusters(&self, limit: usize) -> Result<Vec<Cluster>> {
        let params = ListClustersParams { limit };
        let result = self
            .call(methods::LIST_CLUSTERS, serde_json::to_value(params)?)
            .await?;
        let result: ListClustersResult = serde_json::from_value(result)?;
        Ok(result.clusters)
    }

    /// List entities
    pub async fn list_entities(&self, limit: usize) -> Result<Vec<Entity>> {
        let params = ListEntitiesParams { limit };
        let result = self
            .call(methods::LIST_ENTITIES, serde_json::to_value(params)?)
            .await?;
        let result: ListEntitiesResult = serde_json::from_value(result)?;
        Ok(result.entities)
    }

    // ==================== Maintenance ====================

    /// Run backfill to re-infer item types and scopes
    pub async fn backfill(&self, execute: bool) -> Result<BackfillResult> {
        let params = BackfillParams { execute };
        let result = self
            .call(methods::BACKFILL, serde_json::to_value(params)?)
            .await?;
        Ok(serde_json::from_value(result)?)
    }
}

#[cfg(test)]
mod tests {
    // Integration tests would require a running daemon
    // Unit tests for serialization can be added here
}
