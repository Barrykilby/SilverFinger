//! JSON-RPC 2.0 protocol types for daemon communication
//!
//! Mirrors the Storage API methods for daemon RPC calls.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::storage::{Cluster, Entity, Item, SearchResult, Stats};

/// JSON-RPC 2.0 Request
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Request {
    pub jsonrpc: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<Value>,
    pub method: String,
    #[serde(default)]
    pub params: Value,
}

impl Request {
    pub fn new(method: impl Into<String>, params: Value) -> Self {
        Self {
            jsonrpc: "2.0".to_string(),
            id: Some(Value::Number(1.into())),
            method: method.into(),
            params,
        }
    }

    pub fn with_id(mut self, id: u64) -> Self {
        self.id = Some(Value::Number(id.into()));
        self
    }
}

/// JSON-RPC 2.0 Response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Response {
    pub jsonrpc: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<RpcError>,
}

impl Response {
    pub fn success(id: Option<Value>, result: Value) -> Self {
        Self {
            jsonrpc: "2.0".to_string(),
            id,
            result: Some(result),
            error: None,
        }
    }

    pub fn error(id: Option<Value>, code: i32, message: impl Into<String>) -> Self {
        Self {
            jsonrpc: "2.0".to_string(),
            id,
            result: None,
            error: Some(RpcError {
                code,
                message: message.into(),
            }),
        }
    }

    /// Check if response is successful
    pub fn is_success(&self) -> bool {
        self.error.is_none()
    }

    /// Extract result or return error message
    pub fn into_result(self) -> Result<Value, String> {
        if let Some(err) = self.error {
            Err(err.message)
        } else {
            Ok(self.result.unwrap_or(Value::Null))
        }
    }
}

/// JSON-RPC 2.0 Error
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RpcError {
    pub code: i32,
    pub message: String,
}

/// Standard JSON-RPC error codes
pub mod error_codes {
    pub const PARSE_ERROR: i32 = -32700;
    pub const INVALID_REQUEST: i32 = -32600;
    pub const METHOD_NOT_FOUND: i32 = -32601;
    pub const INVALID_PARAMS: i32 = -32602;
    pub const INTERNAL_ERROR: i32 = -32603;
    pub const SERVER_ERROR: i32 = -32000;
}

/// RPC method names (mirror Storage API)
pub mod methods {
    // Items
    pub const INSERT_ITEM: &str = "insert_item";
    pub const INSERT_ITEM_WITH_DEDUP: &str = "insert_item_with_dedup";
    pub const GET_ITEM: &str = "get_item";
    pub const DELETE_ITEM: &str = "delete_item";
    pub const LIST_ITEMS: &str = "list_items";

    // Statistics
    pub const GET_STATS: &str = "get_stats";

    // Search
    pub const SEARCH: &str = "search";
    pub const SEARCH_WITH_CONTEXT: &str = "search_with_context";
    pub const EMBED_TEXT: &str = "embed_text";

    // Clustering
    pub const TRIGGER_CLUSTERING: &str = "trigger_clustering";
    pub const LIST_CLUSTERS: &str = "list_clusters";
    pub const LIST_ENTITIES: &str = "list_entities";

    // Classification
    pub const CLASSIFY: &str = "classify";

    // Maintenance
    pub const BACKFILL: &str = "backfill";

    // Health
    pub const PING: &str = "ping";
    pub const SHUTDOWN: &str = "shutdown";
}

// ==================== Typed Parameters ====================

/// Parameters for insert_item
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InsertItemParams {
    pub item: Item,
}

/// Parameters for insert_item_with_dedup
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InsertItemWithDedupParams {
    pub item: Item,
    #[serde(default = "default_dedup_threshold")]
    pub dedup_threshold: f32,
    #[serde(default = "default_link_threshold")]
    pub link_threshold: f32,
}

fn default_dedup_threshold() -> f32 {
    0.90
}

fn default_link_threshold() -> f32 {
    0.50
}

/// Parameters for get_item
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GetItemParams {
    pub id: String,
}

/// Parameters for delete_item
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeleteItemParams {
    pub id: String,
}

/// Parameters for list_items
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ListItemsParams {
    #[serde(default)]
    pub collection: Option<String>,
    #[serde(default = "default_limit")]
    pub limit: usize,
}

/// Parameters for search
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchParams {
    pub query: String,
    #[serde(default = "default_limit")]
    pub limit: usize,
    #[serde(default)]
    pub collection: Option<String>,
}

/// Parameters for search_with_context (precision + recall optimization)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchWithContextParams {
    /// Current user query (used for keyword search - precision)
    pub current_query: String,
    /// Enriched query with recent context (used for vector search - recall)
    pub enriched_query: String,
    #[serde(default = "default_limit")]
    pub limit: usize,
    #[serde(default)]
    pub collection: Option<String>,
}

/// Parameters for embed_text
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbedTextParams {
    pub text: String,
}

/// Parameters for trigger_clustering
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TriggerClusteringParams {
    #[serde(default)]
    pub rebuild: bool,
}

/// Parameters for list_clusters
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ListClustersParams {
    #[serde(default = "default_limit")]
    pub limit: usize,
}

/// Parameters for list_entities
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ListEntitiesParams {
    #[serde(default = "default_limit")]
    pub limit: usize,
}

/// Parameters for backfill
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackfillParams {
    /// Actually apply changes (false = dry run)
    #[serde(default)]
    pub execute: bool,
}

// ==================== Typed Results ====================

/// Result for insert_item_with_dedup
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InsertItemWithDedupResult {
    pub inserted: bool,
    pub item_id: Option<String>,
    pub duplicate_of: Option<String>,
    pub links_created: usize,
}

/// Result for get_item
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GetItemResult {
    pub item: Option<Item>,
}

/// Result for delete_item
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeleteItemResult {
    pub deleted: bool,
}

/// Result for list_items
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ListItemsResult {
    pub items: Vec<Item>,
}

/// Result for get_stats
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GetStatsResult {
    pub stats: Stats,
}

/// Result for search
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResponse {
    pub results: Vec<SearchResult>,
}

/// Result for embed_text
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbedTextResult {
    pub embedding: Vec<f32>,
}

/// Result for ping
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PingResult {
    pub pong: bool,
    pub uptime_secs: u64,
}

/// Result for trigger_clustering
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TriggerClusteringResult {
    pub clusters_created: usize,
    pub items_assigned: usize,
    pub entities_found: usize,
}

/// Result for list_clusters
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ListClustersResult {
    pub clusters: Vec<Cluster>,
}

/// Result for list_entities
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ListEntitiesResult {
    pub entities: Vec<Entity>,
}

/// Parameters for classify
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassifyParams {
    pub text: String,
    pub labels: Vec<String>,
}

/// Result for classify
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassifyResult {
    pub classifications: Vec<ClassificationScore>,
}

/// A single classification score
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassificationScore {
    pub label: String,
    pub score: f32,
}

/// Result for backfill
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackfillResult {
    pub total_items: usize,
    pub changes: usize,
    pub message: String,
}

// ==================== Helpers ====================

fn default_limit() -> usize {
    10
}

/// Convenience trait for converting params to Value
pub trait ToValue {
    fn to_value(&self) -> Value;
}

impl<T: Serialize> ToValue for T {
    fn to_value(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_request_serialization() {
        let req = Request::new("ping", Value::Object(Default::default()));
        let json = serde_json::to_string(&req).unwrap();
        assert!(json.contains("\"method\":\"ping\""));
        assert!(json.contains("\"jsonrpc\":\"2.0\""));
    }

    #[test]
    fn test_response_success() {
        let resp =
            Response::success(Some(Value::Number(1.into())), serde_json::json!({"ok": true}));
        assert!(resp.is_success());
        assert!(resp.result.is_some());
        assert!(resp.error.is_none());
    }

    #[test]
    fn test_response_error() {
        let resp = Response::error(
            Some(Value::Number(1.into())),
            error_codes::METHOD_NOT_FOUND,
            "Method not found",
        );
        assert!(!resp.is_success());
        assert!(resp.error.is_some());
    }

    #[test]
    fn test_into_result_success() {
        let resp =
            Response::success(Some(Value::Number(1.into())), serde_json::json!({"ok": true}));
        let result = resp.into_result();
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), serde_json::json!({"ok": true}));
    }

    #[test]
    fn test_into_result_error() {
        let resp = Response::error(
            Some(Value::Number(1.into())),
            error_codes::INTERNAL_ERROR,
            "something broke",
        );
        let result = resp.into_result();
        assert!(result.is_err());
        assert_eq!(result.unwrap_err(), "something broke");
    }

    #[test]
    fn test_request_with_id() {
        let req = Request::new("search", serde_json::json!({"query": "test"})).with_id(42);
        assert_eq!(req.id, Some(Value::Number(42.into())));
    }

    #[test]
    fn test_search_params_defaults() {
        let params: SearchParams = serde_json::from_str(r#"{"query": "hello"}"#).unwrap();
        assert_eq!(params.query, "hello");
        assert_eq!(params.limit, 10);
        assert!(params.collection.is_none());
    }

    #[test]
    fn test_insert_item_with_dedup_defaults() {
        let item = Item::new("test content".into(), "default".into());
        let json = serde_json::json!({
            "item": item,
        });
        let params: InsertItemWithDedupParams = serde_json::from_value(json).unwrap();
        assert_eq!(params.dedup_threshold, 0.90);
        assert_eq!(params.link_threshold, 0.50);
    }

    #[test]
    fn test_to_value_trait() {
        let params = SearchParams {
            query: "test".to_string(),
            limit: 5,
            collection: Some("my_collection".to_string()),
        };
        let value = params.to_value();
        assert_eq!(value["query"], "test");
        assert_eq!(value["limit"], 5);
        assert_eq!(value["collection"], "my_collection");
    }

    #[test]
    fn test_method_constants() {
        assert_eq!(methods::INSERT_ITEM, "insert_item");
        assert_eq!(methods::INSERT_ITEM_WITH_DEDUP, "insert_item_with_dedup");
        assert_eq!(methods::GET_ITEM, "get_item");
        assert_eq!(methods::DELETE_ITEM, "delete_item");
        assert_eq!(methods::LIST_ITEMS, "list_items");
        assert_eq!(methods::GET_STATS, "get_stats");
        assert_eq!(methods::SEARCH, "search");
        assert_eq!(methods::SEARCH_WITH_CONTEXT, "search_with_context");
        assert_eq!(methods::EMBED_TEXT, "embed_text");
        assert_eq!(methods::TRIGGER_CLUSTERING, "trigger_clustering");
        assert_eq!(methods::LIST_CLUSTERS, "list_clusters");
        assert_eq!(methods::LIST_ENTITIES, "list_entities");
        assert_eq!(methods::BACKFILL, "backfill");
        assert_eq!(methods::PING, "ping");
        assert_eq!(methods::SHUTDOWN, "shutdown");
    }
}
