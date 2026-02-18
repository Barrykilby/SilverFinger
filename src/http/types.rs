use serde::{Deserialize, Serialize};

// ==================== Request Types ====================

/// Create a new collection
#[derive(Debug, Deserialize)]
pub struct CreateCollectionRequest {
    pub name: String,
    #[serde(default = "default_dim")]
    pub embedding_dim: i32,
    #[serde(default = "default_model")]
    pub model_name: String,
}

fn default_dim() -> i32 {
    384
}
fn default_model() -> String {
    "bge-small-en-v1.5".to_string()
}

/// Insert a new item
#[derive(Debug, Deserialize)]
pub struct InsertItemRequest {
    pub content: String,
    pub collection: String,
    #[serde(default)]
    pub metadata: serde_json::Value,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub id: Option<String>,
}

/// Search for items
#[derive(Debug, Deserialize)]
pub struct SearchRequest {
    pub query: String,
    pub collection: Option<String>,
    #[serde(default = "default_limit")]
    pub limit: usize,
    #[serde(default = "default_mode")]
    pub mode: String,
}

fn default_limit() -> usize {
    10
}
fn default_mode() -> String {
    "hybrid".to_string()
}

/// Find duplicate items in a collection
#[derive(Debug, Deserialize)]
pub struct DedupRequest {
    pub collection: String,
    #[serde(default = "default_dedup_threshold")]
    pub threshold: f32,
}

fn default_dedup_threshold() -> f32 {
    0.92
}

/// Get recommendations based on liked/disliked items
#[derive(Debug, Deserialize)]
pub struct RecommendRequest {
    pub collection: String,
    pub liked: Vec<String>,
    #[serde(default)]
    pub disliked: Vec<String>,
    #[serde(default = "default_limit")]
    pub limit: usize,
    #[serde(default)]
    pub exclude: Vec<String>,
}

/// Trigger clustering
#[derive(Debug, Deserialize)]
pub struct ClusterRequest {
    pub collection: Option<String>,
    #[serde(default)]
    pub rebuild: bool,
}

/// Batch embed texts
#[derive(Debug, Deserialize)]
pub struct BatchEmbedRequest {
    pub texts: Vec<String>,
}

/// Classify text into labels
#[derive(Debug, Deserialize)]
pub struct ClassifyRequest {
    pub text: String,
    pub labels: Vec<String>,
}

// ==================== Response Types ====================

/// Generic success response wrapper
#[derive(Debug, Serialize)]
pub struct ApiResponse<T: Serialize> {
    pub data: T,
}

/// Error response
#[derive(Debug, Serialize)]
pub struct ErrorResponse {
    pub error: String,
}

/// Health check response
#[derive(Debug, Serialize)]
pub struct HealthResponse {
    pub status: String,
    pub uptime_secs: u64,
}

/// Response after inserting an item
#[derive(Debug, Serialize)]
pub struct InsertResponse {
    pub id: String,
    pub duplicate: bool,
    pub duplicate_of: Option<String>,
}

/// Deduplication results
#[derive(Debug, Serialize)]
pub struct DedupResponse {
    pub duplicates: Vec<DuplicatePair>,
}

/// A pair of duplicate items
#[derive(Debug, Serialize)]
pub struct DuplicatePair {
    pub id_a: String,
    pub id_b: String,
    pub similarity: f32,
}

/// Clustering results
#[derive(Debug, Serialize)]
pub struct ClusterResponse {
    pub clusters_created: usize,
    pub items_assigned: usize,
}

/// Batch embedding results
#[derive(Debug, Serialize)]
pub struct BatchEmbedResponse {
    pub embeddings: Vec<Vec<f32>>,
}

/// Classification result
#[derive(Debug, Serialize)]
pub struct ClassifyResponse {
    pub classifications: Vec<ClassifyScore>,
}

/// A single classification score
#[derive(Debug, Serialize)]
pub struct ClassifyScore {
    pub label: String,
    pub score: f32,
}

/// Collection info for listing
#[derive(Debug, Serialize)]
pub struct CollectionInfo {
    pub name: String,
    pub embedding_dim: i32,
    pub model_name: String,
    pub item_count: usize,
}
