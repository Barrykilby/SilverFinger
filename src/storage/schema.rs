//! Database schema definitions for Silver Finger

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

/// A named collection with configurable embedding dimensions
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Collection {
    pub name: String,
    pub embedding_dim: i32,
    pub model_name: String,
    pub created_at: DateTime<Utc>,
}

/// A generic item stored in a collection
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Item {
    pub id: String,
    pub content: String,
    pub embedding: Option<Vec<f32>>,
    pub collection: String,
    pub metadata: serde_json::Value,
    pub tags: Vec<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl Item {
    pub fn new(content: String, collection: String) -> Self {
        let now = Utc::now();
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            content,
            embedding: None,
            collection,
            metadata: serde_json::Value::Null,
            tags: Vec::new(),
            created_at: now,
            updated_at: now,
        }
    }

    pub fn with_id(mut self, id: String) -> Self {
        self.id = id;
        self
    }

    pub fn with_metadata(mut self, metadata: serde_json::Value) -> Self {
        self.metadata = metadata;
        self
    }

    pub fn with_tags(mut self, tags: Vec<String>) -> Self {
        self.tags = tags;
        self
    }

    pub fn with_embedding(mut self, embedding: Vec<f32>) -> Self {
        self.embedding = Some(embedding);
        self
    }
}

/// A link between two items
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ItemLink {
    pub from_id: String,
    pub to_id: String,
    pub similarity: f32,
    pub link_type: String,
    pub created_at: DateTime<Utc>,
}

/// Result of inserting an item with deduplication
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum InsertResult {
    Inserted { id: String },
    InsertedWithLinks { id: String, link_count: usize },
    Duplicate { existing_id: String, similarity: f32 },
}

/// A topic cluster
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Cluster {
    pub id: String,
    pub name: String,
    pub description: Option<String>,
    pub collection: Option<String>,
    pub centroid: Option<Vec<f32>>,
    pub item_count: i32,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// Membership of an item in a cluster
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ItemCluster {
    pub item_id: String,
    pub cluster_id: String,
    pub membership_score: f32,
    pub assigned_at: DateTime<Utc>,
}

/// A named entity extracted from items
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entity {
    pub id: String,
    pub name: String,
    pub entity_type: EntityType,
    pub mention_count: i32,
    pub first_seen: DateTime<Utc>,
    pub last_seen: DateTime<Utc>,
}

/// Types of named entities
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EntityType {
    Project,
    Library,
    Api,
    Tool,
    Concept,
    Person,
    Other,
}

impl std::fmt::Display for EntityType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EntityType::Project => write!(f, "project"),
            EntityType::Library => write!(f, "library"),
            EntityType::Api => write!(f, "api"),
            EntityType::Tool => write!(f, "tool"),
            EntityType::Concept => write!(f, "concept"),
            EntityType::Person => write!(f, "person"),
            EntityType::Other => write!(f, "other"),
        }
    }
}

impl std::str::FromStr for EntityType {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "project" => Ok(EntityType::Project),
            "library" => Ok(EntityType::Library),
            "api" => Ok(EntityType::Api),
            "tool" => Ok(EntityType::Tool),
            "concept" => Ok(EntityType::Concept),
            "person" => Ok(EntityType::Person),
            "other" => Ok(EntityType::Other),
            _ => Err(format!("Unknown entity type: {}", s)),
        }
    }
}

/// Search result with score
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    pub item: Item,
    pub score: f32,
    pub vector_score: Option<f32>,
    pub keyword_score: Option<f32>,
}

/// Statistics
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Stats {
    pub total_items: usize,
    pub items_by_collection: std::collections::HashMap<String, usize>,
    pub total_collections: usize,
    pub total_links: usize,
    pub total_clusters: usize,
    pub total_entities: usize,
}
