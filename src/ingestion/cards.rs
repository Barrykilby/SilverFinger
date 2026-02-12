//! Item creation utilities
//!
//! Provides helper functions for creating items with automatic entity extraction.

use crate::storage::Item;
use super::extract::extract_entities;

/// Create an item from content with automatic tag extraction
pub fn create_item(content: String, collection: String) -> Item {
    let entities = extract_entities(&content);

    let mut item = Item::new(content, collection);
    item.tags = entities.tags;

    item
}

/// Create an item with metadata
pub fn create_item_with_metadata(
    content: String,
    collection: String,
    metadata: serde_json::Value,
) -> Item {
    let entities = extract_entities(&content);

    let mut item = Item::new(content, collection);
    item.tags = entities.tags;
    item.metadata = metadata;

    item
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_create_item_extracts_tags() {
        // Content with hashtags to trigger tag extraction
        let item = create_item(
            "Deploy containers for the event service #docker #kubernetes".to_string(),
            "test".to_string(),
        );
        assert!(!item.tags.is_empty());
        assert!(item.tags.contains(&"docker".to_string()));
        assert_eq!(item.collection, "test");
    }

    #[test]
    fn test_create_item_with_metadata() {
        let metadata = serde_json::json!({"source": "test", "priority": 1});
        let item = create_item_with_metadata(
            "Some content".to_string(),
            "events".to_string(),
            metadata.clone(),
        );
        assert_eq!(item.metadata, metadata);
        assert_eq!(item.collection, "events");
    }
}
