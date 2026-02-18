use std::sync::Arc;
use std::time::Instant;

use axum::{
    extract::{Path, State},
    http::StatusCode,
    response::IntoResponse,
    routing::{delete, get, post},
    Json, Router,
};
use tower_http::cors::CorsLayer;

use crate::classification::ZeroShotClassifier;
use crate::config::Config;
use crate::embeddings::EmbeddingModel;
use crate::retrieval::{CrossEncoder, HybridRetriever};
use crate::storage::{Item, Storage};

use super::types::*;

pub struct AppState {
    pub storage: Storage,
    pub model: Option<EmbeddingModel>,
    pub cross_encoder: Option<CrossEncoder>,
    pub classifier: Option<ZeroShotClassifier>,
    pub config: Config,
    pub start_time: Instant,
}

pub type SharedState = Arc<AppState>;
type ApiError = (StatusCode, Json<ErrorResponse>);

pub fn build_router(state: SharedState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/stats", get(stats))
        .route("/collections", post(create_collection).get(list_collections))
        .route("/collections/{name}", delete(delete_collection))
        .route("/items", post(insert_item))
        .route("/items/{id}", get(get_item).delete(delete_item_handler))
        .route("/search", post(search))
        .route("/batch/embed", post(batch_embed))
        .route("/classify", post(classify))
        .route("/cluster", post(trigger_cluster))
        .route("/clusters/{collection}", get(list_clusters))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

// ==================== Handlers ====================

async fn health(State(state): State<SharedState>) -> impl IntoResponse {
    let state = &state;
    let uptime = state.start_time.elapsed().as_secs();
    Json(ApiResponse {
        data: HealthResponse {
            status: "ok".to_string(),
            uptime_secs: uptime,
        },
    })
}

async fn stats(State(state): State<SharedState>) -> Result<impl IntoResponse, ApiError> {
    let state = &state;
    state
        .storage
        .get_stats()
        .map(|s| Json(ApiResponse { data: s }))
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: e.to_string(),
                }),
            )
        })
}

async fn create_collection(
    State(state): State<SharedState>,
    Json(req): Json<CreateCollectionRequest>,
) -> Result<impl IntoResponse, ApiError> {
    let state = &state;
    state
        .storage
        .create_collection(&req.name, req.embedding_dim, &req.model_name)
        .map(|c| {
            (
                StatusCode::CREATED,
                Json(ApiResponse {
                    data: CollectionInfo {
                        name: c.name,
                        embedding_dim: c.embedding_dim,
                        model_name: c.model_name,
                        item_count: 0,
                    },
                }),
            )
        })
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: e.to_string(),
                }),
            )
        })
}

async fn list_collections(
    State(state): State<SharedState>,
) -> Result<impl IntoResponse, ApiError> {
    let state = &state;
    let collections = state.storage.list_collections().map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse {
                error: e.to_string(),
            }),
        )
    })?;

    // Get item counts per collection from stats
    let stats = state.storage.get_stats().unwrap_or_else(|_| crate::storage::Stats {
        total_items: 0,
        items_by_collection: std::collections::HashMap::new(),
        total_collections: 0,
        total_links: 0,
        total_clusters: 0,
        total_entities: 0,
    });

    let infos: Vec<CollectionInfo> = collections
        .into_iter()
        .map(|c| {
            let count = stats
                .items_by_collection
                .get(&c.name)
                .copied()
                .unwrap_or(0);
            CollectionInfo {
                name: c.name,
                embedding_dim: c.embedding_dim,
                model_name: c.model_name,
                item_count: count,
            }
        })
        .collect();

    Ok(Json(ApiResponse { data: infos }))
}

async fn delete_collection(
    State(state): State<SharedState>,
    Path(name): Path<String>,
) -> Result<impl IntoResponse, ApiError> {
    let state = &state;
    state
        .storage
        .delete_collection(&name)
        .map(|deleted| {
            if deleted {
                StatusCode::NO_CONTENT
            } else {
                StatusCode::NOT_FOUND
            }
        })
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: e.to_string(),
                }),
            )
        })
}

async fn insert_item(
    State(state): State<SharedState>,
    Json(req): Json<InsertItemRequest>,
) -> Result<impl IntoResponse, ApiError> {
    let state = &state;

    // Build the item
    let mut item = Item::new(req.content.clone(), req.collection)
        .with_metadata(req.metadata)
        .with_tags(req.tags);

    if let Some(id) = req.id {
        item = item.with_id(id);
    }

    // Embed the content if model is available.
    // spawn_blocking moves ONNX inference off the async runtime thread pool.
    if state.model.is_some() {
        let state_clone = Arc::clone(&state);
        let content = req.content.clone();
        let embed_result = tokio::task::spawn_blocking(move || {
            state_clone.model.as_ref().unwrap().embed(&content)
        })
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: format!("Embedding task failed: {}", e),
                }),
            )
        })?;

        match embed_result {
            Ok(embedding) => {
                item = item.with_embedding(embedding);
            }
            Err(e) => {
                eprintln!("Warning: embedding failed: {}", e);
            }
        }
    }

    let item_id = item.id.clone();

    // Insert with dedup if embedding is present, otherwise plain insert
    if item.embedding.is_some() {
        match state
            .storage
            .insert_item_with_links(&item, 0.95, 0.50)
        {
            Ok(result) => {
                let resp = match result {
                    crate::storage::InsertResult::Inserted { id } => InsertResponse {
                        id,
                        duplicate: false,
                        duplicate_of: None,
                    },
                    crate::storage::InsertResult::InsertedWithLinks { id, .. } => InsertResponse {
                        id,
                        duplicate: false,
                        duplicate_of: None,
                    },
                    crate::storage::InsertResult::Duplicate {
                        existing_id,
                        similarity: _,
                    } => InsertResponse {
                        id: existing_id.clone(),
                        duplicate: true,
                        duplicate_of: Some(existing_id),
                    },
                };
                Ok((StatusCode::CREATED, Json(ApiResponse { data: resp })))
            }
            Err(e) => Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: e.to_string(),
                }),
            )),
        }
    } else {
        state.storage.insert_item(&item).map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: e.to_string(),
                }),
            )
        })?;

        Ok((
            StatusCode::CREATED,
            Json(ApiResponse {
                data: InsertResponse {
                    id: item_id,
                    duplicate: false,
                    duplicate_of: None,
                },
            }),
        ))
    }
}

async fn get_item(
    State(state): State<SharedState>,
    Path(id): Path<String>,
) -> Result<impl IntoResponse, ApiError> {
    let state = &state;
    match state.storage.get_item(&id) {
        Ok(Some(mut item)) => {
            item.embedding = None;
            Ok(Json(ApiResponse { data: item }))
        }
        Ok(None) => Err((
            StatusCode::NOT_FOUND,
            Json(ErrorResponse {
                error: format!("Item '{}' not found", id),
            }),
        )),
        Err(e) => Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse {
                error: e.to_string(),
            }),
        )),
    }
}

async fn delete_item_handler(
    State(state): State<SharedState>,
    Path(id): Path<String>,
) -> Result<impl IntoResponse, ApiError> {
    let state = &state;
    state
        .storage
        .delete_item(&id)
        .map(|deleted| {
            if deleted {
                StatusCode::NO_CONTENT
            } else {
                StatusCode::NOT_FOUND
            }
        })
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: e.to_string(),
                }),
            )
        })
}

async fn search(
    State(state): State<SharedState>,
    Json(req): Json<SearchRequest>,
) -> Result<impl IntoResponse, ApiError> {
    let state = &state;

    let results = match req.mode.as_str() {
        "vector" | "keyword" | "hybrid" => {
            // For vector and hybrid modes, we need the embedding model.
            // spawn_blocking moves ONNX inference off the async runtime thread pool.
            if req.mode != "keyword" {
                if state.model.is_none() {
                    return Err((
                        StatusCode::SERVICE_UNAVAILABLE,
                        Json(ErrorResponse {
                            error: "Embedding model not loaded".to_string(),
                        }),
                    ));
                }

                let state_clone = Arc::clone(&state);
                let query = req.query.clone();
                let mode = req.mode.clone();
                let limit = req.limit;

                tokio::task::spawn_blocking(move || {
                    let model = state_clone.model.as_ref().unwrap();
                    let retriever = {
                        let mut r = HybridRetriever::new(&state_clone.storage, model, &state_clone.config);
                        if let Some(ref ce) = state_clone.cross_encoder {
                            r = r.with_cross_encoder(ce);
                        }
                        r
                    };

                    if mode == "vector" {
                        retriever.search_vector(&query, limit)
                    } else {
                        retriever.search(&query, limit)
                    }
                })
                .await
                .map_err(|e| {
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(ErrorResponse {
                            error: format!("Search task failed: {}", e),
                        }),
                    )
                })?
            } else {
                // Keyword-only search
                let items = state.storage.search_items_keyword(
                    &req.query,
                    req.collection.as_deref(),
                    req.limit,
                ).map_err(|e| {
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(ErrorResponse {
                            error: e.to_string(),
                        }),
                    )
                })?;

                // Wrap items as SearchResults with score=1.0
                let results: Vec<crate::storage::SearchResult> = items
                    .into_iter()
                    .enumerate()
                    .map(|(i, item)| crate::storage::SearchResult {
                        item,
                        score: 1.0 - (i as f32 * 0.01),
                        vector_score: None,
                        keyword_score: Some(1.0),
                    })
                    .collect();

                Ok(results)
            }
        }
        _ => {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(ErrorResponse {
                    error: format!("Unknown search mode: '{}'. Use 'hybrid', 'vector', or 'keyword'", req.mode),
                }),
            ));
        }
    };

    results
        .map(|r| {
            // Strip embeddings from results to keep responses compact
            let stripped: Vec<_> = r.into_iter().map(|mut sr| {
                sr.item.embedding = None;
                sr
            }).collect();
            Json(ApiResponse { data: stripped })
        })
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: e.to_string(),
                }),
            )
        })
}

async fn batch_embed(
    State(state): State<SharedState>,
    Json(req): Json<BatchEmbedRequest>,
) -> Result<impl IntoResponse, ApiError> {
    let state = &state;

    if state.model.is_none() {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(ErrorResponse {
                error: "Embedding model not loaded".to_string(),
            }),
        ));
    }

    // spawn_blocking moves ONNX inference off the async runtime thread pool.
    let state_clone = Arc::clone(&state);
    let texts = req.texts;
    tokio::task::spawn_blocking(move || {
        let model = state_clone.model.as_ref().unwrap();
        let text_refs: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();
        model.embed_batch(&text_refs)
    })
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse {
                error: format!("Batch embed task failed: {}", e),
            }),
        )
    })?
    .map(|embeddings| {
        Json(ApiResponse {
            data: BatchEmbedResponse { embeddings },
        })
    })
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse {
                error: e.to_string(),
            }),
        )
    })
}

async fn classify(
    State(state): State<SharedState>,
    Json(req): Json<ClassifyRequest>,
) -> Result<impl IntoResponse, ApiError> {
    if state.classifier.is_none() {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(ErrorResponse {
                error: "Classifier not loaded".to_string(),
            }),
        ));
    }

    let text = req.text;
    let labels = req.labels;

    // spawn_blocking moves ONNX inference off the async runtime thread pool.
    // Clone the Arc so the closure owns it.
    let state_clone = Arc::clone(&state);
    tokio::task::spawn_blocking(move || {
        let classifier = state_clone.classifier.as_ref().unwrap();
        let label_refs: Vec<&str> = labels.iter().map(|s| s.as_str()).collect();
        classifier.classify(&text, &label_refs)
    })
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse {
                error: format!("Classification task failed: {}", e),
            }),
        )
    })?
    .map(|scores| {
        let classifications: Vec<ClassifyScore> = scores
            .into_iter()
            .map(|(label, score)| ClassifyScore { label, score })
            .collect();
        Json(ApiResponse {
            data: ClassifyResponse { classifications },
        })
    })
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse {
                error: e.to_string(),
            }),
        )
    })
}

async fn trigger_cluster(
    State(state): State<SharedState>,
    Json(req): Json<ClusterRequest>,
) -> Result<impl IntoResponse, ApiError> {
    let state = &state;

    // Get all embeddings for the specified collection (or all)
    let embeddings = state
        .storage
        .get_all_embeddings(req.collection.as_deref())
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: e.to_string(),
                }),
            )
        })?;

    if embeddings.is_empty() {
        return Ok(Json(ApiResponse {
            data: ClusterResponse {
                clusters_created: 0,
                items_assigned: 0,
            },
        }));
    }

    // Simple incremental clustering: assign items to existing clusters or create new ones
    let existing_clusters = state.storage.list_clusters().map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse {
                error: e.to_string(),
            }),
        )
    })?;

    let mut clusters_created = 0;
    let mut items_assigned = 0;

    for (item_id, embedding) in &embeddings {
        // Find best matching cluster
        let best = crate::storage::clustering::find_best_cluster(embedding, &existing_clusters);

        if let Some((cluster_id, score)) = best {
            state
                .storage
                .assign_item_to_cluster(item_id, &cluster_id, score)
                .map_err(|e| {
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(ErrorResponse {
                            error: e.to_string(),
                        }),
                    )
                })?;
            items_assigned += 1;
        }
        // New cluster creation could be added here for items that don't match any cluster
    }

    Ok(Json(ApiResponse {
        data: ClusterResponse {
            clusters_created,
            items_assigned,
        },
    }))
}

async fn list_clusters(
    State(state): State<SharedState>,
    Path(collection): Path<String>,
) -> Result<impl IntoResponse, ApiError> {
    let state = &state;

    let all_clusters = state.storage.list_clusters().map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse {
                error: e.to_string(),
            }),
        )
    })?;

    // Filter clusters by collection
    let filtered: Vec<_> = all_clusters
        .into_iter()
        .filter(|c| c.collection.as_deref() == Some(collection.as_str()))
        .collect();

    Ok(Json(ApiResponse { data: filtered }))
}
