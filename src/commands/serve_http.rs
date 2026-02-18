//! HTTP server command

use anyhow::{Context, Result};
use std::sync::Arc;
use std::time::Instant;

use crate::classification::ZeroShotClassifier;
use crate::config::Config;
use crate::embeddings::EmbeddingModel;
use crate::http::routes::{build_router, AppState};
use crate::retrieval::CrossEncoder;
use crate::storage::Storage;

pub async fn run(host: Option<String>, port: Option<u16>) -> Result<()> {
    let config = Config::load()?;
    config.ensure_dirs()?;

    let host = host.unwrap_or_else(|| config.http.host.clone());
    let port = port.unwrap_or(config.http.port);

    let storage = Storage::open(&config.db_path).context("Failed to open database")?;

    let model = EmbeddingModel::load_model(&config.models_dir, &config.embedding_model).ok();
    if model.is_some() {
        eprintln!("Embedding model loaded");
    } else {
        eprintln!("Warning: Embedding model not available");
    }

    let cross_encoder = CrossEncoder::load_from_dir(&config.models_dir).ok();
    if cross_encoder.is_some() {
        eprintln!("Cross-encoder loaded");
    }

    let classifier = ZeroShotClassifier::load_from_dir(&config.models_dir).ok();
    if classifier.is_some() {
        eprintln!("Zero-shot classifier loaded");
    }

    let state = Arc::new(AppState {
        storage,
        model,
        cross_encoder,
        classifier,
        config,
        start_time: Instant::now(),
    });

    let app = build_router(state);
    let addr = format!("{}:{}", host, port);
    eprintln!("Silver Finger HTTP server listening on {}", addr);

    let listener = tokio::net::TcpListener::bind(&addr).await?;
    axum::serve(listener, app).await?;

    Ok(())
}
