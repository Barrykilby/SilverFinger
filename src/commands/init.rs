//! Initialize database and models

use anyhow::{Context, Result};
use crate::config::{get_data_dir, get_models_dir, Config};
use crate::storage::Storage;

pub async fn run() -> Result<()> {
    println!("Initializing Silver Finger...");

    // Load or create config
    let config = Config::default();
    config.ensure_dirs()?;
    config.save()?;
    println!("  Config saved to {:?}", crate::config::get_config_path());

    // Initialize database
    let db_path = &config.db_path;
    println!("  Creating database at {:?}", db_path);

    let _storage = Storage::open(db_path)
        .context("Failed to initialize database")?;

    println!("  Database initialized with schema");

    // Check for models
    let models_dir = get_models_dir();
    let model_path = models_dir.join("bge-small-en-v1.5.onnx");
    let tokenizer_path = models_dir.join("tokenizer.json");

    if model_path.exists() && tokenizer_path.exists() {
        println!("  Models found at {:?}", models_dir);

        print!("  Verifying model... ");
        match crate::embeddings::EmbeddingModel::load(&models_dir) {
            Ok(model) => {
                let _ = model.embed("test");
                println!("OK ({}D embeddings)", model.embedding_dim());
            }
            Err(e) => {
                println!("FAILED");
                println!("    Error: {}", e);
                println!("    You may need to re-download the models");
            }
        }
    } else {
        println!("  Models not found at {:?}", models_dir);
        println!("  Please copy the following files to the models directory:");
        println!("    - bge-small-en-v1.5.onnx (or bge-base-en-v1.5.onnx)");
        println!("    - tokenizer.json");
    }

    println!();
    println!("Silver Finger initialized successfully!");
    println!();
    println!("Data directory: {:?}", get_data_dir());
    println!();
    println!("Next steps:");
    println!("  1. Run 'silver-finger daemon' to start the daemon");
    println!("  2. Run 'silver-finger stats' to verify the database");
    println!("  3. Use the HTTP API: 'silver-finger serve'");

    Ok(())
}
