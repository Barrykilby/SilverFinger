//! ONNX Runtime embedding model wrapper

use anyhow::{Context, Result};
use ort::execution_providers::{CUDAExecutionProvider, ExecutionProvider};
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use std::path::Path;
use std::sync::{Arc, Mutex};
use tokenizers::Tokenizer;

/// Resolve tokenizer path: prefer model-family-specific tokenizer, fall back to generic
fn resolve_tokenizer_path(models_dir: &Path, model_name: &str) -> std::path::PathBuf {
    // Try exact model name tokenizer: "bge-small-en-v1.5-tokenizer.json"
    let exact = models_dir.join(format!("{}-tokenizer.json", model_name));
    if exact.exists() {
        return exact;
    }

    // Try model family prefix: "bge-tokenizer.json" for "bge-small-en-v1.5"
    if let Some(family) = model_name.split('-').next() {
        let family_path = models_dir.join(format!("{}-tokenizer.json", family));
        if family_path.exists() {
            return family_path;
        }
    }

    // Fall back to generic tokenizer
    models_dir.join("tokenizer.json")
}

/// Known model dimensions
fn model_dimension(model_name: &str) -> usize {
    match model_name {
        "bge-base-en-v1.5" => 768,
        "nomic-embed-text-v1.5" => 768,
        _ => 384, // all-MiniLM-L6-v2, bge-small-en-v1.5, etc.
    }
}

/// Whether a model supports Matryoshka (variable-dimension) embeddings
fn supports_matryoshka(model_name: &str) -> bool {
    matches!(model_name, "nomic-embed-text-v1.5")
}

use super::cache::EmbeddingCache;

/// Embedding model using ONNX Runtime
pub struct EmbeddingModel {
    session: Mutex<Session>,
    tokenizer: Arc<Tokenizer>,
    embedding_dim: usize,
    model_name: String,
    cache: EmbeddingCache,
}

impl EmbeddingModel {
    /// Load an embedding model from the models directory using the given model name
    pub fn load_model(models_dir: impl AsRef<Path>, model_name: &str) -> Result<Self> {
        let models_dir = models_dir.as_ref();

        let model_path = models_dir.join(format!("{}.onnx", model_name));

        // Try model-specific tokenizer first (e.g., bge-tokenizer.json for bge-small-en-v1.5)
        let tokenizer_path = resolve_tokenizer_path(models_dir, model_name);

        Self::load_from_paths(&model_path, &tokenizer_path, model_name)
    }

    /// Load the default model (all-MiniLM-L6-v2) from the models directory
    pub fn load(models_dir: impl AsRef<Path>) -> Result<Self> {
        Self::load_model(models_dir, "all-MiniLM-L6-v2")
    }

    /// Load from specific paths
    pub fn load_from_paths(
        model_path: impl AsRef<Path>,
        tokenizer_path: impl AsRef<Path>,
        model_name: &str,
    ) -> Result<Self> {
        tracing::info!("Loading ONNX model from {:?}", model_path.as_ref());

        // Initialize ONNX Runtime session - try CUDA first, fall back to CPU
        let cuda = CUDAExecutionProvider::default();
        let session = if cuda.is_available().unwrap_or(false) {
            tracing::info!("CUDA execution provider available, using GPU acceleration");
            Session::builder()
                .context("Failed to create session builder")?
                .with_execution_providers([cuda.build()])
                .context("Failed to set CUDA execution provider")?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .context("Failed to set optimization level")?
                .commit_from_file(model_path.as_ref())
                .context("Failed to load ONNX model")?
        } else {
            tracing::info!("CUDA not available, using CPU execution provider");
            Session::builder()
                .context("Failed to create session builder")?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .context("Failed to set optimization level")?
                .commit_from_file(model_path.as_ref())
                .context("Failed to load ONNX model")?
        };

        tracing::info!("Loading tokenizer from {:?}", tokenizer_path.as_ref());

        let tokenizer = Tokenizer::from_file(tokenizer_path.as_ref())
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {}", e))?;

        let embedding_dim = model_dimension(model_name);

        Ok(Self {
            session: Mutex::new(session),
            tokenizer: Arc::new(tokenizer),
            embedding_dim,
            model_name: model_name.to_string(),
            cache: EmbeddingCache::default(),
        })
    }

    /// Get the model name
    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    /// Get the embedding dimension
    pub fn embedding_dim(&self) -> usize {
        self.embedding_dim
    }

    /// Generate embedding for a single text (cached)
    pub fn embed(&self, text: &str) -> Result<Vec<f32>> {
        // Check cache first
        if let Some(cached) = self.cache.get(text) {
            return Ok(cached);
        }

        let embeddings = self.embed_batch(&[text])?;
        let embedding = embeddings.into_iter().next().unwrap();

        // Store in cache
        self.cache.insert(text.to_string(), embedding.clone());

        Ok(embedding)
    }

    /// Generate embedding truncated to a target dimension (Matryoshka).
    ///
    /// Only works with models that support Matryoshka embeddings (e.g. nomic-embed-text-v1.5).
    /// The embedding is generated at full dimension, then truncated and re-normalized.
    /// Common target dimensions: 64, 128, 256, 384, 512, 768.
    pub fn embed_with_dim(&self, text: &str, target_dim: usize) -> Result<Vec<f32>> {
        if !supports_matryoshka(&self.model_name) {
            anyhow::bail!(
                "Model '{}' does not support Matryoshka embeddings; use embed() instead",
                self.model_name
            );
        }
        if target_dim > self.embedding_dim {
            anyhow::bail!(
                "Target dimension {} exceeds model dimension {}",
                target_dim,
                self.embedding_dim
            );
        }

        let mut embedding = self.embed(text)?;
        embedding.truncate(target_dim);

        // Re-normalize after truncation
        let norm: f32 = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for val in embedding.iter_mut() {
                *val /= norm;
            }
        }

        Ok(embedding)
    }

    /// Generate embeddings for multiple texts
    pub fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        // Tokenize all texts
        let encodings = self
            .tokenizer
            .encode_batch(texts.to_vec(), true)
            .map_err(|e| anyhow::anyhow!("Tokenization failed: {}", e))?;

        // Find max length for padding, capped at model's max sequence length.
        // BGE and MiniLM models have a 512-token position embedding limit.
        // Inputs longer than this cause ONNX inference failures.
        let model_max_len = 512;
        let max_len = encodings
            .iter()
            .map(|e| e.get_ids().len().min(model_max_len))
            .max()
            .unwrap_or(0);

        let batch_size = texts.len();

        // Prepare input tensors
        let mut input_ids: Vec<i64> = Vec::with_capacity(batch_size * max_len);
        let mut attention_mask: Vec<i64> = Vec::with_capacity(batch_size * max_len);
        let mut token_type_ids: Vec<i64> = Vec::with_capacity(batch_size * max_len);

        for encoding in &encodings {
            let ids = encoding.get_ids();
            let mask = encoding.get_attention_mask();
            let type_ids = encoding.get_type_ids();

            // Add tokens with padding
            for i in 0..max_len {
                if i < ids.len() {
                    input_ids.push(ids[i] as i64);
                    attention_mask.push(mask[i] as i64);
                    token_type_ids.push(type_ids[i] as i64);
                } else {
                    input_ids.push(0);
                    attention_mask.push(0);
                    token_type_ids.push(0);
                }
            }
        }

        // Create tensors
        let input_ids_tensor = Tensor::from_array(([batch_size, max_len], input_ids.into_boxed_slice()))
            .context("Failed to create input_ids tensor")?;

        let attention_mask_tensor = Tensor::from_array(([batch_size, max_len], attention_mask.into_boxed_slice()))
            .context("Failed to create attention_mask tensor")?;

        let token_type_ids_tensor = Tensor::from_array(([batch_size, max_len], token_type_ids.into_boxed_slice()))
            .context("Failed to create token_type_ids tensor")?;

        // Run inference (using Mutex for interior mutability)
        let mut session = self.session.lock()
            .map_err(|_| anyhow::anyhow!("Failed to lock session"))?;

        let outputs = session
            .run(ort::inputs![
                "input_ids" => input_ids_tensor,
                "attention_mask" => attention_mask_tensor,
                "token_type_ids" => token_type_ids_tensor,
            ])
            .context("ONNX inference failed")?;

        // Extract embeddings from last_hidden_state
        // Shape: (batch_size, seq_len, hidden_size)
        let output_tensor = outputs
            .get("last_hidden_state")
            .or_else(|| outputs.get("output"))
            .context("No output tensor found")?;

        let (shape, data) = output_tensor
            .try_extract_tensor::<f32>()
            .context("Failed to extract output tensor")?;

        // Shape: (batch_size, seq_len, hidden_size)
        let hidden_size = self.embedding_dim;
        let actual_seq_len = shape[1] as usize;

        // Mean pooling with attention mask
        let mut embeddings = Vec::with_capacity(batch_size);

        for batch_idx in 0..batch_size {
            let encoding = &encodings[batch_idx];
            let seq_len = encoding.get_ids().len().min(actual_seq_len);

            // Calculate offset into the flat data array
            let batch_offset = batch_idx * actual_seq_len * hidden_size;

            // Mean pooling over non-padding tokens
            let mut pooled = vec![0.0f32; hidden_size];
            let mut count = 0.0f32;

            for token_idx in 0..seq_len {
                let token_offset = batch_offset + token_idx * hidden_size;
                for (i, val) in pooled.iter_mut().enumerate() {
                    *val += data[token_offset + i];
                }
                count += 1.0;
            }

            if count > 0.0 {
                for val in pooled.iter_mut() {
                    *val /= count;
                }
            }

            // L2 normalize
            let norm: f32 = pooled.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > 0.0 {
                for val in pooled.iter_mut() {
                    *val /= norm;
                }
            }

            embeddings.push(pooled);
        }

        Ok(embeddings)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "Requires model files"]
    fn test_embedding_model() -> Result<()> {
        let model = EmbeddingModel::load("models")?;

        let embedding = model.embed("Hello, world!")?;
        assert_eq!(embedding.len(), 384);

        // Check normalization
        let norm: f32 = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 0.01);

        Ok(())
    }

    #[test]
    #[ignore = "Requires model files"]
    fn test_batch_embedding() -> Result<()> {
        let model = EmbeddingModel::load("models")?;

        let texts = vec!["Hello", "World", "Test"];
        let embeddings = model.embed_batch(&texts)?;

        assert_eq!(embeddings.len(), 3);
        for emb in &embeddings {
            assert_eq!(emb.len(), 384);
        }

        Ok(())
    }
}
