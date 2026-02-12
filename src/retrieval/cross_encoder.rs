//! Cross-encoder reranking using ONNX Runtime
//!
//! Scores query-document pairs using a cross-encoder model for more accurate
//! relevance assessment than bi-encoder cosine similarity.

use anyhow::{Context, Result};
use ort::execution_providers::{CUDAExecutionProvider, ExecutionProvider};
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use std::path::Path;
use std::sync::Mutex;
use tokenizers::Tokenizer;

/// Cross-encoder model for reranking query-document pairs
pub struct CrossEncoder {
    session: Mutex<Session>,
    tokenizer: Tokenizer,
}

impl CrossEncoder {
    /// Load a cross-encoder model from specific paths
    pub fn load(model_path: impl AsRef<Path>, tokenizer_path: impl AsRef<Path>) -> Result<Self> {
        tracing::info!("Loading cross-encoder from {:?}", model_path.as_ref());

        // Try CUDA execution provider first, fall back to CPU
        let cuda = CUDAExecutionProvider::default();
        let session = if cuda.is_available().unwrap_or(false) {
            tracing::info!("Cross-encoder: using CUDA execution provider");
            Session::builder()
                .context("Failed to create session builder")?
                .with_execution_providers([cuda.build()])
                .context("Failed to set CUDA execution provider")?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .context("Failed to set optimization level")?
                .commit_from_file(model_path.as_ref())
                .context("Failed to load cross-encoder ONNX model")?
        } else {
            tracing::info!("Cross-encoder: using CPU execution provider");
            Session::builder()
                .context("Failed to create session builder")?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .context("Failed to set optimization level")?
                .commit_from_file(model_path.as_ref())
                .context("Failed to load cross-encoder ONNX model")?
        };

        tracing::info!("Cross-encoder loaded: {:?}", model_path.as_ref());

        let tokenizer = Tokenizer::from_file(tokenizer_path.as_ref())
            .map_err(|e| anyhow::anyhow!("Failed to load cross-encoder tokenizer: {}", e))?;

        Ok(Self {
            session: Mutex::new(session),
            tokenizer,
        })
    }

    /// Load from the standard models directory
    pub fn load_from_dir(models_dir: impl AsRef<Path>) -> Result<Self> {
        let dir = models_dir.as_ref();
        Self::load(
            dir.join("mxbai-rerank-xsmall-v1.onnx"),
            dir.join("mxbai-rerank-tokenizer.json"),
        )
    }

    /// Score a single query-document pair. Returns a relevance score (higher = more relevant).
    pub fn score(&self, query: &str, document: &str) -> Result<f32> {
        let scores = self.score_batch(query, &[document])?;
        Ok(scores[0])
    }

    /// Score multiple documents against a single query.
    /// Returns relevance scores in the same order as documents.
    pub fn score_batch(&self, query: &str, documents: &[&str]) -> Result<Vec<f32>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }

        let batch_size = documents.len();

        // Encode query-document pairs
        // Cross-encoders expect pairs: [CLS] query [SEP] document [SEP]
        let pairs: Vec<_> = documents.iter().map(|doc| (query, *doc)).collect();

        let encodings = self
            .tokenizer
            .encode_batch(pairs, true)
            .map_err(|e| anyhow::anyhow!("Cross-encoder tokenization failed: {}", e))?;

        // Find max length for padding (cap at 512 for DeBERTa)
        let max_len = encodings
            .iter()
            .map(|e| e.get_ids().len())
            .max()
            .unwrap_or(0)
            .min(512);

        // Prepare input tensors (DeBERTa-v2 does not use token_type_ids)
        let mut input_ids: Vec<i64> = Vec::with_capacity(batch_size * max_len);
        let mut attention_mask: Vec<i64> = Vec::with_capacity(batch_size * max_len);

        for encoding in &encodings {
            let ids = encoding.get_ids();
            let mask = encoding.get_attention_mask();

            for i in 0..max_len {
                if i < ids.len() {
                    input_ids.push(ids[i] as i64);
                    attention_mask.push(mask[i] as i64);
                } else {
                    input_ids.push(0);
                    attention_mask.push(0);
                }
            }
        }

        // Create tensors
        let input_ids_tensor =
            Tensor::from_array(([batch_size, max_len], input_ids.into_boxed_slice()))
                .context("Failed to create input_ids tensor")?;

        let attention_mask_tensor =
            Tensor::from_array(([batch_size, max_len], attention_mask.into_boxed_slice()))
                .context("Failed to create attention_mask tensor")?;

        // Run inference
        let mut session = self
            .session
            .lock()
            .map_err(|_| anyhow::anyhow!("Failed to lock cross-encoder session"))?;

        let outputs = session
            .run(ort::inputs![
                "input_ids" => input_ids_tensor,
                "attention_mask" => attention_mask_tensor,
            ])
            .context("Cross-encoder inference failed")?;

        // Extract logits — shape: (batch_size, 1) for binary classification
        let output_tensor = outputs
            .get("logits")
            .or_else(|| outputs.get("output"))
            .context("No output tensor found in cross-encoder")?;

        let (_shape, data) = output_tensor
            .try_extract_tensor::<f32>()
            .context("Failed to extract cross-encoder output tensor")?;

        // For single-label classification, take the first (or only) logit per sample
        let scores: Vec<f32> = (0..batch_size)
            .map(|i| {
                // Some models output [batch, 1], others [batch, 2] (neg/pos logits)
                // For reranking, we want the raw relevance score
                data[i * (_shape.last().copied().unwrap_or(1) as usize)]
            })
            .collect();

        Ok(scores)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "Requires cross-encoder model files"]
    fn test_cross_encoder_scoring() -> Result<()> {
        let models_dir = "/home/barry/.local/share/johnny/models";
        let encoder = CrossEncoder::load_from_dir(models_dir)?;

        // Relevant pair should score higher than irrelevant
        let relevant = encoder.score("What is Rust?", "Rust is a systems programming language")?;
        let irrelevant = encoder.score("What is Rust?", "Today is a sunny day")?;

        println!("Relevant: {}, Irrelevant: {}", relevant, irrelevant);
        assert!(relevant > irrelevant, "Relevant should score higher");

        Ok(())
    }

    #[test]
    #[ignore = "Requires cross-encoder model files"]
    fn test_cross_encoder_batch() -> Result<()> {
        let models_dir = "/home/barry/.local/share/johnny/models";
        let encoder = CrossEncoder::load_from_dir(models_dir)?;

        let query = "How does the Johnny memory system work?";
        let docs = vec![
            "Johnny is a persistent memory system for Claude Code using Rust and DuckDB",
            "The weather in London is often rainy",
            "Johnny uses hybrid vector and keyword search for retrieval",
        ];

        let scores = encoder.score_batch(query, &docs)?;
        assert_eq!(scores.len(), 3);

        // Doc 0 and 2 should score higher than doc 1
        println!("Scores: {:?}", scores);
        assert!(scores[0] > scores[1]);
        assert!(scores[2] > scores[1]);

        Ok(())
    }
}
