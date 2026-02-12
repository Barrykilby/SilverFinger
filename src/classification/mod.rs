//! Zero-shot text classification using DeBERTa-v3 NLI entailment scoring
//!
//! Classifies text into arbitrary categories without training data by
//! scoring "This text is about {label}" as an NLI hypothesis.

use anyhow::{Context, Result};
use ort::execution_providers::ExecutionProvider;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use std::path::Path;
use std::sync::Mutex;
use tokenizers::Tokenizer;

/// Zero-shot classifier using NLI entailment
pub struct ZeroShotClassifier {
    session: Mutex<Session>,
    tokenizer: Tokenizer,
}

impl ZeroShotClassifier {
    /// Load the classifier from model files.
    ///
    /// Expects a DeBERTa-v3 NLI model (ONNX) and its tokenizer.
    pub fn load(model_path: impl AsRef<Path>, tokenizer_path: impl AsRef<Path>) -> Result<Self> {
        tracing::info!("Loading zero-shot classifier from {:?}", model_path.as_ref());

        // Try CUDA, fall back to CPU
        let session = {
            let cuda = ort::execution_providers::CUDAExecutionProvider::default();
            if cuda.is_available().unwrap_or(false) {
                tracing::info!("Zero-shot classifier: using CUDA");
                Session::builder()
                    .context("Failed to create session builder")?
                    .with_execution_providers([cuda.build()])
                    .context("Failed to set CUDA EP")?
                    .with_optimization_level(GraphOptimizationLevel::Level3)
                    .context("Failed to set optimization level")?
                    .commit_from_file(model_path.as_ref())
                    .context("Failed to load classifier model")?
            } else {
                tracing::info!("Zero-shot classifier: using CPU");
                Session::builder()
                    .context("Failed to create session builder")?
                    .with_optimization_level(GraphOptimizationLevel::Level3)
                    .context("Failed to set optimization level")?
                    .commit_from_file(model_path.as_ref())
                    .context("Failed to load classifier model")?
            }
        };

        let tokenizer = Tokenizer::from_file(tokenizer_path.as_ref())
            .map_err(|e| anyhow::anyhow!("Failed to load classifier tokenizer: {}", e))?;

        Ok(Self {
            session: Mutex::new(session),
            tokenizer,
        })
    }

    /// Load from the standard models directory.
    pub fn load_from_dir(models_dir: impl AsRef<Path>) -> Result<Self> {
        let dir = models_dir.as_ref();
        Self::load(
            dir.join("deberta-v3-xsmall-zeroshot.onnx"),
            dir.join("deberta-v3-tokenizer.json"),
        )
    }

    /// Classify text into the given labels.
    ///
    /// Uses NLI entailment scoring: for each label, scores the hypothesis
    /// "This text is about {label}" against the premise (input text).
    ///
    /// Returns (label, score) pairs sorted by score descending.
    pub fn classify(&self, text: &str, labels: &[&str]) -> Result<Vec<(String, f32)>> {
        if labels.is_empty() {
            return Ok(Vec::new());
        }

        // Build hypothesis pairs: (premise, hypothesis)
        let hypotheses: Vec<String> = labels
            .iter()
            .map(|label| format!("This text is about {}.", label))
            .collect();

        let pairs: Vec<(&str, &str)> = hypotheses.iter().map(|h| (text, h.as_str())).collect();
        let batch_size = pairs.len();

        // Tokenize pairs
        let encodings = self
            .tokenizer
            .encode_batch(pairs, true)
            .map_err(|e| anyhow::anyhow!("Tokenization failed: {}", e))?;

        let max_len = encodings
            .iter()
            .map(|e| e.get_ids().len())
            .max()
            .unwrap_or(0)
            .min(512);

        // Build input tensors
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
            .map_err(|_| anyhow::anyhow!("Failed to lock classifier session"))?;

        let outputs = session
            .run(ort::inputs![
                "input_ids" => input_ids_tensor,
                "attention_mask" => attention_mask_tensor,
            ])
            .context("Classification inference failed")?;

        // Extract logits — shape: (batch_size, 3) for NLI (contradiction, neutral, entailment)
        let output_tensor = outputs
            .get("logits")
            .or_else(|| outputs.get("output"))
            .context("No output tensor found in classifier")?;

        let (shape, data) = output_tensor
            .try_extract_tensor::<f32>()
            .context("Failed to extract classifier output tensor")?;

        let num_classes = shape.last().copied().unwrap_or(3) as usize;

        // Extract entailment scores (index 2 for NLI models: contradiction=0, neutral=1, entailment=2)
        let entailment_idx = if num_classes >= 3 { 2 } else { num_classes - 1 };

        let mut results: Vec<(String, f32)> = labels
            .iter()
            .enumerate()
            .map(|(i, label)| {
                let logits_start = i * num_classes;
                let entailment_logit = data[logits_start + entailment_idx];

                // Apply softmax over the 3 NLI classes to get probability
                let max_logit = (0..num_classes)
                    .map(|j| data[logits_start + j])
                    .fold(f32::NEG_INFINITY, f32::max);

                let exp_sum: f32 = (0..num_classes)
                    .map(|j| (data[logits_start + j] - max_logit).exp())
                    .sum();

                let entailment_prob = (entailment_logit - max_logit).exp() / exp_sum;

                (label.to_string(), entailment_prob)
            })
            .collect();

        // Sort by score descending
        results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "Requires DeBERTa model files"]
    fn test_zero_shot_classification() -> Result<()> {
        let classifier = ZeroShotClassifier::load_from_dir("models")?;

        let results = classifier.classify(
            "The band played amazing guitar solos at the concert last night",
            &["music", "sports", "technology", "food"],
        )?;

        assert!(!results.is_empty());
        assert_eq!(results[0].0, "music"); // Should be classified as music
        assert!(results[0].1 > results.last().unwrap().1); // Top should beat bottom

        Ok(())
    }
}
