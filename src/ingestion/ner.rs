//! GLiNER-based Named Entity Recognition
//!
//! Uses gline-rs to run zero-shot NER on item content, extracting
//! general-purpose entities (people, places, organizations, etc.)
//! rather than just code entities (file paths, function names).

use anyhow::{Context, Result};
use std::path::Path;
use std::sync::Mutex;

use gliner::{GLiNER, Parameters, RuntimeParameters, TextInput, TokenMode};

/// An entity extracted by the NER model
#[derive(Debug, Clone)]
pub struct ExtractedEntity {
    pub text: String,
    pub label: String,
    pub score: f32,
}

/// NER model wrapper with configurable entity labels
pub struct NERModel {
    model: Mutex<GLiNER<TokenMode>>,
    default_labels: Vec<String>,
    confidence_threshold: f32,
}

impl NERModel {
    /// Load a GLiNER model from the models directory.
    ///
    /// Expects `gliner-small-v2.1.onnx` and `gliner-tokenizer.json` in `models_dir`.
    pub fn load(models_dir: impl AsRef<Path>, confidence_threshold: f32) -> Result<Self> {
        let dir = models_dir.as_ref();
        let model_path = dir.join("gliner-small-v2.1.onnx");
        let tokenizer_path = dir.join("gliner-tokenizer.json");

        tracing::info!("Loading GLiNER NER model from {:?}", model_path);

        let model = GLiNER::<TokenMode>::new(
            Parameters::default(),
            RuntimeParameters::default(),
            tokenizer_path.to_str().unwrap_or("tokenizer.json"),
            model_path.to_str().unwrap_or("model.onnx"),
        )
        .context("Failed to load GLiNER model")?;

        Ok(Self {
            model: Mutex::new(model),
            default_labels: vec![
                "person".into(),
                "organization".into(),
                "location".into(),
                "product".into(),
                "event".into(),
            ],
            confidence_threshold,
        })
    }

    /// Set the default entity labels used when no labels are explicitly provided.
    pub fn with_labels(mut self, labels: Vec<String>) -> Self {
        self.default_labels = labels;
        self
    }

    /// Extract entities from text using the specified labels (or defaults).
    pub fn extract(&self, text: &str, labels: Option<&[String]>) -> Result<Vec<ExtractedEntity>> {
        let labels_to_use = labels.unwrap_or(&self.default_labels);
        let label_refs: Vec<&str> = labels_to_use.iter().map(|s| s.as_str()).collect();

        let input = TextInput::from_str(&[text], &label_refs)
            .context("Failed to create GLiNER input")?;

        let model = self
            .model
            .lock()
            .map_err(|_| anyhow::anyhow!("Failed to lock NER model"))?;

        let output = model.inference(input).context("GLiNER inference failed")?;

        let mut entities = Vec::new();
        for doc_entities in output {
            for entity in doc_entities {
                if entity.score >= self.confidence_threshold {
                    entities.push(ExtractedEntity {
                        text: entity.text.clone(),
                        label: entity.label.clone(),
                        score: entity.score,
                    });
                }
            }
        }

        Ok(entities)
    }

    /// Extract entities from multiple texts in a batch.
    pub fn extract_batch(
        &self,
        texts: &[&str],
        labels: Option<&[String]>,
    ) -> Result<Vec<Vec<ExtractedEntity>>> {
        let labels_to_use = labels.unwrap_or(&self.default_labels);
        let label_refs: Vec<&str> = labels_to_use.iter().map(|s| s.as_str()).collect();

        let input = TextInput::from_str(texts, &label_refs)
            .context("Failed to create GLiNER batch input")?;

        let model = self
            .model
            .lock()
            .map_err(|_| anyhow::anyhow!("Failed to lock NER model"))?;

        let output = model.inference(input).context("GLiNER batch inference failed")?;

        let threshold = self.confidence_threshold;
        let results: Vec<Vec<ExtractedEntity>> = output
            .into_iter()
            .map(|doc_entities| {
                doc_entities
                    .into_iter()
                    .filter(|e| e.score >= threshold)
                    .map(|e| ExtractedEntity {
                        text: e.text.clone(),
                        label: e.label.clone(),
                        score: e.score,
                    })
                    .collect()
            })
            .collect();

        Ok(results)
    }
}

/// Predefined label sets for different use cases
pub mod label_sets {
    pub fn freetime() -> Vec<String> {
        vec![
            "event".into(),
            "venue".into(),
            "city".into(),
            "date".into(),
            "price".into(),
            "artist".into(),
            "genre".into(),
        ]
    }

    pub fn general() -> Vec<String> {
        vec![
            "person".into(),
            "organization".into(),
            "product".into(),
            "location".into(),
            "topic".into(),
        ]
    }
}
