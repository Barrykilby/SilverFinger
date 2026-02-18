//! SPLADE sparse embedding model (Qdrant/Splade_PP_en_v1)
//!
//! Produces sparse vectors over the BERT vocabulary (30,522 tokens).
//! Each entry is (token_id, weight) where weight = max_seq(log(1 + ReLU(logit))).
//! Typical sparsity: ~113 non-zero entries per encoding (99.6% sparse).

use anyhow::{Context, Result};
use ort::execution_providers::{CUDAExecutionProvider, ExecutionProvider};
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use std::path::Path;
use std::sync::{Arc, Mutex};
use tokenizers::Tokenizer;

const VOCAB_SIZE: usize = 30_522;
const MAX_SEQ_LEN: usize = 256;

/// SPLADE sparse embedding model
pub struct SpladeModel {
    session: Mutex<Session>,
    tokenizer: Arc<Tokenizer>,
}

impl SpladeModel {
    /// Load SPLADE model from `models_dir/splade-pp-en-v1/`
    pub fn load(models_dir: &Path) -> Result<Self> {
        let splade_dir = models_dir.join("splade-pp-en-v1");
        let model_path = splade_dir.join("model.onnx");
        let tokenizer_path = splade_dir.join("tokenizer.json");

        anyhow::ensure!(
            model_path.exists(),
            "SPLADE model not found at {}",
            model_path.display()
        );
        anyhow::ensure!(
            tokenizer_path.exists(),
            "SPLADE tokenizer not found at {}",
            tokenizer_path.display()
        );

        let cuda = CUDAExecutionProvider::default();
        let session = if cuda.is_available().unwrap_or(false) {
            tracing::info!("Loading SPLADE with CUDA");
            Session::builder()
                .context("Failed to create session builder")?
                .with_execution_providers([cuda.build()])
                .context("Failed to set CUDA execution provider")?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .context("Failed to set optimization level")?
                .commit_from_file(&model_path)
                .context("Failed to load SPLADE ONNX model")?
        } else {
            tracing::info!("Loading SPLADE with CPU");
            Session::builder()
                .context("Failed to create session builder")?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .context("Failed to set optimization level")?
                .commit_from_file(&model_path)
                .context("Failed to load SPLADE ONNX model")?
        };

        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow::anyhow!("Failed to load SPLADE tokenizer: {}", e))?;

        Ok(Self {
            session: Mutex::new(session),
            tokenizer: Arc::new(tokenizer),
        })
    }

    /// Encode a single text into a sparse vector
    pub fn encode(&self, text: &str) -> Result<Vec<(u32, f32)>> {
        let batch = self.encode_batch(&[text])?;
        Ok(batch.into_iter().next().unwrap())
    }

    /// Encode a batch of texts into sparse vectors
    pub fn encode_batch(&self, texts: &[&str]) -> Result<Vec<Vec<(u32, f32)>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        let encodings = self
            .tokenizer
            .encode_batch(texts.to_vec(), true)
            .map_err(|e| anyhow::anyhow!("SPLADE tokenization failed: {}", e))?;

        let max_len = encodings
            .iter()
            .map(|e| e.get_ids().len().min(MAX_SEQ_LEN))
            .max()
            .unwrap_or(0);

        let batch_size = texts.len();

        let mut input_ids: Vec<i64> = Vec::with_capacity(batch_size * max_len);
        let mut attention_mask: Vec<i64> = Vec::with_capacity(batch_size * max_len);
        let mut token_type_ids: Vec<i64> = Vec::with_capacity(batch_size * max_len);

        for encoding in &encodings {
            let ids = encoding.get_ids();
            let mask = encoding.get_attention_mask();
            let type_ids = encoding.get_type_ids();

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

        // Keep a copy for post-processing (tensor creation consumes the data)
        let attention_mask_vals = attention_mask.clone();

        let input_ids_tensor =
            Tensor::from_array(([batch_size, max_len], input_ids.into_boxed_slice()))
                .context("Failed to create input_ids tensor")?;
        let attention_mask_tensor =
            Tensor::from_array(([batch_size, max_len], attention_mask.into_boxed_slice()))
                .context("Failed to create attention_mask tensor")?;
        let token_type_ids_tensor =
            Tensor::from_array(([batch_size, max_len], token_type_ids.into_boxed_slice()))
                .context("Failed to create token_type_ids tensor")?;

        let mut session = self
            .session
            .lock()
            .map_err(|_| anyhow::anyhow!("Failed to lock SPLADE session"))?;

        let outputs = session
            .run(ort::inputs![
                "input_ids" => input_ids_tensor,
                "attention_mask" => attention_mask_tensor,
                "token_type_ids" => token_type_ids_tensor,
            ])
            .context("SPLADE inference failed")?;

        // Output: [batch, seq_len, vocab_size] — try common output names
        let output_tensor = outputs
            .get("logits")
            .or_else(|| outputs.get("output"))
            .context("No SPLADE output tensor found (expected 'logits' or 'output')")?;

        let (shape, data) = output_tensor
            .try_extract_tensor::<f32>()
            .context("Failed to extract SPLADE output tensor")?;

        let seq_len = shape[1] as usize;
        let vocab_size = shape[2] as usize;
        debug_assert!(
            vocab_size == VOCAB_SIZE,
            "Expected vocab size {}, got {}",
            VOCAB_SIZE,
            vocab_size
        );

        // Post-process: max_over_sequence(log(1 + ReLU(logits)) * attention_mask)
        let mut results = Vec::with_capacity(batch_size);

        for batch_idx in 0..batch_size {
            let batch_offset = batch_idx * seq_len * vocab_size;
            let mask_offset = batch_idx * max_len;

            let mut max_values = vec![0.0f32; vocab_size];

            for token_idx in 0..seq_len.min(max_len) {
                let mask_val = attention_mask_vals[mask_offset + token_idx] as f32;
                if mask_val == 0.0 {
                    continue;
                }

                let token_offset = batch_offset + token_idx * vocab_size;
                for v in 0..vocab_size {
                    let logit = data[token_offset + v];
                    // log(1 + ReLU(x)) * mask
                    let activated = (1.0 + logit.max(0.0)).ln() * mask_val;
                    if activated > max_values[v] {
                        max_values[v] = activated;
                    }
                }
            }

            // Filter non-zero entries → sparse vector
            let sparse: Vec<(u32, f32)> = max_values
                .iter()
                .enumerate()
                .filter(|(_, &v)| v > 0.0)
                .map(|(i, &v)| (i as u32, v))
                .collect();

            results.push(sparse);
        }

        Ok(results)
    }

    /// Download SPLADE model files from HuggingFace if not already present
    pub fn download_if_needed(models_dir: &Path) -> Result<bool> {
        let splade_dir = models_dir.join("splade-pp-en-v1");
        let model_path = splade_dir.join("model.onnx");
        let tokenizer_path = splade_dir.join("tokenizer.json");

        if model_path.exists() && tokenizer_path.exists() {
            return Ok(false); // already present
        }

        std::fs::create_dir_all(&splade_dir)?;

        let base_url = "https://huggingface.co/Qdrant/Splade_PP_en_v1/resolve/main";

        if !tokenizer_path.exists() {
            eprintln!("  Downloading tokenizer.json...");
            download_file(
                &format!("{}/tokenizer.json", base_url),
                &tokenizer_path,
            )?;
        }

        if !model_path.exists() {
            eprintln!("  Downloading model.onnx (~532MB)...");
            download_file(&format!("{}/model.onnx", base_url), &model_path)?;
        }

        Ok(true) // downloaded
    }
}

fn download_file(url: &str, dest: &Path) -> Result<()> {
    use std::io::Read;

    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(600))
        .build()?;

    let mut response = client.get(url).send()?.error_for_status()?;
    let total_size = response.content_length();
    let mut dest_file = std::fs::File::create(dest)?;
    let mut downloaded: u64 = 0;
    let mut buf = [0u8; 65536];

    loop {
        let n = response.read(&mut buf)?;
        if n == 0 {
            break;
        }
        std::io::Write::write_all(&mut dest_file, &buf[..n])?;
        downloaded += n as u64;

        if let Some(total) = total_size {
            // Print progress every ~10MB
            if downloaded % (10 * 1024 * 1024) < 65536 {
                eprint!(
                    "\r    {:.0}MB / {:.0}MB",
                    downloaded as f64 / 1_048_576.0,
                    total as f64 / 1_048_576.0
                );
            }
        }
    }

    if total_size.is_some() {
        eprintln!(" done");
    }

    Ok(())
}
