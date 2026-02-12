//! Embedding generation using ONNX Runtime

pub mod cache;
mod onnx;

pub use cache::EmbeddingCache;
pub use onnx::EmbeddingModel;
