//! Embedding generation using ONNX Runtime

pub mod cache;
mod onnx;
pub mod splade;

pub use cache::EmbeddingCache;
pub use onnx::EmbeddingModel;
pub use splade::SpladeModel;
