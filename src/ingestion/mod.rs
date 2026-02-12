//! Ingestion and processing of observations into memory cards

pub mod cards;
pub mod extract;
mod segment;

pub use cards::*;
pub use extract::*;
pub use segment::*;
