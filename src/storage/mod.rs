//! Storage layer for Silver Finger using DuckDB

pub mod clustering;
mod duckdb_adapter;
mod migrations;
mod schema;
pub mod topic_model;

pub use duckdb_adapter::Storage;
pub use schema::*;
