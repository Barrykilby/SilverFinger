//! Silver Finger daemon for centralized storage access
//!
//! Solves the problem of multiple client sessions contending for DuckDB's
//! exclusive write lock by centralizing all storage access through a single
//! long-running daemon process.
//!
//! # Architecture
//!
//! ```text
//! ┌─────────────┐  ┌─────────────┐  ┌─────────────┐
//! │  Session 1  │  │  Session 2  │  │  Session 8  │
//! │  (client)   │  │  (client)   │  │  (client)   │
//! └──────┬──────┘  └──────┬──────┘  └──────┬──────┘
//!        │                │                │
//!        │    Unix Socket (JSON-RPC 2.0)   │
//!        └────────────────┼────────────────┘
//!                         ▼
//!               ┌─────────────────────┐
//!               │ Silver Finger Daemon│
//!               │  ┌───────────────┐  │
//!               │  │EmbeddingModel │  │ (loaded once)
//!               │  └───────────────┘  │
//!               │  ┌───────────────┐  │
//!               │  │   Storage     │  │ (single owner)
//!               │  │   (DuckDB)    │  │
//!               │  └───────────────┘  │
//!               └─────────────────────┘
//! ```
//!
//! # Usage
//!
//! Start the daemon:
//! ```bash
//! silver-finger daemon
//! ```
//!
//! The daemon listens on a Unix socket at `~/.local/share/silver-finger/silver-finger.sock`.
//! Client commands automatically connect to the daemon if running, falling back
//! to direct storage access if not.

pub mod handler;
pub mod protocol;
pub mod server;

pub use handler::{DaemonState, Handler};
pub use protocol::{methods, Request, Response};
pub use server::{default_socket_path, is_daemon_running, cleanup_stale_socket, Server, ServerConfig};

use anyhow::Result;
use crate::config::Config;

/// Run the daemon server
pub async fn run_daemon(config: Config) -> Result<()> {
    let state = DaemonState::new(config)?;
    let server_config = ServerConfig::default();
    cleanup_stale_socket(&server_config.socket_path)?;
    let server = Server::new(state, server_config);
    tracing::info!("Starting Silver Finger daemon");
    server.run().await
}
