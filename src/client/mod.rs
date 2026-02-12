//! Client for connecting to the Silver Finger daemon
//!
//! Provides a `DaemonClient` that can be used instead of direct `Storage` access.
//! The client automatically handles connection, request/response serialization,
//! and provides the same API as `Storage`.

mod rpc;

pub use rpc::DaemonClient;

use std::path::Path;

use anyhow::{Context, Result};

use crate::config::Config;
use crate::daemon::{default_socket_path, is_daemon_running};
use crate::storage::Storage;

/// Storage backend that can use either daemon or direct access
pub enum StorageBackend {
    /// Connected to daemon via Unix socket
    Daemon(DaemonClient),
    /// Direct file-based storage (fallback)
    Direct(Storage),
}

impl StorageBackend {
    /// Connect to daemon if available, otherwise fall back to direct storage
    pub async fn connect_or_fallback(config: &Config) -> Result<Self> {
        let socket_path = default_socket_path();

        // Try to connect to daemon
        if is_daemon_running(&socket_path).await {
            match DaemonClient::connect(&socket_path).await {
                Ok(client) => {
                    tracing::debug!("Connected to daemon at {:?}", socket_path);
                    return Ok(StorageBackend::Daemon(client));
                }
                Err(e) => {
                    tracing::warn!("Failed to connect to daemon: {}", e);
                }
            }
        }

        // Fall back to direct storage
        tracing::debug!("Using direct storage access");
        let storage = Storage::open(&config.db_path).context("Failed to open storage")?;
        Ok(StorageBackend::Direct(storage))
    }

    /// Connect to daemon only (no fallback)
    pub async fn connect_daemon_only() -> Result<Self> {
        let socket_path = default_socket_path();
        let client = DaemonClient::connect(&socket_path).await?;
        Ok(StorageBackend::Daemon(client))
    }

    /// Use direct storage only (no daemon)
    pub fn direct_only(config: &Config) -> Result<Self> {
        let storage = Storage::open(&config.db_path)?;
        Ok(StorageBackend::Direct(storage))
    }

    /// Check if connected to daemon
    pub fn is_daemon(&self) -> bool {
        matches!(self, StorageBackend::Daemon(_))
    }
}

/// Try to start the daemon in the background
pub fn try_start_daemon() -> Result<()> {
    use std::process::Command;

    // Get path to current executable
    let exe_path = std::env::current_exe().context("Failed to get executable path")?;

    // Spawn daemon process
    Command::new(&exe_path)
        .arg("daemon")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .context("Failed to spawn daemon process")?;

    tracing::info!("Started daemon in background");
    Ok(())
}

/// Check if daemon is running and optionally start it
pub async fn ensure_daemon_running(auto_start: bool) -> Result<bool> {
    let socket_path = default_socket_path();

    if is_daemon_running(&socket_path).await {
        return Ok(true);
    }

    if auto_start {
        try_start_daemon()?;

        // Wait briefly for daemon to start
        for _ in 0..10 {
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            if is_daemon_running(&socket_path).await {
                return Ok(true);
            }
        }

        tracing::warn!("Daemon did not start in time");
    }

    Ok(false)
}
