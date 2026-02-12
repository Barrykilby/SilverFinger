//! Unix socket server for daemon communication

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::{Context, Result};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::RwLock;

use super::handler::{DaemonState, Handler};
use super::protocol::{methods, Request, Response};

/// Daemon server configuration
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Path to Unix socket
    pub socket_path: PathBuf,
    /// Whether to delete existing socket on start
    pub cleanup_socket: bool,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            socket_path: default_socket_path(),
            cleanup_socket: true,
        }
    }
}

/// Get default socket path
pub fn default_socket_path() -> PathBuf {
    let data_dir = crate::config::get_data_dir();
    data_dir.join("silver-finger.sock")
}

/// Daemon server
pub struct Server {
    config: ServerConfig,
    state: Arc<RwLock<DaemonState>>,
    shutdown: Arc<AtomicBool>,
}

impl Server {
    /// Create a new server with the given state
    pub fn new(state: DaemonState, config: ServerConfig) -> Self {
        Self {
            config,
            state: Arc::new(RwLock::new(state)),
            shutdown: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Run the server until shutdown
    pub async fn run(&self) -> Result<()> {
        // Ensure parent directory exists
        if let Some(parent) = self.config.socket_path.parent() {
            std::fs::create_dir_all(parent).context("Failed to create socket directory")?;
        }

        // Remove existing socket if requested
        if self.config.cleanup_socket && self.config.socket_path.exists() {
            std::fs::remove_file(&self.config.socket_path)
                .context("Failed to remove existing socket")?;
        }

        // Bind to socket
        let listener = UnixListener::bind(&self.config.socket_path)
            .context("Failed to bind to socket")?;

        tracing::info!("Daemon listening on {:?}", self.config.socket_path);

        // Accept connections
        loop {
            tokio::select! {
                result = listener.accept() => {
                    match result {
                        Ok((stream, _addr)) => {
                            let handler = Handler::new(Arc::clone(&self.state));
                            let shutdown = Arc::clone(&self.shutdown);

                            tokio::spawn(async move {
                                if let Err(e) = handle_connection(stream, handler, shutdown).await {
                                    tracing::error!("Connection error: {}", e);
                                }
                            });
                        }
                        Err(e) => {
                            tracing::error!("Accept error: {}", e);
                        }
                    }
                }
                _ = tokio::signal::ctrl_c() => {
                    tracing::info!("Received Ctrl+C, shutting down");
                    break;
                }
            }

            // Check shutdown flag
            if self.shutdown.load(Ordering::SeqCst) {
                tracing::info!("Shutdown flag set, exiting");
                break;
            }
        }

        // Cleanup socket
        if self.config.socket_path.exists() {
            let _ = std::fs::remove_file(&self.config.socket_path);
        }

        Ok(())
    }

    /// Get the socket path
    pub fn socket_path(&self) -> &Path {
        &self.config.socket_path
    }

    /// Request shutdown
    pub fn shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
    }
}

/// Handle a single client connection
async fn handle_connection(
    stream: UnixStream,
    handler: Handler,
    shutdown: Arc<AtomicBool>,
) -> Result<()> {
    let (reader, mut writer) = stream.into_split();
    let mut reader = BufReader::new(reader);
    let mut line = String::new();

    loop {
        line.clear();

        // Read a line (JSON-RPC request)
        match reader.read_line(&mut line).await {
            Ok(0) => {
                // EOF - client disconnected
                break;
            }
            Ok(_) => {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }

                // Parse request
                let request: Request = match serde_json::from_str(line) {
                    Ok(r) => r,
                    Err(e) => {
                        let response = Response::error(
                            None,
                            super::protocol::error_codes::PARSE_ERROR,
                            format!("Parse error: {}", e),
                        );
                        let response_json = serde_json::to_string(&response)?;
                        writer.write_all(response_json.as_bytes()).await?;
                        writer.write_all(b"\n").await?;
                        writer.flush().await?;
                        continue;
                    }
                };

                // Check for shutdown request
                let is_shutdown = request.method == methods::SHUTDOWN;

                // Handle request
                let response = handler.handle(request).await;

                // Send response
                let response_json = serde_json::to_string(&response)?;
                writer.write_all(response_json.as_bytes()).await?;
                writer.write_all(b"\n").await?;
                writer.flush().await?;

                // Trigger shutdown if requested
                if is_shutdown {
                    shutdown.store(true, Ordering::SeqCst);
                    break;
                }
            }
            Err(e) => {
                tracing::error!("Read error: {}", e);
                break;
            }
        }
    }

    Ok(())
}

/// Check if daemon is running by trying to connect
pub async fn is_daemon_running(socket_path: &Path) -> bool {
    if !socket_path.exists() {
        return false;
    }

    match UnixStream::connect(socket_path).await {
        Ok(stream) => {
            // Try to send a ping
            let (reader, mut writer) = stream.into_split();
            let mut reader = BufReader::new(reader);

            let request = Request::new(methods::PING, serde_json::json!({}));
            let request_json = match serde_json::to_string(&request) {
                Ok(j) => j,
                Err(_) => return false,
            };

            if writer.write_all(request_json.as_bytes()).await.is_err() {
                return false;
            }
            if writer.write_all(b"\n").await.is_err() {
                return false;
            }
            if writer.flush().await.is_err() {
                return false;
            }

            // Read response with timeout
            let mut line = String::new();
            match tokio::time::timeout(
                std::time::Duration::from_secs(2),
                reader.read_line(&mut line),
            )
            .await
            {
                Ok(Ok(_)) => {
                    // Try to parse response
                    if let Ok(response) = serde_json::from_str::<Response>(&line) {
                        response.is_success()
                    } else {
                        false
                    }
                }
                _ => false,
            }
        }
        Err(_) => false,
    }
}

/// Remove stale socket file if daemon is not actually running
pub fn cleanup_stale_socket(socket_path: &Path) -> Result<bool> {
    if !socket_path.exists() {
        return Ok(false);
    }

    // Try to connect synchronously (quick check)
    match std::os::unix::net::UnixStream::connect(socket_path) {
        Ok(_) => {
            // Daemon is running
            Ok(false)
        }
        Err(_) => {
            // Socket exists but can't connect - stale socket
            std::fs::remove_file(socket_path)?;
            tracing::info!("Removed stale socket at {:?}", socket_path);
            Ok(true)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_socket_path() {
        let path = default_socket_path();
        assert!(path.to_string_lossy().contains("silver-finger.sock"));
    }

    #[test]
    fn test_server_config_default() {
        let config = ServerConfig::default();
        assert!(config.cleanup_socket);
    }
}
