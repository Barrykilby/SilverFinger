//! Configuration management for Silver Finger

use anyhow::{Context, Result};
use directories::ProjectDirs;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub db_path: PathBuf,
    pub models_dir: PathBuf,
    pub embedding_model: String,
    pub retrieval: RetrievalConfig,
    #[serde(default)]
    pub daemon: DaemonConfig,
    #[serde(default)]
    pub http: HttpConfig,
    #[serde(default)]
    pub performance: PerformanceConfig,
    #[serde(default)]
    pub ner: NERConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HttpConfig {
    #[serde(default = "default_host")]
    pub host: String,
    #[serde(default = "default_port")]
    pub port: u16,
}

impl Default for HttpConfig {
    fn default() -> Self {
        Self {
            host: default_host(),
            port: default_port(),
        }
    }
}

fn default_host() -> String {
    "0.0.0.0".to_string()
}

fn default_port() -> u16 {
    8080
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonConfig {
    #[serde(default = "default_socket_name")]
    pub socket_path: String,
    #[serde(default = "default_auto_start")]
    pub auto_start: bool,
    #[serde(default = "default_connect_timeout")]
    pub connect_timeout_ms: u64,
    #[serde(default = "default_request_timeout")]
    pub request_timeout_ms: u64,
}

impl Default for DaemonConfig {
    fn default() -> Self {
        Self {
            socket_path: default_socket_name(),
            auto_start: default_auto_start(),
            connect_timeout_ms: default_connect_timeout(),
            request_timeout_ms: default_request_timeout(),
        }
    }
}

fn default_socket_name() -> String {
    "silver-finger.sock".to_string()
}

fn default_auto_start() -> bool {
    true
}

fn default_connect_timeout() -> u64 {
    1000
}

fn default_request_timeout() -> u64 {
    5000
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerformanceConfig {
    /// Fraction of available RAM to allocate to DuckDB (0.0-1.0)
    #[serde(default = "default_duckdb_memory_fraction")]
    pub duckdb_memory_fraction: f32,
    /// Number of DuckDB worker threads (0 = auto-detect CPU count)
    #[serde(default)]
    pub duckdb_threads: usize,
}

impl Default for PerformanceConfig {
    fn default() -> Self {
        Self {
            duckdb_memory_fraction: default_duckdb_memory_fraction(),
            duckdb_threads: 0, // auto-detect
        }
    }
}

fn default_duckdb_memory_fraction() -> f32 {
    0.6
}

impl PerformanceConfig {
    /// Calculate the DuckDB memory limit string based on available system RAM.
    /// Reads /proc/meminfo on Linux; falls back to 8GB on other platforms.
    pub fn memory_limit_string(&self) -> String {
        let available_mb = detect_available_memory_mb();
        let limit_mb = (available_mb as f32 * self.duckdb_memory_fraction) as u64;
        // Clamp: at least 512MB, at most 256GB
        let limit_mb = limit_mb.clamp(512, 256 * 1024);
        if limit_mb >= 1024 {
            format!("{}GB", limit_mb / 1024)
        } else {
            format!("{}MB", limit_mb)
        }
    }

    /// Get the thread count: auto-detect if 0, otherwise use configured value.
    pub fn thread_count(&self) -> usize {
        if self.duckdb_threads == 0 {
            // Use all available CPUs but cap at 32 to avoid DuckDB overhead
            std::thread::available_parallelism()
                .map(|n| n.get().min(32))
                .unwrap_or(4)
        } else {
            self.duckdb_threads
        }
    }
}

/// Detect available system memory in MB by reading /proc/meminfo (Linux).
/// Falls back to a conservative 16GB estimate on non-Linux platforms.
fn detect_available_memory_mb() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(content) = std::fs::read_to_string("/proc/meminfo") {
            for line in content.lines() {
                if line.starts_with("MemAvailable:") || line.starts_with("MemTotal:") {
                    // Format: "MemAvailable:   12345678 kB"
                    let parts: Vec<&str> = line.split_whitespace().collect();
                    if parts.len() >= 2 {
                        if let Ok(kb) = parts[1].parse::<u64>() {
                            return kb / 1024;
                        }
                    }
                }
            }
        }
    }

    // Fallback for non-Linux or if /proc/meminfo is unavailable
    16 * 1024 // 16GB conservative default
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NERConfig {
    /// Whether NER extraction is enabled on item insert
    #[serde(default)]
    pub enabled: bool,
    /// Minimum confidence score for extracted entities (0.0-1.0)
    #[serde(default = "default_ner_confidence")]
    pub confidence_threshold: f32,
    /// Entity labels per collection. Key = collection name, value = label list.
    /// If a collection is not listed, default labels are used.
    #[serde(default)]
    pub labels_per_collection: std::collections::HashMap<String, Vec<String>>,
}

impl Default for NERConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            confidence_threshold: default_ner_confidence(),
            labels_per_collection: std::collections::HashMap::new(),
        }
    }
}

fn default_ner_confidence() -> f32 {
    0.5
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalConfig {
    pub vector_weight: f32,
    pub keyword_weight: f32,
    pub default_limit: usize,
    pub candidate_pool: usize,
}

impl Default for Config {
    fn default() -> Self {
        let data_dir = get_data_dir();
        Self {
            db_path: data_dir.join("silver-finger.db"),
            models_dir: get_models_dir(),
            embedding_model: "bge-small-en-v1.5".to_string(),
            retrieval: RetrievalConfig {
                vector_weight: 0.6,
                keyword_weight: 0.4,
                default_limit: 10,
                candidate_pool: 60,
            },
            daemon: DaemonConfig::default(),
            http: HttpConfig::default(),
            performance: PerformanceConfig::default(),
            ner: NERConfig::default(),
        }
    }
}

impl Config {
    pub fn load() -> Result<Self> {
        let config_path = get_config_path();
        if config_path.exists() {
            let content = std::fs::read_to_string(&config_path)
                .context("Failed to read config file")?;
            let config: Config = toml::from_str(&content)
                .context("Failed to parse config file")?;
            Ok(config)
        } else {
            Ok(Config::default())
        }
    }

    pub fn save(&self) -> Result<()> {
        let config_path = get_config_path();
        if let Some(parent) = config_path.parent() {
            std::fs::create_dir_all(parent)
                .context("Failed to create config directory")?;
        }
        let content = toml::to_string_pretty(self)
            .context("Failed to serialize config")?;
        std::fs::write(&config_path, content)
            .context("Failed to write config file")?;
        Ok(())
    }

    pub fn ensure_dirs(&self) -> Result<()> {
        if let Some(parent) = self.db_path.parent() {
            std::fs::create_dir_all(parent)
                .context("Failed to create database directory")?;
        }
        std::fs::create_dir_all(&self.models_dir)
            .context("Failed to create models directory")?;
        Ok(())
    }
}

pub fn get_data_dir() -> PathBuf {
    if let Some(proj_dirs) = ProjectDirs::from("", "", "silver-finger") {
        proj_dirs.data_dir().to_path_buf()
    } else {
        dirs_home().join(".silver-finger")
    }
}

pub fn get_config_path() -> PathBuf {
    get_data_dir().join("config.toml")
}

pub fn get_models_dir() -> PathBuf {
    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            let models_dir = exe_dir.join("models");
            if models_dir.exists() {
                return models_dir;
            }
        }
    }
    get_data_dir().join("models")
}

fn dirs_home() -> PathBuf {
    dirs::home_dir().unwrap_or_else(|| PathBuf::from("."))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let config = Config::default();
        assert_eq!(config.retrieval.vector_weight, 0.6);
        assert_eq!(config.retrieval.keyword_weight, 0.4);
        assert_eq!(config.http.port, 8080);
        assert_eq!(config.embedding_model, "bge-small-en-v1.5");
    }
}
