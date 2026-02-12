//! Daemon command - run Johnny as a background service

use anyhow::Result;
use crate::config::Config;
use crate::daemon;

pub async fn run() -> Result<()> {
    let config = Config::load()?;

    // Ensure directories exist
    config.ensure_dirs()?;

    // Run the daemon
    daemon::run_daemon(config).await
}
