//! Rebuild memory links between similar cards
//!
//! Opens the DB directly — requires the daemon to be stopped first.

use anyhow::{Context, Result};

use crate::config::Config;
use crate::storage::Storage;

pub async fn run(threshold: f32, max_neighbors: usize) -> Result<()> {
    let config = Config::load()?;

    println!("Opening database directly (daemon must be stopped)...");
    let storage = Storage::open(&config.db_path)
        .context("Failed to open database. Is the daemon still running?")?;

    let card_count: i64 = {
        let conn = storage.connection();
        conn.query_row("SELECT COUNT(*) FROM memory_cards WHERE embedding IS NOT NULL", [], |row| row.get(0))
            .unwrap_or(0)
    };

    println!("Cards with embeddings: {}", card_count);
    println!("Threshold: {:.2}, max neighbors: {}", threshold, max_neighbors);
    println!("Rebuilding links...");

    let link_count = storage.rebuild_all_links(threshold, max_neighbors)?;

    println!();
    println!("Done! Created {} links", link_count);
    println!("  Avg links per card: {:.1}", link_count as f64 / card_count as f64);

    Ok(())
}
