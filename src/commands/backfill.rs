//! Backfill command - re-process items for metadata updates

use anyhow::Result;

use crate::client::DaemonClient;
use crate::daemon::default_socket_path;

pub async fn run(execute: bool) -> Result<()> {
    let socket_path = default_socket_path();
    let client = DaemonClient::connect(&socket_path).await?;

    if !execute {
        println!("# Backfill Dry Run\n");
        println!("Scanning all items for metadata updates...\n");
    } else {
        println!("# Backfill (executing)\n");
        println!("Re-processing metadata for all items...\n");
    }

    let result = client.backfill(execute).await?;

    println!("## Summary\n");
    println!("- Total items scanned: {}", result.total_items);
    println!("- Changes: {}", result.changes);
    println!("- {}", result.message);

    if !execute {
        println!("\nRun with `--execute` to apply changes.");
    } else {
        println!("\nBackfill complete.");
    }

    Ok(())
}
