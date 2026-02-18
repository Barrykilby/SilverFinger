use anyhow::Result;
use clap::{Parser, Subcommand};
use tracing_subscriber::{fmt, EnvFilter};

mod classification;
mod client;
mod commands;
mod config;
mod daemon;
mod embeddings;
mod http;
mod ingestion;
mod recommendations;
mod retrieval;
mod shared;
mod storage;

#[derive(Parser)]
#[command(name = "silver-finger")]
#[command(about = "Local embedding and recommendation engine")]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Commands,

    #[arg(short, long, global = true)]
    verbose: bool,
}

#[derive(Subcommand)]
enum Commands {
    /// Initialize database and download models
    Init,

    /// Run HTTP API server
    Serve {
        /// Host to bind to
        #[arg(long, default_value = "0.0.0.0")]
        host: Option<String>,

        /// Port to listen on
        #[arg(short, long, default_value = "8080")]
        port: Option<u16>,
    },

    /// Run as daemon (Unix socket for concurrent access)
    Daemon,

    /// Interactive search
    Query {
        query: String,

        #[arg(short, long, default_value = "10")]
        limit: usize,

        #[arg(short, long)]
        collection: Option<String>,
    },

    /// Show statistics
    Stats,

    /// Run clustering on a collection
    Cluster {
        #[arg(long)]
        rebuild: bool,
    },

    /// Re-embed all items with a different model
    ReEmbed {
        #[arg(short, long)]
        model: Option<String>,
    },

    /// Rebuild item links
    RebuildLinks {
        #[arg(long, default_value = "0.50")]
        threshold: f32,

        #[arg(long, default_value = "10")]
        max_neighbors: usize,
    },

    /// Rebuild HNSW and FTS indexes
    RebuildIndex,

    /// Prune stale items
    Prune {
        #[arg(long)]
        execute: bool,

        #[arg(long)]
        min_age_days: Option<i64>,
    },

    /// Run retrieval benchmark
    Benchmark {
        #[arg(short, long)]
        verbose: bool,
    },

    /// Run MemoryAgentBench evaluation
    Mab {
        #[arg(short, long)]
        verbose: bool,

        #[arg(long)]
        category: Option<String>,

        #[arg(long)]
        sweep: bool,

        /// Path to HuggingFace dataset JSON (e.g. data/mab/conflict_resolution.json)
        #[arg(long)]
        dataset: Option<String>,

        /// Limit questions per scenario (for testing with --dataset)
        #[arg(long)]
        limit: Option<usize>,

        /// Use Ollama for answer generation (default model: qwen3:8b)
        #[arg(long)]
        ollama: bool,

        /// Ollama model name
        #[arg(long, default_value = "qwen3:8b")]
        ollama_model: String,

        /// Retrieval-only evaluation (no LLM, check if answer appears in context)
        #[arg(long)]
        no_llm: bool,

        /// Entity hops for spreading activation (default: 3)
        #[arg(long)]
        hops: Option<usize>,

        /// Entity boost weight (default: 2.0)
        #[arg(long)]
        boost: Option<f32>,
    },

    /// Sweep retrieval hyperparameters
    Tune {
        #[arg(short, long)]
        param: Option<String>,

        #[arg(short, long)]
        verbose: bool,
    },

    /// Re-infer item metadata
    Backfill {
        #[arg(long)]
        execute: bool,
    },

    /// Run load test at scale (100K+ items)
    LoadTest {
        /// Total items to insert
        #[arg(short = 'c', long, default_value = "100000")]
        count: usize,

        /// Queries per checkpoint
        #[arg(short, long, default_value = "200")]
        queries: usize,

        /// Show individual query results
        #[arg(short, long)]
        verbose: bool,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    let filter = if cli.verbose {
        EnvFilter::new("silver_finger=debug")
    } else {
        EnvFilter::new("silver_finger=warn")
    };

    fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .init();

    match cli.command {
        Commands::Init => commands::init::run().await,
        Commands::Serve { host, port } => commands::serve_http::run(host, port).await,
        Commands::Daemon => commands::daemon::run().await,
        Commands::Query { query, limit, collection } => {
            commands::query::run(&query, limit, collection).await
        }
        Commands::Stats => commands::stats::run().await,
        Commands::Cluster { rebuild } => commands::cluster::run(rebuild).await,
        Commands::ReEmbed { model } => commands::reembed::run(model).await,
        Commands::RebuildLinks { threshold, max_neighbors } => {
            commands::rebuild_links::run(threshold, max_neighbors).await
        }
        Commands::RebuildIndex => {
            let config = config::Config::load()?;
            config.ensure_dirs()?;
            let storage = storage::Storage::open_with_config(&config.db_path, &config.performance)?;
            println!("Rebuilding indexes...");
            storage.rebuild_indexes()?;
            println!("Done.");
            Ok(())
        }
        Commands::Prune { execute, min_age_days } => {
            commands::prune::run(execute, None, None, min_age_days).await
        }
        Commands::Benchmark { verbose } => commands::benchmark::run(verbose).await,
        Commands::Mab { verbose, category, sweep, dataset, limit, ollama, ollama_model, no_llm, hops, boost } => {
            let backend = if no_llm {
                commands::mab::AnswerBackend::RetrievalOnly
            } else {
                // Ollama is the default; --ollama flag is accepted but not required
                let _ = ollama; // acknowledge the flag
                let client = reqwest::blocking::Client::builder()
                    .timeout(std::time::Duration::from_secs(120))
                    .build()
                    .expect("Failed to create HTTP client");
                commands::mab::AnswerBackend::Ollama { client, model: ollama_model }
            };

            let tuning_override = if hops.is_some() || boost.is_some() {
                let mut t = commands::mab::MabTuning::default();
                if let Some(h) = hops { t.entity_hops = h; }
                if let Some(b) = boost { t.entity_boost = b; }
                Some(t)
            } else {
                None
            };

            if let Some(path) = dataset {
                commands::mab::run_dataset(&path, verbose, limit, &backend, tuning_override.as_ref()).await
            } else if sweep {
                commands::mab::run_sweep(&backend).await
            } else {
                commands::mab::run(verbose, category, &backend).await
            }
        }
        Commands::Tune { param, verbose } => commands::tune::run(param, verbose).await,
        Commands::Backfill { execute } => commands::backfill::run(execute).await,
        Commands::LoadTest { count, queries, verbose } => {
            commands::loadtest::run(count, queries, verbose).await
        }
    }
}
