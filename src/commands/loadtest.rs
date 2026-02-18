//! Load test for Silver Finger at scale
//!
//! Generates synthetic content, embeds via the real model, inserts at checkpoints,
//! and benchmarks HNSW vs brute-force vector search and SPLADE vs BM25 vs LIKE keyword search.

use anyhow::{Context, Result};
use duckdb::params;
use std::time::{Duration, Instant};

use crate::config::Config;
use crate::embeddings::EmbeddingModel;
use crate::embeddings::SpladeModel;
use crate::storage::{Item, Storage};

// ==================== Content Generation ====================

const PROJECTS: &[&str] = &[
    "Atlas", "Phoenix", "Sentinel", "Nexus", "Horizon",
    "Odyssey", "Vanguard", "Catalyst", "Aurora", "Eclipse",
    "Polaris", "Mercury", "Titan", "Orion", "Summit",
    "Apex", "Nova", "Zenith", "Quantum", "Forge",
];

const TECH: &[&str] = &[
    "React", "Kubernetes", "PostgreSQL", "Redis", "gRPC",
    "GraphQL", "Docker", "Terraform", "TypeScript", "Python",
    "Rust", "Go", "Kafka", "Elasticsearch", "MongoDB",
    "NGINX", "Prometheus", "Grafana", "ArgoCD", "Vault",
];

const CITIES: &[&str] = &[
    "London", "Manchester", "Berlin", "Tokyo", "New York",
    "San Francisco", "Toronto", "Sydney", "Singapore", "Amsterdam",
    "Paris", "Dublin", "Stockholm", "Austin", "Seattle",
    "Chicago", "Boston", "Denver", "Portland", "Miami",
];

const CONCERNS: &[&str] = &[
    "scalability", "latency", "security", "cost",
    "reliability", "compliance", "maintainability", "observability",
];

const DETAILS: &[&str] = &[
    "connection pool exhaustion under high concurrency",
    "memory leak in background worker threads",
    "race condition during cache invalidation",
    "timeout cascades in retry logic",
    "schema migration deadlock on large tables",
    "certificate rotation failure in mTLS setup",
    "disk I/O bottleneck during batch processing",
    "DNS resolution delays in service mesh",
];

const CATEGORIES: &[&str] = &[
    "architecture", "deployment", "debugging", "feature",
    "meeting", "review", "refactoring", "performance",
    "security", "migration",
];

/// Generate diverse synthetic content for the item at a given index.
/// Uses prime-number divisors so combinations don't repeat within 100K+ items.
fn generate_content(i: usize) -> String {
    let project = PROJECTS[i % PROJECTS.len()];
    let tech_a = TECH[(i / 3) % TECH.len()];
    let tech_b = TECH[(i / 7 + 5) % TECH.len()];
    let city = CITIES[(i / 11) % CITIES.len()];
    let concern = CONCERNS[(i / 13) % CONCERNS.len()];
    let concern2 = CONCERNS[(i / 17 + 3) % CONCERNS.len()];
    let detail = DETAILS[(i / 19) % DETAILS.len()];
    let category = CATEGORIES[(i / 23) % CATEGORIES.len()];
    let metric = 10 + (i % 90);

    match i % 10 {
        0 => format!(
            "The {} team deployed {} to production in {}. Performance metrics show {}ms p95 latency with improved {} across the board.",
            project, tech_a, city, metric, concern
        ),
        1 => format!(
            "Architecture review: migrating {} from {} to {}. Key concerns include {} and {}. Timeline estimated at {} weeks.",
            project, tech_a, tech_b, concern, concern2, 2 + (i % 12)
        ),
        2 => format!(
            "Bug report: {} {} in {}. Root cause traced to the {} integration layer. Priority: {}.",
            tech_a, detail, project, tech_b,
            if i % 3 == 0 { "critical" } else { "high" }
        ),
        3 => format!(
            "Sprint retrospective for {}: Successfully shipped {} integration in {} region. {} datacenter fully operational.",
            project, tech_a, city, city
        ),
        4 => format!(
            "Design document for {} {}: Proposed using {} with {} for improved {}. Estimated {}% improvement in throughput.",
            project, category, tech_a, tech_b, concern, 15 + (i % 60)
        ),
        5 => format!(
            "Incident report: {} experienced degraded {} due to {}. Resolved by scaling {} cluster in {} from {} to {} nodes.",
            project, concern, detail, tech_a, city, 2 + (i % 4), 4 + (i % 8)
        ),
        6 => format!(
            "Code review feedback on {} {} implementation: Consider adding {} caching layer for better {}. {} pattern recommended.",
            project, tech_a, tech_b, concern, category
        ),
        7 => format!(
            "Meeting notes: {} team in {} discussed {} adoption timeline. Decision to proceed with phased {} rollout starting Q{}.",
            project, city, tech_a, category, 1 + (i % 4)
        ),
        8 => format!(
            "Feature request: Add {} support to {} for the {} region. Expected impact on {} and user experience. {} integration required.",
            tech_a, project, city, concern, tech_b
        ),
        _ => format!(
            "Performance analysis: {} {} benchmarks show {}x improvement over {}. {} deployment in {} scheduled for next sprint.",
            project, tech_a, 2 + (i % 8), tech_b, category, city
        ),
    }
}

// ==================== Query Definitions ====================

const VECTOR_QUERY_TEXTS: &[&str] = &[
    "kubernetes deployment pipeline automation",
    "database migration strategy rollback plan",
    "react frontend performance optimization bundle",
    "security vulnerability assessment penetration testing",
    "microservice architecture service mesh design",
    "machine learning model training inference",
    "cloud infrastructure auto-scaling policies",
    "api gateway rate limiting configuration",
    "continuous integration testing coverage",
    "monitoring alerting observability dashboards",
    "data pipeline streaming batch processing",
    "container orchestration pod management",
    "authentication authorization token management",
    "distributed system consensus replication",
    "cache invalidation eviction strategy",
    "load balancing health check algorithms",
    "event driven architecture message queue",
    "code review pull request best practices",
    "incident response playbook postmortem",
    "feature flag progressive rollout strategy",
];

const KEYWORD_QUERIES: &[&str] = &[
    "kubernetes deployment",
    "PostgreSQL migration",
    "React performance",
    "security vulnerability",
    "microservice architecture",
    "machine learning",
    "infrastructure scaling",
    "API gateway",
    "testing framework",
    "monitoring metrics",
    "data processing pipeline",
    "Docker container",
    "authentication token",
    "distributed consensus",
    "cache invalidation",
    "load balancer",
    "event architecture",
    "code review",
    "incident response",
    "feature rollout",
];

// ==================== Statistics ====================

struct LatencyStats {
    p50: Duration,
    p95: Duration,
    p99: Duration,
    max: Duration,
}

impl LatencyStats {
    fn zero() -> Self {
        Self {
            p50: Duration::ZERO,
            p95: Duration::ZERO,
            p99: Duration::ZERO,
            max: Duration::ZERO,
        }
    }
}

fn compute_percentiles(timings: &mut [Duration]) -> LatencyStats {
    if timings.is_empty() {
        return LatencyStats::zero();
    }
    timings.sort();
    let n = timings.len();
    LatencyStats {
        p50: timings[n / 2],
        p95: timings[((n as f64 * 0.95) as usize).min(n - 1)],
        p99: timings[((n as f64 * 0.99) as usize).min(n - 1)],
        max: timings[n - 1],
    }
}

fn format_duration(d: Duration) -> String {
    let us = d.as_micros();
    if us == 0 {
        "0us".to_string()
    } else if us < 100 {
        format!("{}us", us)
    } else if us < 100_000 {
        format!("{:.1}ms", us as f64 / 1000.0)
    } else if us < 10_000_000 {
        format!("{:.0}ms", us as f64 / 1000.0)
    } else {
        format!("{:.1}s", d.as_secs_f64())
    }
}

fn format_rate(count: usize, elapsed: Duration) -> String {
    let secs = elapsed.as_secs_f64();
    if secs == 0.0 {
        return "inf".to_string();
    }
    let rate = count as f64 / secs;
    if rate >= 1000.0 {
        format!("{:.0}/s", rate)
    } else {
        format!("{:.1}/s", rate)
    }
}

fn format_count(n: usize) -> String {
    if n >= 1_000_000 {
        format!("{}M", n / 1_000_000)
    } else if n >= 1_000 {
        format!("{}K", n / 1_000)
    } else {
        format!("{}", n)
    }
}

fn dir_size(path: &std::path::Path) -> u64 {
    std::fs::read_dir(path)
        .ok()
        .map(|entries| {
            entries
                .filter_map(|e| e.ok())
                .map(|e| e.metadata().ok().map(|m| m.len()).unwrap_or(0))
                .sum()
        })
        .unwrap_or(0)
}

fn format_bytes(bytes: u64) -> String {
    if bytes >= 1_073_741_824 {
        format!("{:.1}GB", bytes as f64 / 1_073_741_824.0)
    } else if bytes >= 1_048_576 {
        format!("{:.1}MB", bytes as f64 / 1_048_576.0)
    } else {
        format!("{:.1}KB", bytes as f64 / 1024.0)
    }
}

// ==================== Checkpoint Data ====================

struct EmbedCheckpoint {
    total_items: usize,
    batch_items: usize,
    elapsed: Duration,
}

struct SpladeEncodeCheckpoint {
    total_items: usize,
    batch_items: usize,
    encode_elapsed: Duration,
    insert_elapsed: Duration,
    avg_nnz: usize,
}

struct InsertCheckpoint {
    total_items: usize,
    batch_items: usize,
    elapsed: Duration,
}

struct VectorCheckpoint {
    total_items: usize,
    hnsw: LatencyStats,
    brute: LatencyStats,
}

struct KeywordCheckpoint {
    total_items: usize,
    splade: LatencyStats,
    bm25: LatencyStats,
    like: LatencyStats,
}

// ==================== Benchmark Functions ====================

fn benchmark_vector_queries(
    storage: &Storage,
    query_embeddings: &[Vec<f32>],
    num_queries: usize,
    limit: usize,
    verbose: bool,
) -> Result<(Vec<Duration>, Vec<Duration>)> {
    let embedding_dim = query_embeddings[0].len();
    let mut hnsw_timings = Vec::with_capacity(num_queries);
    let mut brute_timings = Vec::with_capacity(num_queries);

    for i in 0..num_queries {
        let qe = &query_embeddings[i % query_embeddings.len()];
        let embedding_json = serde_json::to_string(qe)?;

        // HNSW path (array_distance -- optimizer uses HNSW index)
        if storage.has_hnsw() {
            let start = Instant::now();
            let count = {
                let conn = storage.connection();
                let sql = format!(
                    "SELECT id FROM items
                     WHERE embedding IS NOT NULL
                     ORDER BY array_distance(embedding, ?::FLOAT[{}]) ASC
                     LIMIT ?",
                    embedding_dim
                );
                let mut stmt = conn.prepare(&sql)?;
                let mut rows = stmt.query(params![embedding_json, limit as i64])?;
                let mut c = 0;
                while rows.next()?.is_some() {
                    c += 1;
                }
                c
            };
            hnsw_timings.push(start.elapsed());
            if verbose && i == 0 {
                eprintln!("    HNSW query 0: {} results in {}", count, format_duration(start.elapsed()));
            }
        }

        // Brute-force path (array_cosine_similarity -- no index)
        {
            let start = Instant::now();
            let count = {
                let conn = storage.connection();
                let sql = format!(
                    "SELECT id FROM (
                        SELECT id, array_cosine_similarity(embedding, ?::FLOAT[{}]) as sim
                        FROM items WHERE embedding IS NOT NULL
                    ) sub ORDER BY sim DESC LIMIT ?",
                    embedding_dim
                );
                let mut stmt = conn.prepare(&sql)?;
                let mut rows = stmt.query(params![embedding_json, limit as i64])?;
                let mut c = 0;
                while rows.next()?.is_some() {
                    c += 1;
                }
                c
            };
            brute_timings.push(start.elapsed());
            if verbose && i == 0 {
                eprintln!(
                    "    Brute query 0: {} results in {}",
                    count,
                    format_duration(start.elapsed())
                );
            }
        }
    }

    Ok((hnsw_timings, brute_timings))
}

fn benchmark_keyword_queries(
    storage: &Storage,
    num_queries: usize,
    limit: usize,
    verbose: bool,
) -> Result<(Vec<Duration>, Vec<Duration>)> {
    let mut bm25_timings = Vec::with_capacity(num_queries);
    let mut like_timings = Vec::with_capacity(num_queries);

    for i in 0..num_queries {
        let query_text = KEYWORD_QUERIES[i % KEYWORD_QUERIES.len()];

        // BM25 path (FTS index)
        if storage.has_fts() {
            let start = Instant::now();
            let count = {
                let conn = storage.connection();
                let sql =
                    "SELECT id FROM items
                     WHERE fts_main_items.match_bm25(id, ?) IS NOT NULL
                     ORDER BY fts_main_items.match_bm25(id, ?) DESC
                     LIMIT ?";
                let mut stmt = conn.prepare(sql)?;
                let query_str = query_text.to_string();
                let limit_val = limit as i64;
                let mut rows = stmt.query(params![query_str, query_str, limit_val])?;
                let mut c = 0;
                while rows.next()?.is_some() {
                    c += 1;
                }
                c
            };
            bm25_timings.push(start.elapsed());
            if verbose && i == 0 {
                eprintln!(
                    "    BM25 query 0 [{}]: {} results in {}",
                    query_text,
                    count,
                    format_duration(start.elapsed())
                );
            }
        }

        // LIKE path (no index)
        {
            let start = Instant::now();
            let count = {
                let conn = storage.connection();
                let words: Vec<&str> = query_text
                    .split_whitespace()
                    .filter(|w| w.len() >= 2)
                    .collect();
                if words.is_empty() {
                    0
                } else {
                    let conditions: Vec<String> = words
                        .iter()
                        .map(|_| "LOWER(content) LIKE '%' || LOWER(?) || '%'".to_string())
                        .collect();
                    let sql = format!(
                        "SELECT id FROM items WHERE {} LIMIT ?",
                        conditions.join(" OR ")
                    );
                    let mut stmt = conn.prepare(&sql)?;
                    let mut params_vec: Vec<&dyn duckdb::ToSql> = Vec::new();
                    for w in &words {
                        params_vec.push(w as &dyn duckdb::ToSql);
                    }
                    let limit_val = limit as i64;
                    params_vec.push(&limit_val as &dyn duckdb::ToSql);
                    let mut rows = stmt.query(params_vec.as_slice())?;
                    let mut c = 0;
                    while rows.next()?.is_some() {
                        c += 1;
                    }
                    c
                }
            };
            like_timings.push(start.elapsed());
            if verbose && i == 0 {
                eprintln!(
                    "    LIKE query 0 [{}]: {} results in {}",
                    query_text,
                    count,
                    format_duration(start.elapsed())
                );
            }
        }
    }

    Ok((bm25_timings, like_timings))
}

/// Benchmark SPLADE queries using the inverted index with VALUES JOIN.
fn benchmark_splade_queries(
    storage: &Storage,
    query_sparse_vecs: &[Vec<(u32, f32)>],
    num_queries: usize,
    limit: usize,
    verbose: bool,
) -> Result<Vec<Duration>> {
    let mut timings = Vec::with_capacity(num_queries);

    for i in 0..num_queries {
        let query_vec = &query_sparse_vecs[i % query_sparse_vecs.len()];

        if query_vec.is_empty() {
            timings.push(Duration::ZERO);
            continue;
        }

        // Build VALUES clause dynamically: (token_id, weight), ...
        let values: Vec<String> = query_vec
            .iter()
            .map(|(token_id, weight)| format!("({}, {}::FLOAT)", token_id, weight))
            .collect();

        let sql = format!(
            "SELECT s.item_idx, SUM(s.weight * q.weight) as score
             FROM splade_index s
             JOIN (VALUES {}) AS q(token_id, weight)
             ON s.token_id = q.token_id
             GROUP BY s.item_idx
             ORDER BY score DESC
             LIMIT ?",
            values.join(", ")
        );

        let start = Instant::now();
        let count = {
            let conn = storage.connection();
            let mut stmt = conn.prepare(&sql)?;
            let mut rows = stmt.query(params![limit as i64])?;
            let mut c = 0;
            while rows.next()?.is_some() {
                c += 1;
            }
            c
        };
        timings.push(start.elapsed());

        if verbose && i == 0 {
            let query_text = KEYWORD_QUERIES[i % KEYWORD_QUERIES.len()];
            eprintln!(
                "    SPLADE query 0 [{}]: {} results ({} terms) in {}",
                query_text,
                count,
                query_vec.len(),
                format_duration(start.elapsed())
            );
        }
    }

    Ok(timings)
}

// ==================== SPLADE Index Helpers ====================

/// Create the SPLADE inverted index table (benchmark-only, not part of main storage)
fn create_splade_table(storage: &Storage) -> Result<()> {
    let conn = storage.connection();
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS splade_index (
            token_id INTEGER NOT NULL,
            item_idx INTEGER NOT NULL,
            weight FLOAT NOT NULL
        )"
    )?;
    Ok(())
}

/// Insert SPLADE sparse vectors into the inverted index table.
/// `base_idx` is the starting item index for this batch.
fn insert_splade_vectors(
    storage: &Storage,
    sparse_vecs: &[Vec<(u32, f32)>],
    base_idx: usize,
) -> Result<()> {
    let conn = storage.connection();
    conn.execute_batch("BEGIN TRANSACTION")?;

    // Batch 1000 rows per INSERT for performance
    let mut batch: Vec<String> = Vec::with_capacity(1000);

    for (i, sparse) in sparse_vecs.iter().enumerate() {
        let item_idx = (base_idx + i) as i32;
        for &(token_id, weight) in sparse {
            batch.push(format!("({}, {}, {})", token_id, item_idx, weight));

            if batch.len() >= 1000 {
                let sql = format!(
                    "INSERT INTO splade_index (token_id, item_idx, weight) VALUES {}",
                    batch.join(", ")
                );
                conn.execute_batch(&sql)?;
                batch.clear();
            }
        }
    }

    // Flush remaining
    if !batch.is_empty() {
        let sql = format!(
            "INSERT INTO splade_index (token_id, item_idx, weight) VALUES {}",
            batch.join(", ")
        );
        conn.execute_batch(&sql)?;
    }

    conn.execute_batch("COMMIT")?;
    Ok(())
}

/// Rebuild the SPLADE token_id index
fn rebuild_splade_index(storage: &Storage) -> Result<()> {
    let conn = storage.connection();
    let _ = conn.execute_batch("DROP INDEX IF EXISTS idx_splade_token");
    conn.execute_batch("CREATE INDEX idx_splade_token ON splade_index(token_id)")
        .context("Failed to create SPLADE token index")?;
    Ok(())
}

// ==================== Checkpoint Logic ====================

fn compute_checkpoints(total: usize) -> Vec<usize> {
    let candidates = [1_000, 10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000];
    let mut result: Vec<usize> = candidates.iter().copied().filter(|&x| x <= total).collect();
    if result.is_empty() || *result.last().unwrap() != total {
        result.push(total);
    }
    result
}

// ==================== Main Entry Point ====================

pub async fn run(count: usize, queries: usize, verbose: bool) -> Result<()> {
    let config = Config::load()?;

    // Create temp directory
    let timestamp = chrono::Utc::now().format("%Y%m%d_%H%M%S");
    let tmp_dir = std::env::temp_dir().join(format!("sf-loadtest-{}", timestamp));
    std::fs::create_dir_all(&tmp_dir)?;
    let db_path = tmp_dir.join("test.db");

    // Load dense embedding model
    eprintln!("Loading embedding model {}...", config.embedding_model);
    let model = EmbeddingModel::load_model(&config.models_dir, &config.embedding_model)
        .context("Failed to load embedding model")?;

    // Check CUDA
    let cuda_str = {
        use ort::execution_providers::{CUDAExecutionProvider, ExecutionProvider};
        if CUDAExecutionProvider::default()
            .is_available()
            .unwrap_or(false)
        {
            "CUDA"
        } else {
            "CPU"
        }
    };

    // Load SPLADE model (download if needed)
    eprintln!("Loading SPLADE model splade-pp-en-v1...");
    SpladeModel::download_if_needed(&config.models_dir)?;
    let splade = SpladeModel::load(&config.models_dir)
        .context("Failed to load SPLADE model")?;
    eprintln!("  SPLADE ready ({})", cuda_str);

    // Open storage at temp path
    let storage = Storage::open_with_config(&db_path, &config.performance)?;
    storage.create_collection("loadtest", model.embedding_dim() as i32, model.model_name())?;

    // Create SPLADE inverted index table
    create_splade_table(&storage)?;

    // Print header
    println!("# Silver Finger Load Test");
    println!();
    println!(
        "Dense: {} ({}D, {})",
        model.model_name(),
        model.embedding_dim(),
        cuda_str
    );
    println!("SPLADE: splade-pp-en-v1 (30522D sparse, {})", cuda_str);
    println!("DB: {}", db_path.display());
    println!(
        "DuckDB: {} memory, {} threads",
        config.performance.memory_limit_string(),
        config.performance.thread_count()
    );
    println!(
        "HNSW: {} | FTS: {}",
        if storage.has_hnsw() {
            "available"
        } else {
            "not available"
        },
        if storage.has_fts() {
            "available"
        } else {
            "not available"
        }
    );
    println!(
        "Target: {} items, {} queries/checkpoint",
        format_count(count),
        queries
    );
    println!();

    // Pre-generate query embeddings (dense)
    eprintln!("Generating {} dense query embeddings...", VECTOR_QUERY_TEXTS.len());
    let query_embeddings: Vec<Vec<f32>> = VECTOR_QUERY_TEXTS
        .iter()
        .map(|t| model.embed(t))
        .collect::<Result<Vec<_>>>()?;

    // Pre-encode keyword queries through SPLADE
    eprintln!("Encoding {} SPLADE query vectors...", KEYWORD_QUERIES.len());
    let query_sparse_vecs: Vec<Vec<(u32, f32)>> = {
        let refs: Vec<&str> = KEYWORD_QUERIES.to_vec();
        splade.encode_batch(&refs)?
    };
    let avg_query_nnz: usize =
        query_sparse_vecs.iter().map(|v| v.len()).sum::<usize>() / query_sparse_vecs.len().max(1);
    eprintln!("  Avg query terms: {}", avg_query_nnz);

    // Determine checkpoints
    let checkpoints = compute_checkpoints(count);

    // Collect results
    let mut embed_results: Vec<EmbedCheckpoint> = Vec::new();
    let mut splade_encode_results: Vec<SpladeEncodeCheckpoint> = Vec::new();
    let mut insert_results: Vec<InsertCheckpoint> = Vec::new();
    let mut vector_results: Vec<VectorCheckpoint> = Vec::new();
    let mut keyword_results: Vec<KeywordCheckpoint> = Vec::new();
    let mut index_times: Vec<(usize, Duration)> = Vec::new();

    let mut inserted = 0;
    let overall_start = Instant::now();

    for &cp in &checkpoints {
        let batch_count = cp - inserted;
        if batch_count == 0 {
            continue;
        }

        eprintln!(
            "\n--- Checkpoint: {} items (inserting {} more) ---",
            format_count(cp),
            format_count(batch_count)
        );

        // Phase 1: Generate content
        let contents: Vec<String> = (inserted..cp).map(generate_content).collect();

        // Phase 2: Dense embedding in batches of 64
        let embed_start = Instant::now();
        let mut all_embeddings = Vec::with_capacity(batch_count);
        for chunk in contents.chunks(64) {
            let refs: Vec<&str> = chunk.iter().map(|s| s.as_str()).collect();
            let batch_emb = model.embed_batch(&refs).context("Embedding batch failed")?;
            all_embeddings.extend(batch_emb);
            if all_embeddings.len() % 1024 == 0 || all_embeddings.len() == batch_count {
                eprint!(
                    "\r  Dense embedded {}/{}",
                    all_embeddings.len(),
                    batch_count
                );
            }
        }
        let embed_elapsed = embed_start.elapsed();
        eprintln!(" - {}", format_rate(batch_count, embed_elapsed));
        embed_results.push(EmbedCheckpoint {
            total_items: cp,
            batch_items: batch_count,
            elapsed: embed_elapsed,
        });

        // Phase 3: SPLADE encoding in batches of 16 (larger output tensors)
        let splade_encode_start = Instant::now();
        let mut all_sparse: Vec<Vec<(u32, f32)>> = Vec::with_capacity(batch_count);
        for chunk in contents.chunks(16) {
            let refs: Vec<&str> = chunk.iter().map(|s| s.as_str()).collect();
            let batch_sparse = splade.encode_batch(&refs).context("SPLADE encoding failed")?;
            all_sparse.extend(batch_sparse);
            if all_sparse.len() % 256 == 0 || all_sparse.len() == batch_count {
                eprint!(
                    "\r  SPLADE encoded {}/{}",
                    all_sparse.len(),
                    batch_count
                );
            }
        }
        let splade_encode_elapsed = splade_encode_start.elapsed();
        let avg_nnz: usize =
            all_sparse.iter().map(|v| v.len()).sum::<usize>() / all_sparse.len().max(1);
        eprintln!(
            " - {} (avg {} terms)",
            format_rate(batch_count, splade_encode_elapsed),
            avg_nnz
        );

        // Phase 4: Insert dense items (wrapped in a transaction)
        let insert_start = Instant::now();
        {
            let conn = storage.connection();
            conn.execute_batch("BEGIN TRANSACTION")?;
        }
        for (j, (content, embedding)) in contents
            .into_iter()
            .zip(all_embeddings.into_iter())
            .enumerate()
        {
            let item =
                Item::new(content, "loadtest".to_string()).with_embedding(embedding);
            storage.insert_item(&item)?;
            if (j + 1) % 5000 == 0 || j + 1 == batch_count {
                eprint!("\r  Inserted {}/{}", j + 1, batch_count);
            }
        }
        {
            let conn = storage.connection();
            conn.execute_batch("COMMIT")?;
        }
        let insert_elapsed = insert_start.elapsed();
        eprintln!(" - {}", format_rate(batch_count, insert_elapsed));
        insert_results.push(InsertCheckpoint {
            total_items: cp,
            batch_items: batch_count,
            elapsed: insert_elapsed,
        });

        // Phase 5: Insert SPLADE sparse vectors into inverted index
        eprint!("  Inserting SPLADE vectors...");
        let splade_insert_start = Instant::now();
        insert_splade_vectors(&storage, &all_sparse, inserted)?;
        let splade_insert_elapsed = splade_insert_start.elapsed();
        let total_entries: usize = all_sparse.iter().map(|v| v.len()).sum();
        eprintln!(
            " {} rows in {}",
            format_count(total_entries),
            format_duration(splade_insert_elapsed)
        );

        splade_encode_results.push(SpladeEncodeCheckpoint {
            total_items: cp,
            batch_items: batch_count,
            encode_elapsed: splade_encode_elapsed,
            insert_elapsed: splade_insert_elapsed,
            avg_nnz,
        });

        inserted = cp;

        // Phase 6: Rebuild indexes (HNSW + FTS + SPLADE token index)
        eprint!("  Rebuilding indexes...");
        let idx_start = Instant::now();
        storage.rebuild_indexes()?;
        rebuild_splade_index(&storage)?;
        let idx_elapsed = idx_start.elapsed();
        eprintln!(" {}", format_duration(idx_elapsed));
        index_times.push((cp, idx_elapsed));

        // Phase 7: Vector search benchmark
        eprint!(
            "  Benchmarking vector search ({} queries)...",
            queries
        );
        let (mut hnsw_timings, mut brute_timings) =
            benchmark_vector_queries(&storage, &query_embeddings, queries, 10, verbose)?;
        let hnsw_stats = if hnsw_timings.is_empty() {
            LatencyStats::zero()
        } else {
            compute_percentiles(&mut hnsw_timings)
        };
        let brute_stats = compute_percentiles(&mut brute_timings);
        eprintln!(" done");
        vector_results.push(VectorCheckpoint {
            total_items: cp,
            hnsw: hnsw_stats,
            brute: brute_stats,
        });

        // Phase 8: Keyword search benchmark (SPLADE + BM25 + LIKE)
        eprint!(
            "  Benchmarking keyword search ({} queries)...",
            queries
        );
        let mut splade_timings =
            benchmark_splade_queries(&storage, &query_sparse_vecs, queries, 10, verbose)?;
        let (mut bm25_timings, mut like_timings) =
            benchmark_keyword_queries(&storage, queries, 10, verbose)?;

        let splade_stats = compute_percentiles(&mut splade_timings);
        let bm25_stats = if bm25_timings.is_empty() {
            LatencyStats::zero()
        } else {
            compute_percentiles(&mut bm25_timings)
        };
        let like_stats = compute_percentiles(&mut like_timings);
        eprintln!(" done");
        keyword_results.push(KeywordCheckpoint {
            total_items: cp,
            splade: splade_stats,
            bm25: bm25_stats,
            like: like_stats,
        });
    }

    let total_elapsed = overall_start.elapsed();
    let db_size = dir_size(&tmp_dir);

    // ==================== Print Report ====================

    println!("## Dense Embedding Throughput");
    println!();
    println!("| Phase | Items | Time | Rate |");
    println!("|-------|-------|------|------|");
    let mut prev = 0;
    for er in &embed_results {
        println!(
            "| {}>{} | {:>7} | {:>8} | {:>10} |",
            format_count(prev),
            format_count(er.total_items),
            format_count(er.batch_items),
            format_duration(er.elapsed),
            format_rate(er.batch_items, er.elapsed)
        );
        prev = er.total_items;
    }

    println!();
    println!("## SPLADE Encoding Throughput");
    println!();
    println!("| Phase | Items | Encode | Insert | Rate | Avg NNZ |");
    println!("|-------|-------|--------|--------|------|---------|");
    prev = 0;
    for sr in &splade_encode_results {
        println!(
            "| {}>{} | {:>7} | {:>8} | {:>8} | {:>10} | {:>7} |",
            format_count(prev),
            format_count(sr.total_items),
            format_count(sr.batch_items),
            format_duration(sr.encode_elapsed),
            format_duration(sr.insert_elapsed),
            format_rate(sr.batch_items, sr.encode_elapsed),
            sr.avg_nnz
        );
        prev = sr.total_items;
    }

    println!();
    println!("## Insert Throughput");
    println!();
    println!("| Checkpoint | Items | Time | Rate |");
    println!("|------------|-------|------|------|");
    for ir in &insert_results {
        println!(
            "| {:>10} | {:>7} | {:>8} | {:>10} |",
            format_count(ir.total_items),
            format_count(ir.batch_items),
            format_duration(ir.elapsed),
            format_rate(ir.batch_items, ir.elapsed)
        );
    }

    println!();
    println!("## Index Rebuild Time");
    println!();
    println!("| Items | Time |");
    println!("|-------|------|");
    for (items, elapsed) in &index_times {
        println!(
            "| {:>7} | {:>8} |",
            format_count(*items),
            format_duration(*elapsed)
        );
    }

    // Vector search results
    if storage.has_hnsw() {
        println!();
        println!(
            "## Vector Search Latency (top-10, {} queries each)",
            queries
        );
        println!();
        println!("| Items | HNSW p50 | HNSW p95 | Brute p50 | Brute p95 | Speedup |");
        println!("|-------|----------|----------|-----------|-----------|---------|");
        for vr in &vector_results {
            let speedup = if vr.hnsw.p50.as_nanos() > 0 {
                vr.brute.p50.as_nanos() as f64 / vr.hnsw.p50.as_nanos() as f64
            } else {
                0.0
            };
            println!(
                "| {:>5} | {:>8} | {:>8} | {:>9} | {:>9} | {:>6.1}x |",
                format_count(vr.total_items),
                format_duration(vr.hnsw.p50),
                format_duration(vr.hnsw.p95),
                format_duration(vr.brute.p50),
                format_duration(vr.brute.p95),
                speedup
            );
        }
    } else {
        println!();
        println!(
            "## Vector Search Latency (top-10, {} queries each, brute-force only)",
            queries
        );
        println!();
        println!("| Items | p50 | p95 | p99 | Max |");
        println!("|-------|-----|-----|-----|-----|");
        for vr in &vector_results {
            println!(
                "| {:>5} | {:>8} | {:>8} | {:>8} | {:>8} |",
                format_count(vr.total_items),
                format_duration(vr.brute.p50),
                format_duration(vr.brute.p95),
                format_duration(vr.brute.p99),
                format_duration(vr.brute.max)
            );
        }
    }

    // Keyword search results -- three-way comparison
    println!();
    println!(
        "## Keyword Search Latency ({} queries each)",
        queries
    );
    println!();
    if storage.has_fts() {
        println!("| Items | SPLADE p50 | SPLADE p95 | BM25 p50 | BM25 p95 | LIKE p50 | LIKE p95 |");
        println!("|-------|------------|------------|----------|----------|----------|----------|");
        for kr in &keyword_results {
            println!(
                "| {:>5} | {:>10} | {:>10} | {:>8} | {:>8} | {:>8} | {:>8} |",
                format_count(kr.total_items),
                format_duration(kr.splade.p50),
                format_duration(kr.splade.p95),
                format_duration(kr.bm25.p50),
                format_duration(kr.bm25.p95),
                format_duration(kr.like.p50),
                format_duration(kr.like.p95),
            );
        }
    } else {
        println!("| Items | SPLADE p50 | SPLADE p95 | LIKE p50 | LIKE p95 |");
        println!("|-------|------------|------------|----------|----------|");
        for kr in &keyword_results {
            println!(
                "| {:>5} | {:>10} | {:>10} | {:>8} | {:>8} |",
                format_count(kr.total_items),
                format_duration(kr.splade.p50),
                format_duration(kr.splade.p95),
                format_duration(kr.like.p50),
                format_duration(kr.like.p95),
            );
        }
    }

    println!();
    println!("## Summary");
    println!();
    println!("Total time: {}", format_duration(total_elapsed));
    println!("Total items: {}", format_count(inserted));
    println!("DB size: {}", format_bytes(db_size));

    // Drop storage before cleanup to release DuckDB file lock
    drop(storage);

    eprintln!("Cleaning up {}...", tmp_dir.display());
    if let Err(e) = std::fs::remove_dir_all(&tmp_dir) {
        eprintln!("Warning: failed to clean up temp directory: {}", e);
    }

    Ok(())
}
