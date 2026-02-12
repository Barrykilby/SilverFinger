//! Hyperparameter tuning harness for retrieval quality
//!
//! Runs the full benchmark test suite against many parameter configurations
//! to find optimal retrieval settings. Works standalone — copies the DB to
//! a temp location so the running daemon is never disturbed.

use anyhow::{Context, Result};
use std::collections::HashSet;

use crate::config::Config;
use crate::embeddings::EmbeddingModel;
use crate::retrieval::{HybridRetriever, RerankConfig, TuneOverrides};
use crate::storage::Storage;

// ─── Test cases (same as benchmark.rs) ───────────────────────────────────────

struct TestCase {
    name: &'static str,
    query: &'static str,
    expected: Vec<(&'static str, f32)>,
    unexpected: Vec<&'static str>,
    collection: Option<&'static str>,
}

fn test_cases() -> Vec<TestCase> {
    vec![
        TestCase {
            name: "Pipeline architecture",
            query: "project pipeline data flow architecture",
            expected: vec![("pipeline", 1.0), ("miyagi", 0.8), ("liam", 0.8), ("indy", 0.8), ("neo", 0.8), ("data flow", 0.6)],
            unexpected: vec!["truenas custom app", "caddy sites", "ssh key"],
            collection: None,
        },
        TestCase {
            name: "Cinematic universe",
            query: "cinematic universe project names characters",
            expected: vec![("cinematic universe", 1.0), ("matrix", 0.7), ("karate kid", 0.7), ("taken", 0.7), ("indiana jones", 0.7), ("kingsman", 0.5)],
            unexpected: vec!["ssh key", "traefik route"],
            collection: None,
        },
        TestCase {
            name: "Neo API gateway",
            query: "neo api storage postgresql gateway",
            expected: vec![("neo", 1.0), ("api", 0.9), ("gateway", 0.8), ("postgresql", 0.7), ("storage", 0.6)],
            unexpected: vec!["putio", "sonarr"],
            collection: Some("Neo"),
        },
        TestCase {
            name: "Miyagi ML training",
            query: "miyagi machine learning training models rust",
            expected: vec![("miyagi", 1.0), ("training", 0.9), ("model", 0.8), ("ml", 0.7), ("rust-mark", 0.6)],
            unexpected: vec!["caddy", "traefik"],
            collection: Some("Miyagi"),
        },
        TestCase {
            name: "Liam URL discovery",
            query: "liam url discovery sitemap crawl",
            expected: vec![("liam", 1.0), ("discovery", 0.9), ("url", 0.8), ("sitemap", 0.7)],
            unexpected: vec!["ssh", "truenas app"],
            collection: Some("Liam"),
        },
        TestCase {
            name: "Indy HTML fetching",
            query: "indy html fetch scraping processing",
            expected: vec![("indy", 1.0), ("html", 0.9), ("fetch", 0.8), ("scraping", 0.7)],
            unexpected: vec!["caddy", "custom app"],
            collection: Some("Indy"),
        },
        TestCase {
            name: "Bruce monitoring",
            query: "bruce prometheus grafana monitoring observability",
            expected: vec![("bruce", 1.0), ("prometheus", 0.9), ("grafana", 0.9), ("monitoring", 0.8)],
            unexpected: vec!["putio", "sonarr"],
            collection: Some("Bruce"),
        },
        TestCase {
            name: "Documentation cleanup",
            query: "documentation readme cleanup update",
            expected: vec![("documentation", 1.0), ("readme", 0.9), ("cleanup", 0.8)],
            unexpected: vec!["truenas custom app", "ssh key"],
            collection: None,
        },
        TestCase {
            name: "Project statuses",
            query: "project status active paused dormant",
            expected: vec![("active", 0.9), ("paused", 0.9), ("status", 0.8), ("miyagi", 0.6)],
            unexpected: vec!["caddy", "traefik"],
            collection: None,
        },
        TestCase {
            name: "Infrastructure",
            query: "truenas docker ubuntu infrastructure deployment",
            expected: vec![("truenas", 1.0), ("docker", 0.9), ("ubuntu", 0.8), ("infrastructure", 0.7)],
            unexpected: vec![],
            collection: None,
        },
        TestCase {
            name: "Johnny memory",
            query: "johnny memory daemon duckdb embeddings",
            expected: vec![("johnny", 1.0), ("memory", 0.9), ("daemon", 0.8), ("duckdb", 0.7), ("embedding", 0.6)],
            unexpected: vec!["putio", "sonarr"],
            collection: Some("Johnny"),
        },
        TestCase {
            name: "Memory retrieval",
            query: "memory retrieval embedding vector search semantic",
            expected: vec![("retrieval", 1.0), ("embedding", 0.9), ("vector", 0.8), ("search", 0.8), ("semantic", 0.6)],
            unexpected: vec!["truenas custom app"],
            collection: Some("Johnny"),
        },
    ]
}

// ─── Metrics ─────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
struct SuiteResult {
    ndcg_5: f32,
    ndcg_10: f32,
    precision_5: f32,
    mrr: f32,
    diversity: f32,
    pass_count: usize,
    total: usize,
}

fn run_suite(
    retriever: &HybridRetriever,
    overrides: &TuneOverrides,
    limit: usize,
) -> Result<SuiteResult> {
    let cases = test_cases();
    let total = cases.len();
    let mut sum_ndcg5 = 0.0;
    let mut sum_ndcg10 = 0.0;
    let mut sum_p5 = 0.0;
    let mut sum_mrr = 0.0;
    let mut sum_div = 0.0;
    let mut passes = 0;

    for tc in &cases {
        let results = retriever.search_tuned(tc.query, tc.query, limit, tc.collection, overrides)?;

        let mut relevances: Vec<f32> = Vec::new();
        let mut types: HashSet<String> = HashSet::new();
        let mut false_positives = 0;
        let mut first_relevant: Option<usize> = None;

        for (i, result) in results.iter().enumerate() {
            let content_lower = result.item.content.to_lowercase();
            types.insert(result.item.collection.clone());

            let mut relevance = 0.0f32;
            for (term, weight) in &tc.expected {
                if content_lower.contains(&term.to_lowercase()) {
                    relevance = relevance.max(*weight);
                }
            }
            relevances.push(relevance);

            if relevance > 0.0 && first_relevant.is_none() {
                first_relevant = Some(i + 1);
            }

            for unexpected in &tc.unexpected {
                if content_lower.contains(&unexpected.to_lowercase()) {
                    false_positives += 1;
                    break;
                }
            }
        }

        let ndcg_5 = calculate_ndcg(&relevances, 5);
        let ndcg_10 = calculate_ndcg(&relevances, limit.min(10));
        let relevant_in_5 = relevances.iter().take(5).filter(|&&r| r > 0.0).count();
        let precision_5 = relevant_in_5 as f32 / 5.0;
        let mrr = first_relevant.map(|r| 1.0 / r as f32).unwrap_or(0.0);
        let fp_rate = if results.is_empty() { 0.0 } else { false_positives as f32 / results.len() as f32 };
        let diversity = if results.is_empty() { 0.0 } else { types.len() as f32 / results.len().min(5) as f32 };
        let pass = ndcg_5 >= 0.5 && fp_rate <= 0.2;

        sum_ndcg5 += ndcg_5;
        sum_ndcg10 += ndcg_10;
        sum_p5 += precision_5;
        sum_mrr += mrr;
        sum_div += diversity;
        if pass { passes += 1; }
    }

    let n = total as f32;
    Ok(SuiteResult {
        ndcg_5: sum_ndcg5 / n,
        ndcg_10: sum_ndcg10 / n,
        precision_5: sum_p5 / n,
        mrr: sum_mrr / n,
        diversity: sum_div / n,
        pass_count: passes,
        total,
    })
}

fn calculate_ndcg(relevances: &[f32], k: usize) -> f32 {
    let k = k.min(relevances.len());
    if k == 0 { return 0.0; }

    let dcg: f32 = relevances.iter()
        .take(k)
        .enumerate()
        .map(|(i, &rel)| rel / (i as f32 + 2.0).log2())
        .sum();

    let mut sorted = relevances.to_vec();
    sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));

    let idcg: f32 = sorted.iter()
        .take(k)
        .enumerate()
        .map(|(i, &rel)| rel / (i as f32 + 2.0).log2())
        .sum();

    if idcg == 0.0 { 0.0 } else { dcg / idcg }
}

// ─── Sweep definitions ──────────────────────────────────────────────────────

struct SweepPoint {
    label: String,
    overrides: TuneOverrides,
    limit: usize,
    is_default: bool,
}

/// Build sweep points for a single parameter, keeping all others at default
fn build_sweeps() -> Vec<(&'static str, Vec<SweepPoint>)> {
    let default_rerank = RerankConfig::default();
    let default_limit = 10usize; // benchmark uses 10

    vec![
        // 1. Results limit
        ("results_limit", vec![5, 8, 10, 15, 20].into_iter().map(|limit| {
            SweepPoint {
                label: format!("{}", limit),
                overrides: TuneOverrides::default(),
                limit,
                is_default: limit == default_limit,
            }
        }).collect()),

        // 2. Candidate pool
        ("candidate_pool", vec![10, 15, 20, 30, 40, 60].into_iter().map(|pool| {
            SweepPoint {
                label: format!("{}", pool),
                overrides: TuneOverrides {
                    candidate_pool: Some(pool),
                    ..Default::default()
                },
                limit: default_limit,
                is_default: pool == 20,
            }
        }).collect()),

        // 3. MMR lambda
        ("mmr_lambda", vec![0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0].into_iter().map(|lambda| {
            SweepPoint {
                label: format!("{:.1}", lambda),
                overrides: TuneOverrides {
                    rerank_config: Some(RerankConfig { mmr_lambda: lambda, ..default_rerank.clone() }),
                    ..Default::default()
                },
                limit: default_limit,
                is_default: (lambda - 0.7).abs() < 0.01,
            }
        }).collect()),

        // 4. Collection boost
        ("collection_boost", vec![0.0, 0.1, 0.2, 0.3, 0.4, 0.5].into_iter().map(|boost| {
            SweepPoint {
                label: format!("{:.1}", boost),
                overrides: TuneOverrides {
                    rerank_config: Some(RerankConfig { collection_boost: boost, ..default_rerank.clone() }),
                    ..Default::default()
                },
                limit: default_limit,
                is_default: (boost - 0.2).abs() < 0.01,
            }
        }).collect()),

        // 5. Link boost
        ("link_boost", vec![0.0, 0.05, 0.10, 0.15, 0.20, 0.30].into_iter().map(|boost| {
            SweepPoint {
                label: format!("{:.2}", boost),
                overrides: TuneOverrides {
                    rerank_config: Some(RerankConfig { link_boost: boost, ..default_rerank.clone() }),
                    ..Default::default()
                },
                limit: default_limit,
                is_default: (boost - 0.15).abs() < 0.01,
            }
        }).collect()),

        // 6. (importance_weight removed — Item has no importance field)

        // 7. Freshness weight (Ebbinghaus decay based on created_at)
        ("freshness_weight", vec![0.0, 0.05, 0.1, 0.15, 0.2, 0.3].into_iter().map(|w| {
            SweepPoint {
                label: format!("{:.2}", w),
                overrides: TuneOverrides {
                    rerank_config: Some(RerankConfig { freshness_weight: w, ..default_rerank.clone() }),
                    ..Default::default()
                },
                limit: default_limit,
                is_default: (w - 0.1).abs() < 0.01,
            }
        }).collect()),

        // 8. Max per cluster
        ("max_per_cluster", vec![1, 2, 3, 5, 0].into_iter().map(|max| {
            let label = if max == 0 { "off".to_string() } else { format!("{}", max) };
            SweepPoint {
                label,
                overrides: TuneOverrides {
                    rerank_config: Some(RerankConfig {
                        max_per_cluster: max,
                        enable_cluster_limit: max > 0,
                        ..default_rerank.clone()
                    }),
                    ..Default::default()
                },
                limit: default_limit,
                is_default: max == 2,
            }
        }).collect()),

        // 9. Fixed weights (bypass adaptive)
        ("fixed_weights", vec![
            (0.3, 0.7, "30/70 kw"),
            (0.4, 0.6, "40/60 kw"),
            (0.5, 0.5, "50/50"),
            (0.6, 0.4, "60/40 vec"),
            (0.7, 0.3, "70/30 vec"),
            (0.8, 0.2, "80/20 vec"),
            (0.9, 0.1, "90/10 vec"),
        ].into_iter().map(|(vw, kw, label)| {
            SweepPoint {
                label: label.to_string(),
                overrides: TuneOverrides {
                    fixed_weights: Some((vw, kw)),
                    ..Default::default()
                },
                limit: default_limit,
                is_default: false,
            }
        }).collect::<Vec<_>>().into_iter().chain(std::iter::once(SweepPoint {
            label: "adaptive".to_string(),
            overrides: TuneOverrides::default(),
            limit: default_limit,
            is_default: true,
        })).collect()),

        // 10. Link boost on/off
        ("enable_link_boost", vec![true, false].into_iter().map(|enabled| {
            SweepPoint {
                label: if enabled { "on".to_string() } else { "off".to_string() },
                overrides: TuneOverrides {
                    rerank_config: Some(RerankConfig { enable_link_boost: enabled, ..default_rerank.clone() }),
                    ..Default::default()
                },
                limit: default_limit,
                is_default: enabled,
            }
        }).collect()),

        // 11. Anti-forgetting slots
        ("anti_forget_slots", vec![0, 1, 2, 3].into_iter().map(|slots| {
            SweepPoint {
                label: if slots == 0 { "off".to_string() } else { format!("{}", slots) },
                overrides: TuneOverrides {
                    rerank_config: Some(RerankConfig { anti_forget_slots: slots, ..default_rerank.clone() }),
                    ..Default::default()
                },
                limit: default_limit,
                is_default: slots == 1,
            }
        }).collect()),

        // 12. Anti-forgetting min days
        ("anti_forget_min_days", vec![1.0, 3.0, 7.0, 14.0, 30.0].into_iter().map(|days| {
            SweepPoint {
                label: format!("{}d", days),
                overrides: TuneOverrides {
                    rerank_config: Some(RerankConfig { anti_forget_min_days: days, ..default_rerank.clone() }),
                    ..Default::default()
                },
                limit: default_limit,
                is_default: (days - 7.0).abs() < 0.01,
            }
        }).collect()),

        // 13. Anti-forgetting score ratio
        ("anti_forget_score_ratio", vec![0.1, 0.2, 0.3, 0.4, 0.5].into_iter().map(|ratio| {
            SweepPoint {
                label: format!("{:.0}%", ratio * 100.0),
                overrides: TuneOverrides {
                    rerank_config: Some(RerankConfig { anti_forget_min_score_ratio: ratio, ..default_rerank.clone() }),
                    ..Default::default()
                },
                limit: default_limit,
                is_default: (ratio - 0.3).abs() < 0.01,
            }
        }).collect()),

        // 14. Combined configurations (test best settings together)
        ("combined", {
            let no_link = RerankConfig { enable_link_boost: false, link_boost: 0.0, ..default_rerank.clone() };
            vec![
                SweepPoint {
                    label: "current defaults".to_string(),
                    overrides: TuneOverrides::default(),
                    limit: default_limit,
                    is_default: true,
                },
                SweepPoint {
                    label: "no link boost".to_string(),
                    overrides: TuneOverrides {
                        rerank_config: Some(no_link.clone()),
                        ..Default::default()
                    },
                    limit: default_limit,
                    is_default: false,
                },
                SweepPoint {
                    label: "60/40 + no links".to_string(),
                    overrides: TuneOverrides {
                        fixed_weights: Some((0.6, 0.4)),
                        rerank_config: Some(no_link.clone()),
                        ..Default::default()
                    },
                    limit: default_limit,
                    is_default: false,
                },
                SweepPoint {
                    label: "60/40 + no links + mmr0.5".to_string(),
                    overrides: TuneOverrides {
                        fixed_weights: Some((0.6, 0.4)),
                        rerank_config: Some(RerankConfig { mmr_lambda: 0.5, ..no_link.clone() }),
                        ..Default::default()
                    },
                    limit: default_limit,
                    is_default: false,
                },
                SweepPoint {
                    label: "adaptive + no links".to_string(),
                    overrides: TuneOverrides {
                        rerank_config: Some(no_link.clone()),
                        ..Default::default()
                    },
                    limit: default_limit,
                    is_default: false,
                },
                SweepPoint {
                    label: "adaptive + no links + pool60".to_string(),
                    overrides: TuneOverrides {
                        candidate_pool: Some(60),
                        rerank_config: Some(no_link.clone()),
                        ..Default::default()
                    },
                    limit: default_limit,
                    is_default: false,
                },
                SweepPoint {
                    label: "60/40 + no links + pool60".to_string(),
                    overrides: TuneOverrides {
                        fixed_weights: Some((0.6, 0.4)),
                        candidate_pool: Some(60),
                        rerank_config: Some(no_link.clone()),
                        ..Default::default()
                    },
                    limit: default_limit,
                    is_default: false,
                },
                SweepPoint {
                    label: "60/40 + nolinks + pool60 + mmr0.5".to_string(),
                    overrides: TuneOverrides {
                        fixed_weights: Some((0.6, 0.4)),
                        candidate_pool: Some(60),
                        rerank_config: Some(RerankConfig { mmr_lambda: 0.5, ..no_link.clone() }),
                        ..Default::default()
                    },
                    limit: default_limit,
                    is_default: false,
                },
            ]
        }),
    ]
}

// ─── Main entry point ────────────────────────────────────────────────────────

pub async fn run(param: Option<String>, verbose: bool) -> Result<()> {
    let config = Config::load()?;

    // Copy DB to temp for isolation from daemon
    let tmp_db = std::env::temp_dir().join("silver_finger_tune.db");
    println!("Copying database to {}...", tmp_db.display());
    std::fs::copy(&config.db_path, &tmp_db)
        .context("Failed to copy database (is the path correct?)")?;
    // DuckDB also uses .wal file — copy if present
    let wal_src = config.db_path.with_extension("db.wal");
    let wal_dst = tmp_db.with_extension("db.wal");
    if wal_src.exists() {
        let _ = std::fs::copy(&wal_src, &wal_dst);
    }

    println!("Loading embedding model ({})...", config.embedding_model);
    let model = EmbeddingModel::load_model(&config.models_dir, &config.embedding_model)
        .context("Failed to load embedding model")?;

    let storage = Storage::open(&tmp_db)?;

    let card_count: i64 = {
        let conn = storage.connection();
        conn.query_row("SELECT COUNT(*) FROM memory_cards", [], |row| row.get(0))
            .unwrap_or(0)
    };
    println!("Database: {} cards", card_count);
    println!();

    let retriever = HybridRetriever::new(&storage, &model, &config);

    // Filter sweeps if a specific param was requested
    let all_sweeps = build_sweeps();
    let sweeps: Vec<_> = if let Some(ref filter) = param {
        all_sweeps.into_iter().filter(|(name, _)| name == filter).collect()
    } else {
        all_sweeps
    };

    if sweeps.is_empty() {
        println!("Unknown parameter: {}", param.as_deref().unwrap_or("?"));
        println!("Available: results_limit, candidate_pool, mmr_lambda, collection_boost,");
        println!("           link_boost, freshness_weight, max_per_cluster,");
        println!("           fixed_weights, enable_link_boost, anti_forget_slots,");
        println!("           anti_forget_min_days, anti_forget_score_ratio, combined");
        return Ok(());
    }

    let total_configs: usize = sweeps.iter().map(|(_, pts)| pts.len()).sum();
    println!("# Silver Finger Hyperparameter Tuning");
    println!();
    println!("Sweeping {} parameter(s), {} total configurations x 12 test cases", sweeps.len(), total_configs);
    println!();

    let mut best_overall: Option<(String, String, f32)> = None; // (param, value, ndcg5)

    for (param_name, points) in &sweeps {
        println!("## {}", param_name);
        println!();
        println!("| Value | nDCG@5 | nDCG@10 | P@5 | MRR | Div | Pass | Delta |");
        println!("|-------|--------|---------|-----|-----|-----|------|-------|");

        // Find default result first for delta calculation
        let default_result = {
            let default_pt = points.iter().find(|p| p.is_default);
            if let Some(pt) = default_pt {
                run_suite(&retriever, &pt.overrides, pt.limit).ok()
            } else {
                None
            }
        };
        let default_ndcg5 = default_result.as_ref().map(|r| r.ndcg_5).unwrap_or(0.0);

        let mut param_best: Option<(String, f32)> = None;

        for pt in points {
            let result = run_suite(&retriever, &pt.overrides, pt.limit)?;
            let delta = result.ndcg_5 - default_ndcg5;
            let delta_str = if pt.is_default {
                " (baseline)".to_string()
            } else if delta > 0.001 {
                format!(" +{:.3}", delta)
            } else if delta < -0.001 {
                format!(" {:.3}", delta)
            } else {
                " =".to_string()
            };

            let marker = if pt.is_default { "*" } else { " " };
            println!(
                "| {}{:<12} | {:.3} | {:.3} | {:.1}% | {:.3} | {:.2} | {}/{} |{}|",
                marker,
                pt.label,
                result.ndcg_5,
                result.ndcg_10,
                result.precision_5 * 100.0,
                result.mrr,
                result.diversity,
                result.pass_count,
                result.total,
                delta_str,
            );

            if verbose {
                eprint!(".");
            }

            // Track best
            if param_best.as_ref().map_or(true, |(_, best)| result.ndcg_5 > *best) {
                param_best = Some((pt.label.clone(), result.ndcg_5));
            }
        }

        if let Some((ref label, ndcg5)) = param_best {
            println!();
            println!("Best: {} = {} (nDCG@5 = {:.3})", param_name, label, ndcg5);

            if best_overall.as_ref().map_or(true, |(_, _, best)| ndcg5 > *best) {
                best_overall = Some((param_name.to_string(), label.clone(), ndcg5));
            }
        }
        println!();
    }

    // Summary
    println!("## Tuning Summary");
    println!();
    if let Some((param, value, ndcg5)) = best_overall {
        println!("Best overall: {} = {} (nDCG@5 = {:.3})", param, value, ndcg5);
    }
    println!();
    println!("* = current default");

    // Cleanup temp DB
    let _ = std::fs::remove_file(&tmp_db);
    let _ = std::fs::remove_file(&wal_dst);

    Ok(())
}
