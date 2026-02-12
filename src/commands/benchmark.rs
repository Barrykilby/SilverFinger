//! Retrieval benchmark for evaluating memory relevance
//!
//! Uses predefined test cases to measure nDCG@K, Precision@K, MRR, and diversity.
//! Based on BEIR/MTEB evaluation methodology.

use anyhow::{bail, Result};
use std::collections::HashSet;

use crate::client::DaemonClient;
use crate::daemon::default_socket_path;

/// A test case with query and expected content patterns with graded relevance
struct TestCase {
    name: &'static str,
    query: &'static str,
    /// Keywords/phrases with relevance weights (0.0-1.0)
    /// Higher weight = more important to find
    expected: Vec<(&'static str, f32)>,
    /// Keywords/phrases that should NOT appear (false positives)
    unexpected: Vec<&'static str>,
    /// Optional collection context for boosting
    collection: Option<&'static str>,
}

/// Benchmark results for a single test case
#[derive(Debug)]
struct TestResult {
    name: String,
    ndcg_5: f32,           // Normalized Discounted Cumulative Gain @ 5
    ndcg_10: f32,          // nDCG @ 10
    precision_5: f32,      // Precision @ 5 (relevant / 5)
    mrr: f32,              // Mean Reciprocal Rank of first hit
    false_positive_rate: f32, // % with unexpected content
    diversity: f32,        // Unique collections / results
    pass: bool,
}

pub async fn run(verbose: bool) -> Result<()> {
    // Connect to daemon
    let socket_path = default_socket_path();
    if !socket_path.exists() {
        bail!("Daemon not running. Start with: silver-finger daemon");
    }

    let client = DaemonClient::connect(&socket_path).await
        .map_err(|e| anyhow::anyhow!("Failed to connect to daemon: {}", e))?;

    // Define test cases with weighted relevance
    let test_cases = vec![
        TestCase {
            name: "Pipeline architecture",
            query: "project pipeline data flow architecture",
            expected: vec![
                ("pipeline", 1.0),
                ("miyagi", 0.8),
                ("liam", 0.8),
                ("indy", 0.8),
                ("neo", 0.8),
                ("data flow", 0.6),
            ],
            unexpected: vec!["truenas custom app", "caddy sites", "ssh key"],
            collection: None,
        },
        TestCase {
            name: "Cinematic universe",
            query: "cinematic universe project names characters",
            expected: vec![
                ("cinematic universe", 1.0),
                ("matrix", 0.7),
                ("karate kid", 0.7),
                ("taken", 0.7),
                ("indiana jones", 0.7),
                ("kingsman", 0.5),
            ],
            unexpected: vec!["ssh key", "traefik route"],
            collection: None,
        },
        TestCase {
            name: "Neo API gateway",
            query: "neo api storage postgresql gateway",
            expected: vec![
                ("neo", 1.0),
                ("api", 0.9),
                ("gateway", 0.8),
                ("postgresql", 0.7),
                ("storage", 0.6),
            ],
            unexpected: vec!["putio", "sonarr"],
            collection: Some("Neo"),
        },
        TestCase {
            name: "Miyagi ML training",
            query: "miyagi machine learning training models rust",
            expected: vec![
                ("miyagi", 1.0),
                ("training", 0.9),
                ("model", 0.8),
                ("ml", 0.7),
                ("rust-mark", 0.6),
            ],
            unexpected: vec!["caddy", "traefik"],
            collection: Some("Miyagi"),
        },
        TestCase {
            name: "Liam URL discovery",
            query: "liam url discovery sitemap crawl",
            expected: vec![
                ("liam", 1.0),
                ("discovery", 0.9),
                ("url", 0.8),
                ("sitemap", 0.7),
            ],
            unexpected: vec!["ssh", "truenas app"],
            collection: Some("Liam"),
        },
        TestCase {
            name: "Indy HTML fetching",
            query: "indy html fetch scraping processing",
            expected: vec![
                ("indy", 1.0),
                ("html", 0.9),
                ("fetch", 0.8),
                ("scraping", 0.7),
            ],
            unexpected: vec!["caddy", "custom app"],
            collection: Some("Indy"),
        },
        TestCase {
            name: "Bruce monitoring",
            query: "bruce prometheus grafana monitoring observability",
            expected: vec![
                ("bruce", 1.0),
                ("prometheus", 0.9),
                ("grafana", 0.9),
                ("monitoring", 0.8),
            ],
            unexpected: vec!["putio", "sonarr"],
            collection: Some("Bruce"),
        },
        TestCase {
            name: "Documentation cleanup",
            query: "documentation readme cleanup update",
            expected: vec![
                ("documentation", 1.0),
                ("readme", 0.9),
                ("cleanup", 0.8),
            ],
            unexpected: vec!["truenas custom app", "ssh key"],
            collection: None,
        },
        TestCase {
            name: "Project statuses",
            query: "project status active paused dormant",
            expected: vec![
                ("active", 0.9),
                ("paused", 0.9),
                ("status", 0.8),
                ("miyagi", 0.6),
            ],
            unexpected: vec!["caddy", "traefik"],
            collection: None,
        },
        TestCase {
            name: "Infrastructure",
            query: "truenas docker ubuntu infrastructure deployment",
            expected: vec![
                ("truenas", 1.0),
                ("docker", 0.9),
                ("ubuntu", 0.8),
                ("infrastructure", 0.7),
            ],
            unexpected: vec![],
            collection: None,
        },
        TestCase {
            name: "Silver Finger memory",
            query: "silver-finger memory daemon duckdb embeddings",
            expected: vec![
                ("silver-finger", 1.0),
                ("memory", 0.9),
                ("daemon", 0.8),
                ("duckdb", 0.7),
                ("embedding", 0.6),
            ],
            unexpected: vec!["putio", "sonarr"],
            collection: Some("SilverFinger"),
        },
        TestCase {
            name: "Memory retrieval",
            query: "memory retrieval embedding vector search semantic",
            expected: vec![
                ("retrieval", 1.0),
                ("embedding", 0.9),
                ("vector", 0.8),
                ("search", 0.8),
                ("semantic", 0.6),
            ],
            unexpected: vec!["truenas custom app"],
            collection: Some("SilverFinger"),
        },
    ];

    println!("# Silver Finger Retrieval Benchmark (BEIR-style)");
    println!();
    println!("Running {} test cases...", test_cases.len());
    println!();

    let mut results = Vec::new();

    for tc in &test_cases {
        let result = run_test_case(&client, tc, verbose).await?;
        results.push(result);
    }

    // Print summary table
    println!();
    println!("## Results");
    println!();
    println!("| Test Case | nDCG@5 | nDCG@10 | P@5 | MRR | FP% | Div | Pass |");
    println!("|-----------|--------|---------|-----|-----|-----|-----|------|");

    let mut total_ndcg5 = 0.0;
    let mut total_ndcg10 = 0.0;
    let mut total_precision = 0.0;
    let mut total_mrr = 0.0;
    let mut total_diversity = 0.0;
    let mut pass_count = 0;

    for r in &results {
        let pass_str = if r.pass { "✓" } else { "✗" };
        if r.pass { pass_count += 1; }

        println!(
            "| {} | {:.2} | {:.2} | {:.0}% | {:.2} | {:.0}% | {:.2} | {} |",
            truncate_name(&r.name, 18),
            r.ndcg_5,
            r.ndcg_10,
            r.precision_5 * 100.0,
            r.mrr,
            r.false_positive_rate * 100.0,
            r.diversity,
            pass_str
        );

        total_ndcg5 += r.ndcg_5;
        total_ndcg10 += r.ndcg_10;
        total_precision += r.precision_5;
        total_mrr += r.mrr;
        total_diversity += r.diversity;
    }

    let n = results.len() as f32;
    println!();
    println!("## Summary");
    println!();
    println!("| Metric | Score |");
    println!("|--------|-------|");
    println!("| **nDCG@5** | {:.3} |", total_ndcg5 / n);
    println!("| **nDCG@10** | {:.3} |", total_ndcg10 / n);
    println!("| **Precision@5** | {:.1}% |", (total_precision / n) * 100.0);
    println!("| **MRR** | {:.3} |", total_mrr / n);
    println!("| **Diversity** | {:.2} |", total_diversity / n);
    println!("| **Pass Rate** | {}/{} ({:.0}%) |", pass_count, results.len(), (pass_count as f32 / n) * 100.0);
    println!();
    println!("**Pass criteria**: nDCG@5 >= 0.5 AND FP% <= 20%");

    Ok(())
}

async fn run_test_case(client: &DaemonClient, tc: &TestCase, verbose: bool) -> Result<TestResult> {
    // Run search
    let results = client
        .search_with_context_and_collection(tc.query, tc.query, 10, tc.collection)
        .await?;

    if verbose {
        println!("### {}", tc.name);
        println!("Query: \"{}\"", tc.query);
        println!();
    }

    // Calculate relevance scores for each result
    let mut relevances: Vec<f32> = Vec::new();
    let mut collections: HashSet<String> = HashSet::new();
    let mut false_positives = 0;
    let mut first_relevant_rank: Option<usize> = None;

    for (i, result) in results.iter().enumerate() {
        let content_lower = result.item.content.to_lowercase();
        let collection = result.item.collection.clone();
        collections.insert(collection.clone());

        // Calculate relevance as max matching weight
        let mut relevance = 0.0f32;
        let mut matched_terms = Vec::new();
        for (term, weight) in &tc.expected {
            if content_lower.contains(&term.to_lowercase()) {
                relevance = relevance.max(*weight);
                matched_terms.push(*term);
            }
        }
        relevances.push(relevance);

        if relevance > 0.0 && first_relevant_rank.is_none() {
            first_relevant_rank = Some(i + 1);
        }

        // Check for false positives
        let mut is_fp = false;
        for unexpected in &tc.unexpected {
            if content_lower.contains(&unexpected.to_lowercase()) {
                is_fp = true;
                false_positives += 1;
                break;
            }
        }

        if verbose {
            let truncated = if result.item.content.len() > 50 {
                format!("{}...", &result.item.content[..47])
            } else {
                result.item.content.clone()
            };
            let rel_marker = if relevance > 0.0 { format!("✓{:.1}", relevance) } else { "  ".to_string() };
            let fp_marker = if is_fp { " ⚠FP" } else { "" };
            println!("  {}. [{}] {} {}{}", i + 1, collection, rel_marker, truncated, fp_marker);
        }
    }

    if verbose {
        println!();
    }

    // Calculate nDCG@K
    let ndcg_5 = calculate_ndcg(&relevances, 5);
    let ndcg_10 = calculate_ndcg(&relevances, 10);

    // Calculate Precision@5 (count results with any relevance > 0)
    let relevant_in_5 = relevances.iter().take(5).filter(|&&r| r > 0.0).count();
    let precision_5 = relevant_in_5 as f32 / 5.0;

    // MRR
    let mrr = first_relevant_rank.map(|r| 1.0 / r as f32).unwrap_or(0.0);

    // False positive rate
    let fp_rate = if results.is_empty() { 0.0 } else { false_positives as f32 / results.len() as f32 };

    // Diversity (unique collections / results)
    let diversity = if results.is_empty() { 0.0 } else { collections.len() as f32 / results.len().min(5) as f32 };

    // Pass criteria: nDCG@5 >= 0.5 AND FP% <= 20%
    let pass = ndcg_5 >= 0.5 && fp_rate <= 0.2;

    Ok(TestResult {
        name: tc.name.to_string(),
        ndcg_5,
        ndcg_10,
        precision_5,
        mrr,
        false_positive_rate: fp_rate,
        diversity,
        pass,
    })
}

/// Calculate nDCG@K (Normalized Discounted Cumulative Gain)
///
/// DCG = sum(rel_i / log2(i + 1)) for i in 1..K
/// nDCG = DCG / IDCG where IDCG is DCG with perfect ranking
fn calculate_ndcg(relevances: &[f32], k: usize) -> f32 {
    let k = k.min(relevances.len());
    if k == 0 {
        return 0.0;
    }

    // DCG: sum of relevance / log2(rank + 1)
    let dcg: f32 = relevances.iter()
        .take(k)
        .enumerate()
        .map(|(i, &rel)| rel / (i as f32 + 2.0).log2())
        .sum();

    // IDCG: DCG with relevances sorted descending (ideal ranking)
    let mut sorted_rel = relevances.to_vec();
    sorted_rel.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));

    let idcg: f32 = sorted_rel.iter()
        .take(k)
        .enumerate()
        .map(|(i, &rel)| rel / (i as f32 + 2.0).log2())
        .sum();

    if idcg == 0.0 {
        0.0
    } else {
        dcg / idcg
    }
}

fn truncate_name(s: &str, max_len: usize) -> String {
    if s.len() <= max_len {
        format!("{:width$}", s, width = max_len)
    } else {
        format!("{}...", &s[..max_len - 3])
    }
}
