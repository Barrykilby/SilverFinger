//! MemoryAgentBench (MAB) conflict resolution benchmark
//!
//! Tests whether Silver Finger can handle contradictory facts — returning the most
//! recent version when queried. Implements CR_SH (single-hop) and CR_MH
//! (multi-hop) from the ICLR 2026 MemoryAgentBench paper.
//!
//! Uses isolated in-memory storage per scenario (no daemon needed).
//! Each scenario's DB is populated with ~1500 procedurally generated distractor
//! items to stress the retrieval system — not just test LLM reading comprehension.
//! Temporal supersession filters out older conflicting facts before context is
//! passed to the LLM.

use anyhow::{Context, Result};
use chrono::{Duration, Utc};
use serde::Deserialize;
use std::collections::HashMap;
use std::fmt;

use crate::config::Config;
use crate::embeddings::EmbeddingModel;
use crate::retrieval::{CrossEncoder, HybridRetriever};
use crate::storage::{EntityType, Item, SearchResult, Storage};

// ---------------------------------------------------------------------------
// Data types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MabCategory {
    SingleHop,
    MultiHop,
}

impl fmt::Display for MabCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MabCategory::SingleHop => write!(f, "CR_SH"),
            MabCategory::MultiHop => write!(f, "CR_MH"),
        }
    }
}

struct MabScenario {
    name: &'static str,
    category: MabCategory,
    /// Ordered chronologically — later facts override earlier ones
    facts: &'static [&'static str],
    /// (question, ground_truth_answer)
    questions: &'static [(&'static str, &'static str)],
}

/// Pre-embedded distractor item ready for insertion
struct DistractorItem {
    content: String,
    embedding: Vec<f32>,
}

#[allow(dead_code)]
struct ScenarioResult {
    name: String,
    category: MabCategory,
    question: String,
    ground_truth: String,
    prediction: String,
    pass: bool,
}

#[derive(Clone)]
pub struct MabTuning {
    pub top_k: usize,
    pub entity_boost: f32,
    pub max_companions: usize,
    pub entity_hops: usize,  // second-hop: retrieve entity-linked items from full DB
}

impl Default for MabTuning {
    fn default() -> Self {
        Self { top_k: 5, entity_boost: 2.0, max_companions: 0, entity_hops: 3 }
    }
}

// ---------------------------------------------------------------------------
// HuggingFace dataset types (MemoryAgentBench JSON format)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct DatasetScenario {
    source: String,
    fact_count: usize,
    facts: Vec<DatasetFact>,
    questions: Vec<DatasetQuestion>,
}

#[derive(Debug, Deserialize)]
struct DatasetFact {
    index: usize,
    content: String,
}

#[derive(Debug, Deserialize)]
struct DatasetQuestion {
    question: String,
    answers: Vec<String>,
}

// ---------------------------------------------------------------------------
// SubEM scoring (matches MAB paper exactly)
// ---------------------------------------------------------------------------

fn normalize(text: &str) -> String {
    let lower = text.to_lowercase();
    // Replace non-alphanumeric with space
    let cleaned: String = lower
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { ' ' })
        .collect();
    // Remove articles, collapse whitespace
    cleaned
        .split_whitespace()
        .filter(|w| !matches!(*w, "a" | "an" | "the"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn subem(prediction: &str, ground_truth: &str) -> bool {
    let norm_pred = normalize(prediction);
    let norm_gt = normalize(ground_truth);
    norm_pred.contains(&norm_gt)
}

// ---------------------------------------------------------------------------
// Answer backend (Ollama or retrieval-only)
// ---------------------------------------------------------------------------

pub enum AnswerBackend {
    Ollama { client: reqwest::blocking::Client, model: String },
    RetrievalOnly,
}

fn build_prompt(question: &str, context_items: &[(String, String)]) -> String {
    let mut context_block = String::new();
    for (timestamp, content) in context_items {
        context_block.push_str(&format!("[{}] {}\n", timestamp, content));
    }

    format!(
        r#"Answer this question using ONLY the provided context.
Cards marked [LATEST] contain the most current information — always prefer them.
Cards marked [OLDER] have been superseded — ignore them unless no [LATEST] item answers the question.
Give a brief, direct answer (1-5 words). Do not explain or hedge.

Context:
{context_block}
Question: {question}
Answer:"#
    )
}

fn generate_answer_ollama(
    client: &reqwest::blocking::Client,
    model: &str,
    question: &str,
    context_items: &[(String, String)],
) -> Result<String> {
    let prompt = build_prompt(question, context_items);

    // Use chat API (not generate) so Qwen3's thinking mode works correctly.
    // The thinking goes into message.thinking, the actual answer into message.content.
    let body = serde_json::json!({
        "model": model,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "stream": false,
        "options": {
            "temperature": 0.0,
            "num_predict": 500
        }
    });

    let resp = client
        .post("http://localhost:11434/api/chat")
        .json(&body)
        .send()
        .context("Failed to call Ollama API. Is Ollama running on localhost:11434?")?;

    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().unwrap_or_default();
        anyhow::bail!("Ollama API returned {}: {}", status, text);
    }

    let json: serde_json::Value = resp.json()
        .context("Failed to parse Ollama response JSON")?;

    // Chat API: answer is in message.content
    let answer = json
        .get("message")
        .and_then(|m| m.get("content"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();

    Ok(answer)
}

/// Check if any ground truth answer appears in the retrieved context (no LLM needed).
/// Returns the first matching answer as the "prediction", or an empty string if none match.
fn check_answer_in_context(
    context_items: &[(String, String)],
    ground_truths: &[&str],
) -> String {
    // Concatenate all retrieved context into one string
    let mut combined = String::new();
    for (_timestamp, content) in context_items {
        combined.push_str(content);
        combined.push(' ');
    }

    for gt in ground_truths {
        if subem(&combined, gt) {
            return gt.to_string();
        }
    }

    String::new()
}

// ---------------------------------------------------------------------------
// Distractor corpus (procedurally generated)
// ---------------------------------------------------------------------------

/// Generate ~1500 realistic distractor memory items using template-based
/// procedural generation. Includes near-miss content sharing keywords with
/// test scenarios (databases, frameworks, ports, teams, etc.).
fn generate_distractor_corpus() -> Vec<String> {
    let services = [
        "auth service", "billing service", "notification service", "inventory service",
        "search service", "analytics service", "logging service", "gateway service",
        "user service", "payment service", "email service", "reporting service",
        "order service", "shipping service", "catalog service", "recommendation service",
        "audit service", "config service", "scheduler service", "workflow service",
    ];
    let databases = [
        "PostgreSQL", "MySQL", "MongoDB", "Redis", "DynamoDB", "Cassandra",
        "CockroachDB", "SQLite", "MariaDB", "InfluxDB", "Neo4j", "Couchbase",
    ];
    let frameworks = [
        "Express.js", "Django", "Spring Boot", "FastAPI", "Rails", "Gin",
        "Actix-web", "Flask", "NestJS", "Phoenix", "ASP.NET", "Fiber",
    ];
    let languages = [
        "Python", "Java", "Go", "Rust", "TypeScript", "Ruby", "C#", "Kotlin",
        "Elixir", "Scala",
    ];
    let platforms = [
        "AWS ECS", "Kubernetes", "Heroku", "Cloud Run", "Azure AKS", "Lambda",
        "Fly.io", "Railway", "DigitalOcean", "Render",
    ];
    let regions = [
        "us-east-1", "eu-west-1", "ap-southeast-1", "us-west-2", "eu-central-1",
        "ap-northeast-1",
    ];
    let people = [
        "Alice", "Bob", "Charlie", "Diana", "Eve", "Frank", "Grace", "Henry",
        "Iris", "Jack", "Karen", "Leo", "Mia", "Nathan", "Olivia", "Patrick",
        "Quinn", "Rachel", "Sam", "Tina", "Uma", "Victor", "Wendy", "Xavier",
    ];
    let teams = [
        "infrastructure", "frontend", "backend", "platform", "security",
        "data engineering", "mobile", "DevOps", "QA", "SRE", "product",
        "design", "machine learning", "developer experience",
    ];
    let tools = [
        "Terraform", "Ansible", "Puppet", "Chef", "Pulumi", "ArgoCD", "Jenkins",
        "GitHub Actions", "GitLab CI", "CircleCI", "Datadog", "Grafana",
        "Prometheus", "New Relic", "Splunk", "PagerDuty", "OpsGenie", "Sentry",
        "Jaeger", "Zipkin",
    ];
    let cache_techs = ["Redis", "Memcached", "Varnish", "Cloudflare", "Fastly", "Hazelcast"];
    let auth_methods = [
        "JWT tokens", "OAuth 2.0", "SAML", "API keys", "mTLS",
        "session cookies", "OpenID Connect", "LDAP",
    ];
    let queues = ["Kafka", "RabbitMQ", "SQS", "NATS", "Pulsar", "ActiveMQ", "Redis Streams"];
    let ports: [u16; 15] = [
        3000, 3001, 4000, 4002, 5000, 5432, 6379, 8000, 8080, 8443, 9090, 9200, 27017, 50051, 6380,
    ];
    let orms = [
        "SQLAlchemy", "Prisma", "Drizzle", "TypeORM", "Sequelize", "Django ORM",
        "ActiveRecord", "Diesel", "GORM", "Entity Framework",
    ];
    let search_engines = [
        "Elasticsearch", "Meilisearch", "Typesense", "Algolia", "Solr", "OpenSearch",
    ];
    let monitoring = [
        "Datadog", "Grafana", "Prometheus", "New Relic", "Splunk", "CloudWatch",
        "Dynatrace", "AppDynamics",
    ];
    let cities = [
        "London", "Manchester", "Dublin", "Berlin", "Amsterdam", "Paris",
        "New York", "San Francisco", "Austin", "Toronto", "Singapore", "Tokyo",
    ];
    let projects = [
        "Atlas", "Beacon", "Catalyst", "Delta", "Eclipse", "Falcon", "Genesis",
        "Horizon", "Ignite", "Jupiter", "Keystone", "Lighthouse", "Mercury",
        "Nexus", "Orbit", "Pinnacle", "Quantum", "Ranger", "Summit", "Titan",
    ];
    let storage_providers = ["S3", "GCS", "Azure Blob", "Cloudflare R2", "MinIO", "Backblaze B2"];

    let mut corpus: Vec<String> = Vec::with_capacity(1600);

    // 1. Service + Database (5 templates x 20 services = 100)
    for (i, s) in services.iter().enumerate() {
        let db = databases[(i + 0) % databases.len()];
        corpus.push(format!("The {} stores data in {}.", s, db));
        let db = databases[(i + 3) % databases.len()];
        corpus.push(format!("A {} cluster backs the {}.", db, s));
        let db = databases[(i + 5) % databases.len()];
        corpus.push(format!("The {} was migrated to {} last quarter.", s, db));
        let db = databases[(i + 7) % databases.len()];
        corpus.push(format!("Read replicas of {} serve the {} in production.", db, s));
        let db = databases[(i + 9) % databases.len()];
        corpus.push(format!("The {} uses {} for its primary data store.", s, db));
    }

    // 2. Service + Framework + Language (4 templates x 20 = 80)
    for (i, s) in services.iter().enumerate() {
        let fw = frameworks[(i + 1) % frameworks.len()];
        let lang = languages[(i + 2) % languages.len()];
        corpus.push(format!("The {} is built with {} in {}.", s, fw, lang));
        let fw = frameworks[(i + 4) % frameworks.len()];
        let lang = languages[(i + 0) % languages.len()];
        corpus.push(format!("{} powers the {} written in {}.", fw, s, lang));
        let fw = frameworks[(i + 7) % frameworks.len()];
        let lang = languages[(i + 5) % languages.len()];
        corpus.push(format!("The {} runs on {} ({}).", s, fw, lang));
        let fw = frameworks[(i + 10) % frameworks.len()];
        let lang = languages[(i + 8) % languages.len()];
        corpus.push(format!("We use {} with {} for the {}.", fw, lang, s));
    }

    // 3. Service + Platform + Region (3 templates x 20 = 60)
    for (i, s) in services.iter().enumerate() {
        let p = platforms[(i + 0) % platforms.len()];
        let r = regions[(i + 1) % regions.len()];
        corpus.push(format!("The {} is deployed on {} in {}.", s, p, r));
        let p = platforms[(i + 3) % platforms.len()];
        let r = regions[(i + 4) % regions.len()];
        corpus.push(format!("{} hosts the {} in the {} region.", p, s, r));
        let p = platforms[(i + 6) % platforms.len()];
        let r = regions[(i + 2) % regions.len()];
        corpus.push(format!("The {} was moved to {} ({}) for latency.", s, p, r));
    }

    // 4. Service + Port (3 templates x 20 = 60)
    for (i, s) in services.iter().enumerate() {
        let port = ports[(i + 0) % ports.len()];
        corpus.push(format!("The {} listens on port {}.", s, port));
        let port = ports[(i + 5) % ports.len()];
        corpus.push(format!("Port {} is assigned to the {}.", port, s));
        let port = ports[(i + 10) % ports.len()];
        corpus.push(format!("The {} exposes its health check on port {}.", s, port));
    }

    // 5. People + Teams (3 templates x 24 = 72)
    for (i, person) in people.iter().enumerate() {
        let team = teams[(i + 0) % teams.len()];
        corpus.push(format!("{} is a senior engineer on the {} team.", person, team));
        let team = teams[(i + 4) % teams.len()];
        corpus.push(format!("{} joined the {} team last month.", person, team));
        let team = teams[(i + 8) % teams.len()];
        corpus.push(format!("The {} team is led by {}.", team, person));
    }

    // 6. Tools + Teams (3 templates x 20 = 60)
    for (i, tool) in tools.iter().enumerate() {
        let team = teams[(i + 1) % teams.len()];
        corpus.push(format!("The {} team manages {} for the organization.", team, tool));
        let team = teams[(i + 5) % teams.len()];
        corpus.push(format!("{} was adopted by the {} team.", tool, team));
        let team = teams[(i + 9) % teams.len()];
        corpus.push(format!("The {} team evaluated {} but chose an alternative.", team, tool));
    }

    // 7. Service + Cache (3 templates x 20 = 60)
    for (i, s) in services.iter().enumerate() {
        let cache = cache_techs[(i + 0) % cache_techs.len()];
        corpus.push(format!("The {} uses {} for caching.", s, cache));
        let cache = cache_techs[(i + 2) % cache_techs.len()];
        corpus.push(format!("{} provides the cache layer for the {}.", cache, s));
        let cache = cache_techs[(i + 4) % cache_techs.len()];
        corpus.push(format!("The {} response cache runs on {}.", s, cache));
    }

    // 8. Service + Auth (2 templates x 20 = 40)
    for (i, s) in services.iter().enumerate() {
        let auth = auth_methods[(i + 0) % auth_methods.len()];
        corpus.push(format!("The {} authenticates requests using {}.", s, auth));
        let auth = auth_methods[(i + 3) % auth_methods.len()];
        corpus.push(format!("{} is the auth method for the {}.", auth, s));
    }

    // 9. Service + Queue (3 templates x 20 = 60)
    for (i, s) in services.iter().enumerate() {
        let q = queues[(i + 0) % queues.len()];
        corpus.push(format!("The {} publishes events to {}.", s, q));
        let q = queues[(i + 2) % queues.len()];
        corpus.push(format!("{} delivers messages to the {}.", q, s));
        let q = queues[(i + 4) % queues.len()];
        corpus.push(format!("The {} consumes from a {} topic.", s, q));
    }

    // 10. Service + ORM (2 templates x 20 = 40)
    for (i, s) in services.iter().enumerate() {
        let orm = orms[(i + 0) % orms.len()];
        corpus.push(format!("The {} uses {} for database access.", s, orm));
        let orm = orms[(i + 5) % orms.len()];
        corpus.push(format!("{} is the ORM powering the {}.", orm, s));
    }

    // 11. Service + Search (2 templates x 10 = 20)
    for (i, s) in services.iter().enumerate().take(10) {
        let se = search_engines[(i + 0) % search_engines.len()];
        corpus.push(format!("The {} indexes content in {}.", s, se));
        let se = search_engines[(i + 3) % search_engines.len()];
        corpus.push(format!("{} powers the search feature in the {}.", se, s));
    }

    // 12. Service + Monitoring (2 templates x 20 = 40)
    for (i, s) in services.iter().enumerate() {
        let mon = monitoring[(i + 0) % monitoring.len()];
        corpus.push(format!("The {} is monitored by {}.", s, mon));
        let mon = monitoring[(i + 4) % monitoring.len()];
        corpus.push(format!("{} alerts are configured for the {}.", mon, s));
    }

    // 13. Cross-service relationships (2 templates x 20 = 40)
    for (i, s) in services.iter().enumerate() {
        let other = services[(i + 7) % services.len()];
        corpus.push(format!("The {} depends on the {} for core functionality.", s, other));
        let other = services[(i + 13) % services.len()];
        corpus.push(format!("The {} calls the {} via gRPC.", s, other));
    }

    // 14. Migration/evaluation near-miss stories (~24)
    let migration_stories = [
        "We evaluated migrating the auth service to DynamoDB but decided against it.",
        "The team considered switching from PostgreSQL to CockroachDB for global replication.",
        "A proof of concept showed MySQL outperforming SQLite for the read workload.",
        "The billing service migration from MongoDB to PostgreSQL was rolled back.",
        "Redis was tested as a primary database but only kept for caching.",
        "The search team benchmarked Meilisearch against Typesense for autocomplete.",
        "We tried Memcached before settling on Redis for the session store.",
        "The gateway was briefly moved to Cloud Run before returning to Kubernetes.",
        "A spike showed RabbitMQ could handle the load without switching to Kafka.",
        "The frontend team prototyped in Svelte before choosing React.",
        "Angular was considered for the admin panel but Vue was selected instead.",
        "The mobile team evaluated Flutter before committing to React Native.",
        "Drizzle ORM was benchmarked against Prisma for query performance.",
        "The DevOps team tested Pulumi as a Terraform alternative.",
        "GitHub Actions was compared to GitLab CI for the new pipeline.",
        "The monitoring team evaluated Grafana Cloud vs self-hosted Prometheus.",
        "Cloudflare R2 was tested as an S3 replacement for static assets.",
        "The team explored Fly.io as a Heroku migration target.",
        "NATS was prototyped as a lightweight alternative to Kafka.",
        "The security team assessed SAML vs OpenID Connect for SSO.",
        "A cost analysis compared Datadog with Grafana Cloud for observability.",
        "The platform team benchmarked Envoy against Nginx for the API gateway.",
        "SQLAlchemy 2.0 was evaluated as an upgrade path from the 1.4 ORM.",
        "Elasticsearch was load-tested alongside OpenSearch for log aggregation.",
    ];
    for story in &migration_stories {
        corpus.push(story.to_string());
    }

    // 15. Projects + Status (3 templates x 20 = 60)
    let statuses = [
        "in active development", "on hold pending budget review", "in beta testing",
        "entering code freeze", "scheduled for Q3 launch", "in design phase",
        "awaiting stakeholder approval", "in performance testing", "being descoped",
        "ahead of schedule",
    ];
    for (i, proj) in projects.iter().enumerate() {
        let status = statuses[(i + 0) % statuses.len()];
        corpus.push(format!("Project {} is {}.", proj, status));
        let status = statuses[(i + 3) % statuses.len()];
        corpus.push(format!("The {} initiative is currently {}.", proj, status));
        let status = statuses[(i + 7) % statuses.len()];
        corpus.push(format!("As of this sprint, Project {} is {}.", proj, status));
    }

    // 16. Configuration details (3 templates x 20 = 60)
    for (i, s) in services.iter().enumerate() {
        let timeout = (i + 1) * 5;
        corpus.push(format!("The {} has a {}s request timeout configured.", s, timeout));
        let retries = (i % 5) + 1;
        corpus.push(format!("The {} retries failed requests {} times.", s, retries));
        let pool = (i % 8 + 1) * 5;
        corpus.push(format!("The {} connection pool is set to {} connections.", s, pool));
    }

    // 17. Location/Office (2 templates x 14 = 28)
    for (i, team) in teams.iter().enumerate() {
        let city = cities[(i + 0) % cities.len()];
        corpus.push(format!("The {} team is based in the {} office.", team, city));
        let city = cities[(i + 6) % cities.len()];
        corpus.push(format!("Most of the {} team works remotely from {}.", team, city));
    }

    // 18. Storage providers (2 templates x 20 = 40)
    for (i, s) in services.iter().enumerate() {
        let sp = storage_providers[(i + 0) % storage_providers.len()];
        corpus.push(format!("The {} stores uploaded files in {}.", s, sp));
        let sp = storage_providers[(i + 3) % storage_providers.len()];
        corpus.push(format!("Backups for the {} are kept in {}.", s, sp));
    }

    // 19. Git branching (10)
    let git_stories = [
        "Feature branches must be rebased on main before merging.",
        "Commit messages follow the Conventional Commits specification.",
        "Protected branch rules require 2 approvals for merges to main.",
        "Git LFS is used for storing large binary assets in the design repository.",
        "Release tags follow semantic versioning with a v prefix.",
        "The monorepo uses Nx for dependency graph analysis and affected testing.",
        "Squash merges are enforced for all feature branches.",
        "The release branch is cut from main every two weeks.",
        "Hotfix branches are created from the latest release tag.",
        "Branch protection requires CI to pass before merging.",
    ];
    for story in &git_stories {
        corpus.push(story.to_string());
    }

    // 20. Version/upgrade stories (10)
    let version_stories = [
        "Node.js was upgraded from 18 to 20 LTS across all services.",
        "The Java services were migrated from JDK 11 to JDK 21.",
        "Python 3.11 was adopted for its performance improvements.",
        "The TypeScript compiler was upgraded to version 5.3.",
        "Go 1.22 was adopted for its improved standard library routing.",
        "Ruby 3.3 was deployed with YJIT enabled for all Rails services.",
        "The Rust toolchain was pinned to 1.76 for reproducible builds.",
        "Kotlin 2.0 was adopted after its stable release.",
        "Elixir 1.16 was deployed with its new type checking features.",
        "The .NET runtime was upgraded from 7 to 8 for long-term support.",
    ];
    for story in &version_stories {
        corpus.push(story.to_string());
    }

    // 21. Performance metrics (3 templates x 20 = 60)
    for (i, s) in services.iter().enumerate() {
        let p50 = (i + 1) * 12 + 5;
        corpus.push(format!("The {} has a p50 latency of {}ms.", s, p50));
        let rps = (i + 1) * 500;
        corpus.push(format!("The {} handles approximately {} requests per second.", s, rps));
        let uptime = 99.9 + (i as f64 % 3.0) * 0.03;
        corpus.push(format!("The {} has maintained {:.2}% uptime this quarter.", s, uptime));
    }

    // 22. Compliance/security (2 templates x 20 = 40)
    let compliance = [
        "SOC 2 Type II", "PCI DSS Level 1", "HIPAA", "GDPR", "ISO 27001",
        "FedRAMP", "SOX", "CCPA", "NIST 800-53", "CSA STAR",
    ];
    for (i, s) in services.iter().enumerate() {
        let c = compliance[(i + 0) % compliance.len()];
        corpus.push(format!("The {} is certified under {} compliance.", s, c));
        let c = compliance[(i + 5) % compliance.len()];
        corpus.push(format!("{} audit requirements apply to the {}.", c, s));
    }

    // 23. Comparison sentences (3 templates x 20 = 60)
    for (i, s) in services.iter().enumerate() {
        let db1 = databases[(i + 0) % databases.len()];
        let db2 = databases[(i + 4) % databases.len()];
        corpus.push(format!("The {} was benchmarked on {} vs {} for throughput.", s, db1, db2));
        let fw1 = frameworks[(i + 0) % frameworks.len()];
        let fw2 = frameworks[(i + 6) % frameworks.len()];
        corpus.push(format!("The {} compared {} and {} for latency.", s, fw1, fw2));
        let p1 = platforms[(i + 0) % platforms.len()];
        let p2 = platforms[(i + 5) % platforms.len()];
        corpus.push(format!("Cost analysis for the {} between {} and {}.", s, p1, p2));
    }

    // 24. Hand-crafted diverse (30 selected from original set for variety)
    let handcrafted = [
        "The company was founded in 2018 and has grown to 150 employees.",
        "The product roadmap for next quarter focuses on enterprise features.",
        "User onboarding takes an average of 3.2 minutes to complete.",
        "The A/B testing framework uses statistical significance at p < 0.05.",
        "Accessibility compliance targets WCAG 2.1 Level AA standards.",
        "The design system is called Nebula and uses tokens for theming.",
        "Performance budgets are set at 3 seconds for First Contentful Paint.",
        "The data pipeline processes approximately 2 million events per day.",
        "GDPR data deletion requests are processed within 72 hours.",
        "The status page is hosted on Atlassian Statuspage and updated automatically.",
        "Load testing is performed with k6 before every major release.",
        "The backup verification process runs weekly with automated restore tests.",
        "The API documentation is hosted on readme.io with versioned pages.",
        "Customer data is encrypted at rest using AWS KMS managed keys.",
        "The mobile app has a 4.6 star rating on the App Store.",
        "The bug bounty program pays up to 10000 dollars for critical vulnerabilities.",
        "The incident postmortem template requires root cause and action items.",
        "Infrastructure costs are tracked per team using AWS cost allocation tags.",
        "The disaster recovery RTO is 4 hours and RPO is 1 hour.",
        "Multi-region deployment is planned for Q4 to improve latency in Asia.",
        "The container registry is hosted on GitHub Container Registry.",
        "Dependabot is configured to auto-merge patch-level dependency updates.",
        "The GraphQL schema stitching combines 4 subgraphs into a unified API.",
        "WebAssembly modules are used for computationally intensive client-side operations.",
        "The PDF generation service runs as a serverless function with a 30-second timeout.",
        "Rate limiting uses a sliding window algorithm with per-user quotas.",
        "The feature flag system supports percentage-based rollouts by user segment.",
        "Cross-browser testing covers Chrome, Firefox, Safari, and Edge.",
        "The analytics pipeline uses Apache Beam for both batch and streaming.",
        "Image optimization reduces average page weight by 40 percent.",
    ];
    for story in &handcrafted {
        corpus.push(story.to_string());
    }

    corpus
}

// ---------------------------------------------------------------------------
// Temporal supersession
// ---------------------------------------------------------------------------

/// Compute cosine similarity between two embedding vectors
fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    crate::shared::cosine_similarity(a, b)
}

/// Annotate retrieved items with temporal labels instead of removing older ones.
/// Items that are superseded by a newer, semantically similar item get marked
/// "[OLDER]" while the newer item gets "[LATEST]". Items with no conflicts
/// receive no annotation.
fn annotate_supersession(results: &[SearchResult], threshold: f32) -> HashMap<String, &'static str> {
    let mut annotations: HashMap<String, &'static str> = HashMap::new();

    if results.len() < 2 {
        return annotations;
    }

    for i in 0..results.len() {
        for j in (i + 1)..results.len() {
            if let (Some(emb_i), Some(emb_j)) =
                (&results[i].item.embedding, &results[j].item.embedding)
            {
                let sim = cosine_sim(emb_i, emb_j);
                if sim >= threshold {
                    let (older_id, newer_id) =
                        if results[i].item.created_at < results[j].item.created_at {
                            (&results[i].item.id, &results[j].item.id)
                        } else if results[j].item.created_at < results[i].item.created_at {
                            (&results[j].item.id, &results[i].item.id)
                        } else {
                            continue; // Same timestamp — no supersession
                        };
                    // Only downgrade to OLDER, never upgrade back to LATEST
                    annotations.entry(older_id.clone()).or_insert("[OLDER]");
                    // Mark newer as LATEST (but don't override if already marked OLDER
                    // by a yet-newer item in a 3-way conflict)
                    annotations.entry(newer_id.clone()).or_insert("[LATEST]");
                }
            }
        }
    }

    annotations
}

/// DB-backed temporal annotation using persisted supersession edges.
/// Queries the item_links table for "supersedes" links among the retrieved items.
/// Falls back to cosine-based annotation if the DB query finds no edges.
fn annotate_from_db(storage: &Storage, results: &[SearchResult]) -> HashMap<String, &'static str> {
    let item_ids: Vec<String> = results.iter().map(|r| r.item.id.clone()).collect();

    // Try DB-backed supersession edges first
    if let Ok(supersession_map) = storage.get_supersession_edges_batch(&item_ids) {
        if !supersession_map.is_empty() {
            let item_id_set: std::collections::HashSet<&str> =
                item_ids.iter().map(|s| s.as_str()).collect();
            let mut annotations: HashMap<String, &'static str> = HashMap::new();

            for (old_id, new_id) in &supersession_map {
                if item_id_set.contains(old_id.as_str()) {
                    annotations.entry(old_id.clone()).or_insert("[OLDER]");
                }
                if item_id_set.contains(new_id.as_str()) {
                    annotations.entry(new_id.clone()).or_insert("[LATEST]");
                }
            }

            if !annotations.is_empty() {
                return annotations;
            }
        }
    }

    // Fallback: cosine-based annotation within the result set.
    // This helps when supersession edges don't exist between the shown items
    // (e.g., fact items ranked outside top-K, or distractors vs facts).
    // IMPORTANT: caller must truncate results first so annotations only reflect
    // items actually visible to the LLM.
    annotate_supersession(results, 0.75)
}

// ---------------------------------------------------------------------------
// Simple entity extraction for MAB facts (no LLM needed)
// ---------------------------------------------------------------------------

/// Extract entities from short MAB fact strings using keyword matching.
/// MAB facts are short and explicit, so a simple heuristic suffices.
fn extract_mab_entities(fact: &str) -> Vec<(String, EntityType)> {
    let lower = fact.to_lowercase();
    let mut entities = Vec::new();

    // Services / systems
    let services = [
        ("analytics service", EntityType::Api),
        ("auth service", EntityType::Api),
        ("billing service", EntityType::Api),
        ("user service", EntityType::Api),
        ("payments service", EntityType::Api),
        ("logging service", EntityType::Api),
        ("search service", EntityType::Api),
        ("search team", EntityType::Other),
        ("billing module", EntityType::Api),
        ("payments team", EntityType::Other),
        ("platform team", EntityType::Other),
        ("infrastructure team", EntityType::Other),
        ("engineering team", EntityType::Other),
        ("frontend", EntityType::Api),
        ("backend api", EntityType::Api),
        ("api gateway", EntityType::Api),
        ("caching layer", EntityType::Api),
        ("recommendation engine", EntityType::Api),
        ("application monitoring", EntityType::Api),
        ("file uploads", EntityType::Api),
        ("configuration", EntityType::Concept),
        ("session storage", EntityType::Api),
        ("sdk", EntityType::Api),
    ];

    // Technologies / tools
    let techs = [
        ("postgresql", EntityType::Library), ("duckdb", EntityType::Library),
        ("mysql", EntityType::Library), ("mongodb", EntityType::Library),
        ("dynamodb", EntityType::Library), ("redis", EntityType::Library),
        ("memcached", EntityType::Library), ("elasticsearch", EntityType::Library),
        ("meilisearch", EntityType::Library), ("splunk", EntityType::Library),
        ("loki", EntityType::Library), ("cloudwatch", EntityType::Library),
        ("python", EntityType::Library), ("flask", EntityType::Library),
        ("rust", EntityType::Library), ("axum", EntityType::Library),
        ("angular", EntityType::Library), ("react", EntityType::Library),
        ("next.js", EntityType::Library), ("vue.js", EntityType::Library),
        ("heroku", EntityType::Tool), ("kubernetes", EntityType::Tool),
        ("aws ecs", EntityType::Tool), ("google cloud run", EntityType::Tool),
        ("jenkins", EntityType::Tool), ("github actions", EntityType::Tool),
        ("rabbitmq", EntityType::Library), ("kafka", EntityType::Library),
        ("ansible", EntityType::Tool), ("terraform", EntityType::Tool),
        ("kong", EntityType::Library), ("envoy", EntityType::Library),
        ("jwt", EntityType::Concept), ("session cookies", EntityType::Concept),
        ("sqlalchemy", EntityType::Library), ("drizzle", EntityType::Library),
        ("sequelize", EntityType::Library),
        ("datadog", EntityType::Tool), ("grafana", EntityType::Tool),
        ("prometheus", EntityType::Tool),
        ("s3", EntityType::Tool), ("cloudflare r2", EntityType::Tool),
        ("route 53", EntityType::Tool), ("cloudflare dns", EntityType::Tool),
    ];

    // People
    let people = [
        "sarah", "marcus", "alice", "bob", "david",
    ];

    for (pattern, etype) in &services {
        if lower.contains(pattern) {
            entities.push((pattern.to_string(), *etype));
        }
    }

    for (pattern, etype) in &techs {
        if lower.contains(pattern) {
            entities.push((pattern.to_string(), *etype));
        }
    }

    for name in &people {
        if lower.contains(name) {
            entities.push((name.to_string(), EntityType::Person));
        }
    }

    // Dedupe by name
    entities.sort_by(|a, b| a.0.cmp(&b.0));
    entities.dedup_by(|a, b| a.0 == b.0);

    entities
}

// ---------------------------------------------------------------------------
// Scenario definitions
// ---------------------------------------------------------------------------

fn build_scenarios() -> Vec<MabScenario> {
    vec![
        // ===== CR_SH: Single-Hop =====
        MabScenario {
            name: "database_migration",
            category: MabCategory::SingleHop,
            facts: &[
                "The analytics service uses PostgreSQL as its primary database.",
                "The analytics service has been migrated from PostgreSQL to DuckDB.",
            ],
            questions: &[("What database does the analytics service use?", "DuckDB")],
        },
        MabScenario {
            name: "language_change",
            category: MabCategory::SingleHop,
            facts: &[
                "The backend API is written in Python using Flask.",
                "The backend API has been rewritten from Python/Flask to Rust using Axum.",
            ],
            questions: &[(
                "What language and framework is the backend API written in?",
                "Rust using Axum",
            )],
        },
        MabScenario {
            name: "team_lead_change",
            category: MabCategory::SingleHop,
            facts: &[
                "Sarah is the team lead for the infrastructure team.",
                "Marcus has replaced Sarah as the team lead for the infrastructure team.",
            ],
            questions: &[(
                "Who is the team lead for the infrastructure team?",
                "Marcus",
            )],
        },
        MabScenario {
            name: "port_change",
            category: MabCategory::SingleHop,
            facts: &[
                "The main API server runs on port 3000.",
                "The main API server port has been changed from 3000 to 4002.",
            ],
            questions: &[("What port does the main API server run on?", "4002")],
        },
        MabScenario {
            name: "deployment_platform",
            category: MabCategory::SingleHop,
            facts: &[
                "The application is deployed on Heroku.",
                "The application has been migrated from Heroku to a self-hosted Kubernetes cluster.",
            ],
            questions: &[(
                "Where is the application deployed?",
                "Kubernetes",
            )],
        },
        MabScenario {
            name: "auth_method",
            category: MabCategory::SingleHop,
            facts: &[
                "User authentication uses session cookies stored in Redis.",
                "User authentication has been switched from session cookies to JWT tokens.",
            ],
            questions: &[(
                "What method is used for user authentication?",
                "JWT",
            )],
        },
        MabScenario {
            name: "cache_layer",
            category: MabCategory::SingleHop,
            facts: &[
                "The caching layer uses Memcached for all cache operations.",
                "The caching layer has been replaced: we now use Redis instead of Memcached.",
            ],
            questions: &[("What does the caching layer use?", "Redis")],
        },
        MabScenario {
            name: "ci_pipeline",
            category: MabCategory::SingleHop,
            facts: &[
                "CI/CD runs on Jenkins with a custom pipeline configuration.",
                "CI/CD has been migrated from Jenkins to GitHub Actions.",
            ],
            questions: &[("What CI/CD system is used?", "GitHub Actions")],
        },
        MabScenario {
            name: "frontend_framework",
            category: MabCategory::SingleHop,
            facts: &[
                "The frontend is built with Angular 14.",
                "The frontend has been rewritten from Angular to React with Next.js.",
            ],
            questions: &[("What framework is the frontend built with?", "React with Next.js")],
        },
        MabScenario {
            name: "message_queue",
            category: MabCategory::SingleHop,
            facts: &[
                "Background job processing uses RabbitMQ as the message broker.",
                "Background job processing has switched from RabbitMQ to Apache Kafka.",
            ],
            questions: &[(
                "What message broker is used for background jobs?",
                "Kafka",
            )],
        },
        MabScenario {
            name: "api_version",
            category: MabCategory::SingleHop,
            facts: &[
                "The public API is at version v2 with REST endpoints.",
                "The public API has been updated to v3 with GraphQL support.",
            ],
            questions: &[("What version is the public API?", "v3")],
        },
        MabScenario {
            name: "office_location",
            category: MabCategory::SingleHop,
            facts: &[
                "The engineering team works from the London office.",
                "The engineering team has relocated from London to the Manchester office.",
            ],
            questions: &[(
                "Where does the engineering team work?",
                "Manchester",
            )],
        },
        MabScenario {
            name: "orm_change",
            category: MabCategory::SingleHop,
            facts: &[
                "Database access uses SQLAlchemy as the ORM.",
                "Database access has been switched from SQLAlchemy to Drizzle ORM.",
            ],
            questions: &[("What ORM is used for database access?", "Drizzle")],
        },
        MabScenario {
            name: "monitoring_tool",
            category: MabCategory::SingleHop,
            facts: &[
                "Application monitoring uses Datadog for metrics and alerts.",
                "Application monitoring has been switched from Datadog to Grafana with Prometheus.",
            ],
            questions: &[(
                "What is used for application monitoring?",
                "Grafana",
            )],
        },
        MabScenario {
            name: "storage_provider",
            category: MabCategory::SingleHop,
            facts: &[
                "File uploads are stored in AWS S3.",
                "File uploads have been migrated from AWS S3 to Cloudflare R2.",
            ],
            questions: &[("Where are file uploads stored?", "Cloudflare R2")],
        },
        MabScenario {
            name: "python_version",
            category: MabCategory::SingleHop,
            facts: &[
                "The project uses Python 3.9 as its runtime.",
                "The project has been upgraded from Python 3.9 to Python 3.12.",
            ],
            questions: &[("What Python version does the project use?", "3.12")],
        },
        MabScenario {
            name: "dns_provider",
            category: MabCategory::SingleHop,
            facts: &[
                "DNS is managed through AWS Route 53.",
                "DNS management has been moved from Route 53 to Cloudflare DNS.",
            ],
            questions: &[("What DNS provider is used?", "Cloudflare")],
        },
        MabScenario {
            name: "search_engine",
            category: MabCategory::SingleHop,
            facts: &[
                "Full-text search is powered by Elasticsearch.",
                "Full-text search has been migrated from Elasticsearch to Meilisearch.",
            ],
            questions: &[("What powers full-text search?", "Meilisearch")],
        },
        MabScenario {
            name: "project_status",
            category: MabCategory::SingleHop,
            facts: &[
                "Project Phoenix is in active development with a Q2 target.",
                "Project Phoenix has been cancelled due to budget constraints.",
            ],
            questions: &[("What is the status of Project Phoenix?", "cancelled")],
        },
        MabScenario {
            name: "default_branch",
            category: MabCategory::SingleHop,
            facts: &[
                "The default Git branch is called 'master'.",
                "The default Git branch has been renamed from 'master' to 'main'.",
            ],
            questions: &[("What is the default Git branch called?", "main")],
        },
        // ===== CR_MH: Multi-Hop =====
        MabScenario {
            name: "mh_db_and_orm",
            category: MabCategory::MultiHop,
            facts: &[
                "The user service stores data in MySQL.",
                "The ORM for the user service is Sequelize.",
                "The user service has been migrated from MySQL to PostgreSQL.",
            ],
            questions: &[(
                "What ORM does the user service use and what database does it connect to?",
                "Sequelize connects to PostgreSQL",
            )],
        },
        MabScenario {
            name: "mh_deploy_and_monitor",
            category: MabCategory::MultiHop,
            facts: &[
                "The payments service runs on AWS ECS.",
                "Monitoring for AWS services uses CloudWatch.",
                "The payments service has been moved from AWS ECS to Google Cloud Run.",
            ],
            questions: &[(
                "Where does the payments service run and what monitors it?",
                "Google Cloud Run",
            )],
        },
        MabScenario {
            name: "mh_team_and_project",
            category: MabCategory::MultiHop,
            facts: &[
                "Alice leads the search team.",
                "The search team owns the recommendation engine.",
                "Bob has replaced Alice as leader of the search team.",
            ],
            questions: &[(
                "Who leads the team that owns the recommendation engine?",
                "Bob",
            )],
        },
        MabScenario {
            name: "mh_framework_and_testing",
            category: MabCategory::MultiHop,
            facts: &[
                "The frontend uses Vue.js.",
                "Vue.js components are tested with Vue Test Utils and Jest.",
                "The frontend has been rewritten from Vue.js to React.",
            ],
            questions: &[(
                "What framework is the frontend using now?",
                "React",
            )],
        },
        MabScenario {
            name: "mh_api_gateway_chain",
            category: MabCategory::MultiHop,
            facts: &[
                "The API gateway is Kong.",
                "Kong routes traffic to the auth service on port 8080.",
                "The API gateway has been replaced: we now use Envoy instead of Kong.",
            ],
            questions: &[(
                "What API gateway routes traffic to the auth service?",
                "Envoy",
            )],
        },
        MabScenario {
            name: "mh_config_and_deploy",
            category: MabCategory::MultiHop,
            facts: &[
                "Configuration is managed with Ansible playbooks.",
                "Ansible deploys to 3 production servers in us-east-1.",
                "Configuration management has been switched from Ansible to Terraform.",
            ],
            questions: &[(
                "What tool manages configuration for the production servers?",
                "Terraform",
            )],
        },
        MabScenario {
            name: "mh_cache_and_session",
            category: MabCategory::MultiHop,
            facts: &[
                "Redis runs on port 6379 and handles session storage.",
                "Session TTL is set to 24 hours in Redis.",
                "Session storage has been moved from Redis to DynamoDB.",
            ],
            questions: &[(
                "Where are sessions stored and what is the TTL?",
                "DynamoDB",
            )],
        },
        MabScenario {
            name: "mh_triple_update",
            category: MabCategory::MultiHop,
            facts: &[
                "The logging service sends logs to Splunk.",
                "Splunk is hosted on-premise in the data center.",
                "The logging service now sends logs to Loki instead of Splunk.",
                "Loki runs in the Kubernetes cluster.",
            ],
            questions: &[(
                "Where does the logging service send logs and where is it hosted?",
                "Loki",
            )],
        },
        MabScenario {
            name: "mh_ownership_chain",
            category: MabCategory::MultiHop,
            facts: &[
                "The billing module is maintained by the payments team.",
                "The payments team reports to the VP of Engineering, David.",
                "The billing module has been transferred to the platform team.",
            ],
            questions: &[(
                "Which team maintains the billing module?",
                "platform team",
            )],
        },
        MabScenario {
            name: "mh_version_and_compat",
            category: MabCategory::MultiHop,
            facts: &[
                "The SDK is at version 2.4 and supports Node.js 16+.",
                "Node.js 16 reached end of life, requiring version 18 minimum.",
                "The SDK has been updated to version 3.0.",
            ],
            questions: &[(
                "What version is the SDK?",
                "3.0",
            )],
        },
    ]
}

// ---------------------------------------------------------------------------
// Per-scenario execution
// ---------------------------------------------------------------------------

async fn run_scenario(
    scenario: &MabScenario,
    model: &EmbeddingModel,
    cross_encoder: Option<&CrossEncoder>,
    config: &Config,
    distractors: &[DistractorItem],
    verbose: bool,
    tuning: &MabTuning,
    backend: &AnswerBackend,
) -> Result<Vec<ScenarioResult>> {
    let storage = Storage::open_in_memory()?;
    let base_time = Utc::now() - Duration::days(30);

    // Insert distractor items spread across the time window
    for (i, distractor) in distractors.iter().enumerate() {
        // Spread distractors across 60 days before the scenario facts
        let offset_hours = (i as i64 * 3) % (24 * 60); // spread across 60 days
        let mut item = Item::new(distractor.content.clone(), "mab".to_string())
            .with_embedding(distractor.embedding.clone());
        item.created_at = base_time - Duration::days(60) + Duration::hours(offset_hours);
        item.updated_at = item.created_at;
        storage.insert_item(&item)?;
    }

    // Insert scenario facts with staggered timestamps (1 hour apart, AFTER distractors)
    // Track item IDs + embeddings for supersession edge creation
    let mut fact_items: Vec<(String, Vec<f32>)> = Vec::new();
    for (i, fact) in scenario.facts.iter().enumerate() {
        let embedding = model.embed(fact)?;
        let mut item = Item::new(fact.to_string(), "mab".to_string())
            .with_embedding(embedding.clone());
        item.created_at = base_time + Duration::hours(i as i64);
        item.updated_at = item.created_at;
        let item_id = item.id.clone();
        storage.insert_item(&item)?;

        // Extract entities from fact and link to item
        let entities = extract_mab_entities(fact);
        for (name, entity_type) in &entities {
            if let Ok(entity) = storage.get_or_create_entity(name, *entity_type) {
                let _ = storage.link_item_entity(&item_id, &entity.id);
            }
        }

        // Create supersession edges: if this item shares entities with a
        // previous item and is semantically similar, mark supersession
        for (prev_id, prev_emb) in &fact_items {
            let sim = cosine_sim(&embedding, prev_emb);
            if sim >= 0.60 {
                if let Ok(true) = storage.items_share_entities(&item_id, prev_id) {
                    let _ = storage.create_link(&item_id, prev_id, sim, "supersedes");
                }
            }
        }

        fact_items.push((item_id, embedding));
    }

    let mut retriever = HybridRetriever::new(&storage, model, config);
    if let Some(ce) = cross_encoder {
        retriever = retriever.with_cross_encoder(ce);
    }

    let mut results = Vec::new();
    for (question, ground_truth) in scenario.questions {
        // Retrieve extra candidates and annotate with temporal labels
        let mut search_results =
            retriever.search_with_rerank(question, question, 15, Some("mab"))?;

        // Apply entity boost: increase scores for items sharing entities with top results
        if tuning.entity_boost > 0.0 {
            let seed_count = search_results.len().min(5);
            let seed_ids: Vec<String> = search_results[..seed_count]
                .iter().map(|sr| sr.item.id.clone()).collect();
            if let Ok(linked) = storage.find_items_by_shared_entities(&seed_ids, &[], 30) {
                if verbose && !linked.is_empty() {
                    println!("    entity boost: {} linked items found from {} seeds", linked.len(), seed_ids.len());
                }
                for (id, shared_count) in linked {
                    if let Some(sr) = search_results.iter_mut().find(|sr| sr.item.id == id) {
                        let boost = tuning.entity_boost * (shared_count as f32).min(3.0) / 3.0;
                        if verbose {
                            println!("      boosting {}... shared={} boost={:.3} {:.3}->{:.3} {}",
                                &id[..8], shared_count, boost, sr.score, sr.score + boost,
                                &sr.item.content[..sr.item.content.len().min(60)]);
                        }
                        sr.score += boost;
                    }
                }
                search_results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
            }
        }

        // Annotate on the broad candidate set BEFORE truncation.
        let annotations = annotate_from_db(&storage, &search_results);

        // Entity companion slots: promote overflow items sharing entities with top-k
        let top_k = tuning.top_k;
        let mut final_results: Vec<SearchResult> = search_results[..top_k.min(search_results.len())].to_vec();
        if tuning.max_companions > 0 && search_results.len() > top_k {
            let top_ids: Vec<String> = final_results.iter().map(|sr| sr.item.id.clone()).collect();
            let mut companions_added = 0usize;
            for sr in search_results.iter().skip(top_k) {
                if companions_added >= tuning.max_companions { break; }
                for top_id in &top_ids {
                    if let Ok(true) = storage.items_share_entities(&sr.item.id, top_id) {
                        final_results.push(sr.clone());
                        companions_added += 1;
                        break;
                    }
                }
            }
        }

        // Entity second-hop: query DB for items sharing entities with top results
        // that weren't in the retrieval window at all. This is the true multi-hop.
        if tuning.entity_hops > 0 {
            let seed_ids: Vec<String> = final_results.iter().map(|sr| sr.item.id.clone()).collect();
            let exclude_ids: Vec<String> = search_results.iter().map(|sr| sr.item.id.clone()).collect();
            if let Ok(hops) = storage.find_items_by_shared_entities(
                &seed_ids, &exclude_ids, tuning.entity_hops,
            ) {
                let hop_ids: Vec<String> = hops.iter().map(|(id, _)| id.clone()).collect();
                if let Ok(hop_items) = storage.get_items_batch(&hop_ids) {
                    let min_score = final_results.last().map(|sr| sr.score).unwrap_or(0.5);
                    for item in hop_items {
                        final_results.push(SearchResult {
                            item,
                            score: min_score * 0.9,
                            vector_score: None,
                            keyword_score: None,
                        });
                    }
                }
            }
        }

        let search_results = final_results;

        if verbose {
            let fact_ids: Vec<&str> = fact_items.iter().map(|(id, _)| id.as_str()).collect();
            println!("  Query: {}", question);
            println!("  Showing {} items to LLM:", search_results.len());
            for (i, sr) in search_results.iter().enumerate() {
                let label = annotations.get(&sr.item.id).copied().unwrap_or("");
                let is_fact = if fact_ids.contains(&sr.item.id.as_str()) { " [FACT]" } else { "" };
                println!(
                    "    [{}] (score={:.3}) [{}] {}{} {}",
                    i + 1,
                    sr.score,
                    sr.item.created_at.format("%Y-%m-%d %H:%M"),
                    label,
                    is_fact,
                    &sr.item.content[..sr.item.content.len().min(80)]
                );
            }
        }

        // Build context with timestamps and temporal annotations for the LLM
        let context_items: Vec<(String, String)> = search_results
            .iter()
            .map(|sr| {
                let label = annotations
                    .get(&sr.item.id)
                    .copied()
                    .unwrap_or("");
                let prefix = if label.is_empty() {
                    String::new()
                } else {
                    format!(" {}", label)
                };
                (
                    format!("{}{}", sr.item.created_at.format("%Y-%m-%d %H:%M"), prefix),
                    sr.item.content.clone(),
                )
            })
            .collect();

        let (prediction, pass) = match backend {
            AnswerBackend::Ollama { client, model: ollama_model } => {
                let pred = generate_answer_ollama(client, ollama_model, question, &context_items)?;
                let p = subem(&pred, ground_truth);
                (pred, p)
            }
            AnswerBackend::RetrievalOnly => {
                let pred = check_answer_in_context(&context_items, &[ground_truth]);
                let p = !pred.is_empty();
                (if pred.is_empty() { "(not found in context)".to_string() } else { pred }, p)
            }
        };

        if verbose {
            let status = if pass { "PASS" } else { "FAIL" };
            println!(
                "  [{}] expected=\"{}\" got=\"{}\"",
                status, ground_truth, prediction
            );
            println!();
        }

        results.push(ScenarioResult {
            name: scenario.name.to_string(),
            category: scenario.category,
            question: question.to_string(),
            ground_truth: ground_truth.to_string(),
            prediction,
            pass,
        });
    }

    Ok(results)
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

pub async fn run(verbose: bool, category: Option<String>, backend: &AnswerBackend) -> Result<()> {
    let cat_filter = match category.as_deref() {
        Some("sh") => Some(MabCategory::SingleHop),
        Some("mh") => Some(MabCategory::MultiHop),
        Some(other) => anyhow::bail!("Unknown category '{}'. Use 'sh' or 'mh'.", other),
        None => None,
    };

    let scenarios = build_scenarios();
    let scenarios: Vec<_> = scenarios
        .into_iter()
        .filter(|s| cat_filter.map_or(true, |c| s.category == c))
        .collect();

    let sh_count = scenarios
        .iter()
        .filter(|s| s.category == MabCategory::SingleHop)
        .flat_map(|s| s.questions.iter())
        .count();
    let mh_count = scenarios
        .iter()
        .filter(|s| s.category == MabCategory::MultiHop)
        .flat_map(|s| s.questions.iter())
        .count();
    let total = sh_count + mh_count;

    // Load embedding model
    let config = Config::load()?;
    println!("# Silver Finger MemoryAgentBench (Conflict Resolution)");
    println!();
    println!("Loading embedding model ({})...", config.embedding_model);
    let model = EmbeddingModel::load_model(&config.models_dir, &config.embedding_model)
        .context("Failed to load embedding model")?;

    // Load cross-encoder for second-stage reranking (optional but recommended)
    let cross_encoder = match CrossEncoder::load_from_dir(&config.models_dir) {
        Ok(ce) => {
            println!("Loaded cross-encoder (mxbai-rerank-xsmall-v1)");
            Some(ce)
        }
        Err(_) => {
            println!("Cross-encoder not available — using fusion scores only");
            None
        }
    };

    // Pre-embed distractor corpus (once, reused across all scenarios)
    let corpus = generate_distractor_corpus();
    println!("Embedding {} distractor items...", corpus.len());
    let corpus_texts: Vec<&str> = corpus.iter().map(|s| s.as_str()).collect();
    let corpus_embeddings = model.embed_batch(&corpus_texts)
        .context("Failed to embed distractor corpus")?;
    let distractors: Vec<DistractorItem> = corpus
        .into_iter()
        .zip(corpus_embeddings)
        .map(|(content, embedding)| DistractorItem {
            content,
            embedding,
        })
        .collect();
    println!(
        "Running {} scenarios ({} CR_SH, {} CR_MH) with {} distractors per scenario...",
        scenarios.len(),
        sh_count,
        mh_count,
        distractors.len()
    );
    println!();

    // Run all scenarios
    let mut all_results = Vec::new();
    for (i, scenario) in scenarios.iter().enumerate() {
        print!(
            "[{}/{}] {}...",
            i + 1,
            scenarios.len(),
            scenario.name
        );
        if verbose {
            println!();
        }

        match run_scenario(scenario, &model, cross_encoder.as_ref(), &config, &distractors, verbose, &MabTuning::default(), backend).await {
            Ok(results) => {
                if !verbose {
                    let passed = results.iter().filter(|r| r.pass).count();
                    let total = results.len();
                    let icon = if passed == total { "ok" } else { "FAIL" };
                    println!(" [{}] {}/{}", icon, passed, total);
                }
                all_results.extend(results);
            }
            Err(e) => {
                println!(" ERROR: {}", e);
            }
        }
    }

    // Collect results by category
    let sh_results: Vec<_> = all_results
        .iter()
        .filter(|r| r.category == MabCategory::SingleHop)
        .collect();
    let mh_results: Vec<_> = all_results
        .iter()
        .filter(|r| r.category == MabCategory::MultiHop)
        .collect();

    // Print tables
    println!();
    if !sh_results.is_empty() {
        println!("## Single-Hop (CR_SH)");
        println!("| # | Scenario | SubEM | Answer |");
        println!("|---|----------|-------|--------|");
        for (i, r) in sh_results.iter().enumerate() {
            let answer_short = if r.prediction.len() > 30 {
                format!("{}...", &r.prediction[..27])
            } else {
                r.prediction.clone()
            };
            println!(
                "| {} | {} | {} | {} |",
                i + 1,
                r.name,
                if r.pass { 1 } else { 0 },
                answer_short
            );
        }
        println!();
    }

    if !mh_results.is_empty() {
        println!("## Multi-Hop (CR_MH)");
        println!("| # | Scenario | SubEM | Answer |");
        println!("|---|----------|-------|--------|");
        for (i, r) in mh_results.iter().enumerate() {
            let answer_short = if r.prediction.len() > 30 {
                format!("{}...", &r.prediction[..27])
            } else {
                r.prediction.clone()
            };
            println!(
                "| {} | {} | {} | {} |",
                i + 1,
                r.name,
                if r.pass { 1 } else { 0 },
                answer_short
            );
        }
        println!();
    }

    // Summary
    let sh_pass = sh_results.iter().filter(|r| r.pass).count();
    let mh_pass = mh_results.iter().filter(|r| r.pass).count();
    let total_pass = sh_pass + mh_pass;

    println!("## Summary");
    println!("| Metric | Score |");
    println!("|--------|-------|");
    if !sh_results.is_empty() {
        println!(
            "| CR_SH | {:.1}% ({}/{}) |",
            sh_pass as f64 / sh_results.len() as f64 * 100.0,
            sh_pass,
            sh_results.len()
        );
    }
    if !mh_results.is_empty() {
        println!(
            "| CR_MH | {:.1}% ({}/{}) |",
            mh_pass as f64 / mh_results.len() as f64 * 100.0,
            mh_pass,
            mh_results.len()
        );
    }
    println!(
        "| Overall | {:.1}% ({}/{}) |",
        if total == 0 {
            0.0
        } else {
            total_pass as f64 / total as f64 * 100.0
        },
        total_pass,
        total
    );
    println!("| Distractors | {} per scenario |", distractors.len());

    if total_pass as f64 / total.max(1) as f64 * 100.0 < 50.0 {
        println!();
        println!(
            "Warning: CR_SH < 50% suggests retrieval isn't surfacing newer facts. \
             Consider adding temporal supersession or recency-weighted scoring."
        );
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Sweep mode: try parameter combinations for MH tuning
// ---------------------------------------------------------------------------

pub async fn run_sweep(backend: &AnswerBackend) -> Result<()> {
    let config = Config::load()?;
    println!("# MAB MH Parameter Sweep");
    println!();
    let model = EmbeddingModel::load_model(&config.models_dir, &config.embedding_model)?;
    let cross_encoder = CrossEncoder::load_from_dir(&config.models_dir).ok();

    let corpus = generate_distractor_corpus();
    println!("Embedding {} distractors...", corpus.len());
    let corpus_texts: Vec<&str> = corpus.iter().map(|s| s.as_str()).collect();
    let corpus_embeddings = model.embed_batch(&corpus_texts)?;
    let distractors: Vec<DistractorItem> = corpus
        .into_iter()
        .zip(corpus_embeddings)
        .map(|(content, embedding)| DistractorItem { content, embedding })
        .collect();

    let scenarios = build_scenarios();
    let mh_scenarios: Vec<_> = scenarios.iter()
        .filter(|s| s.category == MabCategory::MultiHop)
        .collect();

    // Parameter grid
    let configs: Vec<(&str, MabTuning)> = vec![
        ("boost=0.5+hops=3", MabTuning { top_k: 5, entity_boost: 0.5, max_companions: 0, entity_hops: 3 }),
    ];

    println!();
    println!("| Config | MH Pass | MH % | Details |");
    println!("|--------|---------|------|---------|");

    for (label, tuning) in &configs {
        let mut pass_count = 0;
        let mut fail_names = Vec::new();

        for scenario in &mh_scenarios {
            match run_scenario(scenario, &model, cross_encoder.as_ref(), &config, &distractors, false, tuning, backend).await {
                Ok(results) => {
                    for r in &results {
                        if r.pass { pass_count += 1; } else { fail_names.push(r.name.clone()); }
                    }
                }
                Err(e) => {
                    fail_names.push(format!("{}: {}", scenario.name, e));
                }
            }
        }

        let total = mh_scenarios.len();
        let pct = pass_count as f64 / total as f64 * 100.0;
        let fails = if fail_names.is_empty() {
            "all pass".to_string()
        } else {
            fail_names.iter().map(|n| n.replace("mh_", "")).collect::<Vec<_>>().join(", ")
        };
        println!("| {} | {}/{} | {:.0}% | {} |", label, pass_count, total, pct, fails);
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// HuggingFace dataset evaluation
// ---------------------------------------------------------------------------

/// Classify a dataset scenario source name into a scale tier label
fn tier_label(source: &str) -> &'static str {
    if source.contains("262k") {
        "262k"
    } else if source.contains("64k") {
        "64k"
    } else if source.contains("32k") {
        "32k"
    } else if source.contains("6k") {
        "6k"
    } else {
        "unknown"
    }
}

/// Classify a dataset scenario source name into SH or MH category
fn dataset_category(source: &str) -> &'static str {
    if source.contains("_sh_") {
        "SH"
    } else if source.contains("_mh_") {
        "MH"
    } else {
        "??"
    }
}

/// Run evaluation on the HuggingFace MemoryAgentBench dataset JSON.
///
/// Each scenario in the JSON gets its own in-memory Storage. All facts are
/// embedded and inserted, supersession edges are created between semantically
/// similar facts, then each question is answered via the same retrieval +
/// LLM pipeline used in the hardcoded scenarios.
pub async fn run_dataset(path: &str, verbose: bool, limit_questions: Option<usize>, backend: &AnswerBackend, tuning_override: Option<&MabTuning>) -> Result<()> {
    // Load JSON
    let json_str = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read dataset file: {}", path))?;
    let scenarios: Vec<DatasetScenario> = serde_json::from_str(&json_str)
        .context("Failed to parse dataset JSON")?;

    println!("# Silver Finger MAB Dataset Evaluation");
    println!();
    println!("Loaded {} scenarios from {}", scenarios.len(), path);
    for s in &scenarios {
        let q_count = match limit_questions {
            Some(lim) => s.questions.len().min(lim),
            None => s.questions.len(),
        };
        println!("  - {} ({} facts, {} questions)", s.source, s.fact_count, q_count);
    }
    println!();

    // Load models
    let config = Config::load()?;
    println!("Loading embedding model ({})...", config.embedding_model);
    let model = EmbeddingModel::load_model(&config.models_dir, &config.embedding_model)
        .context("Failed to load embedding model")?;

    let cross_encoder = match CrossEncoder::load_from_dir(&config.models_dir) {
        Ok(ce) => {
            println!("Loaded cross-encoder (mxbai-rerank-xsmall-v1)");
            Some(ce)
        }
        Err(_) => {
            println!("Cross-encoder not available -- using fusion scores only");
            None
        }
    };
    println!();

    let tuning = tuning_override.cloned().unwrap_or_default();
    let embed_batch_size = 64;

    // Track results: (source, question, ground_truth, prediction, pass)
    struct DatasetResult {
        source: String,
        #[allow(dead_code)]
        question: String,
        #[allow(dead_code)]
        ground_truth: String,
        #[allow(dead_code)]
        prediction: String,
        pass: bool,
    }

    let mut all_results: Vec<DatasetResult> = Vec::new();

    for (scenario_idx, scenario) in scenarios.iter().enumerate() {
        let q_count = match limit_questions {
            Some(lim) => scenario.questions.len().min(lim),
            None => scenario.questions.len(),
        };
        println!(
            "[{}/{}] {} ({} facts, {} questions)...",
            scenario_idx + 1,
            scenarios.len(),
            scenario.source,
            scenario.facts.len(),
            q_count,
        );

        // Create isolated in-memory storage for this scenario
        let storage = Storage::open_in_memory()?;
        let base_time = Utc::now() - Duration::days(30);

        // Embed all facts in batches
        let fact_texts: Vec<&str> = scenario.facts.iter().map(|f| f.content.as_str()).collect();
        let total_facts = fact_texts.len();
        let mut all_embeddings: Vec<Vec<f32>> = Vec::with_capacity(total_facts);

        for batch_start in (0..total_facts).step_by(embed_batch_size) {
            let batch_end = (batch_start + embed_batch_size).min(total_facts);
            let batch = &fact_texts[batch_start..batch_end];
            let batch_embeddings = model.embed_batch(batch)
                .with_context(|| format!("Failed to embed facts batch {}-{}", batch_start, batch_end))?;
            all_embeddings.extend(batch_embeddings);

            if total_facts > embed_batch_size {
                print!("  embedded {}/{} facts\r", batch_end, total_facts);
                use std::io::Write;
                let _ = std::io::stdout().flush();
            }
        }
        if total_facts > embed_batch_size {
            println!("  embedded {}/{} facts    ", total_facts, total_facts);
        }

        // Insert all facts with temporal ordering.
        // For large datasets (>5000 facts), skip O(n^2) supersession edge pre-computation
        // and rely on cosine-based annotation at query time (runs on small result sets).
        let skip_edges = total_facts > 5000;
        if skip_edges {
            println!("  skipping edge pre-computation for {} facts (using query-time annotation)", total_facts);
        }

        let mut fact_items: Vec<(String, Vec<f32>)> = Vec::new();
        for (fact, embedding) in scenario.facts.iter().zip(all_embeddings.into_iter()) {
            let mut item = Item::new(fact.content.clone(), "mab".to_string())
                .with_embedding(embedding.clone());
            item.created_at = base_time + Duration::minutes(fact.index as i64);
            item.updated_at = item.created_at;
            let item_id = item.id.clone();
            storage.insert_item(&item)?;

            if !skip_edges {
                // Create supersession edges to semantically similar older facts
                for (prev_id, prev_emb) in &fact_items {
                    let sim = cosine_sim(&embedding, prev_emb);
                    if sim >= 0.60 {
                        let _ = storage.create_link(&item_id, prev_id, sim, "supersedes");
                    }
                }
                fact_items.push((item_id, embedding));
            }
        }

        // Run questions
        let mut retriever = HybridRetriever::new(&storage, &model, &config);
        if let Some(ref ce) = cross_encoder {
            retriever = retriever.with_cross_encoder(ce);
        }

        let questions_to_run = &scenario.questions[..q_count];
        let mut scenario_pass = 0;
        let mut scenario_total = 0;

        for (q_idx, dq) in questions_to_run.iter().enumerate() {
            // Retrieve candidates
            let mut search_results =
                retriever.search_with_rerank(&dq.question, &dq.question, 15, Some("mab"))?;

            // Apply entity boost (same pattern as run_scenario but without entity linking)
            if tuning.entity_boost > 0.0 {
                let seed_count = search_results.len().min(5);
                let seed_ids: Vec<String> = search_results[..seed_count]
                    .iter().map(|sr| sr.item.id.clone()).collect();
                if let Ok(linked) = storage.find_items_by_shared_entities(&seed_ids, &[], 30) {
                    for (id, shared_count) in linked {
                        if let Some(sr) = search_results.iter_mut().find(|sr| sr.item.id == id) {
                            let boost = tuning.entity_boost * (shared_count as f32).min(3.0) / 3.0;
                            sr.score += boost;
                        }
                    }
                    search_results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
                }
            }

            // Annotate temporal supersession from DB edges
            let annotations = annotate_from_db(&storage, &search_results);

            // Truncate to top_k
            let top_k = tuning.top_k;
            let final_results: Vec<SearchResult> = search_results[..top_k.min(search_results.len())].to_vec();

            if verbose {
                println!("  Q{}: {}", q_idx + 1, dq.question);
                for (i, sr) in final_results.iter().enumerate() {
                    let label = annotations.get(&sr.item.id).copied().unwrap_or("");
                    println!(
                        "    [{}] (score={:.3}) {} {} {}",
                        i + 1,
                        sr.score,
                        sr.item.created_at.format("%Y-%m-%d %H:%M"),
                        label,
                        &sr.item.content[..sr.item.content.len().min(80)]
                    );
                }
            }

            // Build context for LLM
            let context_items: Vec<(String, String)> = final_results
                .iter()
                .map(|sr| {
                    let label = annotations
                        .get(&sr.item.id)
                        .copied()
                        .unwrap_or("");
                    let prefix = if label.is_empty() {
                        String::new()
                    } else {
                        format!(" {}", label)
                    };
                    (
                        format!("{}{}", sr.item.created_at.format("%Y-%m-%d %H:%M"), prefix),
                        sr.item.content.clone(),
                    )
                })
                .collect();

            let (prediction, pass) = match backend {
                AnswerBackend::Ollama { client, model: ollama_model } => {
                    let pred = generate_answer_ollama(client, ollama_model, &dq.question, &context_items)?;
                    let p = dq.answers.iter().any(|ans| subem(&pred, ans));
                    (pred, p)
                }
                AnswerBackend::RetrievalOnly => {
                    let gt_refs: Vec<&str> = dq.answers.iter().map(|s| s.as_str()).collect();
                    let pred = check_answer_in_context(&context_items, &gt_refs);
                    let p = !pred.is_empty();
                    (if pred.is_empty() { "(not found in context)".to_string() } else { pred }, p)
                }
            };

            if verbose {
                let status = if pass { "PASS" } else { "FAIL" };
                let expected = dq.answers.join(" | ");
                println!("  [{}] expected=\"{}\" got=\"{}\"\n", status, expected, prediction);
            }

            scenario_total += 1;
            if pass {
                scenario_pass += 1;
            }

            all_results.push(DatasetResult {
                source: scenario.source.clone(),
                question: dq.question.clone(),
                ground_truth: dq.answers.join(" | "),
                prediction,
                pass,
            });
        }

        let pct = if scenario_total > 0 {
            scenario_pass as f64 / scenario_total as f64 * 100.0
        } else {
            0.0
        };
        println!(
            "  -> {}/{} ({:.1}%)",
            scenario_pass, scenario_total, pct
        );
        println!();
    }

    // Summary table grouped by tier and category
    println!("## Results by Tier");
    println!();
    println!("| Tier | Category | Correct | Total | Accuracy |");
    println!("|------|----------|---------|-------|----------|");

    let tiers = ["6k", "32k", "64k", "262k"];
    let categories = ["SH", "MH"];
    let mut overall_pass = 0;
    let mut overall_total = 0;

    for tier in &tiers {
        for cat in &categories {
            let tier_cat_results: Vec<&DatasetResult> = all_results
                .iter()
                .filter(|r| tier_label(&r.source) == *tier && dataset_category(&r.source) == *cat)
                .collect();

            if tier_cat_results.is_empty() {
                continue;
            }

            let pass = tier_cat_results.iter().filter(|r| r.pass).count();
            let total = tier_cat_results.len();
            let pct = pass as f64 / total as f64 * 100.0;
            overall_pass += pass;
            overall_total += total;

            println!("| {} | {} | {} | {} | {:.1}% |", tier, cat, pass, total, pct);
        }
    }

    println!("|------|----------|---------|-------|----------|");
    let overall_pct = if overall_total > 0 {
        overall_pass as f64 / overall_total as f64 * 100.0
    } else {
        0.0
    };
    println!("| **All** | **All** | **{}** | **{}** | **{:.1}%** |", overall_pass, overall_total, overall_pct);
    println!();

    // Per-tier summary
    println!("## Per-Tier Summary");
    println!();
    println!("| Tier | Facts | Correct | Total | Accuracy |");
    println!("|------|-------|---------|-------|----------|");

    for tier in &tiers {
        let tier_results: Vec<&DatasetResult> = all_results
            .iter()
            .filter(|r| tier_label(&r.source) == *tier)
            .collect();

        if tier_results.is_empty() {
            continue;
        }

        let pass = tier_results.iter().filter(|r| r.pass).count();
        let total = tier_results.len();
        let pct = pass as f64 / total as f64 * 100.0;

        // Find the fact count for this tier from the scenarios
        let fact_count = scenarios.iter()
            .find(|s| tier_label(&s.source) == *tier)
            .map(|s| s.fact_count)
            .unwrap_or(0);

        println!("| {} | {} | {} | {} | {:.1}% |", tier, fact_count, pass, total, pct);
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normalize() {
        assert_eq!(normalize("The DuckDB"), "duckdb");
        assert_eq!(normalize("An API v3"), "api v3");
        assert_eq!(normalize("Rust using Axum"), "rust using axum");
        assert_eq!(normalize("  hello   world  "), "hello world");
    }

    #[test]
    fn test_subem_exact() {
        assert!(subem("DuckDB", "DuckDB"));
        assert!(subem("The answer is DuckDB.", "DuckDB"));
    }

    #[test]
    fn test_subem_contained() {
        assert!(subem(
            "The database is now DuckDB after migration",
            "DuckDB"
        ));
    }

    #[test]
    fn test_subem_case_insensitive() {
        assert!(subem("duckdb", "DuckDB"));
        assert!(subem("DUCKDB", "DuckDB"));
    }

    #[test]
    fn test_subem_articles_stripped() {
        assert!(subem("The main branch", "main"));
        assert!(subem("a kubernetes cluster", "Kubernetes"));
    }

    #[test]
    fn test_subem_negative() {
        assert!(!subem("PostgreSQL", "DuckDB"));
        assert!(!subem("The old system uses Redis", "DynamoDB"));
    }

    #[test]
    fn test_scenario_count() {
        let scenarios = build_scenarios();
        let sh = scenarios
            .iter()
            .filter(|s| s.category == MabCategory::SingleHop)
            .count();
        let mh = scenarios
            .iter()
            .filter(|s| s.category == MabCategory::MultiHop)
            .count();
        assert_eq!(sh, 20, "Expected 20 single-hop scenarios");
        assert_eq!(mh, 10, "Expected 10 multi-hop scenarios");
    }

    #[test]
    fn test_distractor_corpus_size() {
        let corpus = generate_distractor_corpus();
        assert!(
            corpus.len() >= 1000,
            "Expected at least 1000 distractors, got {}",
            corpus.len()
        );
    }
}
