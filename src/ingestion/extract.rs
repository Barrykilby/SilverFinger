//! Entity and metadata extraction from observations

use serde::{Deserialize, Serialize};

/// Known project names in the ecosystem (cinematic universe)
pub const KNOWN_PROJECTS: &[&str] = &[
    // Core pipeline
    "miyagi", "liam", "indy", "neo", "bruce", "johnny", "coulson",
    // Infrastructure
    "freetime", "putioarr", "leisurehub",
    // Archived/precursor
    "kestral", "nest", "tangleml",
    // Other
    "claude", "anthropic",
];

/// Infrastructure/platform keywords
const INFRA_KEYWORDS: &[&str] = &[
    "docker", "kubernetes", "k8s", "truenas", "ubuntu", "linux", "systemd",
    "traefik", "caddy", "nginx", "postgres", "postgresql", "redis", "duckdb",
    "gpu", "cuda", "onnx", "container", "deployment", "infrastructure",
];

/// Extracted entities from text
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExtractedEntities {
    pub file_paths: Vec<String>,
    pub function_names: Vec<String>,
    pub error_types: Vec<String>,
    pub urls: Vec<String>,
    pub tags: Vec<String>,
    pub projects: Vec<String>,
    pub is_infrastructure: bool,
    pub is_multi_project: bool,
}

/// Extract entities from text content
pub fn extract_entities(text: &str) -> ExtractedEntities {
    let mut entities = ExtractedEntities::default();
    let text_lower = text.to_lowercase();

    // Extract file paths (simple heuristic)
    for word in text.split_whitespace() {
        let word = word.trim_matches(|c: char| !c.is_alphanumeric() && c != '/' && c != '.' && c != '_' && c != '-');

        // File paths
        if looks_like_path(word) {
            entities.file_paths.push(word.to_string());
        }

        // URLs
        if word.starts_with("http://") || word.starts_with("https://") {
            entities.urls.push(word.to_string());
        }
    }

    // Extract function names (CamelCase or snake_case followed by ())
    for word in text.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '(' && c != ')') {
        if word.ends_with("()") || word.ends_with("(") {
            let name = word.trim_end_matches(|c| c == '(' || c == ')');
            if !name.is_empty() && (is_snake_case(name) || is_camel_case(name)) {
                entities.function_names.push(name.to_string());
            }
        }
    }

    // Extract error types
    for line in text.lines() {
        let line_lower = line.to_lowercase();
        if line_lower.contains("error") || line_lower.contains("exception") || line_lower.contains("failed") {
            // Extract the first significant part
            if let Some(error) = extract_error_type(line) {
                entities.error_types.push(error);
            }
        }
    }

    // Extract hashtags as tags
    for word in text.split_whitespace() {
        if word.starts_with('#') && word.len() > 1 {
            let tag = word.trim_start_matches('#').to_lowercase();
            if !tag.is_empty() && tag.chars().all(|c| c.is_alphanumeric() || c == '_') {
                entities.tags.push(tag);
            }
        }
    }

    // Extract known project names
    for project in KNOWN_PROJECTS {
        if text_lower.contains(project) {
            entities.projects.push(project.to_string());
        }
    }
    entities.is_multi_project = entities.projects.len() > 1;

    // Check for infrastructure content
    entities.is_infrastructure = INFRA_KEYWORDS.iter().any(|kw| text_lower.contains(kw));

    // Deduplicate
    entities.file_paths.sort();
    entities.file_paths.dedup();
    entities.function_names.sort();
    entities.function_names.dedup();
    entities.error_types.sort();
    entities.error_types.dedup();
    entities.urls.sort();
    entities.urls.dedup();
    entities.tags.sort();
    entities.tags.dedup();
    entities.projects.sort();
    entities.projects.dedup();

    entities
}

fn looks_like_path(s: &str) -> bool {
    // Must contain at least one path separator and a file extension
    let has_separator = s.contains('/') || s.contains('\\');
    let has_extension = s.rfind('.').map(|i| i > 0 && i < s.len() - 1).unwrap_or(false);

    // Common code file extensions
    let code_extensions = [
        ".rs", ".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".java",
        ".c", ".cpp", ".h", ".hpp", ".rb", ".sh", ".sql", ".json",
        ".yaml", ".yml", ".toml", ".md", ".txt", ".html", ".css",
    ];

    if has_separator && has_extension {
        return true;
    }

    // Even without separator, recognize common file patterns
    if has_extension {
        for ext in code_extensions {
            if s.ends_with(ext) {
                return true;
            }
        }
    }

    false
}

fn is_snake_case(s: &str) -> bool {
    !s.is_empty()
        && s.chars().all(|c| c.is_lowercase() || c.is_numeric() || c == '_')
        && s.contains('_')
}

fn is_camel_case(s: &str) -> bool {
    if s.is_empty() {
        return false;
    }

    let has_upper = s.chars().any(|c| c.is_uppercase());
    let has_lower = s.chars().any(|c| c.is_lowercase());
    let no_underscore = !s.contains('_');

    has_upper && has_lower && no_underscore
}

fn extract_error_type(line: &str) -> Option<String> {
    // Look for common error patterns
    // "Error: something" -> "Error: something"
    // "SomeError" -> "SomeError"
    // "failed to do X" -> "failed to do X"

    let line = line.trim();

    // Truncate very long lines
    if line.len() > 100 {
        return Some(line[..100].to_string());
    }

    Some(line.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_file_paths() {
        let text = "Read the file src/main.rs and also check lib/utils.py";
        let entities = extract_entities(text);

        assert!(entities.file_paths.contains(&"src/main.rs".to_string()));
        assert!(entities.file_paths.contains(&"lib/utils.py".to_string()));
    }

    #[test]
    fn test_extract_function_names() {
        let text = "Call the function process_data() and also doSomething()";
        let entities = extract_entities(text);

        assert!(entities.function_names.contains(&"process_data".to_string()));
        assert!(entities.function_names.contains(&"doSomething".to_string()));
    }

    #[test]
    fn test_extract_urls() {
        let text = "Check https://example.com and http://test.org for more info";
        let entities = extract_entities(text);

        assert!(entities.urls.contains(&"https://example.com".to_string()));
        assert!(entities.urls.contains(&"http://test.org".to_string()));
    }

    #[test]
    fn test_extract_tags() {
        let text = "This is about #rust and #memory_management";
        let entities = extract_entities(text);

        assert!(entities.tags.contains(&"rust".to_string()));
        assert!(entities.tags.contains(&"memory_management".to_string()));
    }

    #[test]
    fn test_looks_like_path() {
        assert!(looks_like_path("src/main.rs"));
        assert!(looks_like_path("lib/utils.py"));
        assert!(looks_like_path("Cargo.toml"));
        assert!(!looks_like_path("hello"));
        assert!(!looks_like_path(""));
    }
}
