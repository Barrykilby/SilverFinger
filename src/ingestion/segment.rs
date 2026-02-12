//! Text segmentation for chunking content

/// Segment text into chunks of approximately the given size
pub fn segment_text(text: &str, max_chunk_size: usize) -> Vec<String> {
    if text.len() <= max_chunk_size {
        return vec![text.to_string()];
    }

    let mut chunks = Vec::new();
    let mut current_chunk = String::new();

    // Split by paragraphs first
    for paragraph in text.split("\n\n") {
        let paragraph = paragraph.trim();
        if paragraph.is_empty() {
            continue;
        }

        // If adding this paragraph would exceed the limit
        if current_chunk.len() + paragraph.len() + 2 > max_chunk_size {
            // Save current chunk if not empty
            if !current_chunk.is_empty() {
                chunks.push(current_chunk.trim().to_string());
                current_chunk = String::new();
            }

            // If paragraph itself is too long, split by sentences
            if paragraph.len() > max_chunk_size {
                for sentence_chunk in split_long_text(paragraph, max_chunk_size) {
                    chunks.push(sentence_chunk);
                }
            } else {
                current_chunk = paragraph.to_string();
            }
        } else {
            if !current_chunk.is_empty() {
                current_chunk.push_str("\n\n");
            }
            current_chunk.push_str(paragraph);
        }
    }

    // Don't forget the last chunk
    if !current_chunk.is_empty() {
        chunks.push(current_chunk.trim().to_string());
    }

    chunks
}

/// Split long text by sentences or words
fn split_long_text(text: &str, max_size: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut current = String::new();

    // Try to split by sentences
    for sentence in split_sentences(text) {
        if current.len() + sentence.len() + 1 > max_size {
            if !current.is_empty() {
                chunks.push(current.trim().to_string());
                current = String::new();
            }

            // If sentence itself is too long, split by words
            if sentence.len() > max_size {
                for word_chunk in split_by_words(&sentence, max_size) {
                    chunks.push(word_chunk);
                }
            } else {
                current = sentence;
            }
        } else {
            if !current.is_empty() {
                current.push(' ');
            }
            current.push_str(&sentence);
        }
    }

    if !current.is_empty() {
        chunks.push(current.trim().to_string());
    }

    chunks
}

/// Split text into sentences (simple heuristic)
fn split_sentences(text: &str) -> Vec<String> {
    let mut sentences = Vec::new();
    let mut current = String::new();

    for c in text.chars() {
        current.push(c);

        // End of sentence markers
        if (c == '.' || c == '!' || c == '?') && current.len() > 1 {
            sentences.push(current.trim().to_string());
            current = String::new();
        }
    }

    if !current.is_empty() {
        sentences.push(current.trim().to_string());
    }

    sentences
}

/// Split text by words
fn split_by_words(text: &str, max_size: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut current = String::new();

    for word in text.split_whitespace() {
        if current.len() + word.len() + 1 > max_size {
            if !current.is_empty() {
                chunks.push(current.trim().to_string());
            }
            current = word.to_string();
        } else {
            if !current.is_empty() {
                current.push(' ');
            }
            current.push_str(word);
        }
    }

    if !current.is_empty() {
        chunks.push(current.trim().to_string());
    }

    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_segment_short_text() {
        let text = "Short text.";
        let chunks = segment_text(text, 100);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0], "Short text.");
    }

    #[test]
    fn test_segment_paragraphs() {
        let text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph.";
        let chunks = segment_text(text, 30);

        assert!(chunks.len() >= 2);
        assert!(chunks.iter().all(|c| c.len() <= 35)); // Some tolerance
    }

    #[test]
    fn test_split_sentences() {
        let text = "First sentence. Second sentence! Third sentence?";
        let sentences = split_sentences(text);

        assert_eq!(sentences.len(), 3);
        assert!(sentences[0].contains("First"));
        assert!(sentences[1].contains("Second"));
        assert!(sentences[2].contains("Third"));
    }
}
