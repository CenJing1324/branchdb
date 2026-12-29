//! Zero-dictionary hybrid CJK + English tokenizer for BM25 full-text indexing.
//!
//! - **Latin / ASCII alphanumeric runs**: lowercased word tokens (`"GraphRAG"` -> `"graphrag"`).
//! - **CJK ideograph / Kana / Hangul runs**: overlapping bigrams (plus unigram for 1-char runs).
//!   For example, `"零拷贝分支"` -> `["零拷", "拷贝", "贝分", "分支"]`.
//!   Overlapping CJK bigrams require 0 bytes of external dictionaries, handle arbitrary domain
//!   jargon (like `"存算分离"`, `"多智能体"`), and give high recall + precision for BM25 scoring.

use std::collections::HashMap;

/// Tokenization output: term -> frequency map + total token count (`doc_len` for BM25).
#[derive(Debug, Default, Clone)]
pub struct TokenizedText {
    pub term_freqs: HashMap<String, u32>,
    pub total_tokens: u32,
}

#[inline]
fn is_cjk(c: char) -> bool {
    matches!(
        c as u32,
        0x4E00..=0x9FFF   // CJK Unified Ideographs
        | 0x3400..=0x4DBF // CJK Extension A
        | 0xF900..=0xFAFF // CJK Compatibility Ideographs
        | 0x3040..=0x309F // Hiragana
        | 0x30A0..=0x30FF // Katakana
        | 0xAC00..=0xD7AF // Hangul Syllables
    )
}

#[inline]
fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() && !is_cjk(c)
}

/// Tokenize text into normalized terms and term frequencies.
pub fn tokenize(text: &str) -> TokenizedText {
    let mut out = TokenizedText::default();
    let mut latin_buf = String::new();
    let mut cjk_buf: Vec<char> = Vec::new();

    let flush_latin = |buf: &mut String, out: &mut TokenizedText| {
        if !buf.is_empty() {
            let term = buf.to_lowercase();
            buf.clear();
            *out.term_freqs.entry(term).or_insert(0) += 1;
            out.total_tokens += 1;
        }
    };

    let flush_cjk = |buf: &mut Vec<char>, out: &mut TokenizedText| {
        if buf.is_empty() {
            return;
        }
        if buf.len() == 1 {
            let term: String = buf.iter().collect();
            *out.term_freqs.entry(term).or_insert(0) += 1;
            out.total_tokens += 1;
        } else {
            for pair in buf.windows(2) {
                let mut term = String::with_capacity(6);
                term.push(pair[0]);
                term.push(pair[1]);
                *out.term_freqs.entry(term).or_insert(0) += 1;
                out.total_tokens += 1;
            }
        }
        buf.clear();
    };

    for ch in text.chars() {
        if is_cjk(ch) {
            flush_latin(&mut latin_buf, &mut out);
            cjk_buf.push(ch);
        } else if is_word_char(ch) {
            flush_cjk(&mut cjk_buf, &mut out);
            latin_buf.push(ch);
        } else {
            flush_latin(&mut latin_buf, &mut out);
            flush_cjk(&mut cjk_buf, &mut out);
        }
    }
    flush_latin(&mut latin_buf, &mut out);
    flush_cjk(&mut cjk_buf, &mut out);

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenizes_mixed_cjk_and_english() {
        let tok = tokenize("BranchDB 支持 零拷贝分支 and BM25!");
        assert_eq!(tok.term_freqs.get("branchdb"), Some(&1));
        assert_eq!(tok.term_freqs.get("bm25"), Some(&1));
        assert_eq!(tok.term_freqs.get("支持"), Some(&1));
        assert_eq!(tok.term_freqs.get("零拷"), Some(&1));
        assert_eq!(tok.term_freqs.get("拷贝"), Some(&1));
        assert_eq!(tok.term_freqs.get("贝分"), Some(&1));
        assert_eq!(tok.term_freqs.get("分支"), Some(&1));
    }

    #[test]
    fn single_cjk_char_produces_unigram() {
        let tok = tokenize("图 + 向量");
        assert_eq!(tok.term_freqs.get("图"), Some(&1));
        assert_eq!(tok.term_freqs.get("向量"), Some(&1));
    }
}
