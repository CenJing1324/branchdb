//! Transactional Okapi BM25 full-text inverted index stored directly in the CoW B+Tree.
//!
//! # Scoring Formula (Okapi BM25, `k1 = 1.2`, `b = 0.75`)
//! - `IDF(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))`
//! - `score(d, q) = sum_{t in q} IDF(t) * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / avgdl))`

use std::collections::HashMap;

use branchdb_storage::Snapshot;

use crate::error::{CoreError, Result};
use crate::keyspace::{
    fts_df_key, fts_stats_key, fts_term_prefix, parse_doc_id_from_fts_key,
};
use crate::tokenizer::tokenize;

const BM25_K1: f64 = 1.2;
const BM25_B: f64 = 0.75;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct FtsFieldStats {
    pub doc_count: u64,
    pub total_tokens: u64,
}

impl FtsFieldStats {
    pub fn encode(&self) -> [u8; 16] {
        let mut buf = [0u8; 16];
        buf[0..8].copy_from_slice(&self.doc_count.to_le_bytes());
        buf[8..16].copy_from_slice(&self.total_tokens.to_le_bytes());
        buf
    }

    pub fn decode(buf: &[u8]) -> Result<Self> {
        if buf.len() != 16 {
            return Err(CoreError::InvalidEncoding("invalid FtsFieldStats bytes".into()));
        }
        Ok(Self {
            doc_count: u64::from_le_bytes(buf[0..8].try_into().unwrap()),
            total_tokens: u64::from_le_bytes(buf[8..16].try_into().unwrap()),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PostingValue {
    pub tf: u32,
    pub doc_len: u32,
}

impl PostingValue {
    pub fn encode(&self) -> [u8; 8] {
        let mut buf = [0u8; 8];
        buf[0..4].copy_from_slice(&self.tf.to_le_bytes());
        buf[4..8].copy_from_slice(&self.doc_len.to_le_bytes());
        buf
    }

    pub fn decode(buf: &[u8]) -> Result<Self> {
        if buf.len() != 8 {
            return Err(CoreError::InvalidEncoding("invalid PostingValue bytes".into()));
        }
        Ok(Self {
            tf: u32::from_le_bytes(buf[0..4].try_into().unwrap()),
            doc_len: u32::from_le_bytes(buf[4..8].try_into().unwrap()),
        })
    }
}

pub fn decode_u64_le(buf: &[u8]) -> Result<u64> {
    if buf.len() != 8 {
        return Err(CoreError::InvalidEncoding("expected 8-byte u64".into()));
    }
    Ok(u64::from_le_bytes(buf.try_into().unwrap()))
}

/// Run an Okapi BM25 full-text search on `(collection, field)` inside `snap`.
/// Returns `(doc_id, bm25_score)` pairs sorted by descending score (tie-broken by `doc_id`).
pub fn search_bm25_ids(
    snap: &Snapshot,
    collection: &str,
    field: &str,
    query: &str,
) -> Result<Vec<(String, f64)>> {
    let query_tokens = tokenize(query);
    if query_tokens.term_freqs.is_empty() {
        return Ok(Vec::new());
    }

    let stats = match snap.get(&fts_stats_key(collection, field))? {
        Some(bytes) => FtsFieldStats::decode(&bytes)?,
        None => return Ok(Vec::new()),
    };
    if stats.doc_count == 0 {
        return Ok(Vec::new());
    }

    let n = stats.doc_count as f64;
    let avgdl = (stats.total_tokens as f64 / n).max(1.0);

    let mut scores: HashMap<String, f64> = HashMap::new();

    for (term, &q_tf) in &query_tokens.term_freqs {
        let df = match snap.get(&fts_df_key(collection, field, term))? {
            Some(bytes) => decode_u64_le(&bytes)?,
            None => continue,
        };
        if df == 0 {
            continue;
        }
        let df_f = df as f64;
        let idf = (1.0 + (n - df_f + 0.5) / (df_f + 0.5)).ln();
        let q_weight = q_tf as f64;

        let prefix = fts_term_prefix(collection, field, term);
        for (k, v) in snap.prefix_scan(&prefix)? {
            if let Some(doc_id) = parse_doc_id_from_fts_key(collection, field, term, &k) {
                let posting = PostingValue::decode(&v)?;
                let tf = posting.tf as f64;
                let dl = posting.doc_len as f64;
                let denom = tf + BM25_K1 * (1.0 - BM25_B + BM25_B * (dl / avgdl));
                let term_score = q_weight * idf * (tf * (BM25_K1 + 1.0)) / denom;
                *scores.entry(doc_id).or_insert(0.0) += term_score;
            }
        }
    }

    let mut ranked: Vec<(String, f64)> = scores.into_iter().collect();
    ranked.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    Ok(ranked)
}
