//! Unified Multi-Model Keyspace Encoding.
//!
//! Every data model (Documents, Secondary Indexes, Property Graph Edges, BM25 Full-Text
//! Postings, and Collection Schemas) shares the exact same CoW B+Tree inside each branch.
//! Because all records live under one root page, `branch`, `commit`, `diff`, `merge`, and
//! `rollback` remain 100% atomic across all models.

use crate::error::{CoreError, Result};
use crate::value::Value;

pub const NS_DOC: u8 = 0x01;
pub const NS_IDX: u8 = 0x02;
pub const NS_EDGE_OUT: u8 = 0x03;
pub const NS_EDGE_IN: u8 = 0x04;
pub const NS_FTS_POSTING: u8 = 0x05;
pub const NS_FTS_STATS: u8 = 0x06;
pub const NS_FTS_DF: u8 = 0x07;
pub const NS_SCHEMA: u8 = 0x08;
pub const NS_VECTOR: u8 = 0x09;

const VEC_SUB_META: u8 = 0x00;
const VEC_SUB_DOC_TO_NODE: u8 = 0x01;
const VEC_SUB_NODE: u8 = 0x02;

pub fn validate_ident(name: &str, kind: &str) -> Result<()> {
    if name.is_empty() || name.len() > 128 || name.contains('\0') {
        return Err(CoreError::InvalidIdentifier(format!(
            "invalid {kind}: '{name}'"
        )));
    }
    Ok(())
}

/// Document primary key: `[0x01][collection\0][doc_id]`
pub fn doc_key(collection: &str, doc_id: &str) -> Vec<u8> {
    let mut k = Vec::with_capacity(2 + collection.len() + doc_id.len());
    k.push(NS_DOC);
    k.extend_from_slice(collection.as_bytes());
    k.push(0);
    k.extend_from_slice(doc_id.as_bytes());
    k
}

pub fn doc_collection_prefix(collection: &str) -> Vec<u8> {
    let mut k = Vec::with_capacity(2 + collection.len());
    k.push(NS_DOC);
    k.extend_from_slice(collection.as_bytes());
    k.push(0);
    k
}

pub fn parse_doc_id_from_key(collection: &str, key: &[u8]) -> Option<String> {
    let prefix_len = 1 + collection.len() + 1;
    if key.len() <= prefix_len || key[0] != NS_DOC {
        return None;
    }
    String::from_utf8(key[prefix_len..].to_vec()).ok()
}

/// Scalar secondary index key: `[0x02][collection\0][field\0][sortable_val][doc_id]`
/// (`sortable_val` is already self-delimiting for strings/bytes and fixed-width for numbers/bools/null.)
pub fn secondary_index_key(
    collection: &str,
    field: &str,
    value: &Value,
    doc_id: &str,
) -> Option<Vec<u8>> {
    let encoded_val = value.encode_sortable()?;
    let mut k = secondary_index_value_prefix(collection, field, &encoded_val);
    k.extend_from_slice(doc_id.as_bytes());
    Some(k)
}

pub fn secondary_index_field_prefix(collection: &str, field: &str) -> Vec<u8> {
    let mut k = Vec::with_capacity(3 + collection.len() + field.len());
    k.push(NS_IDX);
    k.extend_from_slice(collection.as_bytes());
    k.push(0);
    k.extend_from_slice(field.as_bytes());
    k.push(0);
    k
}

pub fn secondary_index_value_prefix(
    collection: &str,
    field: &str,
    encoded_val: &[u8],
) -> Vec<u8> {
    let mut k = secondary_index_field_prefix(collection, field);
    k.extend_from_slice(encoded_val);
    k
}

/// Extract `doc_id` from a secondary index key given the encoded value length (or scanning from
/// `[collection\0][field\0]` past the self-delimiting `sortable_val`).
pub fn parse_doc_id_from_index_key(collection: &str, field: &str, key: &[u8]) -> Option<String> {
    let prefix_len = 1 + collection.len() + 1 + field.len() + 1;
    if key.len() <= prefix_len || key[0] != NS_IDX {
        return None;
    }
    let val_slice = &key[prefix_len..];
    let val_len = sortable_value_byte_len(val_slice)?;
    let doc_id_bytes = &val_slice[val_len..];
    String::from_utf8(doc_id_bytes.to_vec()).ok()
}

fn sortable_value_byte_len(slice: &[u8]) -> Option<usize> {
    let tag = *slice.first()?;
    match tag {
        0x00 => Some(1),
        0x01 => (slice.len() >= 2).then_some(2),
        0x02 => (slice.len() >= 9).then_some(9),
        0x03 | 0x04 => {
            let mut i = 1;
            while i + 1 < slice.len() {
                if slice[i] == 0x00 {
                    if slice[i + 1] == 0x00 {
                        return Some(i + 2);
                    }
                    // Escaped zero `[0x00, 0xFF]`.
                    i += 2;
                } else {
                    i += 1;
                }
            }
            None
        }
        _ => None,
    }
}

/// Graph Out-Edge key: `[0x03][src_id\0][label\0][dst_id]`
pub fn edge_out_key(src: &str, label: &str, dst: &str) -> Vec<u8> {
    let mut k = Vec::with_capacity(3 + src.len() + label.len() + dst.len());
    k.push(NS_EDGE_OUT);
    k.extend_from_slice(src.as_bytes());
    k.push(0);
    k.extend_from_slice(label.as_bytes());
    k.push(0);
    k.extend_from_slice(dst.as_bytes());
    k
}

/// Graph In-Edge key: `[0x04][dst_id\0][label\0][src_id]`
pub fn edge_in_key(dst: &str, label: &str, src: &str) -> Vec<u8> {
    let mut k = Vec::with_capacity(3 + dst.len() + label.len() + src.len());
    k.push(NS_EDGE_IN);
    k.extend_from_slice(dst.as_bytes());
    k.push(0);
    k.extend_from_slice(label.as_bytes());
    k.push(0);
    k.extend_from_slice(src.as_bytes());
    k
}

pub fn edge_prefix(ns: u8, node_id: &str, label: Option<&str>) -> Vec<u8> {
    let mut k = Vec::with_capacity(3 + node_id.len() + label.map_or(0, str::len));
    k.push(ns);
    k.extend_from_slice(node_id.as_bytes());
    k.push(0);
    if let Some(lbl) = label {
        k.extend_from_slice(lbl.as_bytes());
        k.push(0);
    }
    k
}

/// Parse `(label, peer_id)` from an Out-Edge or In-Edge key after `[ns][node_id\0]`.
pub fn parse_edge_key_suffix(node_id: &str, key: &[u8]) -> Option<(String, String)> {
    let offset = 1 + node_id.len() + 1;
    if key.len() <= offset {
        return None;
    }
    let rest = &key[offset..];
    let sep = rest.iter().position(|&b| b == 0)?;
    let label = String::from_utf8(rest[..sep].to_vec()).ok()?;
    let peer = String::from_utf8(rest[sep + 1..].to_vec()).ok()?;
    Some((label, peer))
}

/// FTS Posting key: `[0x05][collection\0][field\0][term\0][doc_id]`
pub fn fts_posting_key(collection: &str, field: &str, term: &str, doc_id: &str) -> Vec<u8> {
    let mut k = fts_term_prefix(collection, field, term);
    k.extend_from_slice(doc_id.as_bytes());
    k
}

pub fn fts_term_prefix(collection: &str, field: &str, term: &str) -> Vec<u8> {
    let mut k = Vec::with_capacity(4 + collection.len() + field.len() + term.len());
    k.push(NS_FTS_POSTING);
    k.extend_from_slice(collection.as_bytes());
    k.push(0);
    k.extend_from_slice(field.as_bytes());
    k.push(0);
    k.extend_from_slice(term.as_bytes());
    k.push(0);
    k
}

pub fn parse_doc_id_from_fts_key(
    collection: &str,
    field: &str,
    term: &str,
    key: &[u8],
) -> Option<String> {
    let prefix_len = 1 + collection.len() + 1 + field.len() + 1 + term.len() + 1;
    if key.len() <= prefix_len || key[0] != NS_FTS_POSTING {
        return None;
    }
    String::from_utf8(key[prefix_len..].to_vec()).ok()
}

/// FTS field statistics key: `[0x06][collection\0][field\0]`
pub fn fts_stats_key(collection: &str, field: &str) -> Vec<u8> {
    let mut k = Vec::with_capacity(3 + collection.len() + field.len());
    k.push(NS_FTS_STATS);
    k.extend_from_slice(collection.as_bytes());
    k.push(0);
    k.extend_from_slice(field.as_bytes());
    k.push(0);
    k
}

/// FTS term document-frequency key: `[0x07][collection\0][field\0][term\0]`
pub fn fts_df_key(collection: &str, field: &str, term: &str) -> Vec<u8> {
    let mut k = Vec::with_capacity(4 + collection.len() + field.len() + term.len());
    k.push(NS_FTS_DF);
    k.extend_from_slice(collection.as_bytes());
    k.push(0);
    k.extend_from_slice(field.as_bytes());
    k.push(0);
    k.extend_from_slice(term.as_bytes());
    k.push(0);
    k
}

/// Collection schema key: `[0x08][collection\0]`
pub fn schema_key(collection: &str) -> Vec<u8> {
    let mut k = Vec::with_capacity(2 + collection.len());
    k.push(NS_SCHEMA);
    k.extend_from_slice(collection.as_bytes());
    k.push(0);
    k
}

/// Vector HNSW metadata key: `[0x09][collection\0][field\0][0x00]`
pub fn vec_meta_key(collection: &str, field: &str) -> Vec<u8> {
    let mut k = Vec::with_capacity(4 + collection.len() + field.len());
    k.push(NS_VECTOR);
    k.extend_from_slice(collection.as_bytes());
    k.push(0);
    k.extend_from_slice(field.as_bytes());
    k.push(0);
    k.push(VEC_SUB_META);
    k
}

/// Vector `doc_id -> hnsw_node_id` lookup key: `[0x09][collection\0][field\0][0x01][doc_id]`
pub fn vec_doc_to_node_key(collection: &str, field: &str, doc_id: &str) -> Vec<u8> {
    let mut k = Vec::with_capacity(4 + collection.len() + field.len() + doc_id.len());
    k.push(NS_VECTOR);
    k.extend_from_slice(collection.as_bytes());
    k.push(0);
    k.extend_from_slice(field.as_bytes());
    k.push(0);
    k.push(VEC_SUB_DOC_TO_NODE);
    k.extend_from_slice(doc_id.as_bytes());
    k
}

/// Vector HNSW node key: `[0x09][collection\0][field\0][0x02][node_id_be]`
pub fn vec_node_key(collection: &str, field: &str, node_id: u64) -> Vec<u8> {
    let mut k = Vec::with_capacity(12 + collection.len() + field.len());
    k.push(NS_VECTOR);
    k.extend_from_slice(collection.as_bytes());
    k.push(0);
    k.extend_from_slice(field.as_bytes());
    k.push(0);
    k.push(VEC_SUB_NODE);
    k.extend_from_slice(&node_id.to_be_bytes());
    k
}

/// Parse `(collection, doc_id)` from a document key `[0x01][collection\0][doc_id]`.
pub fn parse_doc_key_full(key: &[u8]) -> Option<(String, String)> {
    if key.first().copied() != Some(NS_DOC) {
        return None;
    }
    let rest = &key[1..];
    let sep = rest.iter().position(|&b| b == 0)?;
    let collection = String::from_utf8(rest[..sep].to_vec()).ok()?;
    let doc_id = String::from_utf8(rest[sep + 1..].to_vec()).ok()?;
    Some((collection, doc_id))
}

/// Parse `(src, label, dst)` from a Graph Out-Edge key `[0x03][src\0][label\0][dst]`.
pub fn parse_edge_out_key_full(key: &[u8]) -> Option<(String, String, String)> {
    if key.first().copied() != Some(NS_EDGE_OUT) {
        return None;
    }
    let rest = &key[1..];
    let sep1 = rest.iter().position(|&b| b == 0)?;
    let src = String::from_utf8(rest[..sep1].to_vec()).ok()?;
    let rest2 = &rest[sep1 + 1..];
    let sep2 = rest2.iter().position(|&b| b == 0)?;
    let label = String::from_utf8(rest2[..sep2].to_vec()).ok()?;
    let dst = String::from_utf8(rest2[sep2 + 1..].to_vec()).ok()?;
    Some((src, label, dst))
}

/// Parse `collection` from a schema key `[0x08][collection\0]`.
pub fn parse_schema_key_full(key: &[u8]) -> Option<String> {
    if key.first().copied() != Some(NS_SCHEMA) || key.len() < 3 || *key.last()? != 0 {
        return None;
    }
    String::from_utf8(key[1..key.len() - 1].to_vec()).ok()
}

/// Returns `true` for keys belonging to derived multi-model indexes maintained automatically
/// by `MultiModelTxn` (`0x02` secondary index, `0x04` reverse graph edge, `0x05..0x07` BM25 FTS,
/// `0x09` CoW HNSW vector index).
pub fn is_derived_index_key(key: &[u8]) -> bool {
    matches!(
        key.first().copied(),
        Some(
            NS_IDX
                | NS_EDGE_IN
                | NS_FTS_POSTING
                | NS_FTS_STATS
                | NS_FTS_DF
                | NS_VECTOR
        )
    )
}

/// Compute the exclusive upper bound for a B+Tree prefix scan.
pub fn prefix_upper_bound(prefix: &[u8]) -> Option<Vec<u8>> {
    let mut upper = prefix.to_vec();
    while let Some(last) = upper.pop() {
        if last < 0xFF {
            upper.push(last + 1);
            return Some(upper);
        }
    }
    None
}
