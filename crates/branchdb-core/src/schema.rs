//! Collection schema defining which fields are indexed for scalar range queries and BM25 FTS.

use std::collections::BTreeSet;

use crate::error::{CoreError, Result};

/// Schema configuration stored per collection inside each branch.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct CollectionSchema {
    /// Fields indexed in the order-preserving scalar secondary index (`Eq`, `Gt`, `Lt`, etc.).
    pub indexed_fields: BTreeSet<String>,
    /// Fields indexed in the transactional BM25 full-text inverted index.
    pub fts_fields: BTreeSet<String>,
}

impl CollectionSchema {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_index(mut self, field: impl Into<String>) -> Self {
        self.indexed_fields.insert(field.into());
        self
    }

    pub fn with_fts(mut self, field: impl Into<String>) -> Self {
        self.fts_fields.insert(field.into());
        self
    }

    pub fn merge_from(&mut self, other: &CollectionSchema) {
        self.indexed_fields
            .extend(other.indexed_fields.iter().cloned());
        self.fts_fields.extend(other.fts_fields.iter().cloned());
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        encode_string_set(&self.indexed_fields, &mut buf);
        encode_string_set(&self.fts_fields, &mut buf);
        buf
    }

    pub fn decode(buf: &[u8]) -> Result<Self> {
        let mut pos = 0;
        let indexed_fields = decode_string_set(buf, &mut pos)?;
        let fts_fields = decode_string_set(buf, &mut pos)?;
        if pos != buf.len() {
            return Err(CoreError::InvalidEncoding(
                "trailing bytes in CollectionSchema".into(),
            ));
        }
        Ok(Self {
            indexed_fields,
            fts_fields,
        })
    }
}

fn encode_string_set(set: &BTreeSet<String>, out: &mut Vec<u8>) {
    out.extend_from_slice(&(set.len() as u32).to_le_bytes());
    for s in set {
        out.extend_from_slice(&(s.len() as u32).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
}

fn decode_string_set(buf: &[u8], pos: &mut usize) -> Result<BTreeSet<String>> {
    if *pos + 4 > buf.len() {
        return Err(CoreError::InvalidEncoding(
            "truncated set count in CollectionSchema".into(),
        ));
    }
    let count = u32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap()) as usize;
    *pos += 4;
    let mut set = BTreeSet::new();
    for _ in 0..count {
        if *pos + 4 > buf.len() {
            return Err(CoreError::InvalidEncoding(
                "truncated field length in CollectionSchema".into(),
            ));
        }
        let len = u32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap()) as usize;
        *pos += 4;
        if *pos + len > buf.len() {
            return Err(CoreError::InvalidEncoding(
                "truncated field name in CollectionSchema".into(),
            ));
        }
        let s = String::from_utf8(buf[*pos..*pos + len].to_vec())
            .map_err(|_| CoreError::InvalidEncoding("non-utf8 field name".into()))?;
        *pos += len;
        set.insert(s);
    }
    Ok(set)
}
