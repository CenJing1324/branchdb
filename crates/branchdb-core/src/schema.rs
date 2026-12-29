//! Collection schema defining scalar secondary indexes, BM25 FTS fields, and HNSW vector indexes.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::{CoreError, Result};
use crate::vector::{DistanceMetric, VectorQuantization};

/// Configuration for an HNSW vector index on a specific document field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VectorIndexConfig {
    pub dim: u32,
    pub metric: DistanceMetric,
    pub quantization: VectorQuantization,
    /// Maximum bi-directional links per node on layers `>= 1` (layer 0 uses `2 * m`).
    pub m: u16,
    /// Dynamic candidate list size during HNSW graph construction.
    pub ef_construction: u16,
}

impl VectorIndexConfig {
    pub fn new(dim: u32, metric: DistanceMetric) -> Self {
        Self {
            dim,
            metric,
            quantization: VectorQuantization::F32,
            m: 16,
            ef_construction: 64,
        }
    }

    pub fn with_quantization(mut self, quantization: VectorQuantization) -> Self {
        self.quantization = quantization;
        self
    }

    pub fn with_hnsw_params(mut self, m: u16, ef_construction: u16) -> Self {
        self.m = m.max(4);
        self.ef_construction = ef_construction.max(m * 2);
        self
    }

    fn encode_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.dim.to_le_bytes());
        out.push(self.metric as u8);
        out.push(self.quantization as u8);
        out.extend_from_slice(&self.m.to_le_bytes());
        out.extend_from_slice(&self.ef_construction.to_le_bytes());
    }

    fn decode_at(buf: &[u8], pos: &mut usize) -> Result<Self> {
        if *pos + 10 > buf.len() {
            return Err(CoreError::InvalidEncoding(
                "truncated VectorIndexConfig".into(),
            ));
        }
        let dim = u32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap());
        let metric = DistanceMetric::from_u8(buf[*pos + 4])?;
        let quantization = VectorQuantization::from_u8(buf[*pos + 5])?;
        let m = u16::from_le_bytes([buf[*pos + 6], buf[*pos + 7]]);
        let ef_construction = u16::from_le_bytes([buf[*pos + 8], buf[*pos + 9]]);
        *pos += 10;
        Ok(Self {
            dim,
            metric,
            quantization,
            m,
            ef_construction,
        })
    }
}

/// Schema configuration stored per collection inside each branch.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct CollectionSchema {
    /// Fields indexed in the order-preserving scalar secondary index (`Eq`, `Gt`, `Lt`, etc.).
    pub indexed_fields: BTreeSet<String>,
    /// Fields indexed in the transactional BM25 full-text inverted index.
    pub fts_fields: BTreeSet<String>,
    /// Fields indexed in the transactional CoW HNSW vector index.
    pub vector_fields: BTreeMap<String, VectorIndexConfig>,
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

    pub fn with_vector(mut self, field: impl Into<String>, config: VectorIndexConfig) -> Self {
        self.vector_fields.insert(field.into(), config);
        self
    }

    pub fn merge_from(&mut self, other: &CollectionSchema) {
        self.indexed_fields
            .extend(other.indexed_fields.iter().cloned());
        self.fts_fields.extend(other.fts_fields.iter().cloned());
        for (k, &v) in &other.vector_fields {
            self.vector_fields.entry(k.clone()).or_insert(v);
        }
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        encode_string_set(&self.indexed_fields, &mut buf);
        encode_string_set(&self.fts_fields, &mut buf);
        // Trailing optional section (backward compatible with M2 schemas without vector_fields).
        buf.extend_from_slice(&(self.vector_fields.len() as u32).to_le_bytes());
        for (field, cfg) in &self.vector_fields {
            buf.extend_from_slice(&(field.len() as u32).to_le_bytes());
            buf.extend_from_slice(field.as_bytes());
            cfg.encode_into(&mut buf);
        }
        buf
    }

    pub fn decode(buf: &[u8]) -> Result<Self> {
        let mut pos = 0;
        let indexed_fields = decode_string_set(buf, &mut pos)?;
        let fts_fields = decode_string_set(buf, &mut pos)?;
        let mut vector_fields = BTreeMap::new();

        if pos < buf.len() {
            if pos + 4 > buf.len() {
                return Err(CoreError::InvalidEncoding(
                    "truncated vector_fields count in CollectionSchema".into(),
                ));
            }
            let vcount = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            for _ in 0..vcount {
                if pos + 4 > buf.len() {
                    return Err(CoreError::InvalidEncoding(
                        "truncated vector field name len".into(),
                    ));
                }
                let flen = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                if pos + flen > buf.len() {
                    return Err(CoreError::InvalidEncoding(
                        "truncated vector field name".into(),
                    ));
                }
                let field = String::from_utf8(buf[pos..pos + flen].to_vec())
                    .map_err(|_| CoreError::InvalidEncoding("non-utf8 vector field".into()))?;
                pos += flen;
                let cfg = VectorIndexConfig::decode_at(buf, &mut pos)?;
                vector_fields.insert(field, cfg);
            }
        }

        if pos != buf.len() {
            return Err(CoreError::InvalidEncoding(
                "trailing bytes in CollectionSchema".into(),
            ));
        }

        Ok(Self {
            indexed_fields,
            fts_fields,
            vector_fields,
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
