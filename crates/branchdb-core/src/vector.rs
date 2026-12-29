//! Vector distance metrics (`Cosine`, `DotProduct`, `L2`) and storage quantization (`F32`, `SQ8`).
//!
//! All distance kernels are pure safe Rust (`#![forbid(unsafe_code)]`) structured with 4-way
//! loop unrolling so LLVM auto-vectorizes cleanly to AVX2/SSE/NEON.

use crate::error::{CoreError, Result};
use crate::value::Value;

/// Supported vector similarity / distance metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum DistanceMetric {
    Cosine = 0,
    DotProduct = 1,
    L2 = 2,
}

impl DistanceMetric {
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(DistanceMetric::Cosine),
            1 => Ok(DistanceMetric::DotProduct),
            2 => Ok(DistanceMetric::L2),
            other => Err(CoreError::InvalidEncoding(format!(
                "unknown DistanceMetric tag {other}"
            ))),
        }
    }

    pub fn from_str_name(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "cosine" | "cos" => Ok(DistanceMetric::Cosine),
            "dot" | "dot_product" | "ip" => Ok(DistanceMetric::DotProduct),
            "l2" | "euclidean" => Ok(DistanceMetric::L2),
            other => Err(CoreError::InvalidIdentifier(format!(
                "unknown distance metric '{other}' (expected cosine, dot, or l2)"
            ))),
        }
    }
}

/// On-disk vector storage precision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum VectorQuantization {
    /// Exact 32-bit IEEE-754 floats (4 bytes per dimension).
    F32 = 0,
    /// Per-vector 8-bit uniform scalar quantization (`min + scale * q`, ~4x smaller than F32).
    Sq8 = 1,
}

impl VectorQuantization {
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(VectorQuantization::F32),
            1 => Ok(VectorQuantization::Sq8),
            other => Err(CoreError::InvalidEncoding(format!(
                "unknown VectorQuantization tag {other}"
            ))),
        }
    }

    pub fn from_str_name(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "f32" | "float32" | "none" => Ok(VectorQuantization::F32),
            "sq8" | "u8" | "int8" => Ok(VectorQuantization::Sq8),
            other => Err(CoreError::InvalidIdentifier(format!(
                "unknown vector quantization '{other}' (expected f32 or sq8)"
            ))),
        }
    }
}

/// Compact vector representation stored inside HNSW nodes in CoW B+Tree pages.
#[derive(Debug, Clone, PartialEq)]
pub enum StoredVector {
    F32(Vec<f32>),
    Sq8 {
        min: f32,
        scale: f32,
        codes: Vec<u8>,
    },
}

impl StoredVector {
    pub fn from_slice(values: &[f32], quant: VectorQuantization) -> Self {
        match quant {
            VectorQuantization::F32 => StoredVector::F32(values.to_vec()),
            VectorQuantization::Sq8 => {
                if values.is_empty() {
                    return StoredVector::Sq8 {
                        min: 0.0,
                        scale: 0.0,
                        codes: Vec::new(),
                    };
                }
                let mut min = f32::INFINITY;
                let mut max = f32::NEG_INFINITY;
                for &v in values {
                    if v < min {
                        min = v;
                    }
                    if v > max {
                        max = v;
                    }
                }
                let span = max - min;
                let (scale, inv_scale) = if span <= f32::EPSILON {
                    (0.0, 0.0)
                } else {
                    (span / 255.0, 255.0 / span)
                };
                let codes: Vec<u8> = values
                    .iter()
                    .map(|&v| {
                        if inv_scale == 0.0 {
                            0
                        } else {
                            ((v - min) * inv_scale).round().clamp(0.0, 255.0) as u8
                        }
                    })
                    .collect();
                StoredVector::Sq8 { min, scale, codes }
            }
        }
    }

    pub fn dim(&self) -> usize {
        match self {
            StoredVector::F32(v) => v.len(),
            StoredVector::Sq8 { codes, .. } => codes.len(),
        }
    }

    pub fn to_f32_vec(&self) -> Vec<f32> {
        match self {
            StoredVector::F32(v) => v.clone(),
            StoredVector::Sq8 { min, scale, codes } => codes
                .iter()
                .map(|&c| *min + (*scale) * (c as f32))
                .collect(),
        }
    }

    /// Compute distance directly against an `f32` query vector (smaller = closer).
    pub fn distance_to(&self, query: &[f32], metric: DistanceMetric) -> f32 {
        match self {
            StoredVector::F32(v) => distance_f32(v, query, metric),
            StoredVector::Sq8 { min, scale, codes } => {
                distance_sq8_f32(*min, *scale, codes, query, metric)
            }
        }
    }

    /// Compute distance between two stored vectors (smaller = closer).
    pub fn distance_between(&self, other: &StoredVector, metric: DistanceMetric) -> f32 {
        match (self, other) {
            (StoredVector::F32(a), StoredVector::F32(b)) => distance_f32(a, b, metric),
            (StoredVector::F32(a), StoredVector::Sq8 { min, scale, codes }) => {
                distance_sq8_f32(*min, *scale, codes, a, metric)
            }
            (StoredVector::Sq8 { min, scale, codes }, StoredVector::F32(b)) => {
                distance_sq8_f32(*min, *scale, codes, b, metric)
            }
            (a, b) => {
                let va = a.to_f32_vec();
                b.distance_to(&va, metric)
            }
        }
    }

    pub fn encode_into(&self, buf: &mut Vec<u8>) {
        match self {
            StoredVector::F32(v) => {
                buf.push(VectorQuantization::F32 as u8);
                buf.extend_from_slice(&(v.len() as u32).to_le_bytes());
                for &x in v {
                    buf.extend_from_slice(&x.to_le_bytes());
                }
            }
            StoredVector::Sq8 { min, scale, codes } => {
                buf.push(VectorQuantization::Sq8 as u8);
                buf.extend_from_slice(&(codes.len() as u32).to_le_bytes());
                buf.extend_from_slice(&min.to_le_bytes());
                buf.extend_from_slice(&scale.to_le_bytes());
                buf.extend_from_slice(codes);
            }
        }
    }

    pub fn decode_at(buf: &[u8], pos: &mut usize) -> Result<Self> {
        let need = |p: usize, n: usize| -> Result<()> {
            if p + n > buf.len() {
                Err(CoreError::InvalidEncoding("truncated StoredVector".into()))
            } else {
                Ok(())
            }
        };
        need(*pos, 5)?;
        let quant = VectorQuantization::from_u8(buf[*pos])?;
        let dim = u32::from_le_bytes(buf[*pos + 1..*pos + 5].try_into().unwrap()) as usize;
        *pos += 5;

        match quant {
            VectorQuantization::F32 => {
                need(*pos, dim * 4)?;
                let mut v = Vec::with_capacity(dim);
                for chunk in buf[*pos..*pos + dim * 4].as_chunks::<4>().0 {
                    v.push(f32::from_le_bytes(*chunk));
                }
                *pos += dim * 4;
                Ok(StoredVector::F32(v))
            }
            VectorQuantization::Sq8 => {
                need(*pos, 8 + dim)?;
                let min = f32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap());
                let scale = f32::from_le_bytes(buf[*pos + 4..*pos + 8].try_into().unwrap());
                *pos += 8;
                let codes = buf[*pos..*pos + dim].to_vec();
                *pos += dim;
                Ok(StoredVector::Sq8 { min, scale, codes })
            }
        }
    }
}

/// Convert internal HNSW distance (smaller = closer) into a user-facing similarity score
/// (larger = more relevant).
#[inline]
pub fn distance_to_similarity(dist: f32, metric: DistanceMetric) -> f64 {
    match metric {
        DistanceMetric::Cosine => (1.0 - dist) as f64,
        DistanceMetric::DotProduct => (-dist) as f64,
        DistanceMetric::L2 => 1.0 / (1.0 + (dist.max(0.0) as f64).sqrt()),
    }
}

/// Fast 4-way unrolled distance between two equal-length `f32` slices (smaller = closer).
pub fn distance_f32(a: &[f32], b: &[f32], metric: DistanceMetric) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len().min(b.len());
    let chunks = n / 4;
    let rem_start = chunks * 4;

    match metric {
        DistanceMetric::L2 => {
            let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for i in 0..chunks {
                let idx = i * 4;
                let d0 = a[idx] - b[idx];
                let d1 = a[idx + 1] - b[idx + 1];
                let d2 = a[idx + 2] - b[idx + 2];
                let d3 = a[idx + 3] - b[idx + 3];
                s0 += d0 * d0;
                s1 += d1 * d1;
                s2 += d2 * d2;
                s3 += d3 * d3;
            }
            let mut sum = (s0 + s1) + (s2 + s3);
            for i in rem_start..n {
                let d = a[i] - b[i];
                sum += d * d;
            }
            sum
        }
        DistanceMetric::DotProduct => {
            let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for i in 0..chunks {
                let idx = i * 4;
                s0 += a[idx] * b[idx];
                s1 += a[idx + 1] * b[idx + 1];
                s2 += a[idx + 2] * b[idx + 2];
                s3 += a[idx + 3] * b[idx + 3];
            }
            let mut dot = (s0 + s1) + (s2 + s3);
            for i in rem_start..n {
                dot += a[i] * b[i];
            }
            -dot
        }
        DistanceMetric::Cosine => {
            let (mut dot0, mut dot1, mut dot2, mut dot3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let (mut na0, mut na1, mut na2, mut na3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let (mut nb0, mut nb1, mut nb2, mut nb3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for i in 0..chunks {
                let idx = i * 4;
                let (a0, a1, a2, a3) = (a[idx], a[idx + 1], a[idx + 2], a[idx + 3]);
                let (b0, b1, b2, b3) = (b[idx], b[idx + 1], b[idx + 2], b[idx + 3]);
                dot0 += a0 * b0;
                dot1 += a1 * b1;
                dot2 += a2 * b2;
                dot3 += a3 * b3;
                na0 += a0 * a0;
                na1 += a1 * a1;
                na2 += a2 * a2;
                na3 += a3 * a3;
                nb0 += b0 * b0;
                nb1 += b1 * b1;
                nb2 += b2 * b2;
                nb3 += b3 * b3;
            }
            let mut dot = (dot0 + dot1) + (dot2 + dot3);
            let mut norm_a = (na0 + na1) + (na2 + na3);
            let mut norm_b = (nb0 + nb1) + (nb2 + nb3);
            for i in rem_start..n {
                dot += a[i] * b[i];
                norm_a += a[i] * a[i];
                norm_b += b[i] * b[i];
            }
            let denom = (norm_a * norm_b).sqrt();
            if denom <= f32::EPSILON {
                1.0
            } else {
                1.0 - (dot / denom).clamp(-1.0, 1.0)
            }
        }
    }
}

/// Compute distance directly between an SQ8-quantized vector and an `f32` vector without allocating.
fn distance_sq8_f32(
    min: f32,
    scale: f32,
    codes: &[u8],
    query: &[f32],
    metric: DistanceMetric,
) -> f32 {
    let n = codes.len().min(query.len());
    match metric {
        DistanceMetric::L2 => {
            let mut sum = 0.0f32;
            for i in 0..n {
                let a = min + scale * (codes[i] as f32);
                let d = a - query[i];
                sum += d * d;
            }
            sum
        }
        DistanceMetric::DotProduct => {
            let mut dot = 0.0f32;
            for i in 0..n {
                let a = min + scale * (codes[i] as f32);
                dot += a * query[i];
            }
            -dot
        }
        DistanceMetric::Cosine => {
            let mut dot = 0.0f32;
            let mut norm_a = 0.0f32;
            let mut norm_b = 0.0f32;
            for i in 0..n {
                let a = min + scale * (codes[i] as f32);
                let b = query[i];
                dot += a * b;
                norm_a += a * a;
                norm_b += b * b;
            }
            let denom = (norm_a * norm_b).sqrt();
            if denom <= f32::EPSILON {
                1.0
            } else {
                1.0 - (dot / denom).clamp(-1.0, 1.0)
            }
        }
    }
}

/// Extract a numeric `Vec<f32>` from a document `Value::Array` (supports `Float` and `Int` elements).
pub fn extract_vector_from_value(val: &Value) -> Option<Vec<f32>> {
    let Value::Array(items) = val else {
        return None;
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let f = item.as_f64()? as f32;
        if !f.is_finite() {
            return None;
        }
        out.push(f);
    }
    Some(out)
}

/// Parse a JSON array string like `"[0.1, 0.2, 0.3]"` into `Vec<f32>`.
pub fn parse_vector_json(json: &str) -> Result<Vec<f32>> {
    let val = Value::from_json(json)?;
    extract_vector_from_value(&val).ok_or_else(|| {
        CoreError::InvalidJson("vector must be a JSON array of finite numbers".into())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_and_sq8_distance_accuracy() {
        let a = vec![0.1, 0.5, -0.3, 0.8, 0.2, -0.7, 0.9, 0.4];
        let b = vec![0.2, 0.4, -0.2, 0.7, 0.1, -0.6, 0.85, 0.35];

        let exact_cos = distance_f32(&a, &b, DistanceMetric::Cosine);
        let sq8_a = StoredVector::from_slice(&a, VectorQuantization::Sq8);
        let sq8_cos = sq8_a.distance_to(&b, DistanceMetric::Cosine);
        assert!((exact_cos - sq8_cos).abs() < 0.005);

        let exact_l2 = distance_f32(&a, &b, DistanceMetric::L2);
        let sq8_l2 = sq8_a.distance_to(&b, DistanceMetric::L2);
        assert!((exact_l2 - sq8_l2).abs() < 0.02);

        // Roundtrip binary encoding for both F32 and SQ8
        for q in [VectorQuantization::F32, VectorQuantization::Sq8] {
            let sv = StoredVector::from_slice(&a, q);
            let mut buf = Vec::new();
            sv.encode_into(&mut buf);
            let mut pos = 0;
            let decoded = StoredVector::decode_at(&buf, &mut pos).unwrap();
            assert_eq!(pos, buf.len());
            assert_eq!(sv, decoded);
        }
    }
}
