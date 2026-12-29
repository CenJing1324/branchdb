//! Persistent, transactional Hierarchical Navigable Small World (HNSW) vector index
//! stored directly inside the branch's Copy-on-Write B+Tree (namespace `0x09`).
//!
//! # Why store HNSW nodes inside the CoW B+Tree?
//! - Every `branch`, `commit`, `diff`, `merge`, and `rollback` automatically versions
//!   the vector graph atomically alongside Documents, Graph Edges, and BM25 FTS.
//! - Each `HnswNode` bundles its quantized/raw vector and multi-layer adjacency lists
//!   under one B+Tree key, so each graph hop requires only a single cached page lookup.
//! - Deletions use tombstones (`deleted = true`) so graph connectivity is preserved
//!   without expensive full-index rebuilds, while tombstoned nodes are excluded from results.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap, HashSet};

use branchdb_storage::Snapshot;

use crate::error::{CoreError, Result};
use crate::keyspace::{vec_doc_to_node_key, vec_meta_key, vec_node_key};
use crate::schema::VectorIndexConfig;
use crate::vector::{
    DistanceMetric, StoredVector, VectorQuantization, distance_to_similarity,
};

/// Read-only KV access abstraction for HNSW search & transactional overlay reads.
pub trait KvRead {
    fn kv_get(&self, key: &[u8]) -> Result<Option<Vec<u8>>>;
}

/// Read-write KV access abstraction implemented by `MultiModelTxn`.
pub trait KvWrite: KvRead {
    fn kv_put(&mut self, key: Vec<u8>, value: Vec<u8>);
    fn kv_delete(&mut self, key: Vec<u8>);
}

impl KvRead for Snapshot {
    fn kv_get(&self, key: &[u8]) -> Result<Option<Vec<u8>>> {
        Ok(self.get(key)?)
    }
}

/// Persistent header for an HNSW vector index on `(collection, field)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HnswMeta {
    pub dim: u32,
    pub metric: DistanceMetric,
    pub quantization: VectorQuantization,
    pub m: u16,
    pub m_max0: u16,
    pub ef_construction: u16,
    pub max_level: u8,
    pub entry_point: Option<u64>,
    pub next_node_id: u64,
    pub active_count: u64,
}

impl HnswMeta {
    const ENCODED_LEN: usize = 38;

    pub fn from_config(cfg: VectorIndexConfig) -> Self {
        Self {
            dim: cfg.dim,
            metric: cfg.metric,
            quantization: cfg.quantization,
            m: cfg.m.max(4),
            m_max0: (cfg.m.max(4)).saturating_mul(2),
            ef_construction: cfg.ef_construction.max(cfg.m * 2),
            max_level: 0,
            entry_point: None,
            next_node_id: 1,
            active_count: 0,
        }
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(Self::ENCODED_LEN);
        buf.extend_from_slice(&self.dim.to_le_bytes());
        buf.push(self.metric as u8);
        buf.push(self.quantization as u8);
        buf.extend_from_slice(&self.m.to_le_bytes());
        buf.extend_from_slice(&self.m_max0.to_le_bytes());
        buf.extend_from_slice(&self.ef_construction.to_le_bytes());
        buf.push(self.max_level);
        match self.entry_point {
            Some(ep) => {
                buf.push(1);
                buf.extend_from_slice(&ep.to_le_bytes());
            }
            None => {
                buf.push(0);
                buf.extend_from_slice(&0u64.to_le_bytes());
            }
        }
        buf.extend_from_slice(&self.next_node_id.to_le_bytes());
        buf.extend_from_slice(&self.active_count.to_le_bytes());
        buf
    }

    pub fn decode(buf: &[u8]) -> Result<Self> {
        if buf.len() != Self::ENCODED_LEN {
            return Err(CoreError::InvalidEncoding("invalid HnswMeta length".into()));
        }
        let dim = u32::from_le_bytes(buf[0..4].try_into().unwrap());
        let metric = DistanceMetric::from_u8(buf[4])?;
        let quantization = VectorQuantization::from_u8(buf[5])?;
        let m = u16::from_le_bytes([buf[6], buf[7]]);
        let m_max0 = u16::from_le_bytes([buf[8], buf[9]]);
        let ef_construction = u16::from_le_bytes([buf[10], buf[11]]);
        let max_level = buf[12];
        let has_ep = buf[13] != 0;
        let ep_raw = u64::from_le_bytes(buf[14..22].try_into().unwrap());
        let next_node_id = u64::from_le_bytes(buf[22..30].try_into().unwrap());
        let active_count = u64::from_le_bytes(buf[30..38].try_into().unwrap());
        Ok(Self {
            dim,
            metric,
            quantization,
            m,
            m_max0,
            ef_construction,
            max_level,
            entry_point: has_ep.then_some(ep_raw),
            next_node_id,
            active_count,
        })
    }
}

/// Single node in the persistent HNSW graph.
#[derive(Debug, Clone)]
pub struct HnswNode {
    pub node_id: u64,
    pub doc_id: String,
    pub level: u8,
    pub deleted: bool,
    pub vector: StoredVector,
    /// `layers[l]` stores neighbor `node_id`s at HNSW layer `l` (`0..=level`).
    pub layers: Vec<Vec<u64>>,
}

impl HnswNode {
    pub fn encode(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&self.node_id.to_le_bytes());
        buf.push(self.level);
        buf.push(u8::from(self.deleted));
        buf.extend_from_slice(&(self.doc_id.len() as u32).to_le_bytes());
        buf.extend_from_slice(self.doc_id.as_bytes());
        self.vector.encode_into(&mut buf);
        buf.push(self.layers.len() as u8);
        for layer in &self.layers {
            buf.extend_from_slice(&(layer.len() as u16).to_le_bytes());
            for &nbr in layer {
                buf.extend_from_slice(&nbr.to_le_bytes());
            }
        }
        buf
    }

    pub fn decode(buf: &[u8]) -> Result<Self> {
        let need = |p: usize, n: usize| -> Result<()> {
            if p + n > buf.len() {
                Err(CoreError::InvalidEncoding("truncated HnswNode".into()))
            } else {
                Ok(())
            }
        };
        need(0, 14)?;
        let node_id = u64::from_le_bytes(buf[0..8].try_into().unwrap());
        let level = buf[8];
        let deleted = buf[9] != 0;
        let dlen = u32::from_le_bytes(buf[10..14].try_into().unwrap()) as usize;
        let mut pos = 14;
        need(pos, dlen)?;
        let doc_id = String::from_utf8(buf[pos..pos + dlen].to_vec())
            .map_err(|_| CoreError::InvalidEncoding("invalid UTF-8 doc_id in HnswNode".into()))?;
        pos += dlen;

        let vector = StoredVector::decode_at(buf, &mut pos)?;

        need(pos, 1)?;
        let num_layers = buf[pos] as usize;
        pos += 1;
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            need(pos, 2)?;
            let count = u16::from_le_bytes([buf[pos], buf[pos + 1]]) as usize;
            pos += 2;
            need(pos, count * 8)?;
            let mut nbrs = Vec::with_capacity(count);
            for chunk in buf[pos..pos + count * 8].as_chunks::<8>().0 {
                nbrs.push(u64::from_le_bytes(*chunk));
            }
            pos += count * 8;
            layers.push(nbrs);
        }

        Ok(Self {
            node_id,
            doc_id,
            level,
            deleted,
            vector,
            layers,
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct Candidate {
    dist: f32,
    node_id: u64,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.node_id == other.node_id && self.dist.to_bits() == other.dist.to_bits()
    }
}
impl Eq for Candidate {}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.node_id.cmp(&other.node_id))
    }
}

/// Deterministic exponential HNSW level generator using SplitMix64 (zero external `rand` dep).
fn deterministic_level(node_id: u64, m: u16) -> u8 {
    let mut z = node_id
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;

    // Uniform in (0, 1].
    let u = ((z >> 11) as f64 + 0.5) / ((1u64 << 53) as f64);
    let m_l = 1.0 / (m.max(2) as f64).ln();
    let lvl = (-u.ln() * m_l).floor() as u64;
    lvl.min(16) as u8
}

struct HnswCtx<'a, R: KvRead> {
    kv: &'a R,
    coll: &'a str,
    field: &'a str,
    metric: DistanceMetric,
    cache: HashMap<u64, HnswNode>,
}

impl<'a, R: KvRead> HnswCtx<'a, R> {
    fn new(kv: &'a R, coll: &'a str, field: &'a str, metric: DistanceMetric) -> Self {
        Self {
            kv,
            coll,
            field,
            metric,
            cache: HashMap::new(),
        }
    }

    fn load_node(&mut self, node_id: u64) -> Result<Option<HnswNode>> {
        if let Some(node) = self.cache.get(&node_id) {
            return Ok(Some(node.clone()));
        }
        let Some(bytes) = self.kv.kv_get(&vec_node_key(self.coll, self.field, node_id))? else {
            return Ok(None);
        };
        let node = HnswNode::decode(&bytes)?;
        self.cache.insert(node_id, node.clone());
        Ok(Some(node))
    }

    /// Search a single HNSW layer starting from `entry_id`, returning up to `ef` nearest
    /// candidates sorted by ascending distance.
    fn search_layer(
        &mut self,
        query: &[f32],
        entry_id: u64,
        ef: usize,
        layer: usize,
    ) -> Result<Vec<Candidate>> {
        let Some(entry_node) = self.load_node(entry_id)? else {
            return Ok(Vec::new());
        };
        let entry_dist = entry_node.vector.distance_to(query, self.metric);

        let mut visited: HashSet<u64> = HashSet::new();
        visited.insert(entry_id);

        // Min-heap of unexplored candidates (closest first).
        let mut candidates: BinaryHeap<Reverse<Candidate>> = BinaryHeap::new();
        // Max-heap of current best `ef` results (farthest on top for fast pruning).
        let mut results: BinaryHeap<Candidate> = BinaryHeap::new();

        let start = Candidate {
            dist: entry_dist,
            node_id: entry_id,
        };
        candidates.push(Reverse(start));
        results.push(start);

        while let Some(Reverse(curr)) = candidates.pop() {
            let worst_dist = results.peek().map_or(f32::INFINITY, |c| c.dist);
            if curr.dist > worst_dist && results.len() >= ef {
                break;
            }

            let Some(curr_node) = self.load_node(curr.node_id)? else {
                continue;
            };
            let Some(nbrs) = curr_node.layers.get(layer) else {
                continue;
            };

            for &nbr_id in nbrs {
                if !visited.insert(nbr_id) {
                    continue;
                }
                let Some(nbr_node) = self.load_node(nbr_id)? else {
                    continue;
                };
                let d = nbr_node.vector.distance_to(query, self.metric);
                let worst_dist = results.peek().map_or(f32::INFINITY, |c| c.dist);
                if d < worst_dist || results.len() < ef {
                    let cand = Candidate {
                        dist: d,
                        node_id: nbr_id,
                    };
                    candidates.push(Reverse(cand));
                    results.push(cand);
                    if results.len() > ef {
                        results.pop();
                    }
                }
            }
        }

        let mut sorted: Vec<Candidate> = results.into_vec();
        sorted.sort();
        Ok(sorted)
    }

    /// Malkov & Yashunin Algorithm 4 (`SELECT-NEIGHBORS-HEURISTIC`, `keepPrunedConnections = true`):
    /// prefers angularly diverse neighbors while filling remaining slots up to `max_m`.
    fn select_neighbors_heuristic(
        &mut self,
        candidates: &[Candidate],
        max_m: usize,
    ) -> Result<Vec<u64>> {
        let mut selected: Vec<u64> = Vec::with_capacity(max_m);
        let mut selected_vecs: Vec<StoredVector> = Vec::with_capacity(max_m);
        let mut pruned: Vec<u64> = Vec::new();

        for cand in candidates {
            if selected.len() >= max_m {
                break;
            }
            let Some(cand_node) = self.load_node(cand.node_id)? else {
                continue;
            };
            let mut closer_to_existing = false;
            for existing_vec in &selected_vecs {
                if cand_node.vector.distance_between(existing_vec, self.metric) < cand.dist {
                    closer_to_existing = true;
                    break;
                }
            }
            if !closer_to_existing {
                selected.push(cand.node_id);
                selected_vecs.push(cand_node.vector);
            } else {
                pruned.push(cand.node_id);
            }
        }

        for pid in pruned {
            if selected.len() >= max_m {
                break;
            }
            selected.push(pid);
        }

        Ok(selected)
    }
}

/// Insert (or replace) a document's vector inside the transactional CoW HNSW index.
pub fn hnsw_insert<W: KvWrite>(
    kv: &mut W,
    coll: &str,
    field: &str,
    cfg: VectorIndexConfig,
    doc_id: &str,
    raw_vector: &[f32],
) -> Result<()> {
    if raw_vector.len() != cfg.dim as usize {
        return Err(CoreError::VectorDimensionMismatch {
            expected: cfg.dim as usize,
            got: raw_vector.len(),
        });
    }

    // If `doc_id` already has an active vector node, tombstone it first.
    hnsw_delete(kv, coll, field, doc_id)?;

    let meta_k = vec_meta_key(coll, field);
    let mut meta = match kv.kv_get(&meta_k)? {
        Some(bytes) => HnswMeta::decode(&bytes)?,
        None => HnswMeta::from_config(cfg),
    };

    let node_id = meta.next_node_id;
    meta.next_node_id += 1;
    meta.active_count += 1;

    let level = deterministic_level(node_id, meta.m);
    let stored_vec = StoredVector::from_slice(raw_vector, meta.quantization);
    let mut new_node = HnswNode {
        node_id,
        doc_id: doc_id.to_string(),
        level,
        deleted: false,
        vector: stored_vec,
        layers: vec![Vec::new(); (level as usize) + 1],
    };

    if let Some(ep_id) = meta.entry_point {
        let updated_neighbors: Vec<(u64, Vec<u8>)> = {
            let mut ctx = HnswCtx::new(&*kv, coll, field, meta.metric);
            let mut curr_ep = ep_id;
            let top_level = meta.max_level as usize;
            let target_level = level as usize;

            // Phase 1: Greedy descent from top_level down to target_level + 1 with ef = 1.
            for lc in (target_level + 1..=top_level).rev() {
                let best = ctx.search_layer(raw_vector, curr_ep, 1, lc)?;
                if let Some(first) = best.first() {
                    curr_ep = first.node_id;
                }
            }

            // Phase 2: Bidirectional link construction from min(level, max_level) down to 0.
            let mut modified_neighbors: HashSet<u64> = HashSet::new();
            for lc in (0..=target_level.min(top_level)).rev() {
                let candidates =
                    ctx.search_layer(raw_vector, curr_ep, meta.ef_construction as usize, lc)?;

                let max_m = if lc == 0 {
                    meta.m_max0 as usize
                } else {
                    meta.m as usize
                };
                let neighbors = ctx.select_neighbors_heuristic(&candidates, max_m)?;

                new_node.layers[lc] = neighbors.clone();

                // Connect each selected neighbor back to `node_id` and prune if degree > max_m.
                for &nbr_id in &neighbors {
                    if let Some(mut nbr_node) = ctx.load_node(nbr_id)? {
                        if lc < nbr_node.layers.len() {
                            if !nbr_node.layers[lc].contains(&node_id) {
                                nbr_node.layers[lc].push(node_id);
                            }
                            if nbr_node.layers[lc].len() > max_m {
                                let nbr_f32 = nbr_node.vector.to_f32_vec();
                                let mut scored: Vec<Candidate> =
                                    Vec::with_capacity(nbr_node.layers[lc].len());
                                for &adj_id in &nbr_node.layers[lc] {
                                    let d = if adj_id == node_id {
                                        new_node.vector.distance_to(&nbr_f32, meta.metric)
                                    } else if let Some(adj_node) = ctx.load_node(adj_id)? {
                                        adj_node.vector.distance_to(&nbr_f32, meta.metric)
                                    } else {
                                        continue;
                                    };
                                    scored.push(Candidate {
                                        dist: d,
                                        node_id: adj_id,
                                    });
                                }
                                scored.sort();
                                ctx.cache.insert(node_id, new_node.clone());
                                nbr_node.layers[lc] =
                                    ctx.select_neighbors_heuristic(&scored, max_m)?;
                            }
                            ctx.cache.insert(nbr_id, nbr_node);
                            modified_neighbors.insert(nbr_id);
                        }
                    }
                }

                if let Some(closest) = candidates.first() {
                    curr_ep = closest.node_id;
                }
            }

            modified_neighbors
                .into_iter()
                .filter_map(|id| ctx.cache.get(&id).map(|n| (id, n.encode())))
                .collect()
        };

        for (nbr_id, encoded) in updated_neighbors {
            kv.kv_put(vec_node_key(coll, field, nbr_id), encoded);
        }

        if level > meta.max_level {
            meta.entry_point = Some(node_id);
            meta.max_level = level;
        }
    } else {
        meta.entry_point = Some(node_id);
        meta.max_level = level;
    }

    kv.kv_put(vec_node_key(coll, field, node_id), new_node.encode());
    kv.kv_put(
        vec_doc_to_node_key(coll, field, doc_id),
        node_id.to_le_bytes().to_vec(),
    );
    kv.kv_put(meta_k, meta.encode());
    Ok(())
}

/// Tombstone an existing document's vector node (preserving HNSW routing connectivity).
pub fn hnsw_delete<W: KvWrite>(
    kv: &mut W,
    coll: &str,
    field: &str,
    doc_id: &str,
) -> Result<bool> {
    let map_k = vec_doc_to_node_key(coll, field, doc_id);
    let Some(id_bytes) = kv.kv_get(&map_k)? else {
        return Ok(false);
    };
    if id_bytes.len() != 8 {
        return Err(CoreError::InvalidEncoding("invalid hnsw node_id".into()));
    }
    let node_id = u64::from_le_bytes(id_bytes.try_into().unwrap());
    kv.kv_delete(map_k);

    let node_k = vec_node_key(coll, field, node_id);
    if let Some(node_bytes) = kv.kv_get(&node_k)? {
        let mut node = HnswNode::decode(&node_bytes)?;
        if !node.deleted {
            node.deleted = true;
            kv.kv_put(node_k, node.encode());

            let meta_k = vec_meta_key(coll, field);
            if let Some(meta_bytes) = kv.kv_get(&meta_k)? {
                let mut meta = HnswMeta::decode(&meta_bytes)?;
                meta.active_count = meta.active_count.saturating_sub(1);
                kv.kv_put(meta_k, meta.encode());
            }
        }
    }

    Ok(true)
}

/// Search the persistent CoW HNSW index for the nearest non-deleted vectors.
/// Returns `(doc_id, similarity_score)` pairs sorted by descending similarity.
pub fn hnsw_search<R: KvRead>(
    kv: &R,
    coll: &str,
    field: &str,
    query: &[f32],
    limit: usize,
    ef_search: usize,
) -> Result<Vec<(String, f64)>> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let Some(meta_bytes) = kv.kv_get(&vec_meta_key(coll, field))? else {
        return Ok(Vec::new());
    };
    let meta = HnswMeta::decode(&meta_bytes)?;
    if query.len() != meta.dim as usize {
        return Err(CoreError::VectorDimensionMismatch {
            expected: meta.dim as usize,
            got: query.len(),
        });
    }
    let Some(mut curr_ep) = meta.entry_point else {
        return Ok(Vec::new());
    };
    if meta.active_count == 0 {
        return Ok(Vec::new());
    }

    let mut ctx = HnswCtx::new(kv, coll, field, meta.metric);

    // Greedy descent on upper layers (ef = 1).
    for lc in (1..=meta.max_level as usize).rev() {
        let best = ctx.search_layer(query, curr_ep, 1, lc)?;
        if let Some(first) = best.first() {
            curr_ep = first.node_id;
        }
    }

    // Beam search on layer 0.
    let ef = ef_search.max(limit * 2).max(16);
    let candidates = ctx.search_layer(query, curr_ep, ef, 0)?;

    let mut hits = Vec::with_capacity(limit.min(candidates.len()));
    for cand in candidates {
        if let Some(node) = ctx.cache.get(&cand.node_id) {
            if node.deleted {
                continue;
            }
            let sim = distance_to_similarity(cand.dist, meta.metric);
            hits.push((node.doc_id.clone(), sim));
            if hits.len() >= limit {
                break;
            }
        }
    }

    Ok(hits)
}
