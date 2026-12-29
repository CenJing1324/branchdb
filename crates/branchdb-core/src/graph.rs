//! Property Graph layer: directed, labeled, weighted edges stored as dual Out/In
//! adjacency lists in the CoW B+Tree, supporting fast 1-hop neighbor queries and k-hop BFS.

use std::collections::{HashSet, VecDeque};

use branchdb_storage::Snapshot;

use crate::error::{CoreError, Result};
use crate::keyspace::{
    NS_EDGE_IN, NS_EDGE_OUT, edge_prefix, parse_edge_key_suffix,
};
use crate::value::Value;

/// Edge traversal direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    Out,
    In,
    Both,
}

/// Directed, labeled, weighted property graph edge.
#[derive(Debug, Clone, PartialEq)]
pub struct Edge {
    pub src: String,
    pub label: String,
    pub dst: String,
    pub weight: f64,
    pub properties: Value,
}

impl Edge {
    pub fn new(
        src: impl Into<String>,
        label: impl Into<String>,
        dst: impl Into<String>,
    ) -> Self {
        Self {
            src: src.into(),
            label: label.into(),
            dst: dst.into(),
            weight: 1.0,
            properties: Value::Null,
        }
    }

    pub fn with_weight(mut self, weight: f64) -> Self {
        self.weight = weight;
        self
    }

    pub fn with_properties(mut self, properties: Value) -> Self {
        self.properties = properties;
        self
    }

    pub fn encode_payload(&self) -> Vec<u8> {
        let prop_bytes = self.properties.encode();
        let mut buf = Vec::with_capacity(8 + prop_bytes.len());
        buf.extend_from_slice(&self.weight.to_le_bytes());
        buf.extend_from_slice(&prop_bytes);
        buf
    }

    pub fn decode_payload(buf: &[u8]) -> Result<(f64, Value)> {
        if buf.len() < 8 {
            return Err(CoreError::InvalidEncoding("truncated edge payload".into()));
        }
        let weight = f64::from_le_bytes(buf[0..8].try_into().unwrap());
        let properties = Value::decode(&buf[8..])?;
        Ok((weight, properties))
    }
}

/// Result entry produced by k-hop BFS graph traversal (foundation for GraphRAG).
#[derive(Debug, Clone, PartialEq)]
pub struct TraversalNode {
    pub node_id: String,
    pub depth: usize,
    /// Edge through which this node was first discovered.
    pub via_edge: Edge,
}

/// Query immediate neighbors of `node_id` in the given `direction`, optionally filtered by `label`.
pub fn query_neighbors(
    snap: &Snapshot,
    node_id: &str,
    label: Option<&str>,
    direction: Direction,
) -> Result<Vec<Edge>> {
    let mut edges = Vec::new();

    if matches!(direction, Direction::Out | Direction::Both) {
        let prefix = edge_prefix(NS_EDGE_OUT, node_id, label);
        for (k, v) in snap.prefix_scan(&prefix)? {
            if let Some((lbl, dst)) = parse_edge_key_suffix(node_id, &k) {
                let (weight, properties) = Edge::decode_payload(&v)?;
                edges.push(Edge {
                    src: node_id.to_string(),
                    label: lbl,
                    dst,
                    weight,
                    properties,
                });
            }
        }
    }

    if matches!(direction, Direction::In | Direction::Both) {
        let prefix = edge_prefix(NS_EDGE_IN, node_id, label);
        for (k, v) in snap.prefix_scan(&prefix)? {
            if let Some((lbl, src)) = parse_edge_key_suffix(node_id, &k) {
                let (weight, properties) = Edge::decode_payload(&v)?;
                edges.push(Edge {
                    src,
                    label: lbl,
                    dst: node_id.to_string(),
                    weight,
                    properties,
                });
            }
        }
    }

    Ok(edges)
}

/// Breadth-first k-hop neighborhood traversal starting from `start_id`.
/// Returns all discovered neighbor nodes up to `max_hops` (excluding `start_id` itself).
pub fn traverse_bfs(
    snap: &Snapshot,
    start_id: &str,
    max_hops: usize,
    label: Option<&str>,
    direction: Direction,
) -> Result<Vec<TraversalNode>> {
    if max_hops == 0 {
        return Ok(Vec::new());
    }

    let mut visited: HashSet<String> = HashSet::new();
    let mut queue: VecDeque<(String, usize)> = VecDeque::new();
    let mut results: Vec<TraversalNode> = Vec::new();

    visited.insert(start_id.to_string());
    queue.push_back((start_id.to_string(), 0));

    while let Some((curr, depth)) = queue.pop_front() {
        if depth >= max_hops {
            continue;
        }
        let edges = query_neighbors(snap, &curr, label, direction)?;
        for edge in edges {
            let next_id = if edge.src == curr {
                edge.dst.clone()
            } else {
                edge.src.clone()
            };
            if visited.insert(next_id.clone()) {
                let next_depth = depth + 1;
                results.push(TraversalNode {
                    node_id: next_id.clone(),
                    depth: next_depth,
                    via_edge: edge,
                });
                if next_depth < max_hops {
                    queue.push_back((next_id, next_depth));
                }
            }
        }
    }

    Ok(results)
}
