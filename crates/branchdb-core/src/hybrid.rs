//! 4-Model Hybrid Search & GraphRAG Fusion Engine.
//!
//! Combines up to four signals in a single branch-consistent query:
//! 1. **Metadata `Filter`** (structured predicates)
//! 2. **Okapi BM25 Full-Text** (CJK + English lexical relevance)
//! 3. **Persistent CoW HNSW Vector Search** (semantic similarity)
//! 4. **Property Graph k-Hop Expansion (GraphRAG)** (neighborhood proximity boost from top seed docs)
//!
//! Signals are merged using **Reciprocal Rank Fusion (RRF)** or configurable weighted fusion,
//! returning full per-signal score breakdowns (`HybridHit`) for transparent RAG debugging.

use std::collections::HashMap;

use crate::engine::BranchView;
use crate::error::Result;
use crate::filter::Filter;
use crate::graph::Direction;
use crate::value::Document;

/// Score fusion strategy combining BM25, Vector, and GraphRAG signals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FusionStrategy {
    /// Reciprocal Rank Fusion: `sum(weight_i / (k + rank_i))` (scale-invariant, default `k = 60.0`).
    Rrf { k: f64 },
    /// Linear weighted sum of min-max normalized per-signal scores.
    Weighted {
        fts_weight: f64,
        vector_weight: f64,
        graph_weight: f64,
    },
}

impl Default for FusionStrategy {
    fn default() -> Self {
        FusionStrategy::Rrf { k: 60.0 }
    }
}

/// GraphRAG neighborhood expansion configuration.
#[derive(Debug, Clone)]
pub struct GraphExpandConfig {
    pub max_hops: usize,
    pub label: Option<String>,
    pub direction: Direction,
    /// Number of top seed hits from BM25/Vector to expand along graph edges.
    pub seed_limit: usize,
    /// Relative fusion weight for graph proximity signal.
    pub weight: f64,
}

impl Default for GraphExpandConfig {
    fn default() -> Self {
        Self {
            max_hops: 1,
            label: None,
            direction: Direction::Both,
            seed_limit: 5,
            weight: 0.6,
        }
    }
}

/// Result returned by `HybridQuery::execute()` with per-signal score explainability.
#[derive(Debug, Clone, PartialEq)]
pub struct HybridHit {
    pub doc: Document,
    pub score: f64,
    pub fts_score: Option<f64>,
    pub vector_score: Option<f64>,
    pub graph_score: Option<f64>,
}

/// Fluent builder for 4-model hybrid & GraphRAG queries on a `BranchView`.
pub struct HybridQuery<'a> {
    view: &'a BranchView,
    collection: String,
    filter: Option<Filter>,
    fts: Option<(String, String)>,
    vector: Option<(String, Vec<f32>, usize)>,
    graph: Option<GraphExpandConfig>,
    fusion: FusionStrategy,
    limit: usize,
}

impl<'a> HybridQuery<'a> {
    pub(crate) fn new(view: &'a BranchView, collection: impl Into<String>) -> Self {
        Self {
            view,
            collection: collection.into(),
            filter: None,
            fts: None,
            vector: None,
            graph: None,
            fusion: FusionStrategy::default(),
            limit: 10,
        }
    }

    pub fn filter(mut self, filter: Filter) -> Self {
        self.filter = Some(filter);
        self
    }

    pub fn full_text(mut self, field: impl Into<String>, query: impl Into<String>) -> Self {
        self.fts = Some((field.into(), query.into()));
        self
    }

    pub fn vector(mut self, field: impl Into<String>, query: Vec<f32>) -> Self {
        self.vector = Some((field.into(), query, 64));
        self
    }

    pub fn ef_search(mut self, ef: usize) -> Self {
        if let Some((_, _, ref mut current_ef)) = self.vector {
            *current_ef = ef;
        }
        self
    }

    pub fn graph_expand(
        mut self,
        max_hops: usize,
        label: Option<String>,
        direction: Direction,
    ) -> Self {
        self.graph = Some(GraphExpandConfig {
            max_hops,
            label,
            direction,
            ..GraphExpandConfig::default()
        });
        self
    }

    pub fn graph_config(mut self, config: GraphExpandConfig) -> Self {
        self.graph = Some(config);
        self
    }

    pub fn fusion(mut self, fusion: FusionStrategy) -> Self {
        self.fusion = fusion;
        self
    }

    pub fn limit(mut self, limit: usize) -> Self {
        self.limit = limit;
        self
    }

    /// Execute the hybrid query and fuse all configured signals.
    pub fn execute(self) -> Result<Vec<HybridHit>> {
        if self.limit == 0 {
            return Ok(Vec::new());
        }

        let candidate_pool = (self.limit * 4).max(32);

        // 1. Lexical signal: BM25 full-text search
        let fts_hits: Vec<(String, f64)> = if let Some((ref field, ref text)) = self.fts {
            self.view
                .search_text(
                    &self.collection,
                    field,
                    text,
                    self.filter.as_ref(),
                    candidate_pool,
                )?
                .into_iter()
                .map(|h| (h.doc.id, h.score))
                .collect()
        } else {
            Vec::new()
        };

        // 2. Semantic signal: persistent CoW HNSW vector search
        let vec_hits: Vec<(String, f64)> = if let Some((ref field, ref qvec, ef)) = self.vector {
            self.view
                .search_vector(
                    &self.collection,
                    field,
                    qvec,
                    self.filter.as_ref(),
                    candidate_pool,
                    ef.max(candidate_pool),
                )?
                .into_iter()
                .map(|h| (h.doc.id, h.score))
                .collect()
        } else {
            Vec::new()
        };

        // 3. Structural signal (GraphRAG): expand top seed docs along Property Graph edges
        let mut graph_scores: HashMap<String, f64> = HashMap::new();
        if let Some(ref gcfg) = self.graph {
            if gcfg.max_hops > 0 {
                let mut seeds: Vec<String> = Vec::new();
                for (id, _) in fts_hits.iter().take(gcfg.seed_limit) {
                    if !seeds.contains(id) {
                        seeds.push(id.clone());
                    }
                }
                for (id, _) in vec_hits.iter().take(gcfg.seed_limit) {
                    if !seeds.contains(id) {
                        seeds.push(id.clone());
                    }
                }

                for seed in seeds {
                    let reached = self.view.traverse_bfs(
                        &seed,
                        gcfg.max_hops,
                        gcfg.label.as_deref(),
                        gcfg.direction,
                    )?;
                    for node in reached {
                        // Closer hops & higher edge weights contribute stronger GraphRAG signal.
                        let contrib = node.via_edge.weight.max(0.1) / (node.depth as f64);
                        *graph_scores.entry(node.node_id).or_insert(0.0) += contrib;
                    }
                }
            }
        }

        let mut graph_hits: Vec<(String, f64)> = graph_scores.into_iter().collect();
        graph_hits.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });

        // If neither FTS nor Vector was provided, fall back to metadata filter / collection list.
        if self.fts.is_none() && self.vector.is_none() {
            let docs = match self.filter {
                Some(ref f) => self.view.find_docs(&self.collection, f, Some(self.limit))?,
                None => self.view.list_docs(&self.collection, Some(self.limit))?,
            };
            return Ok(docs
                .into_iter()
                .map(|doc| HybridHit {
                    doc,
                    score: 1.0,
                    fts_score: None,
                    vector_score: None,
                    graph_score: None,
                })
                .collect());
        }

        // 4. Fuse signals via RRF or Weighted normalization.
        struct Acc {
            fused: f64,
            fts_score: Option<f64>,
            vector_score: Option<f64>,
            graph_score: Option<f64>,
        }

        fn entry_for<'m>(map: &'m mut HashMap<String, Acc>, id: &str) -> &'m mut Acc {
            map.entry(id.to_string()).or_insert(Acc {
                fused: 0.0,
                fts_score: None,
                vector_score: None,
                graph_score: None,
            })
        }

        let mut acc_map: HashMap<String, Acc> = HashMap::new();

        let graph_rrf_weight = self.graph.as_ref().map_or(0.6, |g| g.weight);

        match self.fusion {
            FusionStrategy::Rrf { k } => {
                for (rank, (id, raw)) in fts_hits.iter().enumerate() {
                    let e = entry_for(&mut acc_map, id);
                    e.fts_score = Some(*raw);
                    e.fused += 1.0 / (k + (rank as f64) + 1.0);
                }
                for (rank, (id, raw)) in vec_hits.iter().enumerate() {
                    let e = entry_for(&mut acc_map, id);
                    e.vector_score = Some(*raw);
                    e.fused += 1.0 / (k + (rank as f64) + 1.0);
                }
                for (rank, (id, raw)) in graph_hits.iter().enumerate() {
                    let e = entry_for(&mut acc_map, id);
                    e.graph_score = Some(*raw);
                    e.fused += graph_rrf_weight / (k + (rank as f64) + 1.0);
                }
            }
            FusionStrategy::Weighted {
                fts_weight,
                vector_weight,
                graph_weight,
            } => {
                let norm_fts = normalize_scores(&fts_hits);
                let norm_vec = normalize_scores(&vec_hits);
                let norm_graph = normalize_scores(&graph_hits);

                for ((id, raw), norm) in fts_hits.iter().zip(norm_fts) {
                    let e = entry_for(&mut acc_map, id);
                    e.fts_score = Some(*raw);
                    e.fused += fts_weight * norm;
                }
                for ((id, raw), norm) in vec_hits.iter().zip(norm_vec) {
                    let e = entry_for(&mut acc_map, id);
                    e.vector_score = Some(*raw);
                    e.fused += vector_weight * norm;
                }
                for ((id, raw), norm) in graph_hits.iter().zip(norm_graph) {
                    let e = entry_for(&mut acc_map, id);
                    e.graph_score = Some(*raw);
                    e.fused += graph_weight * norm;
                }
            }
        }

        let mut ranked: Vec<(String, Acc)> = acc_map.into_iter().collect();
        ranked.sort_by(|a, b| {
            b.1.fused
                .partial_cmp(&a.1.fused)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });

        // Hydrate documents & enforce filter (also guards graph-expanded neighbors!).
        let mut results = Vec::with_capacity(self.limit);
        for (doc_id, acc) in ranked {
            let Some(doc) = self.view.get_doc(&self.collection, &doc_id)? else {
                continue;
            };
            if let Some(ref f) = self.filter {
                if !f.matches(&doc) {
                    continue;
                }
            }
            results.push(HybridHit {
                doc,
                score: acc.fused,
                fts_score: acc.fts_score,
                vector_score: acc.vector_score,
                graph_score: acc.graph_score,
            });
            if results.len() >= self.limit {
                break;
            }
        }

        Ok(results)
    }
}

fn normalize_scores(hits: &[(String, f64)]) -> Vec<f64> {
    if hits.is_empty() {
        return Vec::new();
    }
    let min = hits.iter().map(|(_, s)| *s).fold(f64::INFINITY, f64::min);
    let max = hits.iter().map(|(_, s)| *s).fold(f64::NEG_INFINITY, f64::max);
    let span = max - min;
    if span <= f64::EPSILON {
        vec![1.0; hits.len()]
    } else {
        hits.iter().map(|(_, s)| (*s - min) / span).collect()
    }
}
