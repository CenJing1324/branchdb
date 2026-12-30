//! `branchdb-core`: Multi-model layer (Documents, Scalar Indexes, Property Graph, BM25 FTS,
//! Persistent CoW HNSW Vectors, and 4-Model Hybrid / GraphRAG Fusion) sharing `branchdb-storage`.

pub mod engine;
pub mod error;
pub mod filter;
pub mod fts;
pub mod graph;
pub mod hnsw;
pub mod hybrid;
pub mod keyspace;
pub mod schema;
pub mod semantic;
pub mod sql;
pub mod tokenizer;
pub mod value;
pub mod vector;

pub use branchdb_storage::{
    CommitId, CommitRecord, DEFAULT_BRANCH, DbStats, DiffEntry, DiffStats, GcReport, MergeResult,
    MergeStrategy, StorageError,
};
pub use engine::{BranchDb, BranchView, MultiModelTxn, SearchHit};
pub use error::{CoreError, Result};
pub use filter::Filter;
pub use graph::{Direction, Edge, TraversalNode};
pub use hybrid::{FusionStrategy, GraphExpandConfig, HybridHit, HybridQuery};
pub use schema::{CollectionSchema, VectorIndexConfig};
pub use semantic::{
    DocChange, EdgeChange, FieldDiff, RawKvChange, SchemaChange, SemanticDiff, format_conflict_key,
};
pub use sql::{SqlResult, SqlRow};
pub use value::{Document, Value};
pub use vector::{DistanceMetric, StoredVector, VectorQuantization, parse_vector_json};
