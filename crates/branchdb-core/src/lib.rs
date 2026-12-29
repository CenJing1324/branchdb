//! `branchdb-core`: Multi-model layer (Documents, Scalar Indexes, Property Graph, BM25 FTS)
//! sharing the single-file Copy-on-Write ACID storage engine of `branchdb-storage`.

pub mod engine;
pub mod error;
pub mod filter;
pub mod fts;
pub mod graph;
pub mod keyspace;
pub mod schema;
pub mod tokenizer;
pub mod value;

pub use branchdb_storage::{
    CommitId, CommitRecord, DEFAULT_BRANCH, DbStats, DiffEntry, DiffStats, GcReport, MergeResult,
    MergeStrategy,
};
pub use engine::{BranchDb, BranchView, MultiModelTxn, SearchHit};
pub use error::{CoreError, Result};
pub use filter::Filter;
pub use graph::{Direction, Edge, TraversalNode};
pub use schema::CollectionSchema;
pub use value::{Document, Value};
