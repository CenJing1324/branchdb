//! `branchdb-storage`: Single-file Copy-on-Write B+Tree storage engine with Git-like branching.

pub mod btree;
pub mod checksum;
pub mod db;
pub mod error;
pub mod page;
pub mod pager;
pub mod vcs;
pub mod wal;

pub use btree::{DiffEntry, DiffStats};
pub use db::{Database, DbStats, GcReport, Snapshot, WriteTxn};
pub use error::{Result, StorageError};
pub use page::{DEFAULT_PAGE_SIZE, PageId};
pub use vcs::{CommitId, CommitRecord, DEFAULT_BRANCH, MergeResult, MergeStrategy};
