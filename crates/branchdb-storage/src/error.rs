use std::fmt;

use crate::page::PageId;

/// Result alias used throughout `branchdb-storage`.
pub type Result<T> = std::result::Result<T, StorageError>;

/// Errors produced by the BranchDB storage engine.
#[derive(Debug)]
pub enum StorageError {
    Io(std::io::Error),
    InvalidMagic,
    UnsupportedVersion(u32),
    InvalidPageSize(u32),
    CorruptedMeta(String),
    CorruptedPage { page_id: PageId, reason: String },
    KeyTooLarge { len: usize, max: usize },
    ValueTooLarge { len: usize, max: usize },
    InvalidBranchName(String),
    BranchAlreadyExists(String),
    BranchNotFound(String),
    CommitNotFound(u64),
    CannotDeleteProtectedBranch(String),
    MergeConflict { keys: Vec<Vec<u8>> },
    InvalidData(String),
}

impl fmt::Display for StorageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StorageError::Io(e) => write!(f, "I/O error: {e}"),
            StorageError::InvalidMagic => write!(f, "invalid BranchDB file magic header"),
            StorageError::UnsupportedVersion(v) => {
                write!(f, "unsupported BranchDB format version: {v}")
            }
            StorageError::InvalidPageSize(s) => write!(f, "invalid page size: {s}"),
            StorageError::CorruptedMeta(msg) => write!(f, "corrupted meta pages: {msg}"),
            StorageError::CorruptedPage { page_id, reason } => {
                write!(f, "corrupted page {page_id}: {reason}")
            }
            StorageError::KeyTooLarge { len, max } => {
                write!(f, "key length {len} exceeds maximum {max} bytes")
            }
            StorageError::ValueTooLarge { len, max } => {
                write!(f, "value length {len} exceeds maximum {max} bytes")
            }
            StorageError::InvalidBranchName(name) => write!(f, "invalid branch name: '{name}'"),
            StorageError::BranchAlreadyExists(name) => {
                write!(f, "branch '{name}' already exists")
            }
            StorageError::BranchNotFound(name) => write!(f, "branch '{name}' not found"),
            StorageError::CommitNotFound(id) => write!(f, "commit {id} not found"),
            StorageError::CannotDeleteProtectedBranch(name) => {
                write!(f, "cannot delete protected branch '{name}'")
            }
            StorageError::MergeConflict { keys } => {
                write!(f, "merge conflict on {} key(s)", keys.len())
            }
            StorageError::InvalidData(msg) => write!(f, "invalid encoded data: {msg}"),
        }
    }
}

impl std::error::Error for StorageError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            StorageError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for StorageError {
    fn from(value: std::io::Error) -> Self {
        StorageError::Io(value)
    }
}
