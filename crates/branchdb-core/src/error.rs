use std::fmt;

use branchdb_storage::StorageError;

pub type Result<T> = std::result::Result<T, CoreError>;

#[derive(Debug)]
pub enum CoreError {
    Storage(StorageError),
    InvalidJson(String),
    InvalidIdentifier(String),
    InvalidEncoding(String),
    CollectionNotFound(String),
    FieldNotIndexed { collection: String, field: String },
    VectorDimensionMismatch { expected: usize, got: usize },
    InvalidSql(String),
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CoreError::Storage(e) => write!(f, "storage error: {e}"),
            CoreError::InvalidJson(msg) => write!(f, "invalid JSON: {msg}"),
            CoreError::InvalidIdentifier(msg) => write!(f, "invalid identifier: {msg}"),
            CoreError::InvalidEncoding(msg) => write!(f, "invalid binary encoding: {msg}"),
            CoreError::CollectionNotFound(c) => write!(f, "collection '{c}' not found"),
            CoreError::FieldNotIndexed { collection, field } => {
                write!(f, "field '{field}' is not indexed in collection '{collection}'")
            }
            CoreError::VectorDimensionMismatch { expected, got } => {
                write!(f, "vector dimension mismatch: expected {expected}, got {got}")
            }
            CoreError::InvalidSql(msg) => write!(f, "SQL error: {msg}"),
        }
    }
}

impl std::error::Error for CoreError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            CoreError::Storage(e) => Some(e),
            _ => None,
        }
    }
}

impl From<StorageError> for CoreError {
    fn from(value: StorageError) -> Self {
        CoreError::Storage(value)
    }
}
