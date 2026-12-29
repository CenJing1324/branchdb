//! Composable metadata filter predicates with automatic secondary index pushdown planning.

use std::cmp::Ordering;

use crate::schema::CollectionSchema;
use crate::value::{Document, Value};

/// Composable filter AST evaluated against documents (and pushed down to secondary indexes when possible).
#[derive(Debug, Clone, PartialEq)]
pub enum Filter {
    Eq(String, Value),
    Ne(String, Value),
    Gt(String, Value),
    Gte(String, Value),
    Lt(String, Value),
    Lte(String, Value),
    /// Matches if string field contains substring, or array field contains equal element.
    Contains(String, Value),
    And(Vec<Filter>),
    Or(Vec<Filter>),
    Not(Box<Filter>),
}

impl Filter {
    pub fn eq(field: impl Into<String>, val: impl Into<Value>) -> Self {
        Filter::Eq(field.into(), val.into())
    }

    pub fn ne(field: impl Into<String>, val: impl Into<Value>) -> Self {
        Filter::Ne(field.into(), val.into())
    }

    pub fn gt(field: impl Into<String>, val: impl Into<Value>) -> Self {
        Filter::Gt(field.into(), val.into())
    }

    pub fn gte(field: impl Into<String>, val: impl Into<Value>) -> Self {
        Filter::Gte(field.into(), val.into())
    }

    pub fn lt(field: impl Into<String>, val: impl Into<Value>) -> Self {
        Filter::Lt(field.into(), val.into())
    }

    pub fn lte(field: impl Into<String>, val: impl Into<Value>) -> Self {
        Filter::Lte(field.into(), val.into())
    }

    pub fn contains(field: impl Into<String>, val: impl Into<Value>) -> Self {
        Filter::Contains(field.into(), val.into())
    }

    pub fn and(self, other: Filter) -> Self {
        match self {
            Filter::And(mut items) => {
                items.push(other);
                Filter::And(items)
            }
            lhs => Filter::And(vec![lhs, other]),
        }
    }

    pub fn or(self, other: Filter) -> Self {
        match self {
            Filter::Or(mut items) => {
                items.push(other);
                Filter::Or(items)
            }
            lhs => Filter::Or(vec![lhs, other]),
        }
    }

    pub fn negate(self) -> Self {
        Filter::Not(Box::new(self))
    }

    /// Evaluate the filter predicate against an in-memory `Document`.
    pub fn matches(&self, doc: &Document) -> bool {
        match self {
            Filter::Eq(f, target) => doc
                .get(f)
                .and_then(|v| v.compare_scalar(target))
                .is_some_and(|o| o == Ordering::Equal),
            Filter::Ne(f, target) => doc
                .get(f)
                .and_then(|v| v.compare_scalar(target))
                .is_none_or(|o| o != Ordering::Equal),
            Filter::Gt(f, target) => doc
                .get(f)
                .and_then(|v| v.compare_scalar(target))
                .is_some_and(|o| o == Ordering::Greater),
            Filter::Gte(f, target) => doc
                .get(f)
                .and_then(|v| v.compare_scalar(target))
                .is_some_and(|o| o != Ordering::Less),
            Filter::Lt(f, target) => doc
                .get(f)
                .and_then(|v| v.compare_scalar(target))
                .is_some_and(|o| o == Ordering::Less),
            Filter::Lte(f, target) => doc
                .get(f)
                .and_then(|v| v.compare_scalar(target))
                .is_some_and(|o| o != Ordering::Greater),
            Filter::Contains(f, target) => match (doc.get(f), target) {
                (Some(Value::String(haystack)), Value::String(needle)) => {
                    haystack.contains(needle.as_str())
                }
                (Some(Value::Array(items)), val) => items
                    .iter()
                    .any(|item| item.compare_scalar(val) == Some(Ordering::Equal)),
                _ => false,
            },
            Filter::And(preds) => preds.iter().all(|p| p.matches(doc)),
            Filter::Or(preds) => preds.iter().any(|p| p.matches(doc)),
            Filter::Not(inner) => !inner.matches(doc),
        }
    }
}

/// Secondary index scan plan extracted from a `Filter` when an indexed field is targeted.
#[derive(Debug, Clone)]
pub enum IndexScanPlan {
    /// Exact equality on an indexed field (`encoded_val` prefix).
    Exact { field: String, encoded_val: Vec<u8> },
    /// Range scan within the same scalar type tag (`type_tag`, optional lower/upper encoded bounds).
    Range {
        field: String,
        type_tag: u8,
        lower_inclusive: Option<Vec<u8>>,
        upper_exclusive: Option<Vec<u8>>,
    },
}

/// Try to extract a selective secondary index scan plan from `filter` given `schema`.
/// Residual predicates are always verified via `Filter::matches` after fetching candidate docs.
pub fn plan_index_scan(filter: &Filter, schema: &CollectionSchema) -> Option<IndexScanPlan> {
    match filter {
        Filter::Eq(field, val) if schema.indexed_fields.contains(field) => {
            let encoded_val = val.encode_sortable()?;
            Some(IndexScanPlan::Exact {
                field: field.clone(),
                encoded_val,
            })
        }
        Filter::Gt(field, val) | Filter::Gte(field, val)
            if schema.indexed_fields.contains(field) =>
        {
            let encoded = val.encode_sortable()?;
            let type_tag = encoded[0];
            Some(IndexScanPlan::Range {
                field: field.clone(),
                type_tag,
                lower_inclusive: Some(encoded),
                upper_exclusive: None,
            })
        }
        Filter::Lt(field, val) | Filter::Lte(field, val)
            if schema.indexed_fields.contains(field) =>
        {
            let encoded = val.encode_sortable()?;
            let type_tag = encoded[0];
            // Include exact upper bound for `Lte` by bumping the prefix upper bound;
            // residual `Filter::matches` enforces strict `<` vs `<=`.
            let upper = bump_bytes(&encoded);
            Some(IndexScanPlan::Range {
                field: field.clone(),
                type_tag,
                lower_inclusive: None,
                upper_exclusive: upper,
            })
        }
        Filter::And(children) => {
            // Prefer an Exact index lookup over a Range scan inside a conjunction.
            let mut range_fallback = None;
            for child in children {
                if let Some(plan) = plan_index_scan(child, schema) {
                    if matches!(plan, IndexScanPlan::Exact { .. }) {
                        return Some(plan);
                    }
                    if range_fallback.is_none() {
                        range_fallback = Some(plan);
                    }
                }
            }
            range_fallback
        }
        _ => None,
    }
}

fn bump_bytes(bytes: &[u8]) -> Option<Vec<u8>> {
    let mut upper = bytes.to_vec();
    while let Some(last) = upper.pop() {
        if last < 0xFF {
            upper.push(last + 1);
            return Some(upper);
        }
    }
    None
}
