//! PyO3 Python bindings for BranchDB (`import branchdb`).

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use branchdb_core::{
    BranchDb as RustBranchDb, CollectionSchema, DEFAULT_BRANCH, Direction, DistanceMetric,
    Document, Edge, FusionStrategy, MergeResult, MergeStrategy, Value, VectorIndexConfig,
    VectorQuantization,
};

fn to_py_err<E: std::fmt::Display>(e: E) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

#[pyclass(name = "BranchDb")]
struct PyBranchDb {
    inner: RustBranchDb,
}

#[pymethods]
impl PyBranchDb {
    #[staticmethod]
    fn open(path: &str) -> PyResult<Self> {
        let inner = RustBranchDb::open(path).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn set_wal_mode(&self, enabled: bool) -> PyResult<()> {
        self.inner.set_wal_mode(enabled).map_err(to_py_err)
    }

    fn checkpoint(&self) -> PyResult<usize> {
        self.inner.checkpoint().map_err(to_py_err)
    }

    #[pyo3(signature = (collection, doc_id, json_str, branch="main", fts_fields=None, indexed_fields=None, vector_field=None, vector_metric="cosine", vector_quant="sq8", message=None))]
    #[allow(clippy::too_many_arguments)]
    fn put_doc(
        &self,
        collection: &str,
        doc_id: &str,
        json_str: &str,
        branch: &str,
        fts_fields: Option<Vec<String>>,
        indexed_fields: Option<Vec<String>>,
        vector_field: Option<String>,
        vector_metric: &str,
        vector_quant: &str,
        message: Option<&str>,
    ) -> PyResult<u64> {
        let doc = Document::from_json(doc_id, json_str).map_err(to_py_err)?;
        let mut schema = CollectionSchema::new();
        let mut configure = false;

        if let Some(fts) = fts_fields {
            configure = true;
            for f in fts {
                schema = schema.with_fts(f);
            }
        }
        if let Some(idxs) = indexed_fields {
            configure = true;
            for f in idxs {
                schema = schema.with_index(f);
            }
        }
        if let Some(vfield) = vector_field {
            configure = true;
            let dim = match doc.get(&vfield) {
                Some(Value::Array(a)) => a.len() as u32,
                _ => {
                    return Err(PyRuntimeError::new_err(format!(
                        "document missing array vector field '{vfield}'"
                    )));
                }
            };
            let metric = DistanceMetric::from_str_name(vector_metric).map_err(to_py_err)?;
            let quant = VectorQuantization::from_str_name(vector_quant).map_err(to_py_err)?;
            schema = schema.with_vector(
                vfield,
                VectorIndexConfig::new(dim, metric).with_quantization(quant),
            );
        }

        let mut tx = self.inner.begin_write(branch).map_err(to_py_err)?;
        if configure {
            tx.configure_collection(collection, schema)
                .map_err(to_py_err)?;
        }
        tx.put_doc(collection, &doc).map_err(to_py_err)?;
        let msg = message.unwrap_or("python put_doc");
        tx.commit(msg).map_err(to_py_err)
    }

    #[pyo3(signature = (collection, doc_id, branch="main"))]
    fn get_doc(&self, collection: &str, doc_id: &str, branch: &str) -> PyResult<Option<String>> {
        let view = self.inner.view(branch).map_err(to_py_err)?;
        Ok(view
            .get_doc(collection, doc_id)
            .map_err(to_py_err)?
            .map(|d| d.to_json()))
    }

    #[pyo3(signature = (src, label, dst, weight=1.0, branch="main"))]
    fn put_edge(
        &self,
        src: &str,
        label: &str,
        dst: &str,
        weight: f64,
        branch: &str,
    ) -> PyResult<u64> {
        let mut tx = self.inner.begin_write(branch).map_err(to_py_err)?;
        tx.put_edge(&Edge::new(src, label, dst).with_weight(weight))
            .map_err(to_py_err)?;
        tx.commit("python put_edge").map_err(to_py_err)
    }

    #[pyo3(signature = (name, from_branch="main"))]
    fn create_branch(&self, name: &str, from_branch: &str) -> PyResult<u64> {
        self.inner
            .create_branch(name, from_branch)
            .map_err(to_py_err)
    }

    fn delete_branch(&self, name: &str) -> PyResult<()> {
        self.inner.delete_branch(name).map_err(to_py_err)
    }

    fn reset_branch(&self, branch: &str, commit_id: u64) -> PyResult<()> {
        self.inner
            .reset_branch(branch, commit_id)
            .map_err(to_py_err)
    }

    fn list_branches(&self) -> PyResult<Vec<(String, u64)>> {
        self.inner.list_branches().map_err(to_py_err)
    }

    #[pyo3(signature = (source, target=DEFAULT_BRANCH, strategy="fail"))]
    fn merge(&self, source: &str, target: &str, strategy: &str) -> PyResult<String> {
        let strat = match strategy {
            "fail" => MergeStrategy::FailOnConflict,
            "source" => MergeStrategy::PreferSource,
            "target" => MergeStrategy::PreferTarget,
            other => {
                return Err(PyRuntimeError::new_err(format!(
                    "unknown strategy '{other}'"
                )));
            }
        };
        let res = self
            .inner
            .merge(source, target, strat, None)
            .map_err(to_py_err)?;
        Ok(match res {
            MergeResult::AlreadyUpToDate { commit_id } => format!("up_to_date:{commit_id}"),
            MergeResult::FastForward { commit_id } => format!("fast_forward:{commit_id}"),
            MergeResult::Merged { commit_id, .. } => format!("merged:{commit_id}"),
        })
    }

    #[pyo3(signature = (collection, fts_field=None, query=None, vector_field=None, query_vector=None, graph_hops=0, branch="main", limit=10))]
    #[allow(clippy::too_many_arguments)]
    fn hybrid_search(
        &self,
        collection: &str,
        fts_field: Option<String>,
        query: Option<String>,
        vector_field: Option<String>,
        query_vector: Option<Vec<f32>>,
        graph_hops: usize,
        branch: &str,
        limit: usize,
    ) -> PyResult<Vec<(String, f64, String)>> {
        let view = self.inner.view(branch).map_err(to_py_err)?;
        let mut q = view
            .hybrid_query(collection)
            .fusion(FusionStrategy::Rrf { k: 60.0 })
            .limit(limit);
        if let (Some(ff), Some(text)) = (fts_field, query) {
            q = q.full_text(ff, text);
        }
        if let (Some(vf), Some(vec)) = (vector_field, query_vector) {
            q = q.vector(vf, vec);
        }
        if graph_hops > 0 {
            q = q.graph_expand(graph_hops, None, Direction::Both);
        }
        let hits = q.execute().map_err(to_py_err)?;
        Ok(hits
            .into_iter()
            .map(|h| (h.doc.id, h.score, h.doc.to_json()))
            .collect())
    }

    /// Execute a Branch-Aware Hybrid SQL SELECT statement and return JSON row strings.
    fn query_sql(&self, sql: &str) -> PyResult<Vec<String>> {
        let res = self.inner.query_sql(sql).map_err(to_py_err)?;
        Ok(res.rows.into_iter().map(|r| r.to_json()).collect())
    }
}

#[pymodule]
fn branchdb(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBranchDb>()?;
    Ok(())
}
