//! PyO3 Python bindings for BranchDB (`import branchdb`).

use std::collections::BTreeMap;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyList, PyString, PyTuple};

use branchdb_core::{
    BranchDb as RustBranchDb, BranchView, CollectionSchema, CoreError, DEFAULT_BRANCH, Direction,
    DistanceMetric, Document, Edge, Filter, FusionStrategy, MergeResult, MergeStrategy,
    StorageError, Value, VectorIndexConfig, VectorQuantization, format_conflict_key,
};

fn core_err_to_py(e: CoreError) -> PyErr {
    if let CoreError::Storage(StorageError::MergeConflict { keys }) = &e {
        let formatted: Vec<String> = keys.iter().map(|k| format_conflict_key(k)).collect();
        return PyRuntimeError::new_err(format!(
            "merge conflict on {} entity/key(s): [{}]",
            formatted.len(),
            formatted.join(", ")
        ));
    }
    PyRuntimeError::new_err(e.to_string())
}

fn parse_direction(s: &str) -> PyResult<Direction> {
    match s {
        "out" => Ok(Direction::Out),
        "in" => Ok(Direction::In),
        "both" => Ok(Direction::Both),
        other => Err(PyRuntimeError::new_err(format!(
            "invalid direction '{other}' (expected out|in|both)"
        ))),
    }
}

fn py_to_value(obj: &Bound<'_, PyAny>) -> PyResult<Value> {
    if obj.is_none() {
        return Ok(Value::Null);
    }
    if obj.is_instance_of::<PyBool>() {
        return Ok(Value::Bool(obj.extract::<bool>()?));
    }
    if let Ok(b) = obj.downcast::<PyBytes>() {
        return Ok(Value::Bytes(b.as_bytes().to_vec()));
    }
    if let Ok(s) = obj.downcast::<PyString>() {
        return Ok(Value::String(s.extract::<String>()?));
    }
    if let Ok(i) = obj.extract::<i64>() {
        return Ok(Value::Int(i));
    }
    if let Ok(f) = obj.extract::<f64>() {
        return Ok(Value::Float(f));
    }
    if let Ok(list) = obj.downcast::<PyList>() {
        let mut items = Vec::with_capacity(list.len());
        for item in list.iter() {
            items.push(py_to_value(&item)?);
        }
        return Ok(Value::Array(items));
    }
    if let Ok(tuple) = obj.downcast::<PyTuple>() {
        let mut items = Vec::with_capacity(tuple.len());
        for item in tuple.iter() {
            items.push(py_to_value(&item)?);
        }
        return Ok(Value::Array(items));
    }
    if let Ok(dict) = obj.downcast::<PyDict>() {
        let mut map = BTreeMap::new();
        for (k, v) in dict.iter() {
            let key = k.extract::<String>()?;
            map.insert(key, py_to_value(&v)?);
        }
        return Ok(Value::Object(map));
    }
    Err(PyRuntimeError::new_err(format!(
        "unsupported Python value type for BranchDB: {}",
        obj.get_type().name()?
    )))
}

fn value_to_py(py: Python<'_>, val: &Value) -> PyResult<PyObject> {
    match val {
        Value::Null => Ok(py.None()),
        Value::Bool(b) => Ok(b.into_pyobject(py)?.to_owned().into_any().unbind()),
        Value::Int(i) => Ok(i.into_pyobject(py)?.into_any().unbind()),
        Value::Float(f) => Ok(f.into_pyobject(py)?.into_any().unbind()),
        Value::String(s) => Ok(s.into_pyobject(py)?.into_any().unbind()),
        Value::Bytes(b) => Ok(PyBytes::new(py, b).into_any().unbind()),
        Value::Array(arr) => {
            let list = PyList::empty(py);
            for item in arr {
                list.append(value_to_py(py, item)?)?;
            }
            Ok(list.into_any().unbind())
        }
        Value::Object(map) => {
            let dict = PyDict::new(py);
            for (k, v) in map {
                dict.set_item(k, value_to_py(py, v)?)?;
            }
            Ok(dict.into_any().unbind())
        }
    }
}

fn edge_to_py_dict(py: Python<'_>, edge: &Edge) -> PyResult<PyObject> {
    let dict = PyDict::new(py);
    dict.set_item("src", &edge.src)?;
    dict.set_item("label", &edge.label)?;
    dict.set_item("dst", &edge.dst)?;
    dict.set_item("weight", edge.weight)?;
    dict.set_item("properties", value_to_py(py, &edge.properties)?)?;
    Ok(dict.into_any().unbind())
}

#[pyclass(name = "BranchDb")]
struct PyBranchDb {
    inner: RustBranchDb,
}

impl PyBranchDb {
    fn open_view(&self, branch: &str, commit_id: Option<u64>) -> PyResult<BranchView> {
        match commit_id {
            Some(cid) => self.inner.view_at_commit(cid).map_err(core_err_to_py),
            None => self.inner.view(branch).map_err(core_err_to_py),
        }
    }
}

#[pymethods]
impl PyBranchDb {
    #[staticmethod]
    fn open(path: &str) -> PyResult<Self> {
        let inner = RustBranchDb::open(path).map_err(core_err_to_py)?;
        Ok(Self { inner })
    }

    fn set_wal_mode(&self, enabled: bool) -> PyResult<()> {
        self.inner.set_wal_mode(enabled).map_err(core_err_to_py)
    }

    fn set_sync_on_commit(&self, sync: bool) {
        self.inner.set_sync_on_commit(sync);
    }

    fn checkpoint(&self) -> PyResult<usize> {
        self.inner.checkpoint().map_err(core_err_to_py)
    }

    /// Store or update a document (accepts either a JSON string or a Python dict).
    #[pyo3(signature = (collection, doc_id, doc, branch="main", fts_fields=None, indexed_fields=None, vector_field=None, vector_metric="cosine", vector_quant="sq8", message=None))]
    #[allow(clippy::too_many_arguments)]
    fn put_doc(
        &self,
        collection: &str,
        doc_id: &str,
        doc: &Bound<'_, PyAny>,
        branch: &str,
        fts_fields: Option<Vec<String>>,
        indexed_fields: Option<Vec<String>>,
        vector_field: Option<String>,
        vector_metric: &str,
        vector_quant: &str,
        message: Option<&str>,
    ) -> PyResult<u64> {
        let document = if let Ok(s) = doc.downcast::<PyString>() {
            let raw = s.extract::<String>()?;
            Document::from_json(doc_id, &raw).map_err(core_err_to_py)?
        } else if let Ok(dict) = doc.downcast::<PyDict>() {
            let mut fields = BTreeMap::new();
            for (k, v) in dict.iter() {
                fields.insert(k.extract::<String>()?, py_to_value(&v)?);
            }
            Document {
                id: doc_id.to_string(),
                fields,
            }
        } else {
            return Err(PyRuntimeError::new_err(
                "doc must be a JSON string or a Python dict",
            ));
        };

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
            let dim = match document.get(&vfield) {
                Some(Value::Array(a)) => a.len() as u32,
                _ => {
                    return Err(PyRuntimeError::new_err(format!(
                        "document missing array vector field '{vfield}'"
                    )));
                }
            };
            let metric = DistanceMetric::from_str_name(vector_metric).map_err(core_err_to_py)?;
            let quant = VectorQuantization::from_str_name(vector_quant).map_err(core_err_to_py)?;
            schema = schema.with_vector(
                vfield,
                VectorIndexConfig::new(dim, metric).with_quantization(quant),
            );
        }

        let mut tx = self.inner.begin_write(branch).map_err(core_err_to_py)?;
        if configure {
            tx.configure_collection(collection, schema)
                .map_err(core_err_to_py)?;
        }
        tx.put_doc(collection, &document).map_err(core_err_to_py)?;
        let msg = message.unwrap_or("python put_doc");
        tx.commit(msg).map_err(core_err_to_py)
    }

    #[pyo3(signature = (collection, doc_id, branch="main", commit_id=None))]
    fn get_doc(
        &self,
        collection: &str,
        doc_id: &str,
        branch: &str,
        commit_id: Option<u64>,
    ) -> PyResult<Option<String>> {
        let view = self.open_view(branch, commit_id)?;
        Ok(view
            .get_doc(collection, doc_id)
            .map_err(core_err_to_py)?
            .map(|d| d.to_json()))
    }

    /// Delete a document and clean up all indexes. Returns the new commit_id if it existed, else None.
    #[pyo3(signature = (collection, doc_id, branch="main", message=None))]
    fn delete_doc(
        &self,
        collection: &str,
        doc_id: &str,
        branch: &str,
        message: Option<&str>,
    ) -> PyResult<Option<u64>> {
        let mut tx = self.inner.begin_write(branch).map_err(core_err_to_py)?;
        let existed = tx.delete_doc(collection, doc_id).map_err(core_err_to_py)?;
        if !existed {
            return Ok(None);
        }
        let msg = message.unwrap_or("python delete_doc");
        let cid = tx.commit(msg).map_err(core_err_to_py)?;
        Ok(Some(cid))
    }

    #[pyo3(signature = (collection, branch="main", commit_id=None, limit=None))]
    fn list_docs(
        &self,
        collection: &str,
        branch: &str,
        commit_id: Option<u64>,
        limit: Option<usize>,
    ) -> PyResult<Vec<(String, String)>> {
        let view = self.open_view(branch, commit_id)?;
        let docs = view.list_docs(collection, limit).map_err(core_err_to_py)?;
        Ok(docs.into_iter().map(|d| (d.id.clone(), d.to_json())).collect())
    }

    #[pyo3(signature = (collection, field, query, branch="main", commit_id=None, limit=10))]
    fn search_text(
        &self,
        collection: &str,
        field: &str,
        query: &str,
        branch: &str,
        commit_id: Option<u64>,
        limit: usize,
    ) -> PyResult<Vec<(String, f64, String)>> {
        let view = self.open_view(branch, commit_id)?;
        let hits = view
            .search_text(collection, field, query, None, limit)
            .map_err(core_err_to_py)?;
        Ok(hits
            .into_iter()
            .map(|h| (h.doc.id.clone(), h.score, h.doc.to_json()))
            .collect())
    }

    #[pyo3(signature = (collection, field, query_vector, branch="main", commit_id=None, limit=10, ef_search=64))]
    #[allow(clippy::too_many_arguments)]
    fn search_vector(
        &self,
        collection: &str,
        field: &str,
        query_vector: Vec<f32>,
        branch: &str,
        commit_id: Option<u64>,
        limit: usize,
        ef_search: usize,
    ) -> PyResult<Vec<(String, f64, String)>> {
        let view = self.open_view(branch, commit_id)?;
        let hits = view
            .search_vector(collection, field, &query_vector, None, limit, ef_search)
            .map_err(core_err_to_py)?;
        Ok(hits
            .into_iter()
            .map(|h| (h.doc.id.clone(), h.score, h.doc.to_json()))
            .collect())
    }

    #[pyo3(signature = (src, label, dst, weight=1.0, properties=None, branch="main", message=None))]
    #[allow(clippy::too_many_arguments)]
    fn put_edge(
        &self,
        src: &str,
        label: &str,
        dst: &str,
        weight: f64,
        properties: Option<&Bound<'_, PyAny>>,
        branch: &str,
        message: Option<&str>,
    ) -> PyResult<u64> {
        let mut edge = Edge::new(src, label, dst).with_weight(weight);
        if let Some(prop_obj) = properties {
            edge = edge.with_properties(py_to_value(prop_obj)?);
        }
        let mut tx = self.inner.begin_write(branch).map_err(core_err_to_py)?;
        tx.put_edge(&edge).map_err(core_err_to_py)?;
        tx.commit(message.unwrap_or("python put_edge"))
            .map_err(core_err_to_py)
    }

    #[pyo3(signature = (src, label, dst, branch="main", message=None))]
    fn delete_edge(
        &self,
        src: &str,
        label: &str,
        dst: &str,
        branch: &str,
        message: Option<&str>,
    ) -> PyResult<bool> {
        let mut tx = self.inner.begin_write(branch).map_err(core_err_to_py)?;
        let existed = tx.delete_edge(src, label, dst).map_err(core_err_to_py)?;
        if existed {
            tx.commit(message.unwrap_or("python delete_edge"))
                .map_err(core_err_to_py)?;
        }
        Ok(existed)
    }

    #[pyo3(signature = (node_id, label=None, direction="both", branch="main", commit_id=None))]
    fn neighbors(
        &self,
        py: Python<'_>,
        node_id: &str,
        label: Option<&str>,
        direction: &str,
        branch: &str,
        commit_id: Option<u64>,
    ) -> PyResult<Vec<PyObject>> {
        let view = self.open_view(branch, commit_id)?;
        let dir = parse_direction(direction)?;
        let edges = view
            .neighbors(node_id, label, dir)
            .map_err(core_err_to_py)?;
        edges.iter().map(|e| edge_to_py_dict(py, e)).collect()
    }

    #[pyo3(signature = (start_id, max_hops=2, label=None, direction="both", branch="main", commit_id=None))]
    #[allow(clippy::too_many_arguments)]
    fn traverse_bfs(
        &self,
        py: Python<'_>,
        start_id: &str,
        max_hops: usize,
        label: Option<&str>,
        direction: &str,
        branch: &str,
        commit_id: Option<u64>,
    ) -> PyResult<Vec<PyObject>> {
        let view = self.open_view(branch, commit_id)?;
        let dir = parse_direction(direction)?;
        let nodes = view
            .traverse_bfs(start_id, max_hops, label, dir)
            .map_err(core_err_to_py)?;
        let mut out = Vec::with_capacity(nodes.len());
        for n in nodes {
            let dict = PyDict::new(py);
            dict.set_item("node_id", n.node_id)?;
            dict.set_item("depth", n.depth)?;
            dict.set_item("via", edge_to_py_dict(py, &n.via_edge)?)?;
            out.push(dict.into_any().unbind());
        }
        Ok(out)
    }

    #[pyo3(signature = (name, from_branch="main"))]
    fn create_branch(&self, name: &str, from_branch: &str) -> PyResult<u64> {
        self.inner
            .create_branch(name, from_branch)
            .map_err(core_err_to_py)
    }

    fn create_branch_at_commit(&self, name: &str, commit_id: u64) -> PyResult<u64> {
        self.inner
            .create_branch_at_commit(name, commit_id)
            .map_err(core_err_to_py)
    }

    fn delete_branch(&self, name: &str) -> PyResult<()> {
        self.inner.delete_branch(name).map_err(core_err_to_py)
    }

    fn reset_branch(&self, branch: &str, commit_id: u64) -> PyResult<()> {
        self.inner
            .reset_branch(branch, commit_id)
            .map_err(core_err_to_py)
    }

    fn list_branches(&self) -> PyResult<Vec<(String, u64)>> {
        self.inner.list_branches().map_err(core_err_to_py)
    }

    #[pyo3(signature = (branch="main", limit=20))]
    fn log(&self, py: Python<'_>, branch: &str, limit: usize) -> PyResult<Vec<PyObject>> {
        let commits = self.inner.log(branch, limit).map_err(core_err_to_py)?;
        let mut out = Vec::with_capacity(commits.len());
        for c in commits {
            let dict = PyDict::new(py);
            dict.set_item("id", c.id)?;
            dict.set_item("parents", c.parents)?;
            dict.set_item("timestamp_ms", c.timestamp_ms)?;
            dict.set_item("root_page", c.root_page)?;
            dict.set_item("message", c.message)?;
            out.push(dict.into_any().unbind());
        }
        Ok(out)
    }

    /// Compute human- and AI-readable O(Δ) semantic diff between two branches as a Python dict.
    fn diff_branches(
        &self,
        py: Python<'_>,
        from_branch: &str,
        to_branch: &str,
    ) -> PyResult<PyObject> {
        let diff = self
            .inner
            .semantic_diff_branches(from_branch, to_branch)
            .map_err(core_err_to_py)?;
        value_to_py(py, &diff.to_value())
    }

    /// Compute human- and AI-readable O(Δ) semantic diff between two historical commits.
    fn diff_commits(
        &self,
        py: Python<'_>,
        from_commit: u64,
        to_commit: u64,
    ) -> PyResult<PyObject> {
        let diff = self
            .inner
            .semantic_diff_commits(from_commit, to_commit)
            .map_err(core_err_to_py)?;
        value_to_py(py, &diff.to_value())
    }

    #[pyo3(signature = (source, target=DEFAULT_BRANCH, strategy="fail", message=None))]
    fn merge(
        &self,
        source: &str,
        target: &str,
        strategy: &str,
        message: Option<&str>,
    ) -> PyResult<String> {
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
            .merge(source, target, strat, message)
            .map_err(core_err_to_py)?;
        Ok(match res {
            MergeResult::AlreadyUpToDate { commit_id } => format!("up_to_date:{commit_id}"),
            MergeResult::FastForward { commit_id } => format!("fast_forward:{commit_id}"),
            MergeResult::Merged { commit_id, .. } => format!("merged:{commit_id}"),
        })
    }

    #[pyo3(signature = (collection, fts_field=None, query=None, vector_field=None, query_vector=None, graph_hops=0, graph_label=None, graph_direction="both", filter_field=None, filter_eq=None, branch="main", commit_id=None, limit=10))]
    #[allow(clippy::too_many_arguments)]
    fn hybrid_search(
        &self,
        collection: &str,
        fts_field: Option<String>,
        query: Option<String>,
        vector_field: Option<String>,
        query_vector: Option<Vec<f32>>,
        graph_hops: usize,
        graph_label: Option<String>,
        graph_direction: &str,
        filter_field: Option<String>,
        filter_eq: Option<&Bound<'_, PyAny>>,
        branch: &str,
        commit_id: Option<u64>,
        limit: usize,
    ) -> PyResult<Vec<(String, f64, String)>> {
        let view = self.open_view(branch, commit_id)?;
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
            let dir = parse_direction(graph_direction)?;
            q = q.graph_expand(graph_hops, graph_label, dir);
        }
        if let (Some(field), Some(val_obj)) = (filter_field, filter_eq) {
            q = q.filter(Filter::eq(field, py_to_value(val_obj)?));
        }
        let hits = q.execute().map_err(core_err_to_py)?;
        Ok(hits
            .into_iter()
            .map(|h| (h.doc.id.clone(), h.score, h.doc.to_json()))
            .collect())
    }

    /// Execute a Branch-Aware Hybrid SQL SELECT statement and return JSON row strings.
    fn query_sql(&self, sql: &str) -> PyResult<Vec<String>> {
        let res = self.inner.query_sql(sql).map_err(core_err_to_py)?;
        Ok(res.rows.into_iter().map(|r| r.to_json()).collect())
    }

    fn gc(&self, py: Python<'_>) -> PyResult<PyObject> {
        let r = self.inner.gc().map_err(core_err_to_py)?;
        let dict = PyDict::new(py);
        dict.set_item("reachable_pages", r.reachable_pages)?;
        dict.set_item("reclaimed_pages", r.reclaimed_pages)?;
        dict.set_item("pruned_commits", r.pruned_commits)?;
        dict.set_item("total_free_pages", r.total_free_pages)?;
        Ok(dict.into_any().unbind())
    }

    fn stats(&self, py: Python<'_>) -> PyResult<PyObject> {
        let s = self.inner.stats().map_err(core_err_to_py)?;
        let dict = PyDict::new(py);
        dict.set_item("tx_id", s.tx_id)?;
        dict.set_item("page_size", s.page_size)?;
        dict.set_item("total_allocated_pages", s.total_allocated_pages)?;
        dict.set_item("free_pages", s.free_pages)?;
        dict.set_item("branch_count", s.branch_count)?;
        dict.set_item("commit_count", s.commit_count)?;
        dict.set_item("file_size_bytes", s.file_size_bytes)?;
        Ok(dict.into_any().unbind())
    }
}

#[pymodule]
fn branchdb(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBranchDb>()?;
    Ok(())
}
