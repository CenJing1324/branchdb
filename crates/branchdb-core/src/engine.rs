//! High-level `BranchDb` multi-model engine wrapping `branchdb-storage`.
//!
//! Guarantees single-transaction atomicity across:
//! - Schema-less Documents (`Document`)
//! - Order-Preserving Scalar Secondary Indexes
//! - Directed Property Graph Edges (Out + In Adjacency)
//! - Transactional BM25 Full-Text Inverted Index (CJK + English)
//! - Git-like Zero-Copy Branching, Structural Diff, 3-Way Merge, and Time Travel

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use branchdb_storage::{
    CommitId, CommitRecord, Database, DbStats, DiffEntry, DiffStats, GcReport, MergeResult,
    MergeStrategy, Snapshot,
};

use crate::error::Result;
use crate::filter::{Filter, IndexScanPlan, plan_index_scan};
use crate::fts::{FtsFieldStats, PostingValue, decode_u64_le, search_bm25_ids};
use crate::graph::{Direction, Edge, TraversalNode, query_neighbors, traverse_bfs};
use crate::hnsw::{KvRead, KvWrite, hnsw_delete, hnsw_insert, hnsw_search};
use crate::hybrid::HybridQuery;
use crate::keyspace::{
    doc_collection_prefix, doc_key, edge_in_key, edge_out_key, fts_df_key, fts_posting_key,
    fts_stats_key, parse_doc_id_from_index_key, parse_doc_id_from_key, prefix_upper_bound,
    schema_key, secondary_index_field_prefix, secondary_index_key, secondary_index_value_prefix,
    validate_ident,
};
use crate::schema::{CollectionSchema, VectorIndexConfig};
use crate::tokenizer::tokenize;
use crate::value::Document;
use crate::vector::extract_vector_from_value;

/// Document search hit with BM25 relevance score.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchHit {
    pub doc: Document,
    pub score: f64,
}

/// Multi-model, zero-copy branchable embedded database.
pub struct BranchDb {
    storage: Database,
}

impl BranchDb {
    /// Open or create a single-file `.bdb` database.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        Ok(Self {
            storage: Database::open(path)?,
        })
    }

    pub fn set_sync_on_commit(&self, sync: bool) {
        self.storage.set_sync_on_commit(sync);
    }

    pub fn set_wal_mode(&self, enabled: bool) -> Result<()> {
        Ok(self.storage.set_wal_mode(enabled)?)
    }

    pub fn set_wal_checkpoint_threshold(&self, commits: usize) {
        self.storage.set_wal_checkpoint_threshold(commits);
    }

    pub fn checkpoint(&self) -> Result<usize> {
        Ok(self.storage.checkpoint()?)
    }

    /// Access the underlying low-level CoW KV storage engine directly if needed.
    pub fn storage(&self) -> &Database {
        &self.storage
    }

    /// Open a consistent read-only multi-model view on `branch`.
    pub fn view(&self, branch: &str) -> Result<BranchView> {
        Ok(BranchView {
            snap: self.storage.snapshot(branch)?,
        })
    }

    /// Time-travel: open a read-only multi-model view at any historical `CommitId`.
    pub fn view_at_commit(&self, commit_id: CommitId) -> Result<BranchView> {
        Ok(BranchView {
            snap: self.storage.snapshot_at_commit(commit_id)?,
        })
    }

    /// Begin a read-your-own-writes multi-model transaction on `branch`.
    pub fn begin_write(&self, branch: &str) -> Result<MultiModelTxn<'_>> {
        let base_snap = self.storage.snapshot(branch)?;
        Ok(MultiModelTxn {
            storage: &self.storage,
            branch: branch.to_string(),
            base_snap,
            staged: BTreeMap::new(),
        })
    }

    /// Configure (or extend) secondary & FTS indexes for `collection` on `branch`,
    /// automatically backfilling any existing documents inside the same atomic commit.
    pub fn configure_collection(
        &self,
        branch: &str,
        collection: &str,
        schema: CollectionSchema,
        message: &str,
    ) -> Result<CommitId> {
        let mut tx = self.begin_write(branch)?;
        tx.configure_collection(collection, schema)?;
        tx.commit(message)
    }

    /// Execute a Branch-Aware Hybrid SQL `SELECT` query (supports `@branch`, `@#commit`,
    /// `MATCH`, `NEAR`, `WITH GRAPH(...)`, `ORDER BY`, and `LIMIT`).
    pub fn query_sql(&self, sql: &str) -> Result<crate::sql::SqlResult> {
        crate::sql::execute_sql(self, sql)
    }

    // --- Git-like Version Control pass-throughs ---

    pub fn create_branch(&self, name: &str, from_branch: &str) -> Result<CommitId> {
        Ok(self.storage.create_branch(name, from_branch)?)
    }

    pub fn create_branch_at_commit(&self, name: &str, commit_id: CommitId) -> Result<CommitId> {
        Ok(self.storage.create_branch_at_commit(name, commit_id)?)
    }

    pub fn reset_branch(&self, branch: &str, target_commit: CommitId) -> Result<()> {
        Ok(self.storage.reset_branch(branch, target_commit)?)
    }

    pub fn delete_branch(&self, name: &str) -> Result<()> {
        Ok(self.storage.delete_branch(name)?)
    }

    pub fn list_branches(&self) -> Result<Vec<(String, CommitId)>> {
        Ok(self.storage.list_branches()?)
    }

    pub fn log(&self, branch: &str, limit: usize) -> Result<Vec<CommitRecord>> {
        Ok(self.storage.log(branch, limit)?)
    }

    pub fn diff_branches(
        &self,
        from_branch: &str,
        to_branch: &str,
    ) -> Result<(Vec<DiffEntry>, DiffStats)> {
        Ok(self.storage.diff_branches(from_branch, to_branch)?)
    }

    pub fn diff_commits(
        &self,
        from_commit: CommitId,
        to_commit: CommitId,
    ) -> Result<(Vec<DiffEntry>, DiffStats)> {
        Ok(self.storage.diff_commits(from_commit, to_commit)?)
    }

    /// Human- and AI-readable O(Δ) semantic diff between two branches (Documents, Field Diffs,
    /// Property Graph Edges, and Schemas; derived index noise filtered out).
    pub fn semantic_diff_branches(
        &self,
        from_branch: &str,
        to_branch: &str,
    ) -> Result<crate::semantic::SemanticDiff> {
        let (entries, stats) = self.storage.diff_branches(from_branch, to_branch)?;
        crate::semantic::build_semantic_diff(entries, stats)
    }

    /// Human- and AI-readable O(Δ) semantic diff between two historical commits.
    pub fn semantic_diff_commits(
        &self,
        from_commit: CommitId,
        to_commit: CommitId,
    ) -> Result<crate::semantic::SemanticDiff> {
        let (entries, stats) = self.storage.diff_commits(from_commit, to_commit)?;
        crate::semantic::build_semantic_diff(entries, stats)
    }

    /// Semantic multi-model 3-way merge of `source_branch` into `target_branch`.
    ///
    /// Fast-forwards in O(1) when possible; on divergent branches, detects conflicts only on
    /// canonical entities (Documents, Edges, Schemas, raw KV) and incrementally updates
    /// secondary, BM25, and CoW HNSW indexes so parallel agent branches merge cleanly.
    pub fn merge(
        &self,
        source_branch: &str,
        target_branch: &str,
        strategy: MergeStrategy,
        message: Option<&str>,
    ) -> Result<MergeResult> {
        crate::semantic::semantic_merge(self, source_branch, target_branch, strategy, message)
    }

    pub fn gc(&self) -> Result<GcReport> {
        Ok(self.storage.gc()?)
    }

    pub fn stats(&self) -> Result<DbStats> {
        Ok(self.storage.stats()?)
    }
}

/// Consistent, isolated MVCC read view over Documents, Secondary Indexes, Graph, and BM25 FTS.
pub struct BranchView {
    snap: Snapshot,
}

impl BranchView {
    pub fn commit(&self) -> &CommitRecord {
        self.snap.commit()
    }

    pub fn get_schema(&self, collection: &str) -> Result<CollectionSchema> {
        match self.snap.get(&schema_key(collection))? {
            Some(bytes) => CollectionSchema::decode(&bytes),
            None => Ok(CollectionSchema::default()),
        }
    }

    pub fn get_doc(&self, collection: &str, doc_id: &str) -> Result<Option<Document>> {
        let Some(bytes) = self.snap.get(&doc_key(collection, doc_id))? else {
            return Ok(None);
        };
        Ok(Some(Document::decode(doc_id.to_string(), &bytes)?))
    }

    /// List all documents in `collection` (ordered by `doc_id`).
    pub fn list_docs(&self, collection: &str, limit: Option<usize>) -> Result<Vec<Document>> {
        let prefix = doc_collection_prefix(collection);
        let pairs = self.snap.prefix_scan(&prefix)?;
        let mut docs = Vec::new();
        for (k, v) in pairs {
            if let Some(id) = parse_doc_id_from_key(collection, &k) {
                docs.push(Document::decode(id, &v)?);
                if let Some(max) = limit {
                    if docs.len() >= max {
                        break;
                    }
                }
            }
        }
        Ok(docs)
    }

    /// Query documents matching `filter`, automatically using scalar secondary index pushdown
    /// whenever the filter targets an indexed field in the collection schema.
    pub fn find_docs(
        &self,
        collection: &str,
        filter: &Filter,
        limit: Option<usize>,
    ) -> Result<Vec<Document>> {
        let schema = self.get_schema(collection)?;

        if let Some(plan) = plan_index_scan(filter, &schema) {
            let candidate_ids = self.execute_index_plan(collection, &plan)?;
            let mut results = Vec::new();
            let mut seen = HashSet::new();
            for doc_id in candidate_ids {
                if !seen.insert(doc_id.clone()) {
                    continue;
                }
                if let Some(doc) = self.get_doc(collection, &doc_id)? {
                    if filter.matches(&doc) {
                        results.push(doc);
                        if let Some(max) = limit {
                            if results.len() >= max {
                                break;
                            }
                        }
                    }
                }
            }
            return Ok(results);
        }

        // Fallback: full collection scan.
        let prefix = doc_collection_prefix(collection);
        let mut results = Vec::new();
        for (k, v) in self.snap.prefix_scan(&prefix)? {
            if let Some(id) = parse_doc_id_from_key(collection, &k) {
                let doc = Document::decode(id, &v)?;
                if filter.matches(&doc) {
                    results.push(doc);
                    if let Some(max) = limit {
                        if results.len() >= max {
                            break;
                        }
                    }
                }
            }
        }
        Ok(results)
    }

    fn execute_index_plan(&self, collection: &str, plan: &IndexScanPlan) -> Result<Vec<String>> {
        match plan {
            IndexScanPlan::Exact { field, encoded_val } => {
                let prefix = secondary_index_value_prefix(collection, field, encoded_val);
                let pairs = self.snap.prefix_scan(&prefix)?;
                Ok(pairs
                    .into_iter()
                    .filter_map(|(k, _)| parse_doc_id_from_index_key(collection, field, &k))
                    .collect())
            }
            IndexScanPlan::Range {
                field,
                type_tag,
                lower_inclusive,
                upper_exclusive,
            } => {
                let mut start = secondary_index_field_prefix(collection, field);
                match lower_inclusive {
                    Some(lo) => start.extend_from_slice(lo),
                    None => start.push(*type_tag),
                }

                let end = match upper_exclusive {
                    Some(hi) => {
                        let mut e = secondary_index_field_prefix(collection, field);
                        e.extend_from_slice(hi);
                        Some(e)
                    }
                    None => {
                        let mut type_prefix = secondary_index_field_prefix(collection, field);
                        type_prefix.push(*type_tag);
                        prefix_upper_bound(&type_prefix)
                    }
                };

                let pairs = self.snap.scan(Some(&start), end.as_deref())?;
                Ok(pairs
                    .into_iter()
                    .filter_map(|(k, _)| parse_doc_id_from_index_key(collection, field, &k))
                    .collect())
            }
        }
    }

    /// Okapi BM25 full-text search (supports mixed CJK & English) with optional metadata filter.
    pub fn search_text(
        &self,
        collection: &str,
        field: &str,
        query: &str,
        filter: Option<&Filter>,
        limit: usize,
    ) -> Result<Vec<SearchHit>> {
        let ranked = search_bm25_ids(&self.snap, collection, field, query)?;
        let mut hits = Vec::new();
        for (doc_id, score) in ranked {
            if let Some(doc) = self.get_doc(collection, &doc_id)? {
                if let Some(f) = filter {
                    if !f.matches(&doc) {
                        continue;
                    }
                }
                hits.push(SearchHit { doc, score });
                if limit > 0 && hits.len() >= limit {
                    break;
                }
            }
        }
        Ok(hits)
    }

    /// Persistent CoW HNSW vector similarity search with optional metadata filter.
    pub fn search_vector(
        &self,
        collection: &str,
        field: &str,
        query: &[f32],
        filter: Option<&Filter>,
        limit: usize,
        ef_search: usize,
    ) -> Result<Vec<SearchHit>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        // Over-fetch when a post-filter is present so filtered results still fill `limit`.
        let fetch_k = if filter.is_some() {
            (limit * 6).max(ef_search).max(48)
        } else {
            limit
        };
        let ranked = hnsw_search(
            &self.snap,
            collection,
            field,
            query,
            fetch_k,
            ef_search.max(fetch_k),
        )?;
        let mut hits = Vec::with_capacity(limit);
        for (doc_id, score) in ranked {
            if let Some(doc) = self.get_doc(collection, &doc_id)? {
                if let Some(f) = filter {
                    if !f.matches(&doc) {
                        continue;
                    }
                }
                hits.push(SearchHit { doc, score });
                if hits.len() >= limit {
                    break;
                }
            }
        }
        Ok(hits)
    }

    /// Start building a 4-model Hybrid / GraphRAG query (Filter + BM25 + HNSW Vector + Graph + RRF).
    pub fn hybrid_query(&self, collection: impl Into<String>) -> HybridQuery<'_> {
        HybridQuery::new(self, collection)
    }

    /// 1-hop property graph neighbor lookup.
    pub fn neighbors(
        &self,
        node_id: &str,
        label: Option<&str>,
        direction: Direction,
    ) -> Result<Vec<Edge>> {
        query_neighbors(&self.snap, node_id, label, direction)
    }

    /// k-hop BFS neighborhood traversal (foundation for GraphRAG).
    pub fn traverse_bfs(
        &self,
        start_id: &str,
        max_hops: usize,
        label: Option<&str>,
        direction: Direction,
    ) -> Result<Vec<TraversalNode>> {
        traverse_bfs(&self.snap, start_id, max_hops, label, direction)
    }
}

/// Read-your-own-writes multi-model write transaction targeting a single branch.
///
/// Every document write automatically updates scalar secondary indexes and BM25 postings
/// within the same atomic CoW commit.
pub struct MultiModelTxn<'a> {
    storage: &'a Database,
    branch: String,
    base_snap: Snapshot,
    /// `Some(bytes)` = staged put, `None` = staged delete.
    staged: BTreeMap<Vec<u8>, Option<Vec<u8>>>,
}

impl<'a> KvRead for MultiModelTxn<'a> {
    fn kv_get(&self, key: &[u8]) -> Result<Option<Vec<u8>>> {
        self.overlay_get(key)
    }
}

impl<'a> KvWrite for MultiModelTxn<'a> {
    fn kv_put(&mut self, key: Vec<u8>, value: Vec<u8>) {
        self.overlay_put(key, value);
    }

    fn kv_delete(&mut self, key: Vec<u8>) {
        self.overlay_delete(key);
    }
}

impl<'a> MultiModelTxn<'a> {
    fn overlay_get(&self, key: &[u8]) -> Result<Option<Vec<u8>>> {
        if let Some(entry) = self.staged.get(key) {
            return Ok(entry.clone());
        }
        Ok(self.base_snap.get(key)?)
    }

    fn overlay_put(&mut self, key: Vec<u8>, val: Vec<u8>) {
        self.staged.insert(key, Some(val));
    }

    fn overlay_delete(&mut self, key: Vec<u8>) {
        self.staged.insert(key, None);
    }

    fn load_schema(&self, collection: &str) -> Result<CollectionSchema> {
        match self.overlay_get(&schema_key(collection))? {
            Some(bytes) => CollectionSchema::decode(&bytes),
            None => Ok(CollectionSchema::default()),
        }
    }

    /// Merge `new_schema` into `collection`'s schema and backfill any newly added indexes
    /// over existing documents in `collection`.
    pub fn configure_collection(
        &mut self,
        collection: &str,
        new_schema: CollectionSchema,
    ) -> Result<()> {
        validate_ident(collection, "collection")?;
        for f in &new_schema.indexed_fields {
            validate_ident(f, "indexed field")?;
        }
        for f in &new_schema.fts_fields {
            validate_ident(f, "fts field")?;
        }
        for f in new_schema.vector_fields.keys() {
            validate_ident(f, "vector field")?;
        }

        let old_schema = self.load_schema(collection)?;
        let added_idx: Vec<String> = new_schema
            .indexed_fields
            .difference(&old_schema.indexed_fields)
            .cloned()
            .collect();
        let added_fts: Vec<String> = new_schema
            .fts_fields
            .difference(&old_schema.fts_fields)
            .cloned()
            .collect();
        let added_vec: Vec<(String, VectorIndexConfig)> = new_schema
            .vector_fields
            .iter()
            .filter(|(k, _)| !old_schema.vector_fields.contains_key(*k))
            .map(|(k, &v)| (k.clone(), v))
            .collect();

        let mut merged = old_schema;
        merged.merge_from(&new_schema);
        self.overlay_put(schema_key(collection), merged.encode());

        if added_idx.is_empty() && added_fts.is_empty() && added_vec.is_empty() {
            return Ok(());
        }

        // Backfill newly added indexes for all currently visible documents in `collection`.
        let docs = self.overlay_list_docs(collection)?;
        for doc in &docs {
            for field in &added_idx {
                if let Some(val) = doc.get(field) {
                    if let Some(idx_key) = secondary_index_key(collection, field, val, &doc.id) {
                        self.overlay_put(idx_key, Vec::new());
                    }
                }
            }
            for field in &added_fts {
                self.fts_index_doc_field(collection, field, doc)?;
            }
            for (field, cfg) in &added_vec {
                if let Some(val) = doc.get(field) {
                    if let Some(vec) = extract_vector_from_value(val) {
                        hnsw_insert(self, collection, field, *cfg, &doc.id, &vec)?;
                    }
                }
            }
        }

        Ok(())
    }

    fn overlay_list_docs(&self, collection: &str) -> Result<Vec<Document>> {
        let prefix = doc_collection_prefix(collection);
        let mut map: BTreeMap<Vec<u8>, Vec<u8>> = self
            .base_snap
            .prefix_scan(&prefix)?
            .into_iter()
            .collect();
        for (k, v) in &self.staged {
            if k.starts_with(&prefix) {
                match v {
                    Some(bytes) => {
                        map.insert(k.clone(), bytes.clone());
                    }
                    None => {
                        map.remove(k);
                    }
                }
            }
        }
        let mut docs = Vec::with_capacity(map.len());
        for (k, v) in map {
            if let Some(id) = parse_doc_id_from_key(collection, &k) {
                docs.push(Document::decode(id, &v)?);
            }
        }
        Ok(docs)
    }

    /// Insert or replace a document, atomically maintaining secondary indexes and BM25 FTS.
    pub fn put_doc(&mut self, collection: &str, doc: &Document) -> Result<()> {
        validate_ident(collection, "collection")?;
        validate_ident(&doc.id, "doc_id")?;

        let schema = self.load_schema(collection)?;
        let pk = doc_key(collection, &doc.id);

        // If replacing an existing document, clean up its previous index & FTS entries first.
        if let Some(old_bytes) = self.overlay_get(&pk)? {
            let old_doc = Document::decode(doc.id.clone(), &old_bytes)?;
            self.remove_doc_indexes(collection, &schema, &old_doc)?;
        }

        self.overlay_put(pk, doc.encode());

        // Populate new secondary index entries.
        for field in &schema.indexed_fields {
            if let Some(val) = doc.get(field) {
                if let Some(idx_key) = secondary_index_key(collection, field, val, &doc.id) {
                    self.overlay_put(idx_key, Vec::new());
                }
            }
        }

        // Populate new BM25 FTS postings & stats.
        for field in &schema.fts_fields {
            self.fts_index_doc_field(collection, field, doc)?;
        }

        // Populate transactional CoW HNSW vector indexes.
        for (field, &cfg) in &schema.vector_fields {
            if let Some(val) = doc.get(field) {
                if let Some(vec) = extract_vector_from_value(val) {
                    hnsw_insert(self, collection, field, cfg, &doc.id, &vec)?;
                }
            }
        }

        Ok(())
    }

    /// Delete a document by ID, atomically cleaning up secondary indexes and BM25 FTS.
    pub fn delete_doc(&mut self, collection: &str, doc_id: &str) -> Result<bool> {
        validate_ident(collection, "collection")?;
        validate_ident(doc_id, "doc_id")?;

        let pk = doc_key(collection, doc_id);
        let Some(old_bytes) = self.overlay_get(&pk)? else {
            return Ok(false);
        };
        let schema = self.load_schema(collection)?;
        let old_doc = Document::decode(doc_id.to_string(), &old_bytes)?;
        self.remove_doc_indexes(collection, &schema, &old_doc)?;
        self.overlay_delete(pk);
        Ok(true)
    }

    fn remove_doc_indexes(
        &mut self,
        collection: &str,
        schema: &CollectionSchema,
        doc: &Document,
    ) -> Result<()> {
        for field in &schema.indexed_fields {
            if let Some(val) = doc.get(field) {
                if let Some(idx_key) = secondary_index_key(collection, field, val, &doc.id) {
                    self.overlay_delete(idx_key);
                }
            }
        }
        for field in &schema.fts_fields {
            self.fts_deindex_doc_field(collection, field, doc)?;
        }
        for field in schema.vector_fields.keys() {
            hnsw_delete(self, collection, field, &doc.id)?;
        }
        Ok(())
    }

    fn fts_index_doc_field(
        &mut self,
        collection: &str,
        field: &str,
        doc: &Document,
    ) -> Result<()> {
        let mut text = String::new();
        if let Some(val) = doc.get(field) {
            val.extract_text(&mut text);
        }
        let tokenized = tokenize(&text);
        if tokenized.total_tokens == 0 {
            return Ok(());
        }

        let stats_k = fts_stats_key(collection, field);
        let mut stats = match self.overlay_get(&stats_k)? {
            Some(bytes) => FtsFieldStats::decode(&bytes)?,
            None => FtsFieldStats::default(),
        };
        stats.doc_count += 1;
        stats.total_tokens += u64::from(tokenized.total_tokens);
        self.overlay_put(stats_k, stats.encode().to_vec());

        for (term, tf) in tokenized.term_freqs {
            let post_k = fts_posting_key(collection, field, &term, &doc.id);
            let post_v = PostingValue {
                tf,
                doc_len: tokenized.total_tokens,
            };
            self.overlay_put(post_k, post_v.encode().to_vec());

            let df_k = fts_df_key(collection, field, &term);
            let df = match self.overlay_get(&df_k)? {
                Some(bytes) => decode_u64_le(&bytes)?,
                None => 0,
            };
            self.overlay_put(df_k, (df + 1).to_le_bytes().to_vec());
        }

        Ok(())
    }

    fn fts_deindex_doc_field(
        &mut self,
        collection: &str,
        field: &str,
        doc: &Document,
    ) -> Result<()> {
        let mut text = String::new();
        if let Some(val) = doc.get(field) {
            val.extract_text(&mut text);
        }
        let tokenized = tokenize(&text);
        if tokenized.total_tokens == 0 {
            return Ok(());
        }

        let stats_k = fts_stats_key(collection, field);
        if let Some(bytes) = self.overlay_get(&stats_k)? {
            let mut stats = FtsFieldStats::decode(&bytes)?;
            stats.doc_count = stats.doc_count.saturating_sub(1);
            stats.total_tokens = stats
                .total_tokens
                .saturating_sub(u64::from(tokenized.total_tokens));
            if stats.doc_count == 0 {
                self.overlay_delete(stats_k);
            } else {
                self.overlay_put(stats_k, stats.encode().to_vec());
            }
        }

        for term in tokenized.term_freqs.keys() {
            let post_k = fts_posting_key(collection, field, term, &doc.id);
            self.overlay_delete(post_k);

            let df_k = fts_df_key(collection, field, term);
            if let Some(bytes) = self.overlay_get(&df_k)? {
                let df = decode_u64_le(&bytes)?.saturating_sub(1);
                if df == 0 {
                    self.overlay_delete(df_k);
                } else {
                    self.overlay_put(df_k, df.to_le_bytes().to_vec());
                }
            }
        }

        Ok(())
    }

    /// Insert or update a directed property graph edge (maintaining both Out & In adjacency).
    pub fn put_edge(&mut self, edge: &Edge) -> Result<()> {
        validate_ident(&edge.src, "edge src")?;
        validate_ident(&edge.label, "edge label")?;
        validate_ident(&edge.dst, "edge dst")?;

        let payload = edge.encode_payload();
        self.overlay_put(edge_out_key(&edge.src, &edge.label, &edge.dst), payload.clone());
        self.overlay_put(edge_in_key(&edge.dst, &edge.label, &edge.src), payload);
        Ok(())
    }

    /// Delete a directed property graph edge.
    pub fn delete_edge(&mut self, src: &str, label: &str, dst: &str) -> Result<bool> {
        validate_ident(src, "edge src")?;
        validate_ident(label, "edge label")?;
        validate_ident(dst, "edge dst")?;

        let out_k = edge_out_key(src, label, dst);
        if self.overlay_get(&out_k)?.is_none() {
            return Ok(false);
        }
        self.overlay_delete(out_k);
        self.overlay_delete(edge_in_key(dst, label, src));
        Ok(true)
    }

    pub(crate) fn put_raw(&mut self, key: Vec<u8>, val: Vec<u8>) {
        self.overlay_put(key, val);
    }

    pub(crate) fn delete_raw(&mut self, key: Vec<u8>) {
        self.overlay_delete(key);
    }

    /// Atomically commit all staged document, index, graph, and FTS mutations as a single commit.
    pub fn commit(self, message: &str) -> Result<CommitId> {
        let mut storage_tx = self.storage.begin_write(&self.branch)?;
        for (k, v) in self.staged {
            match v {
                Some(bytes) => {
                    storage_tx.put(k, bytes);
                }
                None => {
                    storage_tx.delete(k);
                }
            }
        }
        Ok(storage_tx.commit(message)?)
    }

    /// Atomically commit all staged mutations as a 2-parent merge commit.
    pub(crate) fn commit_merge(self, second_parent: CommitId, message: &str) -> Result<CommitId> {
        let mut storage_tx = self.storage.begin_write(&self.branch)?;
        for (k, v) in self.staged {
            match v {
                Some(bytes) => {
                    storage_tx.put(k, bytes);
                }
                None => {
                    storage_tx.delete(k);
                }
            }
        }
        Ok(storage_tx.commit_merge(second_parent, message)?)
    }
}
