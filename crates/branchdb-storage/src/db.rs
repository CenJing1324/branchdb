//! High-level `Database`, MVCC `Snapshot`, `WriteTxn`, 3-Way `merge`, and Reachability `gc`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;
use std::sync::{Arc, Mutex, RwLock};

use crate::btree::{
    DiffEntry, DiffStats, btree_collect_pages, btree_delete, btree_diff, btree_get, btree_put,
    btree_scan,
};
use crate::error::{Result, StorageError};
use crate::page::{
    FIRST_DATA_PAGE, INVALID_PAGE_ID, PAGE_HEADER_SIZE, PageHeader, PageId, PageType,
};
use crate::pager::{PageReader, PageWriter, Pager, TxPageStore};
use crate::vcs::{
    CommitId, CommitRecord, DEFAULT_BRANCH, MergeResult, MergeStrategy, commit_key,
    delete_branch_ref, find_lca, get_branch_head, get_commit, list_all_branches,
    list_all_commit_ids, now_ms, prefix_upper_bound, put_commit, reachable_commits,
    set_branch_head, validate_branch_name,
};
use crate::wal::{WalFrame, WalOp, WalWriter, read_valid_frames, wal_path_for};

/// Statistics returned by `Database::stats()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DbStats {
    pub tx_id: u64,
    pub page_size: usize,
    pub total_allocated_pages: u64,
    pub free_pages: usize,
    pub branch_count: usize,
    pub commit_count: usize,
    pub file_size_bytes: u64,
}

/// Statistics returned by `Database::gc()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GcReport {
    pub reachable_pages: usize,
    pub reclaimed_pages: usize,
    pub pruned_commits: usize,
    pub total_free_pages: usize,
}

struct WalState {
    enabled: bool,
    writer: WalWriter,
    pending_commits: usize,
    checkpoint_threshold: usize,
}

/// Single-file BranchDB storage engine.
///
/// Uses a Single-Writer Multiple-Reader (SWMR) concurrency model:
/// - Readers open lock-free MVCC `Snapshot`s pinned to immutable CoW root pages.
/// - Writers serialize cleanly through `RwLock` and commit atomically via Dual Meta Pages
///   (or optional append-only CRC32C WAL with periodic checkpointing).
pub struct Database {
    pager: Arc<RwLock<Pager>>,
    wal: Mutex<WalState>,
}

impl Database {
    /// Open an existing `.bdb` file or initialize a new database with a `main` branch.
    /// Automatically replays and checkpoints any durable un-checkpointed WAL frames.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path_ref = path.as_ref();
        let (mut pager, is_new) = Pager::open(path_ref)?;

        if is_new {
            // Bootstrap commit 1 (empty tree) and branch "main" -> commit 1.
            let mut meta = pager.meta();
            let tx_id = meta.tx_id + 1;
            let commit_id = meta.next_commit_id;
            let mut store = TxPageStore::new(&pager, Vec::new());

            let initial_commit = CommitRecord {
                id: commit_id,
                parents: Vec::new(),
                timestamp_ms: now_ms(),
                root_page: INVALID_PAGE_ID,
                message: "Initial commit".to_string(),
            };

            let mut catalog_root = meta.catalog_root;
            catalog_root = put_commit(&mut store, catalog_root, &initial_commit, tx_id)?;
            catalog_root = set_branch_head(&mut store, catalog_root, DEFAULT_BRANCH, commit_id, tx_id)?;

            let (dirty_pages, next_page_id, _) = store.into_parts();
            meta.tx_id = tx_id;
            meta.catalog_root = catalog_root;
            meta.next_page_id = next_page_id;
            meta.next_commit_id = commit_id + 1;

            pager.commit_write_buffer(dirty_pages, meta)?;
        }

        let wal_file_path = wal_path_for(path_ref);
        let pending_frames = read_valid_frames(&wal_file_path)?;

        let db = Self {
            pager: Arc::new(RwLock::new(pager)),
            wal: Mutex::new(WalState {
                enabled: false,
                writer: WalWriter::new(path_ref),
                pending_commits: 0,
                checkpoint_threshold: 64,
            }),
        };

        // Crash recovery: replay any WAL frames newer than the main `.bdb` Meta Page!
        if !pending_frames.is_empty() {
            let durable_tx_id = db.pager.read().unwrap().meta().tx_id;
            for frame in pending_frames {
                if frame.tx_id > durable_tx_id {
                    let base = {
                        let p = db.pager.read().unwrap();
                        get_branch_head(&*p, p.meta().catalog_root, &frame.branch)?
                    };
                    if let Some(base_cid) = base {
                        let ops = frame
                            .ops
                            .into_iter()
                            .map(|op| match op {
                                WalOp::Put(k, v) => WriteOp::Put(k, v),
                                WalOp::Delete(k) => WriteOp::Delete(k),
                            })
                            .collect();
                        db.commit_write_txn(&frame.branch, base_cid, None, ops, &frame.message)?;
                    }
                }
            }
            db.checkpoint()?;
        }

        Ok(db)
    }

    /// Enable or disable `fsync` on commit (defaults to `true`; disable only for ephemeral benchmarks).
    pub fn set_sync_on_commit(&self, sync: bool) {
        self.pager.write().unwrap().set_sync_on_commit(sync);
    }

    /// Enable or disable append-only CRC32C WAL mode (`<db>.bdb-wal`) for faster small commits.
    ///
    /// In WAL mode, each commit appends a single sequential frame + `fsync` to the WAL and
    /// batches main `.bdb` `fsync`s every `checkpoint_threshold` commits (default 64).
    pub fn set_wal_mode(&self, enabled: bool) -> Result<()> {
        if !enabled {
            self.checkpoint()?;
        }
        self.wal.lock().unwrap().enabled = enabled;
        Ok(())
    }

    /// Set how many WAL commits accumulate before an automatic checkpoint flushes `.bdb` and truncates WAL.
    pub fn set_wal_checkpoint_threshold(&self, commits: usize) {
        self.wal.lock().unwrap().checkpoint_threshold = commits.max(1);
    }

    /// Durably sync the main `.bdb` file and truncate the companion `-wal` file.
    pub fn checkpoint(&self) -> Result<usize> {
        let mut wal = self.wal.lock().unwrap();
        let pager = self.pager.read().unwrap();
        pager.sync_file()?;
        wal.writer.truncate()?;
        let flushed = wal.pending_commits;
        wal.pending_commits = 0;
        Ok(flushed)
    }

    /// Open a consistent, isolated MVCC read snapshot on the current head of `branch`.
    pub fn snapshot(&self, branch: &str) -> Result<Snapshot> {
        let pager = self.pager.read().unwrap();
        let meta = pager.meta();
        let commit_id = get_branch_head(&*pager, meta.catalog_root, branch)?
            .ok_or_else(|| StorageError::BranchNotFound(branch.to_string()))?;
        let commit = get_commit(&*pager, meta.catalog_root, commit_id)?
            .ok_or(StorageError::CommitNotFound(commit_id))?;

        Ok(Snapshot {
            pager: Arc::clone(&self.pager),
            commit,
        })
    }

    /// Time-travel: open a read-only snapshot pinned to any historical `CommitId`.
    pub fn snapshot_at_commit(&self, commit_id: CommitId) -> Result<Snapshot> {
        let pager = self.pager.read().unwrap();
        let meta = pager.meta();
        let commit = get_commit(&*pager, meta.catalog_root, commit_id)?
            .ok_or(StorageError::CommitNotFound(commit_id))?;

        Ok(Snapshot {
            pager: Arc::clone(&self.pager),
            commit,
        })
    }

    /// Begin an atomic write transaction targeting `branch`.
    ///
    /// Mutations are buffered in memory and applied via CoW when `commit(message)` is called.
    /// Dropping the `WriteTxn` without calling `commit()` cleanly aborts with zero disk writes.
    pub fn begin_write(&self, branch: &str) -> Result<WriteTxn<'_>> {
        let pager = self.pager.read().unwrap();
        let meta = pager.meta();
        let head = get_branch_head(&*pager, meta.catalog_root, branch)?
            .ok_or_else(|| StorageError::BranchNotFound(branch.to_string()))?;

        Ok(WriteTxn {
            db: self,
            branch: branch.to_string(),
            base_commit: head,
            ops: Vec::new(),
        })
    }

    /// Convenience helper: put a single key/value on `branch` in one atomic commit.
    pub fn put(&self, branch: &str, key: &[u8], value: &[u8], message: &str) -> Result<CommitId> {
        let mut tx = self.begin_write(branch)?;
        tx.put(key, value);
        tx.commit(message)
    }

    /// Convenience helper: delete a single key on `branch` in one atomic commit.
    pub fn delete(&self, branch: &str, key: &[u8], message: &str) -> Result<CommitId> {
        let mut tx = self.begin_write(branch)?;
        tx.delete(key);
        tx.commit(message)
    }

    /// O(1) zero-copy branch creation from an existing branch `from_branch`.
    pub fn create_branch(&self, name: &str, from_branch: &str) -> Result<CommitId> {
        validate_branch_name(name)?;
        let mut pager = self.pager.write().unwrap();
        let mut meta = pager.meta();

        if get_branch_head(&*pager, meta.catalog_root, name)?.is_some() {
            return Err(StorageError::BranchAlreadyExists(name.to_string()));
        }
        let source_commit = get_branch_head(&*pager, meta.catalog_root, from_branch)?
            .ok_or_else(|| StorageError::BranchNotFound(from_branch.to_string()))?;

        let free_pool = load_freelist(&pager, meta.freelist_root)?;
        let tx_id = meta.tx_id + 1;
        let mut store = TxPageStore::new(&pager, free_pool);

        let new_catalog = set_branch_head(&mut store, meta.catalog_root, name, source_commit, tx_id)?;
        let new_freelist = save_freelist(&mut store, tx_id)?;
        let (dirty_pages, next_page_id, _) = store.into_parts();

        meta.tx_id = tx_id;
        meta.catalog_root = new_catalog;
        meta.freelist_root = new_freelist;
        meta.next_page_id = next_page_id;
        pager.commit_write_buffer(dirty_pages, meta)?;
        Ok(source_commit)
    }

    /// O(1) zero-copy branch creation pinned to a specific historical `CommitId`.
    pub fn create_branch_at_commit(&self, name: &str, commit_id: CommitId) -> Result<CommitId> {
        validate_branch_name(name)?;
        let mut pager = self.pager.write().unwrap();
        let mut meta = pager.meta();

        if get_branch_head(&*pager, meta.catalog_root, name)?.is_some() {
            return Err(StorageError::BranchAlreadyExists(name.to_string()));
        }
        if get_commit(&*pager, meta.catalog_root, commit_id)?.is_none() {
            return Err(StorageError::CommitNotFound(commit_id));
        }

        let free_pool = load_freelist(&pager, meta.freelist_root)?;
        let tx_id = meta.tx_id + 1;
        let mut store = TxPageStore::new(&pager, free_pool);

        let new_catalog = set_branch_head(&mut store, meta.catalog_root, name, commit_id, tx_id)?;
        let new_freelist = save_freelist(&mut store, tx_id)?;
        let (dirty_pages, next_page_id, _) = store.into_parts();

        meta.tx_id = tx_id;
        meta.catalog_root = new_catalog;
        meta.freelist_root = new_freelist;
        meta.next_page_id = next_page_id;
        pager.commit_write_buffer(dirty_pages, meta)?;
        Ok(commit_id)
    }

    /// Reset (rollback) a branch pointer to an earlier `CommitId` in O(1).
    pub fn reset_branch(&self, branch: &str, target_commit: CommitId) -> Result<()> {
        let mut pager = self.pager.write().unwrap();
        let mut meta = pager.meta();

        if get_branch_head(&*pager, meta.catalog_root, branch)?.is_none() {
            return Err(StorageError::BranchNotFound(branch.to_string()));
        }
        if get_commit(&*pager, meta.catalog_root, target_commit)?.is_none() {
            return Err(StorageError::CommitNotFound(target_commit));
        }

        let free_pool = load_freelist(&pager, meta.freelist_root)?;
        let tx_id = meta.tx_id + 1;
        let mut store = TxPageStore::new(&pager, free_pool);

        let new_catalog = set_branch_head(&mut store, meta.catalog_root, branch, target_commit, tx_id)?;
        let new_freelist = save_freelist(&mut store, tx_id)?;
        let (dirty_pages, next_page_id, _) = store.into_parts();

        meta.tx_id = tx_id;
        meta.catalog_root = new_catalog;
        meta.freelist_root = new_freelist;
        meta.next_page_id = next_page_id;
        pager.commit_write_buffer(dirty_pages, meta)?;
        Ok(())
    }

    /// Delete a branch reference (`main` is protected). Call `gc()` later to reclaim orphan pages.
    pub fn delete_branch(&self, name: &str) -> Result<()> {
        if name == DEFAULT_BRANCH {
            return Err(StorageError::CannotDeleteProtectedBranch(name.to_string()));
        }
        let mut pager = self.pager.write().unwrap();
        let mut meta = pager.meta();

        let free_pool = load_freelist(&pager, meta.freelist_root)?;
        let tx_id = meta.tx_id + 1;
        let mut store = TxPageStore::new(&pager, free_pool);

        let (new_catalog, existed) = delete_branch_ref(&mut store, meta.catalog_root, name, tx_id)?;
        if !existed {
            return Err(StorageError::BranchNotFound(name.to_string()));
        }
        let new_freelist = save_freelist(&mut store, tx_id)?;
        let (dirty_pages, next_page_id, _) = store.into_parts();

        meta.tx_id = tx_id;
        meta.catalog_root = new_catalog;
        meta.freelist_root = new_freelist;
        meta.next_page_id = next_page_id;
        pager.commit_write_buffer(dirty_pages, meta)?;
        Ok(())
    }

    /// List all branches and their head commit IDs.
    pub fn list_branches(&self) -> Result<Vec<(String, CommitId)>> {
        let pager = self.pager.read().unwrap();
        list_all_branches(&*pager, pager.meta().catalog_root)
    }

    /// Return the current head `CommitId` of `branch`.
    pub fn branch_head(&self, branch: &str) -> Result<CommitId> {
        let pager = self.pager.read().unwrap();
        get_branch_head(&*pager, pager.meta().catalog_root, branch)?
            .ok_or_else(|| StorageError::BranchNotFound(branch.to_string()))
    }

    /// Find the Lowest Common Ancestor (LCA) of two commits in the commit DAG.
    pub fn find_lca(&self, a: CommitId, b: CommitId) -> Result<Option<CommitId>> {
        let pager = self.pager.read().unwrap();
        find_lca(&*pager, pager.meta().catalog_root, a, b)
    }

    /// Walk commit history of `branch` (newest first, BFS over merge parents).
    pub fn log(&self, branch: &str, limit: usize) -> Result<Vec<CommitRecord>> {
        let pager = self.pager.read().unwrap();
        let catalog = pager.meta().catalog_root;
        let head = get_branch_head(&*pager, catalog, branch)?
            .ok_or_else(|| StorageError::BranchNotFound(branch.to_string()))?;

        let mut seen = HashSet::new();
        let mut queue = VecDeque::new();
        let mut commits = Vec::new();
        seen.insert(head);
        queue.push_back(head);

        while let Some(cid) = queue.pop_front() {
            if let Some(rec) = get_commit(&*pager, catalog, cid)? {
                for &p in &rec.parents {
                    if seen.insert(p) {
                        queue.push_back(p);
                    }
                }
                commits.push(rec);
                if limit > 0 && commits.len() >= limit {
                    break;
                }
            }
        }
        // Sort newest CommitId first for intuitive log order.
        commits.sort_by_key(|a| std::cmp::Reverse(a.id));
        Ok(commits)
    }

    /// Structural-sharing O(Δ) diff between two branches (`from_branch` -> `to_branch`).
    pub fn diff_branches(
        &self,
        from_branch: &str,
        to_branch: &str,
    ) -> Result<(Vec<DiffEntry>, DiffStats)> {
        let pager = self.pager.read().unwrap();
        let catalog = pager.meta().catalog_root;
        let cid_a = get_branch_head(&*pager, catalog, from_branch)?
            .ok_or_else(|| StorageError::BranchNotFound(from_branch.to_string()))?;
        let cid_b = get_branch_head(&*pager, catalog, to_branch)?
            .ok_or_else(|| StorageError::BranchNotFound(to_branch.to_string()))?;
        let rec_a = get_commit(&*pager, catalog, cid_a)?
            .ok_or(StorageError::CommitNotFound(cid_a))?;
        let rec_b = get_commit(&*pager, catalog, cid_b)?
            .ok_or(StorageError::CommitNotFound(cid_b))?;
        btree_diff(&*pager, rec_a.root_page, rec_b.root_page)
    }

    /// Structural-sharing O(Δ) diff between two historical commits.
    pub fn diff_commits(
        &self,
        from_commit: CommitId,
        to_commit: CommitId,
    ) -> Result<(Vec<DiffEntry>, DiffStats)> {
        let pager = self.pager.read().unwrap();
        let catalog = pager.meta().catalog_root;
        let rec_a = get_commit(&*pager, catalog, from_commit)?
            .ok_or(StorageError::CommitNotFound(from_commit))?;
        let rec_b = get_commit(&*pager, catalog, to_commit)?
            .ok_or(StorageError::CommitNotFound(to_commit))?;
        btree_diff(&*pager, rec_a.root_page, rec_b.root_page)
    }

    /// 3-way merge of `source_branch` into `target_branch`.
    ///
    /// - Fast-forwards in O(1) if `target` is an ancestor of `source`.
    /// - Otherwise computes `LCA(source, target)`, runs O(Δ) diffs on both sides, detects
    ///   key-level conflicts according to `strategy`, and creates a 2-parent merge commit.
    pub fn merge(
        &self,
        source_branch: &str,
        target_branch: &str,
        strategy: MergeStrategy,
        message: Option<&str>,
    ) -> Result<MergeResult> {
        let mut pager = self.pager.write().unwrap();
        let mut meta = pager.meta();
        let catalog = meta.catalog_root;

        let src_cid = get_branch_head(&*pager, catalog, source_branch)?
            .ok_or_else(|| StorageError::BranchNotFound(source_branch.to_string()))?;
        let dst_cid = get_branch_head(&*pager, catalog, target_branch)?
            .ok_or_else(|| StorageError::BranchNotFound(target_branch.to_string()))?;

        if src_cid == dst_cid {
            return Ok(MergeResult::AlreadyUpToDate { commit_id: dst_cid });
        }

        let lca_cid = find_lca(&*pager, catalog, src_cid, dst_cid)?
            .ok_or(StorageError::InvalidData("branches share no common ancestor".into()))?;

        if lca_cid == src_cid {
            return Ok(MergeResult::AlreadyUpToDate { commit_id: dst_cid });
        }

        let free_pool = load_freelist(&pager, meta.freelist_root)?;
        let tx_id = meta.tx_id + 1;
        let mut store = TxPageStore::new(&pager, free_pool);

        // Fast-forward case: target is a direct ancestor of source!
        if lca_cid == dst_cid {
            let new_catalog = set_branch_head(&mut store, catalog, target_branch, src_cid, tx_id)?;
            let new_freelist = save_freelist(&mut store, tx_id)?;
            let (dirty_pages, next_page_id, _) = store.into_parts();

            meta.tx_id = tx_id;
            meta.catalog_root = new_catalog;
            meta.freelist_root = new_freelist;
            meta.next_page_id = next_page_id;
            pager.commit_write_buffer(dirty_pages, meta)?;
            return Ok(MergeResult::FastForward { commit_id: src_cid });
        }

        // True 3-way merge.
        let lca_rec = get_commit(&store, catalog, lca_cid)?
            .ok_or(StorageError::CommitNotFound(lca_cid))?;
        let src_rec = get_commit(&store, catalog, src_cid)?
            .ok_or(StorageError::CommitNotFound(src_cid))?;
        let dst_rec = get_commit(&store, catalog, dst_cid)?
            .ok_or(StorageError::CommitNotFound(dst_cid))?;

        let (src_diffs, _) = btree_diff(&store, lca_rec.root_page, src_rec.root_page)?;
        let (dst_diffs, _) = btree_diff(&store, lca_rec.root_page, dst_rec.root_page)?;

        let dst_change_map: HashMap<Vec<u8>, Option<Vec<u8>>> = dst_diffs
            .into_iter()
            .map(|d| match d {
                DiffEntry::Added { key, value } | DiffEntry::Modified { key, new_value: value, .. } => {
                    (key, Some(value))
                }
                DiffEntry::Removed { key, .. } => (key, None),
            })
            .collect();

        let mut conflicts = Vec::new();
        let mut to_apply: Vec<(Vec<u8>, Option<Vec<u8>>)> = Vec::new();
        let mut resolved_conflicts = 0usize;

        for change in src_diffs {
            let (key, src_val) = match change {
                DiffEntry::Added { key, value }
                | DiffEntry::Modified {
                    key,
                    new_value: value,
                    ..
                } => (key, Some(value)),
                DiffEntry::Removed { key, .. } => (key, None),
            };

            match dst_change_map.get(&key) {
                None => {
                    // Only source changed this key: apply cleanly.
                    to_apply.push((key, src_val));
                }
                Some(dst_val) if *dst_val == src_val => {
                    // Both sides made the exact same edit: convergent, no conflict.
                }
                Some(_) => {
                    // Divergent concurrent edit on the same key!
                    match strategy {
                        MergeStrategy::FailOnConflict => conflicts.push(key),
                        MergeStrategy::PreferSource => {
                            resolved_conflicts += 1;
                            to_apply.push((key, src_val));
                        }
                        MergeStrategy::PreferTarget => {
                            resolved_conflicts += 1;
                            // Keep target's existing value.
                        }
                    }
                }
            }
        }

        if !conflicts.is_empty() {
            return Err(StorageError::MergeConflict { keys: conflicts });
        }

        let applied_changes = to_apply.len();
        let mut merged_root = dst_rec.root_page;
        for (key, maybe_val) in to_apply {
            match maybe_val {
                Some(v) => {
                    merged_root = btree_put(&mut store, merged_root, &key, &v, tx_id)?;
                }
                None => {
                    let (r, _) = btree_delete(&mut store, merged_root, &key, tx_id)?;
                    merged_root = r;
                }
            }
        }

        let new_commit_id = meta.next_commit_id;
        let merge_msg = message
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("Merge branch '{source_branch}' into '{target_branch}'"));
        let merge_commit = CommitRecord {
            id: new_commit_id,
            parents: vec![dst_cid, src_cid],
            timestamp_ms: now_ms(),
            root_page: merged_root,
            message: merge_msg,
        };

        let mut new_catalog = put_commit(&mut store, catalog, &merge_commit, tx_id)?;
        new_catalog = set_branch_head(&mut store, new_catalog, target_branch, new_commit_id, tx_id)?;
        let new_freelist = save_freelist(&mut store, tx_id)?;
        let (dirty_pages, next_page_id, _) = store.into_parts();

        meta.tx_id = tx_id;
        meta.catalog_root = new_catalog;
        meta.freelist_root = new_freelist;
        meta.next_page_id = next_page_id;
        meta.next_commit_id = new_commit_id + 1;
        pager.commit_write_buffer(dirty_pages, meta)?;

        Ok(MergeResult::Merged {
            commit_id: new_commit_id,
            lca_commit: lca_cid,
            applied_changes,
            resolved_conflicts,
        })
    }

    /// Reachability Garbage Collector:
    /// 1. Prunes orphan commits unreachable from any active branch (e.g. after `delete_branch` or `reset_branch`).
    /// 2. Marks all pages reachable from the updated catalog and all live commits.
    /// 3. Places all unreachable pages in `[FIRST_DATA_PAGE .. next_page_id)` into the FreeList
    ///    so subsequent commits reuse them without growing the file.
    pub fn gc(&self) -> Result<GcReport> {
        let mut pager = self.pager.write().unwrap();
        let mut meta = pager.meta();
        let catalog = meta.catalog_root;

        let branches = list_all_branches(&*pager, catalog)?;
        let branch_heads: Vec<CommitId> = branches.iter().map(|(_, cid)| *cid).collect();
        let live_commits = reachable_commits(&*pager, catalog, &branch_heads)?;
        let all_commits = list_all_commit_ids(&*pager, catalog)?;

        let orphan_commits: Vec<CommitId> = all_commits
            .into_iter()
            .filter(|cid| !live_commits.contains(cid))
            .collect();

        // Phase 1: Remove orphan commit records from the catalog (using fresh pages so we
        // don't overwrite anything still needed by the previous meta slot before commit).
        let tx_id = meta.tx_id + 1;
        let mut store = TxPageStore::new(&pager, Vec::new());

        let mut new_catalog = catalog;
        for &orphan in &orphan_commits {
            let (updated, _) = btree_delete(&mut store, new_catalog, &commit_key(orphan), tx_id)?;
            new_catalog = updated;
        }

        // Phase 2: Mark all pages reachable from `new_catalog` and every live commit's B+Tree.
        let mut reachable: HashSet<PageId> = HashSet::new();
        btree_collect_pages(&store, new_catalog, &mut reachable)?;
        for &cid in &live_commits {
            if let Some(rec) = get_commit(&store, new_catalog, cid)? {
                btree_collect_pages(&store, rec.root_page, &mut reachable)?;
            }
        }

        // Note: also keep the OLD catalog_root tree's pages out of reclamation only until this
        // commit succeeds? Since `store` allocates fresh pages above `next_page_id` during GC,
        // the newly written freelist won't overwrite any page in the current active snapshot.
        // Any unreachable page below `meta.next_page_id` becomes safely free for FUTURE txns!
        let existing_free: HashSet<PageId> = load_freelist(&pager, meta.freelist_root)?
            .into_iter()
            .collect();
        let mut free_pages: Vec<PageId> = Vec::new();
        let mut newly_reclaimed = 0usize;

        for pid in FIRST_DATA_PAGE..meta.next_page_id {
            if !reachable.contains(&pid) {
                free_pages.push(pid);
                if !existing_free.contains(&pid) {
                    newly_reclaimed += 1;
                }
            }
        }

        // Persist the rebuilt freelist as a compact packed Overflow chain (510 PageIds per 4KB page).
        let new_freelist = write_freelist_with_fresh_pages(&mut store, &free_pages);

        let (dirty_pages, next_page_id, _) = store.into_parts();
        let total_free_pages = free_pages.len();

        meta.tx_id = tx_id;
        meta.catalog_root = new_catalog;
        meta.freelist_root = new_freelist;
        meta.next_page_id = next_page_id;
        pager.commit_write_buffer(dirty_pages, meta)?;
        pager.invalidate_cached_pages(&free_pages);

        Ok(GcReport {
            reachable_pages: reachable.len(),
            reclaimed_pages: newly_reclaimed,
            pruned_commits: orphan_commits.len(),
            total_free_pages,
        })
    }

    /// Return current storage and version-control statistics.
    pub fn stats(&self) -> Result<DbStats> {
        let pager = self.pager.read().unwrap();
        let meta = pager.meta();
        let branches = list_all_branches(&*pager, meta.catalog_root)?;
        let commits = list_all_commit_ids(&*pager, meta.catalog_root)?;
        let free_pages = load_freelist(&pager, meta.freelist_root)?.len();
        let file_size_bytes = pager.file_size_bytes()?;

        Ok(DbStats {
            tx_id: meta.tx_id,
            page_size: pager.page_size(),
            total_allocated_pages: meta.next_page_id,
            free_pages,
            branch_count: branches.len(),
            commit_count: commits.len(),
            file_size_bytes,
        })
    }

    fn commit_write_txn(
        &self,
        branch: &str,
        expected_base: CommitId,
        second_parent: Option<CommitId>,
        ops: Vec<WriteOp>,
        message: &str,
    ) -> Result<CommitId> {
        let mut pager = self.pager.write().unwrap();
        let mut meta = pager.meta();
        let catalog = meta.catalog_root;

        let current_head = get_branch_head(&*pager, catalog, branch)?
            .ok_or_else(|| StorageError::BranchNotFound(branch.to_string()))?;

        // Detect concurrent write to the same branch (optimistic check).
        if current_head != expected_base {
            return Err(StorageError::InvalidData(format!(
                "concurrent modification on branch '{branch}' (expected base commit {expected_base}, found {current_head})"
            )));
        }

        if let Some(sp) = second_parent {
            if get_commit(&*pager, catalog, sp)?.is_none() {
                return Err(StorageError::CommitNotFound(sp));
            }
        }

        let base_rec = get_commit(&*pager, catalog, current_head)?
            .ok_or(StorageError::CommitNotFound(current_head))?;

        let free_pool = load_freelist(&pager, meta.freelist_root)?;
        let tx_id = meta.tx_id + 1;

        // If WAL mode is enabled and this is a standard 1-parent commit, durably append the
        // sequential CRC32C frame first. Merge commits (2 parents) sync directly to `.bdb`
        // and truncate any pending WAL so the 2-parent DAG link is always preserved on crash.
        let mut wal_guard = self.wal.lock().unwrap();
        let wal_active = wal_guard.enabled && second_parent.is_none();
        if wal_active {
            let wal_ops: Vec<WalOp> = ops
                .iter()
                .map(|op| match op {
                    WriteOp::Put(k, v) => WalOp::Put(k.clone(), v.clone()),
                    WriteOp::Delete(k) => WalOp::Delete(k.clone()),
                })
                .collect();
            let frame = WalFrame {
                tx_id,
                branch: branch.to_string(),
                message: message.to_string(),
                ops: wal_ops,
            };
            wal_guard.writer.append(&frame, pager.sync_on_commit())?;
        }

        let mut store = TxPageStore::new(&pager, free_pool);

        let mut root = base_rec.root_page;
        for op in ops {
            match op {
                WriteOp::Put(k, v) => {
                    root = btree_put(&mut store, root, &k, &v, tx_id)?;
                }
                WriteOp::Delete(k) => {
                    let (new_root, _) = btree_delete(&mut store, root, &k, tx_id)?;
                    root = new_root;
                }
            }
        }

        let new_commit_id = meta.next_commit_id;
        let mut parents = vec![current_head];
        if let Some(sp) = second_parent {
            parents.push(sp);
        }
        let record = CommitRecord {
            id: new_commit_id,
            parents,
            timestamp_ms: now_ms(),
            root_page: root,
            message: message.to_string(),
        };

        let mut new_catalog = put_commit(&mut store, catalog, &record, tx_id)?;
        new_catalog = set_branch_head(&mut store, new_catalog, branch, new_commit_id, tx_id)?;
        let new_freelist = save_freelist(&mut store, tx_id)?;
        let (dirty_pages, next_page_id, _) = store.into_parts();

        meta.tx_id = tx_id;
        meta.catalog_root = new_catalog;
        meta.freelist_root = new_freelist;
        meta.next_page_id = next_page_id;
        meta.next_commit_id = new_commit_id + 1;

        if wal_active {
            // WAL already synced durability: write CoW pages without main-file fsync,
            // and auto-checkpoint once threshold is reached.
            wal_guard.pending_commits += 1;
            let should_checkpoint = wal_guard.pending_commits >= wal_guard.checkpoint_threshold;
            pager.commit_write_buffer_with_sync(dirty_pages, meta, should_checkpoint)?;
            if should_checkpoint {
                wal_guard.writer.truncate()?;
                wal_guard.pending_commits = 0;
            }
        } else {
            pager.commit_write_buffer(dirty_pages, meta)?;
            if wal_guard.enabled && wal_guard.pending_commits > 0 {
                wal_guard.writer.truncate()?;
                wal_guard.pending_commits = 0;
            }
        }
        Ok(new_commit_id)
    }
}

/// Immutable, isolated MVCC read snapshot pinned to a single `CommitRecord`.
pub struct Snapshot {
    pager: Arc<RwLock<Pager>>,
    commit: CommitRecord,
}

impl Snapshot {
    pub fn commit(&self) -> &CommitRecord {
        &self.commit
    }

    pub fn get(&self, key: &[u8]) -> Result<Option<Vec<u8>>> {
        let pager = self.pager.read().unwrap();
        btree_get(&*pager, self.commit.root_page, key)
    }

    pub fn scan(
        &self,
        start_inclusive: Option<&[u8]>,
        end_exclusive: Option<&[u8]>,
    ) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
        let pager = self.pager.read().unwrap();
        btree_scan(&*pager, self.commit.root_page, start_inclusive, end_exclusive)
    }

    pub fn prefix_scan(&self, prefix: &[u8]) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
        let upper = prefix_upper_bound(prefix);
        self.scan(Some(prefix), upper.as_deref())
    }
}

enum WriteOp {
    Put(Vec<u8>, Vec<u8>),
    Delete(Vec<u8>),
}

/// Atomic write transaction builder targeting a single branch.
pub struct WriteTxn<'a> {
    db: &'a Database,
    branch: String,
    base_commit: CommitId,
    ops: Vec<WriteOp>,
}

impl<'a> WriteTxn<'a> {
    pub fn put(&mut self, key: impl AsRef<[u8]>, value: impl AsRef<[u8]>) -> &mut Self {
        self.ops
            .push(WriteOp::Put(key.as_ref().to_vec(), value.as_ref().to_vec()));
        self
    }

    pub fn delete(&mut self, key: impl AsRef<[u8]>) -> &mut Self {
        self.ops.push(WriteOp::Delete(key.as_ref().to_vec()));
        self
    }

    /// Atomically apply all staged operations as a new Commit on the target branch.
    pub fn commit(self, message: &str) -> Result<CommitId> {
        self.db
            .commit_write_txn(&self.branch, self.base_commit, None, self.ops, message)
    }

    /// Atomically apply all staged operations as a 2-parent merge Commit on the target branch.
    pub fn commit_merge(self, second_parent: CommitId, message: &str) -> Result<CommitId> {
        self.db.commit_write_txn(
            &self.branch,
            self.base_commit,
            Some(second_parent),
            self.ops,
            message,
        )
    }
}

fn load_freelist(pager: &Pager, mut head_page: PageId) -> Result<Vec<PageId>> {
    let mut pages = Vec::new();
    while head_page != INVALID_PAGE_ID {
        let buf = pager.read_page(head_page)?;
        let hdr = PageHeader::parse_and_verify(head_page, &buf)?;
        if hdr.page_type != PageType::Overflow {
            return Err(StorageError::CorruptedPage {
                page_id: head_page,
                reason: format!("expected Overflow freelist page, found {:?}", hdr.page_type),
            });
        }
        let count = hdr.entry_count as usize;
        let payload_end = PAGE_HEADER_SIZE + count * 8;
        if payload_end > buf.len() {
            return Err(StorageError::CorruptedPage {
                page_id: head_page,
                reason: "freelist page entry count exceeds page size".into(),
            });
        }
        for chunk in buf[PAGE_HEADER_SIZE..payload_end].as_chunks::<8>().0 {
            pages.push(u64::from_le_bytes(*chunk));
        }
        head_page = hdr.aux;
    }
    Ok(pages)
}

/// Write an explicit list of free `PageId`s into newly allocated pages (used by `gc()`).
fn write_freelist_with_fresh_pages(store: &mut TxPageStore<'_>, free_pages: &[PageId]) -> PageId {
    if free_pages.is_empty() {
        return INVALID_PAGE_ID;
    }
    let page_size = store.page_size();
    let per_page = (page_size - PAGE_HEADER_SIZE) / 8;
    let chunks: Vec<&[PageId]> = free_pages.chunks(per_page).collect();

    let mut next_pid = INVALID_PAGE_ID;
    for chunk in chunks.into_iter().rev() {
        let pid = store.alloc_page();
        let mut buf = vec![0u8; page_size];
        let mut pos = PAGE_HEADER_SIZE;
        for &free_pid in chunk {
            buf[pos..pos + 8].copy_from_slice(&free_pid.to_le_bytes());
            pos += 8;
        }
        PageHeader::write_and_seal(
            &mut buf,
            PageType::Overflow,
            0,
            chunk.len() as u16,
            next_pid,
        );
        store.stage_page(pid, buf);
        next_pid = pid;
    }
    next_pid
}

/// Persist the remaining `free_pool` of a write transaction using pages popped from
/// `free_pool` itself so `next_page_id` never grows just to store the freelist.
fn save_freelist(store: &mut TxPageStore<'_>, _tx_id: u64) -> Result<PageId> {
    let total = store.remaining_free_pool().len();
    if total <= 1 {
        // Storing 1 free PageId inside a 1-page freelist yields zero net reusable pages;
        // the next `gc()` will reclaim it if still unused.
        return Ok(INVALID_PAGE_ID);
    }
    let page_size = store.page_size();
    let per_page = (page_size - PAGE_HEADER_SIZE) / 8;
    // Number of pages `k` popped from `free_pool` to store the remaining `total - k` entries.
    let k = total.div_ceil(per_page + 1);
    let container_pids = store.pop_free_pages(k);
    let remaining: Vec<PageId> = store.remaining_free_pool().to_vec();
    if remaining.is_empty() {
        return Ok(INVALID_PAGE_ID);
    }

    let chunks: Vec<&[PageId]> = remaining.chunks(per_page).collect();
    debug_assert!(chunks.len() <= container_pids.len());

    let mut next_pid = INVALID_PAGE_ID;
    for (i, chunk) in chunks.into_iter().enumerate().rev() {
        let pid = container_pids[i];
        let mut buf = vec![0u8; page_size];
        let mut pos = PAGE_HEADER_SIZE;
        for &free_pid in chunk {
            buf[pos..pos + 8].copy_from_slice(&free_pid.to_le_bytes());
            pos += 8;
        }
        PageHeader::write_and_seal(
            &mut buf,
            PageType::Overflow,
            0,
            chunk.len() as u16,
            next_pid,
        );
        store.stage_page(pid, buf);
        next_pid = pid;
    }
    Ok(next_pid)
}
