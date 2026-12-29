use std::fs::{self, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use branchdb_storage::{
    DEFAULT_BRANCH, DEFAULT_PAGE_SIZE, Database, DiffEntry, MergeResult, MergeStrategy,
    StorageError,
};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDbPath {
    path: PathBuf,
}

impl TempDbPath {
    fn new(label: &str) -> Self {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("branchdb_test_{pid}_{id}_{label}.bdb"));
        let _ = fs::remove_file(&path);
        Self { path }
    }
}

impl Drop for TempDbPath {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

#[test]
fn basic_crud_range_scan_and_persistence() {
    let tmp = TempDbPath::new("crud");
    {
        let db = Database::open(&tmp.path).unwrap();
        db.set_sync_on_commit(false);

        let mut tx = db.begin_write(DEFAULT_BRANCH).unwrap();
        for i in 0u32..500 {
            let k = format!("user:{i:04}");
            let v = format!("value-for-user-{i:04}");
            tx.put(k.as_bytes(), v.as_bytes());
        }
        let c2 = tx.commit("insert 500 users").unwrap();
        assert_eq!(c2, 2);

        // Update & delete a subset
        let mut tx2 = db.begin_write(DEFAULT_BRANCH).unwrap();
        tx2.put(b"user:0010", b"updated-10");
        for i in 100u32..250 {
            tx2.delete(format!("user:{i:04}").as_bytes());
        }
        tx2.commit("update 10 and delete 150 users").unwrap();
    }

    // Reopen from disk and verify full durability.
    let db = Database::open(&tmp.path).unwrap();
    let snap = db.snapshot(DEFAULT_BRANCH).unwrap();
    assert_eq!(snap.get(b"user:0010").unwrap().as_deref(), Some(b"updated-10".as_slice()));
    assert_eq!(snap.get(b"user:0150").unwrap(), None);
    assert_eq!(snap.get(b"user:0499").unwrap().as_deref(), Some(b"value-for-user-0499".as_slice()));

    let all = snap.prefix_scan(b"user:").unwrap();
    assert_eq!(all.len(), 350);

    // Time travel back to commit 2 (before deletes!)
    let snap_c2 = db.snapshot_at_commit(2).unwrap();
    assert_eq!(snap_c2.prefix_scan(b"user:").unwrap().len(), 500);
    assert_eq!(
        snap_c2.get(b"user:0150").unwrap().as_deref(),
        Some(b"value-for-user-0150".as_slice())
    );
}

#[test]
fn large_overflow_values_roundtrip() {
    let tmp = TempDbPath::new("overflow");
    let db = Database::open(&tmp.path).unwrap();
    db.set_sync_on_commit(false);

    // 32 KiB value spans multiple 4 KiB overflow pages.
    let big_val: Vec<u8> = (0..32_768).map(|i| ((i * 31 + 7) % 251) as u8).collect();
    db.put(DEFAULT_BRANCH, b"embedding:doc1", &big_val, "store 32KiB blob")
        .unwrap();

    drop(db);
    let db = Database::open(&tmp.path).unwrap();
    let snap = db.snapshot(DEFAULT_BRANCH).unwrap();
    assert_eq!(snap.get(b"embedding:doc1").unwrap().unwrap(), big_val);
}

#[test]
fn mvcc_snapshot_isolation_and_zero_copy_branching() {
    let tmp = TempDbPath::new("branching");
    let db = Database::open(&tmp.path).unwrap();
    db.set_sync_on_commit(false);

    db.put(DEFAULT_BRANCH, b"k1", b"v1", "c2").unwrap();
    let snap_before = db.snapshot(DEFAULT_BRANCH).unwrap();

    // Create branch "agent-a" from main
    db.create_branch("agent-a", DEFAULT_BRANCH).unwrap();

    // Mutate main and agent-a independently
    db.put(DEFAULT_BRANCH, b"k1", b"v1-main", "main edit").unwrap();
    db.put("agent-a", b"k1", b"v1-agent-a", "agent-a edit").unwrap();
    db.put("agent-a", b"k2", b"only-in-agent-a", "agent-a add").unwrap();

    // Old MVCC snapshot is completely isolated from subsequent writes!
    assert_eq!(snap_before.get(b"k1").unwrap().as_deref(), Some(b"v1".as_slice()));
    assert_eq!(snap_before.get(b"k2").unwrap(), None);

    // Main and agent-a see their own isolated realities.
    let main_snap = db.snapshot(DEFAULT_BRANCH).unwrap();
    let agent_snap = db.snapshot("agent-a").unwrap();
    assert_eq!(main_snap.get(b"k1").unwrap().as_deref(), Some(b"v1-main".as_slice()));
    assert_eq!(main_snap.get(b"k2").unwrap(), None);
    assert_eq!(agent_snap.get(b"k1").unwrap().as_deref(), Some(b"v1-agent-a".as_slice()));
    assert_eq!(agent_snap.get(b"k2").unwrap().as_deref(), Some(b"only-in-agent-a".as_slice()));
}

#[test]
fn structural_sharing_diff_skips_untouched_subtrees() {
    let tmp = TempDbPath::new("structural_diff");
    let db = Database::open(&tmp.path).unwrap();
    db.set_sync_on_commit(false);

    // Insert 2,000 keys so the CoW B+Tree has multiple levels and dozens of leaf pages.
    let mut tx = db.begin_write(DEFAULT_BRANCH).unwrap();
    for i in 0u32..2000 {
        let k = format!("mem:{i:05}");
        let v = format!("payload-{i:05}-xxxxxxxxxxxxxxxxxxxxxxxx");
        tx.put(k.as_bytes(), v.as_bytes());
    }
    tx.commit("seed 2000 keys").unwrap();

    // Branch and modify ONLY 2 keys out of 2,000!
    db.create_branch("exp", DEFAULT_BRANCH).unwrap();
    let mut tx2 = db.begin_write("exp").unwrap();
    tx2.put(b"mem:01234", b"modified-value");
    tx2.put(b"mem:99999", b"brand-new-value");
    tx2.delete(b"mem:00005");
    tx2.commit("3 small edits").unwrap();

    let (diffs, stats) = db.diff_branches(DEFAULT_BRANCH, "exp").unwrap();
    assert_eq!(diffs.len(), 3);
    assert!(diffs.iter().any(|d| matches!(d, DiffEntry::Removed { key, .. } if key == b"mem:00005")));
    assert!(diffs.iter().any(|d| matches!(d, DiffEntry::Modified { key, new_value, .. } if key == b"mem:01234" && new_value == b"modified-value")));
    assert!(diffs.iter().any(|d| matches!(d, DiffEntry::Added { key, value } if key == b"mem:99999" && value == b"brand-new-value")));

    // Verify O(Δ) structural-sharing pruning actually skipped untouched subtrees!
    assert!(
        stats.skipped_subtrees >= 10,
        "expected structural diff to skip untouched subtrees, got {stats:?}"
    );
}

#[test]
fn three_way_merge_fast_forward_clean_and_conflict() {
    let tmp = TempDbPath::new("merge");
    let db = Database::open(&tmp.path).unwrap();
    db.set_sync_on_commit(false);

    let mut tx = db.begin_write(DEFAULT_BRANCH).unwrap();
    tx.put(b"shared", b"base");
    tx.put(b"a", b"1");
    tx.put(b"b", b"2");
    tx.commit("base state").unwrap();

    // 1. Fast-forward merge
    db.create_branch("ff-branch", DEFAULT_BRANCH).unwrap();
    db.put("ff-branch", b"ff_key", b"ff_val", "ff commit").unwrap();
    let ff_res = db
        .merge("ff-branch", DEFAULT_BRANCH, MergeStrategy::FailOnConflict, None)
        .unwrap();
    assert!(matches!(ff_res, MergeResult::FastForward { .. }));
    assert_eq!(
        db.snapshot(DEFAULT_BRANCH).unwrap().get(b"ff_key").unwrap().as_deref(),
        Some(b"ff_val".as_slice())
    );

    // 2. Clean 3-way merge (disjoint edits on main vs feature)
    db.create_branch("feat", DEFAULT_BRANCH).unwrap();
    db.put(DEFAULT_BRANCH, b"a", b"1-from-main", "main modifies a").unwrap();
    db.put("feat", b"b", b"2-from-feat", "feat modifies b").unwrap();
    db.put("feat", b"c", b"3-new", "feat adds c").unwrap();

    let merged = db
        .merge("feat", DEFAULT_BRANCH, MergeStrategy::FailOnConflict, None)
        .unwrap();
    assert!(matches!(
        merged,
        MergeResult::Merged {
            applied_changes: 2,
            resolved_conflicts: 0,
            ..
        }
    ));
    let snap = db.snapshot(DEFAULT_BRANCH).unwrap();
    assert_eq!(snap.get(b"a").unwrap().as_deref(), Some(b"1-from-main".as_slice()));
    assert_eq!(snap.get(b"b").unwrap().as_deref(), Some(b"2-from-feat".as_slice()));
    assert_eq!(snap.get(b"c").unwrap().as_deref(), Some(b"3-new".as_slice()));

    // 3. Conflicting 3-way merge
    db.create_branch("conflict-br", DEFAULT_BRANCH).unwrap();
    db.put(DEFAULT_BRANCH, b"shared", b"main-wins", "main edit").unwrap();
    db.put("conflict-br", b"shared", b"src-wins", "branch edit").unwrap();

    let err = db
        .merge("conflict-br", DEFAULT_BRANCH, MergeStrategy::FailOnConflict, None)
        .unwrap_err();
    match err {
        StorageError::MergeConflict { keys } => assert_eq!(keys, vec![b"shared".to_vec()]),
        other => panic!("expected MergeConflict, got {other:?}"),
    }

    // Resolve with PreferSource
    let resolved = db
        .merge("conflict-br", DEFAULT_BRANCH, MergeStrategy::PreferSource, None)
        .unwrap();
    assert!(matches!(
        resolved,
        MergeResult::Merged {
            resolved_conflicts: 1,
            ..
        }
    ));
    assert_eq!(
        db.snapshot(DEFAULT_BRANCH).unwrap().get(b"shared").unwrap().as_deref(),
        Some(b"src-wins".as_slice())
    );
}

#[test]
fn torn_meta_page_crash_recovery_falls_back_to_previous_valid_commit() {
    let tmp = TempDbPath::new("crash_recovery");
    let tx_id_before_corrupt;
    {
        let db = Database::open(&tmp.path).unwrap();
        db.set_sync_on_commit(false);
        db.put(DEFAULT_BRANCH, b"k", b"v1", "commit v1").unwrap();
        db.put(DEFAULT_BRANCH, b"k", b"v2", "commit v2").unwrap();
        tx_id_before_corrupt = db.stats().unwrap().tx_id;
    }

    // Corrupt the newest Meta Page slot (simulate power loss mid-write of the latest commit).
    let newest_slot = if tx_id_before_corrupt % 2 == 0 { 0u64 } else { 1u64 };
    {
        let mut f = OpenOptions::new().read(true).write(true).open(&tmp.path).unwrap();
        f.seek(SeekFrom::Start(newest_slot * DEFAULT_PAGE_SIZE as u64 + 20))
            .unwrap();
        f.write_all(&[0xDE, 0xAD, 0xBE, 0xEF]).unwrap();
        f.sync_all().unwrap();
    }

    // Reopen must automatically fall back to the previous valid Meta Page ("v1")!
    let db = Database::open(&tmp.path).unwrap();
    let snap = db.snapshot(DEFAULT_BRANCH).unwrap();
    assert_eq!(snap.get(b"k").unwrap().as_deref(), Some(b"v1".as_slice()));
}

#[test]
fn gc_prunes_deleted_branch_commits_and_reuses_reclaimed_pages() {
    let tmp = TempDbPath::new("gc");
    let db = Database::open(&tmp.path).unwrap();
    db.set_sync_on_commit(false);

    db.put(DEFAULT_BRANCH, b"keep", b"alive", "keep me").unwrap();

    // Create a scratch branch, write lots of data, then delete the branch.
    db.create_branch("scratch-agent", DEFAULT_BRANCH).unwrap();
    let mut tx = db.begin_write("scratch-agent").unwrap();
    for i in 0u32..300 {
        tx.put(
            format!("temp:{i:04}").as_bytes(),
            format!("temporary-blob-data-{i:04}-0123456789abcdef").as_bytes(),
        );
    }
    tx.commit("heavy scratch write").unwrap();
    db.delete_branch("scratch-agent").unwrap();

    let stats_before_gc = db.stats().unwrap();
    let report = db.gc().unwrap();
    assert!(report.pruned_commits >= 1);
    assert!(report.reclaimed_pages > 0);
    assert!(report.total_free_pages > 0);

    // Subsequent writes should reuse freed pages rather than growing the file high-water mark rapidly.
    let pages_after_gc = db.stats().unwrap().total_allocated_pages;
    db.put(DEFAULT_BRANCH, b"after_gc", b"reused", "post-gc write")
        .unwrap();
    let pages_after_write = db.stats().unwrap().total_allocated_pages;
    assert!(
        pages_after_write <= pages_after_gc + 2,
        "expected page reuse (before_gc={}, after_gc={}, after_write={})",
        stats_before_gc.total_allocated_pages,
        pages_after_gc,
        pages_after_write
    );

    // Verify live data on main is completely intact.
    let snap = db.snapshot(DEFAULT_BRANCH).unwrap();
    assert_eq!(snap.get(b"keep").unwrap().as_deref(), Some(b"alive".as_slice()));
    assert_eq!(snap.get(b"after_gc").unwrap().as_deref(), Some(b"reused".as_slice()));
}

#[test]
fn wal_mode_checkpoint_and_crash_recovery_with_torn_tail() {
    use branchdb_storage::wal::{WalFrame, WalOp, WalWriter, wal_path_for};

    let tmp = TempDbPath::new("wal_recovery");
    let wal_path = wal_path_for(&tmp.path);
    let _ = fs::remove_file(&wal_path);

    let last_durable_tx;
    {
        let db = Database::open(&tmp.path).unwrap();
        db.set_wal_checkpoint_threshold(10);
        db.set_wal_mode(true).unwrap();

        db.put(DEFAULT_BRANCH, b"k1", b"v1", "wal commit 1").unwrap();
        db.put(DEFAULT_BRANCH, b"k2", b"v2", "wal commit 2").unwrap();
        let flushed = db.checkpoint().unwrap();
        assert_eq!(flushed, 2);
        last_durable_tx = db.stats().unwrap().tx_id;
    }

    // Simulate power failure where 2 newer commits were synced to `-wal` (plus a torn half-written
    // 3rd frame at EOF) before reaching the main `.bdb` Meta Page!
    {
        let mut writer = WalWriter::new(&tmp.path);
        writer
            .append(
                &WalFrame {
                    tx_id: last_durable_tx + 1,
                    branch: DEFAULT_BRANCH.to_string(),
                    message: "replayed commit 3".to_string(),
                    ops: vec![WalOp::Put(b"k3".to_vec(), b"recovered-v3".to_vec())],
                },
                true,
            )
            .unwrap();
        writer
            .append(
                &WalFrame {
                    tx_id: last_durable_tx + 2,
                    branch: DEFAULT_BRANCH.to_string(),
                    message: "replayed commit 4".to_string(),
                    ops: vec![WalOp::Put(b"k1".to_vec(), b"updated-via-wal".to_vec())],
                },
                true,
            )
            .unwrap();

        // Append torn garbage bytes at EOF (simulates mid-write crash).
        let mut f = OpenOptions::new().append(true).open(&wal_path).unwrap();
        f.write_all(b"BWAL\x99\x00\x00\x00half_written_garbage").unwrap();
        f.sync_all().unwrap();
    }

    // Reopen must replay valid WAL frames #3 and #4, ignore the torn tail, and truncate WAL.
    let db = Database::open(&tmp.path).unwrap();
    let snap = db.snapshot(DEFAULT_BRANCH).unwrap();
    assert_eq!(
        snap.get(b"k1").unwrap().as_deref(),
        Some(b"updated-via-wal".as_slice())
    );
    assert_eq!(snap.get(b"k2").unwrap().as_deref(), Some(b"v2".as_slice()));
    assert_eq!(
        snap.get(b"k3").unwrap().as_deref(),
        Some(b"recovered-v3".as_slice())
    );
    assert_eq!(fs::metadata(&wal_path).unwrap().len(), 0);
    let _ = fs::remove_file(&wal_path);
}
