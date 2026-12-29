//! Git-like Commit Graph, Branches, Lowest Common Ancestor (LCA), and 3-Way Merge metadata.
//!
//! Stored inside the System Catalog CoW B+Tree (`meta.catalog_root`):
//! - `b/<branch_name>` -> `commit_id: u64` (Big-Endian)
//! - `c/<commit_id_be>` -> serialized `CommitRecord`

use std::collections::{HashMap, HashSet, VecDeque};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::btree::{btree_delete, btree_get, btree_put, btree_scan};
use crate::error::{Result, StorageError};
use crate::page::PageId;
use crate::pager::{PageReader, PageWriter};

pub type CommitId = u64;

pub const DEFAULT_BRANCH: &str = "main";

const BRANCH_PREFIX: &[u8] = b"b/";
const COMMIT_PREFIX: &[u8] = b"c/";

/// Immutable commit record pointing to a CoW B+Tree root page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommitRecord {
    pub id: CommitId,
    /// 0 parents for initial root commit, 1 parent for normal commit, 2 parents for merge commit.
    pub parents: Vec<CommitId>,
    pub timestamp_ms: u64,
    pub root_page: PageId,
    pub message: String,
}

impl CommitRecord {
    pub fn encode(&self) -> Vec<u8> {
        let msg_bytes = self.message.as_bytes();
        let mut buf = Vec::with_capacity(8 + 2 + self.parents.len() * 8 + 8 + 8 + 4 + msg_bytes.len());
        buf.extend_from_slice(&self.id.to_le_bytes());
        buf.extend_from_slice(&(self.parents.len() as u16).to_le_bytes());
        for &p in &self.parents {
            buf.extend_from_slice(&p.to_le_bytes());
        }
        buf.extend_from_slice(&self.timestamp_ms.to_le_bytes());
        buf.extend_from_slice(&self.root_page.to_le_bytes());
        buf.extend_from_slice(&(msg_bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(msg_bytes);
        buf
    }

    pub fn decode(buf: &[u8]) -> Result<Self> {
        let err = |m: &str| StorageError::InvalidData(format!("CommitRecord: {m}"));
        if buf.len() < 10 {
            return Err(err("too short"));
        }
        let id = u64::from_le_bytes(buf[0..8].try_into().unwrap());
        let parent_count = u16::from_le_bytes([buf[8], buf[9]]) as usize;
        let mut pos = 10;

        if pos + parent_count * 8 + 20 > buf.len() {
            return Err(err("truncated parents or fixed fields"));
        }
        let mut parents = Vec::with_capacity(parent_count);
        for _ in 0..parent_count {
            parents.push(u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap()));
            pos += 8;
        }
        let timestamp_ms = u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap());
        pos += 8;
        let root_page = u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap());
        pos += 8;
        let msg_len = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if pos + msg_len > buf.len() {
            return Err(err("truncated commit message"));
        }
        let message = String::from_utf8(buf[pos..pos + msg_len].to_vec())
            .map_err(|_| err("invalid utf-8 commit message"))?;

        Ok(CommitRecord {
            id,
            parents,
            timestamp_ms,
            root_page,
            message,
        })
    }
}

/// Strategy when a 3-way merge encounters the same key modified differently on both branches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MergeStrategy {
    /// Abort the merge and return `StorageError::MergeConflict { keys }`.
    FailOnConflict,
    /// Resolve conflicts by accepting the source branch's change (`theirs`).
    PreferSource,
    /// Resolve conflicts by keeping the target branch's change (`ours`).
    PreferTarget,
}

/// Outcome of a `merge` operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MergeResult {
    /// Target already contained all commits from source.
    AlreadyUpToDate { commit_id: CommitId },
    /// Target was a direct ancestor of source; pointer moved in O(1).
    FastForward { commit_id: CommitId },
    /// True 3-way merge created a new 2-parent merge commit.
    Merged {
        commit_id: CommitId,
        lca_commit: CommitId,
        applied_changes: usize,
        resolved_conflicts: usize,
    },
}

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub fn validate_branch_name(name: &str) -> Result<()> {
    if name.is_empty()
        || name.len() > 128
        || name.starts_with('/')
        || name.ends_with('/')
        || name.contains("..")
        || name.chars().any(|c| c.is_control() || c.is_whitespace())
    {
        return Err(StorageError::InvalidBranchName(name.to_string()));
    }
    Ok(())
}

pub fn branch_key(name: &str) -> Vec<u8> {
    let mut k = Vec::with_capacity(BRANCH_PREFIX.len() + name.len());
    k.extend_from_slice(BRANCH_PREFIX);
    k.extend_from_slice(name.as_bytes());
    k
}

pub fn commit_key(id: CommitId) -> Vec<u8> {
    let mut k = Vec::with_capacity(COMMIT_PREFIX.len() + 8);
    k.extend_from_slice(COMMIT_PREFIX);
    k.extend_from_slice(&id.to_be_bytes());
    k
}

pub fn prefix_upper_bound(prefix: &[u8]) -> Option<Vec<u8>> {
    let mut upper = prefix.to_vec();
    while let Some(last) = upper.pop() {
        if last < 0xFF {
            upper.push(last + 1);
            return Some(upper);
        }
    }
    None
}

pub fn get_branch_head<R: PageReader>(
    reader: &R,
    catalog_root: PageId,
    name: &str,
) -> Result<Option<CommitId>> {
    let Some(bytes) = btree_get(reader, catalog_root, &branch_key(name))? else {
        return Ok(None);
    };
    if bytes.len() != 8 {
        return Err(StorageError::InvalidData("invalid branch commit id".into()));
    }
    Ok(Some(u64::from_be_bytes(bytes.try_into().unwrap())))
}

pub fn set_branch_head<W: PageWriter>(
    writer: &mut W,
    catalog_root: PageId,
    name: &str,
    commit_id: CommitId,
    tx_id: u64,
) -> Result<PageId> {
    btree_put(
        writer,
        catalog_root,
        &branch_key(name),
        &commit_id.to_be_bytes(),
        tx_id,
    )
}

pub fn delete_branch_ref<W: PageWriter>(
    writer: &mut W,
    catalog_root: PageId,
    name: &str,
    tx_id: u64,
) -> Result<(PageId, bool)> {
    btree_delete(writer, catalog_root, &branch_key(name), tx_id)
}

pub fn list_all_branches<R: PageReader>(
    reader: &R,
    catalog_root: PageId,
) -> Result<Vec<(String, CommitId)>> {
    let upper = prefix_upper_bound(BRANCH_PREFIX);
    let pairs = btree_scan(reader, catalog_root, Some(BRANCH_PREFIX), upper.as_deref())?;
    let mut out = Vec::with_capacity(pairs.len());
    for (k, v) in pairs {
        let name = String::from_utf8(k[BRANCH_PREFIX.len()..].to_vec())
            .map_err(|_| StorageError::InvalidData("non-utf8 branch name".into()))?;
        if v.len() != 8 {
            return Err(StorageError::InvalidData("invalid branch head bytes".into()));
        }
        let cid = u64::from_be_bytes(v.try_into().unwrap());
        out.push((name, cid));
    }
    Ok(out)
}

pub fn get_commit<R: PageReader>(
    reader: &R,
    catalog_root: PageId,
    id: CommitId,
) -> Result<Option<CommitRecord>> {
    let Some(bytes) = btree_get(reader, catalog_root, &commit_key(id))? else {
        return Ok(None);
    };
    Ok(Some(CommitRecord::decode(&bytes)?))
}

pub fn put_commit<W: PageWriter>(
    writer: &mut W,
    catalog_root: PageId,
    record: &CommitRecord,
    tx_id: u64,
) -> Result<PageId> {
    btree_put(
        writer,
        catalog_root,
        &commit_key(record.id),
        &record.encode(),
        tx_id,
    )
}

pub fn list_all_commit_ids<R: PageReader>(
    reader: &R,
    catalog_root: PageId,
) -> Result<Vec<CommitId>> {
    let upper = prefix_upper_bound(COMMIT_PREFIX);
    let pairs = btree_scan(reader, catalog_root, Some(COMMIT_PREFIX), upper.as_deref())?;
    let mut ids = Vec::with_capacity(pairs.len());
    for (k, _) in pairs {
        if k.len() == COMMIT_PREFIX.len() + 8 {
            let cid = u64::from_be_bytes(k[COMMIT_PREFIX.len()..].try_into().unwrap());
            ids.push(cid);
        }
    }
    Ok(ids)
}

/// Find the Lowest Common Ancestor (LCA) of commits `a` and `b` in the commit DAG.
pub fn find_lca<R: PageReader>(
    reader: &R,
    catalog_root: PageId,
    a: CommitId,
    b: CommitId,
) -> Result<Option<CommitId>> {
    if a == b {
        return Ok(Some(a));
    }

    // BFS from `a` to collect all ancestors and their minimum distance from `a`.
    let mut dist_a: HashMap<CommitId, usize> = HashMap::new();
    let mut queue = VecDeque::new();
    dist_a.insert(a, 0);
    queue.push_back(a);

    while let Some(cid) = queue.pop_front() {
        let d = dist_a[&cid];
        if let Some(rec) = get_commit(reader, catalog_root, cid)? {
            for p in rec.parents {
                if let std::collections::hash_map::Entry::Vacant(e) = dist_a.entry(p) {
                    e.insert(d + 1);
                    queue.push_back(p);
                }
            }
        }
    }

    // BFS from `b`: choose the shared ancestor minimizing total graph distance.
    let mut visited_b: HashSet<CommitId> = HashSet::new();
    let mut queue_b = VecDeque::new();
    visited_b.insert(b);
    queue_b.push_back((b, 0usize));

    let mut best: Option<(usize, CommitId)> = None;
    while let Some((cid, db)) = queue_b.pop_front() {
        if let Some(&da) = dist_a.get(&cid) {
            let score = da + db;
            if best.is_none_or(|(best_score, _)| score < best_score) {
                best = Some((score, cid));
            }
        }
        if let Some(rec) = get_commit(reader, catalog_root, cid)? {
            for p in rec.parents {
                if visited_b.insert(p) {
                    queue_b.push_back((p, db + 1));
                }
            }
        }
    }

    Ok(best.map(|(_, cid)| cid))
}

/// Collect all commits reachable from a set of branch head commits.
pub fn reachable_commits<R: PageReader>(
    reader: &R,
    catalog_root: PageId,
    heads: &[CommitId],
) -> Result<HashSet<CommitId>> {
    let mut visited = HashSet::new();
    let mut queue = VecDeque::new();
    for &h in heads {
        if visited.insert(h) {
            queue.push_back(h);
        }
    }
    while let Some(cid) = queue.pop_front() {
        if let Some(rec) = get_commit(reader, catalog_root, cid)? {
            for p in rec.parents {
                if visited.insert(p) {
                    queue.push_back(p);
                }
            }
        }
    }
    Ok(visited)
}
