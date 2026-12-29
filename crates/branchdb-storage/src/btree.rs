//! Persistent Copy-on-Write (CoW) B+Tree with Overflow Pages, Range Scans, and O(Δ) Diff.
//!
//! # Key Invariants
//! 1. **Immutability**: No committed page is ever mutated in place. Every `put` or `delete`
//!    allocates fresh pages along the root-to-leaf path (path copying), leaving all prior
//!    root `PageId`s valid forever (until reclaimed by GC).
//! 2. **Bounded Entry Sizes**:
//!    - Keys are bounded to `MAX_KEY_SIZE` (1024 bytes).
//!    - Values up to `MAX_INLINE_VALUE` (512 bytes) are stored inline in leaf pages; larger
//!      values are transparently stored in a singly-linked chain of `Overflow` pages.
//!    - Together with `DEFAULT_PAGE_SIZE = 4096`, every page is guaranteed to fit at least
//!      two entries, so node splits always produce two valid non-empty pages.
//! 3. **Structural-Sharing Diff**:
//!    Because committed pages are immutable, two trees sharing a `PageId` are guaranteed to
//!    hold identical subtrees. `btree_diff` skips shared `PageId`s in O(1) without reading
//!    them from disk, making diff complexity O(Δ) instead of O(N).

use std::cmp::Ordering;
use std::collections::HashSet;

use crate::error::{Result, StorageError};
use crate::page::{INVALID_PAGE_ID, PAGE_HEADER_SIZE, PageHeader, PageId, PageType};
use crate::pager::{PageReader, PageWriter};

pub const MAX_KEY_SIZE: usize = 1024;
pub const MAX_INLINE_VALUE: usize = 512;
pub const MAX_VALUE_SIZE: usize = 16 * 1024 * 1024; // 16 MiB

const VAL_KIND_INLINE: u8 = 0;
const VAL_KIND_OVERFLOW: u8 = 1;

/// Representation of a value stored inside a Leaf page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StoredValue {
    Inline(Vec<u8>),
    Overflow { total_len: u32, head_page: PageId },
}

impl StoredValue {
    fn encoded_payload_len(&self) -> usize {
        match self {
            StoredValue::Inline(bytes) => bytes.len(),
            StoredValue::Overflow { .. } => 8,
        }
    }

    fn resolve<R: PageReader>(&self, reader: &R) -> Result<Vec<u8>> {
        match self {
            StoredValue::Inline(bytes) => Ok(bytes.clone()),
            StoredValue::Overflow {
                total_len,
                head_page,
            } => read_overflow(reader, *head_page, *total_len as usize),
        }
    }
}

#[derive(Debug, Clone)]
struct LeafEntry {
    key: Vec<u8>,
    value: StoredValue,
}

impl LeafEntry {
    fn encoded_size(&self) -> usize {
        // key_len(2) + val_kind(1) + val_len(4) + key + payload
        7 + self.key.len() + self.value.encoded_payload_len()
    }
}

#[derive(Debug, Clone)]
struct LeafNode {
    entries: Vec<LeafEntry>,
}

impl LeafNode {
    fn encoded_size(&self) -> usize {
        PAGE_HEADER_SIZE + self.entries.iter().map(LeafEntry::encoded_size).sum::<usize>()
    }

    fn encode(&self, page_size: usize, tx_id: u64) -> Vec<u8> {
        debug_assert!(self.encoded_size() <= page_size);
        let mut buf = vec![0u8; page_size];
        let mut pos = PAGE_HEADER_SIZE;

        for entry in &self.entries {
            let key_len = entry.key.len() as u16;
            buf[pos..pos + 2].copy_from_slice(&key_len.to_le_bytes());
            pos += 2;

            match &entry.value {
                StoredValue::Inline(val) => {
                    buf[pos] = VAL_KIND_INLINE;
                    pos += 1;
                    buf[pos..pos + 4].copy_from_slice(&(val.len() as u32).to_le_bytes());
                    pos += 4;
                    buf[pos..pos + entry.key.len()].copy_from_slice(&entry.key);
                    pos += entry.key.len();
                    buf[pos..pos + val.len()].copy_from_slice(val);
                    pos += val.len();
                }
                StoredValue::Overflow {
                    total_len,
                    head_page,
                } => {
                    buf[pos] = VAL_KIND_OVERFLOW;
                    pos += 1;
                    buf[pos..pos + 4].copy_from_slice(&total_len.to_le_bytes());
                    pos += 4;
                    buf[pos..pos + entry.key.len()].copy_from_slice(&entry.key);
                    pos += entry.key.len();
                    buf[pos..pos + 8].copy_from_slice(&head_page.to_le_bytes());
                    pos += 8;
                }
            }
        }

        PageHeader::write_and_seal(
            &mut buf,
            PageType::Leaf,
            0,
            self.entries.len() as u16,
            tx_id,
        );
        buf
    }

    fn decode(page_id: PageId, buf: &[u8], entry_count: u16) -> Result<Self> {
        let mut entries = Vec::with_capacity(entry_count as usize);
        let mut pos = PAGE_HEADER_SIZE;

        for _ in 0..entry_count {
            if pos + 7 > buf.len() {
                return Err(StorageError::CorruptedPage {
                    page_id,
                    reason: "truncated leaf entry header".into(),
                });
            }
            let key_len = u16::from_le_bytes([buf[pos], buf[pos + 1]]) as usize;
            let val_kind = buf[pos + 2];
            let val_len = u32::from_le_bytes(buf[pos + 3..pos + 7].try_into().unwrap());
            pos += 7;

            if pos + key_len > buf.len() {
                return Err(StorageError::CorruptedPage {
                    page_id,
                    reason: "truncated leaf key".into(),
                });
            }
            let key = buf[pos..pos + key_len].to_vec();
            pos += key_len;

            let value = match val_kind {
                VAL_KIND_INLINE => {
                    let vlen = val_len as usize;
                    if pos + vlen > buf.len() {
                        return Err(StorageError::CorruptedPage {
                            page_id,
                            reason: "truncated inline leaf value".into(),
                        });
                    }
                    let val = buf[pos..pos + vlen].to_vec();
                    pos += vlen;
                    StoredValue::Inline(val)
                }
                VAL_KIND_OVERFLOW => {
                    if pos + 8 > buf.len() {
                        return Err(StorageError::CorruptedPage {
                            page_id,
                            reason: "truncated overflow page pointer".into(),
                        });
                    }
                    let head_page = u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap());
                    pos += 8;
                    StoredValue::Overflow {
                        total_len: val_len,
                        head_page,
                    }
                }
                other => {
                    return Err(StorageError::CorruptedPage {
                        page_id,
                        reason: format!("unknown value kind {other}"),
                    });
                }
            };

            entries.push(LeafEntry { key, value });
        }

        Ok(LeafNode { entries })
    }
}

#[derive(Debug, Clone)]
struct InternalNode {
    /// Sorted separator keys (`keys.len() + 1 == children.len()`).
    /// Child `i` holds keys `< keys[i]` (and `>= keys[i - 1]` for `i > 0`).
    keys: Vec<Vec<u8>>,
    children: Vec<PageId>,
}

impl InternalNode {
    fn encoded_size(&self) -> usize {
        // header(16) + child[0](8) + sum(key_len(2) + key + child[i+1](8))
        PAGE_HEADER_SIZE
            + 8
            + self
                .keys
                .iter()
                .map(|k| 10 + k.len())
                .sum::<usize>()
    }

    fn encode(&self, page_size: usize, tx_id: u64) -> Vec<u8> {
        debug_assert_eq!(self.children.len(), self.keys.len() + 1);
        debug_assert!(self.encoded_size() <= page_size);

        let mut buf = vec![0u8; page_size];
        let mut pos = PAGE_HEADER_SIZE;

        buf[pos..pos + 8].copy_from_slice(&self.children[0].to_le_bytes());
        pos += 8;

        for (i, key) in self.keys.iter().enumerate() {
            let key_len = key.len() as u16;
            buf[pos..pos + 2].copy_from_slice(&key_len.to_le_bytes());
            pos += 2;
            buf[pos..pos + key.len()].copy_from_slice(key);
            pos += key.len();
            buf[pos..pos + 8].copy_from_slice(&self.children[i + 1].to_le_bytes());
            pos += 8;
        }

        PageHeader::write_and_seal(
            &mut buf,
            PageType::Internal,
            0,
            self.keys.len() as u16,
            tx_id,
        );
        buf
    }

    fn decode(page_id: PageId, buf: &[u8], key_count: u16) -> Result<Self> {
        let kcount = key_count as usize;
        let mut pos = PAGE_HEADER_SIZE;
        if pos + 8 > buf.len() {
            return Err(StorageError::CorruptedPage {
                page_id,
                reason: "truncated internal child[0]".into(),
            });
        }

        let mut keys = Vec::with_capacity(kcount);
        let mut children = Vec::with_capacity(kcount + 1);
        children.push(u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap()));
        pos += 8;

        for _ in 0..kcount {
            if pos + 2 > buf.len() {
                return Err(StorageError::CorruptedPage {
                    page_id,
                    reason: "truncated internal key length".into(),
                });
            }
            let key_len = u16::from_le_bytes([buf[pos], buf[pos + 1]]) as usize;
            pos += 2;
            if pos + key_len + 8 > buf.len() {
                return Err(StorageError::CorruptedPage {
                    page_id,
                    reason: "truncated internal key or child pointer".into(),
                });
            }
            keys.push(buf[pos..pos + key_len].to_vec());
            pos += key_len;
            children.push(u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap()));
            pos += 8;
        }

        Ok(InternalNode { keys, children })
    }

    /// Find the child index responsible for `key`.
    fn child_index_for(&self, key: &[u8]) -> usize {
        // First separator key strictly greater than `key`.
        self.keys.partition_point(|sep| sep.as_slice() <= key)
    }
}

enum DecodedNode {
    Leaf(LeafNode),
    Internal(InternalNode),
}

fn read_node<R: PageReader>(reader: &R, page_id: PageId) -> Result<DecodedNode> {
    let buf = reader.read_page(page_id)?;
    let hdr = PageHeader::parse_and_verify(page_id, &buf)?;
    match hdr.page_type {
        PageType::Leaf => Ok(DecodedNode::Leaf(LeafNode::decode(
            page_id,
            &buf,
            hdr.entry_count,
        )?)),
        PageType::Internal => Ok(DecodedNode::Internal(InternalNode::decode(
            page_id,
            &buf,
            hdr.entry_count,
        )?)),
        other => Err(StorageError::CorruptedPage {
            page_id,
            reason: format!("expected Leaf or Internal page, found {other:?}"),
        }),
    }
}

fn write_overflow<W: PageWriter>(writer: &mut W, data: &[u8]) -> PageId {
    let page_size = writer.page_size();
    let payload_cap = page_size - PAGE_HEADER_SIZE;
    let chunks: Vec<&[u8]> = data.chunks(payload_cap).collect();

    // Allocate & link backwards so each page knows its `next_overflow_page`.
    let mut next_pid = INVALID_PAGE_ID;
    for chunk in chunks.into_iter().rev() {
        let pid = writer.alloc_page();
        let mut buf = vec![0u8; page_size];
        buf[PAGE_HEADER_SIZE..PAGE_HEADER_SIZE + chunk.len()].copy_from_slice(chunk);
        PageHeader::write_and_seal(
            &mut buf,
            PageType::Overflow,
            0,
            chunk.len() as u16,
            next_pid,
        );
        writer.stage_page(pid, buf);
        next_pid = pid;
    }
    next_pid
}

fn read_overflow<R: PageReader>(
    reader: &R,
    mut head_page: PageId,
    expected_len: usize,
) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(expected_len);
    let mut hops = 0usize;
    let max_hops = (expected_len / (reader.page_size() - PAGE_HEADER_SIZE)) + 4;

    while head_page != INVALID_PAGE_ID {
        if hops > max_hops {
            return Err(StorageError::CorruptedPage {
                page_id: head_page,
                reason: "overflow page chain cycle or length mismatch".into(),
            });
        }
        hops += 1;

        let buf = reader.read_page(head_page)?;
        let hdr = PageHeader::parse_and_verify(head_page, &buf)?;
        if hdr.page_type != PageType::Overflow {
            return Err(StorageError::CorruptedPage {
                page_id: head_page,
                reason: format!("expected Overflow page, found {:?}", hdr.page_type),
            });
        }
        let chunk_len = hdr.entry_count as usize;
        if PAGE_HEADER_SIZE + chunk_len > buf.len() {
            return Err(StorageError::CorruptedPage {
                page_id: head_page,
                reason: "overflow chunk exceeds page size".into(),
            });
        }
        out.extend_from_slice(&buf[PAGE_HEADER_SIZE..PAGE_HEADER_SIZE + chunk_len]);
        head_page = hdr.aux;
    }

    if out.len() != expected_len {
        return Err(StorageError::CorruptedPage {
            page_id: head_page,
            reason: format!(
                "overflow total length mismatch (expected {expected_len}, got {})",
                out.len()
            ),
        });
    }
    Ok(out)
}

fn store_value<W: PageWriter>(writer: &mut W, value: &[u8]) -> Result<StoredValue> {
    if value.len() > MAX_VALUE_SIZE {
        return Err(StorageError::ValueTooLarge {
            len: value.len(),
            max: MAX_VALUE_SIZE,
        });
    }
    if value.len() <= MAX_INLINE_VALUE {
        Ok(StoredValue::Inline(value.to_vec()))
    } else {
        let head_page = write_overflow(writer, value);
        Ok(StoredValue::Overflow {
            total_len: value.len() as u32,
            head_page,
        })
    }
}

/// Point lookup in a CoW B+Tree rooted at `root`.
pub fn btree_get<R: PageReader>(
    reader: &R,
    root: PageId,
    key: &[u8],
) -> Result<Option<Vec<u8>>> {
    if root == INVALID_PAGE_ID {
        return Ok(None);
    }

    let mut current = root;
    loop {
        match read_node(reader, current)? {
            DecodedNode::Leaf(leaf) => {
                return match leaf.entries.binary_search_by(|e| e.key.as_slice().cmp(key)) {
                    Ok(idx) => Ok(Some(leaf.entries[idx].value.resolve(reader)?)),
                    Err(_) => Ok(None),
                };
            }
            DecodedNode::Internal(internal) => {
                let idx = internal.child_index_for(key);
                current = internal.children[idx];
            }
        }
    }
}

enum PutOutcome {
    Single(PageId),
    Split {
        left: PageId,
        separator: Vec<u8>,
        right: PageId,
    },
}

/// Copy-on-Write insert or update. Returns the new root `PageId`.
pub fn btree_put<W: PageWriter>(
    writer: &mut W,
    root: PageId,
    key: &[u8],
    value: &[u8],
    tx_id: u64,
) -> Result<PageId> {
    if key.len() > MAX_KEY_SIZE {
        return Err(StorageError::KeyTooLarge {
            len: key.len(),
            max: MAX_KEY_SIZE,
        });
    }
    let stored_val = store_value(writer, value)?;
    let page_size = writer.page_size();

    if root == INVALID_PAGE_ID {
        let leaf = LeafNode {
            entries: vec![LeafEntry {
                key: key.to_vec(),
                value: stored_val,
            }],
        };
        let pid = writer.alloc_page();
        writer.stage_page(pid, leaf.encode(page_size, tx_id));
        return Ok(pid);
    }

    match put_recursive(writer, root, key, stored_val, tx_id)? {
        PutOutcome::Single(new_root) => Ok(new_root),
        PutOutcome::Split {
            left,
            separator,
            right,
        } => {
            let new_root_node = InternalNode {
                keys: vec![separator],
                children: vec![left, right],
            };
            let pid = writer.alloc_page();
            writer.stage_page(pid, new_root_node.encode(page_size, tx_id));
            Ok(pid)
        }
    }
}

fn put_recursive<W: PageWriter>(
    writer: &mut W,
    page_id: PageId,
    key: &[u8],
    value: StoredValue,
    tx_id: u64,
) -> Result<PutOutcome> {
    let page_size = writer.page_size();
    match read_node(writer, page_id)? {
        DecodedNode::Leaf(mut leaf) => {
            match leaf.entries.binary_search_by(|e| e.key.as_slice().cmp(key)) {
                Ok(idx) => leaf.entries[idx].value = value,
                Err(idx) => leaf.entries.insert(
                    idx,
                    LeafEntry {
                        key: key.to_vec(),
                        value,
                    },
                ),
            }

            if leaf.encoded_size() <= page_size {
                let pid = writer.alloc_or_reuse(page_id);
                writer.stage_page(pid, leaf.encode(page_size, tx_id));
                Ok(PutOutcome::Single(pid))
            } else {
                // Byte-balanced split: pick the split index closest to half the payload
                // while guaranteeing both sides fit within `page_size`.
                let split_idx = choose_leaf_split(&leaf.entries, page_size);
                let right_entries = leaf.entries.split_off(split_idx);
                let separator = right_entries[0].key.clone();

                let left_leaf = LeafNode {
                    entries: leaf.entries,
                };
                let right_leaf = LeafNode {
                    entries: right_entries,
                };
                debug_assert!(left_leaf.encoded_size() <= page_size);
                debug_assert!(right_leaf.encoded_size() <= page_size);

                let left_pid = writer.alloc_or_reuse(page_id);
                let right_pid = writer.alloc_page();
                writer.stage_page(left_pid, left_leaf.encode(page_size, tx_id));
                writer.stage_page(right_pid, right_leaf.encode(page_size, tx_id));
                Ok(PutOutcome::Split {
                    left: left_pid,
                    separator,
                    right: right_pid,
                })
            }
        }
        DecodedNode::Internal(mut internal) => {
            let child_idx = internal.child_index_for(key);
            let child_pid = internal.children[child_idx];

            match put_recursive(writer, child_pid, key, value, tx_id)? {
                PutOutcome::Single(new_child) => {
                    internal.children[child_idx] = new_child;
                }
                PutOutcome::Split {
                    left,
                    separator,
                    right,
                } => {
                    internal.children[child_idx] = left;
                    internal.keys.insert(child_idx, separator);
                    internal.children.insert(child_idx + 1, right);
                }
            }

            if internal.encoded_size() <= page_size {
                let pid = writer.alloc_or_reuse(page_id);
                writer.stage_page(pid, internal.encode(page_size, tx_id));
                Ok(PutOutcome::Single(pid))
            } else {
                let split_idx = choose_internal_split(&internal.keys, page_size);
                let mut right_keys = internal.keys.split_off(split_idx);
                let separator = right_keys.remove(0);
                let right_children = internal.children.split_off(split_idx + 1);

                let left_node = InternalNode {
                    keys: internal.keys,
                    children: internal.children,
                };
                let right_node = InternalNode {
                    keys: right_keys,
                    children: right_children,
                };
                debug_assert!(left_node.encoded_size() <= page_size);
                debug_assert!(right_node.encoded_size() <= page_size);

                let left_pid = writer.alloc_or_reuse(page_id);
                let right_pid = writer.alloc_page();
                writer.stage_page(left_pid, left_node.encode(page_size, tx_id));
                writer.stage_page(right_pid, right_node.encode(page_size, tx_id));
                Ok(PutOutcome::Split {
                    left: left_pid,
                    separator,
                    right: right_pid,
                })
            }
        }
    }
}

fn choose_leaf_split(entries: &[LeafEntry], page_size: usize) -> usize {
    let total_payload: usize = entries.iter().map(LeafEntry::encoded_size).sum();
    let target = total_payload / 2;
    let mut left_bytes = PAGE_HEADER_SIZE;
    let mut best_idx = entries.len() / 2;
    let mut best_diff = usize::MAX;

    for (i, entry) in entries.iter().enumerate() {
        left_bytes += entry.encoded_size();
        let split = i + 1;
        if split >= entries.len() {
            break;
        }
        let right_bytes = PAGE_HEADER_SIZE + total_payload - (left_bytes - PAGE_HEADER_SIZE);
        if left_bytes <= page_size && right_bytes <= page_size {
            let diff = left_bytes.abs_diff(PAGE_HEADER_SIZE + target);
            if diff < best_diff {
                best_diff = diff;
                best_idx = split;
            }
        }
    }
    best_idx.clamp(1, entries.len() - 1)
}

fn choose_internal_split(keys: &[Vec<u8>], page_size: usize) -> usize {
    let total_key_bytes: usize = keys.iter().map(|k| 10 + k.len()).sum();
    let target = total_key_bytes / 2;
    let mut left_bytes = PAGE_HEADER_SIZE + 8;
    let mut best_idx = keys.len() / 2;
    let mut best_diff = usize::MAX;

    for (i, key) in keys.iter().enumerate() {
        if i >= 1 && i < keys.len() - 1 {
            let promo_cost = 10 + key.len();
            let right_bytes = PAGE_HEADER_SIZE + 8 + total_key_bytes
                - (left_bytes - (PAGE_HEADER_SIZE + 8))
                - promo_cost;
            if left_bytes <= page_size && right_bytes <= page_size {
                let diff = (left_bytes - (PAGE_HEADER_SIZE + 8)).abs_diff(target);
                if diff < best_diff {
                    best_diff = diff;
                    best_idx = i;
                }
            }
        }
        left_bytes += 10 + key.len();
    }
    best_idx.clamp(1, keys.len() - 1)
}

/// Copy-on-Write delete. Returns `(new_root, existed)`.
///
/// Automatically merges underflowing adjacent leaf siblings when they fit comfortably in
/// a single page, and collapses single-child internal roots.
pub fn btree_delete<W: PageWriter>(
    writer: &mut W,
    root: PageId,
    key: &[u8],
    tx_id: u64,
) -> Result<(PageId, bool)> {
    if root == INVALID_PAGE_ID {
        return Ok((INVALID_PAGE_ID, false));
    }

    let (new_root, deleted) = delete_recursive(writer, root, key, tx_id)?;
    if !deleted {
        return Ok((root, false));
    }
    Ok((new_root, true))
}

fn delete_recursive<W: PageWriter>(
    writer: &mut W,
    page_id: PageId,
    key: &[u8],
    tx_id: u64,
) -> Result<(PageId, bool)> {
    let page_size = writer.page_size();
    match read_node(writer, page_id)? {
        DecodedNode::Leaf(mut leaf) => {
            match leaf.entries.binary_search_by(|e| e.key.as_slice().cmp(key)) {
                Ok(idx) => {
                    leaf.entries.remove(idx);
                    if leaf.entries.is_empty() {
                        Ok((INVALID_PAGE_ID, true))
                    } else {
                        let pid = writer.alloc_or_reuse(page_id);
                        writer.stage_page(pid, leaf.encode(page_size, tx_id));
                        Ok((pid, true))
                    }
                }
                Err(_) => Ok((page_id, false)),
            }
        }
        DecodedNode::Internal(mut internal) => {
            let child_idx = internal.child_index_for(key);
            let child_pid = internal.children[child_idx];

            let (new_child, deleted) = delete_recursive(writer, child_pid, key, tx_id)?;
            if !deleted {
                return Ok((page_id, false));
            }

            if new_child == INVALID_PAGE_ID {
                // Child subtree became completely empty: remove it and its adjacent separator.
                internal.children.remove(child_idx);
                if child_idx == 0 {
                    if !internal.keys.is_empty() {
                        internal.keys.remove(0);
                    }
                } else {
                    internal.keys.remove(child_idx - 1);
                }
            } else {
                internal.children[child_idx] = new_child;
                // Attempt opportunistic sibling leaf merge to keep space utilization healthy.
                try_merge_adjacent_leaves(writer, &mut internal, child_idx, tx_id)?;
            }

            if internal.children.is_empty() {
                Ok((INVALID_PAGE_ID, true))
            } else if internal.children.len() == 1 {
                // Collapse redundant single-child internal node.
                Ok((internal.children[0], true))
            } else {
                let pid = writer.alloc_or_reuse(page_id);
                writer.stage_page(pid, internal.encode(page_size, tx_id));
                Ok((pid, true))
            }
        }
    }
}

fn try_merge_adjacent_leaves<W: PageWriter>(
    writer: &mut W,
    parent: &mut InternalNode,
    idx: usize,
    tx_id: u64,
) -> Result<()> {
    if parent.children.len() < 2 {
        return Ok(());
    }
    let page_size = writer.page_size();
    let merge_threshold = (page_size * 3) / 4;

    let (left_idx, right_idx) = if idx + 1 < parent.children.len() {
        (idx, idx + 1)
    } else {
        (idx - 1, idx)
    };

    let left_node = read_node(writer, parent.children[left_idx])?;
    let right_node = read_node(writer, parent.children[right_idx])?;

    if let (DecodedNode::Leaf(mut left), DecodedNode::Leaf(right)) = (left_node, right_node) {
        let combined_size = left.encoded_size() + right.encoded_size() - PAGE_HEADER_SIZE;
        if combined_size <= merge_threshold {
            left.entries.extend(right.entries);
            let merged_pid = writer.alloc_page();
            writer.stage_page(merged_pid, left.encode(page_size, tx_id));
            parent.children[left_idx] = merged_pid;
            parent.children.remove(right_idx);
            parent.keys.remove(left_idx);
        }
    }
    Ok(())
}

/// Ordered range scan over `[start_inclusive, end_exclusive)`.
pub fn btree_scan<R: PageReader>(
    reader: &R,
    root: PageId,
    start_inclusive: Option<&[u8]>,
    end_exclusive: Option<&[u8]>,
) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
    if root == INVALID_PAGE_ID {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    scan_recursive(reader, root, start_inclusive, end_exclusive, &mut out)?;
    Ok(out)
}

fn scan_recursive<R: PageReader>(
    reader: &R,
    page_id: PageId,
    start: Option<&[u8]>,
    end: Option<&[u8]>,
    out: &mut Vec<(Vec<u8>, Vec<u8>)>,
) -> Result<()> {
    match read_node(reader, page_id)? {
        DecodedNode::Leaf(leaf) => {
            let start_idx = match start {
                Some(s) => leaf.entries.partition_point(|e| e.key.as_slice() < s),
                None => 0,
            };
            for entry in &leaf.entries[start_idx..] {
                if let Some(e) = end {
                    if entry.key.as_slice() >= e {
                        break;
                    }
                }
                out.push((entry.key.clone(), entry.value.resolve(reader)?));
            }
            Ok(())
        }
        DecodedNode::Internal(internal) => {
            let first_child = match start {
                Some(s) => internal.child_index_for(s),
                None => 0,
            };
            for i in first_child..internal.children.len() {
                // If the lower bound of child `i` is already >= `end`, we can stop early.
                if i > 0 {
                    if let Some(e) = end {
                        if internal.keys[i - 1].as_slice() >= e {
                            break;
                        }
                    }
                }
                scan_recursive(reader, internal.children[i], start, end, out)?;
            }
            Ok(())
        }
    }
}

/// Collect every `PageId` reachable from a B+Tree root (including `Overflow` pages).
/// Already-visited `PageId`s are skipped in O(1), making multi-branch GC fast even with
/// heavy structural sharing.
pub fn btree_collect_pages<R: PageReader>(
    reader: &R,
    root: PageId,
    visited: &mut HashSet<PageId>,
) -> Result<()> {
    if root == INVALID_PAGE_ID || !visited.insert(root) {
        return Ok(());
    }
    match read_node(reader, root)? {
        DecodedNode::Leaf(leaf) => {
            for entry in leaf.entries {
                if let StoredValue::Overflow { mut head_page, .. } = entry.value {
                    while head_page != INVALID_PAGE_ID && visited.insert(head_page) {
                        let buf = reader.read_page(head_page)?;
                        let hdr = PageHeader::parse_and_verify(head_page, &buf)?;
                        head_page = hdr.aux;
                    }
                }
            }
            Ok(())
        }
        DecodedNode::Internal(internal) => {
            for child in internal.children {
                btree_collect_pages(reader, child, visited)?;
            }
            Ok(())
        }
    }
}

/// Difference between two CoW B+Tree snapshots (`tree_a` -> `tree_b`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiffEntry {
    Added {
        key: Vec<u8>,
        value: Vec<u8>,
    },
    Removed {
        key: Vec<u8>,
        old_value: Vec<u8>,
    },
    Modified {
        key: Vec<u8>,
        old_value: Vec<u8>,
        new_value: Vec<u8>,
    },
}

impl DiffEntry {
    pub fn key(&self) -> &[u8] {
        match self {
            DiffEntry::Added { key, .. }
            | DiffEntry::Removed { key, .. }
            | DiffEntry::Modified { key, .. } => key,
        }
    }
}

/// Telemetry returned by `btree_diff` showing structural-sharing pruning efficiency.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct DiffStats {
    pub skipped_subtrees: usize,
    pub pages_visited: usize,
}

enum CursorFrame {
    /// An unopened subtree whose `PageId` has not yet been read from disk.
    /// `upper_bound` is the exclusive upper bound key inherited from parent separators
    /// (`None` means `+infinity`).
    Subtree {
        page_id: PageId,
        upper_bound: Option<Vec<u8>>,
    },
    /// An opened leaf page currently positioned at `index`.
    Leaf { entries: Vec<LeafEntry>, index: usize },
}

struct DiffCursor {
    stack: Vec<CursorFrame>,
}

impl DiffCursor {
    fn new(root: PageId) -> Self {
        let mut stack = Vec::new();
        if root != INVALID_PAGE_ID {
            stack.push(CursorFrame::Subtree {
                page_id: root,
                upper_bound: None,
            });
        }
        Self { stack }
    }

    fn is_empty(&self) -> bool {
        self.stack.is_empty()
    }

    fn top_unopened_pid(&self) -> Option<PageId> {
        match self.stack.last() {
            Some(CursorFrame::Subtree { page_id, .. }) => Some(*page_id),
            _ => None,
        }
    }

    fn pop_top(&mut self) {
        self.stack.pop();
    }

    /// Expand the top `Subtree` frame by one level (Internal -> push children in reverse;
    /// Leaf -> replace with `CursorFrame::Leaf`).
    fn expand_one<R: PageReader>(&mut self, reader: &R, stats: &mut DiffStats) -> Result<()> {
        let Some(CursorFrame::Subtree {
            page_id,
            upper_bound,
        }) = self.stack.pop()
        else {
            return Ok(());
        };
        stats.pages_visited += 1;
        match read_node(reader, page_id)? {
            DecodedNode::Leaf(leaf) => {
                if !leaf.entries.is_empty() {
                    self.stack.push(CursorFrame::Leaf {
                        entries: leaf.entries,
                        index: 0,
                    });
                }
            }
            DecodedNode::Internal(internal) => {
                // Push children in reverse order so child 0 sits at the top of the stack.
                let n = internal.children.len();
                for i in (0..n).rev() {
                    let child_upper = if i + 1 < n {
                        Some(internal.keys[i].clone())
                    } else {
                        upper_bound.clone()
                    };
                    self.stack.push(CursorFrame::Subtree {
                        page_id: internal.children[i],
                        upper_bound: child_upper,
                    });
                }
            }
        }
        Ok(())
    }

    /// Ensure the top of the stack is a `Leaf` entry (unless empty).
    fn advance_to_leaf<R: PageReader>(&mut self, reader: &R, stats: &mut DiffStats) -> Result<()> {
        while matches!(self.stack.last(), Some(CursorFrame::Subtree { .. })) {
            self.expand_one(reader, stats)?;
        }
        Ok(())
    }

    fn peek_leaf_entry(&self) -> Option<&LeafEntry> {
        match self.stack.last() {
            Some(CursorFrame::Leaf { entries, index }) => entries.get(*index),
            _ => None,
        }
    }

    fn take_leaf_entry(&mut self) -> Option<LeafEntry> {
        let top = self.stack.last_mut()?;
        if let CursorFrame::Leaf { entries, index } = top {
            let entry = entries[*index].clone();
            *index += 1;
            if *index >= entries.len() {
                self.stack.pop();
            }
            Some(entry)
        } else {
            None
        }
    }

    fn top_upper_bound(&self) -> Option<&[u8]> {
        match self.stack.last() {
            Some(CursorFrame::Subtree { upper_bound, .. }) => upper_bound.as_deref(),
            _ => None,
        }
    }
}

fn cmp_upper(a: Option<&[u8]>, b: Option<&[u8]>) -> Ordering {
    match (a, b) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Greater, // +inf > finite
        (Some(_), None) => Ordering::Less,
        (Some(x), Some(y)) => x.cmp(y),
    }
}

/// Structural-sharing O(Δ) diff between `root_a` (base) and `root_b` (target).
///
/// Whenever both cursors align on the exact same `PageId`, the entire shared subtree is
/// skipped in O(1) without touching disk.
pub fn btree_diff<R: PageReader>(
    reader: &R,
    root_a: PageId,
    root_b: PageId,
) -> Result<(Vec<DiffEntry>, DiffStats)> {
    let mut stats = DiffStats::default();
    let mut diffs = Vec::new();

    if root_a == root_b {
        if root_a != INVALID_PAGE_ID {
            stats.skipped_subtrees += 1;
        }
        return Ok((diffs, stats));
    }

    let mut cur_a = DiffCursor::new(root_a);
    let mut cur_b = DiffCursor::new(root_b);

    loop {
        // O(1) structural-sharing prune: if both cursors sit at the start of the exact
        // same immutable page, every key inside that subtree is identical.
        if let (Some(pid_a), Some(pid_b)) = (cur_a.top_unopened_pid(), cur_b.top_unopened_pid()) {
            if pid_a == pid_b {
                cur_a.pop_top();
                cur_b.pop_top();
                stats.skipped_subtrees += 1;
                continue;
            }
            // Both sit at distinct unopened subtrees: expand the wider upper-bound side
            // (or both if their upper bounds match) so shared children inside can align!
            match cmp_upper(cur_a.top_upper_bound(), cur_b.top_upper_bound()) {
                Ordering::Greater => cur_a.expand_one(reader, &mut stats)?,
                Ordering::Less => cur_b.expand_one(reader, &mut stats)?,
                Ordering::Equal => {
                    cur_a.expand_one(reader, &mut stats)?;
                    cur_b.expand_one(reader, &mut stats)?;
                }
            }
            continue;
        }

        if cur_a.is_empty() && cur_b.is_empty() {
            break;
        }

        if cur_a.is_empty() {
            cur_b.advance_to_leaf(reader, &mut stats)?;
            if let Some(eb) = cur_b.take_leaf_entry() {
                diffs.push(DiffEntry::Added {
                    key: eb.key,
                    value: eb.value.resolve(reader)?,
                });
            }
            continue;
        }

        if cur_b.is_empty() {
            cur_a.advance_to_leaf(reader, &mut stats)?;
            if let Some(ea) = cur_a.take_leaf_entry() {
                diffs.push(DiffEntry::Removed {
                    key: ea.key,
                    old_value: ea.value.resolve(reader)?,
                });
            }
            continue;
        }

        // At least one side is already at a Leaf; bring the other side down to Leaf as well.
        if cur_a.top_unopened_pid().is_some() {
            cur_a.expand_one(reader, &mut stats)?;
            continue;
        }
        if cur_b.top_unopened_pid().is_some() {
            cur_b.expand_one(reader, &mut stats)?;
            continue;
        }

        let key_cmp = {
            let ea = cur_a.peek_leaf_entry().unwrap();
            let eb = cur_b.peek_leaf_entry().unwrap();
            ea.key.cmp(&eb.key)
        };

        match key_cmp {
            Ordering::Less => {
                let ea = cur_a.take_leaf_entry().unwrap();
                diffs.push(DiffEntry::Removed {
                    key: ea.key,
                    old_value: ea.value.resolve(reader)?,
                });
            }
            Ordering::Greater => {
                let eb = cur_b.take_leaf_entry().unwrap();
                diffs.push(DiffEntry::Added {
                    key: eb.key,
                    value: eb.value.resolve(reader)?,
                });
            }
            Ordering::Equal => {
                let ea = cur_a.take_leaf_entry().unwrap();
                let eb = cur_b.take_leaf_entry().unwrap();
                if ea.value != eb.value {
                    let va = ea.value.resolve(reader)?;
                    let vb = eb.value.resolve(reader)?;
                    if va != vb {
                        diffs.push(DiffEntry::Modified {
                            key: ea.key,
                            old_value: va,
                            new_value: vb,
                        });
                    }
                }
            }
        }
    }

    Ok((diffs, stats))
}
