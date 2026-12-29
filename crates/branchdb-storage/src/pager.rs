//! Single-file fixed-size page manager with Dual Meta Page atomic commits and bounded cache.
//!
//! # Crash-Safety Invariant
//! Committed data pages are **immutable** until reclaimed by GC after no branch/commit
//! references them. Every write transaction stages its newly allocated pages in memory
//! (`WriteBuffer`) and commits in two durability phases:
//! 1. Write all staged dirty data pages -> `file.sync_data()`
//! 2. Write the new `MetaPage` to the alternate meta slot (0 or 1) -> `file.sync_data()`
//!
//! If power fails during phase 1, the old Meta Page is untouched and still points to a
//! 100% consistent tree. If power fails during phase 2 (torn meta write), CRC32C rejects
//! the half-written meta slot and recovery falls back to the other valid meta slot.

use std::collections::{HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};

use crate::error::{Result, StorageError};
use crate::page::{
    DEFAULT_PAGE_SIZE, META_PAGE_0, META_PAGE_1, MetaPage, PageHeader, PageId,
};

const DEFAULT_CACHE_CAPACITY: usize = 4096; // 4096 * 4KB = 16 MiB

/// Read-only view over pages, implemented by both `Pager` (committed state) and
/// `TxPageStore` (uncommitted dirty pages overlaid on top of committed state).
pub trait PageReader {
    fn page_size(&self) -> usize;
    fn read_page(&self, page_id: PageId) -> Result<Arc<Vec<u8>>>;
}

/// Write-capable view used inside a single write transaction.
pub trait PageWriter: PageReader {
    /// Allocate a brand-new `PageId` (reusing a freed page if available).
    fn alloc_page(&mut self) -> PageId;
    /// Return `page_id` itself if it was already allocated in this uncommitted transaction
    /// (safe to update in-place without breaking CoW isolation), otherwise allocate a fresh page.
    fn alloc_or_reuse(&mut self, existing: PageId) -> PageId;
    /// Stage a full-page buffer (`buf.len() == self.page_size()`).
    fn stage_page(&mut self, page_id: PageId, buf: Vec<u8>);
}

struct PageCache {
    capacity: usize,
    entries: HashMap<PageId, Arc<Vec<u8>>>,
    order: VecDeque<PageId>,
}

impl PageCache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: HashMap::with_capacity(capacity.min(1024)),
            order: VecDeque::with_capacity(capacity.min(1024)),
        }
    }

    fn get(&self, page_id: PageId) -> Option<Arc<Vec<u8>>> {
        self.entries.get(&page_id).cloned()
    }

    fn insert(&mut self, page_id: PageId, data: Arc<Vec<u8>>) {
        if self.capacity == 0 {
            return;
        }
        if let std::collections::hash_map::Entry::Occupied(mut e) = self.entries.entry(page_id) {
            e.insert(data);
            return;
        }
        while self.entries.len() >= self.capacity {
            if let Some(evicted) = self.order.pop_front() {
                self.entries.remove(&evicted);
            } else {
                break;
            }
        }
        self.entries.insert(page_id, data);
        self.order.push_back(page_id);
    }

    fn invalidate(&mut self, page_id: PageId) {
        self.entries.remove(&page_id);
    }
}

/// Manages physical page I/O on a single `.bdb` file.
pub struct Pager {
    file: Mutex<File>,
    page_size: usize,
    meta: MetaPage,
    cache: Mutex<PageCache>,
    /// Whether `sync_data()` is called on commit (enabled by default for full durability).
    sync_on_commit: bool,
}

impl Pager {
    /// Open an existing database file or create a new one if it does not exist / is empty.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<(Self, bool)> {
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?;

        let file_len = file.metadata()?.len();
        if file_len == 0 {
            let page_size = DEFAULT_PAGE_SIZE;
            let meta0 = MetaPage::new_initial(page_size);
            let mut meta1 = meta0;
            meta1.tx_id = 1;

            // Write both initial meta pages so both slots are valid from the start.
            file.seek(SeekFrom::Start(0))?;
            file.write_all(&meta0.encode(page_size))?;
            file.write_all(&meta1.encode(page_size))?;
            file.sync_all()?;

            let pager = Self {
                file: Mutex::new(file),
                page_size,
                meta: meta1,
                cache: Mutex::new(PageCache::new(DEFAULT_CACHE_CAPACITY)),
                sync_on_commit: true,
            };
            return Ok((pager, true));
        }

        // Existing file: read both Meta Page 0 and Meta Page 1, pick highest valid tx_id.
        if file_len < (DEFAULT_PAGE_SIZE as u64) * 2 {
            return Err(StorageError::CorruptedMeta(
                "file is smaller than two meta pages".into(),
            ));
        }

        let mut buf0 = vec![0u8; DEFAULT_PAGE_SIZE];
        let mut buf1 = vec![0u8; DEFAULT_PAGE_SIZE];
        file.seek(SeekFrom::Start(0))?;
        file.read_exact(&mut buf0)?;
        file.read_exact(&mut buf1)?;

        let m0 = MetaPage::decode(&buf0);
        let m1 = MetaPage::decode(&buf1);

        let active_meta = match (m0, m1) {
            (Ok(a), Ok(b)) => {
                if a.tx_id >= b.tx_id {
                    a
                } else {
                    b
                }
            }
            (Ok(a), Err(_)) => a,
            (Err(_), Ok(b)) => b,
            (Err(e0), Err(e1)) => {
                return Err(StorageError::CorruptedMeta(format!(
                    "both meta pages invalid (slot0: {e0}; slot1: {e1})"
                )));
            }
        };

        let page_size = active_meta.page_size as usize;
        let pager = Self {
            file: Mutex::new(file),
            page_size,
            meta: active_meta,
            cache: Mutex::new(PageCache::new(DEFAULT_CACHE_CAPACITY)),
            sync_on_commit: true,
        };
        Ok((pager, false))
    }

    pub fn set_sync_on_commit(&mut self, sync: bool) {
        self.sync_on_commit = sync;
    }

    pub fn sync_on_commit(&self) -> bool {
        self.sync_on_commit
    }

    /// Force an `fsync` on the main `.bdb` database file (used by WAL checkpointing).
    pub fn sync_file(&self) -> Result<()> {
        let file = self.file.lock().unwrap();
        file.sync_data()?;
        Ok(())
    }

    #[inline]
    pub fn meta(&self) -> MetaPage {
        self.meta
    }

    #[inline]
    pub fn page_size(&self) -> usize {
        self.page_size
    }

    /// Atomically flush all staged dirty pages and flip the ping-pong Meta Page.
    pub fn commit_write_buffer(
        &mut self,
        dirty_pages: HashMap<PageId, Vec<u8>>,
        new_meta: MetaPage,
    ) -> Result<()> {
        self.commit_write_buffer_with_sync(dirty_pages, new_meta, self.sync_on_commit)
    }

    /// Flush dirty pages and flip the Meta Page with explicit `sync` control (used by WAL mode
    /// where durability is guaranteed by the synced WAL frame until checkpoint).
    pub fn commit_write_buffer_with_sync(
        &mut self,
        dirty_pages: HashMap<PageId, Vec<u8>>,
        new_meta: MetaPage,
        sync: bool,
    ) -> Result<()> {
        debug_assert!(new_meta.tx_id > self.meta.tx_id);

        // Sort page IDs so disk writes are sequential where possible.
        let mut ordered: Vec<(PageId, Vec<u8>)> = dirty_pages.into_iter().collect();
        ordered.sort_unstable_by_key(|(pid, _)| *pid);

        {
            let mut file = self.file.lock().unwrap();
            let mut cache = self.cache.lock().unwrap();

            // Phase 1: Write all new data pages.
            for (pid, buf) in ordered {
                debug_assert_eq!(buf.len(), self.page_size);
                debug_assert!(pid >= 2, "cannot overwrite meta pages via data write");
                let offset = pid * (self.page_size as u64);
                file.seek(SeekFrom::Start(offset))?;
                file.write_all(&buf)?;
                cache.insert(pid, Arc::new(buf));
            }
            if sync {
                file.sync_data()?;
            }

            // Phase 2: Write the new MetaPage to its ping-pong slot.
            let meta_slot = new_meta.slot_page_id();
            debug_assert!(meta_slot == META_PAGE_0 || meta_slot == META_PAGE_1);
            let meta_offset = meta_slot * (self.page_size as u64);
            let meta_bytes = new_meta.encode(self.page_size);
            file.seek(SeekFrom::Start(meta_offset))?;
            file.write_all(&meta_bytes)?;
            if sync {
                file.sync_data()?;
            }
        }

        self.meta = new_meta;
        Ok(())
    }

    /// Evict specific pages from cache (e.g. if pages are reclaimed and later reused).
    pub fn invalidate_cached_pages(&self, pages: &[PageId]) {
        let mut cache = self.cache.lock().unwrap();
        for &pid in pages {
            cache.invalidate(pid);
        }
    }

    /// Current file size in bytes.
    pub fn file_size_bytes(&self) -> Result<u64> {
        let file = self.file.lock().unwrap();
        Ok(file.metadata()?.len())
    }
}

impl PageReader for Pager {
    fn page_size(&self) -> usize {
        self.page_size
    }

    fn read_page(&self, page_id: PageId) -> Result<Arc<Vec<u8>>> {
        if let Some(hit) = self.cache.lock().unwrap().get(page_id) {
            return Ok(hit);
        }

        let mut buf = vec![0u8; self.page_size];
        {
            let mut file = self.file.lock().unwrap();
            let offset = page_id * (self.page_size as u64);
            file.seek(SeekFrom::Start(offset))?;
            file.read_exact(&mut buf)?;
        }

        // Verify checksum on every data page read from disk!
        if page_id >= 2 {
            PageHeader::parse_and_verify(page_id, &buf)?;
        }

        let arc = Arc::new(buf);
        self.cache.lock().unwrap().insert(page_id, Arc::clone(&arc));
        Ok(arc)
    }
}

/// Overlay store used during a single write transaction.
///
/// Reads check `dirty_pages` first, then fall back to the underlying `Pager`.
/// If dropped without committing, no disk mutations occur.
pub struct TxPageStore<'a> {
    pager: &'a Pager,
    dirty_pages: HashMap<PageId, Vec<u8>>,
    free_pool: Vec<PageId>,
    next_page_id: PageId,
}

impl<'a> TxPageStore<'a> {
    pub fn new(pager: &'a Pager, free_pool: Vec<PageId>) -> Self {
        let next_page_id = pager.meta().next_page_id;
        Self {
            pager,
            dirty_pages: HashMap::new(),
            free_pool,
            next_page_id,
        }
    }

    pub fn next_page_id(&self) -> PageId {
        self.next_page_id
    }

    pub fn remaining_free_pool(&self) -> &[PageId] {
        &self.free_pool
    }

    /// Pop up to `count` page IDs from the free pool (without touching `next_page_id`).
    pub fn pop_free_pages(&mut self, count: usize) -> Vec<PageId> {
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            if let Some(pid) = self.free_pool.pop() {
                out.push(pid);
            } else {
                break;
            }
        }
        out
    }

    pub fn dirty_page_count(&self) -> usize {
        self.dirty_pages.len()
    }

    pub fn into_parts(self) -> (HashMap<PageId, Vec<u8>>, PageId, Vec<PageId>) {
        (self.dirty_pages, self.next_page_id, self.free_pool)
    }
}

impl<'a> PageReader for TxPageStore<'a> {
    fn page_size(&self) -> usize {
        self.pager.page_size()
    }

    fn read_page(&self, page_id: PageId) -> Result<Arc<Vec<u8>>> {
        if let Some(buf) = self.dirty_pages.get(&page_id) {
            return Ok(Arc::new(buf.clone()));
        }
        self.pager.read_page(page_id)
    }
}

impl<'a> PageWriter for TxPageStore<'a> {
    fn alloc_page(&mut self) -> PageId {
        if let Some(reused) = self.free_pool.pop() {
            reused
        } else {
            let pid = self.next_page_id;
            self.next_page_id += 1;
            pid
        }
    }

    fn alloc_or_reuse(&mut self, existing: PageId) -> PageId {
        if self.dirty_pages.contains_key(&existing) {
            existing
        } else {
            self.alloc_page()
        }
    }

    fn stage_page(&mut self, page_id: PageId, buf: Vec<u8>) {
        debug_assert_eq!(buf.len(), self.pager.page_size());
        self.dirty_pages.insert(page_id, buf);
    }
}
