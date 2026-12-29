//! On-disk page definitions and binary serialization.
//!
//! File layout:
//! ```text
//! +------------------+------------------+------------------+-----+------------------+
//! | Meta Page 0 (4K) | Meta Page 1 (4K) | Data Page 2 (4K) | ... | Data Page N (4K) |
//! +------------------+------------------+------------------+-----+------------------+
//! ```
//!
//! Meta Pages 0 and 1 alternate on every commit (ping-pong shadow paging) so a crash
//! mid-write can never corrupt the previously committed consistent database root.

use crate::checksum::{crc32c, crc32c_slices};
use crate::error::{Result, StorageError};

pub type PageId = u64;

pub const MAGIC: [u8; 8] = *b"BRCHDB01";
pub const FORMAT_VERSION: u32 = 1;
pub const DEFAULT_PAGE_SIZE: usize = 4096;

pub const META_PAGE_0: PageId = 0;
pub const META_PAGE_1: PageId = 1;
pub const FIRST_DATA_PAGE: PageId = 2;
pub const INVALID_PAGE_ID: PageId = u64::MAX;

/// Fixed header size at the beginning of every data page (Leaf, Internal, Overflow).
pub const PAGE_HEADER_SIZE: usize = 16;

/// Type tag stored in byte 0 of every data page header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PageType {
    Meta = 1,
    Leaf = 2,
    Internal = 3,
    Overflow = 4,
}

impl PageType {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(PageType::Meta),
            2 => Some(PageType::Leaf),
            3 => Some(PageType::Internal),
            4 => Some(PageType::Overflow),
            _ => None,
        }
    }
}

/// 16-byte common header for Leaf, Internal, and Overflow pages.
///
/// Layout:
/// - `[0]`      `page_type: u8`
/// - `[1]`      `flags: u8`
/// - `[2..4]`   `entry_count: u16` (LE)
/// - `[4..8]`   `checksum: u32` (LE, CRC32C of `[0..4]` + `[8..page_size]`)
/// - `[8..16]`  `aux: u64` (LE; e.g. `next_overflow_page` or `tx_id`)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageHeader {
    pub page_type: PageType,
    pub flags: u8,
    pub entry_count: u16,
    pub checksum: u32,
    pub aux: u64,
}

impl PageHeader {
    pub fn write_and_seal(
        buf: &mut [u8],
        page_type: PageType,
        flags: u8,
        entry_count: u16,
        aux: u64,
    ) {
        debug_assert!(buf.len() >= PAGE_HEADER_SIZE);
        buf[0] = page_type as u8;
        buf[1] = flags;
        buf[2..4].copy_from_slice(&entry_count.to_le_bytes());
        buf[8..16].copy_from_slice(&aux.to_le_bytes());
        let cksum = crc32c_slices(&[&buf[0..4], &buf[8..]]);
        buf[4..8].copy_from_slice(&cksum.to_le_bytes());
    }

    pub fn parse_and_verify(page_id: PageId, buf: &[u8]) -> Result<Self> {
        if buf.len() < PAGE_HEADER_SIZE {
            return Err(StorageError::CorruptedPage {
                page_id,
                reason: "buffer shorter than page header".into(),
            });
        }
        let page_type = PageType::from_u8(buf[0]).ok_or_else(|| StorageError::CorruptedPage {
            page_id,
            reason: format!("unknown page type tag {}", buf[0]),
        })?;
        let flags = buf[1];
        let entry_count = u16::from_le_bytes([buf[2], buf[3]]);
        let stored_cksum = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
        let aux = u64::from_le_bytes(buf[8..16].try_into().unwrap());

        let computed = crc32c_slices(&[&buf[0..4], &buf[8..]]);
        if stored_cksum != computed {
            return Err(StorageError::CorruptedPage {
                page_id,
                reason: format!(
                    "CRC32C mismatch (stored={stored_cksum:#010x}, computed={computed:#010x})"
                ),
            });
        }

        Ok(PageHeader {
            page_type,
            flags,
            entry_count,
            checksum: stored_cksum,
            aux,
        })
    }
}

/// Superblock persisted in Page 0 and Page 1 (alternating on each atomic commit).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetaPage {
    pub format_version: u32,
    pub page_size: u32,
    pub tx_id: u64,
    /// Root PageId of the system catalog CoW B+Tree (`b/<branch>`, `c/<commit>`).
    pub catalog_root: PageId,
    /// Root PageId of the FreeList CoW B+Tree (stores reclaimed PageIds).
    pub freelist_root: PageId,
    /// Next never-allocated PageId (high-water mark of the file).
    pub next_page_id: PageId,
    /// Monotonically increasing CommitId generator.
    pub next_commit_id: u64,
}

impl MetaPage {
    const SERIALIZED_LEN: usize = 60;

    pub fn new_initial(page_size: usize) -> Self {
        Self {
            format_version: FORMAT_VERSION,
            page_size: page_size as u32,
            tx_id: 0,
            catalog_root: INVALID_PAGE_ID,
            freelist_root: INVALID_PAGE_ID,
            next_page_id: FIRST_DATA_PAGE,
            next_commit_id: 1,
        }
    }

    /// Which meta page slot (0 or 1) this `tx_id` writes to.
    #[inline]
    pub fn slot_page_id(&self) -> PageId {
        if self.tx_id % 2 == 0 {
            META_PAGE_0
        } else {
            META_PAGE_1
        }
    }

    pub fn encode(&self, page_size: usize) -> Vec<u8> {
        let mut buf = vec![0u8; page_size];
        buf[0..8].copy_from_slice(&MAGIC);
        buf[8..12].copy_from_slice(&self.format_version.to_le_bytes());
        buf[12..16].copy_from_slice(&self.page_size.to_le_bytes());
        buf[16..24].copy_from_slice(&self.tx_id.to_le_bytes());
        buf[24..32].copy_from_slice(&self.catalog_root.to_le_bytes());
        buf[32..40].copy_from_slice(&self.freelist_root.to_le_bytes());
        buf[40..48].copy_from_slice(&self.next_page_id.to_le_bytes());
        buf[48..56].copy_from_slice(&self.next_commit_id.to_le_bytes());
        let cksum = crc32c(&buf[0..56]);
        buf[56..60].copy_from_slice(&cksum.to_le_bytes());
        buf
    }

    pub fn decode(buf: &[u8]) -> Result<Self> {
        if buf.len() < Self::SERIALIZED_LEN {
            return Err(StorageError::CorruptedMeta(
                "meta page shorter than 60 bytes".into(),
            ));
        }
        if buf[0..8] != MAGIC {
            return Err(StorageError::InvalidMagic);
        }
        let format_version = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        if format_version != FORMAT_VERSION {
            return Err(StorageError::UnsupportedVersion(format_version));
        }
        let page_size = u32::from_le_bytes(buf[12..16].try_into().unwrap());
        if page_size < 1024 || !page_size.is_power_of_two() {
            return Err(StorageError::InvalidPageSize(page_size));
        }
        let stored_cksum = u32::from_le_bytes(buf[56..60].try_into().unwrap());
        let computed = crc32c(&buf[0..56]);
        if stored_cksum != computed {
            return Err(StorageError::CorruptedMeta(format!(
                "CRC32C mismatch (stored={stored_cksum:#010x}, computed={computed:#010x})"
            )));
        }

        Ok(MetaPage {
            format_version,
            page_size,
            tx_id: u64::from_le_bytes(buf[16..24].try_into().unwrap()),
            catalog_root: u64::from_le_bytes(buf[24..32].try_into().unwrap()),
            freelist_root: u64::from_le_bytes(buf[32..40].try_into().unwrap()),
            next_page_id: u64::from_le_bytes(buf[40..48].try_into().unwrap()),
            next_commit_id: u64::from_le_bytes(buf[48..56].try_into().unwrap()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meta_page_roundtrip_and_corruption_detection() {
        let mut meta = MetaPage::new_initial(DEFAULT_PAGE_SIZE);
        meta.tx_id = 42;
        meta.catalog_root = 7;
        meta.next_page_id = 128;

        let mut encoded = meta.encode(DEFAULT_PAGE_SIZE);
        let decoded = MetaPage::decode(&encoded).unwrap();
        assert_eq!(meta, decoded);

        encoded[20] ^= 0x80;
        assert!(matches!(
            MetaPage::decode(&encoded),
            Err(StorageError::CorruptedMeta(_))
        ));
    }

    #[test]
    fn data_page_header_seal_and_verify() {
        let mut page = vec![0u8; DEFAULT_PAGE_SIZE];
        page[PAGE_HEADER_SIZE..PAGE_HEADER_SIZE + 5].copy_from_slice(b"hello");
        PageHeader::write_and_seal(&mut page, PageType::Leaf, 0, 1, 99);

        let hdr = PageHeader::parse_and_verify(2, &page).unwrap();
        assert_eq!(hdr.page_type, PageType::Leaf);
        assert_eq!(hdr.entry_count, 1);
        assert_eq!(hdr.aux, 99);

        page[PAGE_HEADER_SIZE + 2] ^= 0xFF;
        assert!(matches!(
            PageHeader::parse_and_verify(2, &page),
            Err(StorageError::CorruptedPage { page_id: 2, .. })
        ));
    }
}
