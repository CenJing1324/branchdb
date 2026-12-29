//! Append-only CRC32C Write-Ahead Log (`<db>.bdb-wal`) for high-throughput durable commits.
//!
//! # Frame Layout
//! ```text
//! +------------+-----------------+------------+-----------------+------------+
//! | "BWAL" (4) | payload_len (4) | tx_id (8)  | payload (N)     | crc32c (4) |
//! +------------+-----------------+------------+-----------------+------------+
//! ```
//!
//! On recovery (`read_valid_frames`), scanning stops cleanly at the first truncated or
//! checksum-mismatched frame at EOF, preserving every previously synced commit.

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::checksum::crc32c;
use crate::error::{Result, StorageError};

const WAL_MAGIC: [u8; 4] = *b"BWAL";
const FRAME_HEADER_LEN: usize = 16; // magic(4) + payload_len(4) + tx_id(8)
const FRAME_TRAILER_LEN: usize = 4; // crc32c(4)

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WalOp {
    Put(Vec<u8>, Vec<u8>),
    Delete(Vec<u8>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalFrame {
    pub tx_id: u64,
    pub branch: String,
    pub message: String,
    pub ops: Vec<WalOp>,
}

impl WalFrame {
    pub fn encode_payload(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&(self.branch.len() as u32).to_le_bytes());
        buf.extend_from_slice(self.branch.as_bytes());
        buf.extend_from_slice(&(self.message.len() as u32).to_le_bytes());
        buf.extend_from_slice(self.message.as_bytes());
        buf.extend_from_slice(&(self.ops.len() as u32).to_le_bytes());
        for op in &self.ops {
            match op {
                WalOp::Put(k, v) => {
                    buf.push(1);
                    buf.extend_from_slice(&(k.len() as u32).to_le_bytes());
                    buf.extend_from_slice(k);
                    buf.extend_from_slice(&(v.len() as u32).to_le_bytes());
                    buf.extend_from_slice(v);
                }
                WalOp::Delete(k) => {
                    buf.push(2);
                    buf.extend_from_slice(&(k.len() as u32).to_le_bytes());
                    buf.extend_from_slice(k);
                }
            }
        }
        buf
    }

    pub fn decode_payload(tx_id: u64, buf: &[u8]) -> Result<Self> {
        let mut pos = 0;
        let need = |p: usize, n: usize| -> Result<()> {
            if p + n > buf.len() {
                Err(StorageError::InvalidData("truncated WAL payload".into()))
            } else {
                Ok(())
            }
        };

        need(pos, 4)?;
        let blen = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        need(pos, blen)?;
        let branch = String::from_utf8(buf[pos..pos + blen].to_vec())
            .map_err(|_| StorageError::InvalidData("invalid UTF-8 WAL branch".into()))?;
        pos += blen;

        need(pos, 4)?;
        let mlen = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        need(pos, mlen)?;
        let message = String::from_utf8(buf[pos..pos + mlen].to_vec())
            .map_err(|_| StorageError::InvalidData("invalid UTF-8 WAL message".into()))?;
        pos += mlen;

        need(pos, 4)?;
        let op_count = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        let mut ops = Vec::with_capacity(op_count);
        for _ in 0..op_count {
            need(pos, 5)?;
            let kind = buf[pos];
            let klen = u32::from_le_bytes(buf[pos + 1..pos + 5].try_into().unwrap()) as usize;
            pos += 5;
            need(pos, klen)?;
            let k = buf[pos..pos + klen].to_vec();
            pos += klen;
            match kind {
                1 => {
                    need(pos, 4)?;
                    let vlen = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
                    pos += 4;
                    need(pos, vlen)?;
                    let v = buf[pos..pos + vlen].to_vec();
                    pos += vlen;
                    ops.push(WalOp::Put(k, v));
                }
                2 => ops.push(WalOp::Delete(k)),
                other => {
                    return Err(StorageError::InvalidData(format!(
                        "unknown WAL op tag {other}"
                    )));
                }
            }
        }

        Ok(WalFrame {
            tx_id,
            branch,
            message,
            ops,
        })
    }
}

/// Derive the companion WAL path (`<db_path>-wal`).
pub fn wal_path_for(db_path: &Path) -> PathBuf {
    let mut os = db_path.as_os_str().to_os_string();
    os.push("-wal");
    PathBuf::from(os)
}

/// Append-only WAL writer.
pub struct WalWriter {
    path: PathBuf,
    file: Option<File>,
}

impl WalWriter {
    pub fn new(db_path: &Path) -> Self {
        Self {
            path: wal_path_for(db_path),
            file: None,
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Append one CRC32C-sealed commit frame to the WAL file.
    pub fn append(&mut self, frame: &WalFrame, sync: bool) -> Result<()> {
        if self.file.is_none() {
            let f = OpenOptions::new()
                .create(true)
                .truncate(false)
                .read(true)
                .write(true)
                .open(&self.path)?;
            self.file = Some(f);
        }
        let payload = frame.encode_payload();
        let mut raw = Vec::with_capacity(FRAME_HEADER_LEN + payload.len() + FRAME_TRAILER_LEN);
        raw.extend_from_slice(&WAL_MAGIC);
        raw.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        raw.extend_from_slice(&frame.tx_id.to_le_bytes());
        raw.extend_from_slice(&payload);
        let cksum = crc32c(&raw);
        raw.extend_from_slice(&cksum.to_le_bytes());

        let file = self.file.as_mut().unwrap();
        file.seek(SeekFrom::End(0))?;
        file.write_all(&raw)?;
        if sync {
            file.sync_data()?;
        }
        Ok(())
    }

    /// Truncate the WAL after all pending commits have been durably checkpointed to `.bdb`.
    pub fn truncate(&mut self) -> Result<()> {
        if let Some(ref mut file) = self.file {
            file.set_len(0)?;
            file.seek(SeekFrom::Start(0))?;
            file.sync_data()?;
        } else if self.path.exists() {
            let f = OpenOptions::new().write(true).open(&self.path)?;
            f.set_len(0)?;
            f.sync_data()?;
        }
        Ok(())
    }
}

/// Scan `<db>-wal` sequentially and return all valid CRC32C frames up to EOF or the first
/// torn/corrupted trailing frame.
pub fn read_valid_frames(wal_path: &Path) -> Result<Vec<WalFrame>> {
    if !wal_path.exists() {
        return Ok(Vec::new());
    }
    let mut file = File::open(wal_path)?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;

    let mut frames = Vec::new();
    let mut pos = 0usize;

    while pos + FRAME_HEADER_LEN + FRAME_TRAILER_LEN <= bytes.len() {
        if bytes[pos..pos + 4] != WAL_MAGIC {
            // Stop at torn/corrupted tail.
            break;
        }
        let payload_len = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let tx_id = u64::from_le_bytes(bytes[pos + 8..pos + 16].try_into().unwrap());
        let frame_end = pos + FRAME_HEADER_LEN + payload_len + FRAME_TRAILER_LEN;
        if frame_end > bytes.len() {
            // Truncated trailing frame from power loss: ignore cleanly.
            break;
        }

        let checksum_offset = pos + FRAME_HEADER_LEN + payload_len;
        let stored_cksum = u32::from_le_bytes(
            bytes[checksum_offset..checksum_offset + 4]
                .try_into()
                .unwrap(),
        );
        let computed = crc32c(&bytes[pos..checksum_offset]);
        if stored_cksum != computed {
            // Corrupted trailing frame: stop cleanly.
            break;
        }

        let payload = &bytes[pos + FRAME_HEADER_LEN..checksum_offset];
        match WalFrame::decode_payload(tx_id, payload) {
            Ok(frame) => frames.push(frame),
            Err(_) => break,
        }
        pos = frame_end;
    }

    Ok(frames)
}
