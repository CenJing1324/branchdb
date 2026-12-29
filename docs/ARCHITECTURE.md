# BranchDB Architecture

BranchDB is a single-file, zero-copy branchable, AI-Native multi-model embedded database implemented in pure Rust (`#![forbid(unsafe_code)]`).

## Core Architectural Thesis

Bolting separate document, graph, full-text, and vector engines together makes cross-model ACID transactions and O(1) branching impossible. BranchDB instead places **all data models inside a single persistent Copy-on-Write (CoW) B+Tree storage kernel**, sharing one commit root per branch.

```text
+-------------------------------------------------------------------+
|  Interfaces: Rust API | branchdb-cli | branchdb-mcp (M4) | PyO3   |
+-------------------------------------------------------------------+
|  Hybrid Query & Fusion (M3): Filter + BM25 + HNSW + Graph + RRF   |
+-------------------------------------------------------------------+
|  Multi-Model Layer (branchdb-core):                               |
|    Doc | Scalar Index | Property Graph | BM25 FTS | Vector/HNSW   |
+-------------------------------------------------------------------+
|  Single-File CoW Storage Kernel (branchdb-storage):               |
|    Dual Meta Pages | CoW B+Tree | MVCC | O(Δ) Diff | 3-Way Merge  |
+-------------------------------------------------------------------+
```

## 1. Single-File CoW Storage Kernel (`branchdb-storage`)

### Physical File Layout
```text
+------------------+------------------+------------------+-----+------------------+
| Meta Page 0 (4K) | Meta Page 1 (4K) | Data Page 2 (4K) | ... | Data Page N (4K) |
+------------------+------------------+------------------+-----+------------------+
```

- **Ping-Pong Dual Meta Pages**: Page 0 and Page 1 alternate on every commit (`tx_id % 2`). Every commit flushes new data pages first (`sync_data()`), then writes the alternate Meta Page (`sync_data()`). Both meta pages and all data pages carry Castagnoli **CRC32C** checksums. A crash mid-write transparently falls back to the previous valid Meta Page.
- **Copy-on-Write B+Tree**:
  - Committed pages are **immutable** until reclaimed by `gc()`.
  - Uncommitted pages allocated within the active `TxPageStore` are updated in-place (`alloc_or_reuse`), eliminating batch write amplification while preserving full CoW crash safety.
  - Inline values up to 512 B; larger values (up to 16 MiB) spill transparently into linked `Overflow` pages.
- **Version Control (`vcs.rs` & `db.rs`)**:
  - System Catalog B+Tree (`meta.catalog_root`) stores `b/<branch> -> CommitId` and `c/<commit_id_be> -> CommitRecord { parents, timestamp_ms, root_page, message }`.
  - **O(1) Branching & Reset**: updates a single branch pointer; zero bytes copied.
  - **O(Δ) Structural-Sharing Diff**: synchronized cursor over two CoW B+Trees skips identical `PageId` subtrees in O(1) without touching disk.
  - **3-Way Merge**: finds Lowest Common Ancestor (LCA) via commit DAG BFS; supports O(1) fast-forward, clean disjoint merge, conflict detection (`FailOnConflict`), and resolution (`PreferSource` / `PreferTarget`), recording a 2-parent merge commit.
  - **Reachability GC**: prunes orphan commits unreachable from any active branch, marks all reachable pages across live commits, and writes unreachable pages into a packed Overflow-chain FreeList (510 `PageId`s per 4 KiB page) for immediate reuse.

## 2. Unified Multi-Model Keyspace (`branchdb-core`)

Every branch's `root_page` holds all models under strict single-byte namespace prefixes:

| Prefix | Model | Key Layout | Value |
| :---: | :--- | :--- | :--- |
| `0x01` | Document | `[0x01][coll\0][doc_id]` | Compact binary `Document` |
| `0x02` | Secondary Index | `[0x02][coll\0][field\0][sortable_val][doc_id]` | Empty |
| `0x03` | Graph Out-Edge | `[0x03][src\0][label\0][dst]` | `[weight: f64][properties]` |
| `0x04` | Graph In-Edge | `[0x04][dst\0][label\0][src]` | `[weight: f64][properties]` |
| `0x05` | FTS Posting | `[0x05][coll\0][field\0][term\0][doc_id]` | `[tf: u32][doc_len: u32]` |
| `0x06` | FTS Field Stats | `[0x06][coll\0][field\0]` | `[doc_count: u64][total_tokens: u64]` |
| `0x07` | FTS Term DF | `[0x07][coll\0][field\0][term\0]` | `[df: u64]` |
| `0x08` | Collection Schema | `[0x08][coll\0]` | Encoded `CollectionSchema` |
| `0x09` *(M3)* | Vector & HNSW | `[0x09][coll\0][field\0][meta / vec / layer_node]` | F32/SQ8 vector + HNSW neighbors |

### Order-Preserving Index Keys
- Numbers (`Int` and `Float`) share type tag `0x02` encoded with IEEE-754 sortable 64-bit big-endian bit-flipping so cross-type range queries (e.g. `importance >= 0.9` matching `Int(1)`) execute via B+Tree range scans.
- Strings (`0x03`) and bytes (`0x04`) escape `0x00` as `[0x00, 0xFF]` and terminate with `[0x00, 0x00]`, preserving strict lexicographic order while remaining self-delimiting.

### Read-Your-Own-Writes Multi-Model Transactions
`MultiModelTxn` overlays an in-memory `BTreeMap<Vec<u8>, Option<Vec<u8>>>` on top of the branch's base MVCC `Snapshot`. Multiple document writes/updates/deletes within one transaction see each other's BM25 `df`/`doc_count` updates and secondary index changes before flushing atomically into one `branchdb_storage::WriteTxn`.
