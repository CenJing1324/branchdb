use std::env;
use std::process;

use branchdb_core::{
    BranchDb, CollectionSchema, CoreError, DEFAULT_BRANCH, DiffEntry, Direction, DistanceMetric,
    Document, Edge, MergeResult, MergeStrategy, VectorIndexConfig, VectorQuantization,
    format_conflict_key, parse_vector_json,
};
use branchdb_storage::{Database, StorageError};

fn print_usage() {
    eprintln!(
        r#"BranchDB CLI — Single-file CoW Storage, Branching, Documents, Graph & BM25 Search

USAGE:
  # Low-level KV & Version Control (M1)
  branchdb init <db_file>
  branchdb put <db_file> <key> <value> [--branch <name>] [-m <message>]
  branchdb get <db_file> <key> [--branch <name> | --commit <id>]
  branchdb del <db_file> <key> [--branch <name>] [-m <message>]
  branchdb scan <db_file> [--branch <name> | --commit <id>] [--prefix <prefix>]
  branchdb branch <db_file> list
  branchdb branch <db_file> create <new_name> [--from <branch>]
  branchdb branch <db_file> delete <name>
  branchdb branch <db_file> reset <name> <commit_id>
  branchdb log <db_file> [--branch <name>] [--limit <n>]
  branchdb diff <db_file> <from_branch> <to_branch> [--raw]
  branchdb merge <db_file> <source_branch> <target_branch> [--strategy fail|source|target]
  branchdb gc <db_file>
  branchdb stats <db_file>

  # Multi-Model: Documents, BM25 Full-Text, Property Graph & HNSW Vectors (M2-M3)
  branchdb doc-put <db_file> <collection> <doc_id> <json|-|@file> [--branch <name>] [--fts f1,f2] [--index f1,f2] [--vec field:dim[:cosine|dot|l2][:f32|sq8]] [-m <msg>]
  branchdb doc-get <db_file> <collection> <doc_id> [--branch <name> | --commit <id>]
  branchdb doc-del <db_file> <collection> <doc_id> [--branch <name>] [-m <msg>]
  branchdb doc-list <db_file> <collection> [--branch <name> | --commit <id>] [--limit <n>]
  branchdb doc-search <db_file> <collection> <field> <query> [--branch <name> | --commit <id>] [--limit <n>]
  branchdb vec-search <db_file> <collection> <field> <vec_json|-> [--branch <name> | --commit <id>] [--limit <n>] [--ef <n>]
  branchdb hybrid-search <db_file> <collection> [--fts-field <f> --text <q>] [--vec-field <f> --vec <json|->] [--graph-hops <n>] [--branch <name> | --commit <id>] [--limit <n>]
  branchdb sql <db_file> "<SELECT ... FROM coll[@branch|@#commit] WHERE ...>"
  branchdb edge-put <db_file> <src> <label> <dst> [--weight <f64>] [--branch <name>] [-m <msg>]
  branchdb edge-del <db_file> <src> <label> <dst> [--branch <name>] [-m <msg>]
  branchdb graph-bfs <db_file> <start_id> [--hops <n>] [--dir out|in|both] [--label <lbl>] [--branch <name> | --commit <id>]"#
    );
}

fn find_flag(args: &[String], flag: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].clone())
}

fn format_bytes(b: &[u8]) -> String {
    match std::str::from_utf8(b) {
        Ok(s) => s.to_string(),
        Err(_) => format!("{b:?}"),
    }
}

fn open_view(db: &BranchDb, rest: &[String]) -> Result<branchdb_core::BranchView, Box<dyn std::error::Error>> {
    if let Some(cid_str) = find_flag(rest, "--commit") {
        Ok(db.view_at_commit(cid_str.parse()?)?)
    } else {
        let branch = find_flag(rest, "--branch").unwrap_or_else(|| DEFAULT_BRANCH.to_string());
        Ok(db.view(&branch)?)
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print_usage();
        return Ok(());
    }

    let cmd = args[0].as_str();
    if args.len() < 2 {
        print_usage();
        process::exit(1);
    }
    let db_path = &args[1];
    let rest = &args[2..];

    match cmd {
        "init" => {
            let db = Database::open(db_path)?;
            let stats = db.stats()?;
            println!(
                "Initialized BranchDB at '{}' (branches: {}, commits: {}, page_size: {}B)",
                db_path, stats.branch_count, stats.commit_count, stats.page_size
            );
        }
        "put" => {
            if rest.len() < 2 {
                return Err("usage: branchdb put <db_file> <key> <value> [--branch <name>] [-m <msg>]".into());
            }
            let key = &rest[0];
            let val = &rest[1];
            let branch = find_flag(rest, "--branch").unwrap_or_else(|| DEFAULT_BRANCH.to_string());
            let msg = find_flag(rest, "-m").unwrap_or_else(|| format!("put {key}"));
            let db = Database::open(db_path)?;
            let cid = db.put(&branch, key.as_bytes(), val.as_bytes(), &msg)?;
            println!("[{branch} commit #{cid}] put '{key}'");
        }
        "get" => {
            if rest.is_empty() {
                return Err("usage: branchdb get <db_file> <key> [--branch <name> | --commit <id>]".into());
            }
            let key = &rest[0];
            let db = Database::open(db_path)?;
            let snap = if let Some(cid_str) = find_flag(rest, "--commit") {
                db.snapshot_at_commit(cid_str.parse()?)?
            } else {
                let branch = find_flag(rest, "--branch").unwrap_or_else(|| DEFAULT_BRANCH.to_string());
                db.snapshot(&branch)?
            };
            match snap.get(key.as_bytes())? {
                Some(v) => println!("{}", format_bytes(&v)),
                None => println!("(nil)"),
            }
        }
        "del" => {
            if rest.is_empty() {
                return Err("usage: branchdb del <db_file> <key> [--branch <name>] [-m <msg>]".into());
            }
            let key = &rest[0];
            let branch = find_flag(rest, "--branch").unwrap_or_else(|| DEFAULT_BRANCH.to_string());
            let msg = find_flag(rest, "-m").unwrap_or_else(|| format!("delete {key}"));
            let db = Database::open(db_path)?;
            let cid = db.delete(&branch, key.as_bytes(), &msg)?;
            println!("[{branch} commit #{cid}] deleted '{key}'");
        }
        "scan" => {
            let db = Database::open(db_path)?;
            let snap = if let Some(cid_str) = find_flag(rest, "--commit") {
                db.snapshot_at_commit(cid_str.parse()?)?
            } else {
                let branch = find_flag(rest, "--branch").unwrap_or_else(|| DEFAULT_BRANCH.to_string());
                db.snapshot(&branch)?
            };
            let pairs = if let Some(prefix) = find_flag(rest, "--prefix") {
                snap.prefix_scan(prefix.as_bytes())?
            } else {
                snap.scan(None, None)?
            };
            for (k, v) in &pairs {
                println!("{} = {}", format_bytes(k), format_bytes(v));
            }
            println!("({} entries, commit #{})", pairs.len(), snap.commit().id);
        }
        "doc-put" => {
            if rest.len() < 3 {
                return Err("usage: branchdb doc-put <db_file> <collection> <doc_id> <json> [--branch <name>] [--fts f1,f2] [--index f1,f2]".into());
            }
            let coll = &rest[0];
            let doc_id = &rest[1];
            let json_arg = &rest[2];
            let json = if json_arg == "-" {
                use std::io::Read;
                let mut buf = String::new();
                std::io::stdin().read_to_string(&mut buf)?;
                buf
            } else if let Some(file_path) = json_arg.strip_prefix('@') {
                std::fs::read_to_string(file_path)?
            } else {
                json_arg.clone()
            };
            let branch = find_flag(rest, "--branch").unwrap_or_else(|| DEFAULT_BRANCH.to_string());
            let msg = find_flag(rest, "-m").unwrap_or_else(|| format!("doc-put {coll}/{doc_id}"));
            let db = BranchDb::open(db_path)?;
            let doc = Document::from_json(doc_id, &json)?;

            let mut schema = CollectionSchema::new();
            let mut has_schema_flags = false;
            if let Some(fts_list) = find_flag(rest, "--fts") {
                has_schema_flags = true;
                for f in fts_list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    schema = schema.with_fts(f);
                }
            }
            if let Some(idx_list) = find_flag(rest, "--index") {
                has_schema_flags = true;
                for f in idx_list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    schema = schema.with_index(f);
                }
            }
            if let Some(vec_spec) = find_flag(rest, "--vec") {
                has_schema_flags = true;
                for spec in vec_spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    let parts: Vec<&str> = spec.split(':').collect();
                    if parts.len() < 2 {
                        return Err("invalid --vec format (expected field:dim[:cosine|dot|l2][:f32|sq8])".into());
                    }
                    let field = parts[0];
                    let dim: u32 = parts[1].parse()?;
                    let metric = match parts.get(2) {
                        Some(m) => DistanceMetric::from_str_name(m)?,
                        None => DistanceMetric::Cosine,
                    };
                    let quant = match parts.get(3) {
                        Some(q) => VectorQuantization::from_str_name(q)?,
                        None => VectorQuantization::F32,
                    };
                    schema = schema.with_vector(
                        field,
                        VectorIndexConfig::new(dim, metric).with_quantization(quant),
                    );
                }
            }

            let mut tx = db.begin_write(&branch)?;
            if has_schema_flags {
                tx.configure_collection(coll, schema)?;
            }
            tx.put_doc(coll, &doc)?;
            let cid = tx.commit(&msg)?;
            println!("[{branch} commit #{cid}] put doc '{coll}/{doc_id}'");
        }
        "doc-get" => {
            if rest.len() < 2 {
                return Err("usage: branchdb doc-get <db_file> <collection> <doc_id> [--branch <name> | --commit <id>]".into());
            }
            let db = BranchDb::open(db_path)?;
            let view = open_view(&db, rest)?;
            match view.get_doc(&rest[0], &rest[1])? {
                Some(doc) => println!("{}", doc.to_json()),
                None => println!("(nil)"),
            }
        }
        "doc-del" => {
            if rest.len() < 2 {
                return Err("usage: branchdb doc-del <db_file> <collection> <doc_id> [--branch <name>] [-m <msg>]".into());
            }
            let coll = &rest[0];
            let doc_id = &rest[1];
            let branch = find_flag(rest, "--branch").unwrap_or_else(|| DEFAULT_BRANCH.to_string());
            let msg = find_flag(rest, "-m").unwrap_or_else(|| format!("doc-del {coll}/{doc_id}"));
            let db = BranchDb::open(db_path)?;
            let mut tx = db.begin_write(&branch)?;
            let existed = tx.delete_doc(coll, doc_id)?;
            let cid = tx.commit(&msg)?;
            println!("[{branch} commit #{cid}] delete doc '{coll}/{doc_id}' (existed={existed})");
        }
        "doc-list" => {
            if rest.is_empty() {
                return Err("usage: branchdb doc-list <db_file> <collection> [--branch <name> | --commit <id>] [--limit <n>]".into());
            }
            let limit = find_flag(rest, "--limit").map(|s| s.parse()).transpose()?;
            let db = BranchDb::open(db_path)?;
            let view = open_view(&db, rest)?;
            let docs = view.list_docs(&rest[0], limit)?;
            for d in &docs {
                println!("{} => {}", d.id, d.to_json());
            }
            println!("({} docs, commit #{})", docs.len(), view.commit().id);
        }
        "doc-search" => {
            if rest.len() < 3 {
                return Err("usage: branchdb doc-search <db_file> <collection> <field> <query> [--branch <name> | --commit <id>] [--limit <n>]".into());
            }
            let limit: usize = find_flag(rest, "--limit")
                .map(|s| s.parse())
                .transpose()?
                .unwrap_or(10);
            let db = BranchDb::open(db_path)?;
            let view = open_view(&db, rest)?;
            let hits = view.search_text(&rest[0], &rest[1], &rest[2], None, limit)?;
            for (rank, hit) in hits.iter().enumerate() {
                println!(
                    "#{:<2} [score={:.4}] {} => {}",
                    rank + 1,
                    hit.score,
                    hit.doc.id,
                    hit.doc.to_json()
                );
            }
            println!("({} hit(s), commit #{})", hits.len(), view.commit().id);
        }
        "vec-search" => {
            if rest.len() < 3 {
                return Err("usage: branchdb vec-search <db_file> <collection> <field> <vec_json|-> [--branch <name>] [--limit <n>] [--ef <n>]".into());
            }
            let vec_raw = if rest[2] == "-" {
                use std::io::Read;
                let mut buf = String::new();
                std::io::stdin().read_to_string(&mut buf)?;
                buf
            } else {
                rest[2].clone()
            };
            let query_vec = parse_vector_json(&vec_raw)?;
            let limit: usize = find_flag(rest, "--limit")
                .map(|s| s.parse())
                .transpose()?
                .unwrap_or(10);
            let ef: usize = find_flag(rest, "--ef")
                .map(|s| s.parse())
                .transpose()?
                .unwrap_or(64);
            let db = BranchDb::open(db_path)?;
            let view = open_view(&db, rest)?;
            let hits = view.search_vector(&rest[0], &rest[1], &query_vec, None, limit, ef)?;
            for (rank, hit) in hits.iter().enumerate() {
                println!(
                    "#{:<2} [sim={:.4}] {} => {}",
                    rank + 1,
                    hit.score,
                    hit.doc.id,
                    hit.doc.to_json()
                );
            }
            println!("({} hit(s), commit #{})", hits.len(), view.commit().id);
        }
        "hybrid-search" => {
            if rest.is_empty() {
                return Err("usage: branchdb hybrid-search <db_file> <collection> [--fts-field f --text q] [--vec-field f --vec json] [--graph-hops n]".into());
            }
            let coll = &rest[0];
            let limit: usize = find_flag(rest, "--limit")
                .map(|s| s.parse())
                .transpose()?
                .unwrap_or(10);
            let db = BranchDb::open(db_path)?;
            let view = open_view(&db, rest)?;
            let mut q = view.hybrid_query(coll).limit(limit);
            if let (Some(ff), Some(text)) = (find_flag(rest, "--fts-field"), find_flag(rest, "--text")) {
                q = q.full_text(ff, text);
            }
            if let (Some(vf), Some(vraw)) = (find_flag(rest, "--vec-field"), find_flag(rest, "--vec")) {
                let raw = if vraw == "-" {
                    use std::io::Read;
                    let mut buf = String::new();
                    std::io::stdin().read_to_string(&mut buf)?;
                    buf
                } else {
                    vraw
                };
                q = q.vector(vf, parse_vector_json(&raw)?);
            }
            if let Some(hops_s) = find_flag(rest, "--graph-hops") {
                let hops: usize = hops_s.parse()?;
                q = q.graph_expand(hops, None, Direction::Both);
            }
            let hits = q.execute()?;
            for (rank, hit) in hits.iter().enumerate() {
                println!(
                    "#{:<2} [fused={:.4} fts={:?} vec={:?} graph={:?}] {} => {}",
                    rank + 1,
                    hit.score,
                    hit.fts_score.map(|x| (x * 1000.0).round() / 1000.0),
                    hit.vector_score.map(|x| (x * 1000.0).round() / 1000.0),
                    hit.graph_score.map(|x| (x * 1000.0).round() / 1000.0),
                    hit.doc.id,
                    hit.doc.to_json()
                );
            }
            println!("({} hit(s), commit #{})", hits.len(), view.commit().id);
        }
        "sql" => {
            if rest.is_empty() {
                return Err("usage: branchdb sql <db_file> \"SELECT ...\"".into());
            }
            let query = rest.join(" ");
            let db = BranchDb::open(db_path)?;
            let res = db.query_sql(&query)?;
            for row in &res.rows {
                println!("{}", row.to_json());
            }
            println!("({} row(s), commit #{})", res.rows.len(), res.commit_id);
        }
        "edge-put" => {
            if rest.len() < 3 {
                return Err("usage: branchdb edge-put <db_file> <src> <label> <dst> [--weight <f64>] [--branch <name>] [-m <msg>]".into());
            }
            let weight: f64 = find_flag(rest, "--weight")
                .map(|s| s.parse())
                .transpose()?
                .unwrap_or(1.0);
            let branch = find_flag(rest, "--branch").unwrap_or_else(|| DEFAULT_BRANCH.to_string());
            let msg = find_flag(rest, "-m")
                .unwrap_or_else(|| format!("edge {} -[{}]-> {}", rest[0], rest[1], rest[2]));
            let db = BranchDb::open(db_path)?;
            let mut tx = db.begin_write(&branch)?;
            tx.put_edge(&Edge::new(&rest[0], &rest[1], &rest[2]).with_weight(weight))?;
            let cid = tx.commit(&msg)?;
            println!(
                "[{branch} commit #{cid}] edge '{}' -[{} (w={weight})]-> '{}'",
                rest[0], rest[1], rest[2]
            );
        }
        "edge-del" => {
            if rest.len() < 3 {
                return Err("usage: branchdb edge-del <db_file> <src> <label> <dst> [--branch <name>] [-m <msg>]".into());
            }
            let branch = find_flag(rest, "--branch").unwrap_or_else(|| DEFAULT_BRANCH.to_string());
            let msg = find_flag(rest, "-m")
                .unwrap_or_else(|| format!("del edge {} -[{}]-> {}", rest[0], rest[1], rest[2]));
            let db = BranchDb::open(db_path)?;
            let mut tx = db.begin_write(&branch)?;
            let existed = tx.delete_edge(&rest[0], &rest[1], &rest[2])?;
            let cid = tx.commit(&msg)?;
            println!("[{branch} commit #{cid}] deleted edge (existed={existed})");
        }
        "graph-bfs" => {
            if rest.is_empty() {
                return Err("usage: branchdb graph-bfs <db_file> <start_id> [--hops <n>] [--dir out|in|both] [--label <lbl>]".into());
            }
            let hops: usize = find_flag(rest, "--hops")
                .map(|s| s.parse())
                .transpose()?
                .unwrap_or(2);
            let dir = match find_flag(rest, "--dir").as_deref() {
                None | Some("out") => Direction::Out,
                Some("in") => Direction::In,
                Some("both") => Direction::Both,
                Some(d) => return Err(format!("unknown direction '{d}'").into()),
            };
            let label = find_flag(rest, "--label");
            let db = BranchDb::open(db_path)?;
            let view = open_view(&db, rest)?;
            let nodes = view.traverse_bfs(&rest[0], hops, label.as_deref(), dir)?;
            for n in &nodes {
                println!(
                    "  hop={} node='{}' via ({} -[{} w={}]-> {})",
                    n.depth, n.node_id, n.via_edge.src, n.via_edge.label, n.via_edge.weight, n.via_edge.dst
                );
            }
            println!(
                "({} reachable node(s) within {hops} hop(s), commit #{})",
                nodes.len(),
                view.commit().id
            );
        }
        "branch" => {
            let db = Database::open(db_path)?;
            let sub = rest.first().map(String::as_str).unwrap_or("list");
            match sub {
                "list" => {
                    for (name, cid) in db.list_branches()? {
                        println!("  {name:<20} -> commit #{cid}");
                    }
                }
                "create" => {
                    let name = rest.get(1).ok_or("missing branch name")?;
                    let from = find_flag(rest, "--from").unwrap_or_else(|| DEFAULT_BRANCH.to_string());
                    let cid = db.create_branch(name, &from)?;
                    println!("Created branch '{name}' from '{from}' at commit #{cid} (0 bytes copied)");
                }
                "delete" => {
                    let name = rest.get(1).ok_or("missing branch name")?;
                    db.delete_branch(name)?;
                    println!("Deleted branch '{name}' (run `branchdb gc` to reclaim orphan pages)");
                }
                "reset" => {
                    let name = rest.get(1).ok_or("missing branch name")?;
                    let cid: u64 = rest.get(2).ok_or("missing commit_id")?.parse()?;
                    db.reset_branch(name, cid)?;
                    println!("Reset branch '{name}' to commit #{cid}");
                }
                other => return Err(format!("unknown branch subcommand '{other}'").into()),
            }
        }
        "log" => {
            let db = Database::open(db_path)?;
            let branch = find_flag(rest, "--branch").unwrap_or_else(|| DEFAULT_BRANCH.to_string());
            let limit: usize = find_flag(rest, "--limit")
                .map(|s| s.parse())
                .transpose()?
                .unwrap_or(20);
            let commits = db.log(&branch, limit)?;
            for c in commits {
                println!(
                    "commit #{} | parents={:?} | root_page={} | {}",
                    c.id, c.parents, c.root_page, c.message
                );
            }
        }
        "diff" => {
            if rest.len() < 2 {
                return Err("usage: branchdb diff <db_file> <from_branch> <to_branch> [--raw]".into());
            }
            let raw = rest.iter().any(|a| a == "--raw");
            if raw {
                let db = Database::open(db_path)?;
                let (entries, stats) = db.diff_branches(&rest[0], &rest[1])?;
                for e in &entries {
                    match e {
                        DiffEntry::Added { key, value } => {
                            println!("+ {} = {}", format_bytes(key), format_bytes(value));
                        }
                        DiffEntry::Removed { key, old_value } => {
                            println!("- {} = {}", format_bytes(key), format_bytes(old_value));
                        }
                        DiffEntry::Modified {
                            key,
                            old_value,
                            new_value,
                        } => {
                            println!(
                                "~ {} : {} -> {}",
                                format_bytes(key),
                                format_bytes(old_value),
                                format_bytes(new_value)
                            );
                        }
                    }
                }
                println!(
                    "({} raw change(s); pages_visited={}, skipped_subtrees={})",
                    entries.len(),
                    stats.pages_visited,
                    stats.skipped_subtrees
                );
            } else {
                let db = BranchDb::open(db_path)?;
                let diff = db.semantic_diff_branches(&rest[0], &rest[1])?;
                for line in diff.summary_lines(0) {
                    println!("{line}");
                }
                println!(
                    "({} semantic change(s), {} derived index key(s) omitted; pages_visited={}, skipped_subtrees={})",
                    diff.total_changes(),
                    diff.index_key_changes,
                    diff.stats.pages_visited,
                    diff.stats.skipped_subtrees
                );
            }
        }
        "merge" => {
            if rest.len() < 2 {
                return Err("usage: branchdb merge <db_file> <source> <target> [--strategy fail|source|target]".into());
            }
            let strategy = match find_flag(rest, "--strategy").as_deref() {
                None | Some("fail") => MergeStrategy::FailOnConflict,
                Some("source") => MergeStrategy::PreferSource,
                Some("target") => MergeStrategy::PreferTarget,
                Some(s) => return Err(format!("unknown merge strategy '{s}'").into()),
            };
            let db = BranchDb::open(db_path)?;
            match db.merge(&rest[0], &rest[1], strategy, None) {
                Ok(MergeResult::AlreadyUpToDate { commit_id }) => {
                    println!("Already up to date at commit #{commit_id}.");
                }
                Ok(MergeResult::FastForward { commit_id }) => {
                    println!("Fast-forwarded '{}' to commit #{commit_id}.", rest[1]);
                }
                Ok(MergeResult::Merged {
                    commit_id,
                    lca_commit,
                    applied_changes,
                    resolved_conflicts,
                }) => {
                    println!(
                        "Merged '{}' into '{}' -> commit #{commit_id} (LCA=#{lca_commit}, applied={applied_changes}, resolved_conflicts={resolved_conflicts})",
                        rest[0], rest[1]
                    );
                }
                Err(CoreError::Storage(StorageError::MergeConflict { keys })) => {
                    eprintln!("Merge conflict on {} entity/key(s):", keys.len());
                    for k in keys {
                        eprintln!("  ! {}", format_conflict_key(&k));
                    }
                    process::exit(2);
                }
                Err(e) => return Err(e.into()),
            }
        }
        "gc" => {
            let db = Database::open(db_path)?;
            let report = db.gc()?;
            println!(
                "GC complete: reachable_pages={}, newly_reclaimed={}, pruned_commits={}, total_free_pages={}",
                report.reachable_pages,
                report.reclaimed_pages,
                report.pruned_commits,
                report.total_free_pages
            );
        }
        "stats" => {
            let db = Database::open(db_path)?;
            let s = db.stats()?;
            println!("tx_id:                 {}", s.tx_id);
            println!("page_size:             {} bytes", s.page_size);
            println!("total_allocated_pages: {}", s.total_allocated_pages);
            println!("free_pages:            {}", s.free_pages);
            println!("branch_count:          {}", s.branch_count);
            println!("commit_count:          {}", s.commit_count);
            println!("file_size_bytes:       {} bytes", s.file_size_bytes);
        }
        other => {
            eprintln!("Unknown command: '{other}'");
            print_usage();
            process::exit(1);
        }
    }

    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("Error: {e}");
        process::exit(1);
    }
}
