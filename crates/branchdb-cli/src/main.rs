use std::env;
use std::process;

use branchdb_storage::{
    DEFAULT_BRANCH, Database, DiffEntry, MergeResult, MergeStrategy, StorageError,
};

fn print_usage() {
    eprintln!(
        r#"BranchDB CLI (Milestone 1 — Single-file CoW Storage & Git-like Branching)

USAGE:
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
  branchdb diff <db_file> <from_branch> <to_branch>
  branchdb merge <db_file> <source_branch> <target_branch> [--strategy fail|source|target]
  branchdb gc <db_file>
  branchdb stats <db_file>"#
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
                return Err("usage: branchdb diff <db_file> <from_branch> <to_branch>".into());
            }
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
                "({} change(s); pages_visited={}, skipped_subtrees={})",
                entries.len(),
                stats.pages_visited,
                stats.skipped_subtrees
            );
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
            let db = Database::open(db_path)?;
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
                Err(StorageError::MergeConflict { keys }) => {
                    eprintln!("Merge conflict on {} key(s):", keys.len());
                    for k in keys {
                        eprintln!("  ! {}", format_bytes(&k));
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
