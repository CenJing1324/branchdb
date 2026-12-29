use std::env;
use std::io::{self, BufRead, Write};
use std::process;

use branchdb_mcp::McpServer;

fn main() {
    let db_path = env::args()
        .nth(1)
        .or_else(|| env::var("BRANCHDB_PATH").ok())
        .unwrap_or_else(|| "branchdb_agent.bdb".to_string());

    let server = match McpServer::open(&db_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("branchdb-mcp: failed to open '{db_path}': {e}");
            process::exit(1);
        }
    };

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();

    for line_res in stdin.lock().lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(e) => {
                eprintln!("branchdb-mcp: stdin read error: {e}");
                break;
            }
        };
        if let Some(reply) = server.handle_line(&line) {
            if writeln!(out, "{reply}").is_err() || out.flush().is_err() {
                break;
            }
        }
    }

    // Cleanly checkpoint WAL on graceful shutdown.
    let _ = server.db().checkpoint();
}
