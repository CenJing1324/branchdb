use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use branchdb_core::Value;
use branchdb_mcp::McpServer;

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDb {
    path: PathBuf,
}

impl TempDb {
    fn new(label: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("branchdb_mcp_{pid}_{id}_{label}.bdb"));
        let _ = fs::remove_file(&path);
        let mut wal = path.as_os_str().to_os_string();
        wal.push("-wal");
        let _ = fs::remove_file(PathBuf::from(wal));
        Self { path }
    }
}

impl Drop for TempDb {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
        let mut wal = self.path.as_os_str().to_os_string();
        wal.push("-wal");
        let _ = fs::remove_file(PathBuf::from(wal));
    }
}

fn call_tool(server: &McpServer, id: i64, name: &str, args_json: &str) -> Value {
    let req = format!(
        r#"{{"jsonrpc":"2.0","id":{id},"method":"tools/call","params":{{"name":"{name}","arguments":{args_json}}}}}"#
    );
    let reply = server.handle_line(&req).expect("expected JSON-RPC reply");
    let parsed = Value::from_json(&reply).unwrap();
    let res = parsed
        .as_object()
        .unwrap()
        .get("result")
        .unwrap()
        .as_object()
        .unwrap();
    assert_eq!(res.get("isError"), Some(&Value::Bool(false)), "tool failed: {reply}");
    let text = match res.get("content").unwrap() {
        Value::Array(items) => items[0].as_object().unwrap().get("text").unwrap().as_str().unwrap(),
        _ => panic!("expected content array"),
    };
    Value::from_json(text).unwrap()
}

#[test]
fn full_agent_mcp_lifecycle_branch_hybrid_diff_merge_rollback() {
    let tmp = TempDb::new("lifecycle");
    let server = McpServer::open(&tmp.path).unwrap();
    server.db().set_sync_on_commit(false);

    // 1. Handshake: initialize + notification + tools/list
    let init_reply = server
        .handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#)
        .unwrap();
    assert!(init_reply.contains("branchdb-mcp"));
    assert!(
        server
            .handle_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#)
            .is_none()
    );

    let list_reply = server
        .handle_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#)
        .unwrap();
    let list_val = Value::from_json(&list_reply).unwrap();
    let tools = match list_val
        .as_object()
        .unwrap()
        .get("result")
        .unwrap()
        .as_object()
        .unwrap()
        .get("tools")
        .unwrap()
    {
        Value::Array(t) => t,
        _ => panic!("expected tools array"),
    };
    assert_eq!(tools.len(), 15);

    // 2. Seed initial production memory on `main`
    let put_main = call_tool(
        &server,
        3,
        "memory_put",
        r#"{
            "collection":"memories",
            "doc_id":"m1",
            "document":{"text":"BranchDB single-file CoW engine","emb":[0.0,1.0,0.0,0.0],"env":"prod"},
            "fts_fields":["text"],
            "indexed_fields":["env"],
            "vector_field":"emb"
        }"#,
    );
    let base_commit = put_main
        .as_object()
        .unwrap()
        .get("commit_id")
        .unwrap()
        .as_i64()
        .unwrap();

    // 3. Agent spawns isolated zero-copy branch `agent-run-1`
    let br = call_tool(
        &server,
        4,
        "branch_create",
        r#"{"name":"agent-run-1","from":"main"}"#,
    );
    assert_eq!(
        br.as_object().unwrap().get("bytes_copied"),
        Some(&Value::Int(0))
    );

    // 4. Agent writes new memory + linked GraphRAG doc on `agent-run-1`
    call_tool(
        &server,
        5,
        "memory_put",
        r#"{
            "collection":"memories",
            "doc_id":"m2",
            "branch":"agent-run-1",
            "document":{"text":"zero-copy agent branching workflow","emb":[1.0,0.0,0.0,0.0],"env":"prod"},
            "fts_fields":["text"],
            "vector_field":"emb"
        }"#,
    );
    call_tool(
        &server,
        6,
        "memory_put",
        r#"{
            "collection":"memories",
            "doc_id":"m3",
            "branch":"agent-run-1",
            "document":{"text":"appendix notes","emb":[0.0,0.0,0.0,1.0],"env":"prod"},
            "fts_fields":["text"],
            "vector_field":"emb"
        }"#,
    );
    call_tool(
        &server,
        7,
        "graph_link",
        r#"{"src":"m2","label":"cites","dst":"m3","weight":1.0,"branch":"agent-run-1"}"#,
    );

    // 5. Verify hybrid search on `agent-run-1` finds m2 (BM25+Vec) AND m3 (GraphRAG),
    //    while `main` sees 0 hits for "branching"!
    let exp_search = call_tool(
        &server,
        8,
        "memory_hybrid_search",
        r#"{
            "collection":"memories",
            "branch":"agent-run-1",
            "fts_field":"text",
            "query":"branching",
            "vector_field":"emb",
            "query_vector":[1.0,0.0,0.0,0.0],
            "graph_hops":1,
            "limit":5
        }"#,
    );
    assert_eq!(
        exp_search.as_object().unwrap().get("count"),
        Some(&Value::Int(3))
    );

    let main_search = call_tool(
        &server,
        9,
        "memory_hybrid_search",
        r#"{
            "collection":"memories",
            "branch":"main",
            "fts_field":"text",
            "query":"branching",
            "limit":5
        }"#,
    );
    assert_eq!(
        main_search.as_object().unwrap().get("count"),
        Some(&Value::Int(0))
    );

    // 6. Semantic diff `main` vs `agent-run-1`, merge into `main`, then rollback `main` to `base_commit`!
    let diff = call_tool(
        &server,
        10,
        "branch_diff",
        r#"{"from_branch":"main","to_branch":"agent-run-1"}"#,
    );
    // Semantic diff reports exactly 2 added docs (m2, m3) + 1 added edge (m2->m3) = 3!
    assert_eq!(
        diff.as_object().unwrap().get("total_changes"),
        Some(&Value::Int(3))
    );
    assert!(
        diff.as_object()
            .unwrap()
            .get("index_key_changes")
            .unwrap()
            .as_i64()
            .unwrap()
            > 0
    );

    let merged = call_tool(
        &server,
        11,
        "branch_merge",
        r#"{"source_branch":"agent-run-1","target_branch":"main"}"#,
    );
    assert_eq!(
        merged.as_object().unwrap().get("status"),
        Some(&Value::from("fast_forward"))
    );

    let main_after_merge = call_tool(
        &server,
        12,
        "memory_get",
        r#"{"collection":"memories","doc_id":"m2","branch":"main"}"#,
    );
    assert_eq!(
        main_after_merge.as_object().unwrap().get("found"),
        Some(&Value::Bool(true))
    );

    let rb_args = format!(r#"{{"branch":"main","commit_id":{base_commit}}}"#);
    call_tool(&server, 13, "branch_rollback", &rb_args);

    let main_after_rb = call_tool(
        &server,
        14,
        "memory_get",
        r#"{"collection":"memories","doc_id":"m2","branch":"main"}"#,
    );
    assert_eq!(
        main_after_rb.as_object().unwrap().get("found"),
        Some(&Value::Bool(false))
    );

    // 7. Branch-Aware Hybrid SQL over MCP (`memory_sql`)
    let sql_res = call_tool(
        &server,
        15,
        "memory_sql",
        r#"{"sql":"SELECT id, text FROM memories@agent-run-1 WHERE text MATCH 'branching' AND emb NEAR [1.0, 0.0, 0.0, 0.0] WITH GRAPH(hops=1) LIMIT 5"}"#,
    );
    assert_eq!(
        sql_res.as_object().unwrap().get("count"),
        Some(&Value::Int(3))
    );

    // 8. Delete experimental branch and reclaim orphan commits/pages via `branch_delete`
    let del_res = call_tool(
        &server,
        16,
        "branch_delete",
        r#"{"name":"agent-run-1","gc":true}"#,
    );
    assert_eq!(
        del_res.as_object().unwrap().get("status"),
        Some(&Value::from("deleted"))
    );
    let branches_after = call_tool(&server, 17, "branch_list", r#"{}"#);
    let branch_arr = match branches_after.as_object().unwrap().get("branches").unwrap() {
        Value::Array(a) => a,
        _ => panic!("expected branches array"),
    };
    assert_eq!(branch_arr.len(), 1);
}
