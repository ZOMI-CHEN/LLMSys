"""Local MCP 2025-06-18 and A2A 0.3.0 message fixture for the same artifact."""
import json

REPORTS = {("report_a.pdf", "active_parameters"):
           {"value": 40, "unit": "B", "version": "r1", "page": 12}}
TOOL = {
    "name": "extract_model_spec",
    "description": "Read a field from a known report fixture.",
    "inputSchema": {
        "type": "object",
        "properties": {"document": {"type": "string"}, "field": {"type": "string"}},
        "required": ["document", "field"],
        "additionalProperties": False,
    },
    "outputSchema": {
        "type": "object",
        "properties": {
            "value": {"type": "number"}, "unit": {"type": "string"},
            "version": {"type": "string"}, "page": {"type": "integer"},
        },
        "required": ["value", "unit", "version", "page"],
    },
}

def request(id_, method, params=None):
    msg = {"jsonrpc": "2.0", "id": id_, "method": method}
    if params is not None:
        msg["params"] = params
    return msg

def result(id_, payload):
    return {"jsonrpc": "2.0", "id": id_, "result": payload}

def lookup(message):
    args = message["params"]["arguments"]
    if set(args) != {"document", "field"} or any(not isinstance(v, str) for v in args.values()):
        return {"jsonrpc": "2.0", "id": message["id"],
                "error": {"code": -32602, "message": "Invalid arguments"}}
    spec = REPORTS.get((args["document"], args["field"]))
    if spec is None:
        return result(message["id"], {"isError": True,
                                      "content": [{"type": "text", "text": "Unknown field or report"}]})
    return result(message["id"], {
        "content": [{"type": "text", "text": f'{args["document"]} {spec["version"]} p.{spec["page"]}: {spec["value"]} {spec["unit"]}'}],
        "structuredContent": spec,
    })

def transcript():
    init = request(1, "initialize", {
        "protocolVersion": "2025-06-18", "capabilities": {},
        "clientInfo": {"name": "report-worker", "version": "1.0"},
    })
    initialization = result(1, {
        "protocolVersion": "2025-06-18", "capabilities": {"tools": {}},
        "serverInfo": {"name": "report-fixture", "version": "1.0"},
    })
    args = {"document": "report_a.pdf", "field": "active_parameters"}
    submit = request(11, "message/stream", {"message": {
        "kind": "message", "role": "user", "messageId": "msg-001",
        "parts": [{"kind": "data", "data": args}],
    }})
    call = request(3, "tools/call", {"name": TOOL["name"], "arguments": args})
    response = lookup(call)
    task_id, context_id = "task-001", "ctx-001"
    task = result(11, {"kind": "task", "id": task_id, "contextId": context_id,
                       "status": {"state": "working"}})
    artifact = result(11, {
        "kind": "artifact-update", "taskId": task_id, "contextId": context_id,
        "artifact": {"artifactId": "spec-001", "parts": [
            {"kind": "data", "data": response["result"]["structuredContent"]}]},
    })
    complete = result(11, {
        "kind": "status-update", "taskId": task_id, "contextId": context_id,
        "status": {"state": "completed"}, "final": True,
    })
    yield "a2a.request", submit
    yield "a2a.sse", task
    yield "mcp.request", init
    yield "mcp.response", initialization
    yield "mcp.notification", {"jsonrpc": "2.0", "method": "notifications/initialized"}
    yield "mcp.request", request(2, "tools/list")
    yield "mcp.response", result(2, {"tools": [TOOL]})
    yield "mcp.request", call
    yield "mcp.response", response
    yield "a2a.sse", artifact
    yield "a2a.sse", complete

if __name__ == "__main__":
    for channel, message in transcript():
        print(json.dumps({"channel": channel, "message": message}, ensure_ascii=False))
