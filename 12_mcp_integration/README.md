# 12 - MCP Integration

Wrap your local RAG retriever as a reusable **Model Context Protocol (MCP)** server so any MCP-compatible AI app (Antigravity, Claude Desktop, Cursor, etc.) can search your documents directly.

## Exposed Tools
- `list_documents()` — lists `.md` and `.txt` files in `datasets/`.
- `search_knowledge_base(query, top_k=3)` — runs local CPU semantic search and returns matching chunks with scores.

## Install & Run

```powershell
pip install mcp
python 12_mcp_integration/rag_mcp_server.py
```

## Example MCP Client Config

```json
{
  "mcpServers": {
    "rag-engineering-lab": {
      "command": "python",
      "args": ["c:/Users/mypc/rag-engineering-lab/12_mcp_integration/rag_mcp_server.py"]
    }
  }
}
```
