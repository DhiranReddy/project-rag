"""Entry point for the RAG system API server."""

import uvicorn

if __name__ == "__main__":
    import os
    is_render = os.getenv("RENDER") is not None
    port = int(os.getenv("PORT", "8000"))
    print(f"Starting RAG System API (production={is_render}, port={port}) — http://localhost:{port}/docs")
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=not is_render)