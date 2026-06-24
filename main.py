"""Entry point for the RAG system API server."""

import uvicorn

if __name__ == "__main__":
    import os
    is_render = os.getenv("RENDER") is not None
    print(f"Starting RAG System API (production={is_render}) — http://localhost:8000/docs")
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=not is_render)