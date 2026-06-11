"""Entry point for the RAG system API server."""

import uvicorn

if __name__ == "__main__":
    print("RAG System API — http://localhost:8000/docs")
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)