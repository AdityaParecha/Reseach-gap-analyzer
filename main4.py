from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import traceback

# Import our custom engines
from analyzer3 import SemanticGapAnalyzer
from graph_builder import KnowledgeGraphBuilder

app = FastAPI(title="Research Gap Analyzer (Graph Edition)")

# Initialize the ML model, FAISS index, and Graph Builder on startup
print("Spinning up the Semantic Engine and Graph Builder...")
analyzer = SemanticGapAnalyzer()
graph_builder = KnowledgeGraphBuilder()

# Mount the static directory so FastAPI can serve HTML, JS, and the Graph
app.mount("/static", StaticFiles(directory="static"), name="static")

class GapRequest(BaseModel):
    topic: str
    domain: str = "All"

@app.get("/")
def read_root():
    return FileResponse("static/index4.html")


@app.on_event("startup")
def startup_event():
    analyzer.get_connection().close()

@app.post("/api/analyze")
def analyze_topic(request: GapRequest):
    try:
        # 1. Fetch text-based gaps and trends using Vector Math
        gaps = analyzer.get_all_gaps(request.topic, request.domain)
        overview = analyzer.get_topic_overview(request.topic, request.domain)
        
        if not gaps and not overview['top_papers']:
            raise HTTPException(status_code=404, detail="No semantic matches found.")
            
        # 2. Generate the Knowledge Graph using the top foundational papers
        graph_url = None
        if overview['top_papers']:
            # This creates static/graph.html in the background
            graph_builder.build_concept_graph(overview['top_papers'])
            graph_url = "/static/graph.html"

        # 3. Return the massive unified payload to the frontend
        return {
            "topic": request.topic, 
            "overview": overview, 
            "gaps": gaps,
            "graph_url": graph_url 
        }
        
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)