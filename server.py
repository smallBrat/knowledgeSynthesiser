import os
import logging
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from litserve import LitServer
#from yt_transcribe import transcribe_audio
from transcription import transcribe_audio
from summary import generate_summary, summarize_text
from doc_ingest import ingest_documents, query_rag
from flashcards import generate_flashcards
from chat import StatefulChat

app = FastAPI()
serve = LitServe(app, accelerator="gpu", num_gpus=1)

logging.basicConfig(level=logging.INFO)

class TaskRequest(BaseModel):
    input: str
    task: str

@app.post("/process")
async def process_task(request: TaskRequest):
    try:
        if request.task == "transcribe":
            return {"output": transcribe_youtube(request.input)}
        elif request.task == "summarize":
            return {"output": summarize_text(request.input)}
        elif request.task == "rag_query":
            return {"output": query_rag(request.input)}
        elif request.task == "flashcards":
            return {"output": generate_flashcards(request.input)}
        elif request.task == "chat":
            return {"output": StatefulChat().chat(request.input)}
        else:
            raise HTTPException(status_code=400, detail="Invalid task")
    except Exception as e:
        logging.error(f"Error processing task: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)