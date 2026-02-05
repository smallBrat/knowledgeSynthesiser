"""
LitServe GPU-Optimized Server for AI Learning Pipeline
Processes YouTube lectures → transcripts → summaries → flashcards/mindmaps/RAG

Endpoints:
  POST /transcribe - YouTube/audio → transcript (Whisper GPU)
  POST /summarize - transcript → summary + deepdive JSON
  POST /flashcards - summary → flashcards JSON
  POST /mindmap - summary → mindmap JSON  
  POST /rag_query - embedding search + LLM generation
  POST /chat - stateful RAG chat
  POST /health - server health check
"""

import os
import json
import re
import torch
import logging
from typing import Optional, Dict, List, Any
from pathlib import Path
from datetime import datetime

from litserve import LitServer, LitAPI
from pydantic import BaseModel

# Conditional imports - graceful degradation
try:
    from faster_whisper import WhisperModel
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False

try:
    import yt_dlp
    YT_DLP_AVAILABLE = True
except ImportError:
    YT_DLP_AVAILABLE = False

from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer
import numpy as np


# ============================================================================
# CONFIGURATION & LOGGING
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COMPUTE_TYPE = "float16" if DEVICE == "cuda" else "int8"
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

logger.info(f"Device: {DEVICE} | Compute: {COMPUTE_TYPE}")


# ============================================================================
# REQUEST/RESPONSE MODELS
# ============================================================================

class TranscribeRequest(BaseModel):
    """Transcription request (YouTube URL or audio file)"""
    url: Optional[str] = None
    file_path: Optional[str] = None
    language: str = "auto"


class SummarizeRequest(BaseModel):
    """Summarization request"""
    text: str
    max_length: int = 500


class FlashcardsRequest(BaseModel):
    """Flashcard generation request"""
    text: str
    num_cards: int = 10


class MindmapRequest(BaseModel):
    """Mindmap generation request"""
    text: str


class RAGQueryRequest(BaseModel):
    """RAG query request"""
    query: str
    top_k: int = 4
    knowledge_sources: Optional[List[str]] = None  # ["summary.txt", "flashcards.json"]


class ChatRequest(BaseModel):
    """Chat message request"""
    message: str
    session_id: Optional[str] = None


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    device: str
    models_loaded: Dict[str, bool]
    timestamp: str


# ============================================================================
# MODEL CACHE & INITIALIZATION
# ============================================================================

class ModelCache:
    """Singleton for caching loaded models (GPU memory optimization)"""
    
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        
        self.device = DEVICE
        self.models_loaded = {
            "llm": False,
            "tokenizer": False,
            "embedding": False,
            "whisper": False,
        }
        
        self.llm = None
        self.tokenizer = None
        self.embedding_model = None
        self.whisper_model = None
        
        self._initialized = True
    
    def get_llm(self):
        """Load LLM on demand"""
        if self.llm is None:
            logger.info(f"Loading LLM {MODEL_NAME} on {self.device}...")
            self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
            self.llm = AutoModelForCausalLM.from_pretrained(
                MODEL_NAME,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None
            )
            if self.device == "cpu":
                self.llm.to(self.device)
            self.llm.eval()
            self.models_loaded["llm"] = True
            self.models_loaded["tokenizer"] = True
            logger.info("LLM loaded successfully")
        
        return self.llm, self.tokenizer
    
    def get_embedding_model(self):
        """Load embedding model on demand"""
        if self.embedding_model is None:
            logger.info(f"Loading embedding model {EMBEDDING_MODEL}...")
            self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)
            self.embedding_model.to(self.device)
            self.models_loaded["embedding"] = True
            logger.info("Embedding model loaded")
        
        return self.embedding_model
    
    def get_whisper(self):
        """Load Whisper model on demand"""
        if not WHISPER_AVAILABLE:
            raise RuntimeError("faster-whisper not available. Install: pip install faster-whisper")
        
        if self.whisper_model is None:
            logger.info("Loading Whisper model (large-v3-turbo)...")
            self.whisper_model = WhisperModel(
                "large-v3-turbo",
                device=self.device,
                compute_type=COMPUTE_TYPE
            )
            self.models_loaded["whisper"] = True
            logger.info("Whisper model loaded")
        
        return self.whisper_model


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def extract_json(response: str) -> str:
    """Extract JSON from LLM response (robust)"""
    # Try to find JSON block
    start = response.find('{')
    end = response.rfind('}')
    
    if start != -1 and end != -1:
        return response[start:end+1]
    
    raise ValueError("No valid JSON found in response")


def chunk_text(text: str, chunk_size: int = 500) -> List[str]:
    """Split text into semantic chunks"""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    current_chunk = ""
    
    for sentence in sentences:
        if len(current_chunk) + len(sentence) > chunk_size:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = sentence
        else:
            current_chunk += " " + sentence
    
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    return chunks


def load_knowledge_base(sources: Optional[List[str]] = None) -> List[str]:
    """Load knowledge from available files"""
    knowledge_texts = []
    
    if sources is None:
        sources = ["summary.txt", "flashcards.json", "mindmap.json", "transcript.txt"]
    
    for source in sources:
        try:
            if source.endswith(".txt"):
                if os.path.exists(source):
                    with open(source, 'r', encoding='utf-8') as f:
                        text = f.read().strip()
                        if text:
                            knowledge_texts.extend(chunk_text(text))
            
            elif source.endswith(".json"):
                if os.path.exists(source):
                    with open(source, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        
                        if isinstance(data, dict):
                            if 'flashcards' in data:
                                # Extract flashcards
                                for card in data.get('flashcards', []):
                                    q = card.get('question', '')
                                    a = card.get('answer', '')
                                    if q and a:
                                        knowledge_texts.append(f"Q: {q} A: {a}")
                            
                            elif 'children' in data:
                                # Extract mindmap (recursive)
                                def extract_mindmap_text(node, depth=0):
                                    texts = []
                                    name = node.get('name', '')
                                    if name:
                                        texts.append("  " * depth + name)
                                    for child in node.get('children', []):
                                        texts.extend(extract_mindmap_text(child, depth + 1))
                                    return texts
                                
                                texts = extract_mindmap_text(data)
                                knowledge_texts.extend(texts)
        
        except Exception as e:
            logger.warning(f"Could not load {source}: {e}")
    
    return knowledge_texts


# ============================================================================
# TRANSCRIPTION PIPELINE
# ============================================================================

def transcribe_youtube(url: str, language: str = "auto") -> Dict[str, Any]:
    """Transcribe YouTube video using yt-dlp + Whisper"""
    
    if not YT_DLP_AVAILABLE or not WHISPER_AVAILABLE:
        raise RuntimeError("yt-dlp and faster-whisper required for YouTube transcription")
    
    logger.info(f"Transcribing YouTube: {url}")
    
    try:
        # Download audio
        audio_path = "temp_audio.wav"
        ydl_opts = {
            'format': 'bestaudio/best',
            'postprocessors': [{
                'key': 'FFmpegExtractAudio',
                'preferredcodec': 'wav',
                'preferredquality': '192',
            }],
            'outtmpl': 'temp_audio',
            'quiet': False,
            'no_warnings': False,
            'extractor_args': {
                'youtube': {'player_client': ['android']}
            }
        }
        
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            logger.info("Downloading audio...")
            ydl.download([url])
        
        # Transcribe
        whisper = ModelCache().get_whisper()
        logger.info("Transcribing audio with Whisper...")
        
        segments, info = whisper.transcribe(audio_path, language=language)
        
        transcript_text = "\n".join([segment.text for segment in segments])
        
        # Save transcript
        with open('transcript.txt', 'w', encoding='utf-8') as f:
            for segment in segments:
                f.write(f"[{segment.start:.2f} → {segment.end:.2f}] {segment.text}\n")
        
        # Cleanup
        if os.path.exists(audio_path):
            os.remove(audio_path)
        
        logger.info("Transcription complete")
        
        return {
            "success": True,
            "transcript": transcript_text,
            "language": info.get('language', 'unknown'),
            "saved_to": "transcript.txt"
        }
    
    except Exception as e:
        logger.error(f"Transcription failed: {e}")
        return {"success": False, "error": str(e)}


# ============================================================================
# SUMMARIZATION PIPELINE
# ============================================================================

def generate_summary(text: str, max_length: int = 500) -> Dict[str, Any]:
    """Generate summary from text"""
    
    logger.info("Generating summary...")
    
    try:
        llm, tokenizer = ModelCache().get_llm()
        
        # Create chunks for processing
        chunks = chunk_text(text, chunk_size=1000)
        
        summaries = []
        
        for i, chunk in enumerate(chunks):
            logger.info(f"Summarizing chunk {i+1}/{len(chunks)}...")
            
            messages = [
                {"role": "system", "content": "You are an expert summarizer. Provide a concise, accurate summary."},
                {"role": "user", "content": f"Summarize this concisely:\n\n{chunk}"}
            ]
            
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            
            inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
            
            with torch.inference_mode():
                outputs = llm.generate(
                    **inputs,
                    max_new_tokens=max_length,
                    temperature=0.7,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id
                )
            
            summary = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
            summaries.append(summary)
        
        # Combine summaries
        final_summary = " ".join(summaries)
        
        # Save to file
        with open('summary.txt', 'w', encoding='utf-8') as f:
            f.write(final_summary)
        
        logger.info("Summary complete")
        
        return {
            "success": True,
            "summary": final_summary,
            "saved_to": "summary.txt"
        }
    
    except Exception as e:
        logger.error(f"Summarization failed: {e}")
        return {"success": False, "error": str(e)}


# ============================================================================
# FLASHCARD GENERATION
# ============================================================================

def generate_flashcards(text: str, num_cards: int = 10) -> Dict[str, Any]:
    """Generate flashcards from text"""
    
    logger.info(f"Generating {num_cards} flashcards...")
    
    try:
        llm, tokenizer = ModelCache().get_llm()
        
        system_prompt = """You are an expert educator. Generate high-quality flashcards in JSON format ONLY.

CRITICAL:
- Return ONLY valid JSON - nothing else
- Start with { and end with }
- NO explanations or markdown

JSON SCHEMA:
{
  "topic": "Topic Name",
  "flashcards": [
    {"id": "fc_1", "question": "Q?", "answer": "A."},
    {"id": "fc_2", "question": "Q?", "answer": "A."}
  ]
}

Rules:
- One question per flashcard
- Direct, concise answers
- Generate exactly """ + str(num_cards) + """ cards
- NO duplicates
- All from provided text only"""

        user_message = f"Generate {num_cards} flashcards from this text:\n\n{text}"
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ]
        
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
        
        with torch.inference_mode():
            outputs = llm.generate(
                **inputs,
                max_new_tokens=2000,
                temperature=0.15,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        
        # Extract JSON
        json_str = extract_json(response)
        flashcards_data = json.loads(json_str)
        
        # Save to file
        with open('flashcards.json', 'w', encoding='utf-8') as f:
            json.dump(flashcards_data, f, indent=2)
        
        logger.info(f"Generated {len(flashcards_data.get('flashcards', []))} flashcards")
        
        return {
            "success": True,
            "flashcards": flashcards_data,
            "saved_to": "flashcards.json"
        }
    
    except Exception as e:
        logger.error(f"Flashcard generation failed: {e}")
        return {"success": False, "error": str(e)}


# ============================================================================
# MINDMAP GENERATION
# ============================================================================

def generate_mindmap(text: str) -> Dict[str, Any]:
    """Generate mindmap from text"""
    
    logger.info("Generating mindmap...")
    
    try:
        llm, tokenizer = ModelCache().get_llm()
        
        system_prompt = """You are a learning specialist. Generate a hierarchical mindmap in JSON format ONLY.

CRITICAL:
- Return ONLY valid JSON
- Start with { and end with }
- NO explanations

JSON SCHEMA:
{
  "name": "Main Topic",
  "children": [
    {"name": "Subtopic 1", "children": [
      {"name": "Detail 1", "children": []},
      {"name": "Detail 2", "children": []}
    ]},
    {"name": "Subtopic 2", "children": []}
  ]
}

Rules:
- Root: 1-2 words
- Subtopics: 1-4 words
- Extract ALL meaningful concepts
- Create hierarchical structure
- NO hashtags or special chars
- From provided text ONLY"""

        user_message = f"Generate a mindmap from this text:\n\n{text}"
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ]
        
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
        
        with torch.inference_mode():
            outputs = llm.generate(
                **inputs,
                max_new_tokens=1500,
                temperature=0.1,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        
        # Extract JSON
        json_str = extract_json(response)
        mindmap_data = json.loads(json_str)
        
        # Save to file
        with open('mindmap.json', 'w', encoding='utf-8') as f:
            json.dump(mindmap_data, f, indent=2)
        
        logger.info("Mindmap complete")
        
        return {
            "success": True,
            "mindmap": mindmap_data,
            "saved_to": "mindmap.json"
        }
    
    except Exception as e:
        logger.error(f"Mindmap generation failed: {e}")
        return {"success": False, "error": str(e)}


# ============================================================================
# RAG PIPELINE
# ============================================================================

def rag_query(query: str, top_k: int = 4, knowledge_sources: Optional[List[str]] = None) -> Dict[str, Any]:
    """RAG search + LLM generation"""
    
    logger.info(f"RAG query: {query}")
    
    try:
        # Load knowledge
        knowledge_chunks = load_knowledge_base(knowledge_sources)
        
        if not knowledge_chunks:
            return {
                "success": False,
                "error": "No knowledge sources available",
                "answer": "Knowledge base empty. Please load data first."
            }
        
        # Get embeddings
        embedding_model = ModelCache().get_embedding_model()
        
        logger.info("Embedding query...")
        query_embedding = embedding_model.encode(query, convert_to_tensor=True)
        
        logger.info("Embedding knowledge chunks...")
        chunk_embeddings = embedding_model.encode(knowledge_chunks, convert_to_tensor=True)
        
        # Compute similarity
        similarities = torch.nn.functional.cosine_similarity(
            query_embedding.unsqueeze(0),
            chunk_embeddings
        )
        
        # Get top-k
        top_k = min(top_k, len(knowledge_chunks))
        top_indices = torch.topk(similarities, top_k).indices.tolist()
        
        context = "\n".join([knowledge_chunks[i] for i in top_indices])
        
        # Generate answer
        llm, tokenizer = ModelCache().get_llm()
        
        system_prompt = """You are a helpful educational assistant. Answer questions based on the provided context.
Be accurate, concise, and helpful."""
        
        user_message = f"""Context:
{context}

Question: {query}

Answer:"""
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ]
        
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
        
        with torch.inference_mode():
            outputs = llm.generate(
                **inputs,
                max_new_tokens=500,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        answer = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        
        logger.info("RAG query complete")
        
        return {
            "success": True,
            "query": query,
            "answer": answer,
            "context_chunks": len(top_indices),
            "sources": [knowledge_chunks[i][:100] for i in top_indices]
        }
    
    except Exception as e:
        logger.error(f"RAG query failed: {e}")
        return {"success": False, "error": str(e), "answer": "RAG query failed"}


# ============================================================================
# CHAT SYSTEM (STATEFUL)
# ============================================================================

class ChatSystem:
    """Stateful chat with session management"""
    
    def __init__(self):
        self.sessions = {}  # session_id -> {"history": [...], "embeddings": [...]}
    
    def chat(self, message: str, session_id: Optional[str] = None) -> Dict[str, Any]:
        """Process chat message"""
        
        if session_id is None:
            session_id = f"session_{int(datetime.now().timestamp() * 1000)}"
        
        if session_id not in self.sessions:
            self.sessions[session_id] = {
                "history": [],
                "created_at": datetime.now().isoformat()
            }
        
        # Get knowledge
        knowledge = load_knowledge_base()
        
        if not knowledge:
            return {
                "success": False,
                "session_id": session_id,
                "reply": "Knowledge base empty. Load data first."
            }
        
        # RAG search
        embedding_model = ModelCache().get_embedding_model()
        
        message_embedding = embedding_model.encode(message, convert_to_tensor=True)
        knowledge_embeddings = embedding_model.encode(knowledge, convert_to_tensor=True)
        
        similarities = torch.nn.functional.cosine_similarity(
            message_embedding.unsqueeze(0),
            knowledge_embeddings
        )
        
        top_indices = torch.topk(similarities, min(3, len(knowledge))).indices.tolist()
        context = "\n".join([knowledge[i] for i in top_indices])
        
        # Build chat history
        llm, tokenizer = ModelCache().get_llm()
        
        history_messages = []
        for h in self.sessions[session_id]["history"][-4:]:  # Last 4 messages
            history_messages.append({"role": h["role"], "content": h["content"]})
        
        history_messages.append({"role": "user", "content": message})
        
        system_prompt = f"""You are an educational assistant. Answer questions based on this knowledge:

{context}

Be helpful, accurate, and concise."""
        
        all_messages = [{"role": "system", "content": system_prompt}] + history_messages
        
        prompt = tokenizer.apply_chat_template(
            all_messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
        
        with torch.inference_mode():
            outputs = llm.generate(
                **inputs,
                max_new_tokens=500,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        reply = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        
        # Update history
        self.sessions[session_id]["history"].append({"role": "user", "content": message})
        self.sessions[session_id]["history"].append({"role": "assistant", "content": reply})
        
        logger.info(f"Chat message processed (session: {session_id})")
        
        return {
            "success": True,
            "session_id": session_id,
            "reply": reply,
            "turn": len(self.sessions[session_id]["history"])
        }


chat_system = ChatSystem()


# ============================================================================
# LITSERVE API
# ============================================================================

class LectureAPI(LitAPI):
    """LitServe API for lecture processing pipeline"""
    
    def setup(self, device):
        """Called once at startup"""
        logger.info(f"Setting up API on device: {device}")
        # Lazy load models on first request to device
        self.cache = ModelCache()
    
    def decode_request(self, request):
        """Decode incoming request"""
        return request
    
    def predict(self, request):
        """Main prediction logic - route to appropriate handler"""
        
        if hasattr(request, 'body'):
            # FastAPI request
            return request
        
        return request
    
    def encode_response(self, output):
        """Encode response"""
        return output


# Create FastAPI app
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

app = FastAPI(
    title="Lecture Flashcard API",
    description="GPU-optimized pipeline: transcribe → summarize → flashcards/mindmaps/RAG",
    version="1.0.0"
)


@app.get("/")
async def root():
    """Root endpoint - welcome message"""
    return {
        "service": "Lecture Flashcard API",
        "status": "running",
        "version": "1.0.0",
        "endpoints": {
            "health": "GET /health",
            "docs": "GET /docs",
            "transcribe": "POST /transcribe",
            "summarize": "POST /summarize",
            "flashcards": "POST /flashcards",
            "mindmap": "POST /mindmap",
            "rag_query": "POST /rag_query",
            "chat": "POST /chat"
        },
        "info": "Visit /docs for interactive API documentation"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    cache = ModelCache()
    return HealthResponse(
        status="healthy",
        device=DEVICE,
        models_loaded=cache.models_loaded,
        timestamp=datetime.now().isoformat()
    )


@app.post("/transcribe")
async def transcribe(request: TranscribeRequest):
    """Transcribe YouTube or audio file"""
    try:
        if request.url:
            result = transcribe_youtube(request.url, request.language)
        elif request.file_path:
            # TODO: Implement local file transcription
            result = {"success": False, "error": "Local file transcription not yet implemented"}
        else:
            raise ValueError("Either url or file_path required")
        
        return JSONResponse(result)
    
    except Exception as e:
        logger.error(f"Transcribe error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/summarize")
async def summarize(request: SummarizeRequest):
    """Generate summary from text"""
    try:
        result = generate_summary(request.text, request.max_length)
        return JSONResponse(result)
    
    except Exception as e:
        logger.error(f"Summarize error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/flashcards")
async def flashcards(request: FlashcardsRequest):
    """Generate flashcards from text"""
    try:
        result = generate_flashcards(request.text, request.num_cards)
        return JSONResponse(result)
    
    except Exception as e:
        logger.error(f"Flashcards error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/mindmap")
async def mindmap(request: MindmapRequest):
    """Generate mindmap from text"""
    try:
        result = generate_mindmap(request.text)
        return JSONResponse(result)
    
    except Exception as e:
        logger.error(f"Mindmap error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/rag_query")
async def rag_endpoint(request: RAGQueryRequest):
    """RAG query endpoint"""
    try:
        result = rag_query(request.query, request.top_k, request.knowledge_sources)
        return JSONResponse(result)
    
    except Exception as e:
        logger.error(f"RAG error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat")
async def chat(request: ChatRequest):
    """Stateful chat endpoint"""
    try:
        result = chat_system.chat(request.message, request.session_id)
        return JSONResponse(result)
    
    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# STARTUP
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    
    # Read configuration from environment variables
    port = int(os.getenv("PORT", "8080"))
    host = os.getenv("HOST", "127.0.0.1")
    
    logger.info("=" * 70)
    logger.info("🚀 Starting Lecture Flashcard API...")
    logger.info("=" * 70)
    logger.info(f"Device: {DEVICE} | Compute: {COMPUTE_TYPE}")
    logger.info(f"Models: Lazy-loaded on-demand")
    logger.info(f"Host: {host}")
    logger.info(f"Port: {port}")
    logger.info(f"API: http://{host}:{port}")
    logger.info(f"Docs: http://{host}:{port}/docs")
    logger.info("=" * 70)
    
    # Run server (reload=False for CUDA/Windows compatibility)
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="info",
        reload=False  # Disabled for GPU stability and Windows compatibility
    )
