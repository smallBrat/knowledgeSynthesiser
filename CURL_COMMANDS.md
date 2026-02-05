# 📚 Lecture Flashcard API - cURL Command Reference

**Base URL:** `http://localhost:8000`  
**API Docs:** `http://localhost:8000/docs`  
**Health Check:** `http://localhost:8000/health`

---

## 1️⃣ GET / - Root Endpoint

**Description:** Returns API overview with all available endpoints

**cURL:**
```bash
curl -X GET http://localhost:8000/
```

**Response:**
```json
{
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
  }
}
```

---

## 2️⃣ GET /health - Health Check

**Description:** Check server status and GPU models loaded

**cURL:**
```bash
curl -X GET http://localhost:8000/health
```

**Response:**
```json
{
  "status": "healthy",
  "device": "cuda",
  "models_loaded": {
    "llm": true,
    "tokenizer": true,
    "embedding": false,
    "whisper": false
  },
  "timestamp": "2026-01-18T10:30:00.123456"
}
```

---

## 3️⃣ POST /transcribe - Transcribe YouTube/Audio

**Description:** Transcribe YouTube video or audio file using Whisper

**Request Parameters:**
- `url` (string, optional): YouTube URL to transcribe
- `file_path` (string, optional): Local audio file path
- `language` (string, default: `"auto"`): Language code (e.g., "en", "es")

**cURL - YouTube:**
```bash
curl -X POST http://localhost:8000/transcribe \
  -H "Content-Type: application/json" \
  -d '{
    "url": "https://www.youtube.com/watch?v=kOkQ4T5WO9E",
    "language": "en"
  }'
```

**cURL - Local File:**
```bash
curl -X POST http://localhost:8000/transcribe \
  -H "Content-Type: application/json" \
  -d '{
    "file_path": "/path/to/audio.wav",
    "language": "auto"
  }'
```

**Response:**
```json
{
  "success": true,
  "transcript": "Hello everyone. Today we're going to talk about...",
  "language": "en",
  "saved_to": "transcript.txt"
}
```

---

## 4️⃣ POST /summarize - Generate Summary

**Description:** Create a concise summary from text

**Request Parameters:**
- `text` (string, required): Text to summarize
- `max_length` (int, default: `500`): Maximum summary length

**cURL:**
```bash
curl -X POST http://localhost:8000/summarize \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Your long text here... The quick brown fox jumps over the lazy dog. Machine learning transforms industries worldwide.",
    "max_length": 500
  }'
```

**Response:**
```json
{
  "success": true,
  "summary": "Machine learning is transforming industries. It enables computers to learn from data without explicit programming.",
  "saved_to": "summary.txt"
}
```

---

## 5️⃣ POST /flashcards - Generate Flashcards

**Description:** Auto-generate study flashcards from text

**Request Parameters:**
- `text` (string, required): Text to generate flashcards from
- `num_cards` (int, default: `10`): Number of flashcards to generate

**cURL:**
```bash
curl -X POST http://localhost:8000/flashcards \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Machine learning is a subset of artificial intelligence. Supervised learning uses labeled data. Unsupervised learning finds patterns in unlabeled data.",
    "num_cards": 5
  }'
```

**Response:**
```json
{
  "success": true,
  "flashcards": {
    "topic": "Machine Learning",
    "flashcards": [
      {
        "id": "fc_1",
        "question": "What is machine learning?",
        "answer": "A subset of AI that enables computers to learn from data without explicit programming."
      },
      {
        "id": "fc_2",
        "question": "What is supervised learning?",
        "answer": "Machine learning using labeled data to train models."
      }
    ]
  },
  "saved_to": "flashcards.json"
}
```

---

## 6️⃣ POST /mindmap - Generate Mindmap

**Description:** Create a hierarchical mindmap (concept tree) from text

**Constraints:**
- Root node: 1-2 words
- Child nodes: 1-4 words each

**Request Parameters:**
- `text` (string, required): Text to extract concepts from

**cURL:**
```bash
curl -X POST http://localhost:8000/mindmap \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Transformers use self-attention mechanisms. They process data in parallel unlike RNNs. Multi-head attention allows focusing on different input parts. Applications include NLP and translation."
  }'
```

**Response:**
```json
{
  "success": true,
  "mindmap": {
    "name": "Transformers",
    "children": [
      {
        "name": "Architecture",
        "children": [
          {
            "name": "Self-attention",
            "children": []
          },
          {
            "name": "Multi-head",
            "children": []
          }
        ]
      },
      {
        "name": "Applications",
        "children": [
          {
            "name": "NLP",
            "children": []
          }
        ]
      }
    ]
  },
  "saved_to": "mindmap.json"
}
```

---

## 7️⃣ POST /rag_query - RAG Query

**Description:** Search knowledge base + generate AI-powered answer (Retrieval-Augmented Generation)

**Request Parameters:**
- `query` (string, required): Question to answer
- `top_k` (int, default: `4`): Number of relevant chunks to retrieve
- `knowledge_sources` (array, default: all): Which files to search
  - Options: `["summary.txt", "flashcards.json", "mindmap.json", "transcript.txt"]`

**cURL:**
```bash
curl -X POST http://localhost:8000/rag_query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are the main types of machine learning?",
    "top_k": 4,
    "knowledge_sources": ["summary.txt", "flashcards.json"]
  }'
```

**Response:**
```json
{
  "success": true,
  "query": "What are the main types of machine learning?",
  "answer": "The three main types of machine learning are: 1) Supervised learning - uses labeled data, 2) Unsupervised learning - finds patterns in unlabeled data, 3) Reinforcement learning - learns through rewards and punishments.",
  "context_chunks": 4,
  "sources": [
    "Machine learning has three main categories...",
    "Supervised learning is when we have labeled data..."
  ]
}
```

---

## 8️⃣ POST /chat - Stateful Chat

**Description:** Multi-turn conversation using knowledge base (maintains session history)

**Request Parameters:**
- `message` (string, required): User message/question
- `session_id` (string, optional): Session ID for conversation context. Auto-generated if not provided.

**cURL - First Message:**
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "What are transformers?",
    "session_id": "user_123"
  }'
```

**cURL - Follow-up Message (same session):**
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "Can you explain attention mechanisms?",
    "session_id": "user_123"
  }'
```

**Response:**
```json
{
  "success": true,
  "session_id": "user_123",
  "reply": "Transformers are neural network architectures that use self-attention mechanisms to process sequential data. They process all tokens in parallel, making them more efficient than RNNs for large datasets.",
  "turn": 2
}
```

---

## 🔄 Complete Workflow Example

### Step 1: Check Server Health
```bash
curl http://localhost:8000/health
```

### Step 2: Summarize a Document
```bash
curl -X POST http://localhost:8000/summarize \
  -H "Content-Type: application/json" \
  -d '{"text": "Your document text...", "max_length": 500}'
```

### Step 3: Generate Flashcards
```bash
curl -X POST http://localhost:8000/flashcards \
  -H "Content-Type: application/json" \
  -d '{"text": "Your summary...", "num_cards": 10}'
```

### Step 4: Generate Mindmap
```bash
curl -X POST http://localhost:8000/mindmap \
  -H "Content-Type: application/json" \
  -d '{"text": "Your summary..."}'
```

### Step 5: Ask Questions (RAG)
```bash
curl -X POST http://localhost:8000/rag_query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the main topic?", "top_k": 4}'
```

### Step 6: Chat (Stateful)
```bash
# First question
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Explain the concept", "session_id": "session_1"}'

# Follow-up question (maintains context)
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Tell me more details", "session_id": "session_1"}'
```

---

## 💡 Useful Tips

### Format JSON Output
```bash
# Using python
curl -s http://localhost:8000/ | python -m json.tool

# Using jq (if installed)
curl -s http://localhost:8000/ | jq .
```

### Save Response to File
```bash
curl -s -X POST http://localhost:8000/summarize \
  -H "Content-Type: application/json" \
  -d '{"text": "..."}' > response.json
```

### Show Response Headers
```bash
curl -i -X GET http://localhost:8000/health
```

### Verbose Output
```bash
curl -v -X POST http://localhost:8000/summarize \
  -H "Content-Type: application/json" \
  -d '{"text": "..."}'
```

### Time the Request
```bash
curl -w "\nTotal time: %{time_total}s\n" \
  -X GET http://localhost:8000/health
```

### Test All Endpoints (Batch)
```bash
#!/bin/bash
API="http://localhost:8000"
echo "1. Root:" && curl -s $API/
echo "2. Health:" && curl -s $API/health
echo "3. Summarize:" && curl -s -X POST $API/summarize \
  -H "Content-Type: application/json" \
  -d '{"text":"test","max_length":100}'
```

---

## 🚀 Running the Server

```bash
# Start with run_server.py wrapper
python run_server.py

# Or directly with uvicorn
python -m uvicorn server_litserve:app --host 0.0.0.0 --port 8000

# Or with environment variable for port
PORT=9000 python run_server.py
```

---

## 📊 Error Handling

**All endpoints return errors in this format:**
```json
{
  "success": false,
  "error": "Descriptive error message"
}
```

**Common Status Codes:**
- `200`: Success
- `400`: Bad request (missing required fields)
- `500`: Server error (model loading, GPU OOM, etc.)

---

## 📖 Interactive Documentation

Visit `http://localhost:8000/docs` for Swagger UI with live API testing!
