#!/bin/bash
# ============================================================================
# QUICK cURL REFERENCE - Copy & Paste Ready
# ============================================================================

API="http://localhost:8000"

# 1. ROOT - Get API overview
curl $API/

# 2. HEALTH - Check server status
curl $API/health

# 3. TRANSCRIBE - YouTube
curl -X POST $API/transcribe \
  -H "Content-Type: application/json" \
  -d '{"url":"https://www.youtube.com/watch?v=kOkQ4T5WO9E","language":"en"}'

# 4. SUMMARIZE - Concise summary
curl -X POST $API/summarize \
  -H "Content-Type: application/json" \
  -d '{"text":"Machine learning enables computers to learn from data without explicit programming. It includes supervised, unsupervised, and reinforcement learning approaches.","max_length":200}'

# 5. FLASHCARDS - Generate 5 flashcards
curl -X POST $API/flashcards \
  -H "Content-Type: application/json" \
  -d '{"text":"Transformers use self-attention. They process data in parallel. Multi-head attention focuses on different parts. Applications include NLP.","num_cards":5}'

# 6. MINDMAP - Generate concept tree
curl -X POST $API/mindmap \
  -H "Content-Type: application/json" \
  -d '{"text":"Deep learning is neural networks with multiple layers. Convolutional networks handle images. Recurrent networks handle sequences. Transformers use attention mechanisms."}'

# 7. RAG_QUERY - Q&A with knowledge base
curl -X POST $API/rag_query \
  -H "Content-Type: application/json" \
  -d '{"query":"What is machine learning?","top_k":4,"knowledge_sources":["summary.txt","flashcards.json"]}'

# 8. CHAT - Start conversation
curl -X POST $API/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"Explain transformers","session_id":"user_1"}'

# 9. CHAT - Continue conversation
curl -X POST $API/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"What about attention?","session_id":"user_1"}'

# ============================================================================
# FORMATTED OUTPUT VERSIONS (pretty print JSON)
# ============================================================================

# Health check with nice formatting
curl -s $API/health | python -m json.tool

# Summarize with formatting
curl -s -X POST $API/summarize \
  -H "Content-Type: application/json" \
  -d '{"text":"Your text here...","max_length":300}' | python -m json.tool

# RAG query with formatting
curl -s -X POST $API/rag_query \
  -H "Content-Type: application/json" \
  -d '{"query":"Your question?","top_k":4}' | python -m json.tool

# ============================================================================
# BATCH TEST - Run all endpoints
# ============================================================================

test_all() {
    API="http://localhost:8000"
    echo "Testing all endpoints..."
    echo ""
    
    echo "1. Root"
    curl -s $API/ | python -m json.tool | head -10
    echo ""
    
    echo "2. Health"
    curl -s $API/health | python -m json.tool
    echo ""
    
    echo "3. Summarize"
    curl -s -X POST $API/summarize \
      -H "Content-Type: application/json" \
      -d '{"text":"AI transforms industries","max_length":100}' | python -m json.tool
    echo ""
    
    echo "Done!"
}

# Run with: source this_file.sh && test_all
