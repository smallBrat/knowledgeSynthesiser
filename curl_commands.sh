#!/bin/bash
# ============================================================================
# CURL Commands for Lecture Flashcard API (server_litserve.py)
# ============================================================================
# Host: localhost:8000
# Base URL: http://localhost:8000
# ============================================================================

API_URL="http://localhost:8000"

echo "📚 Lecture Flashcard API - cURL Command Reference"
echo "=================================================="
echo ""

# ============================================================================
# 1. ROOT ENDPOINT (GET)
# ============================================================================
echo "1️⃣  ROOT ENDPOINT - Get API Overview"
echo "   Method: GET"
echo "   Description: Returns welcome message with all available endpoints"
echo ""
echo "curl -X GET $API_URL/"
echo ""
curl -s -X GET "$API_URL/" | head -20
echo ""
echo "---"
echo ""

# ============================================================================
# 2. HEALTH CHECK (GET)
# ============================================================================
echo "2️⃣  HEALTH CHECK - Server Status"
echo "   Method: GET"
echo "   Description: Check server health and loaded models"
echo ""
echo "curl -X GET $API_URL/health"
echo ""
curl -s -X GET "$API_URL/health"
echo ""
echo "---"
echo ""

# ============================================================================
# 3. TRANSCRIBE - YouTube
# ============================================================================
echo "3️⃣  TRANSCRIBE - YouTube Video"
echo "   Method: POST"
echo "   Description: Transcribe YouTube video or audio file"
echo "   Required: url OR file_path"
echo "   Optional: language (default: 'auto')"
echo ""
echo "curl -X POST $API_URL/transcribe \\"
echo "  -H 'Content-Type: application/json' \\"
echo "  -d '{"
echo "    \"url\": \"https://www.youtube.com/watch?v=XXXXXXXXXX\","
echo "    \"language\": \"en\""
echo "  }'"
echo ""
echo "Example with actual URL:"
echo "curl -X POST $API_URL/transcribe \\"
echo "  -H 'Content-Type: application/json' \\"
echo "  -d '{\"url\": \"https://www.youtube.com/watch?v=kOkQ4T5WO9E\", \"language\": \"auto\"}'"
echo ""
echo "---"
echo ""

# ============================================================================
# 4. SUMMARIZE - Text
# ============================================================================
echo "4️⃣  SUMMARIZE - Generate Summary from Text"
echo "   Method: POST"
echo "   Description: Summarize input text"
echo "   Required: text"
echo "   Optional: max_length (default: 500)"
echo ""
echo "curl -X POST $API_URL/summarize \\"
echo "  -H 'Content-Type: application/json' \\"
echo "  -d '{"
echo "    \"text\": \"Your long text here...\","
echo "    \"max_length\": 500"
echo "  }'"
echo ""
echo "Example:"
cat > /tmp/summarize_payload.json << 'EOF'
{
  "text": "The artificial intelligence (AI) revolution has fundamentally transformed modern industries. Machine learning models can now process vast amounts of data and identify patterns that would be impossible for humans to detect manually. Deep learning architectures, inspired by biological neural networks, have enabled breakthroughs in computer vision, natural language processing, and speech recognition. Companies worldwide are investing billions in AI research and development to gain competitive advantages. However, challenges remain including data privacy concerns, algorithmic bias, computational resource requirements, and the need for interpretable models. Despite these hurdles, AI continues to advance rapidly and is expected to play an increasingly central role in society.",
  "max_length": 500
}
EOF
echo "curl -X POST $API_URL/summarize \\"
echo "  -H 'Content-Type: application/json' \\"
echo "  -d @/tmp/summarize_payload.json"
echo ""
echo "---"
echo ""

# ============================================================================
# 5. FLASHCARDS - Generate Flashcards
# ============================================================================
echo "5️⃣  FLASHCARDS - Generate Flashcards from Text"
echo "   Method: POST"
echo "   Description: Auto-generate flashcards from summary/text"
echo "   Required: text"
echo "   Optional: num_cards (default: 10)"
echo ""
echo "curl -X POST $API_URL/flashcards \\"
echo "  -H 'Content-Type: application/json' \\"
echo "  -d '{"
echo "    \"text\": \"Your summary text here...\","
echo "    \"num_cards\": 10"
echo "  }'"
echo ""
echo "Example:"
cat > /tmp/flashcards_payload.json << 'EOF'
{
  "text": "Machine learning is a subset of artificial intelligence that focuses on enabling computers to learn from data without being explicitly programmed. The main categories of machine learning include supervised learning, unsupervised learning, and reinforcement learning. Supervised learning uses labeled data to train models, while unsupervised learning finds patterns in unlabeled data. Reinforcement learning trains agents through rewards and punishments. Common algorithms include decision trees, random forests, support vector machines, and neural networks. Applications range from image recognition to natural language processing.",
  "num_cards": 5
}
EOF
echo "curl -X POST $API_URL/flashcards \\"
echo "  -H 'Content-Type: application/json' \\"
echo "  -d @/tmp/flashcards_payload.json"
echo ""
echo "---"
echo ""

# ============================================================================
# 6. MINDMAP - Generate Mindmap
# ============================================================================
echo "6️⃣  MINDMAP - Generate Hierarchical Mindmap"
echo "   Method: POST"
echo "   Description: Auto-generate structured mindmap (1-2 word root, 1-4 word nodes)"
echo "   Required: text"
echo ""
echo "curl -X POST $API_URL/mindmap \\"
echo "  -H 'Content-Type: application/json' \\"
echo "  -d '{"
echo "    \"text\": \"Your summary text here...\""
echo "  }'"
echo ""
echo "Example:"
cat > /tmp/mindmap_payload.json << 'EOF'
{
  "text": "Transformers are neural network architectures that use self-attention mechanisms to process sequential data. Unlike RNNs that process data sequentially, transformers process all tokens in parallel, making them more efficient for large datasets. The key innovation is the multi-head attention mechanism which allows the model to focus on different parts of the input simultaneously. Applications include natural language processing, machine translation, question answering, and image classification. Popular transformer models include BERT, GPT, and T5."
}
EOF
echo "curl -X POST $API_URL/mindmap \\"
echo "  -H 'Content-Type: application/json' \\"
echo "  -d @/tmp/mindmap_payload.json"
echo ""
echo "---"
echo ""

# ============================================================================
# 7. RAG_QUERY - Retrieval-Augmented Generation
# ============================================================================
echo "7️⃣  RAG_QUERY - Search Knowledge Base + Generate Answer"
echo "   Method: POST"
echo "   Description: Query knowledge base (summary.txt, flashcards.json, mindmap.json)"
echo "   Required: query"
echo "   Optional: top_k (default: 4), knowledge_sources (default: all)"
echo ""
echo "curl -X POST $API_URL/rag_query \\"
echo "  -H 'Content-Type: application/json' \\"
echo "  -d '{"
echo "    \"query\": \"Your question here?\","
echo "    \"top_k\": 4,"
echo "    \"knowledge_sources\": [\"summary.txt\", \"flashcards.json\"]"
echo "  }'"
echo ""
echo "Example:"
cat > /tmp/rag_payload.json << 'EOF'
{
  "query": "What are the main types of machine learning?",
  "top_k": 4,
  "knowledge_sources": ["summary.txt", "flashcards.json"]
}
EOF
echo "curl -X POST $API_URL/rag_query \\"
echo "  -H 'Content-Type: application/json' \\"
echo "  -d @/tmp/rag_payload.json"
echo ""
echo "---"
echo ""

# ============================================================================
# 8. CHAT - Stateful RAG Chat
# ============================================================================
echo "8️⃣  CHAT - Stateful Chat with Session Management"
echo "   Method: POST"
echo "   Description: Multi-turn conversation using knowledge base"
echo "   Required: message"
echo "   Optional: session_id (auto-generated if not provided)"
echo ""
echo "curl -X POST $API_URL/chat \\"
echo "  -H 'Content-Type: application/json' \\"
echo "  -d '{"
echo "    \"message\": \"Your question here?\","
echo "    \"session_id\": \"user_123\""
echo "  }'"
echo ""
echo "Example - First message:"
cat > /tmp/chat_payload1.json << 'EOF'
{
  "message": "What are transformers in AI?",
  "session_id": "user_123"
}
EOF
echo "curl -X POST $API_URL/chat \\"
echo "  -H 'Content-Type: application/json' \\"
echo "  -d @/tmp/chat_payload1.json"
echo ""
echo "Example - Follow-up message (same session):"
cat > /tmp/chat_payload2.json << 'EOF'
{
  "message": "Can you explain attention mechanisms?",
  "session_id": "user_123"
}
EOF
echo "curl -X POST $API_URL/chat \\"
echo "  -H 'Content-Type: application/json' \\"
echo "  -d @/tmp/chat_payload2.json"
echo ""
echo "---"
echo ""

# ============================================================================
# BATCH TESTING SCRIPT
# ============================================================================
echo "📋 BATCH TEST SCRIPT"
echo "===================="
echo ""
echo "#!/bin/bash"
echo "# Quick test of all endpoints"
echo ""
echo "API_URL=\"http://localhost:8000\""
echo ""
echo "# Test 1: Root"
echo "echo '1. Testing root endpoint...'"
echo "curl -s -X GET \$API_URL/ | head -10"
echo ""
echo "# Test 2: Health"
echo "echo '2. Testing health endpoint...'"
echo "curl -s -X GET \$API_URL/health"
echo ""
echo "# Test 3: Summarize"
echo "echo '3. Testing summarize endpoint...'"
echo "curl -s -X POST \$API_URL/summarize \\"
echo "  -H 'Content-Type: application/json' \\"
echo "  -d '{\"text\": \"Artificial intelligence is transforming industries...\", \"max_length\": 200}'"
echo ""
echo "# Test 4: Health after processing"
echo "echo '4. Checking health after summarize...'"
echo "curl -s -X GET \$API_URL/health"
echo ""
echo "---"
echo ""

# ============================================================================
# USEFUL TIPS
# ============================================================================
echo "💡 USEFUL TIPS"
echo "=============="
echo ""
echo "1. Format JSON output:"
echo "   curl ... | python -m json.tool"
echo "   or: curl ... | jq ."
echo ""
echo "2. Save response to file:"
echo "   curl -o response.json -X POST http://localhost:8000/summarize ..."
echo ""
echo "3. Show response headers:"
echo "   curl -i -X GET http://localhost:8000/health"
echo ""
echo "4. Verbose output (see all details):"
echo "   curl -v -X POST http://localhost:8000/summarize ..."
echo ""
echo "5. Test with file upload (for transcribe with local file):"
echo "   curl -X POST http://localhost:8000/transcribe \\"
echo "     -H 'Content-Type: application/json' \\"
echo "     -d '{\"file_path\": \"/path/to/audio.wav\"}'"
echo ""
echo "6. Run in background and redirect to log:"
echo "   python server_litserve.py > server.log 2>&1 &"
echo ""
echo "=================================================="
echo "API documentation: http://localhost:8000/docs"
echo "=================================================="
