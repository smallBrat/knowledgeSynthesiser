"""
Test Client for Lecture Flashcard API

Run comprehensive tests against local/cloud server:
  - Health checks
  - Endpoint connectivity
  - Request/response validation
  - Performance benchmarking
  - Error handling

Usage:
  python test_client.py --url http://localhost:8000
  python test_client.py --url https://your-api.litserve.ai
"""

import httpx
import json
import time
import asyncio
from typing import Optional, Dict, Any
from pathlib import Path
import argparse


class LectureAPIClient:
    """Test client for Lecture Flashcard API"""
    
    def __init__(self, base_url: str = "http://localhost:8000", timeout: int = 600):
        """Initialize client"""
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        self.client = httpx.Client(timeout=timeout)
        self.async_client = httpx.AsyncClient(timeout=timeout)
        self.results = []
    
    def _make_request(self, method: str, endpoint: str, data: Optional[Dict] = None) -> Dict[str, Any]:
        """Make HTTP request and return response"""
        url = f"{self.base_url}{endpoint}"
        
        try:
            if method == "GET":
                response = self.client.get(url)
            elif method == "POST":
                response = self.client.post(url, json=data)
            else:
                raise ValueError(f"Unsupported method: {method}")
            
            response.raise_for_status()
            return {
                "success": True,
                "status_code": response.status_code,
                "data": response.json()
            }
        
        except httpx.ConnectError:
            return {
                "success": False,
                "error": f"Connection error: cannot reach {url}",
                "status_code": 0
            }
        except httpx.HTTPStatusError as e:
            return {
                "success": False,
                "error": f"HTTP {e.response.status_code}: {e.response.text}",
                "status_code": e.response.status_code
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "status_code": 0
            }
    
    def test_health(self) -> bool:
        """Test /health endpoint"""
        print("\n" + "="*70)
        print("TEST: Health Check")
        print("="*70)
        
        result = self._make_request("GET", "/health")
        
        if result["success"]:
            print(f"✓ Server is healthy")
            data = result["data"]
            print(f"  Status: {data.get('status')}")
            print(f"  Device: {data.get('device')}")
            print(f"  Models loaded: {json.dumps(data.get('models_loaded'), indent=4)}")
            return True
        else:
            print(f"✗ Health check failed: {result['error']}")
            return False
    
    def test_transcribe(self, youtube_url: str = "https://www.youtube.com/watch?v=aqUlHZDwDKo") -> bool:
        """Test /transcribe endpoint"""
        print("\n" + "="*70)
        print("TEST: Transcription (YouTube)")
        print("="*70)
        print(f"URL: {youtube_url}")
        
        payload = {
            "url": youtube_url,
            "language": "auto"
        }
        
        print(f"Sending request...")
        start = time.time()
        result = self._make_request("POST", "/transcribe", payload)
        elapsed = time.time() - start
        
        if result["success"]:
            data = result["data"]
            if data.get("success"):
                transcript = data.get("transcript", "")
                print(f"✓ Transcription successful (took {elapsed:.1f}s)")
                print(f"  Transcript length: {len(transcript)} chars")
                print(f"  Language: {data.get('language')}")
                print(f"  Saved to: {data.get('saved_to')}")
                print(f"  Preview: {transcript[:200]}...")
                return True
            else:
                print(f"✗ Transcription failed: {data.get('error')}")
                return False
        else:
            print(f"✗ Request failed: {result['error']}")
            return False
    
    def test_summarize(self, text: Optional[str] = None) -> bool:
        """Test /summarize endpoint"""
        print("\n" + "="*70)
        print("TEST: Summarization")
        print("="*70)
        
        if text is None:
            text = """
            Transformers are deep learning models that use self-attention mechanisms to process 
            sequential data. Unlike RNNs, they can process entire sequences in parallel, making 
            them much faster to train. The attention mechanism allows each position in the sequence 
            to directly attend to all other positions, capturing long-range dependencies efficiently.
            Transformers consist of encoder and decoder stacks, where each layer has multi-head 
            self-attention and feed-forward networks. The model is pre-trained on large corpora 
            and fine-tuned for specific downstream tasks. BERT and GPT are popular transformer-based 
            models. Transformers have become the foundation of modern NLP systems.
            """
        
        payload = {
            "text": text,
            "max_length": 200
        }
        
        print(f"Input text length: {len(text)} chars")
        print(f"Sending request...")
        start = time.time()
        result = self._make_request("POST", "/summarize", payload)
        elapsed = time.time() - start
        
        if result["success"]:
            data = result["data"]
            if data.get("success"):
                summary = data.get("summary", "")
                print(f"✓ Summarization successful (took {elapsed:.1f}s)")
                print(f"  Summary length: {len(summary)} chars")
                print(f"  Compression ratio: {len(text)/len(summary):.1f}x")
                print(f"  Summary: {summary[:300]}...")
                return True
            else:
                print(f"✗ Summarization failed: {data.get('error')}")
                return False
        else:
            print(f"✗ Request failed: {result['error']}")
            return False
    
    def test_flashcards(self, text: Optional[str] = None, num_cards: int = 5) -> bool:
        """Test /flashcards endpoint"""
        print("\n" + "="*70)
        print("TEST: Flashcard Generation")
        print("="*70)
        
        if text is None:
            text = """
            Machine learning is a subset of artificial intelligence that focuses on algorithms 
            and statistical models to learn patterns from data. Supervised learning uses labeled 
            data to train models, while unsupervised learning finds patterns in unlabeled data.
            Common algorithms include linear regression, logistic regression, decision trees, 
            random forests, and neural networks. The model accuracy is measured using metrics like 
            precision, recall, F1-score, and AUC-ROC. Overfitting occurs when a model memorizes 
            training data rather than learning generalizable patterns.
            """
        
        payload = {
            "text": text,
            "num_cards": num_cards
        }
        
        print(f"Input text length: {len(text)} chars")
        print(f"Requested flashcards: {num_cards}")
        print(f"Sending request...")
        start = time.time()
        result = self._make_request("POST", "/flashcards", payload)
        elapsed = time.time() - start
        
        if result["success"]:
            data = result["data"]
            if data.get("success"):
                flashcards = data.get("flashcards", {})
                cards = flashcards.get("flashcards", [])
                print(f"✓ Flashcard generation successful (took {elapsed:.1f}s)")
                print(f"  Topic: {flashcards.get('topic')}")
                print(f"  Cards generated: {len(cards)}")
                
                for i, card in enumerate(cards[:3], 1):
                    print(f"\n  Card {i}:")
                    print(f"    Q: {card.get('question')}")
                    print(f"    A: {card.get('answer')}")
                
                if len(cards) > 3:
                    print(f"  ... and {len(cards)-3} more cards")
                
                return True
            else:
                print(f"✗ Flashcard generation failed: {data.get('error')}")
                return False
        else:
            print(f"✗ Request failed: {result['error']}")
            return False
    
    def test_mindmap(self, text: Optional[str] = None) -> bool:
        """Test /mindmap endpoint"""
        print("\n" + "="*70)
        print("TEST: Mindmap Generation")
        print("="*70)
        
        if text is None:
            text = """
            Deep learning uses neural networks with multiple layers. Convolutional Neural Networks (CNNs)
            are used for image processing with convolutional layers for feature extraction. 
            Recurrent Neural Networks (RNNs) process sequential data like text and time series.
            Long Short-Term Memory (LSTM) networks solve vanishing gradient problems.
            Transformer models use self-attention mechanisms for parallel processing.
            """
        
        payload = {
            "text": text
        }
        
        print(f"Input text length: {len(text)} chars")
        print(f"Sending request...")
        start = time.time()
        result = self._make_request("POST", "/mindmap", payload)
        elapsed = time.time() - start
        
        if result["success"]:
            data = result["data"]
            if data.get("success"):
                mindmap = data.get("mindmap", {})
                print(f"✓ Mindmap generation successful (took {elapsed:.1f}s)")
                print(f"  Root topic: {mindmap.get('name')}")
                
                def print_tree(node, depth=1):
                    children = node.get('children', [])
                    print(f"{'  ' * depth}├─ {node.get('name')}")
                    for child in children[:3]:
                        print_tree(child, depth + 1)
                    if len(children) > 3:
                        print(f"{'  ' * (depth+1)}└─ ... and {len(children)-3} more")
                
                print_tree(mindmap)
                return True
            else:
                print(f"✗ Mindmap generation failed: {data.get('error')}")
                return False
        else:
            print(f"✗ Request failed: {result['error']}")
            return False
    
    def test_rag_query(self, query: str = "What are transformers?") -> bool:
        """Test /rag_query endpoint"""
        print("\n" + "="*70)
        print("TEST: RAG Query")
        print("="*70)
        print(f"Query: {query}")
        
        payload = {
            "query": query,
            "top_k": 3
        }
        
        print(f"Sending request...")
        start = time.time()
        result = self._make_request("POST", "/rag_query", payload)
        elapsed = time.time() - start
        
        if result["success"]:
            data = result["data"]
            if data.get("success"):
                print(f"✓ RAG query successful (took {elapsed:.1f}s)")
                print(f"  Context chunks: {data.get('context_chunks')}")
                print(f"\n  Answer: {data.get('answer', '')[:300]}...")
                return True
            else:
                print(f"✗ Query failed: {data.get('error')}")
                return False
        else:
            print(f"✗ Request failed: {result['error']}")
            return False
    
    def test_chat(self, message: str = "What is machine learning?") -> bool:
        """Test /chat endpoint"""
        print("\n" + "="*70)
        print("TEST: Chat (Stateful)")
        print("="*70)
        print(f"Message: {message}")
        
        payload = {
            "message": message,
            "session_id": "test_session"
        }
        
        print(f"Sending request...")
        start = time.time()
        result = self._make_request("POST", "/chat", payload)
        elapsed = time.time() - start
        
        if result["success"]:
            data = result["data"]
            if data.get("success"):
                print(f"✓ Chat successful (took {elapsed:.1f}s)")
                print(f"  Session ID: {data.get('session_id')}")
                print(f"  Turn: {data.get('turn')}")
                print(f"  Reply: {data.get('reply', '')[:300]}...")
                return True
            else:
                print(f"✗ Chat failed: {data.get('error')}")
                return False
        else:
            print(f"✗ Request failed: {result['error']}")
            return False
    
    def run_all_tests(self) -> Dict[str, bool]:
        """Run all tests"""
        print("\n" + "#"*70)
        print("# LECTURE FLASHCARD API - TEST SUITE")
        print("#"*70)
        
        results = {
            "health": self.test_health(),
            "summarize": self.test_summarize(),
            "flashcards": self.test_flashcards(),
            "mindmap": self.test_mindmap(),
            "rag_query": self.test_rag_query(),
            "chat": self.test_chat(),
        }
        
        # Summary
        print("\n" + "="*70)
        print("TEST SUMMARY")
        print("="*70)
        
        for test, passed in results.items():
            status = "✓ PASS" if passed else "✗ FAIL"
            print(f"{status}: {test}")
        
        total = len(results)
        passed = sum(results.values())
        print(f"\nTotal: {passed}/{total} tests passed")
        
        return results
    
    def cleanup(self):
        """Close connections"""
        self.client.close()
        asyncio.run(self.async_client.aclose())


def main():
    """Main test runner"""
    parser = argparse.ArgumentParser(description="Test Lecture Flashcard API")
    parser.add_argument("--url", default="http://localhost:8000", help="API base URL")
    parser.add_argument("--test", choices=["all", "health", "summarize", "flashcards", "mindmap", "rag", "chat"], 
                       default="all", help="Which test to run")
    parser.add_argument("--timeout", type=int, default=600, help="Request timeout in seconds")
    
    args = parser.parse_args()
    
    client = LectureAPIClient(base_url=args.url, timeout=args.timeout)
    
    try:
        if args.test == "all":
            results = client.run_all_tests()
        elif args.test == "health":
            client.test_health()
        elif args.test == "summarize":
            client.test_summarize()
        elif args.test == "flashcards":
            client.test_flashcards()
        elif args.test == "mindmap":
            client.test_mindmap()
        elif args.test == "rag":
            client.test_rag_query()
        elif args.test == "chat":
            client.test_chat()
    
    finally:
        client.cleanup()


if __name__ == "__main__":
    main()
