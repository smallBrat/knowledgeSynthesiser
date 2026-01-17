import os
import json
import torch
import numpy as np
from typing import List, Tuple
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM

class RAGChatSystem:
    """Local Retrieval-Augmented Generation chat system."""
    
    def __init__(self, top_k: int = 4):
        """
        Initialize the RAG system with embedding and LLM models.
        
        Args:
            top_k: Number of top relevant chunks to retrieve
        """
        self.top_k = top_k
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        print(f"Initializing RAG system on {self.device}...")
        
        # Load embedding model
        print("Loading embedding model...")
        self.embedding_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        self.embedding_model.to(self.device)
        
        # Load LLM for generation
        print("Loading language model...")
        self.tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-1.5B-Instruct')
        self.llm = AutoModelForCausalLM.from_pretrained(
            'Qwen/Qwen2.5-1.5B-Instruct',
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None
        )
        
        if self.device == "cpu":
            self.llm.to(self.device)
        
        self.llm.eval()
        
        # Initialize vector store
        self.chunks = []
        self.embeddings = None
        
        print("Models loaded successfully.\n")
    
    def load_knowledge(self) -> List[str]:
        """
        Load knowledge from available files (summary.txt, flashcards.json).
        
        Returns:
            List of text content from all available sources
        """
        knowledge_texts = []
        
        # Load summary.txt
        if os.path.exists('summary.txt'):
            try:
                with open('summary.txt', 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                    if content:
                        knowledge_texts.append(content)
                        print("Loaded summary.txt")
            except Exception as e:
                print(f"Error loading summary.txt: {str(e)}")
        
        # Load flashcards.json
        if os.path.exists('flashcards.json'):
            try:
                with open('flashcards.json', 'r', encoding='utf-8') as f:
                    flashcards = json.load(f)
                    
                    # Extract text from flashcards
                    if isinstance(flashcards, list):
                        for card in flashcards:
                            if isinstance(card, dict):
                                # Combine question and answer
                                q = card.get('question', '').strip()
                                a = card.get('answer', '').strip()
                                if q and a:
                                    knowledge_texts.append(f"{q} {a}")
                    
                    print("Loaded flashcards.json")
            except Exception as e:
                print(f"Error loading flashcards.json: {str(e)}")
        
        if not knowledge_texts:
            print("Warning: No knowledge sources found.")
        
        return knowledge_texts
    
    def chunk_text(self, text: str, chunk_size: int = 400) -> List[str]:
        """
        Split text into semantic chunks of approximately chunk_size characters.
        
        Args:
            text: Text to chunk
            chunk_size: Target size for each chunk (300-500 chars)
        
        Returns:
            List of text chunks
        """
        # Split by sentences (approximation)
        sentences = text.replace('\n', ' ').split('. ')
        
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            # Add period back if it was removed
            if not sentence.endswith('.'):
                sentence += '.'
            
            # Check if adding this sentence exceeds chunk size
            if len(current_chunk) + len(sentence) + 1 <= chunk_size:
                current_chunk += " " + sentence if current_chunk else sentence
            else:
                # Save current chunk and start new one
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence
        
        # Add remaining chunk
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def build_vector_store(self, chunks: List[str]) -> None:
        """
        Build vector store by embedding all chunks.
        
        Args:
            chunks: List of text chunks to embed
        """
        if not chunks:
            print("No chunks to embed.")
            return
        
        self.chunks = chunks
        
        print(f"Embedding {len(chunks)} chunks...")
        
        # Embed all chunks at once
        with torch.no_grad():
            self.embeddings = self.embedding_model.encode(
                chunks,
                convert_to_tensor=True,
                show_progress_bar=False
            )
        
        print(f"Vector store built with {len(chunks)} chunks.\n")
    
    def retrieve_context(self, question: str) -> List[str]:
        """
        Retrieve top-k relevant chunks for the given question.
        
        Args:
            question: User's question
        
        Returns:
            List of relevant text chunks
        """
        if self.embeddings is None or len(self.chunks) == 0:
            return []
        
        # Embed the question
        with torch.no_grad():
            query_embedding = self.embedding_model.encode(
                question,
                convert_to_tensor=True,
                show_progress_bar=False
            )
        
        # Compute cosine similarity
        similarities = torch.nn.functional.cosine_similarity(
            query_embedding.unsqueeze(0),
            self.embeddings
        )
        
        # Get top-k indices
        top_k = min(self.top_k, len(self.chunks))
        top_indices = torch.topk(similarities, k=top_k).indices
        
        # Return top chunks
        relevant_chunks = [self.chunks[idx] for idx in top_indices.cpu().numpy()]
        
        return relevant_chunks
    
    def generate_answer(self, question: str, context: List[str]) -> str:
        """
        Generate answer using retrieved context and LLM.
        
        Args:
            question: User's question
            context: List of relevant context chunks
        
        Returns:
            Generated answer
        """
        # Construct prompt according to specification
        context_text = "\n".join(context) if context else "No relevant information found."
        
        prompt = f"""You are an AI tutor.

Use ONLY the following context to answer the question.
If the answer is not contained in the context, say:
"The provided materials do not contain this information."

Context:
{context_text}

Question:
{question}

Answer:"""
        
        # Tokenize input
        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        inputs = self.tokenizer([text], return_tensors="pt").to(self.device)
        
        # Generate response
        with torch.no_grad():
            outputs = self.llm.generate(
                **inputs,
                max_new_tokens=300,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode and extract answer
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract only the answer part (after "Answer:")
        if "Answer:" in generated_text:
            answer = generated_text.split("Answer:")[-1].strip()
        else:
            answer = generated_text.strip()
        
        # Remove markdown, emojis, hashtags
        answer = self._clean_answer(answer)
        
        return answer
    
    def _clean_answer(self, answer: str) -> str:
        """
        Clean answer by removing markdown, emojis, hashtags.
        
        Args:
            answer: Raw answer text
        
        Returns:
            Cleaned answer
        """
        # Remove markdown formatting
        answer = answer.replace('**', '').replace('__', '').replace('*', '').replace('_', '')
        answer = answer.replace('`', '')
        
        # Remove hashtags
        words = answer.split()
        words = [w for w in words if not w.startswith('#')]
        answer = ' '.join(words)
        
        # Remove common emoji patterns (basic filtering)
        # This is a simple approach; for comprehensive emoji removal, use emoji library
        answer = ''.join(char for char in answer if ord(char) < 0x1F600 or ord(char) > 0x1F64F)
        
        return answer.strip()
    
    def initialize(self) -> bool:
        """
        Initialize the knowledge base by loading and indexing content.
        
        Returns:
            True if initialization successful, False otherwise
        """
        # Load knowledge from files
        knowledge_texts = self.load_knowledge()
        
        if not knowledge_texts:
            print("Error: No knowledge base found. Please ensure summary.txt or flashcards.json exists.")
            return False
        
        # Chunk all texts
        all_chunks = []
        for text in knowledge_texts:
            chunks = self.chunk_text(text)
            all_chunks.extend(chunks)
        
        if not all_chunks:
            print("Error: No chunks generated from knowledge base.")
            return False
        
        # Build vector store
        self.build_vector_store(all_chunks)
        
        return True
    
    def chat_loop(self) -> None:
        """Run the interactive chat loop."""
        print("RAG Chat System Ready!")
        print("Type 'exit' to quit.\n")
        
        while True:
            try:
                # Get user input
                question = input("Question: ").strip()
                
                # Check for exit command
                if question.lower() in ['exit', 'quit', 'q']:
                    print("Goodbye!")
                    break
                
                # Handle empty or very short questions
                if len(question) < 3:
                    print("Please ask a more specific question.\n")
                    continue
                
                # Retrieve relevant context
                context = self.retrieve_context(question)
                
                if not context:
                    print("The provided materials do not contain this information.\n")
                    continue
                
                # Generate answer
                answer = self.generate_answer(question, context)
                
                # Print answer cleanly
                print(f"\n{answer}\n")
            
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                print(f"Error processing question: {str(e)}\n")


def main():
    """Main entry point for the RAG chat system."""
    try:
        # Initialize RAG system
        rag = RAGChatSystem(top_k=4)
        
        # Load and index knowledge base
        if not rag.initialize():
            return
        
        # Start chat loop
        rag.chat_loop()
    
    except Exception as e:
        print(f"Fatal error: {str(e)}")


if __name__ == "__main__":
    main()
