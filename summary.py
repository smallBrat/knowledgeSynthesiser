import re
import torch
import gc
from transformers import AutoTokenizer, AutoModelForCausalLM
from memory_utils import clear_gpu_cache, enable_cuda_optimization, log_gpu_memory

# Global model and tokenizer - loaded once at startup for reuse
_model = None
_tokenizer = None
_device = None

# Enable CUDA optimization at module load
enable_cuda_optimization()


def initialize_model() -> tuple:
    """
    Initialize and load the model and tokenizer once at startup.
    Uses accelerate for efficient device management.
    
    Returns:
        Tuple of (model, tokenizer, device)
    """
    global _model, _tokenizer, _device
    
    if _model is not None and _tokenizer is not None:
        return _model, _tokenizer, _device
    
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    
    # Clear GPU cache before loading
    clear_gpu_cache()
    log_gpu_memory()
    
    print(f"Loading model on {_device}...")
    _tokenizer = AutoTokenizer.from_pretrained(model_name)
    _model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if _device == "cuda" else torch.float32,
        device_map="auto",  # Accelerate automatic device placement
        load_in_8bit=False,  # Use native float16 instead of 8bit for better performance
    )
    
    # Performance optimization: set model to evaluation mode
    _model.eval()
    
    # Disable gradients
    for param in _model.parameters():
        param.requires_grad = False
    
    log_gpu_memory()
    
    return _model, _tokenizer, _device


def read_transcript(transcript_file: str = "transcript.txt") -> str:
    """
    Read transcript file and remove timestamps.
    
    Args:
        transcript_file: Path to the transcript file
        
    Returns:
        Clean transcript text without timestamps
    """
    with open(transcript_file, "r", encoding="utf-8") as f:
        lines = f.readlines()
    
    # Remove timestamps from each line: [HH:MM:SS → HH:MM:SS] text
    clean_lines = []
    for line in lines:
        # Remove timestamp pattern
        clean_text = re.sub(r"\[\d{2}:\d{2}:\d{2} → \d{2}:\d{2}:\d{2}\]\s*", "", line)
        if clean_text.strip():
            clean_lines.append(clean_text.strip())
    
    return " ".join(clean_lines)


def chunk_by_tokens(text: str, tokenizer, max_tokens: int = 512) -> list[str]:
    """
    Chunk text by token count for optimal LLM processing.
    More accurate than character-based chunking. Reduced to 512 tokens to save memory.
    
    Args:
        text: The text to chunk
        tokenizer: The tokenizer to use for token counting
        max_tokens: Maximum tokens per chunk (reduced from 768 to 512 for memory efficiency)
        
    Returns:
        List of text chunks
    """
    # Split into sentences for coherent chunking
    sentences = text.split(". ")
    chunks = []
    current_chunk = ""
    current_token_count = 0
    
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        
        # Count tokens in this sentence
        sentence_tokens = len(tokenizer.encode(sentence))
        
        # If adding this sentence exceeds limit, start new chunk
        if current_token_count + sentence_tokens > max_tokens and current_chunk:
            chunks.append(current_chunk.strip())
            current_chunk = sentence + ". "
            current_token_count = sentence_tokens
        else:
            current_chunk += sentence + ". "
            current_token_count += sentence_tokens
    
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    return chunks


def unload_model():
    """Unload model from GPU to free memory"""
    global _model, _tokenizer, _device
    
    if _model is not None:
        _model.to('cpu')
        del _model
        _model = None
    
    if _tokenizer is not None:
        del _tokenizer
        _tokenizer = None
    
    clear_gpu_cache()
    log_gpu_memory()


def remove_hashtags(text: str) -> str:
    """
    Remove hashtags from text while preserving other formatting.
    Safely handles edge cases like # in code or math notation.
    
    Args:
        text: The text to process
        
    Returns:
        Text with hashtags removed
    """
    # Remove hashtags: # followed by word characters (letter + alphanumeric)
    # Pattern: #[a-zA-Z]\w* matches #Word, #CNN, #DeepLearning etc.
    # Avoids removing isolated # or #123 (math/code contexts)
    import re
    text = re.sub(r'#[a-zA-Z]\w*', '', text)
    # Clean up multiple spaces that may result from removal
    text = re.sub(r' +', ' ', text)
    return text.strip()


def generate_summary(transcript_text: str, model, tokenizer, device, max_tokens: int = 300) -> str:
    """
    Generate a summary using the pre-loaded model with inference_mode.
    Optimized for speed with minimal token generation.
    
    Args:
        transcript_text: The text to summarize
        model: Pre-loaded model instance
        tokenizer: Pre-loaded tokenizer instance
        device: Device to use (cuda or cpu)
        max_tokens: Maximum tokens to generate (reduced for chunks)
        
    Returns:
        Generated summary
    """
    # Prepare the prompt
    prompt = f"""Please provide a concise, well-structured summary of the following text.

Instructions:
- Capture key concepts, examples, and explanations
- Organize main points clearly
- Use bullet points where appropriate
- Use ### for section headings (plain Markdown, no hashtag prefixes)
- Do NOT use hashtags or social-media-style formatting
- Do NOT hallucinate information not present in the text

Text:
{transcript_text}

Summary:"""
    
    # Tokenize input
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    # Performance optimization: use inference_mode to disable gradients
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=0.2,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    # Decode output
    summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract only the summary part (after "Summary:")
    if "Summary:" in summary:
        summary = summary.split("Summary:")[-1].strip()
    
    return summary


def summarize_long_transcript(transcript_text: str, model, tokenizer, device) -> str:
    """
    Summarize long transcripts efficiently using token-based chunking.
    Reuses the same model instance for all chunks.
    
    Args:
        transcript_text: The full transcript text
        model: Pre-loaded model instance
        tokenizer: Pre-loaded tokenizer instance
        device: Device to use
        
    Returns:
        Combined summary
    """
    # Use token-based chunking for accuracy (512-768 tokens per chunk)
    chunks = chunk_by_tokens(transcript_text, tokenizer, max_tokens=768)
    
    if len(chunks) == 1:
        # Single chunk - summarize directly with full token budget
        print("Generating summary...")
        summary = generate_summary(chunks[0], model, tokenizer, device, max_tokens=1500)
        # Post-processing: remove any remaining hashtags
        summary = remove_hashtags(summary)
        return summary
    else:
        # Multiple chunks - summarize each with reduced tokens, then final summary with full budget
        print(f"Processing {len(chunks)} chunks...")
        chunk_summaries = []
        
        for i, chunk in enumerate(chunks, 1):
            print(f"  Summarizing chunk {i}/{len(chunks)}...")
            # Reduced tokens for chunk summaries (faster)
            chunk_summary = generate_summary(chunk, model, tokenizer, device, max_tokens=400)
            chunk_summaries.append(chunk_summary)
        
        # Combine all chunk summaries
        combined_text = "\n\n".join(chunk_summaries)
        
        # Final summary with larger token budget (full context)
        print("Creating final consolidated summary...")
        final_summary = generate_summary(combined_text, model, tokenizer, device, max_tokens=1500)
        # Post-processing: remove any remaining hashtags from final summary
        final_summary = remove_hashtags(final_summary)
        
        return final_summary


def read_summary(summary_file: str = "summary.txt") -> str:
    """
    Read summary from file.
    
    Args:
        summary_file: Path to the summary file
        
    Returns:
        Summary text
        
    Raises:
        ValueError: If file does not exist or is empty
    """
    import os
    
    if not os.path.exists(summary_file):
        raise ValueError(f"{summary_file} not found. Generate summary first.")
    
    with open(summary_file, "r", encoding="utf-8") as f:
        content = f.read().strip()
    
    if not content:
        raise ValueError(f"{summary_file} is empty.")
    
    return content


def save_summary(summary_text: str, output_file: str = "summary.txt") -> None:
    """
    Save summary to file with UTF-8 encoding.
    
    Args:
        summary_text: The summary text to save
        output_file: Path to output file
    """
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(summary_text)


if __name__ == "__main__":
    # Initialize model once
    print("Initializing model and tokenizer...")
    model, tokenizer, device = initialize_model()
    
    # Read transcript
    print("Reading transcript...")
    transcript = read_transcript()
    print(f"Transcript loaded ({len(transcript)} characters)")
    
    # Generate summary (reuses same model instance)
    print("Generating detailed summary...")
    summary = summarize_long_transcript(transcript, model, tokenizer, device)
    
    # Save result
    print("Saving summary to summary.txt...")
    save_summary(summary)
    print("Done!")
    print("\n--- Summary Preview ---")
    print(summary[:500] + "...\n")
