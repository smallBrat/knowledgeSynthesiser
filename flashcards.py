import re
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from memory_utils import clear_gpu_cache, enable_cuda_optimization, log_gpu_memory

# Global model and tokenizer - loaded once for efficiency
_model = None
_tokenizer = None
_device = None

# Enable CUDA optimization at module load
enable_cuda_optimization()


def initialize_model() -> tuple:
    """
    Initialize and load the model and tokenizer once at startup.
    
    Returns:
        Tuple of (model, tokenizer, device)
    """
    global _model, _tokenizer, _device
    
    if _model is not None and _tokenizer is not None:
        return _model, _tokenizer, _device
    
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    
    clear_gpu_cache()
    log_gpu_memory()
    
    print(f"Loading model on {_device}...")
    _tokenizer = AutoTokenizer.from_pretrained(model_name)
    _model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if _device == "cuda" else torch.float32,
        device_map="auto"
    )
    
    _model.eval()
    
    # Disable gradients
    for param in _model.parameters():
        param.requires_grad = False
    
    log_gpu_memory()
    return _model, _tokenizer, _device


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


def read_summary(summary_file: str = "summary.txt") -> str:
    """
    Read summary from file.
    
    Args:
        summary_file: Path to the summary file
        
    Returns:
        Summary text
    """
    with open(summary_file, "r", encoding="utf-8") as f:
        return f.read()


def generate_flashcards(summary_text: str, model, tokenizer, device, retry: bool = False) -> dict:
    """
    Generate high-quality flashcards from summary text.
    Uses Qwen chat template for proper instruction following.
    Includes automatic retry on JSON parsing failure.
    
    Args:
        summary_text: The summary text to convert
        model: Pre-loaded model instance
        tokenizer: Pre-loaded tokenizer instance
        device: Device to use
        retry: Whether this is a retry attempt
        
    Returns:
        Flashcards as dictionary (JSON-compatible)
        
    Raises:
        ValueError: If JSON generation fails after retry
    """
    # System prompt with strict JSON-only instructions
    # Uses adaptive flashcard generation based on content richness
    system_prompt = """You are an expert educator that creates high-quality flashcards from educational content.

CRITICAL RULES:
- Return ONLY valid JSON - nothing else
- Start your response with { and end with }
- Do NOT repeat these instructions
- Do NOT include explanations, markdown, hashtags, or emojis
- Do NOT output any text before or after the JSON

JSON SCHEMA:
{
  "topic": "Short topic name",
  "flashcards": [
    {
      "id": "fc_1",
      "question": "Clear question here?",
      "answer": "Direct answer here."
    }
  ]
}

FLASHCARD QUALITY RULES:
- Each flashcard must ask ONE clear question
- Each answer must be concise but complete
- Base all content strictly on the provided summary
- Avoid opinions, fluff, or meta commentary
- Generate AS MANY flashcards as the content supports (minimum 3)
- Each flashcard should test understanding of a key idea
- NO duplicated or near-duplicate questions
- NO hashtags, emojis, or markdown in the JSON values

CONSTRAINTS:
- topic: 1-3 words max (e.g., "Transformers", "Neural Networks")
- question: Clear, specific question ending with ?
- answer: Factual, direct answer (1-3 sentences max)
- id: Sequential format (fc_1, fc_2, fc_3, etc.)"""

    # Add retry instruction if this is a retry attempt
    if retry:
        system_prompt += "\n\nIMPORTANT: Your previous output was invalid JSON. Return ONLY valid JSON. Do not repeat instructions."
    
    # User message contains the actual summary to process
    user_message = f"Generate flashcards from the following summary:\n\n{summary_text}"
    
    # Use Qwen chat template (prevents prompt echo)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message}
    ]
    
    # Apply chat template with generation prompt
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    # Tokenize input
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    # Generate with strict stopping rules and low temperature
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=2000,  # More tokens for multiple flashcards
            temperature=0.15,  # Low for deterministic, factual output
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.1
        )
    
    # Decode output (skip prompt tokens for clean output)
    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    
    try:
        # Robust JSON extraction (handles extra text)
        json_str = extract_json(response)
        
        # Parse JSON
        flashcards_data = json.loads(json_str)
        
        # Immediate structure validation
        validate_json_structure(flashcards_data)
        
        return flashcards_data
        
    except (json.JSONDecodeError, ValueError) as e:
        # Single retry on failure
        if not retry:
            print(f"Warning: First attempt failed ({e}). Retrying...")
            return generate_flashcards(summary_text, model, tokenizer, device, retry=True)
        else:
            # Retry failed - provide clear error
            raise ValueError(
                f"Failed to generate valid JSON after retry.\n"
                f"Error: {e}\n"
                f"Response preview: {response[:300]}..."
            )


def extract_json(text: str) -> str:
    """
    Robust JSON extraction from model response text.
    Handles extra text, markdown, and comments.
    
    Args:
        text: The response text
        
    Returns:
        Valid JSON string
        
    Raises:
        ValueError: If no valid JSON object found
    """
    # Find first { and last } to extract JSON object
    start_idx = text.find('{')
    if start_idx == -1:
        raise ValueError("No JSON object found in response (missing opening brace)")
    
    # Find matching closing brace
    end_idx = text.rfind('}')
    if end_idx == -1 or end_idx < start_idx:
        raise ValueError("No valid JSON object found (missing or mismatched closing brace)")
    
    # Extract substring
    json_str = text[start_idx:end_idx+1]
    
    # Clean up common issues
    # Remove markdown code fences if present
    json_str = json_str.replace('```json', '').replace('```', '')
    # Remove trailing commas before closing braces/brackets (common LLM mistake)
    json_str = re.sub(r',\s*}', '}', json_str)
    json_str = re.sub(r',\s*]', ']', json_str)
    
    return json_str.strip()


def validate_json_structure(flashcards_data: dict) -> None:
    """
    Validate basic JSON structure immediately after parsing.
    Fast-fail validation to catch malformed output.
    
    Args:
        flashcards_data: The flashcards dictionary
        
    Raises:
        ValueError: If basic structure is invalid
    """
    if not isinstance(flashcards_data, dict):
        raise ValueError("Flashcards data must be a dictionary")
    
    if "topic" not in flashcards_data:
        raise ValueError("Missing required 'topic' key")
    
    if "flashcards" not in flashcards_data:
        raise ValueError("Missing required 'flashcards' key")
    
    if not isinstance(flashcards_data["flashcards"], list):
        raise ValueError("'flashcards' must be a list")
    
    if len(flashcards_data["flashcards"]) == 0:
        raise ValueError("'flashcards' list cannot be empty")


def validate_flashcards(flashcards_data: dict) -> None:
    """
    Validate flashcards structure and quality with adaptive constraints.
    Uses soft warnings instead of hard failures for counts.
    
    Args:
        flashcards_data: The flashcards dictionary
        
    Raises:
        ValueError: If structural validation fails
    """
    # Validate topic
    topic = flashcards_data.get("topic", "")
    if not topic or len(topic.strip()) == 0:
        raise ValueError("Topic cannot be empty")
    
    topic_words = len(topic.split())
    if topic_words > 3:
        print(f"Note: Topic is {topic_words} words. Consider shortening for clarity.")
    
    # Validate flashcards list
    flashcards = flashcards_data.get("flashcards", [])
    
    # Minimum: must have at least 3 flashcards
    if len(flashcards) < 3:
        raise ValueError(f"Must have at least 3 flashcards, got {len(flashcards)}")
    
    # Soft constraint: warn about low flashcard count (don't fail)
    if len(flashcards) < 5:
        print(f"Note: Generated {len(flashcards)} flashcards. This is valid but may indicate limited content.")
    
    # Validate each flashcard structure
    seen_questions = set()
    for i, card in enumerate(flashcards):
        card_num = i + 1
        
        # Check required fields
        if "id" not in card:
            raise ValueError(f"Flashcard {card_num} missing required 'id' field")
        if "question" not in card:
            raise ValueError(f"Flashcard {card_num} missing required 'question' field")
        if "answer" not in card:
            raise ValueError(f"Flashcard {card_num} missing required 'answer' field")
        
        question = card["question"].strip()
        answer = card["answer"].strip()
        
        # Check non-empty
        if not question:
            raise ValueError(f"Flashcard {card_num} has empty question")
        if not answer:
            raise ValueError(f"Flashcard {card_num} has empty answer")
        
        # Check for duplicates (case-insensitive)
        question_lower = question.lower()
        if question_lower in seen_questions:
            raise ValueError(f"Flashcard {card_num} has duplicate question: '{question}'")
        seen_questions.add(question_lower)
        
        # Soft quality checks (warnings only)
        if not question.endswith('?'):
            print(f"Note: Flashcard {card_num} question doesn't end with '?': '{question}'")
        
        if '#' in question or '#' in answer:
            print(f"Warning: Flashcard {card_num} contains hashtags. Consider removing.")


def remove_forbidden_content(flashcards_data: dict) -> dict:
    """
    Post-process flashcards to remove hashtags and other forbidden content.
    Ensures frontend-safe output.
    
    Args:
        flashcards_data: The flashcards dictionary
        
    Returns:
        Cleaned flashcards data
    """
    def clean_text(text: str) -> str:
        # Remove hashtags
        text = re.sub(r'#[a-zA-Z]\w*', '', text)
        # Remove emojis (basic pattern)
        text = re.sub(r'[^\w\s\?\.\,\!\-\:\;\(\)\[\]\"\']+', '', text)
        # Clean up multiple spaces
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    # Clean topic
    flashcards_data["topic"] = clean_text(flashcards_data["topic"])
    
    # Clean each flashcard
    for card in flashcards_data["flashcards"]:
        card["question"] = clean_text(card["question"])
        card["answer"] = clean_text(card["answer"])
    
    return flashcards_data


def save_flashcards(flashcards_data: dict, output_file: str = "flashcards.json") -> None:
    """
    Save flashcards to JSON file.
    
    Args:
        flashcards_data: The flashcards dictionary
        output_file: Path to output file
    """
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(flashcards_data, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    # Initialize model once
    print("Initializing model...")
    model, tokenizer, device = initialize_model()
    
    # Read summary
    print("Reading summary...")
    summary = read_summary()
    print(f"Summary loaded ({len(summary)} characters)")
    
    # Generate flashcards with automatic retry
    print("Generating flashcards...")
    try:
        flashcards_data = generate_flashcards(summary, model, tokenizer, device)
        
        # Validate detailed constraints
        print("Validating flashcards...")
        validate_flashcards(flashcards_data)
        
        # Clean forbidden content
        flashcards_data = remove_forbidden_content(flashcards_data)
        
        # Save to file
        output_file = "flashcards.json"
        print(f"Saving flashcards to {output_file}...")
        save_flashcards(flashcards_data, output_file)
        
        num_cards = len(flashcards_data["flashcards"])
        print(f"✓ Success! Generated {num_cards} flashcards for topic: '{flashcards_data['topic']}'")
        
        # Display sample
        print("\n--- Sample Flashcard ---")
        if num_cards > 0:
            sample = flashcards_data["flashcards"][0]
            print(f"Q: {sample['question']}")
            print(f"A: {sample['answer']}")
        
    except json.JSONDecodeError as e:
        print(f"\nERROR: Failed to parse JSON from model output")
        print(f"Details: {e}")
        print("\nThe model failed to generate valid JSON after retry.")
    except ValueError as e:
        print(f"\nERROR: {e}")
        print("\nFlashcard generation failed. Please check the summary and try again.")
