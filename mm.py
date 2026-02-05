import re
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from memory_utils import clear_gpu_cache, enable_cuda_optimization, log_gpu_memory

# Global model and tokenizer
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
    
    # Clear GPU cache before loading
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


def generate_mindmap(summary_text: str, model, tokenizer, device, retry: bool = False) -> dict:
    """
    Generate a hierarchical mind map from the summary text.
    Uses Qwen chat template for proper instruction following.
    Includes automatic retry on JSON parsing failure.
    
    Args:
        summary_text: The summary text to convert
        model: Pre-loaded model instance
        tokenizer: Pre-loaded tokenizer instance
        device: Device to use
        retry: Whether this is a retry attempt
        
    Returns:
        Mind map as dictionary (JSON-compatible)
        
    Raises:
        ValueError: If JSON generation fails after retry
    """
    # System prompt with strict JSON-only instructions
    # Uses adaptive subtopic extraction based on content richness
    system_prompt = """You are a learning specialist that converts educational content into structured mind maps.

CRITICAL RULES:
- Return ONLY valid JSON - nothing else
- Start your response with { and end with }
- Do NOT repeat these instructions
- Do NOT include explanations, markdown, or comments
- Do NOT output any text before or after the JSON

JSON SCHEMA:
{
  "name": "MainTopic",
  "children": [
    {
      "name": "Subtopic Name",
      "children": [
        {"name": "Detail 1", "children": []},
        {"name": "Detail 2", "children": []}
      ]
    }
  ]
}

CONSTRAINTS:
- Root name: 1-2 words max (e.g., "Transformers", "Neural Networks")
- Each subtopic name: 1-4 words max
- Extract ALL meaningful subtopics present in the summary
- Create hierarchical depth where concepts have sub-concepts
- The number of subtopics should reflect the content, not an arbitrary limit
- NO hashtags, timestamps, or markdown in JSON values
- NO trailing commas
- All content must come from the provided summary
- Empty children arrays are allowed for leaf nodes"""

    # Add retry instruction if this is a retry attempt
    if retry:
        system_prompt += "\n\nIMPORTANT: Your previous output was invalid JSON. Return ONLY valid JSON. Do not repeat instructions."
    
    # User message contains the actual summary to process
    user_message = f"Convert the following summary into a mind map JSON:\n\n{summary_text}"
    
    # Use Qwen chat template (CRITICAL: prevents prompt echo)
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
            max_new_tokens=1500,
            temperature=0.1,  # Very low for deterministic JSON
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.1  # Prevent repeating instructions
        )
    
    # Decode output (skip prompt tokens for clean output)
    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    
    try:
        # Robust JSON extraction (handles extra text)
        json_str = extract_json(response)
        
        # Parse JSON
        mindmap = json.loads(json_str)
        
        # Immediate structure validation
        validate_json_structure(mindmap)
        
        # Enforce word limits on all node names
        mindmap = enforce_word_limits(mindmap)
        
        return mindmap
        
    except (json.JSONDecodeError, ValueError) as e:
        # Single retry on failure
        if not retry:
            print(f"Warning: First attempt failed ({e}). Retrying...")
            return generate_mindmap(summary_text, model, tokenizer, device, retry=True)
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


def validate_json_structure(mindmap: dict) -> None:
    """
    Validate basic JSON structure immediately after parsing.
    Fast-fail validation to catch malformed output.
    
    Args:
        mindmap: The mind map dictionary
        
    Raises:
        ValueError: If basic structure is invalid
    """
    if not isinstance(mindmap, dict):
        raise ValueError("Mind map must be a dictionary")
    
    if "name" not in mindmap:
        raise ValueError("Missing required 'name' key")
    
    if "children" not in mindmap:
        raise ValueError("Missing required 'children' key")
    
    if not isinstance(mindmap["children"], list):
        raise ValueError("children must be a list")


def condense_node_name(name: str, max_words: int = 4) -> str:
    """
    Condense a node name to fit within word limit by keeping key words.
    
    Args:
        name: The original node name
        max_words: Maximum allowed words
        
    Returns:
        Condensed node name
    """
    words = name.split()
    
    if len(words) <= max_words:
        return name
    
    # Keep first (max_words) words, or try to pick important ones
    # Simple heuristic: keep first words and last word if it's important
    if max_words >= 3 and len(words) > 3:
        # Keep first (max_words - 1) and possibly important suffix
        condensed = ' '.join(words[:max_words])
    else:
        condensed = ' '.join(words[:max_words])
    
    return condensed


def enforce_word_limits(mindmap: dict) -> dict:
    """
    Recursively enforce word count limits on all node names.
    Automatically condenses names that exceed limits.
    
    Args:
        mindmap: The mind map dictionary
        
    Returns:
        Mind map with all node names within word limits
    """
    def process_node(node: dict, max_words: int) -> dict:
        if "name" in node:
            words = len(node["name"].split())
            if words > max_words:
                original = node["name"]
                node["name"] = condense_node_name(node["name"], max_words)
                print(f"Condensed: '{original}' -> '{node['name']}'")
        
        if "children" in node and isinstance(node["children"], list):
            node["children"] = [process_node(child, 4) for child in node["children"]]
        
        return node
    
    # Root max 2 words, children max 4 words
    if "name" in mindmap:
        words = len(mindmap["name"].split())
        if words > 2:
            original = mindmap["name"]
            mindmap["name"] = condense_node_name(mindmap["name"], 2)
            print(f"Condensed root: '{original}' -> '{mindmap['name']}'")
    
    if "children" in mindmap and isinstance(mindmap["children"], list):
        mindmap["children"] = [process_node(child, 4) for child in mindmap["children"]]
    
    return mindmap


def validate_mindmap(mindmap: dict) -> None:
    """
    Validate mind map structure with adaptive, content-aware constraints.
    Uses soft warnings instead of hard failures for subtopic counts.
    Only raises errors for structural issues, not content-based counts.
    
    Args:
        mindmap: The mind map dictionary
        
    Raises:
        ValueError: If structural validation fails (not count-based)
    """
    if "name" not in mindmap or "children" not in mindmap:
        raise ValueError("Root must have 'name' and 'children'")
    
    # Check root name word count (structural constraint)
    root_words = len(mindmap["name"].split())
    if root_words > 2:
        raise ValueError(f"Root name must be 1-2 words, got {root_words}")
    
    # Adaptive subtopic validation (content-aware, not rigid)
    children = mindmap.get("children", [])
    
    # Minimum: must have at least 1 subtopic
    if len(children) < 1:
        raise ValueError("Mind map must have at least 1 subtopic")
    
    # Soft constraint: warn about low subtopic count (don't fail)
    if len(children) < 3:
        print(f"Note: Mind map has only {len(children)} subtopic(s). This is valid but may indicate sparse content.")
    
    # Soft constraint: warn about high subtopic count (don't fail)
    if len(children) > 10:
        print(f"Note: Mind map has {len(children)} subtopics. Consider merging similar concepts for clarity.")
    
    # Validate each subtopic structure recursively (hard constraints)
    def validate_node(node: dict, path: str) -> None:
        if "name" not in node:
            raise ValueError(f"Node at {path} missing required 'name' field")
        
        if "children" not in node:
            raise ValueError(f"Node at {path} missing required 'children' field")
        
        name_words = len(node["name"].split())
        if name_words > 4:
            raise ValueError(f"Node at {path} name must be 1-4 words, got {name_words}: '{node['name']}'")
        
        if not isinstance(node["children"], list):
            raise ValueError(f"Node at {path} children must be a list")
        
        # Recursively validate children
        for i, child in enumerate(node["children"]):
            validate_node(child, f"{path}/child[{i}]")
    
    for i, child in enumerate(children):
        validate_node(child, f"root/child[{i}]")


def normalize_subtopics(mindmap: dict, max_subtopics: int = 10) -> dict:
    """
    Optional normalization for mind maps with too many subtopics.
    Leaves small mind maps untouched. Only applies to maps with > max_subtopics.
    
    Args:
        mindmap: The mind map dictionary
        max_subtopics: Maximum desired subtopics (soft limit)
        
    Returns:
        Normalized mind map (or original if already within limit)
    """
    children = mindmap.get("children", [])
    
    # If within limit, return unchanged
    if len(children) <= max_subtopics:
        return mindmap
    
    # For now, just truncate to max_subtopics (future: could implement smart merging)
    print(f"Note: Truncating mind map from {len(children)} to {max_subtopics} subtopics for clarity.")
    mindmap["children"] = children[:max_subtopics]
    
    return mindmap


def save_mindmap(mindmap: dict, output_file: str = "mindmap.json") -> None:
    """
    Save mind map to JSON file.
    
    Args:
        mindmap: The mind map dictionary
        output_file: Path to output file
    """
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(mindmap, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    # Initialize model
    print("Initializing model...")
    model, tokenizer, device = initialize_model()
    
    # Read summary
    print("Reading summary...")
    summary = read_summary()
    print(f"Summary loaded ({len(summary)} characters)")
    
    # Generate mind map with automatic retry
    print("Generating mind map...")
    try:
        mindmap = generate_mindmap(summary, model, tokenizer, device)
        
        # Enforce word limits (extra safety)
        mindmap = enforce_word_limits(mindmap)
        
        # Validate detailed constraints
        print("Validating mind map constraints...")
        validate_mindmap(mindmap)
        
        # Save to file
        print("Saving mind map to mindmap.json...")
        save_mindmap(mindmap)
        print("Done!")
        
        # Display JSON output
        print("\n" + json.dumps(mindmap, ensure_ascii=False, indent=2))
        
    except json.JSONDecodeError as e:
        print(f"\nERROR: Failed to parse JSON from model output")
        print(f"Details: {e}")
        print("\nThe model failed to generate valid JSON after retry.")
        print("This is a critical failure. Check the model output manually.")
    except ValueError as e:
        print(f"\nERROR: {e}")
        print("\nThe mind map generation failed. Please check the summary and try again.")
