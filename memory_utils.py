"""
GPU Memory Management Utilities
Handles model loading, unloading, and cleanup to prevent CUDA OOM errors
"""

import torch
import gc
import logging

logger = logging.getLogger(__name__)


def clear_gpu_cache():
    """Clear GPU cache and collect garbage"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    logger.info("GPU cache cleared")


def enable_cuda_optimization():
    """Enable CUDA memory optimization settings"""
    if torch.cuda.is_available():
        try:
            # Enable expandable segments to reduce fragmentation
            torch.cuda.memory._set_allocator_settings("expandable_segments:True")
            logger.info("CUDA expandable segments enabled")
        except Exception as e:
            logger.warning(f"Could not set CUDA allocator settings: {e}")


def unload_model(model, tokenizer=None):
    """Safely unload model from GPU"""
    try:
        if model is not None:
            if hasattr(model, 'to'):
                model.to('cpu')
            del model
        
        if tokenizer is not None:
            del tokenizer
        
        clear_gpu_cache()
        logger.info("Model unloaded from GPU")
    except Exception as e:
        logger.warning(f"Error unloading model: {e}")


def get_gpu_memory_info() -> dict:
    """Get GPU memory usage information"""
    if not torch.cuda.is_available():
        return {"status": "GPU not available"}
    
    allocated = torch.cuda.memory_allocated() / 1024**3
    reserved = torch.cuda.memory_reserved() / 1024**3
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    free = total - allocated
    
    return {
        "total_gb": round(total, 2),
        "allocated_gb": round(allocated, 2),
        "reserved_gb": round(reserved, 2),
        "free_gb": round(free, 2),
        "utilization_percent": round((allocated / total) * 100, 1)
    }


def log_gpu_memory():
    """Log current GPU memory usage"""
    info = get_gpu_memory_info()
    if "status" not in info:
        logger.info(
            f"GPU Memory: {info['allocated_gb']:.2f}GB used / "
            f"{info['total_gb']:.2f}GB total ({info['utilization_percent']}% util)"
        )
