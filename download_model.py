#!/usr/bin/env python3
"""
Pre-download the model to avoid runtime permission issues
"""

import os
import sys
import logging
from pathlib import Path

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def download_model():
    """Download and cache the model"""
    try:
        from transformers import T5ForConditionalGeneration, T5Tokenizer
        
        # Set up cache directory
        cache_dir = os.path.expanduser("~/.cache/huggingface")
        os.makedirs(cache_dir, exist_ok=True)
        
        # Set environment variables
        os.environ['TRANSFORMERS_CACHE'] = cache_dir
        os.environ['HF_HOME'] = cache_dir
        
        logger.info(f"Using cache directory: {cache_dir}")
        logger.info("Starting model download...")
        
        model_name = "vennify/t5-base-grammar-correction"
        
        # Download tokenizer
        logger.info("Downloading tokenizer...")
        tokenizer = T5Tokenizer.from_pretrained(
            model_name,
            cache_dir=cache_dir
        )
        logger.info("Tokenizer downloaded successfully")
        
        # Download model
        logger.info("Downloading model...")
        model = T5ForConditionalGeneration.from_pretrained(
            model_name,
            cache_dir=cache_dir
        )
        logger.info("Model downloaded successfully")
        
        # Test the model
        logger.info("Testing model...")
        test_input = "grammar: This are a test sentence."
        inputs = tokenizer.encode(test_input, return_tensors="pt")
        
        import torch
        with torch.no_grad():
            outputs = model.generate(
                inputs,
                max_length=50,
                num_beams=2,
                early_stopping=True
            )
        
        result = tokenizer.decode(outputs[0], skip_special_tokens=True)
        logger.info(f"Test result: {result}")
        
        logger.info("Model download and test completed successfully!")
        return True
        
    except Exception as e:
        logger.error(f"Failed to download model: {str(e)}")
        return False

if __name__ == "__main__":
    success = download_model()
    sys.exit(0 if success else 1)