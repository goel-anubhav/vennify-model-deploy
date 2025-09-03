from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import asyncio
import logging
import uvicorn
import time
from typing import Optional
from concurrent.futures import ThreadPoolExecutor
import threading
import os
import tempfile

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="T5 Grammar Correction API")

# Global variables for model
_model = None
_tokenizer = None
_model_lock = threading.Lock()

def load_model():
    """Load the model with proper error handling"""
    global _model, _tokenizer
    
    try:
        logger.info("Loading transformers library...")
        from transformers import T5ForConditionalGeneration, T5Tokenizer
        import torch
        
        # Use a temporary directory for this session
        temp_cache = tempfile.mkdtemp(prefix="hf_cache_")
        logger.info(f"Using temporary cache directory: {temp_cache}")
        
        # Set environment variables
        os.environ['TRANSFORMERS_CACHE'] = temp_cache
        os.environ['HF_HOME'] = temp_cache
        
        logger.info("Loading model...")
        model_name = "vennify/t5-base-grammar-correction"
        
        # Load model with force_download to avoid cache issues
        try:
            _tokenizer = T5Tokenizer.from_pretrained(
                model_name,
                cache_dir=temp_cache,
                force_download=False,
                local_files_only=False
            )
            _model = T5ForConditionalGeneration.from_pretrained(
                model_name,
                cache_dir=temp_cache,
                force_download=False,
                local_files_only=False
            )
        except Exception as e:
            logger.warning(f"Cache loading failed, trying with force_download: {e}")
            # If cache fails, force download
            _tokenizer = T5Tokenizer.from_pretrained(
                model_name,
                cache_dir=temp_cache,
                force_download=True
            )
            _model = T5ForConditionalGeneration.from_pretrained(
                model_name,
                cache_dir=temp_cache,
                force_download=True
            )
        
        # Set to eval mode for inference
        _model.eval()
        
        logger.info("Model loaded successfully")
        return True
        
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        return False

def get_model():
    """Get model instance with thread-safe loading"""
    global _model, _tokenizer
    
    if _model is None:
        with _model_lock:
            if _model is None:  # Double-check locking
                if not load_model():
                    raise RuntimeError("Failed to load model")
    
    return _model, _tokenizer

# Thread pool for async processing
executor = ThreadPoolExecutor(max_workers=min(4, os.cpu_count()))

class GrammarRequest(BaseModel):
    text: str

class GrammarResponse(BaseModel):
    corrected_text: str
    processing_time: float

def correct_grammar_sync(text: str) -> str:
    """Synchronous grammar correction function"""
    try:
        model, tokenizer = get_model()
        
        # Import torch here to avoid early import issues
        import torch
        
        # Prepare input text
        input_text = f"grammar: {text}"
        
        # Tokenize
        inputs = tokenizer.encode(
            input_text, 
            return_tensors="pt", 
            max_length=512, 
            truncation=True
        )
        
        # Generate correction
        with torch.no_grad():
            outputs = model.generate(
                inputs,
                max_length=128,
                num_beams=5,
                early_stopping=True,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        # Decode the result
        corrected_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        return corrected_text
        
    except Exception as e:
        logger.error(f"Error in grammar correction: {str(e)}")
        raise

@app.post("/correct", response_model=GrammarResponse)
async def correct_grammar(request: GrammarRequest):
    """Correct grammar in the provided text"""
    start_time = time.time()
    
    try:
        # Validate input
        if not request.text or not request.text.strip():
            raise HTTPException(status_code=400, detail="Text cannot be empty")
        
        if len(request.text) > 2000:
            raise HTTPException(status_code=400, detail="Text too long (max 2000 characters)")
        
        # Run grammar correction in thread pool
        loop = asyncio.get_event_loop()
        corrected_text = await loop.run_in_executor(
            executor,
            correct_grammar_sync,
            request.text.strip()
        )
        
        processing_time = time.time() - start_time
        
        return GrammarResponse(
            corrected_text=corrected_text,
            processing_time=round(processing_time, 3)
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        model_loaded = _model is not None
        return {
            "status": "healthy",
            "model_loaded": model_loaded,
            "cpu_count": os.cpu_count()
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "error": str(e)
        }

@app.on_event("startup")
async def startup_event():
    """Startup event to preload model"""
    logger.info("Starting up...")
    try:
        # Preload model in background
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(executor, load_model)
        logger.info("Startup complete")
    except Exception as e:
        logger.error(f"Startup error: {str(e)}")

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Shutting down...")
    executor.shutdown(wait=True)

if __name__ == "__main__":
    uvicorn.run(
        "app:app", 
        host="0.0.0.0", 
        port=8000, 
        workers=1,  # Keep single worker for model sharing
        reload=False
    )