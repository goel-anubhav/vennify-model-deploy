#!/bin/bash
set -e

echo "Starting grammar correction service..."

# Ensure cache directory exists and has correct permissions
CACHE_DIR="/home/appuser/.cache/huggingface"
echo "Checking cache directory: $CACHE_DIR"

if [ ! -d "$CACHE_DIR" ]; then
    echo "Creating cache directory..."
    mkdir -p "$CACHE_DIR"
fi

# Check and fix permissions if needed
if [ ! -w "$CACHE_DIR" ]; then
    echo "Warning: Cache directory is not writable. Checking permissions..."
    ls -la "$CACHE_DIR"
fi

# Clear any lock files that might be left over
find "$CACHE_DIR" -name "*.lock" -type f -delete 2>/dev/null || true

echo "Cache directory setup complete"
echo "Starting Python application..."

# Run the FastAPI application
exec python app.py