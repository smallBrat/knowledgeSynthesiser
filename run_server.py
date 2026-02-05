#!/usr/bin/env python
"""
Simple wrapper to run the server with proper environment setup
"""
import sys
import os

# Make sure we're in the right directory
os.chdir('/teamspace/studios/this_studio')

# Import and run
if __name__ == "__main__":
    import uvicorn
    
    # Import the app from server_litserve
    from server_litserve import app
    
    print("\n" + "="*70)
    print("🚀 Lecture Flashcard API Server")
    print("="*70)
    print("📍 API URL: http://localhost:8000")
    print("📖 Docs: http://localhost:8000/docs")
    print("🏥 Health: http://localhost:8000/health")
    print("="*70 + "\n")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info",
        access_log=True
    )
