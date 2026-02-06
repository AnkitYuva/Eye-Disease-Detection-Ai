"""
Simple startup script to run the Eye Disease Detection backend
"""
import sys
import os

# Add backend directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'backend'))

# Now run uvicorn
if __name__ == "__main__":
    import uvicorn
    import logging
    
    # Configure logging to see all errors
    logging.basicConfig(level=logging.INFO)
    print("Backend starting on http://0.0.0.0:8001")
    try:
        uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=False, log_level="info")
    except Exception as e:
        print(f"Uvicorn Error: {e}")
        with open("critical_error.log", "a") as f:
            f.write(f"{datetime.now()}: {e}\n")
