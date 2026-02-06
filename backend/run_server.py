import uvicorn
import sys
import os

# Ensure backend directory is in path (it is if we run from backend/)
# But let's print sys.path
print("DEBUG: sys.path[0] =", sys.path[0])
print("DEBUG: Loading app from main")

from main import app

if __name__ == "__main__":
    print("DEBUG: Starting Uvicorn programmatically")
    uvicorn.run(app, host="127.0.0.1", port=8001)
