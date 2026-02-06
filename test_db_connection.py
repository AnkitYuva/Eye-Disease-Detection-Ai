import sys
import os

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'backend'))

import database
from datetime import datetime

def test_db():
    print("Testing MongoDB connection...")
    try:
        # Check connection status (timeout 2s)
        database.client.server_info()
        print("✅ MongoDB is connected!")
        
        print("Testing history retrieval...")
        history = database.get_history(limit=1)
        print(f"✅ Successfully retrieved history. Count: {len(history)}")
        
        print("Testing dummy save...")
        success = database.save_analysis("test_mode", {"test": "data"}, {"status": "ok"})
        if success:
            print("✅ Successfully saved test analysis!")
        else:
            print("❌ Failed to save test analysis.")
            
    except Exception as e:
        print(f"❌ MongoDB Error: {e}")

if __name__ == "__main__":
    test_db()
