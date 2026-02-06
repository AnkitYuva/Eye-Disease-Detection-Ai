import sys
import os

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'backend'))

import database

def verify_storage():
    print("--- MongoDB Storage Verification ---")
    try:
        # Check connection
        database.client.server_info()
        
        # Get count
        count = database.collection.count_documents({})
        print(f"Total documents in '{database.COLLECTION_NAME}': {count}")
        
        if count > 0:
            print("\nRecent 3 records:")
            history = database.get_history(limit=3)
            for i, doc in enumerate(history, 1):
                timestamp = doc.get('timestamp')
                mode = doc.get('mode')
                status = doc.get('result', {}).get('status', 'N/A')
                print(f"{i}. [{timestamp}] Mode: {mode} | Result: {status}")
        else:
            print("⚠️ Collection is empty.")
            
    except Exception as e:
        print(f"❌ Verification Error: {e}")

if __name__ == "__main__":
    verify_storage()
