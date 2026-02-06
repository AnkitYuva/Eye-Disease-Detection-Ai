import pymongo
from datetime import datetime
import os

# MongoDB Configuration
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DB_NAME = "mediscan_db"
COLLECTION_NAME = "analysis_history"

client = pymongo.MongoClient(MONGO_URI)
db = client[DB_NAME]
collection = db[COLLECTION_NAME]

def save_analysis(mode, input_data, result):
    """
    Saves an analysis record to MongoDB.
    """
    try:
        record = {
            "mode": mode,
            "timestamp": datetime.now(),
            "input_data": input_data,
            "result": result
        }
        collection.insert_one(record)
        print(f"Successfully saved {mode} analysis to MongoDB.")
        return True
    except Exception as e:
        print(f"Error saving to MongoDB: {e}")
        return False

def get_history(limit=50):
    """
    Retrieves analysis history from MongoDB.
    """
    try:
        cursor = collection.find().sort("timestamp", -1).limit(limit)
        history = []
        for doc in cursor:
            doc['_id'] = str(doc['_id']) # Convert ObjectId to string for JSON
            history.append(doc)
        return history
    except Exception as e:
        print(f"Error fetching history: {e}")
        return []
