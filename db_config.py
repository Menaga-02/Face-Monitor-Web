# db_config.py
import os
from pymongo import MongoClient, errors

# ---------------------------------------
# MongoDB Connection Settings
# ---------------------------------------

# Use environment variable or fallback to localhost (for dev)
MONGO_URI = os.getenv(
    "MONGO_URI",
    "mongodb://localhost:27017/emotibuddy"
)

try:
    # Connect to MongoDB
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    client.server_info()  # Check connection

    # Create or connect to 'emotibuddy' database
    db = client["emotibuddy"]

    # Create collection if not existing
    if "users" not in db.list_collection_names():
        db.create_collection("users")
        print("✅ Created 'users' collection")

    users = db["users"]

    print("✅ Connected to MongoDB successfully")

except errors.ServerSelectionTimeoutError:
    print("❌ Could not connect to MongoDB. Check your URI or network connection.")
    db = None
    users = None
