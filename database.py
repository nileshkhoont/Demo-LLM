import os
import pymongo
from dotenv import load_dotenv

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI")
DB_NAME = "test" # Assuming 'test' database based on typical Mongo setups, adjustable if needed.

def get_db_connection():
    if not MONGO_URI:
        raise ValueError("MONGO_URI not found in .env file")
    client = pymongo.MongoClient(MONGO_URI)
    return client[DB_NAME]

def fetch_all_documents():
    db = get_db_connection()
    users = list(db.users.find({}, {"_id": 0, "password": 0, "__v": 0}))
    attendances = list(db.attendances.find({}, {"_id": 0, "__v": 0}))
    leaves = list(db.leaves.find({}, {"_id": 0, "__v": 0}))
    
    return {
        "users": users,
        "attendances": attendances,
        "leaves": leaves
    }
