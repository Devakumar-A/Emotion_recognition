import firebase_admin
from firebase_admin import credentials, firestore

# 1. Setup Firebase (Same as app.py)
cred = credentials.Certificate("serviceAccountKey.json")
firebase_admin.initialize_app(cred)
db = firestore.client()

# 2. Define Doctor Details
doctor_id = "DR001"
doctor_data = {
    "user_id": "DR001",
    "password": "admin",  # You can change this
    "name": "Dr. Divya Lakshmi",
    "role": "doctor",
    "created_at": firestore.SERVER_TIMESTAMP
}

# 3. Save to Firebase
db.collection('users').document(doctor_id).set(doctor_data)

print(f"✅ Doctor Account Created: {doctor_id}")
print("You can now login as a Doctor!")