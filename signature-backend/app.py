from flask import Flask, request, jsonify
from flask_cors import CORS
from flask_pymongo import PyMongo
import bcrypt
import os
from model_utils import verify_signature

app = Flask(__name__)
CORS(app)

# MongoDB config (ONLY for login/signup)
app.config["MONGO_URI"] = "mongodb://localhost:27017/signature_db"
mongo = PyMongo(app)


@app.route("/")
def home():
    return {"message": "Backend running"}


# -------------------------
# AUTH (KEEP AS IT IS)
# -------------------------
@app.route("/signup", methods=["POST"])
def signup():
    data = request.json

    name = data.get("name")
    email = data.get("email")
    password = data.get("password")

    if mongo.db.users.find_one({"email": email}):
        return jsonify({"error": "User already exists"}), 400

    hashed_pw = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt())

    mongo.db.users.insert_one({
        "name": name,
        "email": email,
        "password": hashed_pw
    })

    return jsonify({"message": "User registered successfully"})


@app.route("/login", methods=["POST"])
def login():
    data = request.json

    email = data.get("email")
    password = data.get("password")

    user = mongo.db.users.find_one({"email": email})

    if not user:
        return jsonify({"error": "User not found"}), 404

    if bcrypt.checkpw(password.encode("utf-8"), user["password"]):
        return jsonify({
            "message": "Login successful",
            "user": {
                "name": user["name"],
                "email": user["email"]
            }
        })
    else:
        return jsonify({"error": "Invalid credentials"}), 401


# -------------------------
# VERIFY (UPDATED)
# -------------------------
@app.route("/verify", methods=["POST"])
def verify():

    person_id = request.form.get("person_id")
    file = request.files.get("signature")

    if not person_id or not file:
        return jsonify({"error": "Missing person_id or signature"}), 400

    # 📁 Path to dataset
    base_path = "../dataset/dataset_split/train"
    folder = os.path.join(base_path, person_id)

    # ❌ If person folder doesn't exist
    if not os.path.exists(folder):
        return jsonify({"error": "Person ID not found"}), 404

    # 📥 Load genuine signatures ONLY
    signatures = []
    for img in os.listdir(folder):
        if img.lower().endswith((".png", ".jpg", ".jpeg")):
            signatures.append(os.path.join(folder, img))

    if len(signatures) == 0:
        return jsonify({"error": "No genuine signatures found"}), 500

    # 💾 Save uploaded test image
    os.makedirs("temp", exist_ok=True)
    test_path = os.path.join("temp", file.filename)
    file.save(test_path)

    # 🔍 Compare
    distances = []
    for ref_image in signatures:
        if os.path.exists(ref_image):
            dist = verify_signature(ref_image, test_path)
            distances.append(dist)

    if len(distances) == 0:
        return jsonify({"error": "Comparison failed"}), 500

    # 📊 Average distance
    avg_distance = sum(distances) / len(distances)

    # 🎯 Threshold
    threshold = 0.7
    result = "Genuine" if avg_distance < threshold else "Forged"

    # 🧹 Clean temp file
    os.remove(test_path)

    return jsonify({
        "result": result,
        "distance": float(avg_distance),
        "threshold": threshold,
        "samples_compared": len(distances)
    })


# -------------------------
if __name__ == "__main__":
    app.run(debug=True)