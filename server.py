from fastapi import FastAPI, File, UploadFile
import numpy as np
import cv2
from insightface.app import FaceAnalysis
import uvicorn

app = FastAPI()

face_app = FaceAnalysis(name="buffalo_l")
face_app.prepare(ctx_id=0)

@app.get("/")
def home():
    return {"status": "Face Matcher API Running"}

@app.post("/compare")
async def compare(
    image_file1: UploadFile = File(...),
    image_file2: UploadFile = File(...)
):
    img1_bytes = await image_file1.read()
    img2_bytes = await image_file2.read()

    img1 = cv2.imdecode(np.frombuffer(img1_bytes, np.uint8), cv2.IMREAD_COLOR)
    img2 = cv2.imdecode(np.frombuffer(img2_bytes, np.uint8), cv2.IMREAD_COLOR)

    faces1 = face_app.get(img1)
    faces2 = face_app.get(img2)

    if len(faces1) == 0 or len(faces2) == 0:
        return {
            "confidence": 0.0,
            "thresholds": {"1e-3": 60.0, "1e-4": 70.0, "1e-5": 80.0}
        }

    emb1 = faces1[0].embedding
    emb2 = faces2[0].embedding

    similarity = np.dot(emb1, emb2) / (
        np.linalg.norm(emb1) * np.linalg.norm(emb2)
    )

    confidence = float((similarity + 1) / 2 * 100)

    return {
        "confidence": confidence,
        "thresholds": {"1e-3": 60.0, "1e-4": 70.0, "1e-5": 80.0}
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
