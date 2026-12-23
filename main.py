import dotenv
dotenv.load_dotenv()  # Load environment variables from .env file
import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from ultralytics import YOLO
from collections import Counter

from PIL import Image
import numpy as np
import io
import cv2
import base64


# # Initialize FastAPI
# app = FastAPI(title="CountVision API")

# # Allow requests from frontend
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=[
#         os.getenv("BASE_URL", "http://localhost:3000"),
#          "https://count-vision-frontend.vercel.app"
#     ],
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )
# Initialize FastAPI
app = FastAPI(title="CountVision API")

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "https://count-vision-frontend.vercel.app",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Load the model only once when backend starts
MODEL_PATH = "models/yolov8n.pt"

model = YOLO(MODEL_PATH)

print("CountVision YOLO model loaded successfully!")


@app.get("/")
def home():
    return {
        "message": "Welcome to CountVision API",
        "status": "Running"
    }


# @app.post("/count")
# async def count_objects(file: UploadFile = File(...)):

#     # Validate file type
#     if file.content_type not in [
#         "image/jpeg",
#         "image/png",
#         "image/webp"
#     ]:
#         raise HTTPException(
#             status_code=400,
#             detail="Please upload a JPG, PNG or WEBP image."
#         )

#     try:
#         # Read uploaded image
#         contents = await file.read()

#         image = Image.open(
#             io.BytesIO(contents)
#         ).convert("RGB")

#         # image_array = np.array(image)

#         # Run YOLO detection
#         # results = model.predict(
#         #     source=image,       # Pass PIL image directly (RGB)
#         #     conf=0.15,
#         #     imgsz=1280,
#         #     iou=0.5,
#         #     augment=True,
#         #     verbose=True
#         # )
#         results = model.predict(
#             source=image,
#             conf=0.15,
#             imgsz=640,
#             iou=0.5,
#             augment=False,
#             device="cpu",
#             verbose=False,
#             max_det=300
#         )

#         result = results[0]

#         # Count detected objects
#         object_counts = Counter()

#         if result.boxes is not None:
#             for box in result.boxes:

#                 class_id = int(box.cls.item())

#                 object_name = result.names[class_id]

#                 object_counts[object_name] += 1

#         total_objects = sum(object_counts.values())

#         # Draw bounding boxes
#         annotated_image = result.plot()

#         # Convert image to base64
#         success, buffer = cv2.imencode(
#             ".jpg",
#             annotated_image
#         )

#         if not success:
#             raise HTTPException(
#                 status_code=500,
#                 detail="Could not process detected image."
#             )

#         encoded_image = base64.b64encode(
#             buffer.tobytes()
#         ).decode("utf-8")

#         return {
#             "total": total_objects,
#             "counts": dict(object_counts),
#             "image": encoded_image
#         }

#     except HTTPException:
#         raise

#     except Exception as e:
#         raise HTTPException(
#             status_code=500,
#             detail=str(e)
#         )

@app.post("/count")
async def count_objects(file: UploadFile = File(...)):

    print("1. Received image request", flush=True)

    try:
        contents = await file.read()

        print("2. Image uploaded successfully", flush=True)

        image = Image.open(
            io.BytesIO(contents)
        ).convert("RGB")

        print("3. Image converted successfully", flush=True)

        results = model.predict(
            source=image,
            conf=0.15,
            imgsz=640,
            iou=0.5,
            augment=False,
            device="cpu",
            verbose=False,
            max_det=300
        )

        print("4. YOLO prediction completed", flush=True)

        result = results[0]

        object_counts = Counter()

        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls.item())
                object_name = result.names[class_id]
                object_counts[object_name] += 1

        total_objects = sum(object_counts.values())

        print("5. Object counting completed", flush=True)

        annotated_image = result.plot()

        success, buffer = cv2.imencode(
            ".jpg",
            annotated_image
        )

        if not success:
            raise HTTPException(
                status_code=500,
                detail="Could not process detected image."
            )

        encoded_image = base64.b64encode(
            buffer.tobytes()
        ).decode("utf-8")

        print("6. Returning response successfully", flush=True)

        return {
            "total": total_objects,
            "counts": dict(object_counts),
            "image": encoded_image
        }

    except HTTPException:
        raise

    except Exception as e:
        print(f"ERROR: {str(e)}", flush=True)

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )