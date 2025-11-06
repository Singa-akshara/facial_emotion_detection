# # webcam_predict.py
# import argparse
# import cv2
# import time
# import numpy as np
# from PIL import Image
# import torch
# from transformers import AutoImageProcessor, AutoModelForImageClassification

# # Labels (must match your model's label ordering)
# LABELS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

# def softmax(x):
#     e_x = np.exp(x - np.max(x))
#     return e_x / e_x.sum(axis=-1, keepdims=True)

# def run_webcam(model_dir: str,
#                camera_index: int = 0,
#                skip_frames: int = 5,
#                device: str = "cpu",
#                scale_factor: float = 1.1,
#                min_neighbors: int = 5,
#                min_size=(60, 60)):
#     print("Loading processor and model from:", model_dir)
#     processor = AutoImageProcessor.from_pretrained(model_dir)
#     model = AutoModelForImageClassification.from_pretrained(model_dir)
#     model.to(device)
#     model.eval()

#     # Haar cascade path provided by OpenCV package
#     cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
#     face_cascade = cv2.CascadeClassifier(cascade_path)

#     cap = cv2.VideoCapture(camera_index)
#     if not cap.isOpened():
#         print("ERROR: Cannot open webcam (index {}).".format(camera_index))
#         return

#     print("Press 'q' to quit. Processing every {} frames.".format(skip_frames))
#     frame_count = 0
#     prev_time = time.time()

#     try:
#         while True:
#             ret, frame = cap.read()
#             if not ret:
#                 print("WARNING: Failed to grab frame; skipping.")
#                 time.sleep(0.1)
#                 continue

#             frame_count += 1
#             display_frame = frame.copy()

#             # Convert to grayscale for face detection (faster)
#             gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#             faces = face_cascade.detectMultiScale(
#                 gray,
#                 scaleFactor=scale_factor,
#                 minNeighbors=min_neighbors,
#                 minSize=min_size
#             )

#             # Draw face rectangles and do inference periodically to save CPU
#             for (x, y, w, h) in faces:
#                 cv2.rectangle(display_frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

#             if frame_count % skip_frames == 0 and len(faces) > 0:
#                 # For each detected face crop and run prediction
#                 for i, (x, y, w, h) in enumerate(faces):
#                     # Expand box a bit for context
#                     pad = int(0.15 * max(w, h))
#                     x1 = max(x - pad, 0)
#                     y1 = max(y - pad, 0)
#                     x2 = min(x + w + pad, frame.shape[1])
#                     y2 = min(y + h + pad, frame.shape[0])
#                     face_img = frame[y1:y2, x1:x2]

#                     # BGR -> RGB -> PIL
#                     rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
#                     pil = Image.fromarray(rgb).convert("RGB")

#                     # Processor prepares input (resizing/normalizing) and returns tensors
#                     inputs = processor(images=pil, return_tensors="pt")
#                     pixel_values = inputs["pixel_values"].to(device)

#                     with torch.no_grad():
#                         outputs = model(pixel_values)
#                         logits = outputs.logits.cpu().numpy()[0]
#                         probs = softmax(logits)
#                         pred_id = int(np.argmax(probs))
#                         pred_label = LABELS[pred_id]
#                         confidence = float(probs[pred_id])

#                     # Overlay text near the face rectangle
#                     text = f"{pred_label}: {confidence:.2f}"
#                     text_pos = (x1, max(y1 - 10, 10) if y1 > 10 else y1 + 10)
#                     cv2.putText(display_frame, text, text_pos,
#                                 cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)

#             # Optionally show FPS (useful for tuning skip_frames)
#             cur_time = time.time()
#             fps = 1.0 / max(1e-6, (cur_time - prev_time))
#             prev_time = cur_time
#             cv2.putText(display_frame, f"FPS: {fps:.1f}", (10, 20),
#                         cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)

#             cv2.imshow("Face Emotion (press q to quit)", display_frame)

#             if cv2.waitKey(1) & 0xFF == ord('q'):
#                 break

#     finally:
#         cap.release()
#         cv2.destroyAllWindows()


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="Webcam emotion detection (face-aware, CPU-safe)")
#     parser.add_argument("--model_dir", type=str, default="models/facial_emotion_vit", help="path to saved model")
#     parser.add_argument("--camera_index", type=int, default=0, help="webcam index")
#     parser.add_argument("--skip_frames", type=int, default=5, help="process every Nth frame")
#     parser.add_argument("--scale_factor", type=float, default=1.1, help="Haar cascade scaleFactor")
#     parser.add_argument("--min_neighbors", type=int, default=5, help="Haar cascade minNeighbors")
#     parser.add_argument("--min_size", type=int, nargs=2, default=(60,60), help="Haar cascade minSize (w h)")
#     args = parser.parse_args()

#     # convert tuple arg (if parsed as list)
#     min_size_tuple = tuple(args.min_size) if isinstance(args.min_size, (list, tuple)) else (60, 60)

#     run_webcam(
#         model_dir=args.model_dir,
#         camera_index=args.camera_index,
#         skip_frames=args.skip_frames,
#         device="cpu",
#         scale_factor=args.scale_factor,
#         min_neighbors=args.min_neighbors,
#         min_size=min_size_tuple
#     )

import cv2
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

# Load model
model_dir = "./models/facial_emotion_vit"
processor = AutoImageProcessor.from_pretrained(model_dir)
model = AutoModelForImageClassification.from_pretrained(model_dir)

labels = model.config.id2label

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert OpenCV image (BGR) to PIL (RGB)
    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    inputs = processor(images=pil_img, return_tensors="pt")

    # Predict
    with torch.no_grad():
        logits = model(**inputs).logits
        pred = torch.argmax(logits, dim=1).item()

    # Display prediction
    cv2.putText(frame, f"Emotion: {labels[pred]}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
