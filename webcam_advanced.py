"""
Advanced real-time emotion detection with DNN face detection
Uses OpenCV's DNN module for better face detection
Press 'q' to quit, 's' to toggle statistics
"""
import cv2
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification
import numpy as np
import os

# --- Download face detection model if not exists ---
def download_face_model():
    """Download pre-trained face detection model"""
    model_file = "res10_300x300_ssd_iter_140000.caffemodel"
    config_file = "deploy.prototxt"
    
    if not os.path.exists(model_file):
        print("Downloading face detection model...")
        import urllib.request
        
        model_url = "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"
        config_url = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
        
        urllib.request.urlretrieve(model_url, model_file)
        urllib.request.urlretrieve(config_url, config_file)
        print("✓ Face detection model downloaded")
    
    return model_file, config_file

# --- Load emotion model ---
print("Loading emotion model...")
model_dir = "./models/facial_emotion_vit"
processor = AutoImageProcessor.from_pretrained(model_dir)
model = AutoModelForImageClassification.from_pretrained(model_dir)
model.eval()

labels = model.config.id2label
emotions = list(labels.values())
print(f"Emotions: {emotions}")

# --- Load face detector (DNN - more accurate) ---
print("Loading face detector...")
try:
    model_file, config_file = download_face_model()
    face_net = cv2.dnn.readNetFromCaffe(config_file, model_file)
    use_dnn = True
    print("✓ Using DNN face detector (more accurate)")
except Exception as e:
    print(f"Could not load DNN detector: {e}")
    print("✓ Using Haar Cascade face detector")
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    use_dnn = False

# --- Color mapping ---
emotion_colors = {
    "angry": (0, 0, 255),
    "disgust": (0, 100, 0),
    "fear": (128, 0, 128),
    "happy": (0, 255, 0),
    "sad": (255, 0, 0),
    "surprise": (0, 165, 255),
    "neutral": (255, 255, 255)
}

def get_emotion_color(emotion):
    return emotion_colors.get(emotion.lower(), (255, 255, 255))

def detect_faces_dnn(frame):
    """Detect faces using DNN"""
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0))
    face_net.setInput(blob)
    detections = face_net.forward()
    
    faces = []
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.5:  # Confidence threshold
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (x1, y1, x2, y2) = box.astype("int")
            faces.append((x1, y1, x2-x1, y2-y1))
    
    return faces

def detect_faces_haar(frame):
    """Detect faces using Haar Cascade"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(48, 48))
    return faces

# --- Start webcam ---
print("\nStarting webcam...")
print("Controls:")
print("  'q' - Quit")
print("  's' - Toggle statistics display")
print("  'h' - Toggle detection method (if available)")
print("\nTips:")
print("- Face the camera directly")
print("- Good lighting is essential")
print("- Make clear expressions")
print("- Stay within frame\n")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# State variables
show_stats = True
prediction_history = []
history_size = 5
fps_history = []
use_current_detector = use_dnn

import time
prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Calculate FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time
    fps_history.append(fps)
    if len(fps_history) > 30:
        fps_history.pop(0)
    avg_fps = np.mean(fps_history)
    
    display_frame = frame.copy()
    
    # Detect faces
    if use_current_detector and use_dnn:
        faces = detect_faces_dnn(frame)
    else:
        faces = detect_faces_haar(frame)
    
    if len(faces) == 0:
        cv2.putText(display_frame, "No face detected", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    for (x, y, w, h) in faces:
        # Add padding
        padding = int(0.2 * w)
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(frame.shape[1], x + w + padding)
        y2 = min(frame.shape[0], y + h + padding)
        
        face_img = frame[y1:y2, x1:x2]
        
        if face_img.shape[0] < 48 or face_img.shape[1] < 48:
            continue
        
        # Convert and predict
        pil_img = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))
        inputs = processor(images=pil_img, return_tensors="pt")
        
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            probs = torch.nn.functional.softmax(logits, dim=-1)[0]
            pred_idx = torch.argmax(probs).item()
            confidence = probs[pred_idx].item()
        
        # Smooth predictions
        prediction_history.append(pred_idx)
        if len(prediction_history) > history_size:
            prediction_history.pop(0)
        
        if len(prediction_history) >= 3:
            smooth_pred = max(set(prediction_history), key=prediction_history.count)
        else:
            smooth_pred = pred_idx
        
        emotion = labels[smooth_pred]
        color = get_emotion_color(emotion)
        
        # Draw face box
        cv2.rectangle(display_frame, (x, y), (x+w, y+h), color, 3)
        
        # Draw label
        label_text = f"{emotion.upper()}"
        confidence_text = f"{confidence:.1%}"
        
        (text_width, text_height), _ = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2
        )
        
        cv2.rectangle(display_frame, 
                     (x, y - text_height - 35),
                     (x + text_width + 10, y),
                     color, -1)
        
        cv2.putText(display_frame, label_text, (x + 5, y - 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
        cv2.putText(display_frame, confidence_text, (x + 5, y - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        # Show probability bars if stats enabled
        if show_stats:
            bar_x = 10
            bar_y_start = 60
            bar_width = 200
            bar_height = 20
            
            for i, (emo, prob) in enumerate(zip(emotions, probs)):
                y_pos = bar_y_start + i * (bar_height + 5)
                prob_val = prob.item()
                
                cv2.rectangle(display_frame, 
                             (bar_x, y_pos),
                             (bar_x + bar_width, y_pos + bar_height),
                             (50, 50, 50), -1)
                
                filled_width = int(bar_width * prob_val)
                bar_color = get_emotion_color(emo)
                cv2.rectangle(display_frame,
                             (bar_x, y_pos),
                             (bar_x + filled_width, y_pos + bar_height),
                             bar_color, -1)
                
                cv2.putText(display_frame, f"{emo}: {prob_val:.1%}",
                           (bar_x + 5, y_pos + 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Display FPS and detector info
    detector_name = "DNN" if (use_current_detector and use_dnn) else "Haar"
    cv2.putText(display_frame, f"FPS: {avg_fps:.1f} | Detector: {detector_name}",
               (10, display_frame.shape[0] - 10),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Display controls
    controls_text = "Q:Quit | S:Stats"
    if use_dnn:
        controls_text += " | H:Toggle Detector"
    cv2.putText(display_frame, controls_text,
               (10, display_frame.shape[0] - 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    cv2.imshow('Advanced Facial Emotion Detection', display_frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == ord('Q'):
        break
    elif key == ord('s') or key == ord('S'):
        show_stats = not show_stats
    elif key == ord('h') or key == ord('H'):
        if use_dnn:
            use_current_detector = not use_current_detector
            print(f"Switched to {'DNN' if use_current_detector else 'Haar Cascade'} detector")

cap.release()
cv2.destroyAllWindows()
print("\nWebcam closed.")