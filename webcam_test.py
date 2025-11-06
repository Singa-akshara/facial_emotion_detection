"""
Real-time emotion detection with proper face detection
This version:
1. Detects faces in the frame
2. Crops to face region
3. Analyzes ONLY the face (not background)
4. Shows all emotion probabilities
Press 'q' to quit
"""
import cv2
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification
import numpy as np

# --- Load model ---
print("Loading model...")
model_dir = "./models/facial_emotion_vit"
processor = AutoImageProcessor.from_pretrained(model_dir)
model = AutoModelForImageClassification.from_pretrained(model_dir)
model.eval()

# Get emotion labels
labels = model.config.id2label
emotions = list(labels.values())
print(f"Emotions: {emotions}")

# --- Load face detector (Haar Cascade) ---
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Alternative: Try this if above doesn't work well
# face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml')

# --- Color mapping for emotions ---
emotion_colors = {
    "angry": (0, 0, 255),      # Red
    "disgust": (0, 100, 0),    # Dark Green
    "fear": (128, 0, 128),     # Purple
    "happy": (0, 255, 0),      # Green
    "sad": (255, 0, 0),        # Blue
    "surprise": (0, 165, 255), # Orange
    "neutral": (255, 255, 255) # White
}

def get_emotion_color(emotion):
    """Get color for emotion"""
    return emotion_colors.get(emotion.lower(), (255, 255, 255))

# --- Start webcam ---
print("\nStarting webcam...")
print("Press 'q' to quit")
print("\nTips for better detection:")
print("- Face the camera directly")
print("- Ensure good lighting")
print("- Make clear facial expressions")
print("- Keep face centered in frame\n")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

# Set camera resolution (optional, for better performance)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Variables for smoothing predictions
prediction_history = []
history_size = 5  # Smooth over last 5 frames

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break
    
    # Create a copy for display
    display_frame = frame.copy()
    
    # Convert to grayscale for face detection (more reliable)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Detect faces
    # Parameters: scaleFactor, minNeighbors (higher = fewer false positives)
    faces = face_cascade.detectMultiScale(
        gray, 
        scaleFactor=1.1,  # Adjust if needed (1.1 - 1.3)
        minNeighbors=5,   # Adjust if needed (3-7)
        minSize=(48, 48)  # Minimum face size (FER2013 is 48x48)
    )
    
    if len(faces) == 0:
        # No face detected
        cv2.putText(display_frame, "No face detected", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    # Process each detected face
    for (x, y, w, h) in faces:
        # Add padding around face (improves accuracy)
        padding = int(0.2 * w)  # 20% padding
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(frame.shape[1], x + w + padding)
        y2 = min(frame.shape[0], y + h + padding)
        
        # Extract face region
        face_img = frame[y1:y2, x1:x2]
        
        # Skip if face is too small
        if face_img.shape[0] < 48 or face_img.shape[1] < 48:
            continue
        
        # Convert BGR (OpenCV) to RGB (PIL)
        pil_img = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))
        
        # Preprocess for model
        inputs = processor(images=pil_img, return_tensors="pt")
        
        # Predict
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            probs = torch.nn.functional.softmax(logits, dim=-1)[0]
            pred_idx = torch.argmax(probs).item()
            confidence = probs[pred_idx].item()
        
        # Add to history for smoothing
        prediction_history.append(pred_idx)
        if len(prediction_history) > history_size:
            prediction_history.pop(0)
        
        # Use most common prediction from history (smoother)
        if len(prediction_history) >= 3:
            smooth_pred = max(set(prediction_history), key=prediction_history.count)
        else:
            smooth_pred = pred_idx
        
        emotion = labels[smooth_pred]
        color = get_emotion_color(emotion)
        
        # Draw rectangle around face with thicker border
        cv2.rectangle(display_frame, (x, y), (x+w, y+h), color, 3)
        
        # Draw emotion label with background
        label_text = f"{emotion.upper()}"
        confidence_text = f"{confidence:.1%}"
        
        # Calculate text size for background
        (text_width, text_height), _ = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2
        )
        
        # Draw background rectangle for text
        cv2.rectangle(display_frame, 
                     (x, y - text_height - 35),
                     (x + text_width + 10, y),
                     color, -1)
        
        # Draw emotion text
        cv2.putText(display_frame, label_text, (x + 5, y - 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
        
        # Draw confidence
        cv2.putText(display_frame, confidence_text, (x + 5, y - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        # Draw probability bars on the side
        bar_x = 10
        bar_y_start = 60
        bar_width = 200
        bar_height = 20
        
        for i, (emo, prob) in enumerate(zip(emotions, probs)):
            y_pos = bar_y_start + i * (bar_height + 5)
            prob_val = prob.item()
            
            # Draw background bar
            cv2.rectangle(display_frame, 
                         (bar_x, y_pos),
                         (bar_x + bar_width, y_pos + bar_height),
                         (50, 50, 50), -1)
            
            # Draw filled bar based on probability
            filled_width = int(bar_width * prob_val)
            bar_color = get_emotion_color(emo)
            cv2.rectangle(display_frame,
                         (bar_x, y_pos),
                         (bar_x + filled_width, y_pos + bar_height),
                         bar_color, -1)
            
            # Draw emotion label
            cv2.putText(display_frame, f"{emo}: {prob_val:.1%}",
                       (bar_x + 5, y_pos + 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Display instructions
    cv2.putText(display_frame, "Press 'Q' to quit", (10, display_frame.shape[0] - 10),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    # Show frame
    cv2.imshow('Facial Emotion Detection', display_frame)
    
    # Exit on 'q' or 'Q' press
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == ord('Q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("\nWebcam closed.")