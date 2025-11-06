# # predict.py
# import argparse
# from PIL import Image
# import torch
# import numpy as np

# from transformers import AutoImageProcessor, AutoModelForImageClassification

# LABELS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

# def load_image(path: str):
#     img = Image.open(path).convert("RGB")
#     return img

# def main(image_path: str, model_dir: str = "models/facial_emotion_vit"):
#     print("Loading processor and model from:", model_dir)
#     image_processor = AutoImageProcessor.from_pretrained(model_dir)
#     model = AutoModelForImageClassification.from_pretrained(model_dir)
#     model.to("cpu")
#     model.eval()

#     img = load_image(image_path)
#     # Prepare inputs
#     inputs = image_processor(images=img, return_tensors="pt")
#     pixel_values = inputs["pixel_values"].to("cpu")

#     with torch.no_grad():
#         outputs = model(pixel_values)
#         logits = outputs.logits.cpu().numpy()
#         probs = np.softmax(logits, axis=-1)[0]
#         pred_id = int(probs.argmax())
#         pred_label = LABELS[pred_id]
#         confidence = float(probs[pred_id])

#     print(f"Predicted emotion: {pred_label} (id={pred_id}) — confidence: {confidence:.3f}")

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="Predict emotion from an image using a saved ViT model.")
#     parser.add_argument("image_path", type=str, help="path to the local image file")
#     parser.add_argument("--model_dir", type=str, default="models/facial_emotion_vit", help="path to saved model+processor")
#     args = parser.parse_args()
#     main(args.image_path, model_dir=args.model_dir)

# import sys
# from PIL import Image
# from transformers import AutoImageProcessor, AutoModelForImageClassification
# import torch

# # Args: python predict.py path_to_image
# img_path = sys.argv[1]

# # Load model & processor
# model_dir = "./models/facial_emotion_vit"
# processor = AutoImageProcessor.from_pretrained(model_dir)
# model = AutoModelForImageClassification.from_pretrained(model_dir)

# # Load and preprocess image
# image = Image.open(img_path).convert("RGB")
# inputs = processor(images=image, return_tensors="pt")

# # Predict
# with torch.no_grad():
#     outputs = model(**inputs)
#     logits = outputs.logits
#     pred = torch.argmax(logits, dim=1).item()

# # Get class label
# labels = model.config.id2label
# print("Predicted emotion:", labels[pred])

# import sys
# from PIL import Image
# from transformers import ViTForImageClassification, ViTImageProcessor
# import torch

# # --- Load model and processor ---
# model_dir = "./models/facial_emotion_vit"
# model = ViTForImageClassification.from_pretrained(model_dir)
# processor = ViTImageProcessor.from_pretrained(model_dir)

# # --- Load image ---
# if len(sys.argv) < 2:
#     print("Usage: python predict.py <image_path>")
#     sys.exit(1)

# image_path = sys.argv[1]
# image = Image.open(image_path).convert("RGB")

# # --- Process image ---
# inputs = processor(image, return_tensors="pt")

# # --- Predict ---
# with torch.no_grad():
#     outputs = model(**inputs)
#     probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
#     pred_idx = torch.argmax(probs).item()

# # --- Print result ---
# labels = list(model.config.id2label.values())
# print(f"Predicted emotion: {labels[pred_idx]}")

import sys
import os
from PIL import Image
from transformers import ViTForImageClassification, ViTImageProcessor
import torch

def main():
    # --- Check arguments ---
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        print("Example: python predict.py test_image.jpg")
        sys.exit(1)

    image_path = sys.argv[1]
    
    # Check if image exists
    if not os.path.exists(image_path):
        print(f"Error: Image file '{image_path}' not found!")
        sys.exit(1)

    # --- Load model and processor ---
    model_dir = "./models/facial_emotion_vit"
    
    if not os.path.exists(model_dir):
        print(f"Error: Model directory '{model_dir}' not found!")
        print("Please train the model first by running: python train.py")
        sys.exit(1)
    
    print(f"Loading model from {model_dir}...")
    try:
        model = ViTForImageClassification.from_pretrained(model_dir)
        processor = ViTImageProcessor.from_pretrained(model_dir)
        model.eval()  # Set to evaluation mode
        print("✓ Model loaded successfully")
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)

    # --- Load and process image ---
    print(f"Processing image: {image_path}")
    try:
        image = Image.open(image_path).convert("RGB")
        inputs = processor(image, return_tensors="pt")
    except Exception as e:
        print(f"Error processing image: {e}")
        sys.exit(1)

    # --- Predict ---
    print("Predicting...")
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)[0]
        pred_idx = torch.argmax(probs).item()
        confidence = probs[pred_idx].item()

    # --- Print results ---
    emotion = model.config.id2label[pred_idx]
    
    print("\n" + "="*50)
    print(f"Predicted Emotion: {emotion.upper()}")
    print(f"Confidence: {confidence:.2%}")
    print("="*50)
    
    # Print all probabilities
    print("\nAll emotion probabilities:")
    for idx, prob in enumerate(probs):
        label = model.config.id2label[idx]
        print(f"  {label:12s}: {prob.item():.2%}")
    print()

if __name__ == "__main__":
    main()