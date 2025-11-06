import os
from datasets import load_dataset
from transformers import ViTForImageClassification, ViTImageProcessor, Trainer
from configs.training_args import training_args
import torch

# --- Paths ---
data_dir = "./fer2013"
model_save_dir = "./models/facial_emotion_vit"
os.makedirs(model_save_dir, exist_ok=True)

# --- Load datasets (returns DatasetDict, we need the 'train' split) ---
train_dataset_dict = load_dataset("imagefolder", data_dir=os.path.join(data_dir, "train"))
test_dataset_dict = load_dataset("imagefolder", data_dir=os.path.join(data_dir, "test"))

# Extract the actual dataset from the dict
train_dataset = train_dataset_dict["train"]
test_dataset = test_dataset_dict["train"]

print("Train Dataset:", train_dataset)
print("Test Dataset:", test_dataset)
print(f"Train samples: {len(train_dataset)}, Test samples: {len(test_dataset)}")

# --- Check columns and classes ---
print("Columns:", train_dataset.column_names)
print("Features:", train_dataset.features)

classes = train_dataset.features["label"].names
print("Classes:", classes)
print(f"Number of classes: {len(classes)}")

# --- Subset for CPU-friendly testing (optional - remove if you want full dataset) ---
# Uncomment these lines if you want to use smaller subset for testing
# train_dataset = train_dataset.select(range(min(1000, len(train_dataset))))
# test_dataset = test_dataset.select(range(min(200, len(test_dataset))))

# --- Image processor ---
processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")

# --- Preprocessing function ---
def preprocess(examples):
    """
    Preprocess a batch of images.
    examples is a dict with keys: 'image' (list of PIL images) and 'label' (list of ints)
    """
    # Convert all images to RGB (handles grayscale images)
    images = [img.convert("RGB") for img in examples["image"]]
    
    # Process all images at once (more efficient than one by one)
    processed = processor(images, return_tensors="pt")
    
    # Return the pixel values and labels
    return {
        "pixel_values": processed["pixel_values"],
        "labels": examples["label"]
    }

# --- Apply preprocessing ---
print("Preprocessing datasets...")
train_dataset = train_dataset.with_transform(preprocess)
test_dataset = test_dataset.with_transform(preprocess)

# --- Model ---
print("Loading model...")
model = ViTForImageClassification.from_pretrained(
    "google/vit-base-patch16-224-in21k",
    num_labels=len(classes),
    id2label={i: c for i, c in enumerate(classes)},
    label2id={c: i for i, c in enumerate(classes)},
    ignore_mismatched_sizes=True  # Important: ignore size mismatch in classifier head
)

# --- Trainer ---
print("Initializing Trainer...")
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    tokenizer=processor,
)

# --- Train ---
print("Starting training...")
trainer.train()

# --- Save model and processor ---
print("Saving model...")
model.save_pretrained(model_save_dir)
processor.save_pretrained(model_save_dir)

print(f"\n✓ Training completed successfully!")
print(f"✓ Model saved at: {model_save_dir}")

# import os
# from datasets import load_dataset
# from transformers import ViTForImageClassification, ViTImageProcessor, Trainer
# from configs.training_args import training_args
# import torch

# # --- Paths ---
# data_dir = "./fer2013"
# model_save_dir = "./models/facial_emotion_vit"
# os.makedirs(model_save_dir, exist_ok=True)

# # --- Load datasets (returns DatasetDict, we need the 'train' split) ---
# train_dataset_dict = load_dataset("imagefolder", data_dir=os.path.join(data_dir, "train"))
# test_dataset_dict = load_dataset("imagefolder", data_dir=os.path.join(data_dir, "test"))

# # Extract the actual dataset from the dict
# train_dataset = train_dataset_dict["train"]
# test_dataset = test_dataset_dict["train"]

# print("Train Dataset:", train_dataset)
# print("Test Dataset:", test_dataset)
# print(f"Train samples: {len(train_dataset)}, Test samples: {len(test_dataset)}")

# # --- Check columns and classes ---
# print("Columns:", train_dataset.column_names)
# print("Features:", train_dataset.features)

# classes = train_dataset.features["label"].names
# print("Classes:", classes)
# print(f"Number of classes: {len(classes)}")

# # --- BALANCED SUBSET FOR FAST CPU TRAINING ---
# # Using balanced samples from each class
# USE_SUBSET = True  # Set to False for full dataset training

# if USE_SUBSET:
#     SAMPLES_PER_CLASS_TRAIN = 300  # 300 per class = 2100 total (7 classes)
#     SAMPLES_PER_CLASS_TEST = 50    # 50 per class = 350 total
    
#     print(f"\n⚠️ USING BALANCED SUBSET:")
#     print(f"   Train: {SAMPLES_PER_CLASS_TRAIN} samples per class = {SAMPLES_PER_CLASS_TRAIN * len(classes)} total")
#     print(f"   Test: {SAMPLES_PER_CLASS_TEST} samples per class = {SAMPLES_PER_CLASS_TEST * len(classes)} total")
#     print("   For full dataset training, set USE_SUBSET = False in train.py\n")
    
#     # Get balanced train subset
#     train_indices = []
#     for class_id in range(len(classes)):
#         # Get all indices for this class
#         class_indices = [i for i, label in enumerate(train_dataset["label"]) if label == class_id]
#         # Take first N samples from this class
#         train_indices.extend(class_indices[:SAMPLES_PER_CLASS_TRAIN])
    
#     # Get balanced test subset
#     test_indices = []
#     for class_id in range(len(classes)):
#         class_indices = [i for i, label in enumerate(test_dataset["label"]) if label == class_id]
#         test_indices.extend(class_indices[:SAMPLES_PER_CLASS_TEST])
    
#     # Select the balanced subsets
#     train_dataset = train_dataset.select(train_indices)
#     test_dataset = test_dataset.select(test_indices)
    
#     # Verify balance
#     print("Class distribution in training set:")
#     for class_id in range(len(classes)):
#         count = sum(1 for label in train_dataset["label"] if label == class_id)
#         print(f"   {classes[class_id]:10s}: {count} samples")

# # --- Image processor ---
# processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")

# # --- Preprocessing function ---
# def preprocess(examples):
#     """
#     Preprocess a batch of images.
#     examples is a dict with keys: 'image' (list of PIL images) and 'label' (list of ints)
#     """
#     # Convert all images to RGB (handles grayscale images)
#     images = [img.convert("RGB") for img in examples["image"]]
    
#     # Process all images at once (more efficient than one by one)
#     processed = processor(images, return_tensors="pt")
    
#     # Return the pixel values and labels
#     return {
#         "pixel_values": processed["pixel_values"],
#         "labels": examples["label"]
#     }

# # --- Apply preprocessing ---
# print("Preprocessing datasets...")
# train_dataset = train_dataset.with_transform(preprocess)
# test_dataset = test_dataset.with_transform(preprocess)

# # --- Model ---
# print("Loading model...")
# model = ViTForImageClassification.from_pretrained(
#     "google/vit-base-patch16-224-in21k",
#     num_labels=len(classes),
#     id2label={i: c for i, c in enumerate(classes)},
#     label2id={c: i for i, c in enumerate(classes)},
#     ignore_mismatched_sizes=True  # Important: ignore size mismatch in classifier head
# )

# # --- Trainer ---
# print("Initializing Trainer...")
# trainer = Trainer(
#     model=model,
#     args=training_args,
#     train_dataset=train_dataset,
#     eval_dataset=test_dataset,
#     tokenizer=processor,
# )

# # --- Train ---
# print("Starting training...")
# trainer.train()

# # --- Save model and processor ---
# print("Saving model...")
# model.save_pretrained(model_save_dir)
# processor.save_pretrained(model_save_dir)

# print(f"\n✓ Training completed successfully!")
# print(f"✓ Model saved at: {model_save_dir}")