# # configs/training_args.py
# from transformers import TrainingArguments
# from pathlib import Path

# def get_training_args(output_dir: str = "models/facial_emotion_vit",
#                       num_train_epochs: int = 1,
#                       per_device_train_batch_size: int = 4,
#                       per_device_eval_batch_size: int = 16,
#                       learning_rate: float = 5e-5,
#                       seed: int = 42):
#     """
#     Returns a TrainingArguments object configured for CPU-only safe training.
#     - Small train batch size by default (4).
#     - dataloader_num_workers set to 0 for maximum compatibility on CPU-only machines.
#     - fp16 is not used (Trainer will not enable mixed precision).
#     - One epoch by default (as requested).
#     """

#     Path(output_dir).mkdir(parents=True, exist_ok=True)

#     return TrainingArguments(
#         output_dir=output_dir,
#         overwrite_output_dir=True,
#         do_train=True,
#         do_eval=False,
#         evaluation_strategy="no",
#         save_strategy="epoch",
#         num_train_epochs=num_train_epochs,
#         per_device_train_batch_size=per_device_train_batch_size,
#         per_device_eval_batch_size=per_device_eval_batch_size,
#         learning_rate=learning_rate,
#         weight_decay=0.01,
#         logging_steps=50,
#         logging_first_step=True,
#         save_total_limit=1,
#         seed=seed,
#         dataloader_num_workers=0,   # VERY important for CPU-only machines (safe default)
#         fp16=False,                 # no mixed precision on CPU
#         push_to_hub=False,
#         remove_unused_columns=False,
#         report_to=[],               # disable default logging integrations to avoid extra deps
#     )

# from transformers import TrainingArguments

# training_args = TrainingArguments(
#     output_dir="./models/facial_emotion_vit",
#     per_device_train_batch_size=4,
#     per_device_eval_batch_size=8,
#     num_train_epochs=1,
#     fp16=False,               # CPU only
#     # evaluation_strategy="epoch",
#     # save_strategy="epoch",
#     dataloader_num_workers=0,
#     logging_steps=10,
# )

# from transformers import TrainingArguments

# training_args = TrainingArguments(
#     output_dir="./models/facial_emotion_vit",
#     overwrite_output_dir=True,
    
#     # Training settings
#     num_train_epochs=3,  # Increased from 1 for better results
#     per_device_train_batch_size=8,  # Adjust based on your CPU/RAM
#     per_device_eval_batch_size=16,
    
#     # Optimization
#     learning_rate=5e-5,
#     weight_decay=0.01,
    
#     # Evaluation and saving
#     do_eval=True,
#     do_train=True,
#     save_strategy="epoch",
#     save_total_limit=2,  # Keep only 2 best checkpoints
    
#     # Logging
#     logging_dir="./logs",
#     logging_steps=50,
    
#     # CPU settings
#     fp16=False,  # CPU doesn't support fp16
#     dataloader_num_workers=0,  # 0 is safest for CPU
    
#     # Other
#     seed=42,
#     remove_unused_columns=False,  # Important for custom datasets
# )
from transformers import TrainingArguments

# OPTIMIZED FOR 3-5 HOUR CPU TRAINING
# With balanced subset (300 samples per class = 2100 total)
# 1 epoch should complete in 45-60 minutes

training_args = TrainingArguments(
    output_dir="./models/facial_emotion_vit",
    overwrite_output_dir=True,
    
    # TRAINING SETTINGS
    num_train_epochs=5,  # 5 epochs = ~3-5 hours total
    # Adjust based on your needs:
    # - 3 epochs = 2-3 hours (faster, less accurate)
    # - 5 epochs = 3-5 hours (balanced)
    # - 8 epochs = 6-8 hours (better accuracy)
    
    # BATCH SIZES - larger = faster
    per_device_train_batch_size=32,  # Increase to 64 if you have enough RAM
    per_device_eval_batch_size=64,
    
    # OPTIMIZATION
    learning_rate=5e-5,
    weight_decay=0.01,
    
    # LOGGING - reduced frequency saves time
    logging_steps=50,
    logging_first_step=True,
    
    # EVALUATION & SAVING
    eval_strategy="epoch",  # Evaluate after each epoch
    save_strategy="epoch",
    save_total_limit=2,  # Keep best 2 checkpoints
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    
    # CPU SETTINGS
    fp16=False,  # CPU doesn't support fp16
    dataloader_num_workers=0,  # 0 is most stable for CPU
    
    # OTHER
    seed=42,
    remove_unused_columns=False,
    report_to="none",  # Disable wandb/tensorboard
)