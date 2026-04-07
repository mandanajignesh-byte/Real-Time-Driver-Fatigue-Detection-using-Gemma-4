# Real-Time Driver Fatigue Detection using Gemma 4

A vision-language model fine-tuned on 13,000+ driver face images to generate natural language fatigue assessments — not just a binary label, but a score, visual observations, and actionable recommendations.

[![Demo](https://img.shields.io/badge/🤗%20Live%20Demo-HuggingFace%20Space-blue)](https://huggingface.co/spaces/Jignesh2619/fatigue-detection-demo)
[![Model](https://img.shields.io/badge/🤗%20Model-LoRA%20Adapter-purple)](https://huggingface.co/Jignesh2619/gemma4-fatigue-detection-lora-v3)
[![Dataset](https://img.shields.io/badge/🤗%20Dataset-13k%20samples-green)](https://huggingface.co/datasets/Jignesh2619/fatigue-detection-v3)
[![Kaggle](https://img.shields.io/badge/Kaggle-Writeup-orange)](https://www.kaggle.com/competitions/gemma-4-good-hackathon/writeups/real-time-driver-fatigue-detection-using-gemma-4)
[![YouTube](https://img.shields.io/badge/YouTube-Demo%20Video-red)](https://www.youtube.com/watch?v=g-O78izIAh4)

---

## What it does

Given a driver face image, the model produces:

```
The driver's eyes appear nearly closed, indicating critical drowsiness.
The driver's mouth is open, suggesting active yawning.

Fatigue Score: 9.2/10
Fatigue Level: HIGH
Assessment: Driver showing significant drowsiness. Immediate action required.
Recommendations:
- Your eyes are critically close to shut — pull over immediately.
- Active yawning detected — your body is demanding sleep.
- Do not rely on caffeine as a substitute for sleep.
```

---

## Architecture

```
Driver face image
      │
      ▼
MediaPipe FaceMesh (468 landmarks)
      │
      ├── Eye Aspect Ratio (EAR)  ──→ eye closure metric
      └── Mouth Aspect Ratio (MAR) ──→ yawning metric
                │
                ▼
      Deterministic score formula
      base + EAR penalty + MAR bonus → score (1-10)
                │
                ▼
      Gemma 4 E2B (LoRA fine-tuned)
      image + metrics + question → natural language assessment
                │
                ▼
      Modal serverless T4 endpoint
                │
                ▼
      Gradio demo (HuggingFace Spaces)
```

---

## Dataset

Three public datasets combined into 13,000+ training samples:

| Source | Type | Samples |
|--------|------|---------|
| Driver Drowsiness Dataset (DDD) | Images — Drowsy / Non-Drowsy folders | ~5,900 |
| YawDD Driving State | Images + YOLO labels | ~5,000 |
| YawDD Video Dataset | .avi videos → 1fps frame extraction | ~2,100 |

Each sample contains:
- `image` — driver face (JPEG compressed)
- `question` — randomly sampled from 5 variants (to prevent format memorization)
- `answer` — visual observations + deterministic score + dynamic recommendations

Score formula:
```python
base = 7.0 if drowsy else 2.0
ear_penalty = max(0, (0.25 - EAR) * 20)
mar_bonus = max(0, (MAR - 0.30) * 5)
score = clip(base + ear_penalty + mar_bonus, 1.0, 10.0)
```

Dataset on HuggingFace: [`Jignesh2619/fatigue-detection-v3`](https://huggingface.co/datasets/Jignesh2619/fatigue-detection-v3)

---

## Model

- Base model: `unsloth/gemma-4-E2B-it` (2B active params, 4-bit quantized)
- Fine-tuning: LoRA with rank 16, alpha 16, all linear layers
- Trainable parameters: 29.8M / 5.1B (0.58%)
- Training steps: 1,400
- Final validation loss: 0.146
- Tracked with: Weights & Biases

LoRA adapter: [`Jignesh2619/gemma4-fatigue-detection-lora-v3`](https://huggingface.co/Jignesh2619/gemma4-fatigue-detection-lora-v3)

---

## Training configuration

```python
SFTConfig(
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,   # effective batch size = 8
    learning_rate=5e-5,
    max_grad_norm=0.3,
    lr_scheduler_type="cosine",
    warmup_steps=50,
    max_steps=2000,
    optim="adamw_8bit",
    eval_strategy="steps",
    eval_steps=100,
    push_to_hub=True,                # checkpoint saved every 100 steps
    hub_strategy="checkpoint",
)
```

---

## Running inference

### Using the HuggingFace Space

Visit [https://huggingface.co/spaces/Jignesh2619/fatigue-detection-demo](https://huggingface.co/spaces/Jignesh2619/fatigue-detection-demo) — supports both image upload and video upload.

### Using the Modal endpoint

```python
import requests
import base64

with open("driver_face.jpg", "rb") as f:
    image_bytes = f.read()

response = requests.post(
    "https://jigneshmandana19--fatigue-detection-analyze-web.modal.run",
    json={"image": base64.b64encode(image_bytes).decode()},
    timeout=300
)

print(response.json()["assessment"])
```

### Local inference

```python
from unsloth import FastVisionModel
from PIL import Image

model, processor = FastVisionModel.from_pretrained(
    "Jignesh2619/gemma4-fatigue-detection-lora-v3",
    load_in_4bit=True,
)
FastVisionModel.for_inference(model)

image = Image.open("driver_face.jpg").convert("RGB")
question = "Analyze this driver's fatigue level and provide a score with recommendations."

messages = [{
    "role": "user",
    "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": question}
    ]
}]

input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
inputs = processor(image, input_text, return_tensors="pt").to("cuda")

outputs = model.generate(**inputs, max_new_tokens=300, do_sample=False)
result = processor.decode(outputs[0], skip_special_tokens=True)
print(result.split("model")[-1].strip())
```

---

## Project structure

```
├── fatigue-dataset-v3/          # dataset building notebook (Kaggle CPU)
│   ├── Cell 1-4                 # installs, paths, mediapipe setup
│   ├── Cell 5                   # answer generator (score + recommendations)
│   ├── Cell 6                   # image processing + augmentation
│   ├── Cell 7-10                # loaders: DDD, YawDD-state, YawDD videos
│   ├── Cell 11                  # merge all rows
│   └── Cell 12                  # push to HuggingFace via PyArrow
│
├── fatigue-training-v3/         # training notebook (Kaggle GPU T4x2)
│   ├── Cell 1-4                 # installs (Unsloth + dependencies)
│   ├── Cell 5                   # HuggingFace login
│   ├── Cell 6                   # load dataset v3
│   ├── Cell 7                   # load Gemma 4 E2B
│   ├── Cell 8                   # LoRA adapters
│   ├── Cell 9                   # format dataset into conversation format
│   ├── Cell 10                  # wandb init
│   ├── Cell 11                  # SFTTrainer setup
│   ├── Cell 11b                 # trainer.train()
│   └── Cell 12                  # push adapter to HuggingFace
│
└── inference.py                 # Modal serverless endpoint
```

---

## Demo

```
app.py          # Gradio interface (image + video tabs)
requirements.txt
```

Deployed at: [https://huggingface.co/spaces/Jignesh2619/fatigue-detection-demo](https://huggingface.co/spaces/Jignesh2619/fatigue-detection-demo)

---

## Requirements

```
unsloth
transformers
peft
accelerate
bitsandbytes
mediapipe==0.10.13
opencv-python-headless
datasets
huggingface_hub>=1.5.0
Pillow
tqdm
pyarrow
modal
gradio
wandb
```

---

## Key engineering decisions

**Why VLM over a classifier?** A classifier outputs a label. A VLM outputs an explanation. For driver safety, knowing *why* the system thinks you're drowsy and *what to do* matters more than a binary output.

**Why deterministic scores?** The first training run used random scores within a range — the model memorized the format in 100 steps and stopped improving. Grounding the score in actual EAR/MAR values gave the model a meaningful signal to learn from.

**Why PyArrow for dataset upload?** Loading 13,000 PIL images into RAM caused repeated OOM crashes. Writing JPEG-compressed bytes directly to Parquet, uploading immediately, and deleting before the next batch kept peak RAM under 500MB.

**Why push_to_hub during training?** Kaggle sessions timeout after 12 hours. Without checkpoint pushing, a session death means retraining from scratch. With `hub_strategy="checkpoint"`, every 100 steps are safe on HuggingFace.

---

## Limitations

- Trained on laboratory-style face crops, not real dashcam footage
- No MODERATE fatigue class — only alert and drowsy
- 1,400 training steps (target was 2,000 — Kaggle session limit)
- EAR/MAR thresholds are heuristics, not clinically validated

---

## Submission

Built for the [Gemma 4 Impact Challenge](https://www.kaggle.com/competitions/gemma-4-good-hackathon) on Kaggle.

Full writeup: [kaggle.com/competitions/gemma-4-good-hackathon/writeups/real-time-driver-fatigue-detection-using-gemma-4](https://www.kaggle.com/competitions/gemma-4-good-hackathon/writeups/real-time-driver-fatigue-detection-using-gemma-4)
