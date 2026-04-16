---

# 🐦 BirdCLEF+ 2026 — Perch CPU Experimentation

This repository contains experiments and inference pipelines using the **Google Perch bird vocalization classifier (CPU version)** for the **BirdCLEF+ 2026 Kaggle competition**. The goal is to explore and tinker with Perch-based embeddings and predictions for bird audio classification.

---

## 📌 Overview

The project uses a pre-trained TensorFlow **SavedModel (Perch v2 CPU)** to:

* Process long-form bird audio recordings
* Split audio into fixed-length segments
* Run inference using Perch’s serving signature
* Map outputs to BirdCLEF+ target labels
* Generate submission-ready predictions

This setup is primarily for experimentation, feature understanding, and competition prototyping.

---

## 📁 Repository Structure

```text
.
├── inference.py            # Main inference pipeline (Perch model wrapper)
├── preprocessing.py        # Audio loading + segmentation utilities
├── mapping.py              # Label mapping (BirdCLEF → Perch indices)
├── requirements.txt        # Python dependencies
└── README.md
```

---

## ⚙️ Setup Instructions

### 1. Install dependencies

```bash
pip install tensorflow librosa pandas numpy
```

---

### 2. Download the Perch model (required)

This repository does **not include the model weights** due to size constraints.

You must download the model from Kaggle:

👉 Dataset:
**Google Bird Vocalization Classifier (Perch v2 CPU)**

### Using Kaggle CLI:

```bash
pip install kaggle
kaggle datasets download -d google/bird-vocalization-classifier
unzip bird-vocalization-classifier.zip
```

After extraction, ensure the model path looks like:

```text
tensorflow2/perch_v2_cpu/1/
    ├── saved_model.pb
    ├── variables/
    └── assets/
```

---

### 3. Load the model locally

```python
import tensorflow as tf

model_path = "tensorflow2/perch_v2_cpu/1/"
birdclassifier = tf.saved_model.load(model_path)
```

---

## 🔊 Inference Pipeline

The model processes audio in **5-second windows**:

* Audio is resampled to **32 kHz**
* Split into fixed-length chunks
* Each chunk is passed through Perch
* Outputs are filtered to BirdCLEF target species

Example:

```python
from inference import perch_result

row_ids, predictions = perch_result(audio_input)
```

---

## 🧠 Key Concepts

### Perch Model

A large-scale audio embedding and classification model trained on diverse bioacoustic datasets.

### BirdCLEF Mapping

BirdCLEF labels are mapped to Perch output indices using a lookup table derived from competition metadata.

### Sliding Window Inference

Audio is segmented into multiple time windows (typically 5 seconds each) for temporal prediction.

---

## ⚠️ Notes

* This project is optimized for **CPU inference**
* Model size is large (hundreds of MB to GB)
* Requires careful alignment between Perch outputs and BirdCLEF labels
* Kaggle paths (`/kaggle/input/...`) will not work locally

---

## 🚀 Goal

This repository is intended for:

* Experimenting with Perch embeddings
* Building BirdCLEF submission pipelines
* Understanding large-scale bioacoustic models
* Rapid prototyping for competition workflows

---

## 📜 License & Data

* Model: Provided by Google under Kaggle dataset terms
* Data: BirdCLEF+ competition dataset (Kaggle)
* This repository does not redistribute model weights or competition data

---

## ✨ Acknowledgements

* Google Research Perch team
* BirdCLEF+ Kaggle competition organizers
* Xeno-canto / Macaulay Library datasets (training sources)

---

If you want, I can also:

* turn this into a **professional Kaggle-style README**
* add **badges + results section**
* or rewrite it in a more “research paper” tone for GitHub visibility
