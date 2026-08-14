# 🐾 Dog vs Cat CNN

Classifies photos as dog or cat, comparing a convolutional neural network
trained entirely from scratch against transfer learning from a MobileNetV2
pretrained on ImageNet — served through a Streamlit app with Grad-CAM
visual explanations for every prediction.

## Overview

| | |
|---|---|
| **Task** | Binary image classification |
| **Models compared** | Custom CNN (from scratch) **vs.** Transfer Learning (frozen MobileNetV2) |
| **Dataset** | 2,400-image curated subset of the classic Kaggle Dogs vs Cats set |
| **Winner** | **Transfer Learning** — 96.3% accuracy, 0.996 ROC-AUC |
| **Runner-up** | Custom CNN — 69.5% accuracy, 0.780 ROC-AUC |

## The headline result

| Metric | Custom CNN | Transfer Learning |
|---|---|---|
| Accuracy | 0.6950 | **0.9633** |
| Precision | 0.6568 | **0.9513** |
| Recall | 0.8167 | **0.9767** |
| F1 | 0.7281 | **0.9638** |
| ROC-AUC | 0.7801 | **0.9963** |

A 27-point accuracy gap, for roughly the same training time per epoch
(~20-25 seconds either way on a single CPU core). The custom CNN has to
learn what an edge, a texture, an ear shape looks like using only ~1,920
training images. The transfer learning model's convolutional base already
knows — it was pretrained on 1.4 million ImageNet images that include many
animal classes — so it only has to learn a small classifier on top of
already-excellent features. This is the same "match model complexity to
what your data can support" principle from Project 2, now visible as a
genuinely dramatic gap rather than a subtle one.

## Dataset

Sourced from `laxmimerit/dog-cat-full-dataset` on GitHub (a mirror of the
classic 25,000-image Kaggle Dogs vs Cats set — Kaggle itself isn't
reachable from every environment, GitHub is more broadly accessible).
Rather than using the full 1.2GB dataset, this project uses a **seeded
random 2,400-image subset** (1,200 cats + 1,200 dogs for training, 300 +
300 held out for testing):

- **Deliberate, not a limitation worth apologizing for.** Full-scale
  training isn't necessary to demonstrate either CNN fundamentals or why
  transfer learning wins — and a smaller, versioned snapshot trains in
  minutes instead of hours on modest hardware, while still being large
  enough for a real (if imperfect) custom CNN and a genuinely strong
  transfer learning result.
- Verified zero corrupt images across a 200-image sample per class before
  committing to this data.

**Data augmentation** (random flip, rotation, zoom) is applied during
training for both models, generating new plausible variations of the
limited training images on the fly, every epoch:

![Augmentation demo](screenshots/augmentation_demo.png)

## Architecture

**Custom CNN** — 4 conv blocks trained entirely from scratch:

```
Input (128x128x3)
   -> Data augmentation (flip/rotate/zoom)
   -> Rescaling (0-1)
   -> [Conv2D -> MaxPooling2D] x4  (32 -> 64 -> 128 -> 128 filters)
   -> Flatten -> Dropout(0.5)
   -> Dense(256, relu) -> Dense(1, sigmoid)
```

**Transfer Learning** — MobileNetV2's convolutional base, frozen, plus a
small trainable head:

```
Input (128x128x3)
   -> Data augmentation (flip/rotate)
   -> preprocess_input (MobileNetV2's expected [-1, 1] range)
   -> MobileNetV2 base (FROZEN -- 2,257,984 params, none trainable)
   -> GlobalAveragePooling2D -> Dropout(0.2)
   -> Dense(1, sigmoid)          <- only 1,281 trainable params
```

The entire accuracy gap above comes from those 1,281 trainable parameters
sitting on top of pretrained features, versus 1.4 million parameters
trying to learn everything from scratch.

## Results

**Where the custom CNN's early layers actually look** (filters ranked by
activation energy — most CNN filters in an undertrained network go
essentially "dead," so showing arbitrary filters mostly shows blank
panels; showing the most-active ones reveals real structure instead):

![Feature maps](screenshots/feature_maps.png)

The first conv layer picks up edges and the cat's silhouette outline; the
second layer starts combining those into more complex, blob-like patterns
— a direct, visual answer to "what does a CNN see?"

**ROC curves, both models on the same axes:**

![ROC curves](screenshots/roc_curves.png)

**Confusion matrices:**

![Confusion matrices](screenshots/confusion_matrices.png)

**Training curves** (transfer learning converges in ~6 epochs; the custom
CNN needs 16 and still tops out far lower):

![Training history - Transfer Learning](screenshots/training_history_transfer_learning.png)
![Training history - Custom CNN](screenshots/training_history_custom_cnn.png)

## Grad-CAM: where the model looked

The app shows a Grad-CAM heatmap for every prediction — the image
equivalent of Project 4's word-level "what drove this prediction" feature.
Computed from the gradient of the predicted class with respect to the
last convolutional layer's feature maps, then overlaid on the original
image:

![Grad-CAM examples](screenshots/gradcam_examples.png)

The dog example shows a clear, centered heatmap. The cat example shows an
almost perfectly flat one, despite a 100.0% confident correct prediction
— and that's a real, documented property of gradient-based Grad-CAM, not
a bug: when a prediction is extremely confident, the sigmoid output
saturates and its gradient with respect to earlier layers shrinks toward
zero, leaving little gradient signal for Grad-CAM to visualize. The
technique is most informative for borderline or moderately-confident
predictions, less so for predictions the model considers "obvious."

## Known Limitations

- **The custom CNN's 69.5% accuracy is a fair reflection of its training
  constraints** (limited data, trained from scratch), not a bug — see the
  Architecture section for why the gap exists.
- **Grad-CAM degrades for very high-confidence predictions** (see above)
  — a real limitation of gradient-based attribution, not specific to this
  implementation.
- **128x128 resolution** trades detail for speed; a higher-resolution
  model would likely improve the custom CNN especially, at the cost of
  much longer training time on CPU-only hardware.
- **A 2,400-image subset**, not the full 25,000 — see Dataset above for
  why that's a deliberate choice, not an oversight.

## Real Bugs Found and Fixed While Building This

Worth documenting honestly rather than presenting a falsely clean build
process:

1. **PIL vs. TensorFlow image resizing produced different pixel values**
   for the same image (different default interpolation algorithms),
   shifting a real prediction by 0.14 in probability — enough to flip
   borderline cases. Fixed by using `tf.image.resize` in `image_utils.py`
   for both training and serving, matching exactly what
   `image_dataset_from_directory` uses internally, instead of PIL's
   `.resize()`.
2. **A silent preprocessing skip in the Grad-CAM implementation.**
   MobileNetV2's `preprocess_input` compiles to raw TensorFlow ops
   (`TrueDivide`, `Subtract`) rather than named Keras layers — confirmed
   via `model.get_config()`, which shows these ops in the true graph even
   though `model.layers` doesn't list them. A manual layer-by-layer
   Grad-CAM reconstruction was silently skipping them, feeding the frozen
   MobileNetV2 base un-normalized 0-255 pixel values instead of the
   ~[-1, 1] range it was trained on. Caught by comparing the Grad-CAM
   function's prediction against `model.predict()` on the same image and
   finding they disagreed (0.875 vs. 0.696) even though each was
   individually consistent — a reminder that "runs without error" and
   "correct" are not the same claim.
3. **An uninformative feature-map visualization** — showing filters by
   raw array index mostly displayed blank panels (dead ReLU units, a real
   and common phenomenon). Fixed by ranking filters by activation energy
   and showing the most-active ones instead, which reveals real structure
   without hiding that dead units exist elsewhere in the layer.

## Project Structure

```
dog-vs-cat-cnn/
├── image_utils.py               # Shared image loading (train.py + app.py both import this)
├── train.py                     # Trains + compares both models
├── app.py                       # Streamlit app: predicts with either model, Grad-CAM for both
├── dogs-vs-cats-data.zip        # Curated 2,400-image dataset (extract into data/ before training)
├── data/                        # Created by extracting the zip above
│   ├── train/{cats,dogs}/
│   └── test/{cats,dogs}/
├── examples/                    # 4 sample images for the app's quick-try buttons
├── models/
│   ├── custom_cnn.keras
│   └── transfer_mobilenetv2.keras
├── weights/                     # MobileNetV2 ImageNet weights, auto-downloaded + cached by train.py
├── metrics.json
├── requirements.txt
├── README.md
├── notebooks/
│   └── exploration.ipynb        # Not built yet
└── screenshots/
```

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Extract the dataset (one-time setup -- unlike earlier projects, this
#    data doesn't auto-download, see "Why a zip?" below)
unzip dogs-vs-cats-data.zip -d data

# 3. Train both models (downloads + caches MobileNetV2 ImageNet weights on
#    first run; full run takes roughly 10-15 minutes on CPU)
python train.py

# 4. Launch the app
streamlit run app.py
```

Optional flags for `train.py`: `--epochs-custom`, `--epochs-transfer`,
`--batch-size`, `--random-state`.

**Why a zip instead of auto-download, unlike every previous project?**
Image datasets are large. The full source repo is 1.2GB; this project
only needs ~6% of it. Rather than have every user download 1.2GB to use
65MB, the curated subset ships as a fixed, versioned snapshot — which also
means results stay exactly reproducible regardless of what the live
source repo does in the future. `train.py` still auto-downloads the
MobileNetV2 weights (9.4MB, from a stable GitHub release, cached after
first run) — that part follows the same pattern as every earlier project.

**Common issues:**
- `FileNotFoundError` mentioning `data/train/cats` → extract
  `dogs-vs-cats-data.zip` into `data/` first (step 2 above).
- `models/*.keras not found` when launching the app → run `python
  train.py` first, and run `streamlit run app.py` from inside the
  `dog-vs-cat-cnn/` folder.
- `storage.googleapis.com` connection errors → shouldn't happen (this
  project uses a GitHub-hosted mirror specifically to avoid that host),
  but if your network blocks GitHub release assets too, the weights
  download will fail; see `MOBILENET_WEIGHTS_URL` in `train.py`.

## Tech Stack

Python · TensorFlow/Keras · scikit-learn · Pillow · Matplotlib · Streamlit

## Key Engineering Decisions

- **Shared `image_utils.py`**, with image decode/resize logic that
  exactly matches what `image_dataset_from_directory` uses internally —
  not "close enough," verified to produce bit-identical predictions (see
  Bugs Found above).
- **Data augmentation** applied only during training (`training=False`
  correctly disables it at inference for both models) to combat
  overfitting on a limited dataset.
- **EarlyStopping with `restore_best_weights=True`** on both models,
  monitoring validation loss.
- **`tf.keras.utils.set_random_seed()`** for full reproducibility, a
  lesson carried over from Project 4.
- **A versioned, curated dataset snapshot** instead of a live re-download
  of the full source — see "Why a zip?" above.
- **Honest interpretability**: the README documents Grad-CAM's real
  limitation (vanishing gradients at high confidence) rather than only
  showing the one example that looks best.

---

*Part of a 7-project AI/ML portfolio building toward AI/ML Engineer
internship readiness. Project 1: MNIST (dense neural network). Project 2:
Iris (multiclass logistic regression). Project 3: House Price Prediction
(regression, Ridge/Lasso). Project 4: IMDb Sentiment Analysis (TF-IDF vs.
neural embeddings).*
