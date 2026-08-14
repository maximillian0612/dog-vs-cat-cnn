"""
app.py
------
PROJECT 5: Dog vs Cat CNN

STREAMLIT APPLICATION ONLY. Loads both already-trained models from disk.
No training logic here.

Run:
    streamlit run app.py
"""

import json
import os
from io import BytesIO

import matplotlib.cm as cm
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

from image_utils import IMG_SIZE, CLASS_NAMES, load_and_resize

st.set_page_config(page_title="Dog vs Cat Classifier", page_icon="🐾", layout="centered")

CUSTOM_MODEL_PATH = "models/custom_cnn.keras"
TRANSFER_MODEL_PATH = "models/transfer_mobilenetv2.keras"
METRICS_PATH = "metrics.json"

EXAMPLES = {
    "🐱 Cat 1": "examples/cat_1.jpg",
    "🐱 Cat 2": "examples/cat_2.jpg",
    "🐶 Dog 1": "examples/dog_1.jpg",
    "🐶 Dog 2": "examples/dog_2.jpg",
}


@st.cache_resource
def load_custom_model():
    if not os.path.exists(CUSTOM_MODEL_PATH):
        st.error(f"{CUSTOM_MODEL_PATH} not found. Run `python train.py` first.")
        st.stop()
    return tf.keras.models.load_model(CUSTOM_MODEL_PATH)


@st.cache_resource
def load_transfer_model():
    if not os.path.exists(TRANSFER_MODEL_PATH):
        st.error(f"{TRANSFER_MODEL_PATH} not found. Run `python train.py` first.")
        st.stop()
    return tf.keras.models.load_model(TRANSFER_MODEL_PATH)


@st.cache_resource
def load_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            return json.load(f)
    return None


def gradcam(model, image_array: np.ndarray, conv_layer_name: str, needs_manual_preprocess: bool = False):
    """
    Manual layer-by-layer forward pass inside a GradientTape, rather than
    building a tf.keras.Model(inputs=..., outputs=[intermediate, final]).
    That more "standard" approach was tried first and failed differently
    for each architecture: a loaded Sequential model doesn't reliably
    expose intermediate .output tensors after deserialization, and a
    nested Functional sub-model's .output refers to its own standalone
    graph, not the specific call site inside the parent model. Walking
    the layers explicitly sidesteps both issues.

    needs_manual_preprocess=True is required for the transfer learning
    model specifically: it calls mobilenet_v2.preprocess_input(x), which
    compiles to raw TF ops (TrueDivide, Subtract) rather than a named
    Keras layer -- confirmed via model.get_config(), which shows these
    ops in the true graph even though they're invisible to model.layers.
    Walking model.layers alone silently skips them, feeding the base
    model un-normalized 0-255 pixel values instead of the ~[-1, 1] range
    it was trained on. Caught by comparing this function's output against
    model.predict() on the same input and finding they disagreed (0.875
    vs 0.696) even though both were individually deterministic -- a
    reminder that "no error thrown" and "correct" are not the same thing.
    """
    x = tf.convert_to_tensor(image_array)
    conv_output = None
    with tf.GradientTape() as tape:
        for layer in model.layers:
            if isinstance(layer, tf.keras.layers.InputLayer):
                continue
            x = layer(x, training=False)
            if layer.name == "augmentation" and needs_manual_preprocess:
                x = x / 127.5 - 1.0
            if layer.name == conv_layer_name:
                tape.watch(x)
                conv_output = x
        preds = x
        loss = preds[:, 0]
    grads = tape.gradient(loss, conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_output[0] * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), float(preds.numpy()[0, 0])


def overlay_heatmap(image_array: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    heatmap_resized = tf.image.resize(heatmap[..., np.newaxis], (IMG_SIZE, IMG_SIZE)).numpy().squeeze()
    colored = cm.jet(heatmap_resized)[:, :, :3] * 255
    overlaid = image_array[0] * (1 - alpha) + colored * alpha
    return np.clip(overlaid, 0, 255).astype("uint8")


custom_model = load_custom_model()
transfer_model = load_transfer_model()
metrics = load_metrics()

st.title("🐾 Dog vs Cat Classifier")
st.write(
    "Upload a photo, or try an example, and compare predictions from a "
    "CNN trained from scratch against transfer learning from MobileNetV2."
)

if metrics:
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Custom CNN accuracy", f"{metrics['custom_cnn']['accuracy']:.1%}")
    with col2:
        st.metric("Transfer Learning accuracy", f"{metrics['transfer_learning']['accuracy']:.1%}")

# ----------------------------------------------------------------------
# IMAGE SELECTION -- examples and upload both feed into one session-state
# slot. Upload only overwrites it on a genuinely NEW file (compared by
# Streamlit's own file_id), so clicking an example after a previous
# upload doesn't get silently clobbered on the next rerun.
# ----------------------------------------------------------------------
# ----------------------------------------------------------------------
# IMAGE SELECTION -- examples and upload both feed into one session-state
# slot, storing raw BYTES (not a PIL Image) so the exact same bytes reach
# load_and_resize() for both sources -- PIL is only used afterward, for
# on-screen display. Upload only overwrites the slot on a genuinely NEW
# file (compared by Streamlit's own file_id), so clicking an example
# after a previous upload doesn't get silently clobbered on the next
# rerun.
# ----------------------------------------------------------------------
if "selected_image_bytes" not in st.session_state:
    st.session_state.selected_image_bytes = None
if "last_upload_id" not in st.session_state:
    st.session_state.last_upload_id = None

st.subheader("Try an example")
example_cols = st.columns(4)
for col, (label, path) in zip(example_cols, EXAMPLES.items()):
    if col.button(label, use_container_width=True):
        with open(path, "rb") as f:
            st.session_state.selected_image_bytes = f.read()

uploaded_file = st.file_uploader("...or upload your own cat/dog photo", type=["jpg", "jpeg", "png"])
if uploaded_file is not None and uploaded_file.file_id != st.session_state.last_upload_id:
    st.session_state.selected_image_bytes = uploaded_file.getvalue()
    st.session_state.last_upload_id = uploaded_file.file_id

image_bytes = st.session_state.selected_image_bytes

model_choice = st.radio(
    "Model to use", ["Transfer Learning (MobileNetV2)", "Custom CNN (from scratch)"], horizontal=True
)

if image_bytes is not None:
    display_image = Image.open(BytesIO(image_bytes))
    st.image(display_image, caption="Input image", width=300)
    predict_clicked = st.button("🔍 Classify", type="primary")

    if predict_clicked:
        img_array = load_and_resize(image_bytes)

        if model_choice.startswith("Transfer"):
            model, conv_layer_name, needs_preprocess = transfer_model, "mobilenetv2_1.00_128", True
        else:
            model, conv_layer_name, needs_preprocess = custom_model, "conv2d_3", False

        heatmap, pred = gradcam(model, img_array, conv_layer_name, needs_manual_preprocess=needs_preprocess)
        pred_label = CLASS_NAMES[1] if pred >= 0.5 else CLASS_NAMES[0]
        confidence = pred if pred >= 0.5 else 1 - pred

        emoji = "🐶" if pred_label == "dog" else "🐱"
        st.success(f"### {emoji} Predicted: **{pred_label.capitalize()}** ({confidence:.1%} confidence)")

        st.subheader("Where the model looked (Grad-CAM)")
        overlaid = overlay_heatmap(img_array, heatmap)
        col_orig, col_overlay = st.columns(2)
        with col_orig:
            st.image(img_array[0].astype("uint8"), caption="Resized input (128x128)", use_container_width=True)
        with col_overlay:
            st.image(overlaid, caption="Red/yellow = most influential regions", use_container_width=True)
        st.caption(
            "Grad-CAM: computed from the gradient of the predicted class "
            "with respect to the last convolutional layer's feature maps. "
            "Shows what this specific model looked at for this specific "
            "prediction -- not a general rule, a per-image explanation."
        )
else:
    st.info("Pick an example above or upload a photo to get started.")

st.divider()
st.caption(
    "Models: a CNN trained from scratch (Conv2D/MaxPooling + data "
    "augmentation) vs. transfer learning from MobileNetV2 pretrained on "
    "ImageNet. Trained on a 2,400-image subset of the classic Kaggle Dogs "
    "vs Cats dataset."
)
