"""
image_utils.py
--------------
Shared image constants and loading, imported by BOTH train.py and app.py.

Actual pixel preprocessing (0-1 rescaling for the custom CNN, MobileNetV2's
specific preprocess_input for the transfer learning model) is baked
directly into each saved model as Keras layers -- not duplicated here.
app.py only needs to decode and resize an image to IMG_SIZE and hand it to
a model; the model handles the rest internally.

IMPORTANT: image DECODING/RESIZING must match training exactly, not just
"look similar." tf.keras.utils.image_dataset_from_directory decodes and
resizes images using TensorFlow's own ops (bilinear interpolation).
PIL's Image.resize() was tried first and uses a DIFFERENT default
interpolation algorithm -- verified empirically to shift a real
prediction by 0.14 in probability for the same source image, enough to
flip borderline cases across the decision threshold. Using tf.image
operations here, identical to what the training pipeline uses, is what
actually fixes that rather than just reducing it.
"""

import numpy as np
import tensorflow as tf

IMG_SIZE = 128
# Matches Keras's image_dataset_from_directory, which assigns labels by
# alphabetically sorting subfolder names: "cats" < "dogs" -> cat=0, dog=1.
CLASS_NAMES = ["cat", "dog"]


def load_and_resize(file_bytes: bytes) -> np.ndarray:
    """
    Takes raw image file bytes (from an open('rb') file or a Streamlit
    UploadedFile's .getvalue()), returns a (1, IMG_SIZE, IMG_SIZE, 3)
    float32 array in raw 0-255 range -- ready to feed directly into
    either saved model. Uses the same decode + bilinear resize ops as
    image_dataset_from_directory for exact train/serve consistency.
    """
    img = tf.io.decode_image(file_bytes, channels=3, expand_animations=False)
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE], method="bilinear")
    img = tf.expand_dims(img, axis=0)
    return img.numpy()
