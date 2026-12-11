# /// script
# dependencies = ["numpy", "pillow"]
# ///
"""Classify an image with the mobilenet model from the quickstart.

Usage: python predict.py newt.jpg
"""

import json
import sys
import urllib.request

import numpy as np
from PIL import Image

# ANCHOR: preprocess
# MobileNetV2 expects a 224x224 RGB image, scaled to [0, 1] and normalized with the
# ImageNet mean and standard deviation, channels first.
image = Image.open(sys.argv[1]).convert("RGB")
scale = 256 / min(image.size)
image = image.resize((round(image.width * scale), round(image.height * scale)))
left, top = (image.width - 224) // 2, (image.height - 224) // 2
image = image.crop((left, top, left + 224, top + 224))
pixels = np.asarray(image, dtype=np.float32) / 255
pixels = (pixels - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
batch = pixels.transpose(2, 0, 1)[np.newaxis].astype(np.float32)  # [1, 3, 224, 224]
# ANCHOR_END: preprocess

# ANCHOR: request
request = {
    "inputs": [
        {
            "name": "input",
            "datatype": "FP32",
            "shape": list(batch.shape),
            "data": batch.flatten().tolist(),
        }
    ]
}
response = urllib.request.urlopen(
    "http://localhost:3000/v2/models/mobilenet/infer",
    data=json.dumps(request).encode(),
)
output = json.load(response)["outputs"][0]
# ANCHOR_END: request

# The model returns one score per ImageNet class: show the 3 highest.
logits = np.array(output["data"])
probabilities = np.exp(logits - logits.max())
probabilities /= probabilities.sum()
labels = [line.split(" ", 1)[1].strip() for line in open("synset.txt")]
for index in probabilities.argsort()[::-1][:3]:
    print(f"{probabilities[index]:6.1%}  {labels[index]}")
