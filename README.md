# GRU over CNN Features for Video Classification
This repository implements a video classification pipeline using pretrained CNN frame embeddings followed by a GRU temporal model.

# Three Experiments
- MobileNetV2 + GRU
- MobileNetV2 + Bidirectional GRU
- EfficientNetB0 + GRU

# How to run
python train_gru.py

# Dataset
The dataset used is the UCF101 top-5 subset from the Keras video classification example. Due to file size limitations, the video dataset is not included in this repository.
