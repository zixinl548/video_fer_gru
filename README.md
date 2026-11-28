# GRU over CNN Features for Video Classification

A video classification pipeline: a pretrained CNN embeds sampled frames, and a GRU models
the sequence of embeddings, tested on a small public action dataset. The same CNN + GRU
design is used for the DAiSEE comparator in
[daisee-confusion-comparator](https://github.com/zixinl548/daisee-confusion-comparator).

## Three experiments
- MobileNetV2 + GRU
- MobileNetV2 + Bidirectional GRU
- EfficientNetB0 + GRU

The backbone and the GRU direction are set at the top of `src/train_gru.py`
(`BACKBONE`, `BIDIRECTIONAL`).

## How to run
From the repository root, with the videos in `train/` and `test/`:

```
python src/train_gru.py
```

`train.csv` and `test.csv` list the video file names and class labels.

## Dataset
The UCF101 top-5 subset from the Keras video classification example. Due to file size
limitations, the videos are not included in this repository.
