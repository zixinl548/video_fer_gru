# GRU over CNN Features for Video Classification

A video classification pipeline: a pretrained CNN embeds sampled frames, and a GRU models
the sequence of embeddings, tested on a small public action dataset. The same CNN + GRU
design is used for the DAiSEE comparator in
[daisee-confusion-comparator](https://github.com/zixinl548/daisee-confusion-comparator).

## Results

Test accuracy on 224 held-out videos (five classes, 594 training videos):

| Model | Test accuracy |
|---|---:|
| MobileNetV2 + GRU | 93.75% |
| MobileNetV2 + Bidirectional GRU | 95.09% |
| EfficientNetB0 + GRU | **98.66%** |

The stronger backbone matters more than making the GRU bidirectional. This was the starting
point for the CNN + GRU comparator later trained on DAiSEE, where the task is much harder.

The backbone and the GRU direction are set at the top of `src/train_gru.py`
(`BACKBONE`, `BIDIRECTIONAL`).

## How to run
From the repository root, with the videos in `train/` and `test/`:

```
pip install -r requirements.txt
python src/train_gru.py
```

`train.csv` and `test.csv` list the video file names and class labels.

## Dataset
A five-class subset of UCF101 (CricketShot, PlayingCello, Punch, ShavingBeard, TennisSwing)
from the Keras video classification example. Due to file size
limitations, the videos are not included in this repository.
