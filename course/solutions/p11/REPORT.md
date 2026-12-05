# Project 11 report

## Results

The final model classifies **93.6%** of the 10,000 Fashion-MNIST test images correctly
(93.58%). It is a CNN with four 3 x 3 convolutional layers (32, 32, 64 and 64 filters, each with
batch normalization and ReLU, and max pooling after each pair), then dropout, a hidden layer of
128 units and the output layer: 468,010 parameters, a 1.9 MB checkpoint.

Training used 55,000 images, with 5,000 held out for validation, for 15 epochs: AdamW
(learning rate 3e-3, weight decay 5e-4) with a one-cycle learning-rate schedule, label
smoothing of 0.05, random mirroring and shifts of up to 2 pixels, and bfloat16 mixed precision
on the GPU. Validation accuracy rose quickly to 90% by epoch 5 and then slowly to 93.6% at
epoch 15, as the learning rate fell; the best epoch's weights were saved. Validation accuracy
never dropped while training loss kept falling, so the augmentation and dropout kept
overfitting in check. On a 4-core CPU an epoch took about 35 seconds; on a GPU it takes a few.

The test set was used once, for the number above, after every choice had been made with the
validation set.

## Mistakes

![confusion matrix](confusion.png)

Six classes are recognized more than 96% of the time: trousers and bags (99.0%), sandals,
sneakers and ankle boots. The errors concentrate in the upper-body garments:

- **Shirts** are the weakest class (78.2%). They are mistaken for T-shirts (88 times), coats
  (69) and pullovers (37). At 28 x 28 pixels in grayscale, the details that separate them,
  such as buttons, collars and fabric, are only a few pixels wide or invisible.
- **T-shirts** are called shirts 74 times, the same confusion in the other direction.
- **Pullovers and coats** are confused with each other (36 and 22 times): both are long-sleeved
  and similar in outline, and a coat's opening is often too faint to see.
- Among shoes, **ankle boots** are sometimes called sneakers (30): low ankle boots and high
  sneakers really do look alike.

Looking at the mistakes (`mistakes.png`), several are genuinely ambiguous to a human too, and a
few look mislabelled. That puts a ceiling on how accurate any model can be on this dataset.

## Model card

- **What it's for:** classifying small, centred, grayscale product photos of clothing into the
  ten Fashion-MNIST classes, as a learning exercise and a baseline. It is not for real-world
  photos, for making decisions about people, or for any use where mistakes are costly.
- **Training data:** Fashion-MNIST (Zalando Research, 2017, MIT License): 60,000 training and
  10,000 test images of Zalando products, 28 x 28 pixels, 6,000 training images per class. The
  photos are centred on a plain background, with one item each. They show catalogue products,
  which aren't representative of all clothing, styles or cultures.
- **Evaluation:** accuracy on the official 10,000-image test set, measured once (93.6%), plus a
  per-class breakdown and a confusion matrix. Every class has 1,000 test images, so overall
  accuracy isn't skewed by an imbalance between classes.
- **Limitations:** it is weakest on shirts (78%) and confuses similar upper-body garments. It
  will do badly on images unlike the training data: in color, off-centre, cluttered, photographed
  at an angle, at a different resolution, or of clothing from categories it has never seen. It
  always answers with one of its ten classes, even for an image that isn't clothing at all, so
  any real use would need to detect inputs it shouldn't classify.
