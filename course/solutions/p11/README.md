# Project 11: See clothes, a Fashion-MNIST classifier

Train a convolutional network on your GPU that recognizes clothes in photos, evaluate it
honestly, and document what it can and can't do. Fashion-MNIST has 70,000 grayscale images,
28 x 28 pixels, of ten kinds of clothing. It was made as a harder replacement for the
handwritten digits: a simple network gets about 85% right, and you'll need a real CNN for 91%.

Get the data first, from the repository's top folder: `uv run pfz data fashion`.

## What it must do

1. **`model.py`** defines:
   - `CLASSES`, the ten class names (given);
   - `MEAN` and `STD`: the mean and standard deviation of all the training pixels, scaled to
     0..1. Calculate them from the data, and write them in to three decimal places;
   - `prepare(images)`, which turns a uint8 tensor of shape (N, 28, 28) into the network's input:
     floats of shape (N, 1, 28, 28), scaled to 0..1 and then normalized with `(x - MEAN) / STD`;
   - `build_model()`, which returns your network: (N, 1, 28, 28) in, (N, 10) logits out, with
     at most 1,000,000 parameters.
2. **`train.py`** trains the network when you run `uv run python train.py` from this folder. It
   uses the GPU when there is one, holds out 5,000 training images for validation, uses data
   augmentation, and saves the weights with the best validation accuracy to `checkpoint.pt`
   with `torch.save(model.state_dict(), ...)`. The checkpoint must be under 10 MB.
3. **Accuracy:** your saved model must classify at least **91%** of the 10,000 *test* images
   correctly. Use the test images only to measure the final model, never to choose settings:
   that's what the validation images are for. Otherwise your 91% is an overestimate.
4. **`predict.py`** has `predict(images)`, which takes a uint8 NumPy array or tensor of shape
   (N, 28, 28) and returns a list of N class names. It loads the checkpoint only once, however
   often it's called.
5. **`REPORT.md`** has three sections:
   - `## Results`: your test accuracy as a percentage, how the training and validation curves
     behaved, and how long an epoch took on your GPU;
   - `## Mistakes`: what the confusion matrix shows (which classes get mixed up, and why you
     think so), with examples;
   - `## Model card`: what the model is for and not for, the data it learned from, how it was
     evaluated, and its limitations.
6. Commit `checkpoint.pt` along with your code. The repository's `.gitignore` allows this one
   model file, and the course's checks evaluate it.

`evaluate.py` is written for you: once you've trained, run `uv run python evaluate.py` for the
test accuracy, the accuracy of each class, the confusion matrix and pictures of mistakes.

## Hints

- Start from your `SmallCNN` from Module 35. Wider layers (32 and 64 filters) and a hidden Linear
  layer usually add a couple of percent.
- Put the whole dataset on the GPU once, as Module 35, Lesson 2 shows, and training is fast.
- If validation accuracy stops improving while the training loss keeps falling, the model is
  overfitting: add augmentation or dropout, or train for fewer epochs.
- A learning-rate schedule such as `OneCycleLR` often adds the last percent.
- Run `uv run pfz check p11` from the repository's top folder to check everything.
