# Metaphor Project

A PyTorch + BERT project for **token-level metaphor detection** and **novelty prediction**.

The model is a multitask sequence tagger built on top of **`bert-base-cased`**. It predicts:

- **Metaphoricity**: binary label per token
- **Novelty**: continuous score per token in the range `[-1, 1]`

This repository includes training, evaluation, inference, and data processing utilities for working with the VU Amsterdam metaphor dataset and an additional inference corpus.

---

## Overview

The project uses a shared BERT encoder with two prediction heads:

- a **sigmoid** head for token-level metaphoricity classification
- a **tanh** head for token-level novelty regression

Training combines the two objectives into a weighted multitask loss. Evaluation reports:

- **Precision / Recall / F1** for metaphoricity
- **Pearson's r / MAE** for novelty

---

## Features

- BERT-based token representation with `bert-base-cased`
- Joint learning of metaphor classification and novelty regression
- Support for train / validation / test splits
- Inference script for generating predictions on an external corpus
- TSV export for downstream analysis and error inspection

---

## Model Architecture

The core model is defined in `models.py`:

- backbone: `BertModel.from_pretrained("bert-base-cased")`
- shared dropout layer
- linear head for **metaphoricity**
- linear head for **novelty**
- output activations:
  - `sigmoid` for metaphoricity
  - `tanh` for novelty

At inference time, the model predicts at the BERT subword level and then maps predictions back to the original token sequence.

---

## Repository Structure

```text
.
├── data.py         # dataset loading, tokenization, batching
├── models.py       # BERT multitask model
├── train.py        # training loop
├── evaluate.py     # evaluation metrics and trace export
├── inference.py    # batch inference on external corpus
├── main.py         # training entrypoint
└── data/           # expected dataset directory (not included here)
```

---

## How It Works

### 1. Data loading

`data.py` loads the following files from `data/`:

- `VUA_train_small.csv`
- `VUA_validation.csv`
- `VUA_test.csv`
- `VUA_novelty_scores.csv`

The loader:

1. reads metaphor labels from token prefixes such as `M_` and `L_`
2. aligns novelty scores with sentence tokens
3. tokenizes sentences using `BertTokenizer.from_pretrained("bert-base-cased")`
4. expands word-level labels to BERT subword pieces
5. creates PyTorch `DataLoader` objects for train / dev / test

### 2. Training

`main.py`:

1. parses training hyperparameters
2. sets random seeds
3. loads train / validation / test data
4. initializes `MetaphorModel`
5. trains with the multitask loss
6. evaluates on the test set
7. saves the trained model as `model.pt`

### 3. Evaluation

`evaluate.py` computes:

- **Metaphoricity**: `precision_recall_fscore_support(..., average="binary")`
- **Novelty**: `scipy.stats.pearsonr` and `mean_absolute_error`

It can also save detailed prediction traces to a TSV file.

### 4. Inference

`inference.py` loads a saved model and runs prediction on:

- `data/met_hippocorpus.csv`

It writes results to a TSV file (default: `output_hippo.tsv`).

---

## Installation

### Requirements

Install the main dependencies:

```bash
pip install torch transformers numpy scipy scikit-learn
```

Depending on your environment, you may also want a CUDA-enabled PyTorch build.

---

## Expected Data Files

This code expects a `data/` directory containing at least:

```text
data/
├── VUA_train_small.csv
├── VUA_validation.csv
├── VUA_test.csv
├── VUA_novelty_scores.csv
└── met_hippocorpus.csv   # for inference
```

### Expected label conventions

From the code:

- metaphor labels are derived from token prefixes:
  - `M_` → metaphorical token
  - `L_` → literal token
  - unlabeled token → ignored (`-2`)
- novelty labels are continuous values associated with tokens
- ignored positions are marked with `-2`

---

## Training

Run training with:

```bash
python main.py
```

Example with custom arguments:

```bash
python main.py \
  --lr 3e-5 \
  --seed 1 \
  --batch_size 32 \
  --train_steps 1000 \
  --metaphor_weight 0.8 \
  --alpha 0.5 \
  --beta 0.5 \
  --output output.tsv
```

### Training arguments

| Argument | Default | Description |
|---|---:|---|
| `--lr` | `3e-5` | learning rate |
| `--seed` | `1` | random seed |
| `--metaphor_weight` | `0.8` | positive-class weighting for metaphor loss |
| `--batch_size` | `32` | batch size |
| `--train_steps` | `1000` | number of optimization steps |
| `--output` | `output.tsv` | output filename for test predictions |
| `--alpha` | `0.5` | weight for metaphor task loss |
| `--beta` | `0.5` | weight for novelty task loss |

### Training outputs

After training:

- the test split is evaluated
- predictions may be written to the output TSV
- the model is saved as:

```text
model.pt
```

---

## Inference

Run inference with a trained model:

```bash
python inference.py --model_name model.pt --output output_hippo.tsv
```

### Inference arguments

| Argument | Default | Description |
|---|---:|---|
| `--model_name` | `model.pt` | path to trained model |
| `--output` | `output_hippo.tsv` | prediction output file |

When `no_labels=True`, the output file contains:

```text
sentences    prediction_metaphoricity    prediction_novelty
```

---

## Evaluation Output Format

When labels are available, exported TSV rows contain:

```text
sentences    target_metaphoricity    prediction_metaphoricity    target_novelty    prediction_novelty
```

This is useful for:

- manual error analysis
- downstream visualization
- debugging token alignment
- comparing metaphor and novelty behavior side by side

---

## Training Objective

The training loop combines two losses:

- **Metaphoricity loss**: binary cross-entropy
- **Novelty loss**: mean squared error

Final loss:

```text
loss = alpha * metaphoricity_loss + beta * novelty_loss
```

This makes the project a straightforward multitask learning setup.

---

## Reproducibility

`main.py` sets seeds for:

- Python `random`
- NumPy
- PyTorch CPU
- PyTorch CUDA

It also disables some cuDNN nondeterministic behavior to make training more reproducible.

---

## Notes and Current Limitations

A few implementation details are worth reviewing before using this as a production-ready repository:

1. The current training function returns `model`, even though `main.py` stores it in a variable named `best_model`.
2. `inference.py` uses `corpus.readline()` on a `csv.reader` object, which should usually be replaced with `next(corpus)`.
3. The training iterator uses `train_iter.next()`, which may require adjustment depending on the PyTorch / Python iterator behavior in your environment.
4. The repository assumes all required CSV files already exist under `data/`.
5. The saved model is loaded with `torch.load(...)`, so model loading depends on a compatible code environment.

---

## Suggested Improvements

If you continue developing this project, good next steps would be:

- add `requirements.txt`
- add dataset format documentation with examples
- save checkpoints during training
- track the best validation model explicitly
- add unit tests for data alignment and label mapping
- add a configuration file instead of hard-coded paths
- add support for Hugging Face model checkpoints and modern serialization

---

## Citation / Acknowledgment

If you use this repository in research, consider documenting:

- the exact VUA split used
- the novelty score source
- the pretrained encoder version
- the final hyperparameters and random seed

---

## License

Add your preferred license, for example:

- MIT
- Apache-2.0

