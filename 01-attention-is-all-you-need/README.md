# 01 — Attention Is All You Need

A from-scratch PyTorch implementation of the Transformer from [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017), trained to translate **English → German** on WMT14.

Every layer (attention, layer norm, positional encoding, and so on) is written by hand. No `nn.Transformer` or `nn.MultiheadAttention`.

## What's inside

| File | What it does |
| --- | --- |
| `Layers/` | The building blocks: embeddings, positional encoding, multi-head attention, layer norm, feed-forward, output projection |
| `Encoder.py` | One encoder block (self-attention + feed-forward) |
| `Decoder.py` | One decoder block (masked self-attention + cross-attention + feed-forward) |
| `Transformer.py` | The full model: 6 encoder blocks + 6 decoder blocks |
| `Tokenization/` | Trains the BPE tokenizer and tokenizes the dataset |
| `prepare_data.py` | Loads WMT14 from Hugging Face |
| `main.py` | Hyperparameters and training entry point |
| `custom_trainer.py` | The training and validation loop |
| `inference.py` | Translates sentences with a trained checkpoint |
| `unit_tests.ipynb` | Small tests for each layer, plus tokenizer and inference examples |

## Model

The model follows the paper's **base** configuration:

| Setting | Value |
| --- | --- |
| Encoder / decoder blocks | 6 / 6 |
| Model dimension (`d_model`) | 512 |
| Attention heads | 8 |
| Feed-forward dimension | 2048 |
| Dropout | 0.1 |
| Vocabulary | 37,000 (BPE, shared by English and German) |
| Trainable parameters | 63.1M (paper: 65M) |

Training also matches the paper: Adam (β1 = 0.9, β2 = 0.98, ε = 1e-9), the warmup learning-rate schedule with 4,000 warmup steps, and label smoothing of 0.1. The embedding and output projection share the same weights.

## How to run

Run everything from inside this folder.

**1. Install the packages**

```bash
pip install torch transformers tokenizers datasets wandb python-dotenv numpy tqdm pandas
```

**2. Add your Weights & Biases key**

Training logs to Weights & Biases. Create a `.env` file:

```
WANDB_API_KEY=your_key_here
```

**3. Train the tokenizer**

The tokenizer and model weights are not stored in the repo, so you need to build them. Run the **Tokenizer Testing** cell in `unit_tests.ipynb`. It trains a BPE tokenizer on WMT14 and saves it to `en-de-tokenizer/`.

> Note: uncomment the `tokenizer.save(...)` line in `Tokenization/create_tokenizer.py` first. Without it the step fails on a fresh clone.

**4. Train the model**

```bash
python main.py
```

The device is set to `mps` (Apple Silicon). Change `DEVICE` in `main.py` to `cuda` or `cpu` if needed. A checkpoint is saved to `model_artifacts_25p/last.pth` after every epoch.

**5. Translate**

```python
from inference import invoke_model

config = {
    "VOCAB_SIZE": 37000, "D_MODEL": 512, "H": 8, "MAX_LEN": 100,
    "N_Enc": 6, "N_Dec": 6, "DROPOUT": 0.1,
}

outputs = invoke_model(
    "model_artifacts_25p/last.pth",   # trained checkpoint
    "en-de-tokenizer",                # tokenizer folder
    ["good morning", "i am from egypt"],
    config,
)
print(outputs)
```

## Results

Trained on 25% of WMT14 (about 1.1M sentence pairs) for 4 epochs (about 70k steps) on a MacBook with 32 GB of memory.

| Metric | Train | Validation |
| --- | --- | --- |
| Token accuracy | 56.7% | 42.0% |
| Loss | 3.29 | 4.34 |

Sample translations:

| English | Model output |
| --- | --- |
| good morning | heute morgen |
| How are you | wie sie sind? |
| Where are you from | woher kommen sie? |
| good night | guten nacht |
| i am from egypt | ich bin aus ägypten |

The translations are rough but clearly German and close in meaning, which is expected for a short run on a quarter of the data.

## Differences from the paper

The model is the same, but training is scaled down to fit a laptop:

| | Paper | Here |
| --- | --- | --- |
| Training data | Full WMT14 (4.5M pairs) | 25% (about 1.1M pairs) |
| Batch size | About 25,000 tokens | 64 sentence pairs |
| Training length | 100k steps on 8 GPUs | About 70k steps on a MacBook |
| Text | Original casing | Lowercased, cut to 48 tokens |
| Decoding | Beam search | Greedy |
| Evaluation | BLEU | Token accuracy only |
