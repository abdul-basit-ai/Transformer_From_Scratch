<div align="center">

# Transformer from Scratch

**A PyTorch study of the encoder–decoder Transformer for English-to-Italian translation.**

[Architecture](#architecture) · [Component check](#try-the-embedding-and-mask) · [Source map](#source-map) · [Project status](#project-status)

</div>

> **Problem.** How does an encoder–decoder Transformer turn an English sentence into Italian, and where does the decoder get its context at each step?
>
> **Approach.** Build the attention and sequence-modeling components explicitly in PyTorch, then connect them to a bilingual dataset and a token-by-token decoder.
>
> **Evidence.** The embedding, sinusoidal position encoding, and causal-mask helper run on a small CPU input. Model assembly and end-to-end training remain in progress. [Try the component check](#try-the-embedding-and-mask).

## Architecture

The encoder turns source tokens into contextual representations. The decoder combines the Italian prefix with those representations through cross-attention, then a vocabulary projection scores the next token. The diagram shows the intended flow through the checked-in components.

```mermaid
flowchart LR
    English["English tokens"] --> Encoder["Encoder<br/>positions · self-attention · feed-forward"]
    Prefix["Italian prefix"] --> Decoder["Decoder<br/>masked self-attention · cross-attention · feed-forward"]
    Encoder -->|source context| Decoder
    Decoder --> Scores["Target vocabulary scores"]
    classDef source fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef target fill:#ede9fe,stroke:#7c3aed,color:#2e1065
    class English,Encoder source
    class Prefix,Decoder,Scores target
```

| Component | What to look for |
| --- | --- |
| [Embeddings and positions](model.py#L7-L39) | Learned token embeddings scaled by $\sqrt{d_\text{model}}$, plus fixed sinusoidal positions. |
| [Attention and blocks](model.py#L65-L169) | Separate query, key, and value projections, along with encoder self-attention and decoder cross-attention wiring. |
| [Sequence construction](dataset.py#L6-L85) | Shifted target labels, padding, and a triangular mask for hiding future target positions. |
| [Experiment configuration](config.py#L4-L19) | English → Italian on OPUS Books, model width 512, batch size 4, and four configured epochs. |

## Try the embedding and mask

From the repository root, use a Python environment with [PyTorch](https://pytorch.org/get-started/locally/) installed. This check uses synthetic token IDs on CPU and requires no dataset download.

```python
import torch
from dataset import causal_mask
from model import InputEmbeddings, PositionalEncoding

tokens = torch.tensor([[1, 4, 3, 2]])
embedding = InputEmbeddings(d_model=8, vocab_size=32)
positions = PositionalEncoding(d_model=8, seq_len=4, dropout=0.0)

with torch.inference_mode():
    encoded = positions(embedding(tokens))

mask = causal_mask(tokens.size(1))
assert encoded.shape == (1, 4, 8)
assert mask.shape == (1, 4, 4)
assert not mask[0, 0, 1] and mask[0, 1, 0]
```

The output shape gives one 8-dimensional vector per input token. The mask check confirms that the first position cannot read the second, while the second can read the first.

## Source map

| File | Purpose |
| --- | --- |
| [model.py](model.py) | Model components and the `Build` assembly function. |
| [dataset.py](dataset.py) | Bilingual dataset wrapper and causal mask helper. |
| [train.py](train.py) | Experimental training entry point with WordLevel tokenization, greedy decoding, TensorBoard logging, and checkpoint code. |
| [config.py](config.py) | Language pair, hyperparameters, tokenizer files, and checkpoint paths. |
| [Notebook](Transformer_Fom_Scratch_Pytorch_Only.ipynb) · [PDF notes](RNN%20to%20Transformers.pdf) | Tutorial-guided exploration and notes covering the path from RNNs to Transformers. |

## Project status

- **Model assembly.** The training script calls an undefined factory, and the encoder block passes one argument to a residual layer that expects two. [Training factory](train.py#L177-L179) · [Encoder block](model.py#L114-L129)
- **Attention and decoding.** The attention forward pass calls a tensor shape as a function. The attention helper also needs masking that takes effect and softmax normalization before value aggregation. Training and greedy decoding pass arguments in a different order than `Transformer.decode` expects. [Attention](model.py#L82-L111) · [Decode method](model.py#L198-L201) · [Training call](train.py#L234-L237)
- **Evaluation.** The training script sketches a 90/10 train–validation split and per-epoch validation on up to two translations. Benchmark scores, translation examples, and trained weights have yet to be published in this repository. [Split and validation code](train.py#L58-L159)

## References

- The model is a tutorial-guided educational study of the original Transformer. [Vaswani et al., *Attention Is All You Need*](https://arxiv.org/abs/1706.03762)
- The bilingual experiment is configured for OPUS Books. [Dataset card](https://huggingface.co/datasets/Helsinki-NLP/opus_books)
- Repository code is available under the [MIT License](LICENSE).
