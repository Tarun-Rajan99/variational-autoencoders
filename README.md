# Probabilistic Generative Models - Coursework 2

Completed as part of the **Probabilistic Generative Models coursework for an MSc in Statistics**, this project explores latent-variable image generation with variational autoencoders and autoregressive text generation with a decoder-only transformer.

## Coursework context

The coursework supplied the modelling objectives, VAE assumptions and transformer scaffold. The notebooks contain the completed implementations, experiments and written discussion, presented as descriptive analysis sections. Supplied explanations and references are retained where useful; this is coursework-based work rather than a claim that the entire scaffold was independently designed.

## Part 1: Variational autoencoders

[Open the notebook](code/01_variational_autoencoders.ipynb) · [Read the report](report/report.pdf)

Implement a VAE on MNIST using PyTorch, beginning with a fully connected encoder and decoder and a 20-dimensional Gaussian latent variable.

The analysis covers:

1. Training with reconstruction and KL-divergence loss terms.
2. Comparing reconstruction from encoded data with generation from the standard Gaussian prior.
3. Inspecting latent representations with UMAP and empirical summary statistics.
4. Comparing the prior and aggregated posterior using a Gaussian moment-based Wasserstein diagnostic.
5. Exploring beta-VAE variants and a convolutional VAE.

The Wasserstein calculation uses a Gaussian approximation based on the empirical mean and covariance; it is not an exact distributional comparison for an arbitrary aggregated posterior. The convolutional experiment also uses a longer training run, so differences cannot be attributed solely to architecture.

## Part 2: Transformer language model

[Open the notebook](code/02_transformer_language_model.ipynb)

Complete and train a character-level GPT-style model on Shakespeare text. The implementation includes causal self-attention, multiple attention heads, feed-forward transformations, decoder blocks and autoregressive generation.

The saved configuration uses:

| Setting | Value |
| --- | --- |
| Character vocabulary | 65 |
| Context length | 128 characters |
| Embedding dimension | 384 |
| Attention heads | 6 |
| Decoder blocks | 6 |
| Parameters | Approximately 10.74 million |
| Training updates | 5,000 |

At the final recorded evaluation, training loss is **1.3053** and validation loss is **1.5651**. These are saved cross-entropy estimates, not new measurements. The notebook includes generated samples at different temperatures and a discussion of local syntax, long-range coherence and context-window limitations.

The transformer notebook retains references to the source material, including the Karpathy GPT implementation. Its written analysis is contained in the notebook; the PDF report covers the VAE part.

## Files and environment

```text
README.md
code/
    01_variational_autoencoders.ipynb
    02_transformer_language_model.ipynb
report/
    report.pdf
```

The implementation uses Python, PyTorch, torchvision, NumPy, Matplotlib and UMAP. MNIST is downloaded through torchvision. The transformer notebook retains its Google Colab and Drive setup and expects a local `shakespeare.txt` corpus; that file and trained checkpoints are not included.

Saved outputs and written analysis are retained. Question labels, marking prompts and completed scaffold markers have been replaced with project descriptions or removed.
