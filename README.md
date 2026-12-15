# Variational Autoencoders — Image Generation and Latent Space Analysis

Completed as part of the **Probabilistic Generative Models coursework for an MSc in Statistics**, this project investigates MNIST generation, reconstruction and latent-distribution mismatch using variational autoencoders.

## Coursework context

The coursework specified the model assumptions and analysis tasks. The notebook contains the completed implementations, experiments and discussion, including fully connected, beta-VAE and convolutional variants.

## Project guide

[Open the notebook](code/variational_autoencoders.ipynb) · [Read the report](report/report.pdf)

Implement a VAE on MNIST using PyTorch, beginning with a fully connected encoder and decoder and a 20-dimensional Gaussian latent variable.

The analysis covers:

1. Training with reconstruction and KL-divergence loss terms.
2. Comparing reconstruction from encoded data with generation from the standard Gaussian prior.
3. Inspecting latent representations with UMAP and empirical summary statistics.
4. Comparing the prior and aggregated posterior using a Gaussian moment-based Wasserstein diagnostic.
5. Exploring beta-VAE variants and a convolutional VAE.

The Wasserstein calculation uses a Gaussian approximation based on the empirical mean and covariance; it is not an exact distributional comparison for an arbitrary aggregated posterior. The convolutional experiment also uses a longer training run, so differences cannot be attributed solely to architecture.

## Files and environment

```text
README.md
code/
    variational_autoencoders.ipynb
report/
    report.pdf
```

The implementation uses Python, PyTorch, torchvision, NumPy, Matplotlib and UMAP. MNIST is downloaded through torchvision. The notebook retains its original saved plots and outputs; trained model checkpoints are not included.
