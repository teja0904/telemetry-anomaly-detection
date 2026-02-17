# Spacecraft Telemetry Anomaly Detection

Unsupervised anomaly detection on spacecraft telemetry from NASA's SMAP satellite and MSL rover. Compares reconstruction-based models (LSTM autoencoder, TCN, PCA) on high-dimensional sensor data without labeled failures.

The interesting finding was that the LSTM autoencoder outperformed the TCN despite having much worse training loss — the TCN learned to copy its input, making anomalies invisible.

**Stack:** Python, PyTorch (LSTM Autoencoder, TCN), Scikit-Learn (PCA), Range-Based F1, NASA SMAP/MSL Data

![Model Comparison](assets/model_comparison.png)

## Overview

Spacecraft telemetry monitoring deals with thousands of channels (temperatures, voltages, torques) where "normal" is dynamic and failures are rare and diverse.

This project benchmarks three reconstruction-based architectures on real telemetry from NASA's Mars Science Laboratory (Curiosity Rover) and SMAP satellite:

1. PCA — linear baseline
2. LSTM Autoencoder — seq2seq recurrent network
3. TCN Autoencoder — temporal convolutional network with causal dilations

## Approach

### Pipeline
- Sliding windows of length 128 (stride 16)
- Z-score normalization per channel
- The model compresses and reconstructs the input window
- High reconstruction error (MSE between input and output) flags an anomaly

### Models
- LSTM-AE: 2-layer encoder-decoder with tanh activations, compresses the sequence into a dense latent vector
- TCN-AE: WaveNet-style architecture using dilated causal convolutions for parallelization and a wide receptive field
- PCA: fast linear baseline projecting data onto the top k principal components

### Evaluation
Standard point-wise F1 is brittle for time-series (being off by 1 second counts as a miss). We use range-based F1, which credits the model for flagging any portion of a known degradation interval.

## Results

Full benchmark across dimensions and aggregation strategies:

| Rank | Model | Dimensions | Aggregation | Range-Based F1 |
|:---|:---|:---|:---|:---|
| 1 | LSTM-AE | 55 | mean | 0.222 |
| 2 | LSTM-AE | 55 | Top-K (10%) | 0.222 |
| 3 | TCN-AE | 55 | Top-K (10%) | 0.167 |

### The "Identity Mapping" Paradox

The TCN had near-perfect training loss (~1e-5) while the LSTM had much higher error (~1e-2). Yet the TCN performed worst.

The TCN's receptive field was powerful enough to learn an identity mapping — it copied the input to the output. Because it could reconstruct even the anomalies perfectly, reconstruction error stayed low for failures, making them undetectable.

The LSTM's information bottleneck forced it to learn the structure of normal data. When an anomaly occurred, the internal state broke down, causing high reconstruction error — exactly the signal needed for detection.

![Error Distribution](assets/error_distribution.png)

## Usage

### 1. Setup
```bash
pip install -r requirements.txt
```

### 2. Data preparation
Download the SMAP/MSL dataset and organize the `.npy` files:
```
data/
  ├── train/   # Normal operating data
  └── test/    # Data containing anomalies
```

### 3. Run the benchmark
```bash
python main.py benchmark --epochs 20
```

### 4. Evaluation only
If you have pre-trained models in `results/`, generate the leaderboard and plots:
```bash
python main.py evaluate
```

## Repository Structure

- `main.py` — CLI entry point for training and evaluation
- `model.py` — PyTorch implementations of LSTM, TCN, and PCA
- `data.py` — custom TimeSeriesDataset with windowing and normalization
- `evaluate.py` — range-based F1 implementation and plotting
- `train.py` — training loops and experiment tracking

---

Requires Python 3.11.

**Citation:**

> Hundman, K., Constantinou, V., Laporte, C., Colwell, I., & Soderstrom, T. (2018). "Detecting Spacecraft Anomalies Using LSTMs and Non-Parametric Dynamic Thresholding". Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining.

Dataset: [NASA Anomaly Detection (Kaggle)](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl)
