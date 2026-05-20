# MINA: Multi-Level Attention for ECG Arrhythmia Classification

PyTorch implementation of the MINA architecture (Multilevel Knowledge-Guided Attention) for ECG signal classification. Binary classification of atrial fibrillation (AF) vs. normal sinus rhythm on Physionet 2017 Challenge data.

**[View Notebook](HW4_MINA_1.ipynb)** · Part of [DL4Health](https://github.com/mohassan99/DL4Health) · CS 598, UIUC MCS-DS

---

## What this demonstrates

MINA processes raw ECG waveforms using a hierarchical architecture that mirrors how cardiologists interpret ECG signals — at beat, rhythm, and frequency levels simultaneously.

### Architecture: CNN → Bi-LSTM → Three-Level Attention

**BeatNet (CNN + beat-level attention)**
- 1D Conv layer extracts local beat features from 50-sample ECG segments
- Knowledge-guided attention weights beats using precomputed beat-level features (first-order difference + convolution)
- 4 parallel BeatNets, one per FIR-filtered channel

**RhythmNet (Bi-LSTM + rhythm-level attention)**
- Bidirectional LSTM processes the sequence of beat representations
- Knowledge-guided attention weights rhythm segments using standard deviation features
- Captures temporal patterns across beats — the hallmark of AF

**FreqNet (frequency-level attention)**
- Aggregates across the 4 filtered channels using power spectral density (PSD) as the frequency knowledge feature
- Final linear layer outputs binary classification

**Knowledge-guided attention mechanism** — implemented as a general `KnowledgeAttn` module reused at all three levels: concatenates input features with precomputed domain knowledge, passes through linear → tanh → linear → softmax, then computes weighted sum. Domain knowledge (clinical features from signal processing) guides where the model attends.

### Training
Adam optimizer, CrossEntropyLoss, evaluated on AUROC and F1. Required: AUROC > 0.8, F1 > 0.7.

---

## Relevance to healthcare

MINA's architecture pattern — CNN for local feature extraction, LSTM for temporal modeling, attention for interpretable aggregation — applies beyond ECG to any structured clinical time series: accelerometer data, continuous glucose monitoring, SpO2/heart rate streams from remote patient monitoring. The knowledge-guided attention approach (injecting clinical domain features into the attention mechanism) is directly applicable to any payer or health system use case where domain-specific features should guide model attention.

---

## Skills demonstrated
`PyTorch` · `CNN (1D Convolutional)` · `Bi-LSTM` · `Attention Mechanisms` · `Knowledge-Guided Attention` · `ECG Signal Processing` · `Time Series Classification` · `Feature Engineering` · `Model Validation` · `AUROC / F1` · `Physionet`

## Course
CS 598 — Deep Learning for Healthcare · University of Illinois Urbana-Champaign · MCS-DS (School of Engineering)
