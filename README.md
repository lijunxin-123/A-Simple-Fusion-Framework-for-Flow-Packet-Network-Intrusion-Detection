# Multimodal Intrusion Detection System Network

A deep learning-based intrusion detection system that combines packet-level and flow-level features using convolutional neural networks (CNNs).

---

## Overview

This project implements an end-to-end pipeline for network intrusion detection using:

- Packet data (payload and header features)
- Flow data (statistical features)

It supports three models:

- Packet-only CNN  
- Flow-only CNN  
- Multimodal CNN (fusion of packet and flow features)


## Dataset
data/

-final packet dataset/

- packet_data.csv

-final flow dataset/

- flow_data.csv

## Model
### Installation

```bash
pip install numpy pandas scikit-learn tensorflow imbalanced-learn joblib
```
### Usage
```bash
python Fusion_Model.py
```