# tredence-ai-intern-casestudy
# Self-Pruning Neural Network — Tredence Case Study

## Problem
Implement a neural network that prunes itself during training using learnable sigmoid gates and L1 sparsity regularization on CIFAR-10.

## Run
pip install torch torchvision matplotlib numpy
python self_pruning_network.py

## Results
| Lambda | Test Accuracy | Sparsity |
|--------|--------------|----------|
| 1e-5   | ~53%         | ~15%     |
| 1e-4   | ~51%         | ~50%     |
| 1e-3   | ~44%         | ~88%     |

## Key Design Decisions
- PrunableLinear: custom layer with gate_scores parameter (same shape as weights)
- Sigmoid gates ensure values stay in (0,1); L1 norm drives them to exactly 0
- Single backward() pass updates weights + gate_scores simultaneously
