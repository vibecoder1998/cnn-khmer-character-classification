# CNN Khmer Character Classification

A deep learning project for classifying Khmer characters using multiple Convolutional Neural Network (CNN) architectures. This project implements and compares five different CNN models adapted for Khmer character recognition.

## Overview

This project classifies 10 different Khmer characters:
- KHA (ក)
- KO (គ)
- KHO (ខ)
- NGO (ង)
- CHA (ច)
- CHHA (ឆ)
- CHHO (ជ)
- DA (ដ)
- NA (ណ)
- TA (ត)

## Features

- **Multiple CNN Architectures**: Implements and compares 5 different CNN models:
  - LeNet
  - AlexNet
  - VGG-16
  - GooLeNet
  - ResNet

- **Adaptive Models**: All architectures are adapted for 48×48 grayscale images and 10-class classification

- **Comprehensive Training Pipeline**: Automated training and evaluation of all models

- **Model Checkpointing**: Saves trained models for future use

## Project Structure

```
cnn-khmer-character-classification/
├── architectures/          # Architecture diagrams
├── config/
│   └── config.py          # Configuration parameters
├── data/
│   ├── kh_char_train.csv  # Training dataset
│   └── kh_char_test.csv   # Test dataset
├── datasets/
│   └── khmer_dataset.py   # Custom PyTorch Dataset class
├── models/
│   ├── alexnet_adaptive_model.py
│   ├── goolenet_adaptive_model.py
│   ├── lenet_adaptive_model.py
│   ├── resnet_adaptive_model.py
│   └── vgg_adaptive_model.py
├── training/
│   ├── train.py           # Training functions
│   ├── evaluate.py        # Evaluation functions
│   └── utils.py           # Utility functions
├── main.py                # Main entry point
├── requirements.txt       # Python dependencies
└── README.md
```

## Installation

### Prerequisites

- Python 3.7 or higher
- pip

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd cnn-khmer-character-classification
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Configuration

The project configuration can be modified in `config/config.py`:

```python
IMAGE_HEIGHT = 48
IMAGE_WIDTH = 48
NUM_CHANNELS = 1          # grayscale
NUM_CLASSES = 10

BATCH_SIZE = 64
NUM_EPOCHS = 50
LEARNING_RATE = 1e-3

TRAIN_CSV = "data/train.csv"
TEST_CSV = "data/test.csv"

CHECKPOINT_DIR = "checkpoints"
RANDOM_SEED = 42
```

## Usage

### Training Models

To train all models and evaluate them:

```bash
python main.py
```

This will:
1. Load the training and test datasets
2. Train all 5 CNN models (LeNet, AlexNet, VGG, GooLeNet, ResNet)
3. Evaluate each model on the test set
4. Save model checkpoints to the `checkpoints/` directory

### Data Format

The CSV files should have the following format:
- First column: Character label (e.g., 'KHA', 'KO', etc.)
- Remaining columns: Flattened pixel values (48×48 = 2304 values per image)

Example:
```
KHA,0.0,0.1,0.2,...,0.0
KO,0.1,0.2,0.3,...,0.1
...
```

## Model Architectures

All models are adapted for:
- **Input**: 48×48 grayscale images (1 channel)
- **Output**: 10 classes (Khmer characters)

### LeNet
- Classic CNN architecture with convolutional and pooling layers
- Adapted for 48×48 input size

### AlexNet
- Deep CNN with multiple convolutional layers
- Includes dropout and batch normalization

### VGG-16
- Very deep network with small 3×3 filters
- Adapted version for character classification

### GooLeNet
- Inception modules for efficient computation
- Adaptive version for the task

### ResNet
- Residual connections for deep networks
- Prevents vanishing gradient problem

## Training Details

- **Optimizer**: Adam
- **Learning Rate**: 1e-3 (configurable)
- **Loss Function**: CrossEntropyLoss
- **Batch Size**: 64 (configurable)
- **Epochs**: 50 (configurable)
- **Device**: Automatically uses CUDA if available, otherwise CPU

## Evaluation

The project evaluates models using accuracy on the test set. During training, validation accuracy is reported after each epoch. After training completes, final test accuracy is calculated for all models.

## Model Checkpoints

Trained models are saved in the `checkpoints/` directory with the following naming convention:
- `LeNet.pth`
- `AlexNet.pth`
- `VGG.pth`
- `GooLeNet.pth`
- `ResNet.pth`

## Requirements

- `torch` - PyTorch deep learning framework
- `numpy` - Numerical computing
- `pandas` - Data manipulation and CSV handling

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

[Specify your license here]

## Acknowledgments

- Khmer character dataset
- CNN architecture references and diagrams

