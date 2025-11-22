import os

import random
import numpy as np
import torch

from config.config import RANDOM_SEED, CHECKPOINT_DIR

def get_device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    return device


def set_seed(seed: int = RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# Class mapping 
class_idx = {
    'KHA': 0,
    'KO': 1,
    'KHO': 2,
    'NGO': 3,
    'CHA': 4,
    'CHHA': 5,
    'CHHO': 6,
    'DA': 7,
    'NA': 8,
    'TA': 9,
}

def save_all(trained_models):
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    for name, model in trained_models.items():
        ckpt_path = os.path.join(CHECKPOINT_DIR, f"{name}.pth")
        torch.save(model.state_dict(), ckpt_path)
        print(f"Model saved to: {ckpt_path}")