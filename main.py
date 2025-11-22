from torch.utils.data import DataLoader

from config.config import (
    TRAIN_CSV,
    TEST_CSV,
    BATCH_SIZE,
)
from datasets.khmer_dataset import KhmerCharacterDataset

from training.evaluate import evaluate_all
from training.train import train_all
from training.utils import get_device, set_seed, save_all

def main():
    set_seed()
    device = get_device()

    # Datasets
    train_dataset = KhmerCharacterDataset(TRAIN_CSV)
    test_dataset = KhmerCharacterDataset(TEST_CSV)

    # You can also create a separate validation split if needed
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # Train all
    trained_models = train_all(train_loader, test_loader)

    # Final evaluation on test
    evaluate_all(trained_models, test_loader, device)

    # Save checkpoint
    save_all(trained_models)

if __name__ == "__main__":
    main()
