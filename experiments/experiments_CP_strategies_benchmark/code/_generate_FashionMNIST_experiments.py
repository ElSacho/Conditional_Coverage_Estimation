import argparse
import pickle
import json
import pandas as pd

import numpy as np

from utils import *
from data_loading import *

import matplotlib.pyplot as plt

from networks import *
from benchmark_methods.hyper_rectangle import *
from benchmark_methods.MVCS import *
from benchmark_methods.gaussian_CP import *
from benchmark_methods.gaussian_CP_tabkit import *

from benchmark_methods.multi.moc.models.trainers.lightning_trainer import get_lightning_trainer
from benchmark_methods.multi.moc.models.mqf2.lightning_module import MQF2LightningModule
from benchmark_methods.multi.moc.datamodules.real_datamodule import RealDataModule
from benchmark_methods.multi.moc.metrics.metrics_computer import compute_coverage_indicator, compute_log_region_size
from benchmark_methods.multi.moc.conformal.conformalizers import *

import json

from conformalizer import *

from ERT import *

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import torchvision
import torchvision.transforms as transforms


import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

if __name__ == '__main__':
    df = None
    parser = argparse.ArgumentParser(description="Script avec argument config_name")
    parser.add_argument("config_name", type=str, help="Nom de la configuration")
    parser.add_argument("experiment_index", type=int, help="Index of the experiment (seed)")


    args = parser.parse_args()
    config_name = args.config_name
    experiment_index = args.experiment_index  # Use this as seed

    device = "cpu"
    
    alpha = 0.1
    seed_everything(experiment_index)
    print(f"Running experiment {experiment_index} with seed {experiment_index}")

    batch_size = 128
    learning_rate = 0.001
    num_epochs = 5

    transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
    ])

    # Load CIFAR10 dataset
    dataset = torchvision.datasets.FashionMNIST(root='./data', train=True, download=True, transform=transform)

    # Calculate sizes for train, calibration, and test splits
    total_size = len(dataset)
    train_size = int(0.15 * total_size)
    cal_size = int(0.2 * total_size)
    test_size = total_size - train_size - cal_size

    train_dataset, cal_dataset, test_dataset = random_split(dataset, [train_size, cal_size, test_size])

    # DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    cal_loader = DataLoader(cal_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Define a simple CNN
    class SimpleCNN(nn.Module):
        def __init__(self, in_channels, image_size, n_outputs):
            super(SimpleCNN, self).__init__()
            self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
            self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
            self.pool = nn.MaxPool2d(2, 2)
            self.relu = nn.ReLU()
            self.dropout = nn.Dropout(0.5)

            # compute the flattened size automatically
            with torch.no_grad():
                dummy = torch.zeros(1, in_channels, image_size, image_size)
                out = self.pool(self.relu(self.conv1(dummy)))
                out = self.pool(self.relu(self.conv2(out)))
                flat_dim = out.view(1, -1).shape[1]

            self.fc1 = nn.Linear(flat_dim, 256)
            self.fc2 = nn.Linear(256, n_outputs)
            self.criterion = nn.BCELoss()

        def forward(self, x):
            x = self.pool(self.relu(self.conv1(x)))
            x = self.pool(self.relu(self.conv2(x)))
            x = x.view(x.size(0), -1)
            x = self.dropout(self.relu(self.fc1(x)))
            x = self.fc2(x)
            return x
        
        def predict_proba(self, x):
            self.eval() 
            with torch.no_grad():
                logits = self.forward(x)
                probs = F.softmax(logits, dim=1)
            return probs


    model = SimpleCNN(1, 28, 10).to(device)

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Training loop
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
        
        epoch_loss = running_loss / len(train_loader.dataset)
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}")

    # Evaluate on test set
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    print(f'Test Accuracy: {100 * correct / total:.2f}%')

    x_list = []
    y_list = []

    for x, y in cal_loader:
        x_list.append(x)
        y_list.append(y)

    x_calibration = torch.cat(x_list, dim=0)
    y_calibration = torch.cat(y_list, dim=0)

    x_list = []
    y_list = []

    for x, y in test_loader:
        x_list.append(x)
        y_list.append(y)

    x_test = torch.cat(x_list, dim=0)
    y_test = torch.cat(y_list, dim=0)


    cumulative_scorer = ClassificationCumulativeLikelihood(model)
    cumulative_conformalizer = Conformalizer(get_scores=cumulative_scorer)
    cumulative_conformalizer.conformalize(x_calibration, y_calibration, alpha=alpha)

    likelihood_scorer = ClassificationNegativeLikelihood(model)
    likelihood_conformalizer = Conformalizer(get_scores=likelihood_scorer)
    likelihood_conformalizer.conformalize(x_calibration, y_calibration, alpha=alpha)

    cover_test_likelihood = generate_z(x_test, y_test, likelihood_conformalizer)
    cover_test_likelihood_tensor = torch.tensor(cover_test_likelihood, dtype=torch.float32)

    cover_test_likelihood = generate_z(x_test, y_test, likelihood_conformalizer)
    cover_test_likelihood_tensor = torch.tensor(cover_test_likelihood, dtype=torch.float32)

    ERT_likelihood = ERT(BinaryImageClassifier, in_channels=1, image_size=28)
    metrics_likelihood = ERT_likelihood.evaluate_all(x_test, cover_test_likelihood_tensor, alpha, n_splits=5, epochs=10, lr=1e-3, overconfidence=True, underconfidence=True)
    print(metrics_likelihood)

    cover_test_cumulative = generate_z(x_test, y_test, cumulative_conformalizer)
    cover_test_cumulative_tensor = torch.tensor(cover_test_cumulative, dtype=torch.float32)

    ERT_cumulative = ERT(BinaryImageClassifier, in_channels=1, image_size=28)
    metrics_cumulative = ERT_cumulative.evaluate_all(x_test, cover_test_cumulative_tensor, alpha, n_splits=5, epochs=10, lr=1e-3, overconfidence=True, underconfidence=True)
    print(metrics_cumulative)

    new_line_likelihod = pd.DataFrame([{
    "dataset": config_name,
    "experimentnumber": experiment_index,
    "method": "likelihood",
    "ERT_L1_miscoverage": metrics_likelihood["ERT_L1_miscoverage"],
    "ERT_brier_score": metrics_likelihood["ERT_brier_score"],
    "ERT_logloss": metrics_likelihood["ERT_logloss"],
    "ERT_underconfident_L1_miscoverage": metrics_likelihood["ERT_underconfident_L1_miscoverage"],
    "ERT_underconfident_brier_score": metrics_likelihood["ERT_underconfident_brier_score"],
    "ERT_underconfident_logloss": metrics_likelihood["ERT_underconfident_logloss"],
    "ERT_overconfident_L1_miscoverage": metrics_likelihood["ERT_overconfident_L1_miscoverage"],
    "ERT_overconfident_brier_score": metrics_likelihood["ERT_overconfident_brier_score"],
    "ERT_overconfident_logloss": metrics_likelihood["ERT_overconfident_logloss"]
    }])

    new_line_cumulative = pd.DataFrame([{
    "dataset": config_name,
    "experimentnumber": experiment_index,
    "method": "cumulative",
    "ERT_L1_miscoverage": metrics_cumulative["ERT_L1_miscoverage"],
    "ERT_brier_score": metrics_cumulative["ERT_brier_score"],
    "ERT_logloss": metrics_cumulative["ERT_logloss"],
    "ERT_underconfident_L1_miscoverage": metrics_cumulative["ERT_underconfident_L1_miscoverage"],
    "ERT_underconfident_brier_score": metrics_cumulative["ERT_underconfident_brier_score"],
    "ERT_underconfident_logloss": metrics_cumulative["ERT_underconfident_logloss"],
    "ERT_overconfident_L1_miscoverage": metrics_cumulative["ERT_overconfident_L1_miscoverage"],
    "ERT_overconfident_brier_score": metrics_cumulative["ERT_overconfident_brier_score"],
    "ERT_overconfident_logloss": metrics_cumulative["ERT_overconfident_logloss"]
    }])

    if df is None:
        df = new_line_likelihod
    else:
        df = pd.concat([df, new_line_likelihod], ignore_index=True)

    df = pd.concat([df, new_line_cumulative], ignore_index=True)

    filename = "resultats.csv"

    if os.path.exists(filename):
        df_existing = pd.read_csv(filename)
        df_combined = pd.concat([df_existing, df], ignore_index=True)
        df_combined.to_csv(filename, index=False)
    else:
        df.to_csv(filename, index=False)



