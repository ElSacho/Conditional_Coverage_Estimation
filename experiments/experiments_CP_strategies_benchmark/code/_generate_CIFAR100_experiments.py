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
from pytabkit import LGBM_TD_Classifier

import json

from conformalizer import *

from ERT import *

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import torchvision
import torchvision.transforms as transforms

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as T
from torchvision.models import resnet18, ResNet18_Weights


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

    train_tf = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    ])


    dataset = torchvision.datasets.CIFAR100(root="./data", train=True, download=True, transform=train_tf)

    total_size = len(dataset)
    train_size = int(0.4 * total_size)
    cal_size = int(0.2 * total_size)
    test_size = total_size - train_size - cal_size

    train_dataset, cal_dataset, test_dataset = random_split(dataset, [train_size, cal_size, test_size])

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=4)
    cal_loader = DataLoader(cal_dataset, batch_size=128, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=True, num_workers=4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device : ", device)

    model = torchvision.models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 100)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[100, 150], gamma=0.1)

    # -------------------------------------------------
    # Training and evaluation
    # -------------------------------------------------
    def train_one_epoch(epoch):
        print("New epoch")
        model.train()
        total = 0
        correct = 0
        running_loss = 0.0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)
            _, pred = logits.max(1)
            correct += pred.eq(y).sum().item()
            total += y.size(0)

        print(f"Epoch {epoch} train loss {running_loss / total:.4f} acc {correct / total:.4f}")

    def evaluate():
        model.eval()
        total = 0
        correct = 0
        loss_sum = 0.0

        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = criterion(logits, y)
                loss_sum += loss.item() * x.size(0)
                _, pred = logits.max(1)
                correct += pred.eq(y).sum().item()
                total += y.size(0)

        print(f"Test loss {loss_sum / total:.4f} acc {correct / total:.4f}")

    # -------------------------------------------------
    # Run training
    # -------------------------------------------------
    for epoch in range(40):
        train_one_epoch(epoch)
        evaluate()
        scheduler.step()

    def generate_embeddings(model, loader):
        model_embedding = copy.deepcopy(model)
        model_embedding.fc = torch.nn.Identity() 
        model_embedding.eval()

        all_embeddings = []
        all_labels = []

        with torch.no_grad():
            for x, y in loader:
                x = x.to(device)
                embeddings = model_embedding(x)
                all_embeddings.append(embeddings.cpu())
                all_labels.append(y)

        # Concatenate all batches into a single tensor
        embeddings = torch.cat(all_embeddings, dim=0) 
        return embeddings
    
    class ClassificationCumulativeLogits:
        def __init__(self, model):
            self.model = model
        
        def __call__(self, x_calibration, y_calibration):
            probas_calibration = torch.softmax(self.model(x_calibration), dim=1)

            scores = []
            for i, probs in enumerate(probas_calibration):
                true_class = y_calibration[i]
                true_prob = probs[true_class]
                # sum of probabilities >= probability of true label
                score = probs[probs >= true_prob].sum()
                scores.append(score)

            return torch.tensor(scores)
        
        def get_volumes(self, x, nu_conformal):
            probas = self.model.predict_proba(x)
            volumes = []
            for probs in probas:
                probs_sorted = np.sort(probs)[::-1]
                cumulative_probs = np.cumsum(probs_sorted)
                # Find the smallest set of classes such that their cumulative probability >= nu_conformal
                idx_to_keep = cumulative_probs < nu_conformal 
                volume = np.sum(idx_to_keep)
                volumes.append(volume)
            return np.array(volumes)
        
    class ClassificationNegativeLikelihoodLogits:
        def __init__(self, model):
            self.model = model
        
        def __call__(self, x_calibration, y_calibration):
            probas_calibration = torch.softmax(self.model(x_calibration), dim=1)

            scores = []
            for i, probs in enumerate(probas_calibration):
                true_class = y_calibration[i]
                true_prob = probs[true_class]
                scores.append(-true_prob)

            return torch.tensor(scores)
        
        def get_volumes(self, x, nu_conformal):
            """
            Returns the size (volume) of the conformal prediction set for each sample x,
            given threshold nu_conformal and conformity score s(X, Y) = f_Y(X).
            
            That is, for each sample, counts how many class probabilities >= -nu_conformal.
            """
            probas = self.model.predict_proba(x)  # shape: (n_samples, n_classes)
            volumes = np.sum(probas >= -nu_conformal, axis=1)
            return volumes
        
    class ResnetWrapper:
        def __init__(self, model, device):
            self.model = model
            self.device = device

        def fit(self, X, y, X_val=None, y_val=None, num_epochs=2, lr=0.1, momentum=0.9, weight_decay=5e-4, gamma=0.1, milestones=[10, 60], batch_size=128):
            self.criterion = nn.CrossEntropyLoss()
            self.optimizer = optim.SGD(self.model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
            self.scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=gamma)
            best_loss = torch.inf
            y = y.long()
            train_dataset = TensorDataset(X, y)
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            if X_val is not None:
                y_val = y_val.long()
                val_dataset = TensorDataset(X_val, y_val)
                val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=True)

            for epoch in range(num_epochs):
                self.train_one_epoch(epoch, train_loader)
                if X_val is not None:
                    loss = self.evaluate(val_loader)
                    if loss<best_loss:
                        best_loss
                        self.best_model = copy.deepcopy(self.model)
                self.scheduler.step()

            if X_val is not None:
                self.model = copy.deepcopy(self.best_model)

        def train_one_epoch(self, epoch, train_loader):
            self.model.train()
            total = 0
            correct = 0
            running_loss = 0.0

            for x, y in train_loader:
                x, y = x.to(self.device), y.to(self.device)

                self.optimizer.zero_grad()
                logits = self.model(x)
                loss = self.criterion(logits, y)
                loss.backward()
                self.optimizer.step()

                running_loss += loss.item() * x.size(0)
                _, pred = logits.max(1)
                correct += pred.eq(y).sum().item()
                total += y.size(0)

            print(f"Epoch {epoch} train loss {running_loss / total:.4f} acc {correct / total:.4f}")

        def evaluate(self, test_loader):
            self.model.eval()
            total = 0
            correct = 0
            loss_sum = 0.0

            with torch.no_grad():
                for x, y in test_loader:
                    x, y = x.to(self.device), y.to(self.device)
                    logits = self.model(x)
                    loss = criterion(logits, y)
                    loss_sum += loss.item() * x.size(0)
                    _, pred = logits.max(1)
                    correct += pred.eq(y).sum().item()
                    total += y.size(0)

            print(f"Test loss {loss_sum / total:.4f} acc {correct / total:.4f}")
            return loss_sum / total

        def predict_proba(self, X):
            self.model.eval()
            out = self.model(X.to(self.device))
            return torch.softmax(out, dim=1).cpu()
    
    alpha = 0.1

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

    cumulative_scorer = ClassificationCumulativeLogits(model)
    cumulative_conformalizer = Conformalizer(get_scores=cumulative_scorer)
    cumulative_conformalizer.conformalize(x_calibration.to(device), y_calibration.to(device), alpha=alpha)

    likelihood_scorer = ClassificationNegativeLikelihoodLogits(model)
    likelihood_conformalizer = Conformalizer(get_scores=likelihood_scorer)
    likelihood_conformalizer.conformalize(x_calibration.to(device), y_calibration.to(device), alpha=alpha)

    cover_test_likelihood = generate_z(x_test.to(device), y_test.to(device), likelihood_conformalizer)
    cover_test_likelihood_tensor = torch.tensor(cover_test_likelihood, dtype=torch.float32).to(device)

    cover_test_cumulative = generate_z(x_test.to(device), y_test.to(device), cumulative_conformalizer)
    cover_test_cumulative_tensor = torch.tensor(cover_test_cumulative, dtype=torch.float32).to(device)

    bin_model = torchvision.models.resnet18(weights=None)
    bin_model.fc = nn.Linear(bin_model.fc.in_features, 100)
    bin_model.load_state_dict(model.state_dict())

    bin_model.fc = nn.Linear(bin_model.fc.in_features, 2)
    bin_model = bin_model.to(device)


    ERT_likelihood = ERT(ResnetWrapper, model=copy.deepcopy(bin_model), device = device)
    metrics_likelihood = ERT_likelihood.evaluate_all(x_test, cover_test_likelihood_tensor.cpu(), alpha, n_splits=2, val_splits=0.2, num_epochs=35, lr=0.1, momentum=0.9, weight_decay=5e-4, gamma=0.1, milestones=[10, 60], batch_size=128, overconfidence=True, underconfidence=True)
    print(metrics_likelihood)

    ERT_cumulative = ERT(ResnetWrapper, model=copy.deepcopy(bin_model), device = device)
    metrics_cumulative = ERT_cumulative.evaluate_all(x_test, cover_test_cumulative_tensor.cpu(), alpha, n_splits=5, val_splits=0.2, num_epochs=35, lr=0.1, momentum=0.9, weight_decay=5e-4, gamma=0.1, milestones=[10, 60], batch_size=128, overconfidence=True, underconfidence=True)
    print(metrics_likelihood)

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









