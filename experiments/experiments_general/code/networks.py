import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from tqdm import tqdm 

from pytabkit import RealMLP_TD_S_Regressor

import copy

import numpy as np

class ModelTabkit:
        def __init__(self, input_size, output_size):
            self.model = RealMLP_TD_S_Regressor(n_cv=5, val_metric_name='brier', verbosity=False)

        def fit(self, trainloader, stoploader):
            def loader_to_tensors(dataloader):
                x_list, y_list = [], []
                for x, y in dataloader:
                    x_list.append(x)
                    y_list.append(y)
                # Concaténer tous les batchs en un seul tensor
                x_tensor = torch.cat(x_list, dim=0)
                y_tensor = torch.cat(y_list, dim=0)
                return x_tensor, y_tensor

            # Conversion
            x_train_tensor, y_train_tensor = loader_to_tensors(trainloader)
            x_stop_tensor, y_stop_tensor   = loader_to_tensors(stoploader)

            self.model.fit(x_train_tensor, y_train_tensor, X_val=x_stop_tensor, y_val=y_stop_tensor)
            # else:
            #     self.model.fit(x_train_tensor, cover_train_tensor, X_val=x_stop_tensor, y_val=cover_stop_tensor)

        def __call__(self, x):
            return torch.tensor( self.model.predict(x), dtype=torch.float32 )

class ClassificationNetwork(nn.Module):
    def __init__(self, input_size, output_size, hidden_dim=256, n_layers=2, activation=nn.ReLU):
        super(ClassificationNetwork, self).__init__()
        self.model = MLP(input_size, output_size, hidden_dim, n_layers, activation)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        return self.model(x)

    def predict_proba(self, X):
        """Return probabilities for each class."""
        self.eval()
        with torch.no_grad():
            if isinstance(X, np.ndarray):
                X = torch.tensor(X, dtype=torch.float32)
            logits = self.forward(X)
            probs = self.softmax(logits)
        return probs.cpu().numpy()

    def predict(self, X):
        """Return class predictions."""
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)

    def score(self, X, y):
        """Compute accuracy."""
        y_pred = self.predict(X)
        return np.mean(y_pred == y)

    def fit(self, X_train, y_train, X_val=None, y_val=None,
            lr=1e-3, batch_size=64, n_epochs=50, patience=5):
        """Train the model and return the best weights based on validation loss."""
        # Convert to tensors
        if isinstance(X_train, np.ndarray):
            X_train = torch.tensor(X_train, dtype=torch.float32)
        if isinstance(y_train, np.ndarray):
            y_train = torch.tensor(y_train, dtype=torch.long).view(-1)  # Ensure 1D

        train_ds = TensorDataset(X_train, y_train)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.parameters(), lr=lr)

        best_loss = float('inf')
        best_state = None
        patience_counter = 0

        for epoch in range(n_epochs):
            self.train()
            epoch_loss = 0.0

            for xb, yb in train_loader:
                optimizer.zero_grad()
                preds = self.forward(xb)
                loss = criterion(preds, yb)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * xb.size(0)

            epoch_loss /= len(train_loader.dataset)

            # Validation check
            val_loss = None
            if X_val is not None and y_val is not None:
                self.eval()
                with torch.no_grad():
                    Xv = torch.tensor(X_val, dtype=torch.float32)
                    yv = torch.tensor(y_val, dtype=torch.long).view(-1)
                    preds = self.forward(Xv)
                    val_loss = criterion(preds, yv).item()

                if val_loss < best_loss:
                    best_loss = val_loss
                    best_state = self.state_dict()
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        print(f"Early stopping at epoch {epoch+1}")
                        break

            print(f"Epoch [{epoch+1}/{n_epochs}] - Train loss: {epoch_loss:.4f}", 
                  f"- Val loss: {val_loss:.4f}" if val_loss else "")

        if best_state:
            self.load_state_dict(best_state)

        return self.state_dict()

class MLP(nn.Module):
    def __init__(self, input_size, output_size, hidden_dim=256, n_layers=2, activation=nn.ReLU):
        super(MLP, self).__init__()
        layers = []

        # Input layer
        layers.append(nn.Linear(input_size, hidden_dim))
        layers.append(activation())

        # Hidden layers
        for _ in range(n_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(activation())

        # Output layer
        layers.append(nn.Linear(hidden_dim, output_size))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
    
class CenterModel(MLP):
    def __init__(self, input_size, output_size, hidden_dim=256, n_layers=2):
        super().__init__(input_size, output_size, hidden_dim, n_layers)

class SigmaModel(MLP):
    def __init__(self, input_size, output_size, hidden_dim=256, n_layers=2):
        super().__init__(input_size, output_size, hidden_dim, n_layers)

    def forward(self, x):
        return F.softplus(super().forward(x)) + 1e-6  # to avoid zero sigma

class WeightModel(MLP):
    def __init__(self, input_size, n_components, hidden_dim=256, n_layers=2):
        super().__init__(input_size, n_components, hidden_dim, n_layers)

class CriterionModel(MLP):
    def __init__(self, input_size, output_size, hidden_dim=256, n_layers=2, criterion=nn.MSELoss):
        super().__init__(input_size, output_size, hidden_dim, n_layers)
        self.criterion = criterion()

    def _set_train_mode(self, is_train):
        if is_train:
            self.train()
        else:
            self.eval()

    def fit(self, trainloader, validationloader, num_epochs=10, lr=1e-3, verbose=True, device='cpu', dtype=torch.float32, weight_decay=0):
        # Set device and dtype
        self.device = device
        self.dtype = dtype
        
        self.best_model_weights = copy.deepcopy(self.state_dict())
        self.best_loss = float('inf')

        # Optimizer
        self._set_train_mode(True)
        self.criterion = self.criterion.to(device).to(dtype)
        self.to(device).to(dtype)
        

        optimizer = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=weight_decay)


        if verbose==1:
            print_every = num_epochs // 10 if num_epochs > 10 else 1
        elif verbose==2:
            print_every = 1 
        else:
            print_every = num_epochs + 1

        for epoch in range(num_epochs):
            self._set_train_mode(True)
            total_loss = 0
            for x_batch, y_batch in trainloader:
                x_batch, y_batch = x_batch.to(dtype).to(device), y_batch.to(dtype).to(device)
                optimizer.zero_grad()

                f_x = self(x_batch)
                loss = self.criterion(f_x, y_batch)
                
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            if (epoch+1) % print_every == 0:
                avg_train_loss = total_loss / len(trainloader)
                if validationloader is not None:
                    self._set_train_mode(False)
                    val_loss = self.evaluate(validationloader)
                    print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {avg_train_loss:.4f}  - Val Loss: {val_loss:.4f} - Best Val Loss: {self.best_loss:.4f}.")
                    if val_loss < self.best_loss:
                        self.best_loss = val_loss
                        self.best_model_weights = copy.deepcopy(self.state_dict())   
                else:
                    print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {avg_train_loss:.4f}.")

        print("\nTraining complete.")
        if validationloader is not None:
            self.load_state_dict(self.best_model_weights)
            print(f"Best validation loss: {self.best_loss:.4f}.")
        else:
            print(f"Train Loss: {avg_train_loss:.4f}.")


    def load_best_weights(self):
        """Load the best weights from training"""
        self.load_state_dict(self.best_model_weights)
    
    def evaluate(self, dataloader):
        """Evaluate on a dataloader"""
        total_loss = 0
        with torch.no_grad():
            for x_batch, y_batch in dataloader:
                x_batch, y_batch = x_batch.to(self.dtype).to(self.device), y_batch.to(self.dtype).to(self.device)
                f_x = self(x_batch)
                loss = self.criterion(f_x, y_batch)

                total_loss += loss.item()
        return total_loss / len(dataloader)
    
class MatrixModel(nn.Module):
    def __init__(self, input_dim, output_rows, output_cols, hidden_dim=100, n_hidden_layers=0, dropout_rate=0.0):
        super(MatrixModel, self).__init__()
        self.fc = nn.Linear(input_dim, hidden_dim)
        self.n_hidden_layers = n_hidden_layers
        self.dropout = nn.Dropout(dropout_rate)
        self.tab_hidden = nn.ModuleList()
        for _ in range(n_hidden_layers):
            self.tab_hidden.append(nn.Linear(hidden_dim, hidden_dim))
        self.fc2 = nn.Linear(hidden_dim, output_rows * output_cols)
        self.output_rows = output_rows
        self.output_cols = output_cols
        self.hidden_dim = hidden_dim
        self.input_dim = input_dim
        self.dropout_rate = dropout_rate

    def re_init_weights(self):
        """
        Réinitialise les poids du modèle avec une loi normale N(0, std^2).
        """
        self.fc = nn.Linear(self.input_dim, self.hidden_dim)
        self.dropout = nn.Dropout(self.dropout_rate)
        self.tab_hidden = nn.ModuleList()
        for _ in range(self.n_hidden_layers):
            self.tab_hidden.append(nn.Linear(self.hidden_dim, self.hidden_dim))
        self.fc2 = nn.Linear(self.hidden_dim, self.output_rows * self.output_cols)
        
    
    def forward(self, x):
        x = F.relu(self.fc(x))
        x = self.dropout(x)
        for hidden in self.tab_hidden:
            x = F.relu(hidden(x))
            x = self.dropout(x)
        output = self.fc2(x)
        output = output.view(-1, self.output_rows, self.output_cols)

        return output
    
    def init_weights(self, m, std = 0.02):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=std)  # Loi normale N(0, 0.02^2)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)


import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# class BinaryImageClassifier(nn.Module):
#     def __init__(self):
#         super(BinaryImageClassifier, self).__init__()
#         self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
#         self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
#         self.pool = nn.MaxPool2d(2, 2)
#         self.fc1 = nn.Linear(64 * 8 * 8, 256)
#         self.fc2 = nn.Linear(256, 1)
#         self.relu = nn.ReLU()
#         self.dropout = nn.Dropout(0.5)
#         self.sigmoid = nn.Sigmoid()
#         self.criterion = nn.BCELoss()
        
     
#     def forward(self, x):
#         x = self.relu(self.conv1(x))
#         x = self.pool(self.relu(self.conv2(x)))
#         x = self.pool(x) 
#         x = x.view(-1, 64 * 8 * 8)
#         x = self.dropout(self.relu(self.fc1(x)))
#         x = self.fc2(x)
#         x = self.sigmoid(x)
#         return x


class BinaryImageClassifier(nn.Module):
    def __init__(self, in_channels, image_size):
        super(BinaryImageClassifier, self).__init__()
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
        self.fc2 = nn.Linear(256, 1)
        self.criterion = nn.BCELoss()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.sigmoid(self.fc2(x))
        return x


    

    def fit(self, X, y, lr=1e-3, epochs=10, batch_size=32, device="cpu", verbosity=1):
        """
        X: torch tensor of shape (N, C, H, W)
        y: torch tensor of shape (N,) with values 0 or 1
        """
        self.optimizer = optim.Adam(self.parameters(), lr=lr)
        dataset = TensorDataset(X, y)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        self.train()
        for epoch in tqdm(range(epochs), disable=(verbosity == 0)):
            epoch_loss = 0
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.float().to(device).unsqueeze(1)
                self.optimizer.zero_grad()
                output = self(xb)
                loss = self.criterion(output, yb)
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item() * xb.size(0)
            print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss/len(dataset):.4f}")

    def predict_proba(self, X, device="cpu"):
        """
        Returns probabilities for class 0 and class 1
        """
        self.eval()
        with torch.no_grad():
            X = X.to(device)
            probs = self(X)  # probs for class 1
            probs = probs.cpu().squeeze()
            probs_2_classes = torch.stack([1 - probs, probs], dim=1)
        return probs_2_classes

    def predict(self, X, threshold=0.5):
        """
        Returns 0 or 1 predictions
        """
        probs = self.predict_proba(X)
        return (probs >= threshold).long()
