import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from pytabkit import RealMLP_TD_S_Regressor

import copy

import numpy as np

from tabicl import TabICLClassifier
from tabpfn import TabPFNClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier, SGDRegressor
from astroML.linear_model import NadarayaWatson  

from autogluon.tabular import TabularPredictor

from pytabkit import LGBM_TD_Classifier, XRFM_D_Classifier
import torch
from sklearn.svm import SVC
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier

import sklearn
import multiprocessing as mp
import pandas as pd

from probmetrics.calibrators import get_calibrator

class CheapBetterCatBoostClassifier(sklearn.base.BaseEstimator, sklearn.base.ClassifierMixin):
    def _fit_model(self, idxs):
        # m = CatBoostClassifier(iterations=1_000, learning_rate=0.08, random_state=0, early_stopping_rounds=100,
        #                        thread_count=1)
        # CatBoost-TD with reduced early_stopping_rounds
        m = CatBoostClassifier(iterations=1_000, learning_rate=0.08, subsample=0.9, bootstrap_type='Bernoulli',
                               max_depth=7, l2_leaf_reg=1e-5, random_strength=0.8, one_hot_max_size=15,
                               random_state=0, early_stopping_rounds=100, thread_count=1)
        return m.fit(self.X_.take(idxs[0], 0), self.y_[idxs[0]], eval_set=(self.X_.take(idxs[1], 0), self.y_[idxs[1]]))

    def fit(self, X, y):
        self.le_ = sklearn.preprocessing.LabelEncoder().fit(y)
        self.X_, self.y_, self.classes_ = X, self.le_.transform(y), self.le_.classes_
        splits = list(sklearn.model_selection.StratifiedKFold(n_splits=8, shuffle=True, random_state=0).split(X, y))
        with mp.Pool(processes=min(len(splits), mp.cpu_count())) as pool:
            self.models_ = pool.map(self._fit_model, splits)
        oof_preds = np.concatenate([m.predict_proba(X.take(idxs[1], 0)) for m, idxs in zip(self.models_, splits)],
                                   axis=0)
        oof_labels = np.concatenate([y[idxs[1]] for idxs in splits], axis=0)
        self.calib_ = get_calibrator('logistic', calibrate_with_mixture=True,
                                     logistic_binary_type='quadratic').fit(oof_preds, oof_labels)
        return self

    def predict_proba(self, X):
        return self.calib_.predict_proba(np.mean([m.predict_proba(X) for m in self.models_], axis=0))

    def predict(self, X):
        return self.le_.inverse_transform(np.argmax(self.predict_proba(X), axis=1))


class CheapBetterLGBMClassifier(sklearn.base.BaseEstimator, sklearn.base.ClassifierMixin):
    def _fit_model(self, idxs):
        m = LGBMClassifier(n_estimators=1_000, learning_rate=0.04, subsample=0.75, subsample_freq=1, num_leaves=50,
                           random_state=0, early_stopping_round=100, min_child_samples=40, min_child_weight=1e-7,
                           n_jobs=1, verbosity=0)
        return m.fit(self.X_.take(idxs[0], 0), self.y_[idxs[0]], eval_set=(self.X_.take(idxs[1], 0), self.y_[idxs[1]]))

    def fit(self, X, y):
        self.le_ = sklearn.preprocessing.LabelEncoder().fit(y)
        self.X_, self.y_, self.classes_ = X, self.le_.transform(y), self.le_.classes_
        splits = list(sklearn.model_selection.StratifiedKFold(n_splits=8, shuffle=True, random_state=0).split(X, y))
        with mp.Pool(processes=min(len(splits), mp.cpu_count())) as pool:
            self.models_ = pool.map(self._fit_model, splits)
        oof_preds = np.concatenate([m.predict_proba(X.take(idxs[1], 0)) for m, idxs in zip(self.models_, splits)],
                                   axis=0)
        oof_labels = np.concatenate([y[idxs[1]] for idxs in splits], axis=0)
        self.calib_ = get_calibrator('logistic', calibrate_with_mixture=True,
                                     logistic_binary_type='quadratic').fit(oof_preds, oof_labels)
        return self

    def predict_proba(self, X):
        return self.calib_.predict_proba(np.mean([m.predict_proba(X) for m in self.models_], axis=0))

    def predict(self, X):
        return self.le_.inverse_transform(np.argmax(self.predict_proba(X), axis=1))

class BetterLGBMClassifier(sklearn.base.BaseEstimator, sklearn.base.ClassifierMixin):
    def _fit_model(self, idxs):
        m = LGBMClassifier(n_estimators=10_000, learning_rate=0.02, subsample=0.75, subsample_freq=1, num_leaves=50,
                           random_state=0, early_stopping_round=300, min_child_samples=40, min_child_weight=1e-7,
                           n_jobs=1, verbosity=0)
        return m.fit(self.X_.take(idxs[0], 0), self.y_[idxs[0]], eval_set=(self.X_.take(idxs[1], 0), self.y_[idxs[1]]))

    def fit(self, X, y):
        self.le_ = sklearn.preprocessing.LabelEncoder().fit(y)
        self.X_, self.y_, self.classes_ = X, self.le_.transform(y), self.le_.classes_
        splits = list(sklearn.model_selection.StratifiedKFold(n_splits=8, shuffle=True, random_state=0).split(X, y))
        with mp.Pool(processes=min(len(splits), mp.cpu_count())) as pool:
            self.models_ = pool.map(self._fit_model, splits)
        oof_preds = np.concatenate([m.predict_proba(X.take(idxs[1], 0)) for m, idxs in zip(self.models_, splits)],
                                   axis=0)
        oof_labels = np.concatenate([y[idxs[1]] for idxs in splits], axis=0)
        self.calib_ = get_calibrator('logistic', calibrate_with_mixture=True).fit(oof_preds, oof_labels)
        return self

    def predict_proba(self, X):
        return self.calib_.predict_proba(np.mean([m.predict_proba(X) for m in self.models_], axis=0))

    def predict(self, X):
        return self.le_.inverse_transform(np.argmax(self.predict_proba(X), axis=1))

class BetterCatBoostClassifier(sklearn.base.BaseEstimator, sklearn.base.ClassifierMixin):
    def __init__(self, iterations=10000, early_stopping_rounds=300, thread_count=1, random_state=0):
        self.iterations = iterations
        self.early_stopping_rounds = early_stopping_rounds
        self.thread_count = thread_count
        self.random_state = random_state

    def _fit_model(self, idxs):
        m = CatBoostClassifier(
            iterations=self.iterations,
            learning_rate=None,
            random_state=self.random_state,
            early_stopping_rounds=self.early_stopping_rounds,
            thread_count=self.thread_count,
            verbose=False
        )
        return m.fit(
            self.X_.take(idxs[0], 0),
            self.y_[idxs[0]],
            eval_set=(self.X_.take(idxs[1], 0), self.y_[idxs[1]])
        )

    def fit(self, X, y):
        self.le_ = sklearn.preprocessing.LabelEncoder().fit(y)
        self.X_, self.y_, self.classes_ = X, self.le_.transform(y), self.le_.classes_
        splits = list(
            sklearn.model_selection.StratifiedKFold(
                n_splits=8, shuffle=True, random_state=0
            ).split(X, y)
        )
        with mp.Pool(processes=min(len(splits), mp.cpu_count())) as pool:
            self.models_ = pool.map(self._fit_model, splits)
        # self.models_ = [self._fit_model(s) for s in splits]
        oof_preds = np.concatenate([m.predict_proba(X.take(idxs[1], 0)) for m, idxs in zip(self.models_, splits)],
                                   axis=0)
        oof_labels = np.concatenate([y[idxs[1]] for idxs in splits], axis=0)
        self.calib_ = get_calibrator('logistic', calibrate_with_mixture=True,
                                     logistic_binary_type='quadratic').fit(oof_preds, oof_labels)
        return self

    def predict_proba(self, X):
        return self.calib_.predict_proba(np.mean([m.predict_proba(X) for m in self.models_], axis=0))

    def predict(self, X):
        return self.le_.inverse_transform(np.argmax(self.predict_proba(X), axis=1))

class AutoGluonWrapper:
    def __init__(self, label="target", verbose=True, **model_kwargs):
        self.label = label
        self.model_kwargs = model_kwargs
        self.verbose = verbose
        self.model = None

    def fit(self, X, y, X_val=None, y_val=None, **fit_kwargs):
        if isinstance(X, torch.Tensor):
            X = X.cpu().numpy()
        if isinstance(y, torch.Tensor):
            y = y.cpu().numpy()

        X_df = pd.DataFrame(X, columns=[f"col{i}" for i in range(X.shape[1])]) if not isinstance(X, pd.DataFrame) else X
        y_df = pd.Series(y, name=self.label, index=X_df.index) if not isinstance(y, pd.Series) else y

        train_df = pd.concat([X_df, y_df], axis=1)
        
        # Validation set handling
        val_df = None
        if X_val is not None and y_val is not None:
            if isinstance(X_val, torch.Tensor):
                X_val = X_val.cpu().numpy()
            if isinstance(y_val, torch.Tensor):
                y_val = y_val.cpu().numpy()

            X_val_df = pd.DataFrame(X_val, columns=[f"col{i}" for i in range(X_val.shape[1])]) if not isinstance(X_val, pd.DataFrame) else X
            y_val_df = pd.Series(y_val, name=self.label, index=X_df.index) if not isinstance(y, pd.Series) else y_val

            val_df = pd.concat([X_val_df, y_val_df], axis=1)
            
        verbosity_level = 2 if self.verbose else 0

        self.model = TabularPredictor(label=self.label, verbosity=verbosity_level, problem_type="binary", **self.model_kwargs)
        self.model.fit(train_data=train_df, tuning_data=val_df, **fit_kwargs)
        return self

    
    def predict(self, X):
        if isinstance(X, torch.Tensor):
            X = X.cpu().numpy()
        X_df = pd.DataFrame(X, columns=[f"col{i}" for i in range(X.shape[1])]) if not isinstance(X, pd.DataFrame) else X
        return self.model.predict_proba(X_df).iloc[:, 1].values

    def predict_proba(self, X):
        if isinstance(X, torch.Tensor):
            X = X.cpu().numpy()
        X_df = pd.DataFrame(X, columns=[f"col{i}" for i in range(X.shape[1])]) if not isinstance(X, pd.DataFrame) else X
        return self.model.predict_proba(X_df).values






class CondiNetwork(nn.Module):
    def __init__(self, input_shape, hidden_dim=256, n_hidden_layers=2, num_epochs=10, batch_size=32, split_ratio=0.8, device='cpu', lr=1e-3, verbose=1, patience=None):
        super(CondiNetwork, self).__init__()

        layers = []
        layers.append(nn.Linear(input_shape, hidden_dim))
        layers.append(nn.ReLU())

        if n_hidden_layers != 0:
            for _ in range(n_hidden_layers - 1):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                layers.append(nn.ReLU())

        # Output layer (2 classes: [prob_0, prob_1])
        layers.append(nn.Linear(hidden_dim, 2))
        layers.append(nn.Softmax(dim=1))

        self.model = nn.Sequential(*layers)

        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.split_ratio = split_ratio
        self.device = device
        self.lr = lr
        self.verbose = verbose
        self.patience = patience

    def forward(self, x):
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.float32)
        probs = self.model(x)  # shape: (batch_size, 2)
        return probs[:, 1] 
    
    def predict_proba(self, x):        
        original_x = x

        # Convert pandas objects to numpy first
        if isinstance(x, (pd.Series, pd.DataFrame)):
            x = x.to_numpy()

        # Convert to tensor if needed
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.float32)

        probs = self.model(x)

        # Preserve type of original input
        if isinstance(original_x, torch.Tensor):
            probs = probs.type_as(original_x)
        else:
            probs = probs.cpu().detach().numpy().astype(np.float32)

        return probs

    def fit(self, x_train, cover_train, x_stop=None, cover_stop=None):
        device = self.device
        self.to(device)
        lr = self.lr
        verbose = self.verbose
        num_epochs = self.num_epochs
        batch_size = self.batch_size
        split_ratio = self.split_ratio
        patience = self.patience

        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.parameters(), lr=lr)

        
        if x_stop is not None:
            cover_train, x_train, cover_stop, x_stop = convert_to_tensor(cover_train, x_train, cover_stop, x_stop)
            if not isinstance(cover_stop, torch.Tensor):
                cover_stop = torch.tensor(cover_stop, dtype=torch.float32)
            if not isinstance(x_stop, torch.Tensor):
                x_stop = torch.tensor(x_stop, dtype=torch.float32)
        else:    
            cover_train, x_train = convert_to_tensor(cover_train, x_train, cover_stop, x_stop)
            split_index = int(len(x_train) * split_ratio)
            x_stop = x_train[split_index:]
            x_train = x_train[:split_index]
            cover_stop = cover_train[split_index:]
            cover_train = cover_train[:split_index]

        trainloader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train, cover_train), batch_size= batch_size, shuffle=True)
        stoploader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_stop, cover_stop), batch_size= batch_size, shuffle=True)

        best_loss = float('inf')
        best_weights = None
        patience_counter = 0
        if patience is None:
            patience = self.num_epochs + 1

        if verbose==1:
            print_every = num_epochs // 10 if num_epochs > 10 else 1
        elif verbose==2:
            print_every = 1
        else:
            print_every = num_epochs + 1

        for epoch in range(num_epochs):
            self.train()
            total_loss = 0
            for batch in trainloader:
                x, z = batch  # x: input, z: labels (0 or 1)
                x, z = x.to(device), z.to(device)

                optimizer.zero_grad()
                output = self(x)

                loss = criterion(output, z)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            # Validation
            self.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in stoploader:
                    x, z = batch
                    x, z = x.to(device), z.to(device)
                
                    output = self(x)
                    val_loss += criterion(output, z).item()
            val_loss /= len(stoploader)

            if val_loss < best_loss:
                best_loss = val_loss
                best_weights = copy.deepcopy(self.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print("Early stopping triggered.")
                    print(f"Stopped at {epoch+1}/{num_epochs} - Train Loss: {avg_train_loss:.4f} - Val Loss: {val_loss:.4f} - Best Val Loss: {best_loss:.4f}.")
                    break
            if (epoch+1) % print_every == 0:
                    avg_train_loss = total_loss / len(trainloader)
                    print(f"Epoch ERT {epoch+1}/{num_epochs} - Train Loss: {avg_train_loss:.4f} - Val Loss: {val_loss:.4f} - Best Val Loss: {best_loss:.4f}.")

        if best_weights is not None:
            self.load_state_dict(best_weights)

import numpy as np
from sklearn.cluster import KMeans
from sklearn.base import BaseEstimator, ClassifierMixin

class PartitionWisePredictor(BaseEstimator, ClassifierMixin):
    """
    A custom meta-estimator that partitions the feature space using K-Means 
    and predicts the target variable based on the mean of the training samples 
    within that specific partition (cluster).
    
    For binary classification (Y=0 or 1), the predicted value is the proportion 
    of class 1 samples in the cluster (a probability estimate).
    """
    def __init__(self, n_clusters=3, verbose=False, **kwargs):
        """
        Initializes the PartitionWisePredictor using the Cluster Mean strategy.

        Args:
            n_clusters (int): The number of partitions (clusters) to create.
            **kwargs: Ignored, as no base estimator is used.
        """
        self.n_clusters = n_clusters
        self.clusterer = KMeans(n_clusters=self.n_clusters, random_state=42, n_init='auto')
        self.cluster_means_ = {} 
        self.verbose = verbose

    def fit(self, X, y):
        """
        Fits the clusterer and calculates the mean target value for each cluster.
        """
        if X.shape[0] < self.n_clusters:
            print("Warning: Number of samples is less than n_clusters. Using global mean as fallback.")
            self.global_mean_ = y.mean()
            self.clusterer = None # Disable clustering
            return self

        if self.verbose: 
            print(f"Fitting K-Means to partition data into {self.n_clusters} clusters...")
        cluster_labels = self.clusterer.fit_predict(X)
        
        # 2. Calculate the mean Y value for each partition
        self.cluster_means_ = {}
        for i in range(self.n_clusters):
            partition_indices = np.where(cluster_labels == i)[0]
            y_partition = y[partition_indices]

            if len(y_partition) > 0:
                mean_y = y_partition.mean()
                self.cluster_means_[i] = mean_y
                if self.verbose:
                    print(f"Partition {i} mean Y value: {mean_y:.4f} (based on {len(y_partition)} samples)")
            else:
                self.cluster_means_[i] = 0.5
                if self.verbose: 
                    print(f"Warning: Partition {i} is empty. Assigned neutral mean (0.5).")

        return self

    def predict(self, X):
        """
        Predicts the labels by first identifying the partition for each sample 
        and then using the corresponding stored mean Y value.
        
        Returns the raw probability (mean Y) for classification.
        """
        if self.clusterer is None:
            return np.full(X.shape[0], self.global_mean_)

        cluster_assignments = self.clusterer.predict(X)
        
        y_pred_proba = np.zeros(X.shape[0], dtype=np.float64)
        
        for i in range(self.n_clusters):
            test_indices_in_partition = np.where(cluster_assignments == i)[0]
            
            if len(test_indices_in_partition) > 0:
                mean_value = self.cluster_means_.get(i, 0.5) # Default to 0.5 if not found
                y_pred_proba[test_indices_in_partition] = mean_value
                
        return (y_pred_proba > 0.5).astype(int)
    
    def predict_proba(self, X):
        """
        Returns the probability of class 1 (the mean Y value).
        """
        if self.clusterer is None:
            return np.full((X.shape[0], 2), [1 - self.global_mean_, self.global_mean_])

        cluster_assignments = self.clusterer.predict(X)
        y_proba_1 = np.zeros(X.shape[0], dtype=np.float64)
        
        for i in range(self.n_clusters):
            test_indices_in_partition = np.where(cluster_assignments == i)[0]
            if len(test_indices_in_partition) > 0:
                mean_value = self.cluster_means_.get(i, 0.5)
                y_proba_1[test_indices_in_partition] = mean_value
                
        y_proba_0 = 1.0 - y_proba_1
        return np.column_stack([y_proba_0, y_proba_1])



def convert_to_tensor(cover_train, x_train, cover_stop=None, x_stop=None):
    # Helper to convert pandas to numpy, then to tensor
    def to_tensor(x):
        if isinstance(x, (pd.Series, pd.DataFrame)):
            x = x.to_numpy()
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.float32)
        return x

    cover_train = to_tensor(cover_train)
    x_train = to_tensor(x_train)

    if x_stop is not None:
        cover_stop = to_tensor(cover_stop)
        x_stop = to_tensor(x_stop)
        return cover_train, x_train, cover_stop, x_stop

    return cover_train, x_train