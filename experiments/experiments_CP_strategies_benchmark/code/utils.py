import argparse
import pickle
import json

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
import pandas as pd
import random
import numpy as np
import torch

def get_all_metrics(X_datasets, Y_datasets, grouping_function, conformalizer, alpha, device="cpu"):
    x_test_tensor = X_datasets["x_test"]

    y_test_tensor = Y_datasets["y_test"]

    output_dim = y_test_tensor.shape[1]

    max_number_of_groups = max(1, int(len(y_test_tensor)**(1/4)))

    metrics = {}

    cover_test_tensor = generate_z(x_test_tensor, y_test_tensor, conformalizer)
    
    

    sizes_test = conformalizer.get_volumes(x_test_tensor)**(1/output_dim)
    if isinstance(sizes_test, torch.Tensor):
        sizes_test = torch.nan_to_num(sizes_test, nan=0.0, posinf=0.0, neginf=0.0)
    elif isinstance(sizes_test, np.ndarray):
        sizes_test = np.nan_to_num(sizes_test, nan=0.0, posinf=0.0, neginf=0.0)



    # if isinstance(sizes_test, torch.Tensor):
    #     sizes_test = sizes_test.unsqueeze(1)
    # elif isinstance(sizes_test, np.ndarray):
    #     sizes_test = np.expand_dims(sizes_test, axis=1)
    grouping_function.fit(x_test_tensor, n_groups=max_number_of_groups)
    groups_test_tensor = grouping_function(x_test_tensor)

    FSC_estimator = FSC()
    FSC_value = FSC_estimator.evaluate(cover_test_tensor, groups_test_tensor)
    print("FSC estimate:", FSC_value)
    metrics["FSC"] = FSC_value

    CovGap_estimator = CoverageGap(alpha=alpha)
    CovGap_value = CovGap_estimator.evaluate(cover_test_tensor, groups_test_tensor)
    print("Coverage Gap estimate:", CovGap_value)
    metrics["CovGap"] = CovGap_value

    WCovGap_estimator = WeightedCoverageGap(alpha=alpha)
    WCovGap_value = WCovGap_estimator.evaluate(cover_test_tensor, groups_test_tensor)
    print("W Coverage Gap estimate:", WCovGap_value)
    metrics["WCovGap"] = WCovGap_value

    WSC_estimator = WSC(delta=0.1)
    WSC_value = WSC_estimator.evaluate(x_test_tensor, cover_test_tensor)
    
    print("WSC estimate:", WSC_value)   
    metrics["WSC"] = WSC_value

    EOC_estimator = EOC(alpha=alpha)
    EOC_value = EOC_estimator.evaluate(cover_test_tensor, y_test_tensor, number_max_groups=max_number_of_groups)
    print("EOC estimate:", EOC_value)
    metrics["EOC"] = EOC_value

    SSC_estimator = SSC(alpha=alpha)
    SSC_value = SSC_estimator.evaluate(cover_test_tensor, sizes_test, number_max_groups=max_number_of_groups)
    print("SSC estimate:", SSC_value)
    metrics["SSC"] = SSC_value

    HSIC_estimator = HSIC()
    HSIC_value = HSIC_estimator.evaluate(cover_test_tensor, sizes_test)
    print("HSIC estimate:", HSIC_value)
    metrics["HSIC"] = HSIC_value

    pearson_correlation_estimator = PearsonCorrelation()
    Pearson_value = pearson_correlation_estimator.evaluate(cover_test_tensor, sizes_test)
    print("Pearson correlation estimate:", Pearson_value)
    metrics["Pearson"] = Pearson_value

    print(" ")

    ERT = ERT_LGBM()
    n_splits = 5
    n_groups_ERT = max(1, int( (len(y_test_tensor)*(n_splits-1)/n_splits) **(1/4)))
    results_ERT = ERT.evaluate_all(x_test_tensor, cover_test_tensor, alpha, n_splits=n_splits, n_groups = n_groups_ERT)

    metrics["ERT"] = results_ERT["ERT"]
    metrics["L1_miss"] = results_ERT["L1_miss"]
    metrics["ERT_FSC"] = results_ERT["ERT_FSC"]
    metrics["ERT_CoverageGap"] = results_ERT["ERT_CovGap"]
    metrics["ERT_WCoverageGap"] = results_ERT["ERT_WCovGap"]
    metrics["DBP_1"] = results_ERT["ERT_DBP_1"]
    metrics["DBP_2"] = results_ERT["ERT_DBP_2"]

    print("ERT ERT = ", metrics["ERT"])
    print("ERT L1_miss = ", metrics["L1_miss"])
    print("ERT ERT_FSC = ", metrics["ERT_FSC"])
    print("ERT ERT_CoverageGap = ", metrics["ERT_CoverageGap"])
    print("ERT DBP_1 = ", metrics["DBP_1"])
    print("ERT DBP_2 = ", metrics["DBP_2"])

    metrics["cover"] = cover_test_tensor
    metrics["size"] = sizes_test

    if isinstance(sizes_test, torch.Tensor):
        average_size_test = torch.mean(sizes_test)
    elif isinstance(sizes_test, np.ndarray):
        average_size_test = np.mean(sizes_test)

    metrics["averageSize"] = average_size_test

    return metrics


def get_all_metrics_multi(X_datasets, Y_datasets, model, grouping_function, conformalizer, alpha, device="cpu"):
    x_test_tensor = X_datasets["x_test"]

    y_test_tensor = Y_datasets["y_test"]

    output_dim = y_test_tensor.shape[1]

    max_number_of_groups = max(1, int(len(y_test_tensor)**(1/4)))

    metrics = {}
    
    cover_test_tensor = compute_coverage_indicator(conformalizer, alpha, x_test_tensor, y_test_tensor)
    
    
    
    sizes_test = compute_log_region_size(conformalizer, model, alpha, x_test_tensor, n_samples=100)

    if isinstance(sizes_test, torch.Tensor):
        sizes_test = torch.nan_to_num(sizes_test, nan=0.0, posinf=0.0, neginf=0.0)
    elif isinstance(sizes_test, np.ndarray):
        sizes_test = np.nan_to_num(sizes_test, nan=0.0, posinf=0.0, neginf=0.0)

    sizes_test = torch.exp(sizes_test)**(1/output_dim)

    grouping_function.fit(x_test_tensor, n_groups=max_number_of_groups)
    groups_test_tensor = grouping_function(x_test_tensor)

    FSC_estimator = FSC()
    FSC_value = FSC_estimator.evaluate(cover_test_tensor, groups_test_tensor)
    print("FSC estimate:", FSC_value)
    metrics["FSC"] = FSC_value

    CovGap_estimator = CoverageGap(alpha=alpha)
    CovGap_value = CovGap_estimator.evaluate(cover_test_tensor, groups_test_tensor)
    print("Coverage Gap estimate:", CovGap_value)
    metrics["CovGap"] = CovGap_value

    WCovGap_estimator = WeightedCoverageGap(alpha=alpha)
    WCovGap_value = WCovGap_estimator.evaluate(cover_test_tensor, groups_test_tensor)
    print("W Coverage Gap estimate:", WCovGap_value)
    metrics["WCovGap"] = WCovGap_value

    WSC_estimator = WSC(delta=0.1)
    WSC_value = WSC_estimator.evaluate(x_test_tensor, cover_test_tensor)
    print("WSC estimate:", WSC_value)   
    metrics["WSC"] = WSC_value

    EOC_estimator = EOC(alpha=alpha)
    EOC_value = EOC_estimator.evaluate(cover_test_tensor, y_test_tensor, number_max_groups=max_number_of_groups)
    print("EOC estimate:", EOC_value)
    metrics["EOC"] = EOC_value

    SSC_estimator = SSC(alpha=alpha)
    SSC_value = SSC_estimator.evaluate(cover_test_tensor, sizes_test, number_max_groups=max_number_of_groups)
    print("SSC estimate:", SSC_value)
    metrics["SSC"] = SSC_value

    HSIC_estimator = HSIC()
    HSIC_value = HSIC_estimator.evaluate(cover_test_tensor, sizes_test)
    print("HSIC estimate:", HSIC_value)
    metrics["HSIC"] = HSIC_value

    pearson_correlation_estimator = PearsonCorrelation()
    Pearson_value = pearson_correlation_estimator.evaluate(cover_test_tensor, sizes_test)
    print("Pearson correlation estimate:", Pearson_value)
    metrics["Pearson"] = Pearson_value

    print(" ")

    ERT = ERT_LGBM()
    n_splits = 5
    n_groups_ERT = max(1, int( (len(y_test_tensor)*(n_splits-1)/n_splits) **(1/4)))
    results_ERT = ERT.evaluate_all(x_test_tensor, cover_test_tensor, alpha, n_splits=n_splits, n_groups = n_groups_ERT)

    metrics["ERT"] = results_ERT["ERT"]
    metrics["L1_miss"] = results_ERT["L1_miss"]
    metrics["ERT_FSC"] = results_ERT["ERT_FSC"]
    metrics["ERT_CoverageGap"] = results_ERT["ERT_CovGap"]
    metrics["ERT_WCoverageGap"] = results_ERT["ERT_WCovGap"]
    metrics["DBP_1"] = results_ERT["ERT_DBP_1"]
    metrics["DBP_2"] = results_ERT["ERT_DBP_2"]

    print("ERT ERT = ", metrics["ERT"])
    print("ERT L1_miss = ", metrics["L1_miss"])
    print("ERT ERT_FSC = ", metrics["ERT_FSC"])
    print("ERT ERT_CoverageGap = ", metrics["ERT_CoverageGap"])
    print("ERT DBP_1 = ", metrics["DBP_1"])
    print("ERT DBP_2 = ", metrics["DBP_2"])

    metrics["cover"] = cover_test_tensor
    
    if isinstance(sizes_test, torch.Tensor):
        sizes_test = torch.nan_to_num(sizes_test, nan=0.0, posinf=0.0, neginf=0.0)
    elif isinstance(sizes_test, np.ndarray):
        sizes_test = np.nan_to_num(sizes_test, nan=0.0, posinf=0.0, neginf=0.0)
    
    
    metrics["size"] = sizes_test

    if isinstance(sizes_test, torch.Tensor):
        average_size_test = torch.mean(sizes_test)
    elif isinstance(sizes_test, np.ndarray):
        average_size_test = np.mean(sizes_test)

    metrics["averageSize"] = average_size_test

    return metrics


def get_all_metrics_classif(X_datasets, Y_datasets, grouping_function, conformalizer, alpha, device="cpu"):
    x_test_tensor = X_datasets["x_test"]

    y_test_tensor = Y_datasets["y_test"]
    
    output_dim = y_test_tensor.shape[1]

    max_number_of_groups = max(1, int(len(y_test_tensor)**(1/4)))

    metrics = {}

    cover_test_tensor = torch.tensor(generate_z(x_test_tensor, y_test_tensor, conformalizer))

    sizes_test = conformalizer.get_volumes(x_test_tensor)**(1/output_dim)
    if isinstance(sizes_test, torch.Tensor):
        sizes_test = torch.nan_to_num(sizes_test, nan=0.0, posinf=0.0, neginf=0.0)
    elif isinstance(sizes_test, np.ndarray):
        sizes_test = np.nan_to_num(sizes_test, nan=0.0, posinf=0.0, neginf=0.0)



    # if isinstance(sizes_test, torch.Tensor):
    #     sizes_test = sizes_test.unsqueeze(1)
    # elif isinstance(sizes_test, np.ndarray):
    #     sizes_test = np.expand_dims(sizes_test, axis=1)
        
    grouping_function.fit(x_test_tensor, n_groups=max_number_of_groups)
    groups_test_tensor = grouping_function(x_test_tensor)

    FSC_estimator = FSC()
    FSC_value = FSC_estimator.evaluate(cover_test_tensor, groups_test_tensor)
    print("FSC estimate:", FSC_value)
    metrics["FSC"] = FSC_value

    CovGap_estimator = CoverageGap(alpha=alpha)
    CovGap_value = CovGap_estimator.evaluate(cover_test_tensor, groups_test_tensor)
    print("Coverage Gap estimate:", CovGap_value)
    metrics["CovGap"] = CovGap_value

    WCovGap_estimator = WeightedCoverageGap(alpha=alpha)
    WCovGap_value = WCovGap_estimator.evaluate(cover_test_tensor, groups_test_tensor)
    print("W Coverage Gap estimate:", WCovGap_value)
    metrics["WCovGap"] = WCovGap_value

    WSC_estimator = WSC(delta=0.1)
    WSC_value = WSC_estimator.evaluate(x_test_tensor, cover_test_tensor)
    
    print("WSC estimate:", WSC_value)   
    metrics["WSC"] = WSC_value

    EOC_estimator = EOC(alpha=alpha)
    EOC_value = EOC_estimator.evaluate(cover_test_tensor, y_test_tensor.to(torch.float32), number_max_groups=max_number_of_groups)
    print("EOC estimate:", EOC_value)
    metrics["EOC"] = EOC_value

    SSC_estimator = SSC(alpha=alpha)
    SSC_value = SSC_estimator.evaluate(cover_test_tensor, sizes_test, number_max_groups=max_number_of_groups)
    print("SSC estimate:", SSC_value)
    metrics["SSC"] = SSC_value

    HSIC_estimator = HSIC()
    HSIC_value = HSIC_estimator.evaluate(cover_test_tensor, sizes_test)
    print("HSIC estimate:", HSIC_value)
    metrics["HSIC"] = HSIC_value

    pearson_correlation_estimator = PearsonCorrelation()
    Pearson_value = pearson_correlation_estimator.evaluate(cover_test_tensor, sizes_test)
    print("Pearson correlation estimate:", Pearson_value)
    metrics["Pearson"] = Pearson_value

    print(" ")

    ERT = ERT_LGBM()
    n_splits = 5
    n_groups_ERT = max(1, int( (len(y_test_tensor)*(n_splits-1)/n_splits) **(1/4)))
    results_ERT = ERT.evaluate_all(x_test_tensor, cover_test_tensor, alpha, n_splits=n_splits, n_groups = n_groups_ERT)

    metrics["ERT"] = results_ERT["ERT"]
    metrics["L1_miss"] = results_ERT["L1_miss"]
    metrics["ERT_FSC"] = results_ERT["ERT_FSC"]
    metrics["ERT_CoverageGap"] = results_ERT["ERT_CovGap"]
    metrics["ERT_WCoverageGap"] = results_ERT["ERT_WCovGap"]
    metrics["DBP_1"] = results_ERT["ERT_DBP_1"]
    metrics["DBP_2"] = results_ERT["ERT_DBP_2"]

    print("ERT ERT = ", metrics["ERT"])
    print("ERT L1_miss = ", metrics["L1_miss"])
    print("ERT ERT_FSC = ", metrics["ERT_FSC"])
    print("ERT ERT_CoverageGap = ", metrics["ERT_CoverageGap"])
    print("ERT DBP_1 = ", metrics["DBP_1"])
    print("ERT DBP_2 = ", metrics["DBP_2"])


    metrics["cover"] = cover_test_tensor
    metrics["size"] = sizes_test

    if isinstance(sizes_test, torch.Tensor):
        average_size_test = torch.mean(sizes_test)
    elif isinstance(sizes_test, np.ndarray):
        average_size_test = np.mean(sizes_test)

    metrics["averageSize"] = average_size_test

    return metrics

class KMeans:
    def __init__(self, n_clusters=3, max_iter=300, tol=1e-4, random_state=None):
        """
        Initialize the KMeans class.

        Parameters:
        - n_clusters (int): Number of clusters to form.
        - max_iter (int): Maximum number of iterations of the algorithm.
        - tol (float): Tolerance for convergence. The algorithm stops if the centroids change less than this.
        - random_state (int): Seed for random number generator (for reproducibility).
        """
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.centroids = None

    def fit(self, X):
        """
        Fit the KMeans model to the data.

        Parameters:
        - X (numpy.ndarray): Data to cluster, of shape (n_samples, n_features).
        """
        np.random.seed(self.random_state)
        # Randomly initialize the centroids
        random_indices = np.random.choice(X.shape[0], self.n_clusters, replace=False)
        self.centroids = X[random_indices]

        for i in range(self.max_iter):
            # Assign each point to the nearest centroid
            labels = self._assign_clusters(X)

            # Compute new centroids
            new_centroids = np.array([X[labels == k].mean(axis=0) for k in range(self.n_clusters)])

            # Check for convergence
            if np.linalg.norm(new_centroids - self.centroids) < self.tol:
                break

            self.centroids = new_centroids

    def predict(self, X):
        """
        Predict the closest cluster for each sample in X.

        Parameters:
        - X (numpy.ndarray): Data to predict, of shape (n_samples, n_features).

        Returns:
        - labels (numpy.ndarray): Index of the cluster each sample belongs to.
        """
        return self._assign_clusters(X)

    def _assign_clusters(self, X):
        """
        Assign each point in X to the nearest centroid.

        Parameters:
        - X (numpy.ndarray): Data to cluster, of shape (n_samples, n_features).

        Returns:
        - labels (numpy.ndarray): Index of the cluster each sample belongs to.
        """
        distances = np.linalg.norm(X[:, np.newaxis] - self.centroids, axis=2)
        return np.argmin(distances, axis=1)

def seed_everything(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False  