import json
import pickle
import argparse


import numpy as np
import matplotlib.pyplot as plt

from utils import *

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from data_loading import *

import json

from covmetrics import ERT, WSC

from covmetrics.losses import (
    brier_score,
    L1_miscoverage
)
from tabicl import TabICLClassifier
from conformalizer import *
from networks import CriterionModel

from benchmark_methods.OT_predictor import *
from benchmark_methods.MVCS import *
from benchmark_methods.hyper_rectangle import HyperRectanglePredictor, hyperRecScorer
from benchmark_methods.standardized_residuals import StandardizedResiduals

import pandas as pd
from pathlib import Path

import sys
import os

# --- BLOC DE CONFIGURATION DU PATH ---

current_script_dir = os.path.dirname(os.path.abspath(__file__))
path_to_add = os.path.join(current_script_dir, "approaches", "multi")
if not os.path.exists(path_to_add):
    print(f"ERREUR CRITIQUE : Le dossier n'existe pas : {path_to_add}")
    print(f"Vérifie l'arborescence. Dossier actuel : {os.getcwd()}")
else:
    print(f"Succès : Ajout de {path_to_add} au Python Path")
    sys.path.insert(0, path_to_add)
# -------------------------------------

try:
    from moc.models.trainers.lightning_trainer import get_lightning_trainer
except ImportError as e:
    print("\n--- DIAGNOSTIC D'ERREUR ---")
    print(f"L'import a échoué : {e}")
    print("Vérifie que :")
    print("1. Le dossier 'approaches/multi/moc' existe.")
    print("2. Le dossier 'approaches/multi/moc' contient un fichier '__init__.py'.")
    print("3. Le dossier 'approaches/multi/moc/models' contient un fichier '__init__.py'.")
    sys.exit(1)


from moc.models.mqf2.lightning_module import MQF2LightningModule
from moc.datamodules.real_datamodule import RealDataModule
from moc.metrics.metrics_computer import compute_coverage_indicator, compute_log_region_size
from moc.conformal.conformalizers import C_HDR, L_CP, PCP, CP2_PCP_Linear, C_PCP, DR_CP, HD_PCP, STDQR, CopulaCPTS

import time

# from moc.models.mqf2.lightning_module import MQF2LightningModule
# from moc.datamodules.real_datamodule import RealDataModule
# from moc.metrics.metrics_computer import compute_coverage_indicator, compute_log_region_size
# from moc.conformal.conformalizers import C_HDR, L_CP, PCP, CP2_PCP_Linear, C_PCP, DR_CP, HD_PCP, STDQR, CopulaCPTS


import warnings
warnings.filterwarnings("ignore")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Script avec argument config_name")
    parser.add_argument("config_name", type=str, help="Nom de la configuration")
    parser.add_argument("experiment_index", type=int, help="Index of the experiment (seed)")

    args = parser.parse_args()
    config_name = args.config_name
    experiment_index = args.experiment_index  # Use this as seed
    seed_everything(experiment_index)
    
    # Load parameters
    config_path = "../parameters/parameters_1D_reg/" + config_name + ".json"
    with open(config_path, 'r') as file: 
        parameters = json.load(file)

    # Load data
    folder_path = "../../../data/reg_1D/" + parameters["load_name"]
    X, Y = load_data_1D_reg(folder_path)
    X, Y = clean(X, Y)

    alpha = 0.1

    batch_size = parameters["batch_size"]

    use_lr_scheduler = True
    keep_best = True
    normalize = True

    dtype = torch.float64 if parameters["dtype"] == "float64" else torch.float32


    splits = [0.5, 0.1, 0.1, 0.3]

    subsets = split_and_preprocess(X, Y, splits=splits, normalize=normalize)

    x_train, y_train, x_calibration, y_calibration, x_test, y_test, x_stop, y_stop = subsets["X_train"], subsets["Y_train"], subsets["X_calibration"], subsets["Y_calibration"], subsets["X_test"], subsets["Y_test"], subsets["X_stop"], subsets["Y_stop"]

    print("X_train shape:", x_train.shape, "Y_train shape:", y_train.shape)
    print("X_cal shape:", x_calibration.shape, "Y_cal shape:", y_calibration.shape)
    print("X_test shape:", x_test.shape, "Y_test shape:", y_test.shape)
    print("X_stop shape:", x_stop.shape, "Y_stop shape:", y_stop.shape)


    n_train = x_train.shape[0]
    n_test = x_test.shape[0]
    n_calibration = x_calibration.shape[0]
    n_stop = x_stop.shape[0]

    x_train_tensor = torch.tensor(x_train, dtype=dtype)
    y_train_tensor = torch.tensor(y_train, dtype=dtype)
    x_stop_tensor = torch.tensor(x_stop, dtype=dtype)
    y_stop_tensor = torch.tensor(y_stop, dtype=dtype)
    x_calibration_tensor = torch.tensor(x_calibration, dtype=dtype)
    y_calibration_tensor = torch.tensor(y_calibration, dtype=dtype)
    x_test_tensor = torch.tensor(x_test, dtype=dtype)
    y_test_tensor = torch.tensor(y_test, dtype=dtype)

    import json
    seed_everything(experiment_index)

    input_dim = x_train.shape[1]
    output_dim = y_train.shape[1]

    tab_alpha = [0.1]

    num_epochs = parameters["num_epochs_model"]
    batch_size = parameters["batch_size"]
    lr = parameters["lr_model"]

    dtype = torch.float32 if parameters["dtype"] == "float32" else torch.float64

    x_train_tensor = torch.tensor(x_train, dtype=dtype)
    y_train_tensor = torch.tensor(y_train, dtype=dtype)
    x_stop_tensor = torch.tensor(x_stop, dtype=dtype)
    y_stop_tensor = torch.tensor(y_stop, dtype=dtype)
    x_calibration_tensor = torch.tensor(x_calibration, dtype=dtype)
    y_calibration_tensor = torch.tensor(y_calibration, dtype=dtype)
    x_test_tensor = torch.tensor(x_test, dtype=dtype)
    y_test_tensor = torch.tensor(y_test, dtype=dtype)
    x_train_and_stop_tensor = torch.concat([x_train_tensor, x_stop_tensor])
    y_train_and_stop_tensor = torch.concat([y_train_tensor, y_stop_tensor])
    
    trainloader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train_tensor, y_train_tensor), batch_size= batch_size, shuffle=True)
    stoploader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_stop_tensor, y_stop_tensor), batch_size= batch_size, shuffle=True)

    train_and_stop_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train_and_stop_tensor, y_train_and_stop_tensor), batch_size= batch_size, shuffle=True)
    calibrationloader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_calibration_tensor, y_calibration_tensor), batch_size= batch_size, shuffle=True)

    List_of_all_your_losses = [brier_score, L1_miscoverage]

    for alpha in tab_alpha:
        standardized_residuals = StandardizedResiduals(input_dim, 
                        output_dim,
                        hidden_dim = 256,
                        num_layers = 3
                        )

        standardized_residuals.fit(
                            X_train=x_train_tensor,
                            y_train=y_train_tensor,
                            X_val=x_stop_tensor,
                            y_val =y_stop_tensor,
                            num_epochs=num_epochs,
                            lr=lr,
                            verbose = 1
                        )
        
        standardized_residuals.conformalize(x_calibration_tensor, y_calibration_tensor, alpha)
        average_volume = standardized_residuals.get_average_volume(x_test_tensor, scaled=True)
        start = time.time()
        cover_standardized = standardized_residuals.get_cover(x_test_tensor, y_test_tensor)
        end = time.time()
        time_method = end - start
        coverage = np.mean(np.asarray(cover_standardized))
        WSC_method = WSC().evaluate(x_test_tensor, cover_standardized, alpha)
        ERT_estimator = ERT(TabICLClassifier)
        ERT_value_dic = ERT_estimator.evaluate_multiple_losses(x_test_tensor, cover_standardized, alpha, all_losses = List_of_all_your_losses)
        L1ERT_method = ERT_value_dic["ERT_L1_miscoverage"]
        L2ERT_method = ERT_value_dic["ERT_brier_score"]

        name = "standardizedresiduals"
        file_path = Path("../results/results_benchmark_1D.csv")
        new_row = {
            "dataset": config_name,
            "experiment": experiment_index,
            "alpha": alpha,
            f"volume_{name}": np.array(average_volume),
            f"coverage_{name}": coverage,
            f"L1ERT_{name}": L1ERT_method,
            f"L2ERT_{name}": L2ERT_method,
            f"WSC_{name}": WSC_method,
            f"time_{name}": time_method,
        }

        if file_path.exists():
            df = pd.read_csv(file_path)
            
            mask = (
                (df["dataset"] == config_name) & 
                (df["experiment"] == experiment_index) & 
                (df["alpha"] == alpha)
            )
            
            if mask.any():
                for key, value in new_row.items():
                    df.loc[mask, key] = value
            else:
                df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        else:
            df = pd.DataFrame([new_row])
        df.to_csv(file_path, index=False)

        mse_model = CriterionModel(input_dim, output_dim, parameters["hidden_dim_model"], parameters["n_hidden_layers_model"])
        print("Training MSE model...")
        mse_model.fit(trainloader, stoploader, num_epochs=parameters["num_epochs_model"], lr=parameters["lr_model"], verbose=1, dtype=dtype)
        print("MSE model trained.\n")

        scorer = lp_y_f_x(mse_model)
        conformalizer = Conformalizer(get_scores=scorer)
        
        conformalizer.conformalize(x_calibration_tensor, y_calibration_tensor, alpha=alpha)
        start = time.time()
        cover = conformalizer.get_cover(x_test_tensor, y_test_tensor)
        end = time.time()
        time_method = end - start

        sizes_test = conformalizer.get_volumes(x_test_tensor)**(1/output_dim)
        if isinstance(sizes_test, torch.Tensor):
            sizes_test = torch.nan_to_num(sizes_test, nan=0.0, posinf=0.0, neginf=0.0)
        elif isinstance(sizes_test, np.ndarray):
            sizes_test = np.nan_to_num(sizes_test, nan=0.0, posinf=0.0, neginf=0.0)
        average_volume = np.mean(np.asarray(sizes_test))
        coverage = np.mean(np.asarray(cover))
        WSC_method = WSC().evaluate(x_test_tensor, cover, alpha)
        ERT_estimator = ERT(TabICLClassifier)
        ERT_value_dic = ERT_estimator.evaluate_multiple_losses(x_test_tensor, cover, alpha, all_losses = List_of_all_your_losses)
        L1ERT_method = ERT_value_dic["ERT_L1_miscoverage"]
        L2ERT_method = ERT_value_dic["ERT_brier_score"]

        name = "mse"
        new_row = {
            "dataset": config_name,
            "experiment": experiment_index,
            "alpha": alpha,
            f"volume_{name}": np.array(average_volume),
            f"coverage_{name}": coverage,
            f"L1ERT_{name}": L1ERT_method,
            f"L2ERT_{name}": L2ERT_method,
            f"WSC_{name}": WSC_method,
            f"time_{name}": time_method,
        }

        if file_path.exists():
            df = pd.read_csv(file_path)
            
            mask = (
                (df["dataset"] == config_name) & 
                (df["experiment"] == experiment_index) & 
                (df["alpha"] == alpha)
            )
            
            if mask.any():
                for key, value in new_row.items():
                    df.loc[mask, key] = value
            else:
                df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        else:
            df = pd.DataFrame([new_row])
        df.to_csv(file_path, index=False)

        model_center = copy.deepcopy(mse_model) 
        model_matrix = MatrixPredictorMVCS(input_dim, 
                                        output_dim,
                                        output_dim, 
                                        parameters["hidden_dim_model_matrix_mvcs"], 
                                        parameters["n_hidden_dim_matrix_mvcs"]
                                        )

        MVCS_predictor = MVCSPredictor(model_center, model_matrix)

        MVCS_predictor.fit(trainloader, 
                            stoploader, 
                            alpha,
                            num_epochs = parameters["num_epochs_mvcs"],             # The total number of epochs
                            num_epochs_mat_only = 0,    # The first 100 epochs are used to train the matrix model only
                            lr_model = parameters["lr_center_mvcs"],            # The learning rate for the center model
                            lr_q = parameters["lr_q_mvcs"],                  # The learning rate for q (the q-norm)
                            lr_matrix_model = parameters["lr_matrix_mvcs"],      # The learning rate for the matrix model
                            use_lr_scheduler = True,      # Use a learning rate scheduler (with cosine annealing)
                            verbose = 1,                  # The verbosity level (0 : No verbose; 1: Print the loss 10 times or 2: Print the loss at each epoch)
                            stop_on_best = True,          # Stop the training when the best model is found on a stop set (that is different from the calibration set and test set)
                            loss_strategy = "log_volume", # The loss strategy to use (either the log volume or the exact volume)
                            use_epsilon = False,          # Add an epsilon to the loss to avoid numerical issues, usally not needed
                            )

        mvcs_scorer = MVCSScorer(MVCS_predictor)

        conformalizer = Conformalizer(get_scores=mvcs_scorer)
        conformalizer.conformalize(x_calibration_tensor, y_calibration_tensor, alpha=alpha)

        start = time.time()
        cover = conformalizer.get_cover(x_test_tensor, y_test_tensor)
        end = time.time()
        time_method = end - start

        sizes_test = conformalizer.get_volumes(x_test_tensor)**(1/output_dim)
        if isinstance(sizes_test, torch.Tensor):
            sizes_test = torch.nan_to_num(sizes_test, nan=0.0, posinf=0.0, neginf=0.0)
        elif isinstance(sizes_test, np.ndarray):
            sizes_test = np.nan_to_num(sizes_test, nan=0.0, posinf=0.0, neginf=0.0)
        average_volume = np.mean(np.asarray(sizes_test))

        coverage = np.mean(np.asarray(cover))
        WSC_method = WSC().evaluate(x_test_tensor, cover, alpha)
        ERT_estimator = ERT(TabICLClassifier)
        ERT_value_dic = ERT_estimator.evaluate_multiple_losses(x_test_tensor, cover, alpha, all_losses = List_of_all_your_losses)
        L1ERT_method = ERT_value_dic["ERT_L1_miscoverage"]
        L2ERT_method = ERT_value_dic["ERT_brier_score"]

        name = "mvcs"
        new_row = {
            "dataset": config_name,
            "experiment": experiment_index,
            "alpha": alpha,
            f"volume_{name}": np.array(average_volume),
            f"coverage_{name}": coverage,
            f"L1ERT_{name}": L1ERT_method,
            f"L2ERT_{name}": L2ERT_method,
            f"WSC_{name}": WSC_method,
            f"time_{name}": time_method,
        }

        if file_path.exists():
            df = pd.read_csv(file_path)
            
            mask = (
                (df["dataset"] == config_name) & 
                (df["experiment"] == experiment_index) & 
                (df["alpha"] == alpha)
            )
            
            if mask.any():
                for key, value in new_row.items():
                    df.loc[mask, key] = value
            else:
                df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        else:
            df = pd.DataFrame([new_row])
        df.to_csv(file_path, index=False)

        hyper_rectangle = HyperRectanglePredictor(input_dim = x_train.shape[1], output_dim= y_train.shape[1], alpha=alpha,
                                            hidden_dim = parameters["hidden_dim_hr"], n_layers = parameters["n_hidden_layers_hr"]
                                            )
        
        hyper_rectangle.fit(x_train_tensor, y_train_tensor, x_stop_tensor, y_stop_tensor, verbose=1, 
                            num_epochs = parameters["num_epochs_hr"], 
                            lr = parameters["lr_hr"], )

        hyper_rectangle_scorer = hyperRecScorer(hyper_rectangle)
        conformalizer = Conformalizer(get_scores=hyper_rectangle_scorer)

        conformalizer.conformalize(x_calibration_tensor, y_calibration_tensor, alpha=alpha)

        start = time.time()
        cover = conformalizer.get_cover(x_test_tensor, y_test_tensor)
        end = time.time()
        time_method = end - start

        sizes_test = conformalizer.get_volumes(x_test_tensor)**(1/output_dim)
        if isinstance(sizes_test, torch.Tensor):
            sizes_test = torch.nan_to_num(sizes_test, nan=0.0, posinf=0.0, neginf=0.0)
        elif isinstance(sizes_test, np.ndarray):
            sizes_test = np.nan_to_num(sizes_test, nan=0.0, posinf=0.0, neginf=0.0)
        average_volume = np.mean(np.asarray(sizes_test.detach().cpu()))

        coverage = np.mean(np.asarray(cover))
        WSC_method = WSC().evaluate(x_test_tensor, cover, alpha)
        ERT_estimator = ERT(TabICLClassifier)
        ERT_value_dic = ERT_estimator.evaluate_multiple_losses(x_test_tensor, cover, alpha, all_losses = List_of_all_your_losses)
        L1ERT_method = ERT_value_dic["ERT_L1_miscoverage"]
        L2ERT_method = ERT_value_dic["ERT_brier_score"]

        name = "HR"
        new_row = {
            "dataset": config_name,
            "experiment": experiment_index,
            "alpha": alpha,
            f"volume_{name}": np.array(average_volume),
            f"coverage_{name}": coverage,
            f"L1ERT_{name}": L1ERT_method,
            f"L2ERT_{name}": L2ERT_method,
            f"WSC_{name}": WSC_method,
            f"time_{name}": time_method,
        }

        if file_path.exists():
            df = pd.read_csv(file_path)
            
            mask = (
                (df["dataset"] == config_name) & 
                (df["experiment"] == experiment_index) & 
                (df["alpha"] == alpha)
            )
            
            if mask.any():
                for key, value in new_row.items():
                    df.loc[mask, key] = value
            else:
                df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        else:
            df = pd.DataFrame([new_row])
        df.to_csv(file_path, index=False)




   

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")  # ignore tous les warnings dans ce bloc

        seed_everything(experiment_index)
        model = MQF2LightningModule(input_dim, output_dim)
        max_epochs = parameters.get("max_epochs", 200)
        trainer = get_lightning_trainer( max_epochs=max_epochs )
        trainer.fit(model, train_dataloaders=train_and_stop_loader)

        conformalizers = {
            'DR-CP': DR_CP,
            'C-HDR': C_HDR,
            'PCP': PCP,
            'HD-PCP': HD_PCP,
            'C-PCP': C_PCP,
            'CP2-PCP-Linear': CP2_PCP_Linear,
            'L-CP': L_CP,
            'STDQR': STDQR,
            'CopulaCPTS': CopulaCPTS,
        }

        for name, conformalizer_class in conformalizers.items():
            seed_everything(experiment_index)
            print("Method :", name)

            conformalizer = conformalizer_class(calibrationloader, model)
            start = time.time()
            cover = compute_coverage_indicator(conformalizer, alpha, x_test_tensor, y_test_tensor)
            end = time.time()
            coverage = torch.mean(cover).item()
            if coverage > 0.99:
                conformalizer = conformalizer_class(calibrationloader, model, n_samples=200)
                start = time.time()
                cover = compute_coverage_indicator(conformalizer, alpha, x_test_tensor, y_test_tensor)
                end = time.time()
                coverage = torch.mean(cover).item()
            if coverage > 0.99:
                continue
            print("cover ok")
            sizes_test = compute_log_region_size(conformalizer, model, alpha, x_test_tensor)
            if isinstance(sizes_test, torch.Tensor):
                sizes_test = torch.nan_to_num(sizes_test, nan=0.0, posinf=0.0, neginf=0.0)
            elif isinstance(sizes_test, np.ndarray):
                sizes_test = np.nan_to_num(sizes_test, nan=0.0, posinf=0.0, neginf=0.0)
            average_volume = torch.mean(torch.exp(sizes_test)**(1/output_dim)).item()
            print("volume", average_volume)
            
            print('coverage', coverage)
            time_method = end - start                

            coverage = np.mean(np.asarray(cover))
            WSC_method = WSC().evaluate(x_test_tensor, cover, alpha)
            ERT_estimator = ERT(TabICLClassifier)
            ERT_value_dic = ERT_estimator.evaluate_multiple_losses(x_test_tensor, cover, alpha, all_losses = List_of_all_your_losses)
            L1ERT_method = ERT_value_dic["ERT_L1_miscoverage"]
            L2ERT_method = ERT_value_dic["ERT_brier_score"]

            new_row = {
                "dataset": config_name,
                "experiment": experiment_index,
                "alpha": alpha,
                f"volume_{name}": np.array(average_volume),
                f"coverage_{name}": coverage,
                f"L1ERT_{name}": L1ERT_method,
                f"L2ERT_{name}": L2ERT_method,
                f"WSC_{name}": WSC_method,
                f"time_{name}": time_method,
            }

            if file_path.exists():
                df = pd.read_csv(file_path)
                
                mask = (
                    (df["dataset"] == config_name) & 
                    (df["experiment"] == experiment_index) & 
                    (df["alpha"] == alpha)
                )
                
                if mask.any():
                    for key, value in new_row.items():
                        df.loc[mask, key] = value
                else:
                    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
            else:
                df = pd.DataFrame([new_row])
            df.to_csv(file_path, index=False)

            print("\n\n##########################################\n\n")
