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

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

if __name__ == '__main__':
    seed_everything(42)
    parser = argparse.ArgumentParser(description="Script avec argument config_name")
    parser.add_argument("config_name", type=str, help="Nom de la configuration")
    parser.add_argument("experiment_index", type=int, help="Index of the experiment (seed)")

    args = parser.parse_args()
    config_name = args.config_name
    experiment_index = args.experiment_index  # Use this as seed

    # Load parameters
    config_path = "../parameters_multi_reg/" + config_name + ".json"
    with open(config_path, 'r') as file: 
        parameters = json.load(file)

    # Load data
    load_path = "../../data/processed_data/" + parameters["load_name"] + ".npz"
    X, Y = load_data(load_path)

    alpha = 0.1

    batch_size = parameters["batch_size"]

    use_lr_scheduler = True
    keep_best = True
    normalize = True

    dtype = torch.float64 if parameters["dtype"] == "float64" else torch.float32


    splits = [0.7, 0.1, 0.1, 0.1]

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
    seed_everything(42)

    input_size = x_train.shape[1]
    output_size = y_train.shape[1]

    n_train = x_train.shape[0]
    n_test = x_test.shape[0]
    n_calibration = x_calibration.shape[0]
    n_stop = x_stop.shape[0]

    device = "cpu"
    dtype = torch.float32

    x_train_tensor = torch.tensor(x_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
    x_stop_tensor = torch.tensor(x_stop, dtype=torch.float32)
    y_stop_tensor = torch.tensor(y_stop, dtype=torch.float32)
    x_calibration_tensor = torch.tensor(x_calibration, dtype=torch.float32)
    y_calibration_tensor = torch.tensor(y_calibration, dtype=torch.float32)
    x_test_tensor = torch.tensor(x_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.float32)

    X_datasets = {"x_test": x_test_tensor,
                "x_calibration": x_calibration_tensor,
                "x_stop": x_stop_tensor
    }

    Y_datasets = {"y_test": y_test_tensor,
                "y_calibration": y_calibration_tensor,
                "y_stop": y_stop_tensor
    }

    grouping_function = KMeansGrouping()
    grouping_function.fit(x_calibration_tensor)


    num_workers = parameters.get("num_workers", 0)
    trainloader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train_tensor, y_train_tensor), batch_size= parameters["batch_size"], shuffle=True, num_workers=num_workers)
    stoploader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_stop_tensor, y_stop_tensor), batch_size= parameters["batch_size"], shuffle=True, num_workers=num_workers)
    calibrationloader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_calibration_tensor, y_calibration_tensor), batch_size= parameters["batch_size"], shuffle=True, num_workers=num_workers)
    testloader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test_tensor, y_test_tensor), batch_size= parameters["batch_size"], shuffle=True, num_workers=num_workers)

    trainloader_mvcs = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train_tensor, y_train_tensor), batch_size= parameters["batch_size_mvcs"], shuffle=True, num_workers=num_workers)
    stoploader_mvcs = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_stop_tensor, y_stop_tensor), batch_size= parameters["batch_size_mvcs"], shuffle=True, num_workers=num_workers)
    calibrationloader_mvcs = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_calibration_tensor, y_calibration_tensor), batch_size= parameters["batch_size_mvcs"], shuffle=True, num_workers=num_workers)
    testloader_mvcs = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test_tensor, y_test_tensor), batch_size= parameters["batch_size_mvcs"], shuffle=True, num_workers=num_workers)


    results = {}

    # if torch.backends.mps.is_available():  
    #     device = torch.device("mps")
    # elif torch.cuda.is_available():        
    #     device = torch.device("cuda")
    # else:                                  
    #     device = torch.device("cpu")

    def save_results():
        save_path = f"../results/multi_reg/{parameters['load_name']}_{experiment_index}_ERT_results.pkl"

        with open(save_path, "wb") as f:
            pickle.dump(results, f)
        print('Results saved')


    seed_everything(experiment_index)
    print(f"Running experiment {experiment_index} with seed {experiment_index}")

    
    ####################################################
    ################# MSE Model ########################
    ####################################################


    mse_model = CriterionModel(input_size, output_size, parameters["hidden_dim_model"], parameters["n_hidden_layers_model"])
    print("Training MSE model...")
    mse_model.fit(trainloader, stoploader, num_epochs=parameters["num_epochs_model"], lr=parameters["lr_model"], verbose=1, device=device, dtype=dtype)
    print("MSE model trained.\n")

    scorer = lp_y_f_x(mse_model)
    mse_conformalizer = Conformalizer(get_scores=scorer)
    mse_conformalizer.conformalize(x_calibration_tensor, y_calibration_tensor, alpha=alpha)
    coverage_mse = mse_conformalizer.get_average_coverage(x_test_tensor, y_test_tensor)

    print('\nMSE Metrics')
    metric_mse = get_all_metrics(X_datasets, Y_datasets, grouping_function, mse_conformalizer, alpha, device="cpu")

    print("\n\n##########################################\n\n")
    

    ####################################################
    ################# Gaussian CP ######################
    ####################################################

    
    # model_center = CriterionModel(input_size, output_size, hidden_dim_model, n_hidden_layers_model)
    # model_center = ModelTabkit(input_size, output_size)
    # dataset = trainloader.dataset  
    # n_total = len(dataset)
    # n_train = int(n_total * 0.6)
    # n_val = n_total - n_train
    # train_dataset, val_dataset = random_split(dataset, [n_train, n_val])
    # trainloader1 = DataLoader(train_dataset, batch_size=trainloader.batch_size, shuffle=True)
    # trainloader2 = DataLoader(val_dataset, batch_size=trainloader.batch_size, shuffle=True)
    
    # model_center.fit(trainloader1, stoploader)
    # model_matrix = MatrixModel(input_size, output_size, parameters["hidden_dim_model_matrix_gaussian"], parameters["n_hidden_dim_matrix_gaussian"])
    # gaussian_level_sets = GaussianPredictorLevelsetsTabkit(model_center, model_matrix, dtype=dtype)

    # gaussian_level_sets.fit(trainloader2, 
    #                     stoploader, 
    #                     num_epochs = parameters["num_epochs_gaussian"],
    #                     lr_center_models = 0.0,  # This value can change if you want to update the center model
    #                     lr_matrix_models = parameters["lr_matrix_gaussian"],
    #                     use_lr_scheduler = use_lr_scheduler,
    #                     verbose = 1,
    #                     stop_on_best = keep_best
    #                     )

    model_center = copy.deepcopy(mse_model) 
    model_matrix = MatrixModel(input_size, output_size, parameters["hidden_dim_model_matrix_gaussian"], parameters["n_hidden_dim_matrix_gaussian"])
    gaussian_level_sets = GaussianPredictorLevelsets(model_center, model_matrix, dtype=dtype)
    
    gaussian_level_sets.fit(trainloader, 
                            stoploader, 
                            num_epochs = parameters["num_epochs_gaussian"],
                            lr_center_models = 0.0,  # This value can change if you want to update the center model
                            lr_matrix_models = parameters["lr_matrix_gaussian"],
                            use_lr_scheduler = use_lr_scheduler,
                            verbose = 1,
                            stop_on_best = keep_best
                            )

    gaussian_scorer = GaussianScorer(gaussian_level_sets)
    gaussian_conformalizer = Conformalizer(get_scores=gaussian_scorer)
    gaussian_conformalizer.conformalize(x_calibration_tensor, y_calibration_tensor, alpha=alpha)
    coverage_gaussian = gaussian_conformalizer.get_average_coverage(x_test_tensor, y_test_tensor)

    print('\nGaussianCP Metrics')
    metric_gaussianCP = get_all_metrics(X_datasets, Y_datasets, grouping_function, gaussian_conformalizer, alpha, device="cpu")

    print("\n\n##########################################\n\n")
    

    ####################################################
    ###################### MVCS ########################
    ####################################################

    model_center = copy.deepcopy(mse_model) 
    model_matrix = MatrixModel(input_size, output_size, parameters["hidden_dim_model_matrix_mvcs"], parameters["n_hidden_dim_matrix_mvcs"])
    MVCS_predictor = MVCSPredictor(model_center, model_matrix)

    MVCS_predictor.fit(trainloader_mvcs, 
                        stoploader_mvcs, 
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
    mvcs_conformalizer = Conformalizer(get_scores=mvcs_scorer)
    mvcs_conformalizer.conformalize(x_calibration_tensor, y_calibration_tensor, alpha=alpha)
    coverage_mvcs = mvcs_conformalizer.get_average_coverage(x_test_tensor, y_test_tensor)  

    print('\nMVCS Metrics')
    metric_MVCS = get_all_metrics(X_datasets, Y_datasets, grouping_function, mvcs_conformalizer, alpha, device="cpu")

    print("\n\n##########################################\n\n")



    ####################################################
    ################# HyperRectangle ###################
    ####################################################

    hyper_rectangle = HyperRectanglePredictor(input_dim = x_train.shape[1], output_dim= y_train.shape[1], alpha=alpha,
                                            hidden_dim = parameters["hidden_dim_hr"], n_layers = parameters["n_hidden_layers_hr"],
                                            device=device)
    hyper_rectangle.fit(x_train_tensor, y_train_tensor, x_stop_tensor, y_stop_tensor, verbose=1, 
                        num_epochs = parameters["num_epochs_hr"], 
                        lr = parameters["lr_hr"], )

    hyper_rectangle_scorer = hyperRecScorer(hyper_rectangle)
    hr_conformalizer = Conformalizer(get_scores=hyper_rectangle_scorer)
    hr_conformalizer.conformalize(x_calibration_tensor, y_calibration_tensor, alpha=alpha)
    coverage_hr = hr_conformalizer.get_average_coverage(x_test_tensor, y_test_tensor)

    print('\nHyperrectangle Metrics')
    metric_HR = get_all_metrics(X_datasets, Y_datasets, grouping_function, hr_conformalizer, alpha, device="cpu")

    print("\n\n##########################################\n\n")



    results[0] = {
        "MSE": metric_mse,
        "GaussianCP": metric_gaussianCP,
        "MVCS": metric_MVCS,
        "HR": metric_HR
    }


    ####################################################
    ####################### L_CP #######################
    ####################################################

    # metric_LCP = get_all_metrics_multi(X_datasets, Y_datasets, grouping_function, LCP_conformalizer, alpha, device="cpu")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")  # ignore tous les warnings dans ce bloc

        model = MQF2LightningModule(input_size, output_size)
        trainer = get_lightning_trainer(max_epochs=parameters["max_epochs_multi"])
        trainer.fit(model, train_dataloaders=trainloader)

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

        # boucle automatique sur chaque conformalizer
        for name, conformalizer_class in conformalizers.items():
            print("Method :", name)
            conformalizer = conformalizer_class(calibrationloader, model)

            # calcul des métriques pour ce conformalizer
            metrics = get_all_metrics_multi(
                X_datasets,
                Y_datasets,
                model,
                grouping_function,
                conformalizer,
                alpha, 
                device="cpu"
            )

            results[0][name] = metrics

            print("\n\n##########################################\n\n")


    save_results()

    print("All experiments completed.")
