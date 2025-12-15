import argparse
import pickle
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import warnings

from utils import *
from data_loading import *
from conformalizer import *
from ERT import *

from pytabkit import RealMLP_TD_S_Regressor
from networks import *

warnings.filterwarnings("ignore", category=FutureWarning)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Script avec argument config_name")
    parser.add_argument("config_name", type=str, help="Nom de la configuration")
    parser.add_argument("experiment_index", type=int, help="Index of the experiment (seed)")

    args = parser.parse_args()
    config_name = args.config_name
    experiment_index = args.experiment_index  # Use this as seed

    seed_everything(experiment_index)
    
    # Load parameters
    config_path = "../parameters_1D_reg/" + config_name + ".json"
    with open(config_path, 'r') as file: 
        parameters = json.load(file)

    # Load data
    folder_path = "../../data/reg_1D/" + parameters["load_name"]
    X, Y = load_data_1D_reg(folder_path)
    X, Y = clean(X, Y)

    if torch.backends.mps.is_available():  
        device = torch.device("mps")
    elif torch.cuda.is_available():        
        device = torch.device("cuda")
    else:                                  
        device = torch.device("cpu")

    alpha = 0.1

    splits = [0.4, 0.1, 0.5]

    subsets = split_and_preprocess(X, Y, splits=splits, normalize=True)

    x_train, y_train, x_calibration, y_calibration, x_test, y_test = subsets["X_train"], subsets["Y_train"], subsets["X_calibration"], subsets["Y_calibration"], subsets["X_test"], subsets["Y_test"]

    print("X_train shape:", x_train.shape, "Y_train shape:", y_train.shape)
    print("X_cal shape:", x_calibration.shape, "Y_cal shape:", y_calibration.shape)
    print("X_test shape:", x_test.shape, "Y_test shape:", y_test.shape)

    n_train = x_train.shape[0]
    n_test = x_test.shape[0]
    n_calibration = x_calibration.shape[0]
    

    input_size = x_train.shape[1]
    output_size = y_train.shape[1]

    n_train = x_train.shape[0]
    n_test = x_test.shape[0]
    n_calibration = x_calibration.shape[0]

    device = "cpu"

    results = {}

    def save_results():
        save_path = f"../results_comparison/files/{parameters['load_name']}_{experiment_index}_all_ERT_results.pkl"
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        with open(save_path, "wb") as f:
            pickle.dump(results, f)
        print('Results saved')

    print(f"Running experiment {experiment_index} with seed {experiment_index}")

    mse_model = RealMLP_TD_S_Regressor(n_cv=2, val_metric_name='brier', verbosity=False)
    mse_model.fit(x_train, y_train)

    scorer = lp_y_f_x(mse_model)
    mse_conformalizer = Conformalizer(get_scores=scorer)
    mse_conformalizer.conformalize(x_calibration, y_calibration, alpha=alpha)
    coverage_mse = mse_conformalizer.get_average_coverage(x_test, y_test)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")

        results = {}
        results[experiment_index] = {}

        cover_test = generate_z(x_test, y_test, mse_conformalizer)

        number_samples_to_use = np.logspace(np.log10(300), np.log10(len(x_test)), 10)
        number_samples_to_use = np.round(number_samples_to_use).astype(int)
        number_samples_to_use = [300]

        for number_values in number_samples_to_use:

            x_test_subset = x_test[:number_values]
            cover_test_subset = cover_test[:number_values]

            results[experiment_index][number_values] = {}

            print("#"*30)
            print("Evaluating the metrics with ", number_values, " values.")

            

            print("")
            print("BetterLGBM -> Not Nan")
            start = time.time()
            ERT_Better_LGBM = ERT(BetterLGBMClassifier)
            metrics = ERT_Better_LGBM.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=2)
            end = time.time()
            metrics["time"] = end - start
            print(metrics)
            results[experiment_index][number_values]["Better_LGBM"] = metrics

            
            print("")
            print("XRFM_D_Classifier")
            start = time.time()
            ERT_XRFM = ERT(XRFM_D_Classifier, device="cpu", verbosity=False)
            metrics = ERT_XRFM.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=2)
            end = time.time()
            metrics["time"] = end - start
            print(metrics)
            results[experiment_index][number_values]["XRFM_D_Classifier"] = metrics

            print("")
            print("PartitionWise")
            start = time.time()
            ERT_Partition = ERT(PartitionWisePredictor, n_clusters=max(1, int(len(y_test)**(1/4))))
            metrics = ERT_Partition.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=2)
            end = time.time()
            metrics["time"] = end - start
            print(metrics)
            results[experiment_index][number_values]["PartitionWise"] = metrics


            print("")
            print("NN")
            start = time.time()
            ERT_NN = ERT(CondiNetwork, input_shape=x_test_subset.shape[1], hidden_dim=128, num_epochs=10, n_hidden_layers=2, verbose=-1, lr=1e-4)
            metrics = ERT_NN.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=2)
            end = time.time()
            metrics["time"] = end - start
            print(metrics)
            results[experiment_index][number_values]["NN"] = metrics



            print("")
            print('NadarayaWatson')
            start = time.time()
            ERT_NW = ERT(NadarayaWatson, kernel='gaussian', h=1.0)  
            metrics = ERT_NW.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=2)
            end = time.time()
            metrics["time"] = end - start
            print(metrics)
            results[experiment_index][number_values]["NadarayaWatson"] = metrics

            print("")
            print('SVC')
            start = time.time()
            ERT_NW = ERT(SVC, kernel='rbf', gamma=1.0, probability=True)
            metrics = ERT_NW.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=2)
            end = time.time()
            metrics["time"] = end - start
            print(metrics)
            results[experiment_index][number_values]["SVC"] = metrics

            print("")
            print('LGBM_TD')
            start = time.time()
            ERT_LGBM_TD = ERT(LGBM_TD_Classifier, n_cv=5, val_metric_name='logloss', calibration_method='ts-mix', verbosity=-1)
            metrics = ERT_LGBM_TD.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=2)
            end = time.time()
            metrics["time"] = end - start
            print(metrics)
            results[experiment_index][number_values]["LGBM_TD"] = metrics

            print("")
            print("Random forest")
            start = time.time()
            ERT_RF = ERT(RandomForestClassifier, n_estimators=300, max_depth=None, random_state=42)
            metrics = ERT_RF.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=2)
            end = time.time()
            metrics["time"] = end - start
            print(metrics)
            results[experiment_index][number_values]["RF"] = metrics

            print("")
            print("Cat Boost")
            start = time.time()
            ERT_Cat = ERT(CatBoostClassifier, iterations=100, depth=6, verbose=0)
            metrics = ERT_Cat.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=2)
            end = time.time()
            metrics["time"] = end - start
            print(metrics)
            results[experiment_index][number_values]["CatBoost"] = metrics

            print("")
            print("Better CB")
            start = time.time()
            ERT_BetterCB = ERT(BetterCatBoostClassifier, iterations=1000, early_stopping_rounds=200, thread_count=2, random_state=42)
            metrics = ERT_BetterCB.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=2)
            end = time.time()
            metrics["time"] = end - start
            print(metrics)
            results[experiment_index][number_values]["BetterCatBoost"] = metrics

            # Extra Trees
            print("")
            print("Extra Trees")
            start = time.time()
            ERT_XT = ERT(ExtraTreesClassifier, n_estimators=300, max_depth=None, random_state=0)
            metrics = ERT_XT.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=2)
            end = time.time()
            metrics["time"] = end - start
            print(metrics)
            results[experiment_index][number_values]["XT"] = metrics

            # LGBM 
            print("")
            print("LGBM")
            start = time.time()
            ERT_LGBM = ERT(LGBMClassifier, n_estimators=300, num_leaves=64)
            metrics = ERT_LGBM.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=2)
            end = time.time()
            metrics["time"] = end - start
            print(metrics)
            results[experiment_index][number_values]["LGBM"] = metrics

            # KNN
            print("")
            print("KNN")
            start = time.time()
            ERT_KNN = ERT(KNeighborsClassifier, n_neighbors=15)
            metrics = ERT_KNN.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=2)
            end = time.time()
            metrics["time"] = end - start
            print(metrics)
            results[experiment_index][number_values]["KNN"] = metrics

            # Linear
            print("")
            print("Linear Logistic")
            start = time.time()
            ERT_Linear = ERT(LogisticRegression, C=1.0)
            metrics = ERT_Linear.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=2)
            end = time.time()
            metrics["time"] = end - start
            print(metrics)
            results[experiment_index][number_values]["LinearLogistic"] = metrics

            print("")
            print("Linear Brier")
            start = time.time()
            ERT_Linear_bs = ERT(SGDRegressor, loss='squared_error', max_iter=1000, tol=1e-3, random_state=42)
            metrics = ERT_Linear_bs.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=2)
            end = time.time()
            metrics["time"] = end - start
            print(metrics)
            results[experiment_index][number_values]["LinearBrier"] = metrics

            print("")
            print("TabPFN")
            start = time.time()
            # from tabpfn import TabPFNClassifier
            print(device)
            ERT_TabPFN = ERT(TabPFNClassifier, device=device, ignore_pretraining_limits=True)
            metrics = ERT_TabPFN.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=2)
            end = time.time()
            metrics["time"] = end - start
            print(metrics)
            results[experiment_index][number_values]["TabPFN"] = metrics

            print("")
            print("Autogluon")
            start = time.time()
            ERT_AG = ERT(AutoGluonWrapper, label="target", verbose=False, time_limit=30, presets='best_quality')
            metrics = ERT_AG.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=2)
            end = time.time()
            metrics["time"] = end - start
            print(metrics)
            results[experiment_index][number_values]["Autogluon"] = metrics

            # save_results()

    print("All experiments completed.")
