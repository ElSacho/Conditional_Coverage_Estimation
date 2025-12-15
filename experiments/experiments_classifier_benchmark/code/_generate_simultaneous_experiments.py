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

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

warnings.filterwarnings("ignore", category=FutureWarning)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Script avec argument config_name")
    parser.add_argument("config_name", type=str, help="Nom de la configuration")
    parser.add_argument("experiment_index", type=int, help="Index of the experiment (seed)")

    args = parser.parse_args()
    config_name = args.config_name
    experiment_index = args.experiment_index  # Use this as seed

    seed_everything(experiment_index)
        
    # Load data
    df = pd.read_csv(f"../../data/{config_name}.csv")

    # Separate features and target
    X = df.drop(columns=["target"])
    y = df["target"]

    cat_cols = X.select_dtypes(include="object").columns
    encoder = OrdinalEncoder(dtype=float)
    X[cat_cols] = encoder.fit_transform(X[cat_cols])

    x_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.6, random_state=experiment_index
    )

    x_calibration, x_test, y_calibration, y_test = train_test_split(
        X_temp, y_temp, test_size=5/6, random_state=experiment_index
    )

    # Shapes
    print(x_train.shape, x_calibration.shape, x_test.shape)
    print(y_train.shape, y_calibration.shape, y_test.shape)
    print(len(y_train)+len(y_calibration)+len(y_test))

    alpha = 0.1

    if torch.backends.mps.is_available():  
        device = torch.device("mps")
    elif torch.cuda.is_available():        
        device = torch.device("cuda")
    else:                                  
        device = torch.device("cpu")

    alpha = 0.1

    n_train = x_train.shape[0]
    n_test = x_test.shape[0]
    n_calibration = x_calibration.shape[0]


    # device = "cpu"

    results = {}

    def save_results():

        save_path = f"../results_comparison/files/{config_name}_{experiment_index}_all_ERT_results.pkl"

        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        with open(save_path, "wb") as f:
            pickle.dump(results, f)
        print('Results saved')

    print(f"Running experiment {experiment_index} with seed {experiment_index}")

    mse_model = RealMLP_TD_S_Regressor(n_cv=5, val_metric_name='brier', verbosity=False)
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

        # scratch_path = os.environ.get("SCRATCH")
        # if scratch_path is None:
        #     raise RuntimeError("La variable d'environnement $SCRATCH n'est pas définie.")

        # # Créer un dossier unique pour cette expérience
        # exp_id = "exp_00"+str(experiment_index)  # ou un identifiant dynamique
        # save_path = os.path.join(scratch_path, f"AutogluonModels/{exp_id}")
        # os.makedirs(save_path, exist_ok=True)

        for number_values in number_samples_to_use:

            # x_test_subset = x_test[:number_values]
            # cover_test_subset = cover_test[:number_values]

            idx = np.random.choice(len(x_test), size=number_values, replace=False)
            

            print(type(x_test))
            print(type(cover_test))
            try:
                x_test_subset = x_test[idx]
            except:
                x_test_subset = x_test.iloc[idx]

            try:
                cover_test_subset = cover_test[idx]
            except:
                cover_test_subset = cover_test.iloc[idx]

            results[experiment_index][number_values] = {}

            print("#"*30)
            print("Evaluating the metrics with ", number_values, " values.")

            print("")
            print("Better CB")
            start = time.time()
            ERT_BetterCB = ERT(BetterCatBoostClassifier, iterations=1000, early_stopping_rounds=200, thread_count=2, random_state=42)
            metrics = ERT_BetterCB.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=5)
            end = time.time()
            metrics["time"] = end - start
            print(metrics)
            results[experiment_index][number_values]["BetterCatBoost"] = metrics

            # print("")
            # print("CheapBetterLGBMClassifier")
            # start = time.time()
            # ERT_CheapBetterLGBMClassifier = ERT(CheapBetterLGBMClassifier)
            # metrics = ERT_CheapBetterLGBMClassifier.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=5)
            # end = time.time()
            # metrics["time"] = end - start
            # print(metrics)
            # results[experiment_index][number_values]["CheapBetterLGBMClassifier"] = metrics

            # # Extra Trees
            # print("")
            # print("Extra Trees")
            # start = time.time()
            # ERT_XT = ERT(ExtraTreesClassifier, n_estimators=300, max_depth=None, random_state=0, n_jobs=-1)
            # metrics = ERT_XT.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=5)
            # end = time.time()
            # metrics["time"] = end - start
            # print(metrics)
            # results[experiment_index][number_values]["XT"] = metrics

            # print("")
            # print("Random forest")
            # start = time.time()
            # ERT_RF = ERT(RandomForestClassifier, n_estimators=300, max_depth=None, random_state=42, n_jobs=-1)
            # metrics = ERT_RF.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=5)
            # end = time.time()
            # metrics["time"] = end - start
            # print(metrics)
            # results[experiment_index][number_values]["RF"] = metrics


            # print("TabICL")
            # ERT_TabICL = ERT(TabICLClassifier)
            # start = time.time()
            # metrics = ERT_TabICL.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=5)
            # end = time.time()
            # metrics["time"] = end - start
            # print(metrics)
            # results[experiment_index][number_values]["tabICL"] = metrics

            # print("")
            # print("PartitionWise")
            # start = time.time()
            # ERT_Partition = ERT(PartitionWisePredictor, n_clusters=max(1, int(len(y_test)**(1/4))))
            # metrics = ERT_Partition.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=5)
            # end = time.time()
            # metrics["time"] = end - start
            # print(metrics)
            # results[experiment_index][number_values]["PartitionWise"] = metrics



            # print("")
            # print("TabPFN")
            # start = time.time()
            # # from tabpfn import TabPFNClassifier
            # ERT_TabPFN = ERT(TabPFNClassifier, device=device,  ignore_pretraining_limits=True)
            # metrics = ERT_TabPFN.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=5)
            # end = time.time()
            # metrics["time"] = end - start
            # print(metrics)
            # results[experiment_index][number_values]["TabPFN"] = metrics

            # print("")
            # print("CheapBetterCatBoostClassifier")
            # start = time.time()
            # ERT_CheapBetterCatBoostClassifier = ERT(CheapBetterCatBoostClassifier)
            # metrics = ERT_CheapBetterCatBoostClassifier.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=5)
            # end = time.time()
            # metrics["time"] = end - start
            # print(metrics)
            # results[experiment_index][number_values]["CheapBetterCatBoostClassifier"] = metrics

        
            # print("")
            # print("Autogluon")
            # start = time.time()
            # ERT_AG = ERT(AutoGluonWrapper, label="target", verbose=False, path=save_path)
            # metrics = ERT_AG.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=5, time_limit=120, presets='best_quality')
            # end = time.time()
            # metrics["time"] = end - start
            # print(metrics)
            # results[experiment_index][number_values]["Autogluon"] = metrics

            # print("TabICL")
            # ERT_TabICL = ERT(TabICLClassifier)
            # start = time.time()
            # metrics = ERT_TabICL.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=5)
            # end = time.time()
            # metrics["time"] = end - start
            # print(metrics)
            # results[experiment_index][number_values]["tabICL"] = metrics

            # print("")
            # print("BetterLGBM -> Not Nan")
            # start = time.time()
            # ERT_Better_LGBM = ERT(BetterLGBMClassifier)
            # metrics = ERT_Better_LGBM.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=5)
            # end = time.time()
            # metrics["time"] = end - start
            # print(metrics)
            # results[experiment_index][number_values]["Better_LGBM"] = metrics

            
            # print("")
            # print("XRFM_D_Classifier")
            # start = time.time()
            # ERT_XRFM = ERT(XRFM_D_Classifier, device="cpu", verbosity=False)
            # metrics = ERT_XRFM.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=5)
            # end = time.time()
            # metrics["time"] = end - start
            # print(metrics)
            # results[experiment_index][number_values]["XRFM_D_Classifier"] = metrics

            # print("")
            # print("PartitionWise")
            # start = time.time()
            # ERT_Partition = ERT(PartitionWisePredictor, n_clusters=max(1, int(len(y_test)**(1/4))))
            # metrics = ERT_Partition.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=5)
            # end = time.time()
            # metrics["time"] = end - start
            # print(metrics)
            # results[experiment_index][number_values]["PartitionWise"] = metrics


            # print("")
            # print("NN")
            # start = time.time()
            # ERT_NN = ERT(CondiNetwork, input_shape=x_test_subset.shape[1], hidden_dim=128, num_epochs=250, n_hidden_layers=2, verbose=-1, lr=1e-4)
            # metrics = ERT_NN.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=5)
            # end = time.time()
            # metrics["time"] = end - start
            # print(metrics)
            # results[experiment_index][number_values]["NN"] = metrics



            # print("")
            # print('NadarayaWatson')
            # start = time.time()
            # ERT_NW = ERT(NadarayaWatson, kernel='gaussian', h=1.0)  
            # metrics = ERT_NW.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=5)
            # end = time.time()
            # metrics["time"] = end - start
            # print(metrics)
            # results[experiment_index][number_values]["NadarayaWatson"] = metrics

            # print("")
            # print('SVC')
            # start = time.time()
            # ERT_NW = ERT(SVC, kernel='rbf', gamma=1.0, probability=True)
            # metrics = ERT_NW.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=5)
            # end = time.time()
            # metrics["time"] = end - start
            # print(metrics)
            # results[experiment_index][number_values]["SVC"] = metrics

            # print("")
            # print('LGBM_TD')
            # start = time.time()
            # ERT_LGBM_TD = ERT(LGBM_TD_Classifier, n_cv=5, val_metric_name='logloss', calibration_method='ts-mix', verbosity=-1)
            # metrics = ERT_LGBM_TD.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=5)
            # end = time.time()
            # metrics["time"] = end - start
            # print(metrics)
            # results[experiment_index][number_values]["LGBM_TD"] = metrics

            
            # print("")
            # print("Cat Boost")
            # start = time.time()
            # ERT_Cat = ERT(CatBoostClassifier, iterations=1000, depth=6, verbose=0)
            # metrics = ERT_Cat.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=5)
            # end = time.time()
            # metrics["time"] = end - start
            # print(metrics)
            # results[experiment_index][number_values]["CatBoost"] = metrics

            

            

            # # LGBM 
            # print("")
            # print("LGBM")
            # start = time.time()
            # ERT_LGBM = ERT(LGBMClassifier, n_estimators=300, num_leaves=64)
            # metrics = ERT_LGBM.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=5)
            # end = time.time()
            # metrics["time"] = end - start
            # print(metrics)
            # results[experiment_index][number_values]["LGBM"] = metrics

            # # KNN
            # print("")
            # print("KNN")
            # start = time.time()
            # ERT_KNN = ERT(KNeighborsClassifier, n_neighbors=100)
            # metrics = ERT_KNN.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=5)
            # end = time.time()
            # metrics["time"] = end - start
            # print(metrics)
            # results[experiment_index][number_values]["KNN"] = metrics

            # # Linear
            # print("")
            # print("Linear Logistic")
            # start = time.time()
            # ERT_Linear = ERT(LogisticRegression, C=1.0)
            # metrics = ERT_Linear.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=5)
            # end = time.time()
            # metrics["time"] = end - start
            # print(metrics)
            # results[experiment_index][number_values]["LinearLogistic"] = metrics

            # print("")
            # print("Linear Brier")
            # start = time.time()
            # ERT_Linear_bs = ERT(SGDRegressor, loss='squared_error', max_iter=1000, tol=1e-3, random_state=42)
            # metrics = ERT_Linear_bs.evaluate_all(x_test_subset, cover_test_subset, alpha, n_splits=5)
            # end = time.time()
            # metrics["time"] = end - start
            # print(metrics)
            # results[experiment_index][number_values]["LinearBrier"] = metrics

            

    save_results()

    print("All experiments completed.")
