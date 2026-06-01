import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from generate_data import * 
from networks import *
from conformalizer import *

# from ERT import *
# from conditional_coverage_metrics import *
from covmetrics import ERT
from covmetrics.losses import L1_miscoverage_over, L1_miscoverage_under, L1_miscoverage

from utils import *

from hyper_rectangle import *
import torch



if __name__ == '__main__':
    df = None
    parser = argparse.ArgumentParser(description="Script avec argument config_name")
    parser.add_argument("experiment_index", type=int, help="Index of the experiment (seed)")


    args = parser.parse_args()
    experiment_index = args.experiment_index  # Use this as seed

    seed_everything(experiment_index)

    def f_star(x):
        # return torch.ones(len(x)) 
        return torch.zeros_like(3*torch.sin(2 * x))        # moyenne

    def radius(x):
        return 0.5 + torch.abs(2 * x) + x**2                     # écart-type

    def generate(n_samples):
        # x ~ U(-1,1)
        x = (torch.rand(n_samples,  1)-0.5)*2

        # moyenne et sigma
        mu = f_star(x)
        sigma = radius(x)

        # bruit gaussien ~ N(0,1)
        noise = sigma * torch.randn_like(mu)

        # y = f(x) + bruit
        y = mu + noise
        return x, y

    n_train = 30_000
    n_stop = 3_000
    n_test = 300_000
    n_calibration = 3_000

    x_train, y_train = generate(n_train)
    x_stop, y_stop = generate(n_stop)
    x_calibration, y_calibration = generate(n_calibration)
    x_test, y_test = generate(n_test)


    n_fake_features = 7
    x_train = np.hstack([x_train, np.random.uniform(low=-1, high=1, size=(n_train, n_fake_features))])
    x_stop = np.hstack([x_stop, np.random.uniform(low=-1, high=1, size=(n_stop, n_fake_features))])
    x_calibration = np.hstack([x_calibration, np.random.uniform(low=-1, high=1, size=(n_calibration, n_fake_features))])
    x_test = np.hstack([x_test, np.random.uniform(low=-1, high=1, size=(n_test, n_fake_features))])


    import json


    alpha = 0.1

    input_size = x_train.shape[1]
    output_size = y_train.shape[1]

    x_train_tensor = torch.tensor(x_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
    x_stop_tensor = torch.tensor(x_stop, dtype=torch.float32)
    y_stop_tensor = torch.tensor(y_stop, dtype=torch.float32)
    x_calibration_tensor = torch.tensor(x_calibration, dtype=torch.float32)
    y_calibration_tensor = torch.tensor(y_calibration, dtype=torch.float32)
    x_test_tensor = torch.tensor(x_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.float32)

    trainloader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train_tensor, y_train_tensor), batch_size= 32, shuffle=True)
    stoploader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_stop_tensor, y_stop_tensor), batch_size= 32, shuffle=True)
    calibrationloader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_calibration_tensor, y_calibration_tensor), batch_size= 32, shuffle=True)
    testloader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test_tensor, y_test_tensor), batch_size= 32, shuffle=True)

    import numpy as np
    from scipy.stats import norm

    class OracleQuantile:
        def __init__(self, f_star, radius, alpha):
            self.f_star = f_star      # function returning the mean at x
            self.radius = radius      # function returning stddev at x
            self.alpha = alpha

        def __call__(self, x):
            x_ = x[:, 0]
            mu = self.f_star(x_)
            sigma = self.radius(x_)
            return (mu + sigma * norm.ppf(self.alpha)).unsqueeze(1)
        

    hyper_rectangle = HyperRectanglePredictor(input_dim = x_train.shape[1], output_dim= y_train.shape[1], hidden_dim=10, alpha=alpha)
    model_high = OracleQuantile(f_star, radius, 1-(alpha/2))
    model_low = OracleQuantile(f_star, radius, alpha/2)

    hyper_rectangle.tab_model_alpha_high = [model_high]
    hyper_rectangle.tab_model_alpha_low = [model_low]


    hyper_rectangle_scorer = hyperRecScorer(hyper_rectangle)
    hr_conformalizer = Conformalizer(get_scores=hyper_rectangle_scorer)
    hr_conformalizer.conformalize(x_calibration_tensor, y_calibration_tensor, alpha=alpha)
    hr_conformalizer. nu_conformal= 0


    class OracleMean:
        def __init__(self, f_star):
            self.f_star = f_star     # function returning the mean at x
            
        def __call__(self, x):
            x_ = x[:, 0]
            mu = self.f_star(x_)
            return mu.unsqueeze(1)

    mse_model = OracleMean(f_star)


    scorer = lp_y_f_x(mse_model, p=2)
    mse_conformalizer = Conformalizer(get_scores=scorer)
    mse_conformalizer.conformalize(x_calibration_tensor, y_calibration_tensor, alpha=alpha)


    def get_metrics(x_test_tensor, y_test_tensor, conformalizer, alpha):
        metrics = {}

        cover_test_tensor = generate_z(x_test_tensor, y_test_tensor, conformalizer)
 
        print(" ")

        ert_mean = ERT()
        ert_results_mean = ert_mean.evaluate_multiple_losses(x_subset_test, cover_test_tensor, alpha, all_losses=[L1_miscoverage_over, L1_miscoverage_under, L1_miscoverage])

        metrics["ERT_L1_miscoverage_over"] = ert_results_mean["ERT_L1_miscoverage_over"]
        metrics["ERT_L1_miscoverage_under"] = ert_results_mean["ERT_L1_miscoverage_under"]
        metrics["ERT_L1_miscoverage"] = ert_results_mean["ERT_L1_miscoverage"]

        return metrics

    import matplotlib.pyplot as plt

    grouping_function = KMeansGrouping()

    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)


    val_min = 500
    val_max = 100_000
    number_vals = 15

    x_values = np.logspace(np.log10(val_min), np.log10(val_max), number_vals)
    x_values = np.round(x_values).astype(int)  # Optional: round to nearest integer



    results_mse = {}
    rows = []
    N = len(x_test)
    for idx, k in enumerate(x_values):
        print("Calculating for k =",k," samples.")
        indices = torch.randperm(N)[:k]  # indices aléatoires sans répétition
        x_subset_test = x_test_tensor[indices]  
        y_subset_test = y_test_tensor[indices]  
        results_mse[idx] = get_metrics(x_subset_test, y_subset_test, grouping_function, mse_conformalizer, alpha)
        results_mse[idx]["number_of_test_samples"] = k
        rows.append(
            {
                "experiment_idx": experiment_index,
                "method": "MSE",
                "n_samples": k,
                "ERT_L1_miscoverage_over": results_mse[idx]["ERT_L1_miscoverage_over"],
                "ERT_L1_miscoverage_under": results_mse[idx]["ERT_L1_miscoverage_under"],
                "ERT_L1_miscoverage": results_mse[idx]["ERT_L1_miscoverage"],
            }
        )
        print("\n\n")


    results_hr = {}
    N = len(x_test)

    val_min = 500
    val_max = 100_000
    number_vals = 15

    alpha_tweaked = 0.2

    x_values = np.logspace(np.log10(val_min), np.log10(val_max), number_vals)
    x_values = np.round(x_values).astype(int)  # Optional: round to nearest integer    print("Calculating for k =",k," samples.")
    N = len(x_test)
    for idx, k in enumerate(x_values):
        print("Calculating for k =",k," samples.")
        indices = torch.randperm(N)[:k]  # indices aléatoires sans répétition
        x_subset_test = x_test_tensor[indices]  
        y_subset_test = y_test_tensor[indices]  
        
        results_hr[idx] = get_metrics(x_subset_test, y_subset_test, grouping_function, hr_conformalizer, alpha_tweaked)
        results_hr[idx]["number_of_test_samples"] = k
        rows.append(
            {
                "experiment_idx": experiment_index,
                "method": "HR",
                "n_samples": k,
                "ERT_L1_miscoverage_over": results_hr[idx]["ERT_L1_miscoverage_over"],
                "ERT_L1_miscoverage_under": results_hr[idx]["ERT_L1_miscoverage_under"],
                "ERT_L1_miscoverage": results_hr[idx]["ERT_L1_miscoverage"],
            }
        )
        print("\n\n")

    path = "results_number_samples_over_under.csv"

    # charger ou créer
    if os.path.exists(path):
        df = pd.read_csv(path)
    else:
        df = pd.DataFrame(columns=rows[0].keys())

    # ajouter toutes les lignes d'un coup
    df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)

    # sauvegarder
    df.to_csv(path, index=False)

    