import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from generate_data import * 
from networks import *
from conformalizer import *

from ERT import *
from conditional_coverage_metrics import *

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


    def get_metrics(x_test_tensor, y_test_tensor, grouping_function, conformalizer, alpha, device="cpu"):
        output_dim = y_test_tensor.shape[1]

        max_number_of_groups = max(1, int(len(y_test_tensor)**(1/4)))

        metrics = {}

        cover_test_tensor = generate_z(x_test_tensor, y_test_tensor, conformalizer)

        sizes_test = conformalizer.get_volumes(x_test_tensor)**(1/output_dim)
        if isinstance(sizes_test, torch.Tensor):
            sizes_test = torch.nan_to_num(sizes_test, nan=0.0, posinf=0.0, neginf=0.0)
        elif isinstance(sizes_test, np.ndarray):
            sizes_test = np.nan_to_num(sizes_test, nan=0.0, posinf=0.0, neginf=0.0)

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
        print("WCoverage Gap estimate:", WCovGap_value)
        metrics["WCovGap"] = CovGap_value

        WSC_estimator = WSC(delta=0.1)
        WSC_value = WSC_estimator.evaluate(x_test_tensor, cover_test_tensor, M=100)
        
        print("WSC estimate:", WSC_value)   
        metrics["WSC"] = WSC_value

        print(" ")

        ERT = ERT_LGBM()

        # n_half = int(len(x_test_tensor)/2)
        # print(n_half)
        # ERT.fit(x_test_tensor[:n_half],
        #             cover_test_tensor[:n_half],
        #             verbose=0)

        # ERT_value = ERT.evaluate(x_test_tensor[n_half:], cover_test_tensor[n_half:], alpha=alpha, device=device)
        ERT_value, L1_miss_value = ERT.evaluate_with_L1_miss(x_test_tensor, cover_test_tensor, alpha, n_splits=5)
        print("ERT estimate:", ERT_value)
        metrics["ERT"] = ERT_value
        metrics["L1_miss"] = L1_miss_value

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
                "L1_miss": results_mse[idx]["L1_miss"],
                "ERT": results_mse[idx]["ERT"],
                "CovGap": results_mse[idx]["CovGap"],
                "WCovGap": results_mse[idx]["WCovGap"],
                "WSC": results_mse[idx]["WSC"]
            }
        )
        print("\n\n")


    results_hr = {}
    N = len(x_test)

    val_min = 500
    val_max = 100_000
    number_vals = 15

    x_values = np.logspace(np.log10(val_min), np.log10(val_max), number_vals)
    x_values = np.round(x_values).astype(int)  # Optional: round to nearest integer    print("Calculating for k =",k," samples.")
    N = len(x_test)
    for idx, k in enumerate(x_values):
        print("Calculating for k =",k," samples.")
        indices = torch.randperm(N)[:k]  # indices aléatoires sans répétition
        x_subset_test = x_test_tensor[indices]  
        y_subset_test = y_test_tensor[indices]  
        results_hr[idx] = get_metrics(x_subset_test, y_subset_test, grouping_function, hr_conformalizer, alpha)
        results_hr[idx]["number_of_test_samples"] = k
        rows.append(
            {
                "experiment_idx": experiment_index,
                "method": "HR",
                "n_samples": k,
                "L1_miss": results_hr[idx]["L1_miss"],
                "ERT": results_hr[idx]["ERT"],
                "CovGap": results_hr[idx]["CovGap"],
                "WCovGap": results_hr[idx]["WCovGap"],
                "WSC": results_hr[idx]["WSC"]
            }
        )
        print("\n\n")

    path = "results_number_samples.csv"

    # charger ou créer
    if os.path.exists(path):
        df = pd.read_csv(path)
    else:
        df = pd.DataFrame(columns=rows[0].keys())

    # ajouter toutes les lignes d'un coup
    df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)

    # sauvegarder
    df.to_csv(path, index=False)

    # f_x = mse_model(x_test_tensor)
    # f_x_np = f_x.detach().numpy()

    # x_interval_idx = np.argsort(x_test[:, 0])
    # x_interval = x_test[x_interval_idx, 0]

    # inf_interval = (f_x_np - mse_conformalizer.nu_conformal).flatten()
    # sup_interval = (f_x_np + mse_conformalizer.nu_conformal).flatten()

    # def get_individual_coverage(x, inf, sup):
    #     mu = torch.zeros_like(x)  # f_star(x)
    #     sigma = 0.5 + torch.abs(2 * x) + x**2

    #     lower = (inf - mu) / sigma
    #     upper = (sup - mu) / sigma

    #     coverage = 0.5 * (1 + torch.erf(upper / torch.sqrt(torch.tensor(2.0)))) - \
    #             0.5 * (1 + torch.erf(lower / torch.sqrt(torch.tensor(2.0))))

    #     coverage = torch.clamp(coverage, min=0.0, max=1.0)  # just to be safe
    #     return coverage

    # def get_coverage(x, inf, sup):
    #     value = np.zeros(len(x))
    #     for i in range(len(x)):
    #         value[i] = get_individual_coverage(x[i], inf[i], sup[i])
    #     return value

    # oracle_coverage_mse = get_coverage( torch.tensor(x_interval, dtype=torch.float32), torch.tensor(inf_interval, dtype=torch.float32), torch.tensor(sup_interval, dtype=torch.float32))


    # cover_test_tensor_mse = generate_z(x_test_tensor, y_test_tensor, mse_conformalizer)
    # WSC_estimator = WSC(delta=0.1)
    # WSC_value = WSC_estimator.evaluate(x_test_tensor[:, [0]], cover_test_tensor_mse, M=1)

    # ERT_value = np.mean( (1-alpha-oracle_coverage_mse)**2 )

    # L1_miss_value = np.mean( np.abs(1-alpha-oracle_coverage_mse) )

    # final_values_mse = {"WSC_value": WSC_value, 
    #                 "ERT_value": ERT_value, 
    #                 "L1_miss_value": L1_miss_value
    #                 }
    
    # WSC_value = 1-alpha

    # ERT_value = 0.0

    # L1_miss_value = 0.0

    # final_values_hr = {"WSC_value": WSC_value, 
    #                 "ERT_value": ERT_value, 
    #                 "L1_miss_value": L1_miss_value
    #                 }