# !pip install pytabkit[models]
from pytabkit import LGBM_TD_Classifier
from sklearn.model_selection import KFold

from conditional_coverage_metrics import *
import torch
import torch.nn as nn
import torch.optim as optim
import copy

import warnings

# def generate_z(x, y, scorer, cp_value):
#     scores = scorer(x, y)
#     z = torch.zeros_like(scores)
#     z[scores < cp_value] = 1  # Assign 1 where score is less than cp_value
#     z[scores >= cp_value] = 0  # Assign 0 where score is greater than or equal to cp_value
#     return z

# def generate_z_from_trainer(x, y, scorer, trainer, verbose=False):
#     raw_scores = scorer(x, y)
#     density_scores = trainer.get_scores(x, raw_scores, verbose=verbose)
#     z = torch.zeros_like(density_scores)
#     z[density_scores < trainer.nu_conformal.item()] = 1
#     z[density_scores >= trainer.nu_conformal.item()] = 0
#     return z

# def generate_z_from_CDF_scorer(x, y, scorer, CDF_conformalizer, verbose=False):
#     raw_scores = scorer(x, y)
#     density_scores = CDF_conformalizer.get_scores(x, raw_scores, verbose=verbose)
#     z = torch.zeros_like(density_scores)
#     z[density_scores < CDF_conformalizer.nu_conformal.item()] = 1
#     z[density_scores >= CDF_conformalizer.nu_conformal.item()] = 0
#     return z

def generate_z(x, y, conformalizer):
    z = conformalizer.get_cover(x, y)
    return z

def check_n_splits(n_splits):
    """
    Checks if n_splits is a valid integer greater than 0.
    
    Raises:
        TypeError: If n_splits is not an integer.
        ValueError: If n_splits is less than 1.
    """
    if not isinstance(n_splits, int):
        raise TypeError(f"n_splits must be an integer, got {type(n_splits).__name__}")
    if n_splits < 1:
        raise ValueError("n_splits must be at least 1 for cross-validation.")
    return True

    

class CondiNetwork(nn.Module):
    def __init__(self, input_shape, hidden_dim=256, n_hidden_layers=2):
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

    def forward(self, x):
        probs = self.model(x)  # shape: (batch_size, 2)
        return probs[:, 0] 
    
    def predict_proba(self, x):
        probs = self.model(x)  # shape: (batch_size, 2)
        return probs[:, 0] 

    def fit(self, trainloader, stoploader, num_epochs, patience=None, lr=1e-3, verbose=1, device='cpu'):
        self.to(device)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.parameters(), lr=lr)

        best_loss = float('inf')
        best_weights = None
        patience_counter = 0
        if patience is None:
            patience = num_epochs + 1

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


    def ERT(self, x, z, alpha, device='cpu'):
        """ Evaluate the model on a given dataset with the ERT metric.
        Args:
            x (torch.Tensor): Input data.
            z (torch.Tensor): Target data.
            alpha (float): Confidence level for the evaluation.
            device (str): Device to run the evaluation on ('cpu' or 'cuda').
        Returns:
            metric (torch.Tensor): ERT -> Difference between the loss of the model's predictions and the loss of the Bayesian model's predictions under conditional coverage assumption.
        """ 
        self.to(device)
        self.eval()
        with torch.no_grad():
            x, z = x.to(device), z.to(device)
            output = self(x)
            criterion = nn.MSELoss()
            loss_our = criterion(output, z)
            loss_bayes = criterion(torch.ones_like(output)*(1-alpha), z)
            return loss_bayes - loss_our
        
class ERT_old:
    def __init__(self):
        pass

    def fit(self, x_train_tensor, cover_train_tensor, x_stop_tensor=None, cover_stop_tensor=None, num_epochs=100, batch_size=64, patience=None, lr=1e-3, hidden_dim=64, n_hidden_layers=2, verbose=1, device='cpu'):
        z_trainloader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train_tensor, cover_train_tensor), batch_size= batch_size, shuffle=True)
        z_stoploader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_stop_tensor, cover_stop_tensor), batch_size= batch_size, shuffle=True)
        
        input_shape = z_trainloader.dataset[0][0].shape[0]
        self.model = CondiNetwork(input_shape, hidden_dim=hidden_dim, n_hidden_layers=n_hidden_layers)
        self.model.fit(z_trainloader, z_stoploader, num_epochs, patience, lr, verbose, device=device)

    def get_conditional_prediction(self, x, device='cpu'):
        self.model.to(device)
        self.model.eval()
        with torch.no_grad():
            x = x.to(device)
            output = self.model(x)
            return output

    def evaluate(self, x, z, alpha, device='cpu'):
        return self.model.ERT(x, z, alpha, device=device).item()
        

class ERT_LGBM:
    def __init__(self, n_cv=5, val_metric='brier', calibration_method='ts-mix'):
        self.model = LGBM_TD_Classifier(n_cv=n_cv, val_metric_name=val_metric, calibration_method=calibration_method, verbosity=-1)
        self.n_cv = n_cv
        self.val_metric = val_metric
        self.calibration_method = calibration_method
        self.fitted = False

    def fit(self, x_train_tensor, cover_train_tensor, x_stop_tensor=None, cover_stop_tensor=None, verbose=1):
        if verbose==0:
            verbose = -1   

        if isinstance(x_train_tensor, torch.Tensor):
            if cover_stop_tensor is not None:
                self.model.fit(x_train_tensor.cpu().numpy(), cover_train_tensor.cpu().numpy(), X_val=x_stop_tensor.cpu().numpy(), y_val=cover_stop_tensor.cpu().numpy())
            else:
                self.model.fit(x_train_tensor.cpu().numpy(), cover_train_tensor.cpu().numpy())
        else:
            self.model.fit(x_train_tensor, cover_train_tensor, X_val=x_stop_tensor, y_val=cover_stop_tensor)
        self.fitted = True
    
    def get_conditional_prediction(self, x, device='cpu'):
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        output = self.model.predict_proba(x)[:, 1]
        return output
    
    def get_binary_prediction(self, x, device='cpu'):
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        output = self.model.predict(x)
        return output
    
    def evaluate_with_preds(self, pred, cover, alpha):
        if isinstance(cover, torch.Tensor):    
            loss_pred = torch.tensor((pred - cover.cpu().numpy())**2).mean()
            loss_bayes = torch.tensor(((1-alpha) - cover.cpu().numpy())**2).mean()    
            return (loss_bayes - loss_pred).item()
        else:
            loss_pred = ((pred - cover)**2).mean()
            loss_bayes = (((1-alpha) - cover)**2).mean()    
            return (loss_bayes - loss_pred)
        
    def init_model(self):
        self.model = LGBM_TD_Classifier(n_cv=self.n_cv, val_metric_name=self.val_metric, calibration_method=self.calibration_method, verbosity=-1)

    def evaluate_all(self, x, cover, alpha, n_splits = None, device='cpu', random_state=42, n_groups=5):
        if n_splits is not None:
            check_n_splits(n_splits)
            kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            ERT_values = []
            L1_miss_values = []
            ERT_FSC_values = []
            ERT_CovGap_values = []
            ERT_WCovGap_values = []
            ERT_DBP_1_values = []
            ERT_DBP_2_values = []

            x_np = x.cpu().numpy() if isinstance(x, torch.Tensor) else x
            cover_np = cover.cpu().numpy() if isinstance(cover, torch.Tensor) else cover

            for train_index, test_index in kf.split(x_np):
                x_train, x_test = x_np[train_index], x_np[test_index]
                cover_train, cover_test = cover_np[train_index], cover_np[test_index]

                # Fit model
                self.init_model()
                self.model.fit(x_train, cover_train)

                # Predict
                pred_test = self.get_conditional_prediction(x_test, device=device)

                # Evaluate for this fold
                ERT_ = self.evaluate_with_preds(pred_test, cover_test, alpha)
                ERT_values.append(ERT_)

                L1_miss = self.L1_miscoverage(x_test, cover_test, alpha)
                L1_miss_values.append(L1_miss)

                ERT_FSC = self.evaluate_FSC(x_test, cover_test, n_groups=n_groups)
                ERT_FSC_values.append(ERT_FSC)

                ERT_WCovGap = self.evaluate_WCovGap(x_test, cover_test, alpha, n_groups=n_groups)
                ERT_WCovGap_values.append(ERT_WCovGap)

                ERT_CovGap = self.evaluate_CovGap(x_test, cover_test, alpha, n_groups=n_groups)
                ERT_CovGap_values.append(ERT_CovGap)

                ERT_DBP_1 = self.DBP_1(x_test, alpha)
                ERT_DBP_1_values.append(ERT_DBP_1)

                ERT_DBP_2 = self.DBP_2(x_test, alpha)
                ERT_DBP_2_values.append(ERT_DBP_2)

            results = {}
            results["ERT"] = np.mean(ERT_values)
            results["L1_miss"] = np.mean(L1_miss_values)
            results["ERT_FSC"] = np.mean(ERT_FSC_values)
            results["ERT_CovGap"] = np.mean(ERT_CovGap_values)
            results["ERT_WCovGap"] = np.mean(ERT_WCovGap_values)
            results["ERT_DBP_1"] = np.mean(ERT_DBP_1_values)
            results["ERT_DBP_2"] = np.mean(ERT_DBP_2_values)
            return results
            
        else:
            if not self.fitted:
                raise Exception("You need to first fit the model. You can evaluate with cross validation using cross_val == True")
        
        pred = self.get_conditional_prediction(x, device=device)
        
        ERT_ = self.evaluate_with_preds(pred, cover, alpha)
        L1_miss = self.L1_miscoverage(x, cover, alpha)
        ERT_CovGap = self.evaluate_CovGap(x_test, cover_test, alpha, n_groups=n_groups)
        ERT_FSC = self.evaluate_FSC(x, cover, n_groups=n_groups)
        ERT_WCovGap = self.evaluate_WCovGap(x, cover, n_groups=n_groups)
        ERT_DBP_1 = self.DBP_1(x, alpha)
        ERT_DBP_2 = self.DBP_2(x, alpha)

        results["ERT"] = ERT_
        results["L1_miss"] = L1_miss
        results["ERT_FSC"] = ERT_FSC
        results["ERT_WCovGap"] = ERT_WCovGap
        results["ERT_CovGap"] = ERT_CovGap
        results["ERT_DBP_1"] = ERT_DBP_1
        results["ERT_DBP_2"] = ERT_DBP_2

        return results
   
    def evaluate(self, x, cover, alpha, n_splits = None, device='cpu', random_state=42):
        if n_splits is not None:
            check_n_splits(n_splits)
            kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            scores = []

            x_np = x.cpu().numpy() if isinstance(x, torch.Tensor) else x
            cover_np = cover.cpu().numpy() if isinstance(cover, torch.Tensor) else cover

            for train_index, test_index in kf.split(x_np):
                x_train, x_test = x_np[train_index], x_np[test_index]
                cover_train, cover_test = cover_np[train_index], cover_np[test_index]

                # Fit model
                self.init_model()
                self.model.fit(x_train, cover_train)

                # Predict
                pred = self.get_conditional_prediction(x_test, device=device)

                # Evaluate for this fold
                score = self.evaluate_with_preds(pred, cover_test, alpha)
                scores.append(score)

            # Return average score across folds
            return np.mean(scores)
            
        else:
            if not self.fitted:
                raise Exception("You need to first fit the model. You can evaluate with cross validation using cross_val == True")
        pred = self.get_conditional_prediction(x, device=device)
        return self.evaluate_with_preds(pred, cover, alpha)
    
    def evaluate_with_L1_miss(self, x, cover, alpha, n_splits = None, device='cpu', random_state=42):
        if n_splits is not None:
            check_n_splits(n_splits)
            kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            scores = []
            tab_L1_miss = []

            x_np = x.cpu().numpy() if isinstance(x, torch.Tensor) else x
            cover_np = cover.cpu().numpy() if isinstance(cover, torch.Tensor) else cover

            for train_index, test_index in kf.split(x_np):
                x_train, x_test = x_np[train_index], x_np[test_index]
                cover_train, cover_test = cover_np[train_index], cover_np[test_index]

                # Fit model
                self.init_model()
                self.model.fit(x_train, cover_train)

                # Predict
                pred = self.get_conditional_prediction(x_test, device=device)

                # Evaluate for this fold
                score = self.evaluate_with_preds(pred, cover_test, alpha)
                scores.append(score)

                L1_miss = self.L1_miscoverage(x_test, cover_test, alpha)
                tab_L1_miss.append(L1_miss)

            # Return average score across folds
            return np.mean(scores), np.mean(tab_L1_miss)
            
        else:
            if not self.fitted:
                raise Exception("You need to first fit the model. You can evaluate with cross validation using cross_val == True")
        pred = self.get_conditional_prediction(x, device=device)
        return self.evaluate_with_preds(pred, cover, alpha), self.L1_miscoverage(x, cover, alpha)

    def evaluate_FSC(self, x, cover, n_groups=5):
        """ Evaluate the model on a given dataset with the FSC-ERT metric.
        Args:
            x (torch.Tensor or np.ndarray): Input data.
            cover (torch.Tensor or np.ndarray): Cover data.
            n_groups (int): Number of groups for the evaluation.
            device (str): Device to run the evaluation on ('cpu' or 'cuda').
        Returns:
            metric (torch.Tensor or np.ndarray): FSC
        """
        
        # Determine input type
        use_torch = isinstance(x, torch.Tensor) or isinstance(cover, torch.Tensor)

        # Ensure inputs are torch tensors if needed
        if use_torch:
            if not isinstance(x, torch.Tensor):
                x = torch.tensor(x, dtype=torch.float32)
            if not isinstance(cover, torch.Tensor):
                cover = torch.tensor(cover, dtype=torch.float32)

        FSC_estimator = FSC()

        # Get predictions
        pred = self.get_conditional_prediction(x)
        pred = torch.tensor(pred, dtype=torch.float32)

        # Compute thresholds
        thresholds = torch.quantile(pred, torch.linspace(0, 1, n_groups + 1))

        if use_torch:
            groups = torch.zeros_like(pred, dtype=torch.long)  # initialize with zeros or -1 if you prefer
        else:
            groups = np.zeros_like(pred, dtype=np.int32)

        for i in range(n_groups):
            if i == n_groups - 1:
                mask = (pred >= thresholds[i]) & (pred <= thresholds[i + 1])
            else:
                mask = (pred >= thresholds[i]) & (pred < thresholds[i + 1])
            groups[mask] = i  # assign group index
        
        # Convert cover to match groups type
        if not use_torch:
            cover = cover if isinstance(cover, np.ndarray) else cover.cpu().numpy()

        fsc_value = FSC_estimator.evaluate(cover, groups)
        
        return fsc_value
    
    def evaluate_WCovGap(self, x, cover, alpha, n_groups=5):
        """ Evaluate the model on a given dataset with the CovGap-ERT metric.
        Args:
            x (torch.Tensor or np.ndarray): Input data.
            cover (torch.Tensor or np.ndarray): Cover data.
            alpha (float): Confidence level asked for the conformal prediction framework.
            n_groups (int): Number of groups for the evaluation.
            device (str): Device to run the evaluation on ('cpu' or 'cuda').
        Returns:
            metric (torch.Tensor or np.ndarray): CoverageGap
        """
        
        # Determine input type
        use_torch = isinstance(x, torch.Tensor) or isinstance(cover, torch.Tensor)

        # Ensure inputs are torch tensors if needed
        if use_torch:
            if not isinstance(x, torch.Tensor):
                x = torch.tensor(x, dtype=torch.float32)
            if not isinstance(cover, torch.Tensor):
                cover = torch.tensor(cover, dtype=torch.float32)

        coverage_gap_estimator = WeightedCoverageGap(alpha)

        # Get predictions 
        pred = self.get_conditional_prediction(x)
        pred = torch.tensor(pred, dtype=torch.float32)
        
        # Compute thresholds
        thresholds = torch.quantile(pred, torch.linspace(0, 1, n_groups + 1))
        
        if use_torch:
            groups = torch.zeros_like(pred, dtype=torch.long)  # initialize with zeros or -1 if you prefer
        else:
            groups = np.zeros_like(pred, dtype=np.int32)

        for i in range(n_groups):
            if i == n_groups - 1:
                mask = (pred >= thresholds[i]) & (pred <= thresholds[i + 1])
            else:
                mask = (pred >= thresholds[i]) & (pred < thresholds[i + 1])
            groups[mask] = i  # assign group index
        
        # Convert cover to match groups type
        if not use_torch:
            cover = cover if isinstance(cover, np.ndarray) else cover.cpu().numpy()

        covgap_value = coverage_gap_estimator.evaluate(cover, groups)
        
        return covgap_value
    
    
    def evaluate_CovGap(self, x, cover, alpha, n_groups=5):
        """ Evaluate the model on a given dataset with the CovGap-ERT metric.
        Args:
            x (torch.Tensor or np.ndarray): Input data.
            cover (torch.Tensor or np.ndarray): Cover data.
            alpha (float): Confidence level asked for the conformal prediction framework.
            n_groups (int): Number of groups for the evaluation.
            device (str): Device to run the evaluation on ('cpu' or 'cuda').
        Returns:
            metric (torch.Tensor or np.ndarray): CoverageGap
        """
        
        # Determine input type
        use_torch = isinstance(x, torch.Tensor) or isinstance(cover, torch.Tensor)

        # Ensure inputs are torch tensors if needed
        if use_torch:
            if not isinstance(x, torch.Tensor):
                x = torch.tensor(x, dtype=torch.float32)
            if not isinstance(cover, torch.Tensor):
                cover = torch.tensor(cover, dtype=torch.float32)

        coverage_gap_estimator = CoverageGap(alpha)

        # Get predictions 
        pred = self.get_conditional_prediction(x)
        pred = torch.tensor(pred, dtype=torch.float32)
        
        # Compute thresholds
        thresholds = torch.quantile(pred, torch.linspace(0, 1, n_groups + 1))
        
        if use_torch:
            groups = torch.zeros_like(pred, dtype=torch.long)  # initialize with zeros or -1 if you prefer
        else:
            groups = np.zeros_like(pred, dtype=np.int32)

        for i in range(n_groups):
            if i == n_groups - 1:
                mask = (pred >= thresholds[i]) & (pred <= thresholds[i + 1])
            else:
                mask = (pred >= thresholds[i]) & (pred < thresholds[i + 1])
            groups[mask] = i  # assign group index
        
        # Convert cover to match groups type
        if not use_torch:
            cover = cover if isinstance(cover, np.ndarray) else cover.cpu().numpy()

        covgap_value = coverage_gap_estimator.evaluate(cover, groups)
        
        return covgap_value
    
    
    def bootstrap_interval(self, x, cover, alpha, beta, device='cpu', B=1000):
        """
        Compute a (1-beta) bootstrap confidence interval for
        loss_bayes - loss_pred.
        """
        # Get predictions
        pred = self.get_conditional_prediction(x, device=device)
        
        # Convert everything to numpy arrays
        if isinstance(cover, torch.Tensor):
            cover_np = cover.detach().cpu().numpy()
        else:
            cover_np = np.array(cover)
        pred_np = np.array(pred)
        
        # Compute per-sample contributions d_i
        d = ((1 - alpha) - cover_np) ** 2 - (pred_np - cover_np) ** 2
        
        n = len(d)
        boot_means = []
        
        for _ in range(B):
            # Resample with replacement
            idx = np.random.choice(n, size=n, replace=True)
            boot_sample = d[idx]
            boot_means.append(boot_sample.mean())
        
        boot_means = np.array(boot_means)
        
        # Compute confidence interval
        lower = np.quantile(boot_means, beta/2)
        upper = np.quantile(boot_means, 1 - beta/2)
        
        return lower, upper
    
    def DBP_d(self, x, distance, alpha):
        """Compute the mean distance for DBP metrics."""
        pred = self.get_conditional_prediction(x)

        # Determine type
        use_torch = isinstance(pred, torch.Tensor)

        if use_torch:
            # Ensure alpha is a tensor on the same device
            alpha_tensor = torch.tensor(1 - alpha, dtype=pred.dtype, device=pred.device)
            dist_values = distance(pred, alpha_tensor)
            return dist_values.mean()
        else:
            alpha_np = 1 - alpha
            pred_np = np.array(pred)
            dist_values = distance(pred_np, alpha_np)
            return dist_values.mean()

    def DBP_1(self, x, alpha):
        """DBP metric with L1 (absolute) distance."""
        def distance(a, b):
            if isinstance(a, torch.Tensor):
                return torch.abs(a - b)
            else:
                return np.abs(a - b)
        return self.DBP_d(x, distance, alpha)

    def DBP_2(self, x, alpha):
        """DBP metric with L2 (squared) distance."""
        def distance(a, b):
            if isinstance(a, torch.Tensor):
                return (a - b) ** 2
            else:
                return (a - b) ** 2
        return self.DBP_d(x, distance, alpha)
            
    def L1_miscoverage(self, x, cover, alpha, device="cpu"):
        pred_proba = self.get_conditional_prediction(x, device=device)

        # ---- Case 1: Torch tensors ----
        if isinstance(cover, torch.Tensor):
            cover = cover.to(device)
            if not isinstance(pred_proba, torch.Tensor):
                pred_proba = torch.tensor(pred_proba, dtype=cover.dtype, device=device)

            idx_where_positive = pred_proba < 1 - alpha
            idx_where_negative = pred_proba > 1 - alpha

            sum_positive = (1 - alpha - cover[idx_where_positive])
            sum_negative = -(1 - alpha - cover[idx_where_negative])

            L1_miscoverage = (sum_positive.sum() + sum_negative.sum()) / len(x)
            return L1_miscoverage.item()

        # ---- Case 2: NumPy arrays ----
        elif isinstance(cover, np.ndarray):
            if isinstance(pred_proba, torch.Tensor):
                pred_proba = pred_proba.detach().cpu().numpy()

            idx_where_positive = pred_proba < 1 - alpha
            idx_where_negative = pred_proba > 1 - alpha

            sum_positive = (1 - alpha - cover[idx_where_positive])
            sum_negative = -(1 - alpha - cover[idx_where_negative])

            L1_miscoverage = (sum_positive.sum() + sum_negative.sum()) / len(x)
            return float(L1_miscoverage)

        else:
            raise TypeError("cover must be either torch.Tensor or numpy.ndarray")


def clip_max(x, val_max):
    if isinstance(x, torch.Tensor):
        clipped = torch.clamp(x, min=None, max=val_max)
        return clipped

    elif isinstance(x, np.ndarray):
        clipped = np.clip(x, x, val_max)
        return clipped
    
def clip_min(x, val_min):
    if isinstance(x, torch.Tensor):
        clipped = torch.clamp(x, min=val_min, max=None)
        return clipped

    elif isinstance(x, np.ndarray):
        clipped = np.clip(x, val_min, x)
        return clipped

def brier_score(pred_proba, cover):
    return (pred_proba - cover)**2

def logloss(pred_proba, cover):
    eps=1e-6
    if isinstance(cover, torch.Tensor):
        if not isinstance(pred_proba, torch.Tensor):
            pred_proba = torch.tensor(pred_proba, dtype=torch.float32)
        pred_proba = torch.clip(pred_proba, eps, 1-eps)
        return cover * torch.log(pred_proba) + (1-cover)*torch.log(1-pred_proba)
    else:
        pred_proba = np.clip(pred_proba, eps, 1-eps)
        return - cover * np.log(pred_proba) - (1-cover)*np.log(1-pred_proba)

def make_L1_miscoverage(alpha):
    def L1_miscoverage(pred_proba, cover):
        threshold = 1 - alpha
        
        out = cover * 0
        
        pos = pred_proba < threshold
        neg = pred_proba > threshold
    
        out[pos] = (threshold - cover)[pos]
        out[neg] = -(threshold - cover)[neg]

        return - out
    
    return L1_miscoverage
           
class ERT:
    def __init__(self, model_cls, **model_kwargs):
        """
        model_cls: the class of the model (e.g., RandomForestClassifier, CatBoostClassifier)
        model_kwargs: keyword arguments to initialize the model
        """
        self.model_cls = model_cls
        self.model_kwargs = model_kwargs
        self.model = self.init_model()
        self.fitted = False
        self.added_losses = None

    def init_model(self):
        """Re-initialize the model."""
        self.model = self.model_cls(**self.model_kwargs)
        return self.model
    
    def fit(self, x_train, cover_train, x_stop=None, cover_stop=None, **fit_kwargs):
        # check_tabular(x_train)
        # check_cover(cover_train)
        # check_consistency(cover_train, x_train)
        if x_stop is not None:
            # check_tabular(x_stop)
            # check_cover(cover_stop)
            # check_consistency(cover_stop, x_stop)
            pass

        if cover_stop is not None:
            self.model.fit(x_train, cover_train, X_val=x_stop, y_val=cover_stop, **fit_kwargs)
        else:
            self.model.fit(x_train, cover_train, **fit_kwargs)
       
        self.fitted = True
    
    def get_conditional_prediction(self, x):
        eps = 1e-5

        if hasattr(self.model, "predict_proba"):
            output = self.model.predict_proba(x)[:, 1]
        else:
            warnings.warn("The model does not support predict_proba. Using predict instead.")
            output = self.model.predict(x)
            output = np.clip(output, eps, 1 - eps)

        if isinstance(x, pd.DataFrame):
            output = pd.Series(output, index=x.index)

        if isinstance(x, torch.Tensor):
            output = torch.tensor(output, dtype=x.dtype)

        return output


    def get_binary_prediction(self, x):
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        output = self.model.predict(x)
        if isinstance(x, pd.DataFrame):
            output = pd.Series(output, index=x.index)
        return output
        
    def add_loss(self, loss):
        if self.added_losses is None:
            self.added_losses = [loss]
        else:
            self.added_losses.append(loss)

    def make_losses(self, alpha):
        self.tab_losses = [brier_score, make_L1_miscoverage(alpha), logloss]
        if self.added_losses is not None:
            for new_loss in self.added_losses:
                self.tab_losses.append(new_loss)


            
    def evaluate_all(self, x, cover, alpha, n_splits = None, val_splits=None, random_state=42, underconfidence=False, overconfidence=False, **fit_kwargs):
        # check_tabular(x)
        # check_cover(cover)
        # check_consistency(cover, x)
        # check_alpha(alpha)

        self.make_losses(alpha)
        
        if n_splits is not None:
            check_n_splits(n_splits)
            kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

            ERT_values = {"ERT_"+loss.__name__: [] for loss in self.tab_losses}
            if underconfidence:
                for loss in self.tab_losses:
                    ERT_values["ERT_underconfident_"+loss.__name__] = []
            if overconfidence:
                for loss in self.tab_losses:
                    ERT_values["ERT_overconfident_"+loss.__name__] = []

                        
            x_np = x.cpu().numpy() if isinstance(x, torch.Tensor) else x

            for train_index, test_index in kf.split(x_np):
                if isinstance(x, pd.DataFrame) or isinstance(x, pd.Series):
                    x_train, x_test = x.iloc[train_index], x.iloc[test_index]
                else:
                    x_train, x_test = x[train_index], x[test_index]
                if isinstance(cover, pd.DataFrame) or isinstance(cover, pd.Series):
                    cover_train, cover_test = cover.iloc[train_index], cover.iloc[test_index]
                else:
                    cover_train, cover_test = cover[train_index], cover[test_index]

                self.init_model()
                if val_splits is not None:
                    n_val = int(len(x_train)*val_splits)
                    x_val = x_train[:n_val]
                    cover_val = cover_train[:n_val]
                    x_train = x_train[n_val:]
                    cover_train = cover_train[n_val:]
                    self.model.fit(x_train, cover_train, X_val=x_val, y_val=cover_val, **fit_kwargs)
                else:
                    self.model.fit(x_train, cover_train, **fit_kwargs)

                pred_test = self.get_conditional_prediction(x_test)

                for loss in self.tab_losses:
                    ERT_loss = evaluate_with_predictions(pred_test, cover_test, alpha, loss=loss)
                    ERT_values["ERT_"+loss.__name__].append(ERT_loss)

                if underconfidence:
                    underconfident_pred_test = clip_min(pred_test, 1-alpha)
                    for loss in self.tab_losses:
                        ERT_loss = evaluate_with_predictions(underconfident_pred_test, cover_test, alpha, loss=loss)
                        ERT_values["ERT_underconfident_"+loss.__name__].append(ERT_loss)

                if overconfidence:
                    overconfident_pred_test = clip_max(pred_test, 1-alpha)
                    for loss in self.tab_losses:
                        ERT_loss = evaluate_with_predictions(overconfident_pred_test, cover_test, alpha, loss=loss)
                        ERT_values["ERT_overconfident_"+loss.__name__].append(ERT_loss)
                    
            results = {key: np.mean(values) for key, values in ERT_values.items()}

            return results
            
        else:
            if not self.fitted:
                raise Exception("You need to first fit the model. You can evaluate with cross validation using cross_val == True")
        
        pred = self.get_conditional_prediction(x)
        
        for loss in self.tab_losses:
            ERT_loss = evaluate_with_predictions(pred, cover, alpha, loss=loss)
            results["ERT_"+loss.__name__].append(ERT_loss)

        return results
   
  
    def evaluate(self, x, cover, alpha, n_splits = None, random_state=42, loss=brier_score, **fit_kwargs):
        # check_tabular(x)
        # check_cover(cover)
        # check_consistency(cover, x)
        # check_alpha(alpha)
        
        if n_splits is not None:
            check_n_splits(n_splits)
            kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

            ERT_values = []
                        
            x_np = x.cpu().numpy() if isinstance(x, torch.Tensor) else x

            for train_index, test_index in kf.split(x_np):
                x_train, x_test = x[train_index], x[test_index]
                cover_train, cover_test = cover[train_index], cover[test_index]

                self.init_model()
                self.model.fit(x_train, cover_train, **fit_kwargs)

                pred_test = self.get_conditional_prediction(x_test)

                ERT_loss = evaluate_with_predictions(pred_test, cover_test, alpha, loss=loss)
                ERT_values.append(ERT_loss)

            results = {"ERT_"+loss.__name__: np.mean(ERT_values)}
            return results
            
        else:
            if not self.fitted:
                raise Exception("You need to first fit the model. You can evaluate with cross validation using cross_val == True")
        
        pred = self.get_conditional_prediction(x)
        
        ERT_loss = evaluate_with_predictions(pred, cover, alpha, loss=loss)
        results = {"ERT_"+loss.__name__: ERT_loss}

        return results

def evaluate_with_predictions(pred, cover, alpha, loss=brier_score):
    loss_pred = loss(pred, cover)
    loss_bayes = loss(1-alpha, cover)
    return np.mean(np.array(loss_bayes)) - np.mean(np.array(loss_pred))