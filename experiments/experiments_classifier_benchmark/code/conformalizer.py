import numpy as np
import torch
import inspect
from tqdm import tqdm
import math
from scipy.special import gammaln


class Conformalizer():
    def __init__(self, get_scores):
        self._get_scores = get_scores

    @property
    def nu_conformal(self):
        """Get the conformal threshold."""
        return self._nu_conformal

    @nu_conformal.setter
    def nu_conformal(self, value):
        """Set the conformal threshold."""
        self._nu_conformal = value

    def conformalize(self, x_calibration, y_calibration, alpha, verbose=False, **kwargs):
        """Conformalize the model using calibration data."""
        n = y_calibration.shape[0]
        p = int(np.ceil((n + 1) * (1 - alpha)))
        if p > n:
            raise ValueError(
                "The number of calibration samples is too low to reach the desired alpha level."
            )

        # Get the signature of the get_scores method
        sig = inspect.signature(self._get_scores.__call__)
        call_kwargs = dict(kwargs)  # copy

        # Add verbose only if it's an accepted parameter
        if "verbose" in sig.parameters:
            call_kwargs["verbose"] = verbose

        # Compute scores
        scores = self._get_scores(x_calibration, y_calibration, **call_kwargs)

        # Handle torch.Tensor and numpy.ndarray
        if isinstance(scores, torch.Tensor):
            scores = torch.sort(scores, descending=False).values
            self._nu_conformal = scores[p].item()  # ensure scalar
        elif isinstance(scores, np.ndarray):
            scores = np.sort(scores, axis=0)
            self._nu_conformal = scores[p]
        else:
            raise TypeError(
                f"Unsupported type for scores: {type(scores)}. Expected torch.Tensor or numpy.ndarray."
            )

        return self._nu_conformal
    
    def get_scores(self, x_test, y_test, **kwargs):
        """Get the scores for the test set."""
        # Get the signature of the get_scores method
        sig = inspect.signature(self._get_scores.__call__)
        call_kwargs = dict(kwargs)  # copy

        # Add verbose only if it's an accepted parameter
        if "verbose" in sig.parameters:
            call_kwargs["verbose"] = False

        # Call with only valid kwargs
        return self._get_scores(x_test, y_test, **call_kwargs)
    
    def get_cover(self, x_test, y_test):
        """Get the coverage of the model on the test set."""
        scores = self._get_scores(x_test, y_test)

        if isinstance(scores, torch.Tensor):
            z = (scores < self.nu_conformal).to(dtype=torch.float32)
        elif isinstance(scores, np.ndarray):
            z = (scores < self.nu_conformal).astype(np.float32)
        else:
            raise TypeError(
                f"Unsupported type for scores: {type(scores)}. Expected torch.Tensor or numpy.ndarray."
            )

        return z

    def get_average_coverage(self, x_test, y_test):
        """Get the average coverage of the model on the test set."""
        z = self.get_cover(x_test, y_test)

        if isinstance(z, torch.Tensor):
            return torch.mean(z).item()
        elif isinstance(z, np.ndarray):
            return float(np.mean(z))
        else:
            raise TypeError(
                f"Unsupported type for z: {type(z)}. Expected torch.Tensor or numpy.ndarray."
            )

    def get_volumes(self, x_test):
        """Get the volume of the prediction set on the test data."""
        volume = self._get_scores.get_volumes(x_test, self.nu_conformal)

        if isinstance(volume, torch.Tensor):
            return volume.item() if volume.ndim == 0 else volume
        elif isinstance(volume, np.ndarray):
            return float(volume) if volume.ndim == 0 else volume
        else:
            raise TypeError(
                f"Unsupported type for volume: {type(volume)}. Expected torch.Tensor or numpy.ndarray."
            )
    

class abs_y_f_x:
    def __init__(self, mse_model):
        self.mse_model = mse_model

    def __call__(self, x_calibration, y_calibration):
        """Get the scores for the calibration data."""
        if isinstance(x_calibration, torch.Tensor):
            try :
                scores = torch.zeros(x_calibration.shape[0], device=self.mse_model.device, dtype=self.mse_model.dtype)
            except:
                scores = torch.zeros(x_calibration.shape[0], dtype=torch.float32)
            for i, (x, y) in enumerate(zip(x_calibration, y_calibration)):
                score = torch.abs(y - self.mse_model(x.unsqueeze(0)).squeeze(0)).mean()
                scores[i] = score
        else:
            scores = np.mean(np.abs(y - self.mse_model(x_calibration)), axis=1)
        return scores

class lp_y_f_x:
    def __init__(self, mse_model, p=2):
        self.mse_model = mse_model
        self.p = p

    def __call__(self, x_calibration, y_calibration):
        """Get the scores for the calibration data."""
        if isinstance(x_calibration, torch.Tensor):
            try :
                scores = torch.zeros(x_calibration.shape[0], device=self.mse_model.device, dtype=self.mse_model.dtype)
            except:
                scores = torch.zeros(x_calibration.shape[0], dtype=torch.float32)
            for i, (x, y) in enumerate(zip(x_calibration, y_calibration)):
                residuals = y - self.mse_model(x.unsqueeze(0)).squeeze(0)
                score = torch.norm(residuals, p=self.p)
                scores[i] = score
        else:
            preds = self.mse_model.predict(x_calibration)    
            y_arr = y_calibration.to_numpy() if hasattr(y_calibration, "to_numpy") else y_calibration
            preds_arr = preds.to_numpy() if hasattr(preds, "to_numpy") else preds
            y_arr = y_arr.reshape(len(y_arr), -1) if y_arr.ndim == 1 else y_arr
            preds_arr = preds_arr.reshape(len(preds_arr), -1) if preds_arr.ndim == 1 else preds_arr
            scores = np.linalg.norm(y_arr - preds_arr, ord=self.p, axis=1)
        return scores

def lp_ball_volume_root(d: int, r: float, p: float) -> float:
    """
    Compute the d-th root of the volume of the L_p ball in R^d with radius r,
    i.e., (Vol(B_p^d(r)))^(1/d), using a numerically stable log-gamma approach.

    Parameters
    ----------
    d : int
        Dimension of the space.
    r : float
        Radius of the L_p ball.
    p : float
        The L_p norm parameter (p > 0).

    Returns
    -------
    float
        The d-th root of the volume of the L_p ball.
    """
    log_num = math.log(2) + gammaln(1 + 1/p) + math.log(r)
    log_den = gammaln(1 + d/p) / d
    return math.exp(log_num - log_den)


class CDF:
    def __init__(self, trainer):
        self.trainer = trainer

    def __call__(self, x, s, verbose=False):
        scores = torch.zeros(x.shape[0], device=self.trainer.device, dtype=self.trainer.dtype)
        for i in tqdm(range(len(x)), disable=not verbose):
            scores[i] = self.trainer.get_scores(x[i].unsqueeze(0), s[i].unsqueeze(0))
        return scores



class ClassificationCumulativeLikelihood:
    def __init__(self, model):
        self.model = model
    
    def __call__(self, x_calibration, y_calibration):
        probas_calibration = self.model.predict_proba(x_calibration)
        # true_labels = np.argmax(y_calibration, axis=1)

        scores = []
        for i, probs in enumerate(probas_calibration):
            true_class = y_calibration[i]
            true_prob = probs[true_class]
            # sum of probabilities >= probability of true label
            score = probs[probs >= true_prob].sum()
            scores.append(score)

        return np.array(scores)
    
    def get_volumes(self, x, nu_conformal):
        probas = self.model.predict_proba(x)
        volumes = []
        for probs in probas:
            probs_sorted = np.sort(probs)[::-1]
            cumulative_probs = np.cumsum(probs_sorted)
            # Find the smallest set of classes such that their cumulative probability >= nu_conformal
            idx_to_keep = cumulative_probs < nu_conformal 
            volume = np.sum(idx_to_keep)
            volumes.append(volume)
        return np.array(volumes)
    
class ClassificationNegativeLikelihood:
    def __init__(self, model):
        self.model = model
    
    def __call__(self, x_calibration, y_calibration):
        probas_calibration = self.model.predict_proba(x_calibration)

        scores = []
        for i, probs in enumerate(probas_calibration):
            true_class = y_calibration[i]
            true_prob = probs[true_class]
            scores.append(-true_prob)

        return np.array(scores)
    
    def get_volumes(self, x, nu_conformal):
        """
        Returns the size (volume) of the conformal prediction set for each sample x,
        given threshold nu_conformal and conformity score s(X, Y) = f_Y(X).
        
        That is, for each sample, counts how many class probabilities >= -nu_conformal.
        """
        probas = self.model.predict_proba(x)  # shape: (n_samples, n_classes)
        volumes = np.sum(probas >= -nu_conformal, axis=1)
        return volumes