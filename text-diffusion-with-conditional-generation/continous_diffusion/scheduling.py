import logging
import numpy as np
import torch
from torch import nn, Tensor
from matplotlib import pyplot as plt

from scipy.optimize import curve_fit
from torch.distributions import Uniform, TransformedDistribution
from torch.distributions.transforms import SigmoidTransform, AffineTransform, ComposeTransform

from .utils import TanTransform, get_codomain, cumulative_density_function, median


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class AdaptiveSchedule(nn.Module):
    def __init__(self, tmin, tmax, mu, sigma, height, offset):
        super().__init__()

        self.tmin, self.tmax = tmin, tmax
        self.parameters_history, self.times, self.entropy, self.medians = [], [], [], []
        self.set_parameters([mu, sigma, height, offset])

    def set_parameters(self, params):
        self.mu, self.sigma, self.height, self.offset = params
        self.medians.append(median(*params))
        self.optimal_parameters = nn.Parameter(torch.tensor(params, device='cpu'), requires_grad=False)
        self.parameters_history.append(params)
    
        self.transforms = ComposeTransform([
            AffineTransform(loc=-self.offset / self.height, scale=1 / self.height),
            AffineTransform(loc=-np.pi / 2, scale=np.pi),
            TanTransform(),
            AffineTransform(loc=self.mu, scale=self.sigma)
        ])

        imin, imax = get_codomain(cumulative_density_function, self.tmin, self.tmax, self.mu, self.sigma, self.height, self.offset)
        self.distribution = TransformedDistribution(Uniform(imin, imax), self.transforms)

    
    def update_optimal_parameters(self, history=1000):
        times, entropy = self.times[-history:], self.entropy[-history:] 
        
        # Check for NaN/Inf values before curve fitting
        if len(times) == 0 or len(entropy) == 0:
            return
        
        times = np.array(times)
        entropy = np.array(entropy)
        
        # Remove NaN/Inf values
        valid_mask = np.isfinite(times) & np.isfinite(entropy)
        if not np.any(valid_mask):
            logging.warning("All entropy/time values are NaN/Inf, skipping parameter update")
            return
            
        times = times[valid_mask]
        entropy = entropy[valid_mask]
        
        if len(times) < 10:  # Need minimum data points for fitting
            return

        try:
            offset_lower_bound=-cumulative_density_function(0,self.mu, self.sigma, self.height, 0) #this is an approximation but it gets better and as the training progresses
            optimal_parameters, _ = curve_fit(cumulative_density_function, times, entropy, (self.mu,self.sigma,self.height, offset_lower_bound+1e-3), bounds=((0,0,0,offset_lower_bound),(np.inf,np.inf,np.inf,np.inf)))
            
            # Validate fitted parameters
            if np.any(~np.isfinite(optimal_parameters)):
                logging.warning("Curve fit produced NaN/Inf parameters, skipping update")
                return
            
            # Calculate parameter change magnitude to decide if update is worthwhile
            current_params = [self.mu, self.sigma, self.height, self.offset]
            param_changes = [abs(opt - curr) / (abs(curr) + 1e-8) for opt, curr in zip(optimal_parameters, current_params)]
            max_relative_change = max(param_changes)
            
            # Only update if the change is significant enough (adaptive threshold)
            min_change_threshold = 0.02  # Only update if any parameter changes by >2%
            if max_relative_change < min_change_threshold:
                logging.info(f"Parameter change too small ({max_relative_change:.4f} < {min_change_threshold}), skipping update")
                return
            
            # Use adaptive smoothing - less smoothing for smaller changes, more for larger changes
            base_smoothing = 0.2  # Increased from 0.1 for more smoothing
            change_penalty = min(max_relative_change * 2, 0.8)  # Cap at 0.8 to avoid total smoothing
            smoothing_factor = base_smoothing * (1 + change_penalty)
            smoothing_factor = min(smoothing_factor, 0.5)  # Increased cap from 0.3 to 0.5
            
            smoothed_params = []
            for current, optimal in zip(current_params, optimal_parameters):
                # Exponential moving average: new = α * optimal + (1-α) * current
                smoothed = smoothing_factor * optimal + (1 - smoothing_factor) * current
                smoothed_params.append(smoothed)
                
            self.set_parameters(smoothed_params)
            logging.info(f"Updated optimal parameters (adaptive smoothing={smoothing_factor:.3f}): mu={self.mu:.4f}, sigma={self.sigma:.4f}, height={self.height:.4f}, offset={self.offset:.4f}")
        except Exception as e:
            logging.warning(f"Curve fitting failed: {e}, keeping current parameters")    

    def make_timesteps(self, steps, tmin=None, tmax=None, device='cpu')->Tensor:
        tmin=self.tmin if tmin is None else tmin
        tmax=self.tmax if tmax is None else tmax

        imin,imax=get_codomain(cumulative_density_function, tmin, tmax, self.mu, self.sigma, self.height, self.offset)
        indexes=torch.linspace(imax,imin,steps, device=device)

        timesteps = self.transforms(indexes)
        return torch.clamp(timesteps,self.tmin, self.tmax)

    def add_data(self, entropy, times):
        self.times += times.tolist()
        self.entropy += entropy.tolist()

    def sample(self, shape):
        return self.distribution.sample(shape)










    # just some plotting functions
    def plot_entropy_time_curve(self, filename='et.png',title='CrossEntropy-Sigma Curve'):
        history_cutoff=int(1e5)
        if len(self.times)>=history_cutoff:
            self.times=self.times[-history_cutoff:]
            self.entropy=self.entropy[-history_cutoff:]

        plt.close()
        plt.figure(figsize=(20, 4)) 
        # Calculate logarithmic indices for coloring
        indices = np.arange(1, len(self.times) + 1)
        log_indices = np.log(indices)[::-1]  # Reverse to give more weight to recent points
        log_indices = (log_indices - np.min(log_indices)) / (np.max(log_indices) - np.min(log_indices))

        # Scatter plot of entropy vs. time
        plt.scatter(self.times, self.entropy, c=log_indices, cmap='viridis', label='datapoints')


        # Plot the best fit function
        t = np.logspace(np.log10(self.tmin), np.log10(self.tmax), 500, base=10.)
        s = cumulative_density_function(t, *self.optimal_parameters.detach().cpu().tolist())

        plt.plot(t, s, color='purple', label='Learnt unnormalized CFD')
        plt.title(title)
        plt.xlabel('Sigma')
        plt.ylabel('CrossEntropy')
        plt.xscale('log')
        plt.ylim(-0.2,7.2)
        plt.xlim(0.7,200)
        plt.legend()

        # Save the plot to a file
        plt.savefig(filename)
        plt.show()

    def plot_training_curves(self,title='CrossEntropy-Sigma Curve',filename='curves.png'):
        plt.close()
        plt.figure(figsize=(20, 4)) 

        
        # Calculate logarithmic indices for coloring
        indices = np.arange(1, len(self.parameters_history))
        log_indices = np.log(indices)[::-1]  # Reverse to give more weight to recent points
        log_indices = (log_indices - np.min(log_indices)) / (np.max(log_indices) - np.min(log_indices))

        cmap=plt.get_cmap('viridis')
        colors=cmap(log_indices)
        # Plot the best fit function
        for p,c in zip(self.parameters_history[1:],colors):
            t = np.logspace(np.log10(self.tmin), np.log10(self.tmax), 500, base=10.)
            s = cumulative_density_function(t, *p)
            plt.plot(t, s, color=c)

        plt.title(title)
        plt.xlabel('Sigma')
        plt.ylabel('CrossEntropy')
        plt.xscale('log')
        plt.ylim(-0.2,7.2)
        plt.xlim(0.7,200)
        plt.legend()

        # Save the plot to a file
        plt.savefig(filename)
        plt.show()





