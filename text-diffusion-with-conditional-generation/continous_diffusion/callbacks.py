from composer import Callback, State, Logger, Algorithm
from IPython.display import clear_output
from .utils import median
from .diffusion import Diffusion
import wandb
import torch
import os

class SchedulerUpdater(Callback):
    def __init__(self,frequency,model:Diffusion):
        super().__init__()
        self.model=model
        self.frequency=frequency

    def batch_end(self, state: State, logger: Logger):
        if state.timestamp.batch%self.frequency==0 and state.timestamp.batch!=0:
            self.model.noise_schedule.update_optimal_parameters()
            self.model.noise_schedule.plot_training_curves(
                f'CrossEntropy-Sigma Curve for {(self.model.n_parameters/1e6):.2f}M parameters every {self.frequency} batches, median={self.model.noise_schedule.medians[-1]}',
                filename=f'training_figures/et_{(self.model.n_parameters/1e6):.2f}M.png'
                )
            clear_output(wait=True)
            

class PlottingData(Callback):
    def __init__(self,frequency,model:Diffusion):
        super().__init__()
        self.model=model
        self.frequency=frequency

    def batch_start(self, state: State, logger: Logger):
        if state.timestamp.batch%self.frequency==0 and state.timestamp.batch!=0:
            self.model.noise_schedule.plot_entropy_time_curve(
                filename = f'training_figures/curves_{(self.model.n_parameters/1e6):.2f}M.png',
                title=f'entropy-time, median={self.model.noise_schedule.medians[-1]}'
                )


class WriteText(Callback):
    def __init__(self, frequency, model:Diffusion, output_dir="checkpoints_lr1e-4_fineweb"):
        super().__init__()
        self.model=model
        self.frequency=frequency
        self.output_dir=output_dir

    def batch_start(self, state: State, logger: Logger):
        if state.timestamp.batch%self.frequency==0 and state.timestamp.batch!=0:
            self.model.generate_text(5,512,file=f'{self.output_dir}/{(self.model.n_parameters/1e6):.2f}M_ep{state.timestamp.epoch}_ba{state.timestamp.batch}.txt')

            

class LRMonitor(Callback):
    def __init__(self,plotting_frequency):
        super().__init__()
        self.plotting_frequency=plotting_frequency

    def batch_end(self, state: State, logger: Logger):
        if state.timestamp.batch%self.plotting_frequency==0 and state.timestamp.batch!=0:
            assert state.optimizers is not None, 'optimizers must be defined'
            for optimizer in state.optimizers:
                lrs = [group['lr'] for group in optimizer.param_groups]
                name = optimizer.__class__.__name__
                for idx, lr in enumerate(lrs):
                    print({f'lr-{name}/group{idx}': lr})


class FindUnused(Algorithm):
    #this class is needed to set find_unused_parameters to True when training with multi-gpu and using self-conditioning
    def match(self, event, state): return False
    def apply(event, state, logger): return None

    @property
    def find_unused_parameters(self): return True


class WandbLogger(Callback):
    def __init__(self, log_frequency=1):
        super().__init__()
        self.log_frequency = log_frequency

    def init(self, state: State, logger: Logger):
        # Log model configuration and training setup
        if hasattr(state.model, 'n_parameters'):
            wandb.log({
                'model/parameters_millions': state.model.n_parameters / 1e6,
            }, step=0)

    def batch_end(self, state: State, logger: Logger):
        if state.timestamp.batch % self.log_frequency == 0:
            # Get current learning rate
            current_lr = None
            if state.optimizers:
                current_lr = state.optimizers[0].param_groups[0]['lr']

            # Log training metrics
            loss_value = state.loss.item() if state.loss is not None else None
            perplexity = torch.exp(state.loss).item() if state.loss is not None else None
            
            log_dict = {
                'train/epoch': int(state.timestamp.epoch),
                'train/batch': int(state.timestamp.batch),
                'train/loss': loss_value,
                'train/perplexity': perplexity,
                'train/samples_seen': int(state.timestamp.sample),
            }

            if current_lr is not None:
                log_dict['train/learning_rate'] = current_lr

            # Log noise schedule metrics if available
            if hasattr(state.model, 'noise_schedule') and hasattr(state.model.noise_schedule, 'medians'):
                if state.model.noise_schedule.medians:
                    log_dict['noise_schedule/median'] = state.model.noise_schedule.medians[-1]

                # Log noise schedule statistics if available
                if hasattr(state.model.noise_schedule, 'losses') and state.model.noise_schedule.losses:
                    log_dict['noise_schedule/latest_loss'] = state.model.noise_schedule.losses[-1]

            # Filter out None values
            log_dict = {k: v for k, v in log_dict.items() if v is not None}

            # Print for debug
            print(f"[WandbLogger] Logging at batch {state.timestamp.batch}: {log_dict}")

            wandb.log(log_dict, step=int(state.timestamp.batch))

    def epoch_end(self, state: State, logger: Logger):
        # Log epoch summary
        wandb.log({
            'epoch/completed': int(state.timestamp.epoch),
            'epoch/total_batches': int(state.timestamp.batch),
        }, step=int(state.timestamp.batch))
        
        # Try to log generated images if they exist
        try:
            import os
            import glob
            
            # Look for training figures
            figures_dir = "training_figures"
            if os.path.exists(figures_dir):
                # Log the latest curves plot
                curve_files = glob.glob(f"{figures_dir}/curves_*.png")
                if curve_files:
                    latest_curve = max(curve_files, key=os.path.getctime)
                    wandb.log({
                        "plots/entropy_time_curve": wandb.Image(latest_curve)
                    }, step=int(state.timestamp.batch))
                
                # Log the latest et plot
                et_files = glob.glob(f"{figures_dir}/et_*.png")
                if et_files:
                    latest_et = max(et_files, key=os.path.getctime)
                    wandb.log({
                        "plots/cross_entropy_sigma_curve": wandb.Image(latest_et)
                    }, step=int(state.timestamp.batch))
        except Exception as e:
            # Don't fail training if image logging fails
            print(f"Warning: Could not log images to wandb: {e}")
    
    def fit_end(self, state: State, logger: Logger):
        # Log final training summary
        wandb.log({
            'training/final_epoch': int(state.timestamp.epoch),
            'training/total_batches': int(state.timestamp.batch),
            'training/total_samples': int(state.timestamp.sample),
        }, step=int(state.timestamp.batch))