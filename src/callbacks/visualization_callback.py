from lightning import Callback, LightningModule, Trainer
import torch
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import seaborn as sns
import pandas as pd
import numpy as np
import wandb

class VisualizationCallback(Callback):
    """
    Callback to visualize the embedding spaces using t-SNE at the end of validation.
    """
    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule):
        # Only run on rank 0
        if trainer.global_rank != 0:
            return

        # Get a batch of data from validation dataloader
        dm = trainer.datamodule
        if dm is None or dm.data_val is None:
            return
            
        # Create a small dataloader for visualization
        val_loader = dm.val_dataloader()
        
        all_x_a = []
        all_x_b = []
        
        # Collect some data
        count = 0
        limit = 1000
        device = pl_module.device
        
        with torch.no_grad():
            for batch in val_loader:
                x_a, x_b, words = batch
                x_a = x_a.to(device)
                x_b = x_b.to(device)
                
                all_x_a.append(x_a)
                all_x_b.append(x_b)
                
                count += x_a.size(0)
                if count >= limit:
                    break
        
        if not all_x_a:
            return

        x_a = torch.cat(all_x_a)[:limit]
        x_b = torch.cat(all_x_b)[:limit]
        
        # Get representations
        with torch.no_grad():
            # Absolute (cpu numpy)
            abs_a = x_a.cpu().numpy()
            abs_b = x_b.cpu().numpy()
            
            # Relative
            rel_a = pl_module.relative_layer_a(x_a)
            rel_b = pl_module.relative_layer_b(x_b)
            
            # Noisy Relative
            noisy_rel_a = pl_module.channel(rel_a)
            
            rel_a = rel_a.cpu().numpy()
            rel_b = rel_b.cpu().numpy()
            noisy_rel_a = noisy_rel_a.cpu().numpy()
            
        # Plot
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        
        self._plot_tsne(abs_a, abs_b, axes[0], "Absolute Space (Source vs Target)")
        self._plot_tsne(rel_a, rel_b, axes[1], "Relative Space (Source vs Target)")
        self._plot_tsne(noisy_rel_a, rel_b, axes[2], "Noisy Relative Space (Noisy Source vs Target)")
        
        plt.tight_layout()
        
        # Log to WandB if available
        wandb_logger = None
        for logger in trainer.loggers:
            if "WandbLogger" in str(type(logger)):
                wandb_logger = logger
                break
        
        if wandb_logger:
            wandb_logger.log_image(key="visualization", images=[fig])
        
        # Also save locally
        plt.savefig("visualization.png")
        plt.close(fig)

    def _plot_tsne(self, data_a, data_b, ax, title):
        # Combine
        n = len(data_a)
        data = np.concatenate([data_a, data_b], axis=0)
        labels = ["Source"] * n + ["Target"] * n
        
        # TSNE
        tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, n/5))
        proj = tsne.fit_transform(data)
        
        df = pd.DataFrame({"x": proj[:, 0], "y": proj[:, 1], "Space": labels})
        sns.scatterplot(data=df, x="x", y="y", hue="Space", ax=ax, alpha=0.6)
        ax.set_title(title)
