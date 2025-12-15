from typing import Any, List, Optional

import torch
from lightning import LightningModule
from torchmetrics import MeanMetric
import torch.nn.functional as F

from src.models.components.relative_layer import RelativeLayer
from src.models.components.channel import WirelessChannel

class RelativeStitchingModule(LightningModule):
    """
    LightningModule that orchestrates the relative representation stitching with wireless channel simulation.
    """
    def __init__(
        self,
        snr_db: float = 20.0,
        normalize_output: bool = True,
        num_anchors: int = 300,
        embedding_dim: int = 300,
    ):
        super().__init__()
        self.save_hyperparameters()
        
        # Initialize with dummy anchors. They will be updated in on_fit_start/setup.
        # We use register_buffer to ensure they are part of the state_dict if we were to save/load.
        dummy_anchors = torch.randn(num_anchors, embedding_dim)
        self.relative_layer_a = RelativeLayer(dummy_anchors, normalize_output)
        self.relative_layer_b = RelativeLayer(dummy_anchors, normalize_output)
        
        self.channel = WirelessChannel(snr_db)
        
        # Metrics
        self.mean_cosine_sim = MeanMetric()
        
        # Disable automatic optimization since we have no trainable parameters
        self.automatic_optimization = False

    def on_fit_start(self):
        self._update_anchors()

    def on_validation_start(self):
        self._update_anchors()

    def on_test_start(self):
        self._update_anchors()

    def _update_anchors(self):
        # Access datamodule from trainer
        if hasattr(self.trainer, "datamodule") and self.trainer.datamodule is not None:
            dm = self.trainer.datamodule
            # Ensure datamodule is setup
            if dm.anchors_a is not None and dm.anchors_b is not None:
                # Update buffers
                # We need to ensure they are on the correct device
                device = self.device
                
                # Update the anchors in the relative layers
                self.relative_layer_a.register_buffer("anchors", dm.anchors_a.to(device))
                self.relative_layer_b.register_buffer("anchors", dm.anchors_b.to(device))
                
                # print("Anchors updated from DataModule.")

    def forward(self, x_a, x_b):
        # Project to relative space
        rel_a = self.relative_layer_a(x_a)
        rel_b = self.relative_layer_b(x_b)
        
        # Pass A through channel
        noisy_rel_a = self.channel(rel_a)
        
        return noisy_rel_a, rel_b

    def training_step(self, batch, batch_idx):
        # We don't really train parameters here (unless we added adapters), 
        # but we can simulate the process to see metrics during "training" loop.
        x_a, x_b, words = batch
        noisy_rel_a, rel_b = self(x_a, x_b)
        
        # Cosine similarity between corresponding pairs
        sim = F.cosine_similarity(noisy_rel_a, rel_b)
        loss = 1 - sim.mean() 
        
        self.log("train/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train/cosine_sim", sim.mean(), on_step=False, on_epoch=True, prog_bar=True)
        
        # No backward pass needed
        return loss

    def validation_step(self, batch, batch_idx):
        x_a, x_b, words = batch
        noisy_rel_a, rel_b = self(x_a, x_b)
        
        sim = F.cosine_similarity(noisy_rel_a, rel_b)
        self.mean_cosine_sim(sim)
        
        self.log("val/cosine_sim", self.mean_cosine_sim, on_step=False, on_epoch=True, prog_bar=True)
        
        return {"noisy_rel_a": noisy_rel_a, "rel_b": rel_b, "words": words}

    def test_step(self, batch, batch_idx):
        return self.validation_step(batch, batch_idx)

    def configure_optimizers(self):
        # No optimization needed for fixed anchors
        return None
