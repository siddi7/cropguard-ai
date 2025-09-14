import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    LearningRateMonitor
)
from pytorch_lightning.loggers import TensorBoardLogger
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR
from typing import Dict, Any, Optional, Tuple
import numpy as np

from ml.models.hsvit import HSViT
from ml.data.datamodule import HyperspectralDataModule
from ml.utils.preprocessing import HyperspectralPreprocessor

class HSViTModule(pl.LightningModule):
    """
    PyTorch Lightning module for training the HSViT model.
    """
    
    def __init__(
        self,
        num_classes: int,
        in_channels: int = 200,
        img_size: Tuple[int, int] = (128, 128),
        patch_size: Tuple[int, int] = (16, 16),
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.1,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
        warmup_epochs: int = 5,
        max_epochs: int = 100,
    ):
        """
        Initialize the HSViT module.
        
        Args:
            num_classes: Number of output classes.
            in_channels: Number of input spectral bands.
            img_size: Input image size (H, W).
            patch_size: Patch size for the transformer.
            embed_dim: Embedding dimension.
            depth: Number of transformer blocks.
            num_heads: Number of attention heads.
            mlp_ratio: Ratio of MLP hidden dim to embedding dim.
            drop_rate: Dropout rate.
            learning_rate: Initial learning rate.
            weight_decay: Weight decay for optimizer.
            warmup_epochs: Number of warmup epochs for learning rate scheduling.
            max_epochs: Maximum number of training epochs.
        """
        super().__init__()
        self.save_hyperparameters()
        
        # Initialize model
        self.model = HSViT(
            in_channels=in_channels,
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            drop_rate=drop_rate,
            num_classes=num_classes
        )
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Metrics
        self.train_accuracy = pl.metrics.Accuracy()
        self.val_accuracy = pl.metrics.Accuracy()
        self.test_accuracy = pl.metrics.Accuracy()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self.model(x)
    
    def configure_optimizers(self):
        """Configure optimizers and learning rate schedulers."""
        # Optimizer
        optimizer = AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay
        )
        
        # Learning rate scheduler
        scheduler = {
            'scheduler': OneCycleLR(
                optimizer,
                max_lr=self.hparams.learning_rate,
                epochs=self.hparams.max_epochs,
                steps_per_epoch=self.trainer.estimated_stepping_batches // self.hparams.max_epochs,
                pct_start=self.hparams.warmup_epochs / self.hparams.max_epochs,
                anneal_strategy='cos',
                div_factor=25.0,
                final_div_factor=100.0,
            ),
            'interval': 'step',
            'frequency': 1,
            'name': 'learning_rate'
        }
        
        return [optimizer], [scheduler]
    
    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> Dict[str, torch.Tensor]:
        """Training step."""
        x, y = batch['image'], batch['mask']
        
        # Forward pass
        logits = self(x)
        loss = self.criterion(logits, y)
        
        # Calculate accuracy
        preds = torch.argmax(logits, dim=1)
        acc = self.train_accuracy(preds, y)
        
        # Log metrics
        self.log('train/loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log('train/acc', acc, on_step=True, on_epoch=True, prog_bar=True)
        
        return {'loss': loss, 'preds': preds, 'target': y}
    
    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> Dict[str, torch.Tensor]:
        """Validation step."""
        x, y = batch['image'], batch['mask']
        
        # Forward pass
        logits = self(x)
        loss = self.criterion(logits, y)
        
        # Calculate accuracy
        preds = torch.argmax(logits, dim=1)
        acc = self.val_accuracy(preds, y)
        
        # Log metrics
        self.log('val/loss', loss, on_epoch=True, prog_bar=True)
        self.log('val/acc', acc, on_epoch=True, prog_bar=True)
        
        return {'val_loss': loss, 'preds': preds, 'target': y}
    
    def test_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> Dict[str, torch.Tensor]:
        """Test step."""
        x, y = batch['image'], batch['mask']
        
        # Forward pass
        logits = self(x)
        loss = self.criterion(logits, y)
        
        # Calculate accuracy
        preds = torch.argmax(logits, dim=1)
        acc = self.test_accuracy(preds, y)
        
        # Log metrics
        self.log('test/loss', loss, on_epoch=True)
        self.log('test/acc', acc, on_epoch=True)
        
        return {'test_loss': loss, 'preds': preds, 'target': y}
    
    def on_epoch_end(self):
        """Log learning rate at the end of each epoch."""
        lr = self.trainer.optimizers[0].param_groups[0]['lr']
        self.log('lr', lr, on_epoch=True, prog_bar=True)


def train(
    data_dir: str,
    experiment_name: str = 'hsvit',
    max_epochs: int = 100,
    batch_size: int = 32,
    num_workers: int = 4,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-4,
    warmup_epochs: int = 5,
    img_size: Tuple[int, int] = (128, 128),
    patch_size: int = 16,
    embed_dim: int = 768,
    depth: int = 12,
    num_heads: int = 12,
    mlp_ratio: float = 4.0,
    drop_rate: float = 0.1,
    gpus: int = 1,
    precision: int = 16,
    log_dir: str = 'logs',
    checkpoint_dir: str = 'checkpoints',
    resume_from_checkpoint: Optional[str] = None,
):
    """
    Train the HSViT model.
    
    Args:
        data_dir: Directory containing the dataset.
        experiment_name: Name of the experiment for logging.
        max_epochs: Maximum number of training epochs.
        batch_size: Batch size for training and evaluation.
        num_workers: Number of workers for data loading.
        learning_rate: Initial learning rate.
        weight_decay: Weight decay for optimizer.
        warmup_epochs: Number of warmup epochs for learning rate scheduling.
        img_size: Input image size (H, W).
        patch_size: Patch size for the transformer.
        embed_dim: Embedding dimension.
        depth: Number of transformer blocks.
        num_heads: Number of attention heads.
        mlp_ratio: Ratio of MLP hidden dim to embedding dim.
        drop_rate: Dropout rate.
        gpus: Number of GPUs to use for training.
        precision: Training precision (16 or 32).
        log_dir: Directory to save logs.
        checkpoint_dir: Directory to save model checkpoints.
        resume_from_checkpoint: Path to a checkpoint to resume training from.
    """
    # Create directories
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Initialize data module
    datamodule = HyperspectralDataModule(
        data_dir=data_dir,
        target_size=img_size,
        batch_size=batch_size,
        num_workers=num_workers,
        augmentation=True,
        normalize=True,
        test_size=0.2,
        val_size=0.1,
        random_state=42
    )
    
    # Get number of classes
    datamodule.prepare_data()
    datamodule.setup('fit')
    num_classes = datamodule.get_num_classes()
    
    # Initialize model
    model = HSViTModule(
        num_classes=num_classes,
        in_channels=datamodule.bands[1] - datamodule.bands[0] + 1 if datamodule.bands else 200,
        img_size=img_size,
        patch_size=(patch_size, patch_size),
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
        drop_rate=drop_rate,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        warmup_epochs=warmup_epochs,
        max_epochs=max_epochs
    )
    
    # Callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(checkpoint_dir, experiment_name),
        filename='{epoch:03d}-{val_loss:.4f}-{val_acc:.4f}',
        monitor='val/acc',
        mode='max',
        save_top_k=3,
        save_last=True
    )
    
    early_stop_callback = EarlyStopping(
        monitor='val/acc',
        min_delta=0.00,
        patience=20,
        verbose=True,
        mode='max'
    )
    
    lr_monitor = LearningRateMonitor(logging_interval='step')
    
    # Logger
    logger = TensorBoardLogger(
        save_dir=log_dir,
        name=experiment_name,
        version=None
    )
    
    # Trainer
    trainer = pl.Trainer(
        gpus=gpus,
        max_epochs=max_epochs,
        precision=precision,
        logger=logger,
        callbacks=[checkpoint_callback, early_stop_callback, lr_monitor],
        log_every_n_steps=10,
        flush_logs_every_n_steps=100,
        progress_bar_refresh_rate=10,
        resume_from_checkpoint=resume_from_checkpoint,
        deterministic=True,
        benchmark=True,
        auto_lr_find=False,
        auto_scale_batch_size=False,
    )
    
    # Train the model
    trainer.fit(model, datamodule=datamodule)
    
    # Test the model
    trainer.test(datamodule=datamodule)
    
    return trainer.callback_metrics


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train HSViT model')
    parser.add_argument('--data-dir', type=str, required=True, help='Path to dataset directory')
    parser.add_argument('--experiment-name', type=str, default='hsvit', help='Experiment name for logging')
    parser.add_argument('--max-epochs', type=int, default=100, help='Maximum number of training epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size for training and evaluation')
    parser.add_argument('--num-workers', type=int, default=4, help='Number of workers for data loading')
    parser.add_argument('--learning-rate', type=float, default=1e-4, help='Initial learning rate')
    parser.add_argument('--weight-decay', type=float, default=1e-4, help='Weight decay for optimizer')
    parser.add_argument('--warmup-epochs', type=int, default=5, help='Number of warmup epochs')
    parser.add_argument('--img-size', type=int, nargs=2, default=[128, 128], help='Input image size (height width)')
    parser.add_argument('--patch-size', type=int, default=16, help='Patch size for the transformer')
    parser.add_argument('--embed-dim', type=int, default=768, help='Embedding dimension')
    parser.add_argument('--depth', type=int, default=12, help='Number of transformer blocks')
    parser.add_argument('--num-heads', type=int, default=12, help='Number of attention heads')
    parser.add_argument('--mlp-ratio', type=float, default=4.0, help='Ratio of MLP hidden dim to embedding dim')
    parser.add_argument('--drop-rate', type=float, default=0.1, help='Dropout rate')
    parser.add_argument('--gpus', type=int, default=1, help='Number of GPUs to use for training')
    parser.add_argument('--precision', type=int, default=16, choices=[16, 32], help='Training precision (16 or 32)')
    parser.add_argument('--log-dir', type=str, default='logs', help='Directory to save logs')
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints', help='Directory to save model checkpoints')
    parser.add_argument('--resume-from-checkpoint', type=str, default=None, help='Path to a checkpoint to resume training from')
    
    args = parser.parse_args()
    
    # Convert img_size to tuple
    args.img_size = tuple(args.img_size)
    
    # Train the model
    train(
        data_dir=args.data_dir,
        experiment_name=args.experiment_name,
        max_epochs=args.max_epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        img_size=args.img_size,
        patch_size=args.patch_size,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio,
        drop_rate=args.drop_rate,
        gpus=args.gpus,
        precision=args.precision,
        log_dir=args.log_dir,
        checkpoint_dir=args.checkpoint_dir,
        resume_from_checkpoint=args.resume_from_checkpoint,
    )
