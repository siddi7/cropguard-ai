from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any
import os
import json


@dataclass
class ModelConfig:
    """Configuration for the HSViT model architecture."""
    # Input configuration
    in_channels: int = 200  # Number of input spectral bands
    img_size: Tuple[int, int] = (128, 128)  # Input image size (height, width)
    patch_size: int = 16  # Size of patches (patch_size x patch_size)
    
    # Transformer configuration
    embed_dim: int = 768  # Embedding dimension
    depth: int = 12  # Number of transformer blocks
    num_heads: int = 12  # Number of attention heads
    mlp_ratio: float = 4.0  # Ratio of MLP hidden dim to embedding dim
    qkv_bias: bool = True  # Whether to add bias to qkv projections
    qk_scale: Optional[float] = None  # Override default qk scale of head_dim ** -0.5 if set
    drop_rate: float = 0.1  # Dropout rate
    attn_drop_rate: float = 0.0  # Attention dropout rate
    drop_path_rate: float = 0.1  # Stochastic depth rate
    
    # Spectral attention configuration
    use_spectral_attention: bool = True  # Whether to use spectral attention
    spectral_heads: int = 8  # Number of spectral attention heads
    spectral_mlp_ratio: float = 2.0  # MLP ratio for spectral attention
    
    # Output configuration
    num_classes: int = 10  # Number of output classes
    representation_size: Optional[int] = None  # Size of the representation layer before the head
    
    # Initialization
    init_scale: float = 0.001  # Scale for weight initialization
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert the config to a dictionary."""
        return {
            'in_channels': self.in_channels,
            'img_size': list(self.img_size),
            'patch_size': self.patch_size,
            'embed_dim': self.embed_dim,
            'depth': self.depth,
            'num_heads': self.num_heads,
            'mlp_ratio': self.mlp_ratio,
            'qkv_bias': self.qkv_bias,
            'qk_scale': self.qk_scale,
            'drop_rate': self.drop_rate,
            'attn_drop_rate': self.attn_drop_rate,
            'drop_path_rate': self.drop_path_rate,
            'use_spectral_attention': self.use_spectral_attention,
            'spectral_heads': self.spectral_heads,
            'spectral_mlp_ratio': self.spectral_mlp_ratio,
            'num_classes': self.num_classes,
            'representation_size': self.representation_size,
            'init_scale': self.init_scale,
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'ModelConfig':
        """Create a ModelConfig from a dictionary."""
        config = cls()
        for key, value in config_dict.items():
            if hasattr(config, key):
                if key == 'img_size' and value is not None:
                    setattr(config, key, tuple(value))
                else:
                    setattr(config, key, value)
        return config


@dataclass
class DataConfig:
    """Configuration for data loading and preprocessing."""
    # Dataset paths
    data_dir: str = 'data'  # Root directory for the dataset
    train_dir: str = 'train'  # Subdirectory for training data
    val_dir: str = 'val'  # Subdirectory for validation data
    test_dir: str = 'test'  # Subdirectory for test data
    
    # Data loading
    batch_size: int = 32  # Batch size for training
    val_batch_size: int = 64  # Batch size for validation
    test_batch_size: int = 64  # Batch size for testing
    num_workers: int = 4  # Number of workers for data loading
    pin_memory: bool = True  # Whether to pin memory in data loaders
    
    # Data augmentation
    augmentation: bool = True  # Whether to apply data augmentation
    h_flip_prob: float = 0.5  # Probability of horizontal flip
    v_flip_prob: float = 0.5  # Probability of vertical flip
    rotation_range: int = 30  # Range for random rotation in degrees
    scale_range: Tuple[float, float] = (0.8, 1.2)  # Range for random scaling
    brightness_limit: float = 0.2  # Limit for brightness jitter
    contrast_limit: float = 0.2  # Limit for contrast jitter
    
    # Data normalization
    normalize: bool = True  # Whether to normalize the data
    mean: Optional[List[float]] = None  # Mean values for normalization
    std: Optional[List[float]] = None  # Standard deviation values for normalization
    
    # Data splitting
    val_split: float = 0.1  # Fraction of data to use for validation
    test_split: float = 0.1  # Fraction of data to use for testing
    random_seed: int = 42  # Random seed for reproducibility
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert the config to a dictionary."""
        return {
            'data_dir': self.data_dir,
            'train_dir': self.train_dir,
            'val_dir': self.val_dir,
            'test_dir': self.test_dir,
            'batch_size': self.batch_size,
            'val_batch_size': self.val_batch_size,
            'test_batch_size': self.test_batch_size,
            'num_workers': self.num_workers,
            'pin_memory': self.pin_memory,
            'augmentation': self.augmentation,
            'h_flip_prob': self.h_flip_prob,
            'v_flip_prob': self.v_flip_prob,
            'rotation_range': self.rotation_range,
            'scale_range': list(self.scale_range),
            'brightness_limit': self.brightness_limit,
            'contrast_limit': self.contrast_limit,
            'normalize': self.normalize,
            'mean': self.mean,
            'std': self.std,
            'val_split': self.val_split,
            'test_split': self.test_split,
            'random_seed': self.random_seed,
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'DataConfig':
        """Create a DataConfig from a dictionary."""
        config = cls()
        for key, value in config_dict.items():
            if hasattr(config, key):
                if key == 'scale_range' and value is not None:
                    setattr(config, key, tuple(value))
                else:
                    setattr(config, key, value)
        return config


@dataclass
class TrainingConfig:
    """Configuration for model training."""
    # Training parameters
    epochs: int = 100  # Number of training epochs
    learning_rate: float = 1e-4  # Learning rate
    weight_decay: float = 1e-4  # Weight decay for optimizer
    warmup_epochs: int = 5  # Number of warmup epochs for learning rate scheduling
    label_smoothing: float = 0.1  # Label smoothing coefficient
    
    # Optimization
    optimizer: str = 'adamw'  # Optimizer to use (adamw, sgd, etc.)
    momentum: float = 0.9  # Momentum for SGD optimizer
    nesterov: bool = True  # Whether to use Nesterov momentum
    
    # Learning rate scheduling
    lr_scheduler: str = 'cosine'  # Learning rate scheduler (cosine, step, plateau, etc.)
    lr_decay: float = 0.1  # Learning rate decay factor
    lr_patience: int = 10  # Patience for ReduceLROnPlateau
    lr_min: float = 1e-6  # Minimum learning rate
    
    # Gradient clipping
    clip_grad_norm: Optional[float] = 1.0  # Maximum gradient norm for clipping
    
    # Mixed precision training
    mixed_precision: bool = True  # Whether to use mixed precision training
    
    # Checkpointing
    save_dir: str = 'checkpoints'  # Directory to save model checkpoints
    save_freq: int = 1  # Frequency (in epochs) to save checkpoints
    save_best_only: bool = True  # Whether to only save the best model
    monitor: str = 'val_loss'  # Metric to monitor for saving the best model
    mode: str = 'min'  # Whether to minimize or maximize the monitored metric
    
    # Early stopping
    early_stopping: bool = True  # Whether to use early stopping
    patience: int = 20  # Patience for early stopping
    
    # Logging
    log_dir: str = 'logs'  # Directory to save logs
    log_freq: int = 10  # Logging frequency (in steps)
    
    # Distributed training
    distributed: bool = False  # Whether to use distributed training
    local_rank: int = -1  # Local rank for distributed training
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert the config to a dictionary."""
        return {
            'epochs': self.epochs,
            'learning_rate': self.learning_rate,
            'weight_decay': self.weight_decay,
            'warmup_epochs': self.warmup_epochs,
            'label_smoothing': self.label_smoothing,
            'optimizer': self.optimizer,
            'momentum': self.momentum,
            'nesterov': self.nesterov,
            'lr_scheduler': self.lr_scheduler,
            'lr_decay': self.lr_decay,
            'lr_patience': self.lr_patience,
            'lr_min': self.lr_min,
            'clip_grad_norm': self.clip_grad_norm,
            'mixed_precision': self.mixed_precision,
            'save_dir': self.save_dir,
            'save_freq': self.save_freq,
            'save_best_only': self.save_best_only,
            'monitor': self.monitor,
            'mode': self.mode,
            'early_stopping': self.early_stopping,
            'patience': self.patience,
            'log_dir': self.log_dir,
            'log_freq': self.log_freq,
            'distributed': self.distributed,
            'local_rank': self.local_rank,
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'TrainingConfig':
        """Create a TrainingConfig from a dictionary."""
        config = cls()
        for key, value in config_dict.items():
            if hasattr(config, key):
                setattr(config, key, value)
        return config


@dataclass
class EvalConfig:
    """Configuration for model evaluation."""
    batch_size: int = 64  # Batch size for evaluation
    num_workers: int = 4  # Number of workers for data loading
    metrics: List[str] = field(default_factory=lambda: ['accuracy', 'precision', 'recall', 'f1', 'confusion_matrix'])  # Metrics to compute
    save_dir: str = 'evaluations'  # Directory to save evaluation results
    save_predictions: bool = True  # Whether to save model predictions
    save_attention_maps: bool = True  # Whether to save attention maps
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert the config to a dictionary."""
        return {
            'batch_size': self.batch_size,
            'num_workers': self.num_workers,
            'metrics': self.metrics,
            'save_dir': self.save_dir,
            'save_predictions': self.save_predictions,
            'save_attention_maps': self.save_attention_maps,
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'EvalConfig':
        """Create an EvalConfig from a dictionary."""
        config = cls()
        for key, value in config_dict.items():
            if hasattr(config, key):
                setattr(config, key, value)
        return config


@dataclass
class Config:
    """Main configuration class that holds all configurations."""
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    
    # Project metadata
    project_name: str = 'CropGuard-HSViT'
    experiment_name: str = 'baseline'
    description: str = 'Hyperspectral Vision Transformer for Crop Monitoring'
    tags: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert the config to a dictionary."""
        return {
            'project_name': self.project_name,
            'experiment_name': self.experiment_name,
            'description': self.description,
            'tags': self.tags,
            'model': self.model.to_dict(),
            'data': self.data.to_dict(),
            'training': self.training.to_dict(),
            'evaluation': self.evaluation.to_dict(),
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'Config':
        """Create a Config from a dictionary."""
        config = cls()
        for key, value in config_dict.items():
            if hasattr(config, key):
                if key == 'model':
                    config.model = ModelConfig.from_dict(value)
                elif key == 'data':
                    config.data = DataConfig.from_dict(value)
                elif key == 'training':
                    config.training = TrainingConfig.from_dict(value)
                elif key == 'evaluation':
                    config.evaluation = EvalConfig.from_dict(value)
                else:
                    setattr(config, key, value)
        return config
    
    def save(self, file_path: str) -> None:
        """Save the configuration to a JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        with open(file_path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, file_path: str) -> 'Config':
        """Load a configuration from a JSON file."""
        with open(file_path, 'r') as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)
    
    def update_from_dict(self, config_dict: Dict[str, Any]) -> None:
        """Update the configuration from a dictionary."""
        for key, value in config_dict.items():
            if hasattr(self, key):
                if key == 'model':
                    self.model = ModelConfig.from_dict(value)
                elif key == 'data':
                    self.data = DataConfig.from_dict(value)
                elif key == 'training':
                    self.training = TrainingConfig.from_dict(value)
                elif key == 'evaluation':
                    self.evaluation = EvalConfig.from_dict(value)
                else:
                    setattr(self, key, value)
            else:
                print(f"Warning: Unknown config key '{key}'")
