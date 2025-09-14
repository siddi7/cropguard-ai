import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Union, Any
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, cohen_kappa_score,
    average_precision_score, roc_auc_score, roc_curve, auc,
    precision_recall_curve, fbeta_score, jaccard_score, hamming_loss
)
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path
import json
import os

from ml.config.hsvit_config import Config


class MetricTracker:
    """Class to track metrics during training and evaluation."""
    
    def __init__(self, *keys: str, writer=None):
        """
        Initialize the metric tracker.
        
        Args:
            *keys: Names of the metrics to track
            writer: Optional SummaryWriter for logging to TensorBoard
        """
        self.writer = writer
        self.metrics = {}
        self.reset()
        
        # Register metrics
        for key in keys:
            self.add_metric(key)
    
    def add_metric(self, name: str):
        """Add a new metric to track."""
        self.metrics[name] = {'values': [], 'running_total': 0.0, 'count': 0}
    
    def reset(self):
        """Reset all tracked metrics."""
        for key in self.metrics:
            self.metrics[key] = {'values': [], 'running_total': 0.0, 'count': 0}
    
    def update(self, key: str, value: float, n: int = 1):
        """
        Update a metric with a new value.
        
        Args:
            key: Name of the metric
            value: Value to add
            n: Number of samples this value represents (for averaging)
        """
        if key not in self.metrics:
            self.add_metric(key)
            
        self.metrics[key]['running_total'] += value * n
        self.metrics[key]['count'] += n
        self.metrics[key]['values'].append(value)
    
    def avg(self, key: str) -> float:
        """Get the average value of a metric."""
        if key not in self.metrics or self.metrics[key]['count'] == 0:
            return 0.0
        return self.metrics[key]['running_total'] / self.metrics[key]['count']
    
    def result(self) -> Dict[str, float]:
        """Get the current results for all metrics."""
        return {key: self.avg(key) for key in self.metrics}
    
    def log_to_tensorboard(self, step: int, prefix: str = ''):
        """
        Log metrics to TensorBoard.
        
        Args:
            step: Current step/epoch
            prefix: Optional prefix for metric names
        """
        if self.writer is None:
            return
            
        for key in self.metrics:
            avg = self.avg(key)
            self.writer.add_scalar(f"{prefix}{key}", avg, step)
    
    def get_metric_history(self, key: str) -> List[float]:
        """Get the history of values for a specific metric."""
        if key in self.metrics:
            return self.metrics[key]['values']
        return []


class ClassificationEvaluator:
    """Class for evaluating classification models."""
    
    def __init__(
        self,
        num_classes: int,
        class_names: Optional[List[str]] = None,
        config: Optional[Config] = None
    ):
        """
        Initialize the evaluator.
        
        Args:
            num_classes: Number of classes
            class_names: List of class names
            config: Optional configuration object
        """
        self.num_classes = num_classes
        self.class_names = class_names or [f'class_{i}' for i in range(num_classes)]
        self.config = config or Config()
        
        # Initialize metrics
        self.metrics = MetricTracker(
            'loss', 'accuracy', 'precision', 'recall', 'f1', 'kappa'
        )
        
        # Store predictions and targets for later analysis
        self.all_preds = []
        self.all_targets = []
        self.all_probs = []
    
    def reset(self):
        """Reset the evaluator state."""
        self.metrics.reset()
        self.all_preds = []
        self.all_targets = []
        self.all_probs = []
    
    def update(
        self,
        outputs: torch.Tensor,
        targets: torch.Tensor,
        loss: Optional[float] = None
    ) -> Dict[str, float]:
        """
        Update the evaluator with a batch of predictions.
        
        Args:
            outputs: Model outputs (logits)
            targets: Ground truth labels
            loss: Optional loss value
            
        Returns:
            Dictionary of computed metrics
        """
        # Convert to numpy
        if isinstance(outputs, torch.Tensor):
            outputs = outputs.detach().cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.detach().cpu().numpy()
        
        # Get predictions and probabilities
        probs = np.exp(outputs) / np.sum(np.exp(outputs), axis=1, keepdims=True)
        preds = np.argmax(probs, axis=1)
        
        # Store for later analysis
        self.all_preds.extend(preds.tolist())
        self.all_targets.extend(targets.tolist())
        self.all_probs.extend(probs.tolist())
        
        # Compute metrics
        metrics = self._compute_metrics(preds, targets, probs, loss)
        
        # Update metrics tracker
        batch_size = targets.shape[0]
        self.metrics.update('loss', metrics.get('loss', 0.0), batch_size)
        self.metrics.update('accuracy', metrics['accuracy'], batch_size)
        self.metrics.update('precision', metrics['precision'], batch_size)
        self.metrics.update('recall', metrics['recall'], batch_size)
        self.metrics.update('f1', metrics['f1'], batch_size)
        self.metrics.update('kappa', metrics['kappa'], batch_size)
        
        return metrics
    
    def _compute_metrics(
        self,
        preds: np.ndarray,
        targets: np.ndarray,
        probs: Optional[np.ndarray] = None,
        loss: Optional[float] = None
    ) -> Dict[str, float]:
        """
        Compute classification metrics.
        
        Args:
            preds: Predicted class indices
            targets: Ground truth class indices
            probs: Predicted class probabilities
            loss: Optional loss value
            
        Returns:
            Dictionary of metrics
        """
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = accuracy_score(targets, preds)
        metrics['precision'] = precision_score(targets, preds, average='weighted', zero_division=0)
        metrics['recall'] = recall_score(targets, preds, average='weighted', zero_division=0)
        metrics['f1'] = f1_score(targets, preds, average='weighted', zero_division=0)
        metrics['kappa'] = cohen_kappa_score(targets, preds)
        
        # Multiclass metrics
        if self.num_classes > 2:
            metrics.update(self._compute_multiclass_metrics(targets, preds, probs))
        
        # Add loss if provided
        if loss is not None:
            metrics['loss'] = loss
        
        return metrics
    
    def _compute_multiclass_metrics(
        self,
        targets: np.ndarray,
        preds: np.ndarray,
        probs: np.ndarray
    ) -> Dict[str, float]:
        """Compute metrics specific to multiclass classification."""
        metrics = {}
        
        # Per-class metrics
        precision = precision_score(targets, preds, average=None, zero_division=0)
        recall = recall_score(targets, preds, average=None, zero_division=0)
        f1 = f1_score(targets, preds, average=None, zero_division=0)
        
        for i in range(self.num_classes):
            metrics[f'precision_{self.class_names[i]}'] = precision[i]
            metrics[f'recall_{self.class_names[i]}'] = recall[i]
            metrics[f'f1_{self.class_names[i]}'] = f1[i]
        
        # ROC AUC (one-vs-rest)
        if len(np.unique(targets)) > 1:  # Check if we have at least two classes
            try:
                metrics['roc_auc_ovr'] = roc_auc_score(
                    np.eye(self.num_classes)[targets], probs, multi_class='ovr'
                )
            except ValueError:
                pass
        
        # Average precision (area under precision-recall curve)
        metrics['avg_precision'] = average_precision_score(
            np.eye(self.num_classes)[targets], probs
        )
        
        return metrics
    
    def get_confusion_matrix(self) -> np.ndarray:
        """Compute and return the confusion matrix."""
        if not self.all_preds or not self.all_targets:
            return np.zeros((self.num_classes, self.num_classes))
        
        return confusion_matrix(self.all_targets, self.all_preds)
    
    def get_classification_report(self) -> str:
        """Generate a classification report."""
        if not self.all_preds or not self.all_targets:
            return "No predictions available for classification report."
        
        return classification_report(
            self.all_targets,
            self.all_preds,
            target_names=self.class_names,
            digits=4
        )
    
    def plot_confusion_matrix(
        self,
        save_path: Optional[str] = None,
        normalize: bool = True,
        cmap: str = 'Blues',
        figsize: Tuple[int, int] = (10, 8)
    ) -> plt.Figure:
        """
        Plot the confusion matrix.
        
        Args:
            save_path: Path to save the figure (optional)
            normalize: Whether to normalize the confusion matrix
            cmap: Colormap for the plot
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        cm = self.get_confusion_matrix()
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            title = 'Normalized Confusion Matrix'
        else:
            title = 'Confusion Matrix'
        
        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(
            cm,
            annot=True,
            fmt='.2f' if normalize else 'd',
            cmap=cmap,
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            ax=ax
        )
        
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
        ax.set_title(title)
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
        
        return fig
    
    def plot_roc_curve(
        self,
        save_path: Optional[str] = None,
        figsize: Tuple[int, int] = (8, 6)
    ) -> Optional[plt.Figure]:
        """
        Plot ROC curves for each class (one-vs-rest).
        
        Args:
            save_path: Path to save the figure (optional)
            figsize: Figure size
            
        Returns:
            Matplotlib figure if plot was created, else None
        """
        if not self.all_probs or not self.all_targets or self.num_classes < 2:
            return None
        
        # Convert to one-hot encoding
        y_true = np.eye(self.num_classes)[self.all_targets]
        y_score = np.array(self.all_probs)
        
        # Compute ROC curve and ROC area for each class
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        
        for i in range(self.num_classes):
            fpr[i], tpr[i], _ = roc_curve(y_true[:, i], y_score[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        
        # Compute micro-average ROC curve and ROC area
        fpr["micro"], tpr["micro"], _ = roc_curve(y_true.ravel(), y_score.ravel())
        roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
        
        # Plot ROC curves
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot each class
        for i in range(self.num_classes):
            ax.plot(
                fpr[i], tpr[i],
                lw=2,
                label=f'ROC curve of class {self.class_names[i]} (AUC = {roc_auc[i]:.2f})'
            )
        
        # Plot micro-average ROC curve
        ax.plot(
            fpr["micro"], tpr["micro"],
            label=f'micro-average ROC curve (AUC = {roc_auc["micro"]:.2f})',
            color='deeppink',
            linestyle=':',
            linewidth=4
        )
        
        # Plot random guessing line
        ax.plot([0, 1], [0, 1], 'k--', lw=2)
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('Receiver Operating Characteristic (ROC) Curves')
        ax.legend(loc="lower right")
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
        
        return fig
    
    def save_results(
        self,
        output_dir: str,
        prefix: str = '',
        save_plots: bool = True,
        save_predictions: bool = True
    ) -> Dict[str, Any]:
        """
        Save evaluation results to disk.
        
        Args:
            output_dir: Directory to save results
            prefix: Optional prefix for filenames
            save_plots: Whether to save plots
            save_predictions: Whether to save predictions
            
        Returns:
            Dictionary containing all results
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Prepare results dictionary
        results = {
            'metrics': self.metrics.result(),
            'classification_report': self.get_classification_report(),
            'confusion_matrix': self.get_confusion_matrix().tolist(),
            'predictions': {
                'targets': self.all_targets,
                'preds': self.all_preds,
                'probs': self.all_probs,
                'class_names': self.class_names
            }
        }
        
        # Save metrics to JSON
        metrics_path = os.path.join(output_dir, f'{prefix}metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(results['metrics'], f, indent=2)
        
        # Save classification report to text file
        report_path = os.path.join(output_dir, f'{prefix}classification_report.txt')
        with open(report_path, 'w') as f:
            f.write(results['classification_report'])
        
        # Save plots
        if save_plots and self.all_preds and self.all_targets:
            # Confusion matrix
            cm_path = os.path.join(output_dir, f'{prefix}confusion_matrix.png')
            self.plot_confusion_matrix(save_path=cm_path)
            
            # ROC curve (for binary and multiclass)
            if self.num_classes >= 2:
                roc_path = os.path.join(output_dir, f'{prefix}roc_curves.png')
                self.plot_roc_curve(save_path=roc_path)
        
        # Save predictions if requested
        if save_predictions and self.all_preds and self.all_targets:
            preds_path = os.path.join(output_dir, f'{prefix}predictions.csv')
            df = pd.DataFrame({
                'target': self.all_targets,
                'prediction': self.all_preds,
                **{f'prob_{i}': p for i, p in enumerate(np.array(self.all_probs).T)}
            })
            df.to_csv(preds_path, index=False)
        
        return results
    
    def log_to_tensorboard(self, writer, global_step: int, prefix: str = ''):
        """
        Log metrics to TensorBoard.
        
        Args:
            writer: TensorBoard SummaryWriter
            global_step: Current step/epoch
            prefix: Optional prefix for metric names
        """
        if writer is None:
            return
        
        # Log scalar metrics
        for metric_name, value in self.metrics.result().items():
            writer.add_scalar(f'{prefix}{metric_name}', value, global_step)
        
        # Log confusion matrix as an image
        if self.all_preds and self.all_targets:
            cm = self.get_confusion_matrix()
            
            # Normalize the confusion matrix
            cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            
            # Create figure
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(
                cm_norm,
                annot=True,
                fmt='.2f',
                cmap='Blues',
                xticklabels=self.class_names,
                yticklabels=self.class_names,
                ax=ax
            )
            ax.set_xlabel('Predicted Label')
            ax.set_ylabel('True Label')
            ax.set_title('Normalized Confusion Matrix')
            plt.tight_layout()
            
            # Add figure to TensorBoard
            writer.add_figure(f'{prefix}confusion_matrix', fig, global_step)
            plt.close(fig)


def evaluate_model(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    config: Optional[Config] = None,
    class_names: Optional[List[str]] = None
) -> ClassificationEvaluator:
    """
    Evaluate a model on a given dataset.
    
    Args:
        model: PyTorch model to evaluate
        dataloader: DataLoader for the evaluation dataset
        device: Device to run evaluation on
        config: Optional configuration object
        class_names: Optional list of class names
        
    Returns:
        ClassificationEvaluator with evaluation results
    """
    model.eval()
    
    # Initialize evaluator
    num_classes = len(dataloader.dataset.classes) if hasattr(dataloader.dataset, 'classes') else 10
    evaluator = ClassificationEvaluator(
        num_classes=num_classes,
        class_names=class_names,
        config=config
    )
    
    # Run evaluation
    with torch.no_grad():
        for batch in dataloader:
            # Move data to device
            inputs = batch['image'].to(device)
            targets = batch['mask'].to(device)
            
            # Forward pass
            outputs = model(inputs)
            
            # Compute loss if available
            loss = None
            if 'loss' in batch:
                loss = batch['loss'].item()
            
            # Update metrics
            evaluator.update(outputs, targets, loss)
    
    return evaluator
