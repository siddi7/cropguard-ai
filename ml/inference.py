import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import rasterio
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import argparse
import json

from ml.models.hsvit import HSViT
from ml.utils.preprocessing import HyperspectralPreprocessor

class HSViTInference:
    """
    Class for performing inference with a trained HSViT model.
    """
    
    def __init__(
        self,
        checkpoint_path: str,
        config_path: Optional[str] = None,
        device: Optional[torch.device] = None,
    ):
        """
        Initialize the inference pipeline.
        
        Args:
            checkpoint_path: Path to the trained model checkpoint.
            config_path: Path to the model configuration file.
            device: Device to run inference on (e.g., 'cuda' or 'cpu').
        """
        self.checkpoint_path = checkpoint_path
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model configuration
        self.config = self._load_config(config_path) if config_path else {}
        
        # Initialize model
        self.model = self._load_model()
        self.model.eval()
        
        # Initialize preprocessor
        self.preprocessor = HyperspectralPreprocessor(
            bands=self.config.get('bands'),
            target_size=self.config.get('img_size', (128, 128)),
            normalize=True,
            augmentation=False
        )
        
        # Class names (can be customized)
        self.class_names = self.config.get('class_names', [f'class_{i}' for i in range(self.config.get('num_classes', 10))])
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load model configuration from a JSON file."""
        with open(config_path, 'r') as f:
            return json.load(f)
    
    def _load_model(self) -> torch.nn.Module:
        """Load the trained model from checkpoint."""
        # Load checkpoint
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        
        # Extract model state and hyperparameters
        if 'state_dict' in checkpoint:
            # PyTorch Lightning checkpoint
            state_dict = checkpoint['state_dict']
            # Remove 'model.' prefix from state dict keys if present
            state_dict = {k.replace('model.', ''): v for k, v in state_dict.items()}
            hparams = checkpoint.get('hyper_parameters', {})
        else:
            # Regular PyTorch checkpoint
            state_dict = checkpoint
            hparams = {}
        
        # Update config with hyperparameters
        self.config.update(hparams)
        
        # Initialize model
        model = HSViT(
            in_channels=self.config.get('in_channels', 200),
            img_size=tuple(self.config.get('img_size', (128, 128))),
            patch_size=tuple(self.config.get('patch_size', (16, 16))),
            embed_dim=self.config.get('embed_dim', 768),
            depth=self.config.get('depth', 12),
            num_heads=self.config.get('num_heads', 12),
            mlp_ratio=self.config.get('mlp_ratio', 4.0),
            drop_rate=self.config.get('drop_rate', 0.1),
            num_classes=self.config.get('num_classes', 10)
        )
        
        # Load state dict
        model.load_state_dict(state_dict)
        model = model.to(self.device)
        
        return model
    
    def preprocess_image(self, image_path: str) -> torch.Tensor:
        """
        Preprocess an image for inference.
        
        Args:
            image_path: Path to the input image file.
            
        Returns:
            Preprocessed image tensor.
        """
        # Load image
        img = self.preprocessor.load_hsi(image_path, self.config.get('bands'))
        
        # Preprocess
        img_tensor = self.preprocessor.preprocess(img)
        
        # Add batch dimension
        img_tensor = img_tensor.unsqueeze(0).to(self.device)
        
        return img_tensor
    
    def predict(
        self, 
        image_path: str,
        return_probabilities: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Make predictions on an input image.
        
        Args:
            image_path: Path to the input image file.
            return_probabilities: Whether to return class probabilities.
            
        Returns:
            Predicted class indices (and optionally class probabilities).
        """
        # Preprocess image
        img_tensor = self.preprocess_image(image_path)
        
        # Make prediction
        with torch.no_grad():
            logits = self.model(img_tensor)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
        
        if return_probabilities:
            return preds.cpu(), probs.cpu()
        return preds.cpu()
    
    def predict_batch(
        self, 
        image_paths: List[str],
        batch_size: int = 8,
        return_probabilities: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Make predictions on a batch of input images.
        
        Args:
            image_paths: List of paths to input image files.
            batch_size: Batch size for inference.
            return_probabilities: Whether to return class probabilities.
            
        Returns:
            Predicted class indices (and optionally class probabilities).
        """
        all_preds = []
        all_probs = []
        
        # Process images in batches
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i + batch_size]
            
            # Preprocess batch
            batch_tensors = []
            for path in batch_paths:
                img_tensor = self.preprocess_image(path)
                batch_tensors.append(img_tensor)
            
            batch_tensor = torch.cat(batch_tensors, dim=0)
            
            # Make predictions
            with torch.no_grad():
                logits = self.model(batch_tensor)
                probs = torch.softmax(logits, dim=1)
                preds = torch.argmax(probs, dim=1)
                
                all_preds.append(preds.cpu())
                if return_probabilities:
                    all_probs.append(probs.cpu())
        
        # Concatenate results
        all_preds = torch.cat(all_preds, dim=0)
        
        if return_probabilities:
            all_probs = torch.cat(all_probs, dim=0)
            return all_preds, all_probs
        return all_preds
    
    def visualize_prediction(
        self, 
        image_path: str,
        output_path: Optional[str] = None,
        show: bool = True,
        cmap: str = 'viridis'
    ) -> None:
        """
        Visualize the model's prediction on an input image.
        
        Args:
            image_path: Path to the input image file.
            output_path: Path to save the visualization. If None, the image is not saved.
            show: Whether to display the visualization.
            cmap: Colormap for the prediction mask.
        """
        # Make prediction
        preds, probs = self.predict(image_path, return_probabilities=True)
        pred = preds[0]  # Remove batch dimension
        prob = probs[0].max().item()  # Confidence score
        
        # Load and preprocess the image for visualization
        img = self.preprocessor.load_hsi(image_path, self.config.get('bands'))
        
        # Create RGB visualization (using first 3 bands or specific bands for RGB)
        if img.shape[-1] >= 3:
            rgb_bands = self.config.get('rgb_bands', [0, 1, 2])
            rgb_img = img[..., rgb_bands]
            # Normalize to [0, 1]
            rgb_img = (rgb_img - rgb_img.min()) / (rgb_img.max() - rgb_img.min() + 1e-10)
        else:
            # If not enough bands, use grayscale
            rgb_img = img[..., 0]
            rgb_img = (rgb_img - rgb_img.min()) / (rgb_img.max() - rgb_img.min() + 1e-10)
            rgb_img = np.stack([rgb_img] * 3, axis=-1)
        
        # Create figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))
        
        # Plot RGB image
        ax1.imshow(rgb_img)
        ax1.set_title('Input Image')
        ax1.axis('off')
        
        # Plot prediction
        pred_mask = pred.numpy().squeeze()
        im = ax2.imshow(pred_mask, cmap=cmap, vmin=0, vmax=len(self.class_names)-1)
        ax2.set_title(f'Prediction: {self.class_names[pred.item()]} ({prob:.2f})')
        ax2.axis('off')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax2, ticks=range(len(self.class_names)))
        cbar.ax.set_yticklabels(self.class_names)
        
        plt.tight_layout()
        
        # Save figure if output path is provided
        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            plt.savefig(output_path, bbox_inches='tight', dpi=300)
        
        # Show figure if requested
        if show:
            plt.show()
        else:
            plt.close()


def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Run inference with a trained HSViT model')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to the model checkpoint')
    parser.add_argument('--config', type=str, help='Path to the model configuration file')
    parser.add_argument('--image', type=str, help='Path to a single image file')
    parser.add_argument('--image-dir', type=str, help='Path to a directory containing images')
    parser.add_argument('--output-dir', type=str, default='outputs', help='Directory to save output visualizations')
    parser.add_argument('--batch-size', type=int, default=8, help='Batch size for inference')
    parser.add_argument('--device', type=str, choices=['cuda', 'cpu'], help='Device to run inference on')
    parser.add_argument('--show', action='store_true', help='Show the visualization')
    parser.add_argument('--save', action='store_true', help='Save the visualization')
    
    args = parser.parse_args()
    
    # Initialize the inference pipeline
    device = torch.device(args.device) if args.device else None
    inference = HSViTInference(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        device=device
    )
    
    # Process single image
    if args.image:
        print(f"Processing image: {args.image}")
        output_path = os.path.join(args.output_dir, os.path.basename(args.image)) if args.save else None
        inference.visualize_prediction(
            image_path=args.image,
            output_path=output_path,
            show=args.show
        )
    
    # Process directory of images
    elif args.image_dir:
        image_extensions = ['.tif', '.tiff', '.npy', '.npz']
        image_paths = []
        
        # Find all image files in the directory
        for ext in image_extensions:
            image_paths.extend(list(Path(args.image_dir).glob(f'*{ext}')))
        
        print(f"Found {len(image_paths)} images in {args.image_dir}")
        
        # Create output directory
        if args.save:
            os.makedirs(args.output_dir, exist_ok=True)
        
        # Process images
        for i, image_path in enumerate(image_paths):
            print(f"Processing {i+1}/{len(image_paths)}: {image_path.name}")
            output_path = os.path.join(args.output_dir, f"pred_{image_path.stem}.png") if args.save else None
            
            try:
                inference.visualize_prediction(
                    image_path=str(image_path),
                    output_path=output_path,
                    show=args.show
                )
            except Exception as e:
                print(f"Error processing {image_path}: {str(e)}")
                continue
    else:
        print("Please provide either --image or --image-dir argument")


if __name__ == "__main__":
    main()
