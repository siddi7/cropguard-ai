import numpy as np
import torch
import torch.nn.functional as F
from typing import Tuple, List, Optional, Union, Dict, Any
import cv2
import rasterio
from skimage import exposure
from scipy import ndimage
import albumentations as A
from albumentations.pytorch import ToTensorV2

class HyperspectralPreprocessor:
    """
    A utility class for preprocessing hyperspectral images.
    Handles loading, normalization, augmentation, and patch extraction.
    """
    
    def __init__(
        self,
        bands: Optional[List[int]] = None,
        target_size: Tuple[int, int] = (128, 128),
        patch_size: int = 32,
        normalize: bool = True,
        augmentation: bool = False,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        Initialize the hyperspectral preprocessor.
        
        Args:
            bands: List of band indices to use. If None, use all bands.
            target_size: Target size for resizing images (height, width).
            patch_size: Size of patches to extract (square).
            normalize: Whether to normalize the data.
            augmentation: Whether to apply data augmentation.
            device: Device to use for tensor operations.
        """
        self.bands = bands
        self.target_size = target_size
        self.patch_size = patch_size
        self.normalize = normalize
        self.augmentation = augmentation
        self.device = device
        
        # Define augmentation pipeline
        if self.augmentation:
            self.augmentation_pipeline = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.ShiftScaleRotate(
                    shift_limit=0.0625,
                    scale_limit=0.1,
                    rotate_limit=45,
                    p=0.5,
                    border_mode=cv2.BORDER_REFLECT_101
                ),
                A.OneOf([
                    A.GaussianBlur(p=0.3),
                    A.GlassBlur(p=0.3),
                    A.MotionBlur(p=0.3),
                ], p=0.3),
                A.OneOf([
                    A.RandomBrightnessContrast(p=0.5),
                    A.RandomGamma(p=0.5),
                ], p=0.3),
                A.CoarseDropout(
                    max_holes=8,
                    max_height=8,
                    max_width=8,
                    min_holes=1,
                    min_height=4,
                    min_width=4,
                    p=0.2
                ),
            ])
    
    @staticmethod
    def load_hsi(
        file_path: str, 
        bands: Optional[List[int]] = None
    ) -> np.ndarray:
        """
        Load a hyperspectral image from a file.
        
        Args:
            file_path: Path to the hyperspectral image file.
            bands: List of band indices to load. If None, load all bands.
            
        Returns:
            np.ndarray: Loaded hyperspectral image with shape (H, W, C).
        """
        with rasterio.open(file_path) as src:
            if bands is None:
                # Load all bands if no specific bands are specified
                img = src.read()  # (C, H, W)
            else:
                # Load only the specified bands (1-based indexing in rasterio)
                img = src.read([b + 1 for b in bands])  # (C, H, W)
            
            # Convert to (H, W, C) format
            img = np.transpose(img, (1, 2, 0))
            
            # Handle no-data values
            if src.nodata is not None:
                img[img == src.nodata] = 0
                
            return img.astype(np.float32)
    
    def preprocess(
        self, 
        img: np.ndarray, 
        mask: Optional[np.ndarray] = None
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Preprocess a hyperspectral image.
        
        Args:
            img: Input hyperspectral image (H, W, C).
            mask: Optional mask for the image (H, W).
            
        Returns:
            Preprocessed image tensor, and mask tensor if provided.
        """
        # Select bands if specified
        if self.bands is not None:
            img = img[..., self.bands]
        
        # Apply histogram equalization to each band
        img = self._apply_histogram_equalization(img)
        
        # Apply augmentation if enabled
        if self.augmentation and mask is not None:
            augmented = self.augmentation_pipeline(
                image=img,
                mask=mask
            )
            img = augmented['image']
            mask = augmented['mask']
        
        # Resize if needed
        if (img.shape[0], img.shape[1]) != self.target_size:
            img = self._resize_image(img)
            if mask is not None:
                mask = self._resize_mask(mask)
        
        # Normalize if enabled
        if self.normalize:
            img = self._normalize_image(img)
        
        # Convert to tensor
        img_tensor = torch.from_numpy(img).permute(2, 0, 1).float()  # (C, H, W)
        
        if mask is not None:
            mask_tensor = torch.from_numpy(mask).long()  # (H, W)
            return img_tensor, mask_tensor
        
        return img_tensor
    
    def extract_patches(
        self, 
        img: torch.Tensor,
        stride: Optional[int] = None
    ) -> torch.Tensor:
        """
        Extract patches from a hyperspectral image.
        
        Args:
            img: Input image tensor (C, H, W).
            stride: Stride for patch extraction. If None, use patch_size (no overlap).
            
        Returns:
            Tensor of patches (N, C, patch_size, patch_size).
        """
        if stride is None:
            stride = self.patch_size
            
        # Unfold the image into patches
        patches = img.unfold(1, self.patch_size, stride).unfold(2, self.patch_size, stride)
        
        # Reshape to (N, C, patch_size, patch_size)
        C = img.size(0)
        patches = patches.permute(1, 2, 0, 3, 4).reshape(-1, C, self.patch_size, self.patch_size)
        
        return patches
    
    def _apply_histogram_equalization(self, img: np.ndarray) -> np.ndarray:
        """Apply contrast limited adaptive histogram equalization to each band."""
        result = np.zeros_like(img)
        for i in range(img.shape[2]):
            band = img[..., i]
            # Skip if the band is constant
            if np.min(band) == np.max(band):
                result[..., i] = band
                continue
                
            # Apply CLAHE
            band_normalized = (band - np.min(band)) / (np.max(band) - np.min(band))
            band_8bit = (band_normalized * 255).astype(np.uint8)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            equalized = clahe.apply(band_8bit)
            result[..., i] = equalized.astype(np.float32) / 255.0
            
        return result
    
    def _resize_image(self, img: np.ndarray) -> np.ndarray:
        """Resize image to target size."""
        # Use OpenCV for resizing
        resized = np.zeros((*self.target_size, img.shape[2]), dtype=img.dtype)
        for i in range(img.shape[2]):
            band = img[..., i]
            resized[..., i] = cv2.resize(
                band, 
                (self.target_size[1], self.target_size[0]), 
                interpolation=cv2.INTER_CUBIC
            )
        return resized
    
    def _resize_mask(self, mask: np.ndarray) -> np.ndarray:
        """Resize mask to target size using nearest neighbor interpolation."""
        return cv2.resize(
            mask, 
            (self.target_size[1], self.target_size[0]), 
            interpolation=cv2.INTER_NEAREST
        )
    
    @staticmethod
    def _normalize_image(img: np.ndarray) -> np.ndarray:
        """Normalize image to [0, 1] range."""
        img_min = np.min(img, axis=(0, 1), keepdims=True)
        img_max = np.max(img, axis=(0, 1), keepdims=True)
        return (img - img_min) / (img_max - img_min + 1e-10)
    
    @staticmethod
    def denormalize_image(
        img: torch.Tensor, 
        mean: List[float], 
        std: List[float]
    ) -> torch.Tensor:
        """
        Denormalize an image using mean and std.
        
        Args:
            img: Normalized image tensor (C, H, W).
            mean: List of means for each channel.
            std: List of standard deviations for each channel.
            
        Returns:
            Denormalized image tensor.
        """
        mean = torch.tensor(mean, device=img.device).view(-1, 1, 1)
        std = torch.tensor(std, device=img.device).view(-1, 1, 1)
        return img * std + mean
