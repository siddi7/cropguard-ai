import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from typing import List, Tuple, Optional, Dict, Union
import rasterio
from pathlib import Path


class HyperspectralVisualizer:
    """
    A utility class for visualizing hyperspectral image data.
    """
    
    @staticmethod
    def plot_rgb(
        hsi_data: np.ndarray,
        bands: Tuple[int, int, int] = (29, 19, 9),  # Common RGB bands for false color
        figsize: Tuple[int, int] = (10, 10),
        title: str = 'RGB Composite',
        save_path: Optional[str] = None,
        dpi: int = 300,
        show: bool = True
    ) -> None:
        """
        Plot an RGB composite from a hyperspectral image.
        
        Args:
            hsi_data: Hyperspectral data cube with shape (H, W, C)
            bands: Tuple of (R, G, B) band indices
            figsize: Figure size
            title: Plot title
            save_path: Path to save the figure
            dpi: DPI for saving the figure
            show: Whether to display the plot
        """
        r, g, b = bands
        rgb_img = hsi_data[..., [r, g, b]]
        
        # Normalize each channel independently
        rgb_img = (rgb_img - rgb_img.min(axis=(0, 1), keepdims=True)) / \
                 (rgb_img.max(axis=(0, 1), keepdims=True) - rgb_img.min(axis=(0, 1), keepdims=True) + 1e-10)
        
        plt.figure(figsize=figsize)
        plt.imshow(rgb_img)
        plt.title(title)
        plt.axis('off')
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, bbox_inches='tight', dpi=dpi, pad_inches=0.1)
        
        if show:
            plt.show()
        else:
            plt.close()
    
    @staticmethod
    def plot_spectral_profile(
        hsi_data: np.ndarray,
        points: List[Tuple[int, int]] = None,
        wavelengths: Optional[np.ndarray] = None,
        figsize: Tuple[int, int] = (12, 6),
        title: str = 'Spectral Profile',
        xlabel: str = 'Wavelength (nm)',
        ylabel: str = 'Reflectance',
        save_path: Optional[str] = None,
        dpi: int = 300,
        show: bool = True
    ) -> None:
        """
        Plot spectral profiles for given points in a hyperspectral image.
        
        Args:
            hsi_data: Hyperspectral data cube with shape (H, W, C)
            points: List of (row, col) tuples to extract spectra from
            wavelengths: Array of wavelength values for x-axis
            figsize: Figure size
            title: Plot title
            xlabel: X-axis label
            ylabel: Y-axis label
            save_path: Path to save the figure
            dpi: DPI for saving the figure
            show: Whether to display the plot
        """
        if points is None:
            # Default to center point if no points provided
            h, w = hsi_data.shape[:2]
            points = [(h//2, w//2)]
        
        if wavelengths is None:
            wavelengths = np.arange(hsi_data.shape[-1])
        
        plt.figure(figsize=figsize)
        
        for i, (r, c) in enumerate(points):
            spectrum = hsi_data[r, c, :]
            plt.plot(wavelengths, spectrum, label=f'Point ({r}, {c})')
        
        plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.grid(True)
        plt.legend()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, bbox_inches='tight', dpi=dpi)
        
        if show:
            plt.show()
        else:
            plt.close()
    
    @staticmethod
    def plot_band(
        hsi_data: np.ndarray,
        band: int = 0,
        figsize: Tuple[int, int] = (10, 10),
        cmap: str = 'gray',
        title: Optional[str] = None,
        save_path: Optional[str] = None,
        dpi: int = 300,
        show: bool = True
    ) -> None:
        """
        Plot a single band from a hyperspectral image.
        
        Args:
            hsi_data: Hyperspectral data cube with shape (H, W, C)
            band: Band index to plot
            figsize: Figure size
            cmap: Colormap for the plot
            title: Plot title
            save_path: Path to save the figure
            dpi: DPI for saving the figure
            show: Whether to display the plot
        """
        if title is None:
            title = f'Band {band}'
        
        plt.figure(figsize=figsize)
        plt.imshow(hsi_data[..., band], cmap=cmap)
        plt.title(title)
        plt.colorbar(label='Intensity')
        plt.axis('off')
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, bbox_inches='tight', dpi=dpi, pad_inches=0.1)
        
        if show:
            plt.show()
        else:
            plt.close()
    
    @staticmethod
    def plot_bands_grid(
        hsi_data: np.ndarray,
        bands: List[int],
        ncols: int = 4,
        figsize: Tuple[int, int] = (15, 15),
        cmap: str = 'viridis',
        title: str = 'Hyperspectral Bands',
        save_path: Optional[str] = None,
        dpi: int = 300,
        show: bool = True
    ) -> None:
        """
        Plot multiple bands from a hyperspectral image in a grid.
        
        Args:
            hsi_data: Hyperspectral data cube with shape (H, W, C)
            bands: List of band indices to plot
            ncols: Number of columns in the grid
            figsize: Figure size
            cmap: Colormap for the plots
            title: Figure title
            save_path: Path to save the figure
            dpi: DPI for saving the figure
            show: Whether to display the plot
        """
        nrows = (len(bands) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize)
        
        if len(axes.shape) == 1:
            axes = axes.reshape(1, -1)
        
        for i, band in enumerate(bands):
            row = i // ncols
            col = i % ncols
            
            if row < nrows and col < ncols:
                ax = axes[row, col] if nrows > 1 else axes[col]
                img = ax.imshow(hsi_data[..., band], cmap=cmap)
                ax.set_title(f'Band {band}')
                ax.axis('off')
                
                # Add colorbar to each subplot
                plt.colorbar(img, ax=ax, fraction=0.046, pad=0.04)
        
        # Hide empty subplots
        for i in range(len(bands), nrows * ncols):
            row = i // ncols
            col = i % ncols
            if row < nrows and col < ncols:
                ax = axes[row, col] if nrows > 1 else axes[col]
                ax.axis('off')
        
        plt.suptitle(title, y=1.02)
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, bbox_inches='tight', dpi=dpi)
        
        if show:
            plt.show()
        else:
            plt.close()
    
    @staticmethod
    def plot_3d_spectral_cube(
        hsi_data: np.ndarray,
        bands: List[int] = None,
        downsample: int = 4,
        figsize: Tuple[int, int] = (12, 10),
        elev: float = 30,
        azim: float = 45,
        title: str = '3D Hyperspectral Cube',
        save_path: Optional[str] = None,
        dpi: int = 300,
        show: bool = True
    ) -> None:
        """
        Create a 3D visualization of a hyperspectral data cube.
        
        Args:
            hsi_data: Hyperspectral data cube with shape (H, W, C)
            bands: List of band indices to include (None for all bands)
            downsample: Downsampling factor for the spatial dimensions
            figsize: Figure size
            elev: Elevation angle for the 3D view
            azim: Azimuth angle for the 3D view
            title: Plot title
            save_path: Path to save the figure
            dpi: DPI for saving the figure
            show: Whether to display the plot
        """
        from mpl_toolkits.mplot3d import Axes3D
        
        if bands is None:
            bands = range(hsi_data.shape[2])
        
        # Downsample the data
        h, w, _ = hsi_data.shape
        h_ds = h // downsample
        w_ds = w // downsample
        
        # Create a grid of points
        x = np.linspace(0, w-1, w_ds, dtype=int)
        y = np.linspace(0, h-1, h_ds, dtype=int)
        xx, yy = np.meshgrid(x, y)
        
        # Sample the data
        sampled_data = hsi_data[yy, xx][:, :, bands]
        
        # Create 3D grid
        X, Y, Z = np.meshgrid(
            np.arange(sampled_data.shape[1]),
            np.arange(sampled_data.shape[0]),
            np.arange(sampled_data.shape[2])
        )
        
        # Normalize values for coloring
        norm_data = (sampled_data - sampled_data.min()) / (sampled_data.max() - sampled_data.min())
        colors = cm.viridis(norm_data)
        
        # Create 3D plot
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot the surface for each layer
        for z in range(sampled_data.shape[2]):
            ax.plot_surface(
                X[:, :, z], 
                Y[:, :, z], 
                np.ones_like(X[:, :, z]) * z,
                facecolors=colors[:, :, z],
                rstride=1, 
                cstride=1,
                shade=False,
                alpha=0.7
            )
        
        ax.set_xlabel('Width')
        ax.set_ylabel('Height')
        ax.set_zlabel('Band')
        ax.set_title(title)
        ax.view_init(elev=elev, azim=azim)
        
        # Add colorbar
        sm = plt.cm.ScalarMappable(cmap=cm.viridis, 
                                 norm=plt.Normalize(vmin=sampled_data.min(), 
                                                  vmax=sampled_data.max()))
        sm.set_array([])
        plt.colorbar(sm, ax=ax, label='Intensity', shrink=0.7, aspect=20)
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, bbox_inches='tight', dpi=dpi)
        
        if show:
            plt.show()
        else:
            plt.close()
    
    @classmethod
    def visualize_hsi_file(
        cls,
        file_path: str,
        output_dir: str = 'visualizations',
        bands: List[int] = None,
        rgb_bands: Tuple[int, int, int] = (29, 19, 9),
        num_bands_to_show: int = 16,
        dpi: int = 300,
        show: bool = False
    ) -> None:
        """
        Generate multiple visualizations for a hyperspectral image file.
        
        Args:
            file_path: Path to the hyperspectral image file
            output_dir: Directory to save visualizations
            bands: List of band indices to visualize (None for all)
            rgb_bands: Bands to use for RGB visualization
            num_bands_to_show: Number of bands to show in the grid
            dpi: DPI for saving figures
            show: Whether to display the plots
        """
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Load the hyperspectral image
        with rasterio.open(file_path) as src:
            hsi_data = src.read()
            hsi_data = np.moveaxis(hsi_data, 0, -1)  # Convert to (H, W, C)
        
        if bands is None:
            # If no bands specified, use all or a subset
            total_bands = hsi_data.shape[2]
            bands = list(range(min(num_bands_to_show, total_bands)))
        
        # Get filename without extension
        file_stem = Path(file_path).stem
        
        # Generate visualizations
        try:
            # RGB Composite
            cls.plot_rgb(
                hsi_data,
                bands=rgb_bands,
                title=f'RGB Composite - {file_stem}',
                save_path=os.path.join(output_dir, f'{file_stem}_rgb.png'),
                dpi=dpi,
                show=show
            )
            
            # Spectral Profile
            h, w = hsi_data.shape[:2]
            points = [
                (h//4, w//4),      # Top-left
                (h//4, 3*w//4),    # Top-right
                (3*h//4, w//2),    # Center-bottom
                (h//2, w//2)       # Center
            ]
            cls.plot_spectral_profile(
                hsi_data,
                points=points,
                title=f'Spectral Profile - {file_stem}',
                save_path=os.path.join(output_dir, f'{file_stem}_spectra.png'),
                dpi=dpi,
                show=show
            )
            
            # Band Grid
            if len(bands) > 1:
                cls.plot_bands_grid(
                    hsi_data,
                    bands=bands[:num_bands_to_show],
                    title=f'Bands - {file_stem}',
                    save_path=os.path.join(output_dir, f'{file_stem}_bands.png'),
                    dpi=dpi,
                    show=show
                )
            
            # 3D Cube (only for small number of bands)
            if len(bands) <= 16:  # Limit to avoid memory issues
                try:
                    cls.plot_3d_spectral_cube(
                        hsi_data[..., bands],
                        title=f'3D Cube - {file_stem}',
                        save_path=os.path.join(output_dir, f'{file_stem}_3d.png'),
                        dpi=dpi,
                        show=show
                    )
                except Exception as e:
                    print(f"Error creating 3D visualization: {e}")
            
            print(f"Visualizations saved to: {os.path.abspath(output_dir)}")
            
        except Exception as e:
            print(f"Error processing {file_path}: {e}")


def visualize_directory(
    input_dir: str,
    output_dir: str = 'visualizations',
    file_extensions: List[str] = None,
    **kwargs
) -> None:
    """
    Generate visualizations for all hyperspectral images in a directory.
    
    Args:
        input_dir: Directory containing hyperspectral image files
        output_dir: Base directory to save visualizations
        file_extensions: List of file extensions to process (e.g., ['.tif', '.hdr'])
        **kwargs: Additional arguments to pass to visualize_hsi_file
    """
    if file_extensions is None:
        file_extensions = ['.tif', '.tiff', '.hdr', '.img', '.npy']
    
    # Find all matching files
    file_paths = []
    for ext in file_extensions:
        file_paths.extend(list(Path(input_dir).glob(f'*{ext}')))
    
    print(f"Found {len(file_paths)} files to process in {input_dir}")
    
    # Process each file
    for file_path in file_paths:
        file_output_dir = os.path.join(output_dir, file_path.stem)
        print(f"Processing: {file_path.name}")
        
        try:
            HyperspectralVisualizer.visualize_hsi_file(
                file_path=str(file_path),
                output_dir=file_output_dir,
                **kwargs
            )
        except Exception as e:
            print(f"Error processing {file_path}: {e}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Visualize hyperspectral images')
    parser.add_argument('input_path', type=str, help='Path to a hyperspectral image file or directory')
    parser.add_argument('--output-dir', type=str, default='visualizations', help='Output directory for visualizations')
    parser.add_argument('--rgb-bands', type=int, nargs=3, default=[29, 19, 9], 
                        help='Bands to use for RGB visualization (R G B)')
    parser.add_argument('--num-bands', type=int, default=16, 
                        help='Number of bands to show in the grid')
    parser.add_argument('--dpi', type=int, default=300, help='DPI for saving figures')
    parser.add_argument('--show', action='store_true', help='Show the plots')
    
    args = parser.parse_args()
    
    if os.path.isfile(args.input_path):
        # Process single file
        HyperspectralVisualizer.visualize_hsi_file(
            file_path=args.input_path,
            output_dir=args.output_dir,
            rgb_bands=args.rgb_bands,
            num_bands_to_show=args.num_bands,
            dpi=args.dpi,
            show=args.show
        )
    elif os.path.isdir(args.input_path):
        # Process directory
        visualize_directory(
            input_dir=args.input_path,
            output_dir=args.output_dir,
            rgb_bands=args.rgb_bands,
            num_bands_to_show=args.num_bands,
            dpi=args.dpi,
            show=args.show
        )
    else:
        print(f"Error: {args.input_path} is not a valid file or directory")
