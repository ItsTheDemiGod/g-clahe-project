"""
G-CLAHE: Global Contrast Limited Adaptive Histogram Equalization
Complete implementation from scratch
"""

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt
import os
from pathlib import Path


class GCLAHE:
    """
    G-CLAHE implementation for medical image enhancement.
    
    Key Innovation: Uses global histogram equalization as reference
    instead of comparing to original image.
    """
    
    def __init__(self, tile_size=8, initial_clip=3.0, max_iterations=50):
        """
        Initialize G-CLAHE parameters.
        
        Args:
            tile_size: Size of grid for CLAHE (8x8 recommended)
            initial_clip: Starting clipping factor (3.0 recommended)
            max_iterations: Maximum enhancement iterations
        """
        self.tile_size = tile_size
        self.initial_clip = initial_clip
        self.max_iterations = max_iterations
        self.enhancement_history = []
        
    def enhance(self, image):
        """
        Apply G-CLAHE enhancement to grayscale image.
        
        Args:
            image: Grayscale image (numpy array)
            
        Returns:
            Enhanced image, enhancement statistics
        """
        # Ensure image is grayscale
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Step 1: Create Global Enhancement Reference (GEI)
        GEI = cv2.equalizeHist(image)
        
        # Step 2: Initialize variables
        LEI = image.copy()  # Locally Enhanced Image
        best_LEI = LEI.copy()
        clip_factor = self.initial_clip
        prev_similarity = -1
        
        self.enhancement_history = []
        
        # Step 3: Iterative Enhancement Loop
        print("Starting G-CLAHE enhancement...")
        print(f"Initial clip factor: {clip_factor}")
        
        for iteration in range(self.max_iterations):
            # Apply CLAHE with current clip factor
            clahe = cv2.createCLAHE(
                clipLimit=clip_factor,
                tileGridSize=(self.tile_size, self.tile_size)
            )
            LEI_new = clahe.apply(LEI)
            
            # Compute global version of enhanced image
            LEI_global = cv2.equalizeHist(LEI_new)
            
            # KEY STEP: Compare LEI_global to GEI (not to original!)
            current_similarity = ssim(LEI_global, GEI)
            
            # Store history for analysis
            self.enhancement_history.append({
                'iteration': iteration,
                'clip_factor': clip_factor,
                'similarity': current_similarity
            })
            
            # Check if we're improving
            if current_similarity > prev_similarity:
                # Improvement! Continue enhancing
                best_LEI = LEI_new.copy()
                LEI = LEI_new
                prev_similarity = current_similarity
                clip_factor += 1
                
                print(f"Iteration {iteration + 1}: Clip={clip_factor:.1f}, "
                      f"SSIM={current_similarity:.4f} ✓")
            else:
                # Similarity decreased, we've found optimal point
                print(f"Iteration {iteration + 1}: Stopped (similarity decreased)")
                break
        
        # Calculate final statistics
        stats = self._calculate_statistics(image, best_LEI, GEI)
        stats['iterations'] = iteration + 1
        stats['final_clip'] = clip_factor - 1
        
        print(f"\nEnhancement complete!")
        print(f"Final clip factor: {stats['final_clip']}")
        print(f"Total iterations: {stats['iterations']}")
        
        return best_LEI, stats
    
    def _calculate_statistics(self, original, enhanced, reference):
        """Calculate quality metrics for the enhancement."""
        stats = {}
        
        # SSIM with reference
        enhanced_global = cv2.equalizeHist(enhanced)
        stats['ssim_with_reference'] = ssim(enhanced_global, reference)
        
        # SSIM with original (for comparison)
        stats['ssim_with_original'] = ssim(enhanced, original)
        
        # PSNR
        mse = np.mean((original.astype(float) - enhanced.astype(float)) ** 2)
        if mse > 0:
            stats['psnr'] = 10 * np.log10(255.0 ** 2 / mse)
        else:
            stats['psnr'] = float('inf')
        
        # Entropy (information content)
        stats['entropy_original'] = self._calculate_entropy(original)
        stats['entropy_enhanced'] = self._calculate_entropy(enhanced)
        
        # Contrast improvement
        stats['contrast_original'] = original.std()
        stats['contrast_enhanced'] = enhanced.std()
        stats['contrast_improvement'] = (
            (stats['contrast_enhanced'] - stats['contrast_original']) / 
            stats['contrast_original'] * 100
        )
        
        return stats
    
    def _calculate_entropy(self, image):
        """Calculate Shannon entropy of image."""
        histogram = cv2.calcHist([image], [0], None, [256], [0, 256])
        histogram = histogram / histogram.sum()
        histogram = histogram[histogram > 0]
        return -np.sum(histogram * np.log2(histogram))


def compare_methods(image_path, output_dir='results'):
    """
    Compare G-CLAHE with traditional HE and CLAHE methods.
    
    Args:
        image_path: Path to input image
        output_dir: Directory to save comparison results
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load image
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    print(f"\nProcessing: {os.path.basename(image_path)}")
    print(f"Image size: {img.shape}")
    
    # Apply different methods
    print("\n--- Traditional Histogram Equalization ---")
    he_result = cv2.equalizeHist(img)
    
    print("\n--- Traditional CLAHE ---")
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_result = clahe.apply(img)
    
    print("\n--- G-CLAHE (Our Method) ---")
    gclahe = GCLAHE(tile_size=8, initial_clip=3.0, max_iterations=50)
    gclahe_result, stats = gclahe.enhance(img)
    
    # Create comparison visualization
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    
    # Row 1: Images
    axes[0, 0].imshow(img, cmap='gray')
    axes[0, 0].set_title('Original', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(he_result, cmap='gray')
    axes[0, 1].set_title('Histogram Equalization', fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(clahe_result, cmap='gray')
    axes[0, 2].set_title('Traditional CLAHE', fontsize=12, fontweight='bold')
    axes[0, 2].axis('off')
    
    axes[0, 3].imshow(gclahe_result, cmap='gray')
    axes[0, 3].set_title('G-CLAHE (Ours)', fontsize=12, fontweight='bold')
    axes[0, 3].axis('off')
    
    # Row 2: Histograms
    for idx, (image, title) in enumerate([
        (img, 'Original'),
        (he_result, 'HE'),
        (clahe_result, 'CLAHE'),
        (gclahe_result, 'G-CLAHE')
    ]):
        hist = cv2.calcHist([image], [0], None, [256], [0, 256])
        axes[1, idx].plot(hist, color='blue', linewidth=1.5)
        axes[1, idx].set_title(f'{title} Histogram', fontsize=10)
        axes[1, idx].set_xlim([0, 256])
        axes[1, idx].set_xlabel('Pixel Intensity')
        axes[1, idx].set_ylabel('Frequency')
        axes[1, idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save comparison
    output_path = os.path.join(output_dir, 'comparison.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nComparison saved to: {output_path}")
    plt.close()
    
    # Save individual results
    base_name = Path(image_path).stem
    cv2.imwrite(os.path.join(output_dir, f'{base_name}_gclahe.png'), gclahe_result)
    cv2.imwrite(os.path.join(output_dir, f'{base_name}_he.png'), he_result)
    cv2.imwrite(os.path.join(output_dir, f'{base_name}_clahe.png'), clahe_result)
    
    # Print statistics
    print("\n" + "="*60)
    print("ENHANCEMENT STATISTICS")
    print("="*60)
    print(f"SSIM with reference: {stats['ssim_with_reference']:.4f}")
    print(f"SSIM with original: {stats['ssim_with_original']:.4f}")
    print(f"PSNR: {stats['psnr']:.2f} dB")
    print(f"Entropy (original): {stats['entropy_original']:.4f} bits")
    print(f"Entropy (enhanced): {stats['entropy_enhanced']:.4f} bits")
    print(f"Contrast improvement: {stats['contrast_improvement']:.2f}%")
    print(f"Iterations: {stats['iterations']}")
    print(f"Final clip factor: {stats['final_clip']}")
    print("="*60)
    
    return gclahe_result, stats


def batch_process(input_dir='images', output_dir='output'):
    """
    Process all images in a directory.
    
    Args:
        input_dir: Directory containing input images
        output_dir: Directory to save enhanced images
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Supported image extensions
    extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
    
    # Find all images
    image_files = []
    for ext in extensions:
        image_files.extend(Path(input_dir).glob(f'*{ext}'))
        image_files.extend(Path(input_dir).glob(f'*{ext.upper()}'))
    
    if not image_files:
        print(f"No images found in {input_dir}")
        return
    
    print(f"Found {len(image_files)} images to process")
    
    # Process each image
    gclahe = GCLAHE(tile_size=8, initial_clip=3.0, max_iterations=50)
    
    for i, img_path in enumerate(image_files, 1):
        print(f"\n{'='*60}")
        print(f"Processing {i}/{len(image_files)}: {img_path.name}")
        print(f"{'='*60}")
        
        try:
            # Load image
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            
            if img is None:
                print(f"Warning: Could not load {img_path.name}, skipping...")
                continue
            
            # Enhance
            enhanced, stats = gclahe.enhance(img)
            
            # Save
            output_path = os.path.join(output_dir, f'{img_path.stem}_enhanced.png')
            cv2.imwrite(output_path, enhanced)
            print(f"Saved: {output_path}")
            
        except Exception as e:
            print(f"Error processing {img_path.name}: {str(e)}")
            continue
    
    print(f"\n{'='*60}")
    print(f"Batch processing complete! Check '{output_dir}' folder.")
    print(f"{'='*60}")


if __name__ == "__main__":
    """
    Example usage - uncomment the section you want to run
    """
    
    # Option 1: Process a single image with comparison
    print("Starting G-CLAHE Enhancement System")
    print("="*60)
    
    # Example single image processing
    # Uncomment and modify the path to your image:
    # compare_methods('images/xray.png', output_dir='results')
    
    # Option 2: Batch process all images in 'images' folder
    batch_process(input_dir='images', output_dir='output')
    
    print("\nDone! Check the output folders for results.")