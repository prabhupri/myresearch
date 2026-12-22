import os
import cv2
import numpy as np
from collections import defaultdict
import argparse
import csv
import matplotlib.pyplot as plt
from skimage import restoration, img_as_float, color, filters
from scipy.signal import convolve2d

def estimate_psf(size=5, sigma=1.0):
    """Create a Gaussian point spread function."""
    x, y = np.mgrid[-size//2 + 1:size//2 + 1, -size//2 + 1:size//2 + 1]
    g = np.exp(-(x**2 + y**2) / (2.0 * sigma**2))
    return g / g.sum()

def get_best_deblur_result(image_path, original_score):
    """
    Apply 3 deblurring algorithms and return the best one + comparison info.
    Algorithms:
    1. Unsharp Masking (Fast, simple)
    2. Wiener Deconvolution (Frequency domain)
    3. Richardson-Lucy (Iterative / Novel-ish in this context)
    """
    try:
        # Read image
        img = cv2.imread(image_path)
        if img is None: return None
        
        # Convert to RGB for skimage
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_float = img_as_float(img_rgb)
        
        results = {}
        
        # Helper to process and calculate metrics
        def process_result(img_res, name):
            img_bgr = cv2.cvtColor(np.clip(img_res * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            m = calculate_metrics(img_bgr)
            return {'image': img_res, 'metrics': m, 'score': m['laplacian']} # Keep 'score' for backward compat

        # 1. Unsharp Masking
        # Enhance edges by subtracting a blurred version from the original
        img_usm = filters.unsharp_mask(img_float, radius=1.0, amount=1.0)
        results['Unsharp Masking'] = process_result(img_usm, 'Unsharp Masking')
        
        # Common PSF for deconvolution (Approximating blur as Gaussian)
        psf = estimate_psf(size=5, sigma=1.0)
        
        # 2. Wiener Deconvolution
        # Restore image by balancing inverse filtering and noise smoothing
        # Process per channel
        img_wiener = np.zeros_like(img_float)
        for i in range(3):
            img_wiener[:, :, i] = restoration.wiener(img_float[:, :, i], psf, balance=0.1)
        results['Wiener Deconvolution'] = process_result(img_wiener, 'Wiener Deconvolution')
        
        # 3. Richardson-Lucy (Iterative)
        # Iterative probabilistic restoration
        img_rl = np.zeros_like(img_float)
        for i in range(3):
            img_rl[:, :, i] = restoration.richardson_lucy(img_float[:, :, i], psf, num_iter=30)
        results['Richardson-Lucy'] = process_result(img_rl, 'Richardson-Lucy')
        
        return results, img_rgb
    except Exception as e:
        print(f"Error in deblurring {image_path}: {e}")
        return None, None

def save_comparison_plot(original_img, original_score, results, output_path):
    """Generate and save a 2x2 comparison plot."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    ax = axes.ravel()
    
    # Original
    ax[0].imshow(original_img)
    ax[0].set_title(f'Original (Blurred)\nScore: {original_score:.1f}')
    ax[0].axis('off')
    
    # Method 1: USM
    best_method = max(results.items(), key=lambda x: x[1]['score'])
    
    methods = list(results.keys())
    for i, method in enumerate(methods):
        idx = i + 1
        data = results[method]
        is_best = (method == best_method[0])
        
        title = f'{method}\nScore: {data["score"]:.1f}'
        if is_best: title += " (BEST)"
        
        ax[idx].imshow(data['image'])
        ax[idx].set_title(title, fontweight='bold' if is_best else 'normal', color='green' if is_best else 'black')
        ax[idx].axis('off')
        
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def calculate_laplacian_variance(image):
    """
    Calculate the variance of the Laplacian to detect blur.
    Higher values indicate more focused images.
    """
    # Convert to grayscale if the image is colored
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    # Calculate the Laplacian
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    
    # Return the variance of the Laplacian
    return laplacian.var()

def calculate_fft_sharpness(image):
    """
    Calculate image sharpness using FFT.
    High frequency content indicates sharpness.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    h, w = gray.shape
    (cX, cY) = (int(w / 2.0), int(h / 2.0))

    fft = np.fft.fft2(gray)
    fftShift = np.fft.fftshift(fft)
    
    # Remove low freq content (center)
    fftShift[cY - 10:cY + 10, cX - 10:cX + 10] = 0
    
    fftShift = np.fft.ifftshift(fftShift)
    recon = np.fft.ifft2(fftShift)
    
    magnitude = 20 * np.log(np.abs(recon))
    mean = np.mean(magnitude)
    return mean

def calculate_tenengrad(image):
    """
    Calculate Tenengrad gradient magnitude (Sobel).
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
        
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    
    fm = gx**2 + gy**2
    return np.mean(fm)

def calculate_metrics(image):
    """Calculate all sharpness metrics."""
    laplacian = calculate_laplacian_variance(image)
    tenengrad = calculate_tenengrad(image)
    fft = calculate_fft_sharpness(image)
    return {'laplacian': laplacian, 'tenengrad': tenengrad, 'fft': fft}

def detect_blur_in_image(image_path, threshold=100.0):
    """
    Detect if an image is blurred based on the Laplacian variance.
    Returns full metrics dictionary.
    """
    try:
        # Read the image
        image = cv2.imread(image_path)
        
        # Check if image was loaded successfully
        if image is None:
            return None, None
            
        # Calculate metrics
        metrics = calculate_metrics(image)
        blur_score = metrics['laplacian']
        
        # Determine if image is blurred
        is_blurred = blur_score < threshold
        
        return is_blurred, blur_score, metrics
    except Exception as e:
        print(f"Error processing {image_path}: {str(e)}")
        return None, None, None

def get_image_files(directory):
    """
    Get all image files from a directory recursively.
    
    Args:
        directory (str): Directory path to search
        
    Returns:
        list: List of image file paths
    """
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif')
    image_files = []
    
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.lower().endswith(image_extensions):
                image_files.append(os.path.join(root, file))
                
    return image_files

def analyze_directory(directory_path, threshold=100.0):
    """
    Analyze all images in a directory for blur detection.
    
    Args:
        directory_path (str): Path to the directory
        threshold (float): Threshold for blur detection
        
    Returns:
        dict: Analysis results
    """
    print(f"Analyzing directory: {directory_path}")
    
    # Get all image files
    image_files = get_image_files(directory_path)
    
    if not image_files:
        print(f"No image files found in {directory_path}")
        return {}
    
    print(f"Found {len(image_files)} image files")
    
    # Results storage
    results = {
        'total_images': len(image_files),
        'blurred_images': 0,
        'sharp_images': 0,
        'failed_images': 0,
        'blur_scores': [],
        'blurred_files': [],
        'sharp_files': [],
        'failed_files': [],
        'folder_data': defaultdict(lambda: {'blur_scores': [], 'blurred_count': 0, 'sharp_count': 0, 'failed_count': 0}),
        'csv_data': []
    }
    
    # Process each image
    for i, image_path in enumerate(image_files):
        if (i + 1) % 50 == 0 or (i + 1) == len(image_files):
            print(f"Processed {i + 1}/{len(image_files)} images")
            
        # Get folder name for this image
        folder_name = os.path.basename(os.path.dirname(image_path))
        
        is_blurred, blur_score, original_metrics = detect_blur_in_image(image_path, threshold)
        
        if is_blurred is None:
            results['failed_images'] += 1
            results['failed_files'].append(image_path)
            results['folder_data'][folder_name]['failed_count'] += 1
        elif is_blurred:
            # Detect blurred image
            results['blurred_images'] += 1
            results['blur_scores'].append(blur_score)
            results['blurred_files'].append((image_path, blur_score))
            results['folder_data'][folder_name]['blur_scores'].append(blur_score)
            results['folder_data'][folder_name]['blurred_count'] += 1
            
            # --- De-blurring Logic Start ---
            # 1. Log to text file
            with open("blurred_images_list.txt", "a") as f:
                f.write(f"{image_path}\n")
            
            # 2. Run De-blurring Algorithms
            print(f"  > De-blurring blurred image: {os.path.basename(image_path)} (Score: {blur_score:.2f})")
            deblur_results, original_rgb = get_best_deblur_result(image_path, blur_score)
            
            if deblur_results:
                # Find best method
                best_method_name = max(deblur_results.items(), key=lambda x: x[1]['score'])[0]
                best_method_data = deblur_results[best_method_name]
                
                # 3. Save Comparison Plot
                comp_dir = os.path.join(os.path.dirname(directory_path), f"{os.path.basename(directory_path)}_deblur_comparison")
                os.makedirs(comp_dir, exist_ok=True)
                
                safe_name = os.path.splitext(os.path.basename(image_path))[0]
                plot_path = os.path.join(comp_dir, f"{safe_name}_comparison.png")
                
                save_comparison_plot(original_rgb, blur_score, deblur_results, plot_path)

                # 4. Save Best Deblurred Image
                restored_dir = os.path.join(os.path.dirname(directory_path), f"{os.path.basename(directory_path)}_Restored")
                os.makedirs(restored_dir, exist_ok=True)
                
                restored_path = os.path.join(restored_dir, f"{os.path.basename(image_path)}")
                
                # Convert back to BGR uint8 for saving
                best_img_float = best_method_data['image']
                best_img_bgr = cv2.cvtColor(np.clip(best_img_float * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                cv2.imwrite(restored_path, best_img_bgr)
                
                # 5. Collect CSV Data
                # Headers: Image, Best Algo, Best Lap, Best Ten, Best FFT, Orig Lap, Orig Ten, Orig FFT, USM Lap...
                
                def fmt(val): return f"{val:.2f}"
                
                row = [os.path.basename(image_path), best_method_name]
                
                # Best Metrics
                bm = best_method_data['metrics']
                row.extend([fmt(bm['laplacian']), fmt(bm['tenengrad']), fmt(bm['fft'])])
                
                # Original Metrics
                if original_metrics:
                    row.extend([fmt(original_metrics['laplacian']), fmt(original_metrics['tenengrad']), fmt(original_metrics['fft'])])
                else:
                    row.extend(["0", "0", "0"])
                    
                # Method Metrics (USM, Weiner, RL)
                for method in ['Unsharp Masking', 'Wiener Deconvolution', 'Richardson-Lucy']:
                    if method in deblur_results:
                         m = deblur_results[method]['metrics']
                         row.extend([fmt(m['laplacian']), fmt(m['tenengrad']), fmt(m['fft'])])
                    else:
                        row.extend(["0", "0", "0"])

                results['csv_data'].append(row)
            # --- De-blurring Logic End ---
            
        else:
            results['sharp_images'] += 1
            results['blur_scores'].append(blur_score)
            results['sharp_files'].append((image_path, blur_score))
            results['folder_data'][folder_name]['blur_scores'].append(blur_score)
            results['folder_data'][folder_name]['sharp_count'] += 1
    
    return results

def generate_report(results, directory_name):
    """
    Generate a statistical report from analysis results.
    
    Args:
        results (dict): Analysis results
        directory_name (str): Name of the directory analyzed
        
    Returns:
        str: Formatted report
    """
    if results['total_images'] == 0:
        return f"\nNo images found in {directory_name}\n"
    
    # Calculate statistics
    blurred_percentage = (results['blurred_images'] / results['total_images']) * 100
    sharp_percentage = (results['sharp_images'] / results['total_images']) * 100
    failed_percentage = (results['failed_images'] / results['total_images']) * 100
    
    avg_blur_score = np.mean(results['blur_scores']) if results['blur_scores'] else 0
    min_blur_score = np.min(results['blur_scores']) if results['blur_scores'] else 0
    max_blur_score = np.max(results['blur_scores']) if results['blur_scores'] else 0
    
    # Generate report
    report = f"\n{'='*60}\n"
    report += f"BLUR DETECTION REPORT FOR {directory_name.upper()}\n"
    report += f"{'='*60}\n"
    report += f"Total Images Processed: {results['total_images']}\n"
    report += f"Blurred Images: {results['blurred_images']} ({blurred_percentage:.2f}%)\n"
    report += f"Sharp Images: {results['sharp_images']} ({sharp_percentage:.2f}%)\n"
    report += f"Failed to Process: {results['failed_images']} ({failed_percentage:.2f}%)\n"
    report += f"\nBlur Score Statistics:\n"
    report += f"  Average Blur Score: {avg_blur_score:.2f}\n"
    report += f"  Minimum Blur Score: {min_blur_score:.2f}\n"
    report += f"  Maximum Blur Score: {max_blur_score:.2f}\n"
    
    # Top blurred images (if any)
    if results['blurred_files']:
        report += f"\nTop 5 Most Blurred Images:\n"
        # Sort by blur score (ascending - lower score = more blurred)
        sorted_blurred = sorted(results['blurred_files'], key=lambda x: x[1])
        for i, (path, score) in enumerate(sorted_blurred[:5]):
            report += f"  {i+1}. {os.path.basename(path)} (Score: {score:.2f})\n"
    
    # Top sharp images (if any)
    if results['sharp_files']:
        report += f"\nTop 5 Sharpest Images:\n"
        # Sort by blur score (descending - higher score = sharper)
        sorted_sharp = sorted(results['sharp_files'], key=lambda x: x[1], reverse=True)
        for i, (path, score) in enumerate(sorted_sharp[:5]):
            report += f"  {i+1}. {os.path.basename(path)} (Score: {score:.2f})\n"
    
    report += f"{'='*60}\n"
    
    return report
def generate_failed_images_report(results, directory_name):
    """
    Generate a report of failed images and save it to a file.
    
    Args:
        results (dict): Analysis results containing failed_files
        directory_name (str): Name of the directory analyzed
    """
    if not results.get('failed_files'):
        print(f"No failed images in {directory_name}")
        return
    
    # Create failed images report
    failed_report = f"\n{'='*60}\n"
    failed_report += f"FAILED IMAGES REPORT FOR {directory_name.upper()}\n"
    failed_report += f"{'='*60}\n"
    
    failed_report += f"Total Failed Images: {results['failed_images']}\n\n"
    
    failed_report += "Failed Image Paths:\n"
    for i, image_path in enumerate(results['failed_files'], 1):
        failed_report += f"{i}. {image_path}\n"
    
    failed_report += f"{'='*60}\n"
    
    # Save failed images report to file
    failed_filename = f"{directory_name}_failed_images_report.txt"
    with open(failed_filename, 'w') as f:
        f.write(failed_report)
    
    print(f"Failed images report saved to {failed_filename}")

def generate_failed_images_by_folder_plot(results, directory_name):
    """
    Generate a bar chart showing failed images by folder.
    
    Args:
        results (dict): Analysis results containing folder_data
        directory_name (str): Name of the directory analyzed
    """
    if not results.get('folder_data'):
        print(f"No folder data available for {directory_name}")
        return
    
    # Collect failed images count by folder
    folder_names = []
    failed_counts = []
    
    for folder_name, folder_stats in results['folder_data'].items():
        if folder_stats['failed_count'] > 0:
            folder_names.append(folder_name)
            failed_counts.append(folder_stats['failed_count'])
    
    if not folder_names:
        print(f"No failed images in any folder for {directory_name}")
        return
    
    # Create bar chart
    plt.figure(figsize=(12, 6))
    bars = plt.bar(folder_names, failed_counts, color='red', alpha=0.7)
    plt.xlabel('Folder Name')
    plt.ylabel('Number of Failed Images')
    plt.title(f'Failed Images by Folder - {directory_name}')
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar, count in zip(bars, failed_counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                str(count), ha='center', va='bottom')
    
    plt.tight_layout()
    
    # Save plot
    plots_dir = f"{directory_name}_blur_plots"
    os.makedirs(plots_dir, exist_ok=True)
    plot_filename = os.path.join(plots_dir, f"{directory_name}_failed_images_by_folder.png")
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Failed images by folder plot saved to {plot_filename}")


def generate_folder_wise_plots(results, directory_name):
    """
    Generate folder-wise blur detection plots.
    
    Args:
        results (dict): Analysis results containing folder_data
        directory_name (str): Name of the directory analyzed
    """
    if not results.get('folder_data'):
        print(f"No folder data available for {directory_name}")
        return
    
    # Create a directory for plots if it doesn't exist
    plots_dir = f"{directory_name}_blur_plots"
    os.makedirs(plots_dir, exist_ok=True)
    
    # Generate plots for each folder
    for folder_name, folder_stats in results['folder_data'].items():
        if not folder_stats['blur_scores']:
            continue
            
        # Create figure
        plt.figure(figsize=(10, 6))
        
        # Plot histogram of blur scores
        plt.hist(folder_stats['blur_scores'], bins=30, alpha=0.7, color='blue', edgecolor='black')
        plt.xlabel('Blur Score')
        plt.ylabel('Frequency')
        plt.title(f'Blur Score Distribution - {folder_name}')
        plt.grid(True, alpha=0.3)
        
        # Add statistics to the plot
        avg_score = np.mean(folder_stats['blur_scores'])
        plt.axvline(avg_score, color='red', linestyle='--', linewidth=2, 
                   label=f'Average: {avg_score:.2f}')
        
        # Add text box with statistics
        textstr = f"Total Images: {len(folder_stats['blur_scores']) + folder_stats['failed_count']}\n"
        textstr += f"Blurred: {folder_stats['blurred_count']}\n"
        textstr += f"Sharp: {folder_stats['sharp_count']}\n"
        textstr += f"Failed: {folder_stats['failed_count']}"
        
        props = dict(boxstyle='round', facecolor='white', alpha=0.8)
        plt.text(0.02, 0.98, textstr, transform=plt.gca().transAxes, fontsize=10,
                verticalalignment='top', bbox=props)
        
        plt.legend()
        plt.tight_layout()
        
        # Save plot
        plot_filename = os.path.join(plots_dir, f"{folder_name}_blur_distribution.png")
        plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved plot for {folder_name}: {plot_filename}")
    
    print(f"All plots saved in {plots_dir} directory")

def process_and_deblur_single_image(image_path, threshold=100.0):
    """
    Process a single image: detect blur, deblur if needed, and save comparison.
    """
    print(f"\nProcessing single image: {image_path}")
    
    if not os.path.exists(image_path):
        print(f"Error: File {image_path} does not exist.")
        return

    is_blurred, blur_score, original_metrics = detect_blur_in_image(image_path, threshold)
    
    if is_blurred is None:
        print("Error reading image.")
        return

    print(f"Blur Score: {blur_score:.2f}")
    if original_metrics:
        print(f"Tenengrad: {original_metrics['tenengrad']:.2f}, FFT: {original_metrics['fft']:.2f}")
    
    status = "BLURRED" if is_blurred else "SHARP"
    print(f"Result: {status} (Threshold: {threshold})")
    
    # --- De-blurring Logic (Always run for single image verification) ---
    # 1. Log to text file if blurred
    if is_blurred:
        with open("blurred_images_list.txt", "a") as f:
            f.write(f"{image_path}\n")
    
    # 2. Run De-blurring Algorithms
    print(f"  > De-blurring image (Generating comparison plot)...")
    deblur_results, original_rgb = get_best_deblur_result(image_path, blur_score)
    
    if deblur_results:
        # 3. Save Comparison Plot
        # For single image, save in the same directory as the image or a specific 'single_output' dir
        # Let's save it relative to the image
        comp_dir = os.path.join(os.path.dirname(image_path), "deblur_comparison_single")
        os.makedirs(comp_dir, exist_ok=True)
        
        safe_name = os.path.splitext(os.path.basename(image_path))[0]
        plot_path = os.path.join(comp_dir, f"{safe_name}_comparison.png")
        
        save_comparison_plot(original_rgb, blur_score, deblur_results, plot_path)
        print(f"  > Comparison plot saved to: {plot_path}")
        
        # Print deblur scores
        print("  > De-blurring Candidates:")
        for method, data in deblur_results.items():
            print(f"    - {method}: {data['score']:.2f}")
        
        best_method = max(deblur_results.items(), key=lambda x: x[1]['score'])
        print(f"  > Best Method: {best_method[0]} (Score: {best_method[1]['score']:.2f})")


def process_all_directories(blur_threshold=100.0):
    # Define directories to analyze
    directories = {
        'D': r'D:\Animals dataset\IMAGE\Proper-Samples\Domestic',
        'W': r'D:\Animals dataset\IMAGE\Proper-Samples\Wild'
    }
    
    # Store all reports
    all_reports = []
    
    # Process each directory
    for dir_name, dir_path in directories.items():
        if os.path.exists(dir_path):
            print(f"\n{'='*60}")
            print(f"PROCESSING {dir_name} DIRECTORY")
            print(f"{'='*60}")
            
            results = analyze_directory(dir_path, blur_threshold)
            report = generate_report(results, dir_name)
            all_reports.append(report)
            
            # Generate folder-wise plots
            generate_folder_wise_plots(results, dir_name)
            
            # Generate failed images report
            generate_failed_images_report(results, dir_name)
            
            # Generate failed images by folder plot
            generate_failed_images_by_folder_plot(results, dir_name)
            
            # Print individual report
            print(report)
            
            # Aggregate CSV data
            if 'csv_data' in results:
                 all_reports.append((f"{dir_name}_csv", results['csv_data'])) # Temp storage for CSV

        else:
            print(f"Directory {dir_path} does not exist")
            all_reports.append(f"\nDirectory {dir_path} does not exist\n")
    
    # Generate CSV Report
    csv_filename = 'deblur_algorithm_comparison.csv'
    csv_headers = [
        'Image Name', 'Best Algorithm', 
        'Best Lap', 'Best Ten', 'Best FFT',
        'Orig Lap', 'Orig Ten', 'Orig FFT',
        'USM Lap', 'USM Ten', 'USM FFT',
        'Wiener Lap', 'Wiener Ten', 'Wiener FFT',
        'RL Lap', 'RL Ten', 'RL FFT'
    ]
    
    with open(csv_filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(csv_headers)
        
        for item in all_reports:
            if isinstance(item, tuple) and item[0].endswith('_csv'):
                writer.writerows(item[1])
    
    print(f"\nAlgorithm comparison saved to '{csv_filename}'")

    # Generate combined report
    combined_report = f"\n{'='*60}\n"
    combined_report += "COMBINED BLUR DETECTION REPORT\n"
    combined_report += f"{'='*60}\n"
    
    for report in all_reports:
        if not isinstance(report, str): continue
        # Extract key statistics from each report
        lines = report.split('\n')
        for line in lines:
            if any(keyword in line for keyword in ['Total Images', 'Blurred Images', 'Sharp Images']):
                combined_report += line + '\n'
    
    combined_report += f"{'='*60}\n"
    
    # Print combined report
    print(combined_report)
    
    # Save reports to file
    with open('blur_detection_report.txt', 'w') as f:
        for report in all_reports:
            if isinstance(report, str):
                f.write(report)
        f.write(combined_report)
    
    print("Reports saved to 'blur_detection_report.txt'")


def main():
    parser = argparse.ArgumentParser(description="Blur Detection and De-blurring Tool")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--single", help="Path to a single image file to process")
    group.add_argument("--all", action="store_true", help="Process all predefined directories (D and W)")
    
    args = parser.parse_args()
    
    blur_threshold = 100.0
    
    if args.single:
        process_and_deblur_single_image(args.single, blur_threshold)
    elif args.all:
        process_all_directories(blur_threshold)

if __name__ == "__main__":
    main()
