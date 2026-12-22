import os
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
from scipy import signal
from scipy.signal import wiener, butter, filtfilt
import noisereduce as nr
from typing import Dict, List, Tuple, Any, Optional
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error
from config import config, logger

class PreprocessingComparator:
    """Comprehensive audio preprocessing methods comparison"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logger
        self.methods = {
            'raw': self.raw_audio,
            'noise_reduction': self.noise_reduction,
            'normalization': self.normalization,
            'silence_removal': self.silence_removal,
            'augmentation': self.augmentation,
            'filtering': self.filtering,
            'wiener_filter': self.wiener_filtering
        }
        
    def compare_all_methods(self) -> Dict[str, Any]:
        """Compare all preprocessing methods"""
        self.logger.info("Starting preprocessing methods comparison...")
        
        # Load sample data for comparison
        from data_loader import DataLoader
        data_loader = DataLoader(self.config)
        dataset_info = data_loader.load_dataset()
        
        # Get a representative sample of files for comparison
        sample_files = dataset_info['files'][:20]  # Adjust sample size as needed
        
        comparison_results = {}
        
        for method_name in self.config.preprocessing_methods:
            self.logger.info(f"Testing preprocessing method: {method_name}")
            
            method_results = {
                'method': method_name,
                'processed_files': 0,
                'processing_time': 0,
                'quality_metrics': {},
                'errors': []
            }
            
            start_time = time.time()
            
            quality_scores = {
                'snr_improvement': [],
                'rms_energy': [],
                'spectral_centroid': [],
                'zero_crossing_rate': []
            }
            
            for file_path in tqdm(sample_files, desc=f"Processing {method_name}"):
                try:
                    # Load original audio
                    original_audio, sr = data_loader.load_audio_file(file_path)
                    
                    # Apply preprocessing method
                    processed_audio = self.methods[method_name](original_audio, sr)
                    
                    # Calculate quality metrics
                    metrics = self._calculate_quality_metrics(original_audio, processed_audio, sr)
                    
                    for metric_name, value in metrics.items():
                        if metric_name in quality_scores:
                            quality_scores[metric_name].append(value)
                    
                    method_results['processed_files'] += 1
                    
                except Exception as e:
                    method_results['errors'].append(f"{file_path}: {str(e)}")
                    self.logger.warning(f"Error processing {file_path} with {method_name}: {e}")
            
            method_results['processing_time'] = time.time() - start_time
            
            # Calculate average quality metrics
            for metric_name, values in quality_scores.items():
                if values:
                    method_results['quality_metrics'][metric_name] = {
                        'mean': np.mean(values),
                        'std': np.std(values),
                        'min': np.min(values),
                        'max': np.max(values)
                    }
            
            comparison_results[method_name] = method_results
        
        # Generate comparison report
        self._generate_preprocessing_report(comparison_results)
        
        # Create comparison plots
        self._create_preprocessing_plots(comparison_results)
        
        self.logger.info("Preprocessing comparison completed")
        return comparison_results
    
    def raw_audio(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Raw audio without any preprocessing"""
        return audio
    
    def noise_reduction(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Noise reduction using spectral subtraction and noisereduce library"""
        try:
            # Method 1: Using noisereduce library
            reduced_noise = nr.reduce_noise(y=audio, sr=sr)
            
            # Method 2: Spectral subtraction (custom implementation)
            # This is a simplified version
            stft = librosa.stft(audio)
            magnitude = np.abs(stft)
            phase = np.angle(stft)
            
            # Estimate noise from first few frames
            noise_frames = 5
            noise_spectrum = np.mean(magnitude[:, :noise_frames], axis=1, keepdims=True)
            
            # Spectral subtraction
            alpha = 2.0  # Over-subtraction factor
            cleaned_magnitude = magnitude - alpha * noise_spectrum
            cleaned_magnitude = np.maximum(cleaned_magnitude, 0.1 * magnitude)  # Spectral floor
            
            # Reconstruct audio
            cleaned_stft = cleaned_magnitude * np.exp(1j * phase)
            spectral_cleaned = librosa.istft(cleaned_stft)
            
            # Combine both methods (weighted average)
            final_result = 0.7 * reduced_noise + 0.3 * spectral_cleaned
            
            return final_result
        
        except Exception as e:
            self.logger.warning(f"Noise reduction failed: {e}")
            return audio
    
    def normalization(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Multiple normalization techniques"""
        try:
            # Method 1: Peak normalization
            peak_normalized = audio / np.max(np.abs(audio)) if np.max(np.abs(audio)) > 0 else audio
            
            # Method 2: RMS normalization
            rms = np.sqrt(np.mean(audio**2))
            rms_normalized = audio / rms if rms > 0 else audio
            target_rms = 0.1
            rms_normalized = rms_normalized * target_rms
            
            # Method 3: Z-score normalization
            z_normalized = (audio - np.mean(audio)) / np.std(audio) if np.std(audio) > 0 else audio
            
            # Combine methods (weighted average)
            final_result = 0.5 * peak_normalized + 0.3 * rms_normalized + 0.2 * z_normalized
            
            # Ensure output is in valid range
            final_result = np.clip(final_result, -1.0, 1.0)
            
            return final_result
        
        except Exception as e:
            self.logger.warning(f"Normalization failed: {e}")
            return audio
    
    def silence_removal(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Remove silence and low-energy segments"""
        try:
            # Parameters for silence detection
            frame_length = 2048
            hop_length = 512
            
            # Method 1: Energy-based silence detection
            frame_energy = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
            energy_threshold = np.percentile(frame_energy, 20)  # Bottom 20% as silence
            
            # Method 2: Zero-crossing rate based detection
            zcr = librosa.feature.zero_crossing_rate(audio, frame_length=frame_length, hop_length=hop_length)[0]
            zcr_threshold = np.mean(zcr) + np.std(zcr)
            
            # Combine both methods
            silence_frames = (frame_energy < energy_threshold) & (zcr > zcr_threshold)
            
            # Convert frame indices to sample indices
            non_silence_frames = ~silence_frames
            if not np.any(non_silence_frames):
                return audio  # If all frames are silence, return original
            
            # Find continuous non-silent segments
            frame_indices = np.where(non_silence_frames)[0]
            sample_indices = librosa.frames_to_samples(frame_indices, hop_length=hop_length)
            
            # Extract non-silent audio
            if len(sample_indices) > 0:
                start_sample = max(0, sample_indices[0] - hop_length)
                end_sample = min(len(audio), sample_indices[-1] + hop_length)
                trimmed_audio = audio[start_sample:end_sample]
            else:
                trimmed_audio = audio
            
            return trimmed_audio
        
        except Exception as e:
            self.logger.warning(f"Silence removal failed: {e}")
            return audio
    
    def augmentation(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Data augmentation techniques"""
        try:
            augmented_versions = []
            
            # Original audio
            augmented_versions.append(audio)
            
            # Time stretching
            time_stretched = librosa.effects.time_stretch(audio, rate=np.random.uniform(0.8, 1.2))
            augmented_versions.append(time_stretched)
            
            # Pitch shifting
            pitch_shifted = librosa.effects.pitch_shift(audio, sr=sr, n_steps=np.random.randint(-2, 3))
            augmented_versions.append(pitch_shifted)
            
            # Add white noise
            noise_factor = 0.005
            noisy_audio = audio + noise_factor * np.random.normal(0, 1, len(audio))
            augmented_versions.append(noisy_audio)
            
            # Dynamic range compression
            compressed = np.sign(audio) * np.power(np.abs(audio), 0.8)
            augmented_versions.append(compressed)
            
            # For comparison, return the original audio
            # In practice, you would use all versions for training
            return audio
        
        except Exception as e:
            self.logger.warning(f"Augmentation failed: {e}")
            return audio
    
    def filtering(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Multiple filtering techniques"""
        try:
            # High-pass filter to remove low-frequency noise
            nyquist = sr / 2
            low_cutoff = 80 / nyquist  # 80 Hz high-pass
            high_cutoff = 8000 / nyquist  # 8 kHz low-pass
            
            # Butterworth filter
            b_high, a_high = butter(4, low_cutoff, btype='high')
            b_low, a_low = butter(4, high_cutoff, btype='low')
            
            # Apply filters
            filtered_audio = filtfilt(b_high, a_high, audio)
            filtered_audio = filtfilt(b_low, a_low, filtered_audio)
            
            # Notch filter for power line interference (50/60 Hz)
            for freq in [50, 60]:  # Common power line frequencies
                if freq < nyquist:
                    Q = 30  # Quality factor
                    w0 = freq / nyquist
                    b_notch, a_notch = signal.iirnotch(w0, Q)
                    filtered_audio = filtfilt(b_notch, a_notch, filtered_audio)
            
            return filtered_audio
        
        except Exception as e:
            self.logger.warning(f"Filtering failed: {e}")
            return audio
    
    def wiener_filtering(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Wiener filtering for noise reduction"""
        try:
            # Wiener filter implementation
            # Estimate noise from the first and last segments
            segment_length = min(sr // 4, len(audio) // 8)  # 0.25 seconds or 1/8 of audio
            
            if len(audio) > 2 * segment_length:
                noise_segments = np.concatenate([
                    audio[:segment_length],
                    audio[-segment_length:]
                ])
                noise_power = np.var(noise_segments)
                
                # Apply Wiener filter
                filtered_audio = wiener(audio, noise=noise_power)
            else:
                # If audio is too short, apply with default parameters
                filtered_audio = wiener(audio)
            
            return filtered_audio
        
        except Exception as e:
            self.logger.warning(f"Wiener filtering failed: {e}")
            return audio
    
    def _calculate_quality_metrics(self, original: np.ndarray, processed: np.ndarray, sr: int) -> Dict[str, float]:
        """Calculate quality metrics comparing original and processed audio"""
        try:
            metrics = {}
            
            # Ensure same length
            min_length = min(len(original), len(processed))
            original = original[:min_length]
            processed = processed[:min_length]
            
            # SNR improvement (approximate)
            original_noise_power = np.var(original[:sr//4]) if len(original) > sr//4 else np.var(original)
            processed_noise_power = np.var(processed[:sr//4]) if len(processed) > sr//4 else np.var(processed)
            
            if original_noise_power > 0 and processed_noise_power > 0:
                original_snr = 10 * np.log10(np.var(original) / original_noise_power)
                processed_snr = 10 * np.log10(np.var(processed) / processed_noise_power)
                metrics['snr_improvement'] = processed_snr - original_snr
            else:
                metrics['snr_improvement'] = 0
            
            # RMS energy
            metrics['rms_energy'] = np.sqrt(np.mean(processed**2))
            
            # Spectral centroid
            spectral_centroids = librosa.feature.spectral_centroid(y=processed, sr=sr)
            metrics['spectral_centroid'] = np.mean(spectral_centroids)
            
            # Zero crossing rate
            zcr = librosa.feature.zero_crossing_rate(processed)
            metrics['zero_crossing_rate'] = np.mean(zcr)
            
            # Mean squared error (lower is better for preservation)
            metrics['mse'] = mean_squared_error(original, processed)
            
            return metrics
        
        except Exception as e:
            self.logger.warning(f"Error calculating quality metrics: {e}")
            return {}
    
    def _generate_preprocessing_report(self, results: Dict[str, Any]):
        """Generate detailed preprocessing comparison report"""
        report_path = os.path.join(self.config.results_dir, 'preprocessing', 'preprocessing_report.md')
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        
        with open(report_path, 'w') as f:
            f.write("# Audio Preprocessing Methods Comparison Report\n\n")
            f.write("## Summary\n\n")
            
            # Create summary table
            f.write("| Method | Processed Files | Processing Time (s) | Avg SNR Improvement | Avg RMS Energy |\n")
            f.write("|--------|----------------|-------------------|-------------------|----------------|\n")
            
            for method_name, method_results in results.items():
                processed_files = method_results['processed_files']
                processing_time = method_results['processing_time']
                
                snr_improvement = method_results['quality_metrics'].get('snr_improvement', {}).get('mean', 'N/A')
                rms_energy = method_results['quality_metrics'].get('rms_energy', {}).get('mean', 'N/A')
                
                if isinstance(snr_improvement, float):
                    snr_improvement = f"{snr_improvement:.3f}"
                if isinstance(rms_energy, float):
                    rms_energy = f"{rms_energy:.3f}"
                
                f.write(f"| {method_name} | {processed_files} | {processing_time:.2f} | {snr_improvement} | {rms_energy} |\n")
            
            f.write("\n## Detailed Results\n\n")
            
            for method_name, method_results in results.items():
                f.write(f"### {method_name.title()}\n\n")
                f.write(f"- **Files processed:** {method_results['processed_files']}\n")
                f.write(f"- **Processing time:** {method_results['processing_time']:.2f} seconds\n")
                f.write(f"- **Errors:** {len(method_results['errors'])}\n\n")
                
                if method_results['quality_metrics']:
                    f.write("**Quality Metrics:**\n\n")
                    for metric_name, metric_stats in method_results['quality_metrics'].items():
                        f.write(f"- **{metric_name}:** Mean={metric_stats['mean']:.4f}, Std={metric_stats['std']:.4f}\n")
                
                f.write("\n")
        
        self.logger.info(f"Preprocessing report generated: {report_path}")
    
    def _create_preprocessing_plots(self, results: Dict[str, Any]):
        """Create comparison plots for preprocessing methods"""
        plots_dir = os.path.join(self.config.plots_dir, 'preprocessing')
        os.makedirs(plots_dir, exist_ok=True)
        
        # Extract data for plotting
        methods = list(results.keys())
        processing_times = [results[method]['processing_time'] for method in methods]
        processed_files = [results[method]['processed_files'] for method in methods]
        
        # Plot 1: Processing time comparison
        plt.figure(figsize=(12, 6))
        plt.subplot(1, 2, 1)
        bars = plt.bar(methods, processing_times)
        plt.title('Processing Time Comparison')
        plt.xlabel('Preprocessing Method')
        plt.ylabel('Time (seconds)')
        plt.xticks(rotation=45, ha='right')
        
        # Add value labels on bars
        for bar, time_val in zip(bars, processing_times):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{time_val:.2f}s', ha='center', va='bottom')
        
        # Plot 2: Quality metrics comparison
        plt.subplot(1, 2, 2)
        
        # Collect SNR improvement data
        snr_improvements = []
        for method in methods:
            snr_data = results[method]['quality_metrics'].get('snr_improvement', {})
            snr_improvements.append(snr_data.get('mean', 0))
        
        bars = plt.bar(methods, snr_improvements)
        plt.title('SNR Improvement Comparison')
        plt.xlabel('Preprocessing Method')
        plt.ylabel('SNR Improvement (dB)')
        plt.xticks(rotation=45, ha='right')
        
        # Add value labels on bars
        for bar, snr_val in zip(bars, snr_improvements):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{snr_val:.2f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'preprocessing_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # Create detailed quality metrics heatmap
        self._create_quality_metrics_heatmap(results, plots_dir)
        
        self.logger.info(f"Preprocessing plots saved in: {plots_dir}")
    
    def _create_quality_metrics_heatmap(self, results: Dict[str, Any], plots_dir: str):
        """Create heatmap of quality metrics"""
        metrics_names = ['snr_improvement', 'rms_energy', 'spectral_centroid', 'zero_crossing_rate']
        methods = list(results.keys())
        
        # Create data matrix
        data_matrix = []
        for method in methods:
            method_metrics = []
            for metric in metrics_names:
                metric_data = results[method]['quality_metrics'].get(metric, {})
                method_metrics.append(metric_data.get('mean', 0))
            data_matrix.append(method_metrics)
        
        # Create heatmap
        plt.figure(figsize=(10, 8))
        df = pd.DataFrame(data_matrix, index=methods, columns=metrics_names)
        
        sns.heatmap(df, annot=True, cmap='viridis', fmt='.4f', cbar_kws={'label': 'Metric Value'})
        plt.title('Preprocessing Methods Quality Metrics Heatmap')
        plt.xlabel('Quality Metrics')
        plt.ylabel('Preprocessing Methods')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'quality_metrics_heatmap.png'), dpi=300, bbox_inches='tight')
        plt.close()

# Add missing import
import time