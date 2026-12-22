"""
Enhanced Preprocessing Module for Phase-2 Implementation
PhD Research by Lily - Animal Sound Detection Framework

This module implements comprehensive audio preprocessing techniques including:
1. Dataset preparation & quality assessment
2. Sound analysis & spectrogram generation
3. Environmental noise suppression
4. Species-specific sound augmentation
"""

import os
import numpy as np
import librosa
import scipy.signal
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from typing import Dict, List, Tuple, Any, Optional
import warnings
warnings.filterwarnings('ignore')

try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

from tqdm import tqdm
import pandas as pd
from config import config, logger
from audio_utils import load_audio_robust

class EnhancedPreprocessor:
    """Enhanced audio preprocessing with Phase-2 capabilities"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logger
        self.quality_metrics = {}
        self.noise_profiles = {}
        
    def assess_dataset_quality(self, audio_files: List[str]) -> Dict[str, Any]:
        """Comprehensive dataset quality assessment"""
        self.logger.info("Performing comprehensive dataset quality assessment...")
        
        quality_report = {
            'total_files': len(audio_files),
            'corrupted_files': [],
            'quality_metrics': {
                'snr_distribution': [],
                'duration_distribution': [],
                'amplitude_distribution': [],
                'frequency_content': [],
                'noise_levels': []
            },
            'recommendations': []
        }
        
        for file_path in tqdm(audio_files[:100], desc="Quality Assessment"):
            try:
                audio, sr = load_audio_robust(file_path, target_sr=self.config.sample_rate)
                
                if audio is None or len(audio) == 0:
                    quality_report['corrupted_files'].append(file_path)
                    continue
                
                # SNR calculation
                snr = self._calculate_snr(audio)
                quality_report['quality_metrics']['snr_distribution'].append(snr)
                
                # Duration analysis
                duration = len(audio) / sr
                quality_report['quality_metrics']['duration_distribution'].append(duration)
                
                # Amplitude analysis
                max_amplitude = np.max(np.abs(audio))
                quality_report['quality_metrics']['amplitude_distribution'].append(max_amplitude)
                
                # Frequency content analysis
                freq_content = self._analyze_frequency_content(audio, sr)
                quality_report['quality_metrics']['frequency_content'].append(freq_content)
                
                # Noise level assessment
                noise_level = self._estimate_noise_level(audio)
                quality_report['quality_metrics']['noise_levels'].append(noise_level)
                
            except Exception as e:
                self.logger.warning(f"Quality assessment failed for {file_path}: {e}")
                quality_report['corrupted_files'].append(file_path)
        
        # Generate recommendations
        quality_report['recommendations'] = self._generate_quality_recommendations(quality_report)
        
        # Save quality report
        self._save_quality_report(quality_report)
        
        self.logger.info(f"Quality assessment completed. Found {len(quality_report['corrupted_files'])} corrupted files")
        return quality_report
    
    def generate_multi_resolution_spectrograms(self, audio: np.ndarray, sr: int) -> Dict[str, np.ndarray]:
        """Generate multi-resolution spectrograms for comprehensive analysis"""
        spectrograms = {}
        
        for i, (n_fft, hop_length) in enumerate(self.config.spectrogram_resolutions):
            try:
                # STFT-based spectrogram
                D = librosa.stft(audio, n_fft=n_fft, hop_length=hop_length)
                magnitude = np.abs(D)
                phase = np.angle(D)
                
                spectrograms[f'magnitude_{i}'] = magnitude
                spectrograms[f'phase_{i}'] = phase
                
                # Mel-spectrogram
                mel_spec = librosa.feature.melspectrogram(
                    y=audio, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=self.config.n_mels
                )
                spectrograms[f'mel_{i}'] = mel_spec
                
                # Log-mel spectrogram
                log_mel = librosa.power_to_db(mel_spec, ref=np.max)
                spectrograms[f'log_mel_{i}'] = log_mel
                
            except Exception as e:
                self.logger.warning(f"Spectrogram generation failed for resolution {i}: {e}")
                continue
        
        return spectrograms
    
    def suppress_environmental_noise(self, audio: np.ndarray, sr: int, method: str = 'hybrid') -> np.ndarray:
        """Advanced environmental noise suppression"""
        self.logger.debug(f"Applying noise suppression: {method}")
        
        try:
            if method == 'spectral_subtraction':
                return self._spectral_subtraction(audio, sr)
            elif method == 'wiener_filtering':
                return self._wiener_filtering(audio, sr)
            elif method == 'hybrid_denoising':
                return self._hybrid_denoising_approach(audio, sr)
            else:
                self.logger.warning(f"Unknown noise suppression method: {method}")
                return audio
                
        except Exception as e:
            self.logger.error(f"Noise suppression failed for method {method}: {e}")
            return audio
    
    def species_specific_augmentation(self, audio: np.ndarray, sr: int, species: str) -> List[np.ndarray]:
        """Species-specific audio augmentation techniques"""
        augmented_samples = [audio]  # Include original
        
        try:
            # Species-specific parameters
            aug_params = self._get_species_augmentation_params(species)
            
            # Time stretching (species-specific)
            for rate in aug_params['time_stretch_rates']:
                try:
                    stretched = librosa.effects.time_stretch(audio, rate=rate)
                    # Ensure same length as original
                    if len(stretched) > len(audio):
                        stretched = stretched[:len(audio)]
                    else:
                        stretched = np.pad(stretched, (0, len(audio) - len(stretched)))
                    augmented_samples.append(stretched)
                except:
                    continue
            
            # Pitch shifting (species-specific)
            for n_steps in aug_params['pitch_shift_steps']:
                try:
                    pitched = librosa.effects.pitch_shift(audio, sr=sr, n_steps=n_steps)
                    augmented_samples.append(pitched)
                except:
                    continue
            
            # Environmental noise addition
            for noise_type in aug_params['environmental_noises']:
                try:
                    noisy = self._add_environmental_noise(audio, noise_type)
                    augmented_samples.append(noisy)
                except:
                    continue
            
        except Exception as e:
            self.logger.error(f"Species-specific augmentation failed for {species}: {e}")
        
        # Limit to augmentation factor
        if len(augmented_samples) > self.config.augmentation_factor:
            augmented_samples = augmented_samples[:self.config.augmentation_factor]
        
        return augmented_samples
    
    def save_preprocessed_features_to_csv(self, features_dict: Dict[str, Any], output_dir: str):
        """Save preprocessed features to CSV files for easy analysis"""
        try:
            os.makedirs(output_dir, exist_ok=True)
            
            for method_name, results in features_dict.items():
                if 'features' in results and 'labels' in results:
                    features = results['features']
                    labels = results['labels']
                    
                    # Create DataFrame
                    feature_cols = [f'feature_{i:04d}' for i in range(features.shape[1])]
                    df = pd.DataFrame(features, columns=feature_cols)
                    df['label'] = labels
                    df['preprocessing_method'] = method_name
                    
                    # Save to CSV
                    csv_path = os.path.join(output_dir, f'{method_name}_features.csv')
                    df.to_csv(csv_path, index=False)
                    
                    self.logger.info(f"Saved {method_name} features to {csv_path}")
                    
        except Exception as e:
            self.logger.error(f"Failed to save preprocessed features to CSV: {e}")
    
    # Helper methods
    def _calculate_snr(self, audio: np.ndarray) -> float:
        """Calculate Signal-to-Noise Ratio"""
        try:
            signal_power = np.mean(audio ** 2)
            audio_abs = np.abs(audio)
            noise_threshold = np.percentile(audio_abs, 10)
            noise_segments = audio[audio_abs <= noise_threshold]
            noise_power = np.mean(noise_segments ** 2) if len(noise_segments) > 0 else 1e-10
            snr = 10 * np.log10(signal_power / (noise_power + 1e-10))
            return snr
        except:
            return 0.0
    
    def _analyze_frequency_content(self, audio: np.ndarray, sr: int) -> Dict[str, float]:
        """Analyze frequency content distribution"""
        try:
            freqs, psd = scipy.signal.welch(audio, sr, nperseg=1024)
            low_freq = np.sum(psd[freqs <= 1000])
            mid_freq = np.sum(psd[(freqs > 1000) & (freqs <= 4000)])
            high_freq = np.sum(psd[freqs > 4000])
            total_power = low_freq + mid_freq + high_freq
            
            return {
                'low_freq_ratio': low_freq / (total_power + 1e-10),
                'mid_freq_ratio': mid_freq / (total_power + 1e-10),
                'high_freq_ratio': high_freq / (total_power + 1e-10),
                'spectral_entropy': -np.sum(psd * np.log(psd + 1e-10))
            }
        except:
            return {'low_freq_ratio': 0, 'mid_freq_ratio': 0, 'high_freq_ratio': 0, 'spectral_entropy': 0}
    
    def _estimate_noise_level(self, audio: np.ndarray) -> float:
        """Estimate background noise level"""
        try:
            audio_abs = np.abs(audio)
            noise_threshold = np.percentile(audio_abs, 15)
            noise_segments = audio[audio_abs <= noise_threshold]
            return np.std(noise_segments) if len(noise_segments) > 0 else 0.0
        except:
            return 0.0
    
    def _generate_quality_recommendations(self, quality_report: Dict[str, Any]) -> List[str]:
        """Generate quality improvement recommendations"""
        recommendations = []
        
        try:
            metrics = quality_report['quality_metrics']
            
            if len(metrics['snr_distribution']) > 0:
                avg_snr = np.mean(metrics['snr_distribution'])
                if avg_snr < 10:
                    recommendations.append("Low SNR detected. Consider noise reduction preprocessing.")
            
            corruption_rate = len(quality_report['corrupted_files']) / quality_report['total_files']
            if corruption_rate > 0.05:
                recommendations.append(f"High corruption rate ({corruption_rate:.2%}). Review data collection process.")
                
        except Exception as e:
            self.logger.error(f"Failed to generate recommendations: {e}")
        
        return recommendations
    
    def _save_quality_report(self, quality_report: Dict[str, Any]):
        """Save quality assessment report"""
        try:
            report_path = os.path.join(self.config.results_dir, 'preprocessing', 'quality_assessment.json')
            os.makedirs(os.path.dirname(report_path), exist_ok=True)
            
            # Convert numpy arrays to lists for JSON serialization
            serializable_report = {}
            for key, value in quality_report.items():
                if key == 'quality_metrics':
                    serializable_report[key] = {}
                    for metric_key, metric_value in value.items():
                        if isinstance(metric_value, (list, np.ndarray)):
                            serializable_report[key][metric_key] = np.array(metric_value).tolist()
                        else:
                            serializable_report[key][metric_key] = metric_value
                else:
                    serializable_report[key] = value
            
            import json
            with open(report_path, 'w') as f:
                json.dump(serializable_report, f, indent=4)
                
            self.logger.info(f"Quality report saved: {report_path}")
            
        except Exception as e:
            self.logger.error(f"Failed to save quality report: {e}")
    
    def _spectral_subtraction(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Spectral subtraction for noise reduction"""
        try:
            # Estimate noise from first 0.5 seconds
            noise_samples = int(0.5 * sr)
            noise_segment = audio[:min(noise_samples, len(audio)//4)]
            
            # Compute STFT
            D = librosa.stft(audio, n_fft=self.config.n_fft, hop_length=self.config.hop_length)
            magnitude = np.abs(D)
            phase = np.angle(D)
            
            # Estimate noise spectrum
            D_noise = librosa.stft(noise_segment, n_fft=self.config.n_fft, hop_length=self.config.hop_length)
            noise_magnitude = np.mean(np.abs(D_noise), axis=1, keepdims=True)
            
            # Spectral subtraction
            alpha = 2.0
            enhanced_magnitude = magnitude - alpha * noise_magnitude
            spectral_floor = 0.1 * magnitude
            enhanced_magnitude = np.maximum(enhanced_magnitude, spectral_floor)
            
            # Reconstruct signal
            enhanced_stft = enhanced_magnitude * np.exp(1j * phase)
            enhanced_audio = librosa.istft(enhanced_stft, hop_length=self.config.hop_length)
            
            return enhanced_audio
            
        except Exception as e:
            self.logger.error(f"Spectral subtraction failed: {e}")
            return audio
    
    def _wiener_filtering(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Wiener filtering for noise reduction"""
        try:
            stft = librosa.stft(audio, n_fft=self.config.n_fft, hop_length=self.config.hop_length)
            magnitude = np.abs(stft)
            
            # Simple noise PSD estimation
            noise_psd = np.mean(magnitude[:, :5], axis=1, keepdims=True)
            signal_psd = np.mean(magnitude, axis=1, keepdims=True)
            
            # Wiener filter
            wiener_filter = signal_psd / (signal_psd + noise_psd + 1e-10)
            
            # Apply filter
            filtered_stft = stft * wiener_filter
            filtered_audio = librosa.istft(filtered_stft, hop_length=self.config.hop_length)
            
            return filtered_audio
            
        except Exception as e:
            self.logger.error(f"Wiener filtering failed: {e}")
            return audio
    
    def _hybrid_denoising_approach(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Hybrid denoising combining multiple techniques"""
        try:
            # Step 1: Spectral subtraction
            denoised_1 = self._spectral_subtraction(audio, sr)
            
            # Step 2: Wiener filtering
            denoised_2 = self._wiener_filtering(denoised_1, sr)
            
            # Step 3: Smoothing
            from scipy.ndimage import gaussian_filter1d
            denoised_3 = gaussian_filter1d(denoised_2, sigma=1.0)
            
            return denoised_3
            
        except Exception as e:
            self.logger.error(f"Hybrid denoising failed: {e}")
            return audio
    
    def _get_species_augmentation_params(self, species: str) -> Dict[str, Any]:
        """Get species-specific augmentation parameters"""
        default_params = {
            'time_stretch_rates': [0.9, 1.1],
            'pitch_shift_steps': [-2, 2],
            'environmental_noises': ['forest', 'urban']
        }
        
        # Species-specific overrides
        species_params = {
            'Cow': {
                'time_stretch_rates': [0.8, 1.2],
                'pitch_shift_steps': [-3, 3],
                'environmental_noises': ['barn', 'field'],
            },
            'Lion': {
                'time_stretch_rates': [0.9, 1.1],
                'pitch_shift_steps': [-1, 1],
                'environmental_noises': ['savanna', 'wind'],
            }
        }
        
        if species in species_params:
            params = default_params.copy()
            params.update(species_params[species])
            return params
        
        return default_params
    
    def _add_environmental_noise(self, audio: np.ndarray, noise_type: str) -> np.ndarray:
        """Add environmental noise to audio"""
        try:
            noise_level = 0.01
            
            if noise_type == 'forest':
                noise = np.random.normal(0, noise_level, len(audio))
                noise += 0.005 * np.sin(2 * np.pi * np.random.uniform(50, 200) * 
                                       np.arange(len(audio)) / self.config.sample_rate)
            elif noise_type == 'urban':
                noise = np.random.normal(0, noise_level * 2, len(audio))
            else:
                noise = np.random.normal(0, noise_level, len(audio))
            
            return audio + noise
            
        except:
            return audio