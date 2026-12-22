import os
import numpy as np
import pandas as pd
import librosa
from scipy import signal
from scipy.stats import skew, kurtosis
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.preprocessing import StandardScaler
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("Warning: TensorFlow not available. Deep learning features will be disabled.")
import pywt  # PyWavelets for wavelet transform
from typing import Dict, List, Tuple, Any, Optional
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import time
warnings.filterwarnings('ignore')

from config import config, logger

class FeatureExtractor:
    """Advanced feature extraction methods with comparison capabilities"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logger
        self.extraction_methods = {
            'mfcc': self.extract_mfcc,
            'mel_spectrogram': self.extract_mel_spectrogram,
            'spectral_features': self.extract_spectral_features,
            'chroma_cqt': self.extract_chroma_cqt,
            'tonnetz': self.extract_tonnetz,
            'wavelet': self.extract_wavelet_features,
            'deep_features': self.extract_deep_features,
            'combined_features': self.extract_combined_features
        }
        
        # Initialize deep feature extractor
        self.deep_feature_model = None
        
    def compare_all_methods(self) -> Dict[str, Any]:
        """Compare all feature extraction methods"""
        self.logger.info("Starting feature extraction methods comparison...")
        
        # Load sample data
        from data_loader import DataLoader
        data_loader = DataLoader(self.config)
        dataset_info = data_loader.load_dataset()
        
        # Get sample files for comparison
        sample_files = dataset_info['files'][:30]  # Adjust sample size
        sample_labels = dataset_info['labels'][:30]
        
        comparison_results = {}
        all_features = {}  # Store features for cross-method comparison
        
        for method_name in self.config.feature_methods:
            self.logger.info(f"Extracting features using: {method_name}")
            
            method_results = {
                'method': method_name,
                'extracted_files': 0,
                'extraction_time': 0,
                'feature_dimensions': 0,
                'feature_statistics': {},
                'separability_metrics': {},
                'errors': []
            }
            
            start_time = time.time()
            extracted_features = []
            valid_labels = []
            
            for file_path, label in tqdm(zip(sample_files, sample_labels), 
                                       desc=f"Extracting {method_name}", 
                                       total=len(sample_files)):
                try:
                    # Load audio
                    audio, sr = data_loader.load_audio_file(file_path)
                    
                    # Extract features
                    features = self.extraction_methods[method_name](audio, sr)
                    
                    if features is not None and len(features) > 0:
                        extracted_features.append(features)
                        valid_labels.append(label)
                        method_results['extracted_files'] += 1
                    
                except Exception as e:
                    method_results['errors'].append(f"{file_path}: {str(e)}")
                    self.logger.warning(f"Error extracting features from {file_path}: {e}")
            
            method_results['extraction_time'] = time.time() - start_time
            
            if extracted_features:
                # Convert to numpy array
                features_array = np.array(extracted_features)
                method_results['feature_dimensions'] = features_array.shape[1] if len(features_array.shape) > 1 else 1
                
                # Calculate feature statistics
                method_results['feature_statistics'] = self._calculate_feature_statistics(features_array)
                
                # Calculate separability metrics
                method_results['separability_metrics'] = self._calculate_separability_metrics(
                    features_array, valid_labels
                )
                
                # Store for cross-method comparison
                all_features[method_name] = {
                    'features': features_array,
                    'labels': valid_labels
                }
            
            comparison_results[method_name] = method_results
        
        # Generate reports and plots
        self._generate_feature_extraction_report(comparison_results)
        self._create_feature_extraction_plots(comparison_results, all_features)
        
        self.logger.info("Feature extraction comparison completed")
        return comparison_results
    
    def extract_mfcc(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Extract MFCC features with advanced parameters"""
        try:
            # Standard MFCC
            mfcc = librosa.feature.mfcc(
                y=audio, sr=sr, 
                n_mfcc=self.config.mfcc_n_coeffs,
                n_fft=self.config.n_fft,
                hop_length=self.config.hop_length
            )
            
            # Delta and delta-delta features
            mfcc_delta = librosa.feature.delta(mfcc)
            mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
            
            # Combine all MFCC features
            mfcc_features = np.vstack([mfcc, mfcc_delta, mfcc_delta2])
            
            # Statistical features across time
            mfcc_stats = np.array([
                np.mean(mfcc_features, axis=1),
                np.std(mfcc_features, axis=1),
                np.median(mfcc_features, axis=1),
                np.max(mfcc_features, axis=1),
                np.min(mfcc_features, axis=1),
                skew(mfcc_features, axis=1),
                kurtosis(mfcc_features, axis=1)
            ]).flatten()
            
            return mfcc_stats
            
        except Exception as e:
            self.logger.error(f"MFCC extraction failed: {e}")
            return np.array([])
    
    def extract_mel_spectrogram(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Extract Mel-spectrogram features"""
        try:
            # Mel-spectrogram
            mel_spec = librosa.feature.melspectrogram(
                y=audio, sr=sr,
                n_mels=self.config.n_mels,
                n_fft=self.config.n_fft,
                hop_length=self.config.hop_length
            )
            
            # Convert to log scale
            log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
            
            # Statistical features
            mel_stats = np.array([
                np.mean(log_mel_spec, axis=1),
                np.std(log_mel_spec, axis=1),
                np.median(log_mel_spec, axis=1),
                np.max(log_mel_spec, axis=1),
                np.min(log_mel_spec, axis=1),
                skew(log_mel_spec, axis=1),
                kurtosis(log_mel_spec, axis=1),
                np.percentile(log_mel_spec, 25, axis=1),
                np.percentile(log_mel_spec, 75, axis=1)
            ]).flatten()
            
            return mel_stats
            
        except Exception as e:
            self.logger.error(f"Mel-spectrogram extraction failed: {e}")
            return np.array([])
    
    def extract_spectral_features(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Extract comprehensive spectral features with advanced techniques"""
        try:
            features = []
            
            # Advanced spectral features
            spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
            features.extend([np.mean(spectral_centroids), np.std(spectral_centroids), 
                           np.median(spectral_centroids), skew(spectral_centroids), kurtosis(spectral_centroids)])
            
            # Spectral bandwidth
            spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)[0]
            features.extend([np.mean(spectral_bandwidth), np.std(spectral_bandwidth)])
            
            # Spectral rolloff
            spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)[0]
            features.extend([np.mean(spectral_rolloff), np.std(spectral_rolloff)])
            
            # Zero crossing rate with advanced statistics
            zcr = librosa.feature.zero_crossing_rate(audio)[0]
            features.extend([np.mean(zcr), np.std(zcr), np.median(zcr), 
                           skew(zcr), kurtosis(zcr)])
            
            # Spectral contrast (enhanced)
            spectral_contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)
            features.extend(np.mean(spectral_contrast, axis=1))
            features.extend(np.std(spectral_contrast, axis=1))
            
            # Spectral flatness
            spectral_flatness = librosa.feature.spectral_flatness(y=audio)[0]
            features.extend([np.mean(spectral_flatness), np.std(spectral_flatness)])
            
            # Harmonic-to-noise ratio
            harmonic, percussive = librosa.effects.hpss(audio)
            hnr = np.mean(harmonic**2) / (np.mean(percussive**2) + 1e-10)
            features.append(hnr)
            
            # Spectral energy distribution
            stft = librosa.stft(audio)
            magnitude = np.abs(stft)
            
            # Energy in different frequency bands
            freq_bins = magnitude.shape[0]
            low_freq = magnitude[:freq_bins//4].sum()
            mid_freq = magnitude[freq_bins//4:3*freq_bins//4].sum()
            high_freq = magnitude[3*freq_bins//4:].sum()
            total_energy = low_freq + mid_freq + high_freq + 1e-10
            
            features.extend([low_freq/total_energy, mid_freq/total_energy, high_freq/total_energy])
            
            return np.array(features)
            
        except Exception as e:
            self.logger.error(f"Spectral features extraction failed: {e}")
            return np.array([])
            
            # Spectral bandwidth
            spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)[0]
            features.extend([np.mean(spectral_bandwidth), np.std(spectral_bandwidth)])
            
            # Spectral rolloff
            spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)[0]
            features.extend([np.mean(spectral_rolloff), np.std(spectral_rolloff)])
            
            # Spectral contrast
            spectral_contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)
            for i in range(spectral_contrast.shape[0]):
                features.extend([np.mean(spectral_contrast[i]), np.std(spectral_contrast[i])])
            
            # Zero crossing rate
            zcr = librosa.feature.zero_crossing_rate(audio)[0]
            features.extend([np.mean(zcr), np.std(zcr)])
            
            # Spectral flatness
            spectral_flatness = librosa.feature.spectral_flatness(y=audio)[0]
            features.extend([np.mean(spectral_flatness), np.std(spectral_flatness)])
            
            # Root Mean Square Energy
            rms = librosa.feature.rms(y=audio)[0]
            features.extend([np.mean(rms), np.std(rms)])
            
            return np.array(features)
            
        except Exception as e:
            self.logger.error(f"Spectral features extraction failed: {e}")
            return np.array([])
    
    def extract_chroma_cqt(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Extract Chroma CQT features"""
        try:
            chroma_cqt = librosa.feature.chroma_cqt(y=audio, sr=sr)
            
            chroma_stats = np.array([
                np.mean(chroma_cqt, axis=1),
                np.std(chroma_cqt, axis=1),
                np.median(chroma_cqt, axis=1),
                np.max(chroma_cqt, axis=1),
                np.min(chroma_cqt, axis=1),
                skew(chroma_cqt, axis=1),
                kurtosis(chroma_cqt, axis=1)
            ]).flatten()
            
            return chroma_stats
            
        except Exception as e:
            self.logger.error(f"Chroma CQT extraction failed: {e}")
            return np.array([])
    
    def extract_tonnetz(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Extract Tonnetz features"""
        try:
            tonnetz = librosa.feature.tonnetz(y=audio, sr=sr)
            
            tonnetz_stats = np.array([
                np.mean(tonnetz, axis=1),
                np.std(tonnetz, axis=1),
                np.median(tonnetz, axis=1),
                np.max(tonnetz, axis=1),
                np.min(tonnetz, axis=1),
                skew(tonnetz, axis=1),
                kurtosis(tonnetz, axis=1)
            ]).flatten()
            
            return tonnetz_stats
            
        except Exception as e:
            self.logger.error(f"Tonnetz extraction failed: {e}")
            return np.array([])
    
    def extract_wavelet_features(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Extract wavelet transform features"""
        try:
            features = []
            wavelets = ['db4', 'db8', 'haar', 'coif4']
            
            for wavelet in wavelets:
                try:
                    coeffs = pywt.wavedec(audio, wavelet, level=5)
                    
                    for coeff in coeffs:
                        if len(coeff) > 0:
                            features.extend([
                                np.mean(coeff),
                                np.std(coeff),
                                np.median(coeff),
                                np.max(coeff),
                                np.min(coeff),
                                skew(coeff),
                                kurtosis(coeff),
                                np.sum(coeff**2)  # Energy
                            ])
                
                except Exception as e:
                    self.logger.warning(f"Wavelet {wavelet} failed: {e}")
                    continue
            
            return np.array(features) if features else np.array([])
            
        except Exception as e:
            self.logger.error(f"Wavelet features extraction failed: {e}")
            return np.array([])
    
    def extract_deep_features(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Extract deep learning features"""
        try:
            if self.deep_feature_model is None:
                self.deep_feature_model = self._create_deep_feature_extractor()
            
            # Convert audio to mel-spectrogram
            mel_spec = librosa.feature.melspectrogram(
                y=audio, sr=sr,
                n_mels=128,
                n_fft=self.config.n_fft,
                hop_length=self.config.hop_length
            )
            
            log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
            log_mel_spec = (log_mel_spec - np.mean(log_mel_spec)) / (np.std(log_mel_spec) + 1e-8)
            
            # Ensure fixed size
            target_frames = 128
            if log_mel_spec.shape[1] < target_frames:
                pad_width = target_frames - log_mel_spec.shape[1]
                log_mel_spec = np.pad(log_mel_spec, ((0, 0), (0, pad_width)), mode='constant')
            else:
                log_mel_spec = log_mel_spec[:, :target_frames]
            
            input_data = log_mel_spec[np.newaxis, :, :, np.newaxis]
            if self.tf_available and self.deep_feature_model is not None:
                deep_features = self.deep_feature_model.predict(input_data, verbose=0)
            else:
                deep_features = np.zeros((1, 128))
            
            return deep_features.flatten()
            
        except Exception as e:
            self.logger.error(f"Deep features extraction failed: {e}")
            return np.array([])
    
    def extract_combined_features(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Extract combined features from multiple methods"""
        try:
            all_features = []
            methods_to_combine = ['mfcc', 'spectral_features', 'chroma_cqt', 'tonnetz']
            
            for method in methods_to_combine:
                if method in self.extraction_methods:
                    features = self.extraction_methods[method](audio, sr)
                    if features is not None and len(features) > 0:
                        all_features.extend(features)
            
            return np.array(all_features) if all_features else np.array([])
            
        except Exception as e:
            self.logger.error(f"Combined features extraction failed: {e}")
            return np.array([])
    
    def _create_deep_feature_extractor(self):
        """Create enhanced CNN for deep feature extraction with state-of-the-art architecture"""
        if not self.tf_available:
            self.logger.warning("TensorFlow not available. Deep feature extraction disabled.")
            return None
            
        try:
            # Build a much more sophisticated CNN architecture
            model = models.Sequential([
                # First convolutional block with residual connections concept
                layers.Conv2D(64, (3, 3), activation='relu', input_shape=(128, 128, 1), padding='same'),
                layers.BatchNormalization(),
                layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
                layers.BatchNormalization(),
                layers.MaxPooling2D((2, 2)),
                layers.Dropout(0.25),
                
                # Second convolutional block
                layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
                layers.BatchNormalization(),
                layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
                layers.BatchNormalization(),
                layers.MaxPooling2D((2, 2)),
                layers.Dropout(0.25),
                
                # Third convolutional block
                layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
                layers.BatchNormalization(),
                layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
                layers.BatchNormalization(),
                layers.MaxPooling2D((2, 2)),
                layers.Dropout(0.25),
                
                # Fourth convolutional block
                layers.Conv2D(512, (3, 3), activation='relu', padding='same'),
                layers.BatchNormalization(),
                layers.GlobalAveragePooling2D(),
                
                # Dense feature extraction layers
                layers.Dense(1024, activation='relu'),
                layers.BatchNormalization(),
                layers.Dropout(0.5),
                layers.Dense(512, activation='relu'),
                layers.BatchNormalization(),
                layers.Dropout(0.5),
                layers.Dense(256, activation='relu'),
                layers.BatchNormalization(),
                layers.Dropout(0.3),
                layers.Dense(128, activation='relu'),  # Rich feature representation
                layers.Dense(64, activation='linear')  # Final feature vector
            ])
            
            # Compile for potential training
            model.compile(optimizer='adam', loss='mse')
            
            # Pre-train on synthetic data to learn meaningful representations
            self.logger.info("Pre-training deep feature extractor...")
            
            # Generate synthetic spectrograms with different patterns
            synthetic_data = []
            for i in range(500):
                # Create varied synthetic spectrograms
                base_pattern = np.random.randn(128, 128)
                
                # Add frequency patterns
                freq_pattern = np.sin(np.linspace(0, 2*np.pi*np.random.randint(1, 10), 128))
                base_pattern += freq_pattern[:, np.newaxis]
                
                # Add temporal patterns
                temp_pattern = np.sin(np.linspace(0, 2*np.pi*np.random.randint(1, 5), 128))
                base_pattern += temp_pattern[np.newaxis, :]
                
                # Normalize
                base_pattern = (base_pattern - np.mean(base_pattern)) / (np.std(base_pattern) + 1e-8)
                synthetic_data.append(base_pattern)
            
            synthetic_data = np.array(synthetic_data).reshape(-1, 128, 128, 1)
            
            # Self-supervised pre-training (autoencoder style)
            model.fit(synthetic_data, synthetic_data.reshape(len(synthetic_data), -1), 
                     epochs=5, batch_size=32, verbose=0)
            
            self.logger.info("Deep feature extractor pre-training completed")
            return model
            
        except Exception as e:
            self.logger.error(f"Failed to create enhanced deep feature extractor: {e}")
            # Fallback to original simpler model
            try:
                model = models.Sequential([
                    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 1)),
                    layers.MaxPooling2D((2, 2)),
                    layers.Conv2D(64, (3, 3), activation='relu'),
                    layers.MaxPooling2D((2, 2)),
                    layers.Conv2D(64, (3, 3), activation='relu'),
                    layers.GlobalAveragePooling2D(),
                    layers.Dense(64, activation='relu'),
                    layers.Dense(32, activation='relu')
                ])
                return model
            except:
                return None
    
    def _calculate_feature_statistics(self, features: np.ndarray) -> Dict[str, float]:
        """Calculate statistical properties of extracted features"""
        try:
            stats = {
                'mean': np.mean(features),
                'std': np.std(features),
                'min': np.min(features),
                'max': np.max(features),
                'median': np.median(features),
                'skewness': float(skew(features.flatten())),
                'kurtosis': float(kurtosis(features.flatten())),
                'variance': np.var(features),
                'range': np.max(features) - np.min(features)
            }
            
            return stats
            
        except Exception as e:
            self.logger.error(f"Error calculating feature statistics: {e}")
            return {}
    
    def _calculate_separability_metrics(self, features: np.ndarray, labels: List[str]) -> Dict[str, float]:
        """Calculate class separability metrics"""
        try:
            from sklearn.metrics import silhouette_score
            from sklearn.preprocessing import LabelEncoder
            
            le = LabelEncoder()
            encoded_labels = le.fit_transform(labels)
            
            metrics = {}
            
            if encoded_labels is not None and len(np.unique(encoded_labels)) > 1:
                silhouette = silhouette_score(features, encoded_labels)
                metrics['silhouette_score'] = silhouette
            else:
                metrics['silhouette_score'] = 0.0
            
            return metrics
            
        except Exception as e:
            self.logger.error(f"Error calculating separability metrics: {e}")
            return {}
    
    def _generate_feature_extraction_report(self, results: Dict[str, Any]):
        """Generate feature extraction comparison report"""
        report_path = os.path.join(self.config.results_dir, 'features', 'feature_extraction_report.md')
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        
        with open(report_path, 'w') as f:
            f.write("# Feature Extraction Methods Comparison Report\n\n")
            f.write("## Summary\n\n")
            
            f.write("| Method | Files Processed | Extraction Time (s) | Feature Dimensions | Silhouette Score |\n")
            f.write("|--------|----------------|-------------------|-------------------|------------------|\n")
            
            for method_name, method_results in results.items():
                processed_files = method_results.get('extracted_files', 0)
                extraction_time = method_results.get('extraction_time', 0)
                feature_dims = method_results.get('feature_dimensions', 0)
                
                silhouette = method_results.get('separability_metrics', {}).get('silhouette_score', 'N/A')
                if isinstance(silhouette, float):
                    silhouette = f"{silhouette:.3f}"
                
                f.write(f"| {method_name} | {processed_files} | {extraction_time:.2f} | {feature_dims} | {silhouette} |\n")
            
        self.logger.info(f"Feature extraction report generated: {report_path}")
    
    def _create_feature_extraction_plots(self, results: Dict[str, Any], all_features: Dict[str, Any]):
        """Create feature extraction comparison plots"""
        plots_dir = os.path.join(self.config.plots_dir, 'features')
        os.makedirs(plots_dir, exist_ok=True)
        
        methods = list(results.keys())
        extraction_times = [results[method]['extraction_time'] for method in methods]
        feature_dimensions = [results[method]['feature_dimensions'] for method in methods]
        
        # Plot comparison
        plt.figure(figsize=(15, 6))
        
        plt.subplot(1, 2, 1)
        plt.bar(methods, extraction_times)
        plt.title('Feature Extraction Time Comparison')
        plt.xlabel('Feature Extraction Method')
        plt.ylabel('Time (seconds)')
        plt.xticks(rotation=45, ha='right')
        
        plt.subplot(1, 2, 2)
        plt.bar(methods, feature_dimensions)
        plt.title('Feature Dimensions Comparison')
        plt.xlabel('Feature Extraction Method')
        plt.ylabel('Number of Features')
        plt.xticks(rotation=45, ha='right')
        
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'feature_extraction_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Feature extraction plots saved in: {plots_dir}")