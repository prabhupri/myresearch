"""Enhanced feature extraction module with comprehensive audio feature engineering - Version 2"""

import numpy as np
import pandas as pd
import librosa
import scipy.signal
import scipy.stats
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.decomposition import FastICA
from sklearn.ensemble import RandomForestClassifier
from typing import Dict, List, Tuple, Optional, Any, Union
import os
import logging
import warnings
warnings.filterwarnings('ignore')

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

try:
    import umap.umap_ as umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False

from tqdm import tqdm
from config import config, logger
from audio_utils import load_audio_robust

class EnhancedFeatureExtractor:
    """Enhanced feature extraction with comprehensive audio feature engineering"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logger
        self.feature_importance_scores = {}
        self.selected_features = {}
        
    def extract_comprehensive_audio_features(self, audio: np.ndarray, sr: int) -> Dict[str, np.ndarray]:
        """Extract comprehensive set of audio features"""
        features = {}
        
        try:
            # Time domain features
            features.update(self._extract_time_domain_features(audio, sr))
            
            # Frequency domain features
            features.update(self._extract_frequency_domain_features(audio, sr))
            
            # Advanced features
            features.update(self._extract_advanced_features(audio, sr))
            
            # Perceptual and psychoacoustic features
            if hasattr(self.config, 'perceptual_features') and self.config.perceptual_features:
                features.update(self._extract_perceptual_features(audio, sr))
            
            if hasattr(self.config, 'psychoacoustic_features') and self.config.psychoacoustic_features:
                features.update(self._extract_psychoacoustic_features(audio, sr))
            
            # Harmonic analysis
            if hasattr(self.config, 'harmonic_analysis') and self.config.harmonic_analysis:
                features.update(self._extract_harmonic_features(audio, sr))
                
        except Exception as e:
            self.logger.error(f"Feature extraction failed: {e}")
            
        return features
    
    def _extract_time_domain_features(self, audio: np.ndarray, sr: int) -> Dict[str, np.ndarray]:
        """Extract time domain features"""
        features = {}
        
        try:
            # Zero Crossing Rate
            zcr = librosa.feature.zero_crossing_rate(audio, frame_length=2048, hop_length=512)[0]
            features['zcr_mean'] = np.array([np.mean(zcr)])
            features['zcr_std'] = np.array([np.std(zcr)])
            features['zcr_var'] = np.array([np.var(zcr)])
            
            # RMS Energy
            rms = librosa.feature.rms(y=audio, frame_length=2048, hop_length=512)[0]
            features['rms_mean'] = np.array([np.mean(rms)])
            features['rms_std'] = np.array([np.std(rms)])
            features['rms_var'] = np.array([np.var(rms)])
            
            # Temporal statistics
            features['audio_mean'] = np.array([np.mean(audio)])
            features['audio_std'] = np.array([np.std(audio)])
            features['audio_var'] = np.array([np.var(audio)])
            features['audio_skewness'] = np.array([scipy.stats.skew(audio)])
            features['audio_kurtosis'] = np.array([scipy.stats.kurtosis(audio)])
            
            # Peak analysis
            peaks, _ = scipy.signal.find_peaks(np.abs(audio), height=np.std(audio))
            features['peak_count'] = np.array([len(peaks)])
            features['peak_density'] = np.array([len(peaks) / len(audio)])
            
            # Envelope features
            envelope = np.abs(scipy.signal.hilbert(audio))
            features['envelope_mean'] = np.array([np.mean(envelope)])
            features['envelope_std'] = np.array([np.std(envelope)])
            
        except Exception as e:
            self.logger.error(f"Time domain feature extraction failed: {e}")
            
        return features
    
    def _extract_frequency_domain_features(self, audio: np.ndarray, sr: int) -> Dict[str, np.ndarray]:
        """Extract frequency domain features"""
        features = {}
        
        try:
            # Spectral Centroid
            spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
            features['spectral_centroid_mean'] = np.array([np.mean(spectral_centroid)])
            features['spectral_centroid_std'] = np.array([np.std(spectral_centroid)])
            
            # Spectral Bandwidth
            spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)[0]
            features['spectral_bandwidth_mean'] = np.array([np.mean(spectral_bandwidth)])
            features['spectral_bandwidth_std'] = np.array([np.std(spectral_bandwidth)])
            
            # Spectral Rolloff
            spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)[0]
            features['spectral_rolloff_mean'] = np.array([np.mean(spectral_rolloff)])
            features['spectral_rolloff_std'] = np.array([np.std(spectral_rolloff)])
            
            # MFCCs
            n_mfcc = getattr(self.config, 'mfcc_n_coeffs', 13)
            mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
            for i in range(mfccs.shape[0]):
                features[f'mfcc_{i}_mean'] = np.array([np.mean(mfccs[i])])
                features[f'mfcc_{i}_std'] = np.array([np.std(mfccs[i])])
            
            # Chroma features
            chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
            for i in range(chroma.shape[0]):
                features[f'chroma_{i}_mean'] = np.array([np.mean(chroma[i])])
                features[f'chroma_{i}_std'] = np.array([np.std(chroma[i])])
            
        except Exception as e:
            self.logger.error(f"Frequency domain feature extraction failed: {e}")
            
        return features
    
    def _extract_advanced_features(self, audio: np.ndarray, sr: int) -> Dict[str, np.ndarray]:
        """Extract advanced audio features"""
        features = {}
        
        try:
            # Mel-spectrogram features
            n_mels = getattr(self.config, 'n_mels', 128)
            mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=n_mels)
            log_mel = librosa.power_to_db(mel_spec, ref=np.max)
            
            features['mel_spec_mean'] = np.array([np.mean(log_mel)])
            features['mel_spec_std'] = np.array([np.std(log_mel)])
            features['mel_spec_var'] = np.array([np.var(log_mel)])
            
            # Spectral contrast
            spectral_contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)
            for i in range(spectral_contrast.shape[0]):
                features[f'spectral_contrast_{i}_mean'] = np.array([np.mean(spectral_contrast[i])])
            
            # Tonnetz features
            tonnetz = librosa.feature.tonnetz(y=librosa.effects.harmonic(audio), sr=sr)
            for i in range(tonnetz.shape[0]):
                features[f'tonnetz_{i}_mean'] = np.array([np.mean(tonnetz[i])])
            
        except Exception as e:
            self.logger.error(f"Advanced feature extraction failed: {e}")
            
        return features
    
    def _extract_perceptual_features(self, audio: np.ndarray, sr: int) -> Dict[str, np.ndarray]:
        """Extract perceptual features"""
        features = {}
        
        try:
            # Spectral flatness
            spectral_flatness = librosa.feature.spectral_flatness(y=audio)[0]
            features['spectral_flatness_mean'] = np.array([np.mean(spectral_flatness)])
            features['spectral_flatness_std'] = np.array([np.std(spectral_flatness)])
            
            # Tempo features
            tempo, beats = librosa.beat.beat_track(y=audio, sr=sr)
            features['tempo'] = np.array([tempo])
            features['beat_count'] = np.array([len(beats)])
            
        except Exception as e:
            self.logger.error(f"Perceptual feature extraction failed: {e}")
            
        return features
    
    def _extract_psychoacoustic_features(self, audio: np.ndarray, sr: int) -> Dict[str, np.ndarray]:
        """Extract psychoacoustic features"""
        features = {}
        
        try:
            # Energy-based features
            energy = np.sum(audio ** 2) / len(audio)
            features['energy'] = np.array([energy])
            
            # Loudness approximation
            loudness = np.sqrt(np.mean(audio ** 2))
            features['loudness'] = np.array([loudness])
            
        except Exception as e:
            self.logger.error(f"Psychoacoustic feature extraction failed: {e}")
            
        return features
    
    def _extract_harmonic_features(self, audio: np.ndarray, sr: int) -> Dict[str, np.ndarray]:
        """Extract harmonic features"""
        features = {}
        
        try:
            # Harmonic-percussive separation
            harmonic, percussive = librosa.effects.hpss(audio)
            
            # Harmonic ratio
            harmonic_energy = np.sum(harmonic ** 2)
            total_energy = np.sum(audio ** 2)
            features['harmonic_ratio'] = np.array([harmonic_energy / total_energy if total_energy > 0 else 0])
            
            # Percussive ratio
            percussive_energy = np.sum(percussive ** 2)
            features['percussive_ratio'] = np.array([percussive_energy / total_energy if total_energy > 0 else 0])
            
        except Exception as e:
            self.logger.error(f"Harmonic feature extraction failed: {e}")
            
        return features
    
    def intelligent_feature_selection(self, features: np.ndarray, feature_names: List[str], 
                                    labels: Optional[np.ndarray] = None) -> Tuple[np.ndarray, List[str]]:
        """Intelligent feature selection using multiple techniques"""
        
        if features.shape[0] == 0:
            return features, feature_names
            
        selected_features = features.copy()
        selected_names = feature_names.copy()
        
        try:
            # 1. Variance threshold
            variance_threshold = getattr(self.config, 'variance_threshold', 0.01)
            variance_selector = VarianceThreshold(threshold=variance_threshold)
            selected_features = variance_selector.fit_transform(selected_features)
            
            mask = variance_selector.get_support()
            if mask is not None:
                selected_names = [name for name, keep in zip(selected_names, mask) if keep]
            
            self.logger.info(f"After variance threshold: {selected_features.shape[1]} features")
            
            # 2. Correlation-based selection (if labels provided)
            if labels is not None and len(labels) > 0:
                n_features = min(selected_features.shape[1], getattr(self.config, 'max_features', 100))
                selector = SelectKBest(f_classif, k=n_features)
                selected_features = selector.fit_transform(selected_features, labels)
                
                mask = selector.get_support()
                if mask is not None:
                    selected_names = [name for name, keep in zip(selected_names, mask) if keep]
                
                self.logger.info(f"After univariate selection: {selected_features.shape[1]} features")
            
        except Exception as e:
            self.logger.error(f"Feature selection failed: {e}")
            
        return selected_features, selected_names
    
    def apply_dimensionality_reduction(self, features: np.ndarray, method: str = 'pca', 
                                     n_components: Optional[int] = None) -> np.ndarray:
        """Apply dimensionality reduction techniques"""
        
        if features.shape[0] == 0 or features.shape[1] == 0:
            return features
            
        try:
            if n_components is None:
                n_components = min(50, features.shape[1])
            
            if method == 'pca':
                reducer = PCA(n_components=min(n_components, features.shape[1]), random_state=42)
                reduced_features = reducer.fit_transform(features)
                
            elif method == 'lda':
                reducer = LDA(n_components=min(n_components, features.shape[1]))
                # LDA needs labels, skip if not available
                reduced_features = features
                
            elif method == 'ica':
                reducer = FastICA(n_components=min(n_components, features.shape[1]), random_state=42)
                reduced_features = reducer.fit_transform(features)
                
            elif method == 'umap' and UMAP_AVAILABLE:
                reducer = umap.UMAP(n_components=min(n_components, features.shape[1]), random_state=42)
                reduced_features = reducer.fit_transform(features)
                
            else:
                reduced_features = features
            
            self.logger.info(f"Reduced features shape: {reduced_features.shape}")
            return reduced_features
            
        except Exception as e:
            self.logger.error(f"Dimensionality reduction failed: {e}")
            return features
    
    def extract_and_save_features(self, audio_files: List[str], labels: List[str], 
                                 output_dir: str) -> str:
        """Extract features from audio files and save to CSV"""
        
        all_features = []
        all_labels = []
        feature_names = None
        
        os.makedirs(output_dir, exist_ok=True)
        
        self.logger.info(f"Extracting features from {len(audio_files)} audio files...")
        
        for audio_file, label in tqdm(zip(audio_files, labels), total=len(audio_files)):
            try:
                # Load audio
                audio, sr = load_audio_robust(audio_file, target_sr=self.config.sample_rate)
                
                if audio is None:
                    continue
                
                # Extract features
                sample_features = self.extract_comprehensive_audio_features(audio, sr)
                
                if not sample_features:
                    continue
                
                # Flatten features
                flattened_features = []
                if feature_names is None:
                    feature_names = []
                    
                for feature_name, feature_values in sample_features.items():
                    if isinstance(feature_values, np.ndarray):
                        flattened_features.extend(feature_values.flatten())
                        if len(feature_names) < len(flattened_features):
                            for i in range(len(feature_values.flatten())):
                                feature_names.append(f"{feature_name}_{i}" if len(feature_values.flatten()) > 1 else feature_name)
                    else:
                        flattened_features.append(feature_values)
                        if len(feature_names) < len(flattened_features):
                            feature_names.append(feature_name)
                
                all_features.append(flattened_features)
                all_labels.append(label)
                
            except Exception as e:
                self.logger.error(f"Failed to extract features from {audio_file}: {e}")
                continue
        
        if not all_features:
            self.logger.error("No features extracted from any files")
            return ""
        
        # Convert to DataFrame and save
        try:
            # Ensure all feature vectors have the same length
            max_len = max(len(f) for f in all_features)
            padded_features = []
            for features in all_features:
                if len(features) < max_len:
                    features.extend([0] * (max_len - len(features)))
                padded_features.append(features)
            
            # Adjust feature names if necessary
            if len(feature_names) < max_len:
                feature_names.extend([f"feature_{i}" for i in range(len(feature_names), max_len)])
            
            df = pd.DataFrame(padded_features, columns=feature_names[:max_len])
            df['label'] = all_labels
            
            # Save extracted features
            features_file = os.path.join(output_dir, 'enhanced_extracted_features.csv')
            df.to_csv(features_file, index=False)
            self.logger.info(f"Features saved to {features_file}")
            
            # Apply feature selection if enabled
            if hasattr(self.config, 'apply_feature_selection') and self.config.apply_feature_selection:
                feature_data = df.drop('label', axis=1).values
                labels_array = df['label'].values
                
                selected_features, selected_names = self.intelligent_feature_selection(
                    feature_data, feature_names[:max_len], labels_array
                )
                
                # Save selected features
                selected_df = pd.DataFrame(selected_features, columns=selected_names)
                selected_df['label'] = all_labels
                
                selected_file = os.path.join(output_dir, 'enhanced_selected_features.csv')
                selected_df.to_csv(selected_file, index=False)
                self.logger.info(f"Selected features saved to {selected_file}")
                
                # Save feature importance if available
                if SHAP_AVAILABLE and hasattr(self.config, 'calculate_feature_importance') and self.config.calculate_feature_importance:
                    self._calculate_and_save_feature_importance(selected_features, selected_names, labels_array, output_dir)
            
            return features_file
            
        except Exception as e:
            self.logger.error(f"Failed to save features: {e}")
            return ""
    
    def _calculate_and_save_feature_importance(self, features: np.ndarray, feature_names: List[str], 
                                             labels: np.ndarray, output_dir: str):
        """Calculate and save feature importance using SHAP"""
        
        try:
            if not SHAP_AVAILABLE:
                self.logger.warning("SHAP not available for feature importance calculation")
                return
            
            # Train a simple model for feature importance
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            encoded_labels = le.fit_transform(labels)
            
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(features, encoded_labels)
            
            # Calculate SHAP values
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(features)
            
            # Average SHAP values across all samples and classes
            if isinstance(shap_values, list):
                importance_scores = np.mean(np.abs(np.array(shap_values)), axis=(0, 2))
            else:
                importance_scores = np.mean(np.abs(shap_values), axis=0)
            
            # Create importance DataFrame
            importance_df = pd.DataFrame({
                'feature_name': feature_names,
                'importance_score': importance_scores
            }).sort_values('importance_score', ascending=False)
            
            # Save feature importance
            importance_file = os.path.join(output_dir, 'enhanced_feature_importance.csv')
            importance_df.to_csv(importance_file, index=False)
            self.logger.info(f"Feature importance saved to {importance_file}")
            
        except Exception as e:
            self.logger.error(f"Feature importance calculation failed: {e}")