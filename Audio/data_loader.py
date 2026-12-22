import os
import os
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from config import config, logger
from audio_utils import load_audio_robust, suppress_audio_warnings, validate_audio_file

class DataLoader:
    """Data loading and validation class"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logger
        self.dataset_info = {}
        
    def load_dataset(self) -> Dict[str, Any]:
        """Load and analyze the complete dataset"""
        self.logger.info("Loading animal sound dataset...")
        
        # Load domestic animals
        domestic_data = self._load_category("Domestic Animal Sound", "domestic")
        
        # Load wild animals  
        wild_data = self._load_category("Wild Animals", "wild")
        
        # Combine data
        all_files = domestic_data['files'] + wild_data['files']
        all_labels = domestic_data['labels'] + wild_data['labels']
        all_categories = domestic_data['categories'] + wild_data['categories']
        
        # Create dataset info
        dataset_info = {
            'total_samples': len(all_files),
            'domestic_samples': len(domestic_data['files']),
            'wild_samples': len(wild_data['files']),
            'domestic_classes': domestic_data['classes'],
            'wild_classes': wild_data['classes'],
            'all_classes': domestic_data['classes'] + wild_data['classes'],
            'files': all_files,
            'labels': all_labels,
            'categories': all_categories,  # domestic/wild
            'class_distribution': self._get_class_distribution(all_files, all_labels)
        }
        
        # Analyze audio properties
        audio_analysis = self._analyze_audio_properties(all_files[:50])  # Sample analysis
        dataset_info.update(audio_analysis)
        
        self.dataset_info = dataset_info
        self.logger.info(f"Dataset loaded: {dataset_info['total_samples']} samples")
        
        return dataset_info
    
    def _load_category(self, category_folder: str, category_type: str) -> Dict[str, Any]:
        """Load files from a category (domestic/wild)"""
        category_path = os.path.join(self.config.dataset_path, category_folder)
        
        files = []
        labels = []
        categories = []
        classes = []
        
        # Get all subdirectories (animal classes)
        for class_dir in os.listdir(category_path):
            class_path = os.path.join(category_path, class_dir)
            
            if os.path.isdir(class_path):
                classes.append(class_dir)
                class_files = []
                
                # Get all audio files in this class
                for file in os.listdir(class_path):
                    if file.lower().endswith(('.mp3', '.wav', '.flac', '.m4a')):
                        file_path = os.path.join(class_path, file)
                        files.append(file_path)
                        labels.append(class_dir)
                        categories.append(category_type)
                        class_files.append(file_path)
                
                self.logger.info(f"Loaded {len(class_files)} files for {class_dir}")
        
        return {
            'files': files,
            'labels': labels,
            'categories': categories,
            'classes': classes
        }
    
    def _get_class_distribution(self, files: List[str], labels: List[str]) -> Dict[str, int]:
        """Get distribution of samples per class"""
        return dict(Counter(labels))
    
    def _analyze_audio_properties(self, sample_files: List[str]) -> Dict[str, Any]:
        """Analyze basic audio properties from a sample of files"""
        durations = []
        sample_rates = []
        bit_depths = []
        channels = []
        
        self.logger.info("Analyzing audio properties from sample files...")
        
        for file_path in tqdm(sample_files, desc="Analyzing audio"):
            try:
                # Load audio info without loading the full audio
                info = sf.info(file_path)
                duration = info.duration
                sample_rate = info.samplerate
                channels_count = info.channels
                
                durations.append(duration)
                sample_rates.append(sample_rate)
                channels.append(channels_count)
                
                # Try to get bit depth (not always available)
                try:
                    bit_depths.append(info.subtype_info.bits_per_sample if hasattr(info, 'subtype_info') else 16)
                except:
                    bit_depths.append(16)  # Default assumption
                    
            except Exception as e:
                self.logger.warning(f"Could not analyze {file_path}: {e}")
                continue
        
        return {
            'avg_duration': np.mean(durations) if durations else 0,
            'min_duration': np.min(durations) if durations else 0,
            'max_duration': np.max(durations) if durations else 0,
            'std_duration': np.std(durations) if durations else 0,
            'sample_rates': list(set(sample_rates)),
            'avg_sample_rate': np.mean(sample_rates) if sample_rates else 0,
            'channels_distribution': dict(Counter(channels)),
            'bit_depths': list(set(bit_depths))
        }
    
    def get_train_test_split(self, stratify: bool = True) -> Tuple[List, List, List, List]:
        """Get train/test split of the dataset"""
        if not self.dataset_info:
            raise ValueError("Dataset must be loaded first")
        
        from sklearn.model_selection import train_test_split
        
        files = self.dataset_info['files']
        labels = self.dataset_info['labels']
        
        if stratify:
            stratify_labels = labels
        else:
            stratify_labels = None
        
        X_train, X_test, y_train, y_test = train_test_split(
            files, labels,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
            stratify=stratify_labels
        )
        
        return X_train, X_test, y_train, y_test
    
    def save_features_to_csv(self, features: np.ndarray, labels: List[str], 
                            feature_names: List[str] = None, 
                            filename: str = "extracted_features.csv") -> str:
        """Save extracted features to CSV file with labels for easier classification analysis
        
        Args:
            features: Feature matrix (n_samples x n_features)
            labels: List of labels corresponding to each sample
            feature_names: Optional list of feature names
            filename: Name of the CSV file to save
            
        Returns:
            Path to the saved CSV file
        """
        try:
            # Create features directory if it doesn't exist
            features_dir = os.path.join(self.config.results_dir, 'features')
            os.makedirs(features_dir, exist_ok=True)
            
            # Clean features data - handle NaN values
            features_clean = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
            
            # Create DataFrame
            if feature_names is None:
                feature_names = [f'feature_{i:04d}' for i in range(features_clean.shape[1])]
            
            # Ensure we have the right number of feature names
            if len(feature_names) != features_clean.shape[1]:
                feature_names = [f'feature_{i:04d}' for i in range(features_clean.shape[1])]
            
            df = pd.DataFrame(features_clean, columns=feature_names)
            
            # Add labels column
            df['label'] = labels
            
            # Add additional metadata columns
            if hasattr(self, 'dataset_info') and self.dataset_info:
                if 'categories' in self.dataset_info and len(self.dataset_info['categories']) == len(labels):
                    df['category'] = self.dataset_info['categories'][:len(labels)]
            
            # Save to CSV
            csv_path = os.path.join(features_dir, filename)
            df.to_csv(csv_path, index=False)
            
            self.logger.info(f"Features saved to CSV: {csv_path}")
            self.logger.info(f"CSV shape: {df.shape[0]} samples x {df.shape[1]} columns")
            self.logger.info(f"Features: {features_clean.shape[1]}, Labels: {len(set(labels))} classes")
            
            # Also save a summary
            summary_path = os.path.join(features_dir, f"{filename.replace('.csv', '_summary.txt')}")
            with open(summary_path, 'w') as f:
                f.write(f"Feature Extraction Summary\n")
                f.write(f"========================\n\n")
                f.write(f"Total samples: {df.shape[0]}\n")
                f.write(f"Total features: {features_clean.shape[1]}\n")
                f.write(f"Classes: {len(set(labels))}\n\n")
                f.write(f"Class distribution:\n")
                class_counts = pd.Series(labels).value_counts()
                for class_name, count in class_counts.items():
                    f.write(f"  {class_name}: {count}\n")
                f.write(f"\nFeature statistics:\n")
                f.write(f"  Mean: {np.mean(features_clean):.4f}\n")
                f.write(f"  Std: {np.std(features_clean):.4f}\n")
                f.write(f"  Min: {np.min(features_clean):.4f}\n")
                f.write(f"  Max: {np.max(features_clean):.4f}\n")
                f.write(f"  NaN count (original): {np.isnan(features).sum()}\n")
                f.write(f"  Inf count (original): {np.isinf(features).sum()}\n")
            
            return csv_path
            
        except Exception as e:
            self.logger.error(f"Error saving features to CSV: {e}")
            return None
    
    def load_features_from_csv(self, csv_path: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Load features from CSV file for classification
        
        Args:
            csv_path: Path to the CSV file containing features
            
        Returns:
            Tuple of (features, labels, feature_names)
        """
        try:
            self.logger.info(f"Loading features from CSV: {csv_path}")
            
            df = pd.read_csv(csv_path)
            
            # Separate features and labels
            label_columns = ['label', 'category']
            feature_columns = [col for col in df.columns if col not in label_columns]
            
            features = df[feature_columns].values
            labels = df['label'].values
            
            self.logger.info(f"Loaded features: {features.shape[0]} samples x {features.shape[1]} features")
            self.logger.info(f"Classes: {len(set(labels))} ({set(labels)})")
            
            return features, labels, feature_columns
            
        except Exception as e:
            self.logger.error(f"Error loading features from CSV: {e}")
            return None, None, None
    
    def load_audio_file(self, file_path: str, target_sr: int = None, 
                       normalize: bool = True, trim_silence: bool = True) -> Tuple[np.ndarray, int]:
        """Load a single audio file with enhanced preprocessing and robust error handling"""
        
        if target_sr is None:
            target_sr = self.config.sample_rate
        
        # Ensure target_sr is an integer
        target_sr = int(target_sr)
        
        # Suppress warnings for clean output
        suppress_audio_warnings()
        
        try:
            # Use robust loading method
            audio, sr = load_audio_robust(
                file_path, 
                target_sr=target_sr, 
                mono=True,
                duration=self.config.max_duration,
                normalize=False  # We'll normalize after processing
            )
            
            if audio is None or len(audio) == 0:
                raise ValueError("Audio data is empty")
            
            # Enhanced preprocessing
            if trim_silence:
                try:
                    # Remove leading and trailing silence with better parameters
                    audio, _ = librosa.effects.trim(audio, top_db=20, frame_length=2048, hop_length=512)
                except Exception:
                    # If trimming fails, continue with original audio
                    pass
            
            # Ensure minimum duration
            min_samples = int(target_sr * self.config.min_duration)
            if len(audio) < min_samples:
                # Pad audio if too short
                pad_length = min_samples - len(audio)
                audio = np.pad(audio, (0, pad_length), mode='constant', constant_values=0)
            
            # Ensure maximum duration
            max_samples = int(target_sr * self.config.max_duration)
            if len(audio) > max_samples:
                # Truncate audio if too long
                audio = audio[:max_samples]
            
            # Robust normalization
            if normalize:
                try:
                    # Remove DC offset
                    audio = audio - np.mean(audio)
                    
                    # Check for valid audio data
                    max_val = np.max(np.abs(audio))
                    if max_val > 1e-8:  # Avoid division by very small numbers
                        audio = audio / max_val * 0.95  # Leave some headroom
                    else:
                        # If audio is essentially silent, keep it as is
                        self.logger.debug(f"Very quiet audio detected in {file_path}")
                except Exception as norm_error:
                    self.logger.warning(f"Normalization failed for {file_path}: {norm_error}")
            
            # Final validation
            if len(audio) == 0 or np.all(np.isnan(audio)) or np.all(np.isinf(audio)):
                raise ValueError("Invalid audio data after processing")
            
            return audio, target_sr
            
        except Exception as e:
            self.logger.error(f"Error loading {file_path}: {e}")
            # Return silence as fallback with proper length
            fallback_samples = int(target_sr * self.config.min_duration)
            return np.zeros(fallback_samples, dtype=np.float32), target_sr
    
    def validate_dataset(self) -> Dict[str, Any]:
        """Validate dataset integrity and quality"""
        if not self.dataset_info:
            raise ValueError("Dataset must be loaded first")
        
        validation_results = {
            'total_files': len(self.dataset_info['files']),
            'corrupted_files': [],
            'short_files': [],
            'long_files': [],
            'silent_files': [],
            'quality_issues': []
        }
        
        self.logger.info("Validating dataset integrity...")
        
        for file_path in tqdm(self.dataset_info['files'][:100], desc="Validating files"):  # Sample validation
            try:
                # Load audio
                audio, sr = self.load_audio_file(file_path)
                duration = len(audio) / sr
                
                # Check duration
                if duration < self.config.min_duration:
                    validation_results['short_files'].append(file_path)
                elif duration > self.config.max_duration:
                    validation_results['long_files'].append(file_path)
                
                # Check for silence (very low energy)
                if np.mean(np.abs(audio)) < 0.001:
                    validation_results['silent_files'].append(file_path)
                
                # Check for clipping
                if np.max(np.abs(audio)) > 0.99:
                    validation_results['quality_issues'].append(f"{file_path}: Clipping detected")
                
            except Exception as e:
                validation_results['corrupted_files'].append(file_path)
                self.logger.warning(f"Corrupted file: {file_path} - {e}")
        
        # Log validation summary
        self.logger.info(f"Validation complete:")
        self.logger.info(f"- Corrupted files: {len(validation_results['corrupted_files'])}")
        self.logger.info(f"- Short files: {len(validation_results['short_files'])}")
        self.logger.info(f"- Long files: {len(validation_results['long_files'])}")
        self.logger.info(f"- Silent files: {len(validation_results['silent_files'])}")
        self.logger.info(f"- Quality issues: {len(validation_results['quality_issues'])}")
        
        return validation_results
    
    def apply_smote_balancing(self, X: np.ndarray, y: np.ndarray, strategy: str = 'auto') -> Tuple[np.ndarray, np.ndarray]:
        """Apply SMOTE (Synthetic Minority Oversampling Technique) for data balancing"""
        try:
            from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
            from collections import Counter
            
            self.logger.info(f"Original class distribution: {dict(Counter(y))}")
            
            # Choose SMOTE variant based on data characteristics
            if strategy == 'borderline':
                smote = BorderlineSMOTE(random_state=42, k_neighbors=3)
            elif strategy == 'adasyn':
                smote = ADASYN(random_state=42, n_neighbors=3)
            else:
                smote = SMOTE(random_state=42, k_neighbors=5)
            
            X_resampled, y_resampled = smote.fit_resample(X, y)
            
            self.logger.info(f"After SMOTE balancing: {dict(Counter(y_resampled))}")
            self.logger.info(f"Dataset size increased from {len(X)} to {len(X_resampled)} samples")
            
            return X_resampled, y_resampled
            
        except ImportError:
            self.logger.warning("imbalanced-learn not available. Install with: pip install imbalanced-learn")
            return X, y
        except Exception as e:
            self.logger.error(f"SMOTE balancing failed: {e}")
            return X, y
    
    def generate_advanced_features(self, audio_files: List[str], augment_data: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Generate comprehensive feature set with data augmentation"""
        self.logger.info("Generating advanced feature set for improved classification...")
        
        all_features = []
        all_labels = []
        
        from feature_extraction import FeatureExtractor
        feature_extractor = FeatureExtractor(self.config)
        
        for i, file_path in enumerate(tqdm(audio_files, desc="Extracting advanced features")):
            try:
                # Load original audio
                audio, sr = self.load_audio_file(file_path, normalize=True, trim_silence=True)
                
                # Extract label from file path
                label = self._extract_label_from_path(file_path)
                
                # Extract comprehensive features
                features = self._extract_comprehensive_features(audio, sr, feature_extractor)
                
                if features is not None and len(features) > 0:
                    all_features.append(features)
                    all_labels.append(label)
                    
                    # Data augmentation for minority classes
                    if augment_data:
                        augmented_audios = self.augment_audio_data(audio, sr, augmentation_factor=2)
                        
                        for aug_audio in augmented_audios[1:]:  # Skip original
                            aug_features = self._extract_comprehensive_features(aug_audio, sr, feature_extractor)
                            if aug_features is not None and len(aug_features) > 0:
                                all_features.append(aug_features)
                                all_labels.append(label)
                
            except Exception as e:
                self.logger.warning(f"Failed to process {file_path}: {e}")
                continue
        
        if not all_features:
            raise ValueError("No features could be extracted from the dataset")
        
        X = np.array(all_features)
        y = np.array(all_labels)
        
        self.logger.info(f"Generated {X.shape[0]} feature vectors with {X.shape[1]} dimensions")
        
        return X, y
    
    def _extract_label_from_path(self, file_path: str) -> str:
        """Extract animal class label from file path"""
        path_parts = file_path.replace('\\', '/').split('/')
        
        # Find the animal class folder (should be the parent of the audio file)
        for i, part in enumerate(path_parts):
            if part in ['Domestic Animal Sound', 'Wild Animals']:
                if i + 1 < len(path_parts):
                    return path_parts[i + 1]
        
        # Fallback: use the directory containing the file
        return os.path.basename(os.path.dirname(file_path))
    
    def _extract_comprehensive_features(self, audio: np.ndarray, sr: int, feature_extractor) -> np.ndarray:
        """Extract comprehensive feature set for classification"""
        try:
            features = []
            
            # 1. Enhanced MFCC features
            mfcc_features = feature_extractor.extract_mfcc(audio, sr)
            if len(mfcc_features) > 0:
                features.extend(mfcc_features)
            
            # 2. Enhanced spectral features
            spectral_features = feature_extractor.extract_spectral_features(audio, sr)
            if len(spectral_features) > 0:
                features.extend(spectral_features)
            
            # 3. Mel-spectrogram features
            mel_features = feature_extractor.extract_mel_spectrogram(audio, sr)
            if len(mel_features) > 0:
                features.extend(mel_features)
            
            # 4. Chroma and tonnetz features
            chroma_features = feature_extractor.extract_chroma_cqt(audio, sr)
            if len(chroma_features) > 0:
                features.extend(chroma_features)
            
            # 5. Additional time-domain features
            time_features = self._extract_time_domain_features(audio, sr)
            features.extend(time_features)
            
            # 6. Frequency domain features
            freq_features = self._extract_frequency_domain_features(audio, sr)
            features.extend(freq_features)
            
            return np.array(features) if features else np.array([])
            
        except Exception as e:
            self.logger.error(f"Feature extraction failed: {e}")
            return np.array([])
    
    def _extract_time_domain_features(self, audio: np.ndarray, sr: int) -> List[float]:
        """Extract additional time-domain features"""
        features = []
        
        # Basic statistics
        features.extend([
            np.mean(audio),
            np.std(audio),
            np.median(audio),
            np.max(audio),
            np.min(audio),
            np.var(audio)
        ])
        
        # Energy-based features
        energy = np.sum(audio ** 2) / len(audio)
        features.append(energy)
        
        # Zero crossing rate variations
        zcr = librosa.feature.zero_crossing_rate(audio)[0]
        features.extend([
            np.mean(zcr),
            np.std(zcr),
            np.median(zcr)
        ])
        
        # Envelope features
        envelope = np.abs(audio)
        features.extend([
            np.mean(envelope),
            np.std(envelope),
            np.max(envelope)
        ])
        
        return features
    
    def _extract_frequency_domain_features(self, audio: np.ndarray, sr: int) -> List[float]:
        """Extract frequency domain features"""
        features = []
        
        # FFT-based features
        fft = np.fft.fft(audio)
        magnitude = np.abs(fft[:len(fft)//2])
        
        # Spectral statistics
        features.extend([
            np.mean(magnitude),
            np.std(magnitude),
            np.median(magnitude),
            np.max(magnitude)
        ])
        
        # Spectral peaks
        peaks = librosa.util.peak_pick(magnitude, pre_max=3, post_max=3, pre_avg=3, post_avg=5, delta=0.5, wait=10)
        features.extend([
            len(peaks),
            np.mean(magnitude[peaks]) if len(peaks) > 0 else 0,
            np.std(magnitude[peaks]) if len(peaks) > 0 else 0
        ])
        
        return features
    
    def create_dataset_summary_plot(self):
        """Create visualization of dataset summary"""
        if not self.dataset_info:
            raise ValueError("Dataset must be loaded first")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Animal Sound Dataset Summary', fontsize=16, fontweight='bold')
        
        # Class distribution
        class_dist = self.dataset_info['class_distribution']
        axes[0, 0].bar(range(len(class_dist)), list(class_dist.values()))
        axes[0, 0].set_title('Samples per Class')
        axes[0, 0].set_xticks(range(len(class_dist)))
        axes[0, 0].set_xticklabels(list(class_dist.keys()), rotation=45, ha='right')
        axes[0, 0].set_ylabel('Number of Samples')
        
        # Domestic vs Wild distribution
        domestic_count = self.dataset_info['domestic_samples']
        wild_count = self.dataset_info['wild_samples']
        axes[0, 1].pie([domestic_count, wild_count], labels=['Domestic', 'Wild'], autopct='%1.1f%%')
        axes[0, 1].set_title('Domestic vs Wild Distribution')
        
        # Duration distribution (from sample analysis)
        if 'avg_duration' in self.dataset_info:
            durations = [self.dataset_info['min_duration'], 
                        self.dataset_info['avg_duration'],
                        self.dataset_info['max_duration']]
            axes[1, 0].bar(['Min', 'Avg', 'Max'], durations)
            axes[1, 0].set_title('Audio Duration Statistics')
            axes[1, 0].set_ylabel('Duration (seconds)')
        
        # Sample rate distribution
        if 'sample_rates' in self.dataset_info:
            sample_rates = self.dataset_info['sample_rates']
            axes[1, 1].bar(range(len(sample_rates)), sample_rates)
            axes[1, 1].set_title('Sample Rates in Dataset')
            axes[1, 1].set_xticks(range(len(sample_rates)))
            axes[1, 1].set_xticklabels([f'{sr}Hz' for sr in sample_rates])
            axes[1, 1].set_ylabel('Sample Rate (Hz)')
        
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(self.config.plots_dir, 'dataset_summary.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Dataset summary plot saved: {plot_path}")
        
        return plot_path
    
    def augment_audio_data(self, audio: np.ndarray, sr: int, augmentation_factor: int = 3) -> List[np.ndarray]:
        """Advanced audio data augmentation techniques"""
        augmented_data = [audio]  # Include original
        
        try:
            # 1. Time stretching
            time_stretched = librosa.effects.time_stretch(audio, rate=np.random.uniform(0.8, 1.2))
            augmented_data.append(time_stretched)
            
            # 2. Pitch shifting
            pitch_shifted = librosa.effects.pitch_shift(audio, sr=sr, n_steps=np.random.randint(-3, 4))
            augmented_data.append(pitch_shifted)
            
            # 3. Add background noise
            noise_factor = 0.005
            noisy_audio = audio + noise_factor * np.random.normal(0, 1, len(audio))
            augmented_data.append(noisy_audio)
            
            # 4. Speed perturbation
            speed_factor = np.random.uniform(0.9, 1.1)
            speed_audio = librosa.effects.time_stretch(audio, rate=speed_factor)
            augmented_data.append(speed_audio)
            
            # 5. Volume perturbation
            volume_factor = np.random.uniform(0.7, 1.3)
            volume_audio = audio * volume_factor
            augmented_data.append(volume_audio)
            
            # Ensure all augmented data has same length as original
            target_length = len(audio)
            processed_data = []
            
            for aug_audio in augmented_data[:augmentation_factor + 1]:
                if len(aug_audio) > target_length:
                    aug_audio = aug_audio[:target_length]
                elif len(aug_audio) < target_length:
                    aug_audio = np.pad(aug_audio, (0, target_length - len(aug_audio)), mode='constant')
                processed_data.append(aug_audio)
            
            return processed_data
            
        except Exception as e:
            self.logger.warning(f"Augmentation failed: {e}")
            return [audio]