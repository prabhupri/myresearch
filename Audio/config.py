import os
import json
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Tuple, Any, Optional
import logging

@dataclass
class ResearchConfig:
    """Configuration class for the animal sound research project"""
    
    # Dataset paths
    dataset_path: str = r"d:\Animals dataset\SOUND"
    domestic_path: str = r"d:\Animals dataset\SOUND\Domestic Animal Sound"
    wild_path: str = r"d:\Animals dataset\SOUND\Wild Animals"
    
    # Output directories
    output_dir: str = "research_outputs"
    models_dir: str = "models"
    results_dir: str = "results"
    plots_dir: str = "plots"
    logs_dir: str = "logs"
    
    # Audio processing parameters
    sample_rate: int = 22050
    n_fft: int = 2048
    hop_length: int = 512
    n_mels: int = 128
    max_duration: float = 30.0  # seconds
    min_duration: float = 1.0   # seconds
    
    # Feature extraction parameters
    mfcc_n_coeffs: int = 13
    spectral_features: Optional[List[str]] = None
    
    # Enhanced Phase-2 parameters
    # Spectrogram generation
    spectrogram_resolutions: Optional[List[Tuple[int, int]]] = None  # [(n_fft, hop_length), ...]
    time_freq_analysis: bool = True
    
    # Noise suppression
    noise_suppression_methods: Optional[List[str]] = None
    ddae_enabled: bool = True
    
    # Audio augmentation
    augmentation_factor: int = 3
    species_specific_aug: bool = True
    synthetic_audio_enabled: bool = True
    
    # Advanced feature extraction
    perceptual_features: bool = True
    psychoacoustic_features: bool = True
    harmonic_analysis: bool = True
    
    # Feature optimization
    shap_analysis: bool = True
    feature_correlation_threshold: float = 0.95
    dimensionality_reduction: Optional[List[str]] = None
    
    # Advanced classification
    ensemble_methods: Optional[List[str]] = None
    custom_architectures: bool = True
    
    # Model parameters
    test_size: float = 0.2
    val_size: float = 0.2
    random_state: int = 42
    cv_folds: int = 5
    
    # Comparison settings
    preprocessing_methods: Optional[List[str]] = None
    feature_methods: Optional[List[str]] = None
    classification_methods: Optional[List[str]] = None
    
    def __post_init__(self):
        if self.spectral_features is None:
            self.spectral_features = [
                'spectral_centroid', 'spectral_bandwidth', 'spectral_rolloff',
                'spectral_contrast', 'zero_crossing_rate', 'chroma', 'tonnetz'
            ]
        
        # Initialize Phase-2 enhanced parameters
        if self.spectrogram_resolutions is None:
            self.spectrogram_resolutions = [
                (1024, 256),   # High resolution
                (2048, 512),   # Standard resolution
                (4096, 1024),  # Low resolution, high frequency detail
            ]
            
        if self.noise_suppression_methods is None:
            self.noise_suppression_methods = [
                'spectral_subtraction', 'wiener_filtering', 'ddae', 
                'deep_denoising', 'hybrid_denoising'
            ]
            
        if self.dimensionality_reduction is None:
            self.dimensionality_reduction = [
                'pca', 'lda', 'ica', 'umap', 'tsne', 'autoencoder'
            ]
            
        if self.ensemble_methods is None:
            self.ensemble_methods = [
                'voting', 'stacking', 'boosting'
            ]
        
        if self.preprocessing_methods is None:
            self.preprocessing_methods = [
                'raw', 'noise_reduction', 'normalization', 'silence_removal',
                'augmentation', 'filtering', 'wiener_filter', 'spectral_subtraction',
                'deep_denoising', 'multi_band_enhancement'
            ]
        
        if self.feature_methods is None:
            self.feature_methods = [
                'mfcc', 'mel_spectrogram', 'spectral_features', 'chroma_cqt',
                'tonnetz', 'wavelet', 'deep_features', 'combined_features',
                'perceptual_features', 'psychoacoustic_features', 'harmonic_features',
                'temporal_features', 'frequency_domain_features'
            ]
        
        if self.classification_methods is None:
            self.classification_methods = [
                # Traditional ML
                'xgboost', 'lightgbm', 'catboost',
                # Deep Learning (Latest)
                'cnn_1d', 'cnn_2d', 'lstm', 'resnet_audio', 'efficientnet_audio', 
                # Transformer-based (State-of-the-Art)
                'transformer', 'audio_transformer', 'whisper_encoder', 'conformer', 'vision_transformer_audio',
                # Quantum Neural Networks
                'quantum_nn', 'variational_quantum_classifier', 'quantum_cnn',
                # Ensemble & Novel
                'stacking_ensemble', 'quantum_classical_hybrid', 'cilnn_custom', 'attention_based_classifier'
            ]
        
        # Create output directories
        self.create_directories()
    
    def create_directories(self):
        """Create necessary output directories"""
        base_dirs = [
            self.output_dir, self.models_dir, self.results_dir, 
            self.plots_dir, self.logs_dir
        ]
        
        for dir_name in base_dirs:
            os.makedirs(dir_name, exist_ok=True)
            
        # Create subdirectories
        subdirs = ['preprocessing', 'features', 'classification', 'explainability']
        for subdir in subdirs:
            for base_dir in [self.results_dir, self.plots_dir]:
                os.makedirs(os.path.join(base_dir, subdir), exist_ok=True)
    
    def get_class_mapping(self) -> Dict[str, int]:
        """Get class mapping for animals"""
        domestic_animals = ['Cow', 'Domestic Pig', 'Labrador dog']
        wild_animals = [
            'Bengal Tiger', 'Elephant sounds', 'Hyena Sounds', 'Indian Wolf',
            'Leopard Sounds', 'Lion Sounds', 'Sloth Bear', 'Wild Boar',
            'Wild Water Buffalo'
        ]
        
        class_mapping = {}
        for i, animal in enumerate(domestic_animals + wild_animals):
            class_mapping[animal] = i
            
        return class_mapping
    
    def get_binary_mapping(self) -> Dict[str, int]:
        """Get binary mapping (domestic vs wild)"""
        return {'domestic': 0, 'wild': 1}
    
    def save_config(self, filepath: Optional[str] = None):
        """Save configuration to JSON file"""
        if filepath is None:
            filepath = os.path.join(self.output_dir, 'config.json')
        
        config_dict = {
            'dataset_path': self.dataset_path,
            'domestic_path': self.domestic_path,
            'wild_path': self.wild_path,
            'output_dir': self.output_dir,
            'sample_rate': self.sample_rate,
            'n_fft': self.n_fft,
            'hop_length': self.hop_length,
            'n_mels': self.n_mels,
            'max_duration': self.max_duration,
            'min_duration': self.min_duration,
            'mfcc_n_coeffs': self.mfcc_n_coeffs,
            'test_size': self.test_size,
            'val_size': self.val_size,
            'random_state': self.random_state,
            'cv_folds': self.cv_folds,
            'preprocessing_methods': self.preprocessing_methods,
            'feature_methods': self.feature_methods,
            'classification_methods': self.classification_methods,
            'spectral_features': self.spectral_features
        }
        
        with open(filepath, 'w') as f:
            json.dump(config_dict, f, indent=4)
    
    @classmethod
    def load_config(cls, filepath: str):
        """Load configuration from JSON file"""
        with open(filepath, 'r') as f:
            config_dict = json.load(f)
        return cls(**config_dict)

# Global configuration instance
config = ResearchConfig()

def setup_logging(log_level: str = 'INFO'):
    """Setup logging configuration"""
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    # Create logs directory if it doesn't exist
    os.makedirs(config.logs_dir, exist_ok=True)
    
    # Setup file handler
    log_file = os.path.join(config.logs_dir, 'research.log')
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(__name__)

# Initialize logger
logger = setup_logging()