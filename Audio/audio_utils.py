"""
Audio utilities for robust audio file loading and processing
This module provides enhanced audio loading with proper error handling
for common issues like ID3 tag warnings from mpg123
"""

import os
import sys
import numpy as np
import warnings
import logging
from typing import Tuple, Optional, List, Any
from pathlib import Path

# Suppress specific warnings from librosa/mpg123
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*ID3.*")
warnings.filterwarnings("ignore", message=".*comment.*")
warnings.filterwarnings("ignore", message=".*mpg123.*")

# Enhanced stderr suppression class for mpg123 ID3 warnings
class StderrSuppressor:
    def __init__(self, suppress_all=True):
        self.suppress_all = suppress_all
        
    def __enter__(self):
        self._original_stderr = sys.stderr
        if self.suppress_all:
            self._devnull = open(os.devnull, 'w')
            sys.stderr = self._devnull
        else:
            # Only suppress specific patterns
            from io import StringIO
            self._stderr_buffer = StringIO()
            sys.stderr = self._stderr_buffer
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stderr = self._original_stderr
        if hasattr(self, '_devnull'):
            self._devnull.close()
        elif hasattr(self, '_stderr_buffer'):
            # Filter stderr output for ID3-related messages
            stderr_content = self._stderr_buffer.getvalue()
            id3_keywords = ['id3', 'comment', 'mpg123', 'process_comment', 'valid description']
            
            lines = stderr_content.split('\n')
            filtered_lines = []
            for line in lines:
                if not any(keyword.lower() in line.lower() for keyword in id3_keywords):
                    if line.strip():  # Only keep non-empty lines
                        filtered_lines.append(line)
            
            if filtered_lines:
                self._original_stderr.write('\n'.join(filtered_lines))

def suppress_audio_warnings():
    """Configure comprehensive warning suppression for audio processing"""
    import os
    import logging
    import warnings
    
    # Environment variables for low-level suppression
    os.environ['AUDIOREAD_SUPPRESS_WARNINGS'] = '1'
    os.environ['LIBROSA_CACHE_DIR'] = 'cache'
    os.environ['PYTHONWARNINGS'] = 'ignore'
    
    # Suppress librosa and related warnings
    logging.getLogger('librosa').setLevel(logging.ERROR)
    logging.getLogger('numba').setLevel(logging.ERROR)
    logging.getLogger('audioread').setLevel(logging.ERROR)
    logging.getLogger('soundfile').setLevel(logging.ERROR)
    logging.getLogger('matplotlib').setLevel(logging.ERROR)
    
    # Comprehensive warning filters for ID3 and mpg123 issues
    id3_patterns = [
        ".*ID3.*", ".*id3.*", ".*comment.*", ".*mpg123.*", 
        ".*process_comment.*", ".*valid description.*",
        ".*No comment text.*", ".*libmpg123.*", ".*buildtrees.*",
        ".*vcpkg.*", ".*error: No comment.*"
    ]
    
    for pattern in id3_patterns:
        warnings.filterwarnings("ignore", message=pattern)
    
    # General warning suppression
    warnings.filterwarnings("ignore", message=".*PySoundFile failed.*")
    warnings.filterwarnings("ignore", message=".*audioread failed.*")
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)

def load_audio_robust(file_path: str, 
                     target_sr: int = 22050, 
                     mono: bool = True,
                     duration: Optional[float] = None,
                     normalize: bool = True) -> Tuple[np.ndarray, int]:
    """
    Robust audio loading with multiple fallback methods
    
    Args:
        file_path: Path to audio file
        target_sr: Target sample rate
        mono: Convert to mono
        duration: Maximum duration to load
        normalize: Normalize audio
    
    Returns:
        Tuple of (audio_data, sample_rate)
    """
    
    # Apply warning suppression
    suppress_audio_warnings()
    
    with warnings.catch_warnings(), StderrSuppressor():
        warnings.simplefilter("ignore")
        
        try:
            # Method 1: Try librosa (most common)
            import librosa
            audio, sr = librosa.load(
                file_path, 
                sr=target_sr, 
                mono=mono,
                duration=duration,
                res_type='kaiser_fast'
            )
            
            if audio is not None and len(audio) > 0:
                return _post_process_audio(audio, sr, normalize)
                
        except Exception:
            pass
        
        try:
            # Method 2: Try soundfile
            import soundfile as sf
            audio_data, original_sr = sf.read(file_path, dtype='float32')
            
            # Convert to mono if needed
            if mono and len(audio_data.shape) > 1:
                audio_data = np.mean(audio_data, axis=1)
            
            # Resample if needed
            if original_sr != target_sr:
                import librosa
                audio = librosa.resample(audio_data, orig_sr=original_sr, target_sr=target_sr)
            else:
                audio = audio_data
            
            # Apply duration limit
            if duration is not None:
                max_samples = int(target_sr * duration)
                if len(audio) > max_samples:
                    audio = audio[:max_samples]
            
            return _post_process_audio(audio, target_sr, normalize)
            
        except Exception:
            pass
        
        try:
            # Method 3: Try with different librosa parameters
            import librosa
            audio, sr = librosa.load(
                file_path,
                sr=target_sr,
                mono=mono,
                offset=0.0,
                duration=duration
            )
            return _post_process_audio(audio, sr, normalize)
            
        except Exception:
            pass
    
    # If all methods fail, return silence
    fallback_duration = duration if duration is not None else 1.0
    fallback_samples = int(target_sr * fallback_duration)
    return np.zeros(fallback_samples, dtype=np.float32), target_sr

def _post_process_audio(audio: np.ndarray, sr: int, normalize: bool = True) -> Tuple[np.ndarray, int]:
    """Post-process loaded audio"""
    
    if audio is None or len(audio) == 0:
        return np.zeros(sr, dtype=np.float32), sr
    
    # Remove NaN and inf values
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    
    if normalize:
        # Remove DC offset
        audio = audio - np.mean(audio)
        
        # Normalize amplitude
        max_val = np.max(np.abs(audio))
        if max_val > 1e-8:
            audio = audio / max_val * 0.95
    
    return audio.astype(np.float32), sr

def validate_audio_file(file_path: str) -> bool:
    """Check if audio file can be loaded"""
    try:
        audio, sr = load_audio_robust(file_path, duration=1.0)
        return len(audio) > 0 and not np.all(audio == 0)
    except Exception:
        return False

def get_audio_info(file_path: str) -> dict:
    """Get audio file information without loading full audio"""
    try:
        import soundfile as sf
        info = sf.info(file_path)
        return {
            'duration': info.duration,
            'sample_rate': info.samplerate,
            'channels': info.channels,
            'format': info.format,
            'subtype': info.subtype
        }
    except Exception:
        # Fallback to librosa
        try:
            import librosa
            duration = librosa.get_duration(path=file_path)
            return {
                'duration': duration,
                'sample_rate': 22050,  # Default
                'channels': 1,
                'format': 'unknown',
                'subtype': 'unknown'
            }
        except Exception:
            return {
                'duration': 0,
                'sample_rate': 22050,
                'channels': 1,
                'format': 'unknown',
                'subtype': 'unknown'
            }

def clean_audio_files(file_list: List[str], min_duration: float = 0.5) -> List[str]:
    """Remove corrupted or invalid audio files from list"""
    valid_files = []
    
    for file_path in file_list:
        try:
            if os.path.exists(file_path):
                info = get_audio_info(file_path)
                if info['duration'] >= min_duration:
                    if validate_audio_file(file_path):
                        valid_files.append(file_path)
        except Exception:
            continue
    
    return valid_files

# Initialize warning suppression when module is imported
suppress_audio_warnings()