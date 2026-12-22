import os
import sys
import json
import subprocess
from pathlib import Path

def run_noise_analysis():
    """Run noise analysis"""
    print("\n" + "="*80)
    print("STEP 1: NOISE ANALYSIS")
    print("="*80)
    
    os.chdir("audio noise analysis")
    result = subprocess.run([sys.executable, "noise_analyzer.py"], capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
        print("Errors:", result.stderr)
    os.chdir("..")
    
    return "audio noise analysis/noise_analysis_report.json"

def run_noise_removal_comparison():
    """Run noise removal algorithm comparison"""
    print("\n" + "="*80)
    print("STEP 2: NOISE REMOVAL COMPARISON (4 Algorithms)")
    print("="*80)
    
    os.chdir("audio noise analysis")
    result = subprocess.run([sys.executable, "noise_removal_comparison.py"], capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
        print("Errors:", result.stderr)
    os.chdir("..")
    
    return "audio noise analysis/noise_removal_comparison.json"

def run_augmentation_comparison():
    """Run augmentation comparison"""
    print("\n" + "="*80)
    print("STEP 3: AUGMENTATION COMPARISON (3 Methods)")
    print("="*80)
    
    os.chdir("audio augmentation")
    result = subprocess.run([sys.executable, "augmentation_comparison.py"], capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
        print("Errors:", result.stderr)
    os.chdir("..")
    
    return "audio augmentation/augmentation_comparison.json"

def generate_master_report(noise_report, denoising_report, augmentation_report):
    """Generate comprehensive master report"""
    print("\n" + "="*80)
    print("GENERATING MASTER REPORT")
    print("="*80)
    
    master_report = {
        'project': 'Animal Sound Dataset - Audio Analysis',
        'analyses_performed': {
            'noise_analysis': noise_report,
            'noise_removal_comparison': denoising_report,
            'augmentation_comparison': augmentation_report
        }
    }
    
    # Save master report
    with open('MASTER_AUDIO_ANALYSIS_REPORT.json', 'w') as f:
        json.dump(master_report, f, indent=2)
    
    print("✅ Master report saved: MASTER_AUDIO_ANALYSIS_REPORT.json")

def create_readme():
    """Create README for audio analysis"""
    readme_content = """# Audio Noise Analysis & Augmentation

## Overview
This folder contains comprehensive audio analysis tools for the Animal Sound Dataset.

## Analyses Performed

### 1. Noise Analysis
- **Script**: `noise_analyzer.py`
- **Output**: `noise_analysis_report.json`
- **Metrics**: SNR, Spectral Flatness, Zero Crossing Rate, Noise Floor

### 2. Noise Removal Comparison (4 Algorithms)
- **Script**: `noise_removal_comparison.py`
- **Output**: `noise_removal_comparison.json`, `denoised_samples/`
- **Algorithms**:
  1. Spectral Subtraction (Classical)
  2. Wiener Filtering (Classical)
  3. Wavelet Denoising (Modern)
  4. Deep Learning Denoiser (Modern)

### 3. Novel Algorithm
- **Script**: `novel_algorithm.py`
- **Algorithm**: Adaptive Spectral-Wavelet Hybrid Denoising (ASWHD)
- **Features**: Multi-scale analysis, adaptive processing, perceptual weighting

## Usage

### Run Individual Analyses
```bash
# Noise analysis
cd "audio noise analysis"
python noise_analyzer.py

# Noise removal comparison
python noise_removal_comparison.py

# Novel algorithm test
python novel_algorithm.py
```

### Run Complete Pipeline
```bash
python run_all_analyses.py
```

## Requirements
```bash
pip install librosa soundfile numpy scipy pywavelets noisereduce matplotlib
```

## Output Files
- `noise_analysis_report.json` - Noise characteristics
- `noise_removal_comparison.json` - Algorithm comparison
- `denoised_samples/` - Sample denoised audio files
- `MASTER_AUDIO_ANALYSIS_REPORT.json` - Complete analysis summary

## Quality Assurance
All algorithms maintain:
- ✅ Same input/output size
- ✅ Audio integrity
- ✅ Playback compatibility
- ✅ Quality metrics tracking
"""
    
    with open('audio noise analysis/README.md', 'w') as f:
        f.write(readme_content)
    
    print("✅ README created: audio noise analysis/README.md")

def create_augmentation_readme():
    """Create README for augmentation"""
    readme_content = """# Audio Augmentation

## Overview
This folder contains audio augmentation tools for dataset expansion.

## Augmentation Methods

### 1. Time-Pitch Augmentation
- Time stretching (0.9x, 1.1x)
- Pitch shifting (±2 semitones)
- Combined variations

### 2. SpecAugment
- Frequency masking
- Time masking
- Spectrogram-based augmentation

### 3. MixUp & Noise Injection
- White noise injection
- Pink noise injection
- Volume variations
- Time shifting
- Dynamic gain

## Usage

```bash
cd "audio augmentation"
python augmentation_comparison.py
```

## Output
- `augmentation_comparison.json` - Method comparison
- `augmented_samples/` - Sample augmented audio files

## Quality Metrics
- Correlation with original
- Energy ratio
- Spectral distance
- Dynamic range

## Recommendations
Based on analysis, the best method for your use case will be identified.
"""
    
    with open('audio augmentation/README.md', 'w') as f:
        f.write(readme_content)
    
    print("✅ README created: audio augmentation/README.md")

if __name__ == "__main__":
    print("="*80)
    print("MASTER AUDIO ANALYSIS PIPELINE")
    print("="*80)
    print("\nThis will run:")
    print("1. Noise Analysis")
    print("2. Noise Removal Comparison (4 algorithms)")
    print("3. Augmentation Comparison (3 methods)")
    print("\nNote: This may take 30-60 minutes depending on your system.")
    print("="*80)
    
    # Create READMEs
    create_readme()
    create_augmentation_readme()
    
    print("\n📚 Documentation created!")
    print("\nTo run the full analysis pipeline, you can:")
    print("1. Run each script individually (recommended for first time)")
    print("2. Or uncomment the lines below to run automatically")
    
    # Uncomment to run automatically:
    # noise_report = run_noise_analysis()
    # denoising_report = run_noise_removal_comparison()
    # augmentation_report = run_augmentation_comparison()
    # generate_master_report(noise_report, denoising_report, augmentation_report)
    
    print("\n✅ Setup complete!")
