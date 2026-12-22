# 🚀 Quick Start Guide - Audio Noise Analysis & Augmentation

## Overview

This system provides comprehensive audio analysis for your Animal Sound Dataset:
- **Noise Analysis**: Measure SNR and noise characteristics
- **Noise Removal**: Compare 4 algorithms (2 classical + 2 modern)
- **Augmentation**: Compare 3 methods for dataset expansion
- **Novel Algorithm**: Custom hybrid denoising approach

---

## ⚡ Quick Start (5 Minutes)

### Step 1: Install Dependencies

```bash
cd "d:/Animals dataset/SOUND"
pip install -r requirements_audio_analysis.txt
```

**Required packages**:
- librosa (audio processing)
- soundfile (audio I/O)
- numpy, scipy (numerical computing)
- PyWavelets (wavelet transforms)
- noisereduce (deep learning denoiser)
- matplotlib (visualization)

### Step 2: Run Noise Analysis

```bash
cd "audio noise analysis"
python noise_analyzer.py
```

**Output**: Console report + `noise_analysis_report.json`  
**Time**: ~5-10 minutes

### Step 3: View Results

Check the JSON file for detailed statistics per category.

---

## 📊 Full Analysis Pipeline

### Option A: Run Everything (Recommended for First Time)

```bash
# 1. Noise Analysis
cd "audio noise analysis"
python noise_analyzer.py

# 2. Noise Removal Comparison
python noise_removal_comparison.py

# 3. Augmentation Comparison
cd "../audio augmentation"
python augmentation_comparison.py
```

**Total Time**: 30-60 minutes  
**Output**: 3 JSON reports + sample audio files

### Option B: Use Master Script

```bash
cd "d:/Animals dataset/SOUND"
python run_all_analyses.py
```

---

## 📁 What Gets Created

### Noise Analysis
```
audio noise analysis/
├── noise_analysis_report.json      # SNR statistics per category
└── README.md                        # Documentation
```

### Noise Removal
```
audio noise analysis/
├── noise_removal_comparison.json   # Algorithm comparison
└── denoised_samples/               # Sample denoised audio
    ├── Bengal Tiger/
    ├── Elephant sounds/
    └── ... (all categories)
```

### Augmentation
```
audio augmentation/
├── augmentation_comparison.json    # Method comparison
└── augmented_samples/              # Sample augmented audio
    ├── Bengal Tiger/
    ├── Elephant sounds/
    └── ... (all categories)
```

---

## 🎯 Understanding the Results

### Noise Analysis Report

**Key Metrics**:
- **SNR (dB)**: Signal-to-Noise Ratio
  - > 20 dB: Excellent
  - 15-20 dB: Good
  - 10-15 dB: Fair
  - < 10 dB: Poor (needs denoising)
- **Spectral Flatness**: Noisiness measure (0-1)
- **Noise Floor**: Background noise level

### Noise Removal Comparison

**Algorithms Compared**:
1. Spectral Subtraction (Classical)
2. Wiener Filter (Classical)
3. Wavelet Denoising (Modern)
4. Deep Learning Denoiser (Modern)

**Metrics**:
- SNR improvement (dB)
- Energy preservation (%)
- Correlation with original
- Processing time

**Best Algorithm**: Highest SNR + best correlation

### Augmentation Comparison

**Methods Compared**:
1. Time-Pitch Augmentation
2. SpecAugment
3. MixUp + Noise Injection

**Metrics**:
- Correlation (similarity to original)
- Energy ratio
- Spectral distance
- Dynamic range

**Best Method**: Depends on use case
- Quality preservation → Time-Pitch
- Diversity → SpecAugment or MixUp

---

## 🔧 Customization

### Adjust Sample Size

Edit the scripts to process more/fewer files:

```python
# In noise_removal_comparison.py or augmentation_comparison.py
results = comparer.compare_on_dataset(
    base_path="..",
    output_base="denoised_samples",
    samples_per_category=3  # Change this number
)
```

### Modify Algorithms

Each algorithm has adjustable parameters:

```python
# Spectral Subtraction
clean = self.spectral_subtraction(audio, noise_factor=2.0)  # Adjust factor

# Wavelet Denoising
clean = self.wavelet_denoising(audio, wavelet='db4', level=4)  # Change wavelet

# Augmentation
augmented = self.time_pitch_augmentation(audio, n_augmentations=3)  # More variations
```

---

## 📈 Next Steps After Analysis

### 1. Review Results
- Check SNR levels per category
- Identify categories needing denoising
- Select best denoising algorithm

### 2. Apply to Full Dataset (Optional)

Create a script to denoise all files:

```python
from noise_removal_comparison import NoiseRemovalComparison

comparer = NoiseRemovalComparison()
# Apply best algorithm to all files
```

### 3. Generate Augmented Dataset

Create a script to augment all files:

```python
from augmentation_comparison import AudioAugmentation

augmenter = AudioAugmentation()
# Generate 4-8x dataset size
```

### 4. Quality Validation
- Listen to sample outputs
- Verify metrics are acceptable
- Check file integrity

---

## ⚠️ Troubleshooting

### Import Errors

```bash
# If librosa fails to install
pip install librosa --no-cache-dir

# If noisereduce fails
pip install noisereduce --upgrade
```

### Memory Issues

Reduce samples per category:
```python
samples_per_category=1  # Instead of 3
```

### Slow Processing

- Start with 1-2 samples per category
- Run on subset of categories first
- Use faster algorithms (Spectral Subtraction)

---

## 💡 Tips

1. **Start Small**: Run on 1-2 categories first
2. **Check Outputs**: Listen to denoised/augmented samples
3. **Compare Metrics**: Use JSON reports for decisions
4. **Document Choices**: Note which algorithms work best
5. **Backup Original**: Never overwrite original files

---

## 📞 File Locations

- **Scripts**: `d:/Animals dataset/SOUND/audio noise analysis/`
- **Augmentation**: `d:/Animals dataset/SOUND/audio augmentation/`
- **Requirements**: `d:/Animals dataset/SOUND/requirements_audio_analysis.txt`
- **Master Script**: `d:/Animals dataset/SOUND/run_all_analyses.py`

---

## ✅ Success Checklist

- [ ] Dependencies installed
- [ ] Noise analysis completed
- [ ] Results reviewed
- [ ] Best denoising algorithm identified
- [ ] Best augmentation method identified
- [ ] Sample outputs validated
- [ ] Ready for full dataset processing

---

*Quick Start Guide - Version 1.0*  
*Created: 2025-12-29*
