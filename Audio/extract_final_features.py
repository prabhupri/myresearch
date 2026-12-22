"""
Final Dataset Feature Extraction
Extracts features from the combined original + augmented dataset
"""

import sys
import os

# Add feature extractor path
sys.path.insert(0, r"D:\Animals dataset\SOUND\4-comprehensive-audio-feature-extraction")

from feature_extractor import AudioFeatureExtractor

def main():
    """Extract features from final combined dataset"""
    
    print("\n" + "="*80)
    print("FINAL DATASET FEATURE EXTRACTION")
    print("="*80)
    print("\nDataset: Original (240) + Augmented (956) = 1,196 total files")
    print("Features: 130+ audio features across 6 domains")
    print("="*80 + "\n")
    
    # Initialize extractor
    extractor = AudioFeatureExtractor()
    
    # Define paths
    final_dataset_path = r"D:\Animals dataset\SOUND\final dataset"
    wild_path = os.path.join(final_dataset_path, "Wild Animals")
    domestic_path = os.path.join(final_dataset_path, "Domestic Animal Sound")
    output_csv = "FINAL_DATASET_FEATURES.csv"
    
    # Extract features
    df = extractor.process_dataset(
        wild_path=wild_path,
        domestic_path=domestic_path,
        output_csv=output_csv
    )
    
    if df is not None:
        print(f"\n{'='*80}")
        print("FEATURE EXTRACTION COMPLETE!")
        print("="*80)
        print(f"\nOutput: {output_csv}")
        print(f"Total samples: {len(df)}")
        print(f"Total features: {len(df.columns) - 4}")
        
        # Show breakdown
        print(f"\nDataset Breakdown:")
        print(f"  Wild Animals: {len(df[df['category'] == 'wild'])} samples")
        print(f"  Domestic Animals: {len(df[df['category'] == 'domestic'])} samples")
        
        # Show augmentation breakdown
        augmented_count = len(df[df['file_path'].str.contains('Time_Pitch|Time_Domain')])
        original_count = len(df) - augmented_count
        print(f"\nFile Type:")
        print(f"  Original: {original_count} samples")
        print(f"  Augmented: {augmented_count} samples")
        
        print(f"\nTop 10 Animal Classes:")
        print(df['label'].value_counts().head(10))
        
        print("="*80)
        print(f"\n✓ SUCCESS! Features saved to: {output_csv}")
        print("="*80)
    else:
        print("\n[ERROR] Feature extraction failed!")

if __name__ == "__main__":
    main()
