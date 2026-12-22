"""
Final Dataset Creator
Combines original and augmented audio files into a unified dataset structure
"""

import os
import shutil
from pathlib import Path
import sys

def create_final_dataset():
    """Organize original + augmented files into final dataset"""
    
    print("="*80)
    print("FINAL DATASET CREATION")
    print("="*80)
    
    # Define paths
    base_path = r"D:\Animals dataset\SOUND"
    wild_path = os.path.join(base_path, "Wild Animals")
    domestic_path = os.path.join(base_path, "Domestic Animal Sound")
    augmented_path = os.path.join(base_path, "3-audio augmentation", "augmented_samples")
    final_dataset_path = os.path.join(base_path, "final dataset")
    
    # Create final dataset structure
    wild_final = os.path.join(final_dataset_path, "Wild Animals")
    domestic_final = os.path.join(final_dataset_path, "Domestic Animal Sound")
    
    os.makedirs(wild_final, exist_ok=True)
    os.makedirs(domestic_final, exist_ok=True)
    
    print(f"\nCreated structure:")
    print(f"  {wild_final}")
    print(f"  {domestic_final}\n")
    
    stats = {
        'wild_original': 0,
        'wild_augmented': 0,
        'domestic_original': 0,
        'domestic_augmented': 0
    }
    
    # Copy original Wild Animals
    print("Copying Wild Animals (original)...")
    if os.path.exists(wild_path):
        for animal_dir in os.listdir(wild_path):
            src_animal_path = os.path.join(wild_path, animal_dir)
            if os.path.isdir(src_animal_path):
                dst_animal_path = os.path.join(wild_final, animal_dir)
                os.makedirs(dst_animal_path, exist_ok=True)
                
                for file in os.listdir(src_animal_path):
                    if file.endswith(('.wav', '.mp3')):
                        src_file = os.path.join(src_animal_path, file)
                        dst_file = os.path.join(dst_animal_path, file)
                        shutil.copy2(src_file, dst_file)
                        stats['wild_original'] += 1
                        
                print(f"  {animal_dir}: {len([f for f in os.listdir(dst_animal_path) if f.endswith(('.wav', '.mp3'))])} files")
    
    # Copy original Domestic Animals
    print("\nCopying Domestic Animal Sound (original)...")
    if os.path.exists(domestic_path):
        for animal_dir in os.listdir(domestic_path):
            src_animal_path = os.path.join(domestic_path, animal_dir)
            if os.path.isdir(src_animal_path):
                dst_animal_path = os.path.join(domestic_final, animal_dir)
                os.makedirs(dst_animal_path, exist_ok=True)
                
                for file in os.listdir(src_animal_path):
                    if file.endswith(('.wav', '.mp3')):
                        src_file = os.path.join(src_animal_path, file)
                        dst_file = os.path.join(dst_animal_path, file)
                        shutil.copy2(src_file, dst_file)
                        stats['domestic_original'] += 1
                        
                print(f"  {animal_dir}: {len([f for f in os.listdir(dst_animal_path) if f.endswith(('.wav', '.mp3'))])} files")
    
    # Copy augmented samples
    print("\nCopying augmented samples...")
    if os.path.exists(augmented_path):
        for animal_dir in os.listdir(augmented_path):
            src_animal_path = os.path.join(augmented_path, animal_dir)
            if os.path.isdir(src_animal_path):
                # Determine if wild or domestic based on original structure
                is_wild = os.path.exists(os.path.join(wild_path, animal_dir))
                
                if is_wild:
                    dst_animal_path = os.path.join(wild_final, animal_dir)
                    category = 'wild_augmented'
                else:
                    dst_animal_path = os.path.join(domestic_final, animal_dir)
                    category = 'domestic_augmented'
                
                os.makedirs(dst_animal_path, exist_ok=True)
                
                aug_count = 0
                for file in os.listdir(src_animal_path):
                    if file.endswith('.wav'):
                        src_file = os.path.join(src_animal_path, file)
                        dst_file = os.path.join(dst_animal_path, file)
                        shutil.copy2(src_file, dst_file)
                        stats[category] += 1
                        aug_count += 1
                
                print(f"  {animal_dir}: {aug_count} augmented files")
    
    # Print summary
    print(f"\n{'='*80}")
    print("DATASET CREATION COMPLETE")
    print("="*80)
    print(f"\nWild Animals:")
    print(f"  Original: {stats['wild_original']} files")
    print(f"  Augmented: {stats['wild_augmented']} files")
    print(f"  Total: {stats['wild_original'] + stats['wild_augmented']} files")
    
    print(f"\nDomestic Animals:")
    print(f"  Original: {stats['domestic_original']} files")
    print(f"  Augmented: {stats['domestic_augmented']} files")
    print(f"  Total: {stats['domestic_original'] + stats['domestic_augmented']} files")
    
    total = sum(stats.values())
    print(f"\nGRAND TOTAL: {total} files")
    print(f"\nFinal dataset location: {final_dataset_path}")
    print("="*80)
    
    return final_dataset_path, stats

if __name__ == "__main__":
    final_path, stats = create_final_dataset()
    print(f"\n✓ Ready for feature extraction!")
