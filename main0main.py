"""
Main Pipeline Verification Script
Verifies the complete flow from raw input to classifier:
Raw Input -> 1-datasetanalysis.py -> 2-preprocessing.py -> 3-MOTIONENTANG.py -> 4-featurefusion.py -> 5-classification.py

Author: Prabhu (PhD Researcher)
Date: 2026-02-03
"""

import os
import sys
import time
import subprocess
import glob
import pandas as pd
import numpy as np
from pathlib import Path

def run_script(script_name, description):
    """Run a Python script and verify its output"""
    print(f"\n{'='*60}")
    print(f"STEP: {description}")
    print(f"Running: {script_name}")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    try:
        # Run the script
        result = subprocess.run([sys.executable, script_name], 
                              capture_output=True, 
                              text=True, 
                              cwd=os.getcwd())
        
        execution_time = time.time() - start_time
        
        if result.returncode == 0:
            print(f"✅ SUCCESS: {script_name} completed in {execution_time:.2f} seconds")
            if result.stdout:
                print("Output:")
                print(result.stdout[-500:])  # Show last 500 chars to avoid spam
            return True, execution_time
        else:
            print(f"❌ FAILED: {script_name}")
            print("Error output:")
            print(result.stderr)
            return False, execution_time
            
    except Exception as e:
        print(f"❌ ERROR running {script_name}: {e}")
        return False, 0

def verify_outputs(step_name, expected_outputs):
    """Verify that expected output files/directories exist"""
    print(f"\nVerifying outputs for {step_name}...")
    all_found = True
    
    for output in expected_outputs:
        if isinstance(output, str):
            # Single file/directory
            if os.path.exists(output):
                if os.path.isdir(output):
                    file_count = len(glob.glob(os.path.join(output, "*")))
                    print(f"✅ Found directory: {output} ({file_count} items)")
                else:
                    size = os.path.getsize(output)
                    print(f"✅ Found file: {output} ({size} bytes)")
            else:
                print(f"❌ Missing: {output}")
                all_found = False
        else:
            # Function-based verification
            try:
                result = output()
                if result:
                    print(f"✅ Verification passed")
                else:
                    print(f"❌ Verification failed")
                    all_found = False
            except Exception as e:
                print(f"❌ Verification error: {e}")
                all_found = False
    
    return all_found

def verify_dataset_analysis():
    """Verify outputs from dataset analysis"""
    expected_outputs = [
        "1-datasetresult",
        lambda: os.path.exists("1-datasetresult/dataset_analysis.csv") and 
                os.path.getsize("1-datasetresult/dataset_analysis.csv") > 0
    ]
    return verify_outputs("Dataset Analysis", expected_outputs)

def verify_preprocessing():
    """Verify outputs from preprocessing"""
    expected_outputs = [
        "preprocessed_videos",
        "preprocessing_plots",
        lambda: len(glob.glob("preprocessed_videos/**/*.npy", recursive=True)) > 0
    ]
    return verify_outputs("Preprocessing", expected_outputs)

def verify_motion_entanglement():
    """Verify outputs from motion entanglement"""
    expected_outputs = [
        "disentangled_features",
        "disentangled_plots",
        lambda: len(glob.glob("disentangled_features/**/*.npy", recursive=True)) >= 3  # appearance, diff, flow
    ]
    return verify_outputs("Motion Entanglement", expected_outputs)

def verify_feature_fusion():
    """Verify outputs from feature fusion"""
    expected_outputs = [
        "spatiotemporal_features",
        lambda: os.path.exists("spatiotemporal_features/fused_features.csv") and
                os.path.getsize("spatiotemporal_features/fused_features.csv") > 0
    ]
    return verify_outputs("Feature Fusion", expected_outputs)

def verify_classification():
    """Verify outputs from classification"""
    expected_outputs = [
        "classification_results_comprehensive",
        lambda: len(glob.glob("classification_results_comprehensive/**/metrics_report.csv", recursive=True)) >= 2
    ]
    return verify_outputs("Classification", expected_outputs)

def check_data_integrity():
    """Perform cross-step data integrity checks"""
    print(f"\n{'='*60}")
    print("DATA INTEGRITY CHECKS")
    print(f"{'='*60}")
    
    checks_passed = 0
    total_checks = 0
    
    # Check 1: Verify preprocessing output structure
    total_checks += 1
    npy_files = glob.glob("preprocessed_videos/**/*.npy", recursive=True)
    if npy_files:
        try:
            sample_data = np.load(npy_files[0])
            expected_shape = (32, 3, 224, 224)  # From preprocessing config
            if sample_data.shape == expected_shape:
                print(f"✅ Preprocessing data shape correct: {sample_data.shape}")
                checks_passed += 1
            else:
                print(f"❌ Preprocessing data shape incorrect: {sample_data.shape} (expected {expected_shape})")
        except Exception as e:
            print(f"❌ Error loading preprocessing data: {e}")
    else:
        print("❌ No preprocessing data found")
    
    # Check 2: Verify feature extraction output
    total_checks += 1
    if os.path.exists("spatiotemporal_features/fused_features.csv"):
        try:
            df = pd.read_csv("spatiotemporal_features/fused_features.csv")
            if len(df) > 0 and len(df.columns) > 10:  # Should have many features
                print(f"✅ Feature fusion successful: {len(df)} samples, {len(df.columns)} features")
                checks_passed += 1
            else:
                print(f"❌ Feature fusion data seems incomplete: {len(df)} samples, {len(df.columns)} features")
        except Exception as e:
            print(f"❌ Error reading feature data: {e}")
    else:
        print("❌ Feature fusion CSV not found")
    
    # Check 3: Verify classification results
    total_checks += 1
    metrics_files = glob.glob("classification_results_comprehensive/**/metrics_report.csv", recursive=True)
    if metrics_files:
        try:
            for metrics_file in metrics_files:
                df = pd.read_csv(metrics_file)
                if len(df) > 0:
                    print(f"✅ Classification results found: {len(df)} models evaluated")
                    print("Sample metrics:")
                    print(df.head())
                    checks_passed += 1
                    break
        except Exception as e:
            print(f"❌ Error reading classification results: {e}")
    else:
        print("❌ No classification results found")
    
    print(f"\nData Integrity Summary: {checks_passed}/{total_checks} checks passed")
    return checks_passed == total_checks

def main():
    """Main pipeline verification function"""
    print("ANIMAL VIDEO CLASSIFICATION PIPELINE VERIFICATION")
    print("=" * 60)
    print("This script will verify the complete pipeline flow:")
    print("Raw Input → Dataset Analysis → Preprocessing → Motion Entanglement → Feature Fusion → Classification")
    print("=" * 60)
    
    # Check if raw data exists
    raw_data_path = r"D:\Animals dataset\Video"
    if not os.path.exists(raw_data_path):
        print(f"❌ ERROR: Raw data not found at {raw_data_path}")
        print("Please ensure your video dataset is located at the correct path.")
        return False
    
    print(f"✅ Raw data found at: {raw_data_path}")
    
    # Pipeline steps
    pipeline_steps = [
        ("1-datasetanalysis.py", "Dataset Analysis and Statistics", verify_dataset_analysis),
        ("2-preprocessing.py", "Video Preprocessing", verify_preprocessing),
        ("3-MOTIONENTANG.py", "Motion-Appearance Disentanglement", verify_motion_entanglement),
        ("4-featurefusion.py", "Feature Extraction and Fusion", verify_feature_fusion),
        ("5-classification.py", "Model Training and Evaluation", verify_classification)
    ]
    
    results = []
    total_start_time = time.time()
    
    # Run each step
    for script_name, description, verification_func in pipeline_steps:
        success, exec_time = run_script(script_name, description)
        results.append({
            'step': description,
            'script': script_name,
            'success': success,
            'execution_time': exec_time
        })
        
        if success:
            # Verify outputs
            outputs_verified = verification_func()
            if not outputs_verified:
                print(f"⚠️  Output verification failed for {description}")
        else:
            print(f"❌ Pipeline stopped due to failure in {description}")
            break
    
    total_time = time.time() - total_start_time
    
    # Summary
    print(f"\n{'='*60}")
    print("PIPELINE VERIFICATION SUMMARY")
    print(f"{'='*60}")
    
    successful_steps = sum(1 for r in results if r['success'])
    print(f"Steps completed: {successful_steps}/{len(results)}")
    print(f"Total execution time: {total_time:.2f} seconds")
    
    print("\nDetailed Results:")
    for result in results:
        status = "✅ PASS" if result['success'] else "❌ FAIL"
        print(f"{status} {result['step']} ({result['execution_time']:.2f}s)")
    
    # Data integrity check
    if successful_steps == len(results):
        integrity_passed = check_data_integrity()
        if integrity_passed:
            print(f"\n🎉 PIPELINE VERIFICATION COMPLETE - ALL CHECKS PASSED! 🎉")
            print("The complete pipeline from raw input to classifier is working correctly.")
        else:
            print(f"\n⚠️  Pipeline completed but data integrity checks failed.")
            print("Please review the data integrity issues above.")
            return False
    else:
        print(f"\n❌ PIPELINE VERIFICATION FAILED")
        print("Some steps failed. Please check the error messages above.")
        return False
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)