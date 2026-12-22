"""
Demo script showing how to use the Animal Sound Research Framework
Run this for a quick demonstration of the framework capabilities
"""

import os
import sys
from pathlib import Path

# Add current directory to path for imports
sys.path.append(str(Path(__file__).parent))

from config import config, logger
from data_loader import DataLoader
from preprocessing import PreprocessingComparator
from feature_extraction import FeatureExtractor
from classification import ClassificationComparator
from explainable_ai import ExplainabilityAnalyzer
from evaluation import EvaluationMetrics, ResultsVisualizer

def demo_data_loading():
    """Demonstrate data loading capabilities"""
    print("\n" + "="*50)
    print("DEMO: Data Loading & Analysis")
    print("="*50)
    
    data_loader = DataLoader(config)
    
    # Load dataset
    dataset_info = data_loader.load_dataset()
    
    print(f"Dataset Summary:")
    print(f"   Total samples: {dataset_info['total_samples']}")
    print(f"   Domestic classes: {len(dataset_info['domestic_classes'])}")
    print(f"   Wild classes: {len(dataset_info['wild_classes'])}")
    print(f"   All classes: {dataset_info['all_classes']}")
    
    # Show class distribution
    print(f"\nClass Distribution:")
    for animal, count in dataset_info['class_distribution'].items():
        print(f"   {animal}: {count} samples")
    
    # Create dataset summary plot
    try:
        plot_path = data_loader.create_dataset_summary_plot()
        print(f"\nDataset summary plot saved: {plot_path}")
    except Exception as e:
        print(f"   Warning: Could not create plot: {e}")
    
    return dataset_info

def demo_preprocessing():
    """Demonstrate preprocessing comparison"""
    print("\n" + "="*50)
    print("DEMO: Preprocessing Methods Comparison")
    print("="*50)
    
    # Use subset of methods for demo
    config.preprocessing_methods = ['raw', 'noise_reduction', 'normalization']
    
    preprocessor = PreprocessingComparator(config)
    
    print(f"🔄 Comparing preprocessing methods: {config.preprocessing_methods}")
    print("   This may take a few minutes...")
    
    try:
        results = preprocessor.compare_all_methods()
        
        print(f"\nPreprocessing comparison completed!")
        print(f"   Methods tested: {len(results)}")
        
        # Show summary
        for method, result in results.items():
            processed_files = result.get('processed_files', 0)
            processing_time = result.get('processing_time', 0)
            errors = len(result.get('errors', []))
            
            print(f"   {method}:")
            print(f"     - Files processed: {processed_files}")
            print(f"     - Processing time: {processing_time:.2f}s")
            print(f"     - Errors: {errors}")
        
        return results
        
    except Exception as e:
        print(f"❌ Preprocessing demo failed: {e}")
        return {}

def demo_feature_extraction():
    """Demonstrate feature extraction comparison"""
    print("\n" + "="*50)
    print("DEMO: Feature Extraction Methods")
    print("="*50)
    
    # Use subset of methods for demo
    config.feature_methods = ['mfcc', 'spectral_features', 'mel_spectrogram']
    
    feature_extractor = FeatureExtractor(config)
    
    print(f"🔄 Comparing feature extraction methods: {config.feature_methods}")
    print("   This may take a few minutes...")
    
    try:
        results = feature_extractor.compare_all_methods()
        
        print(f"\nFeature extraction comparison completed!")
        
        # Show summary
        for method, result in results.items():
            extracted_files = result.get('extracted_files', 0)
            extraction_time = result.get('extraction_time', 0)
            feature_dims = result.get('feature_dimensions', 0)
            
            print(f"   {method}:")
            print(f"     - Files processed: {extracted_files}")
            print(f"     - Extraction time: {extraction_time:.2f}s")
            print(f"     - Feature dimensions: {feature_dims}")
        
        return results
        
    except Exception as e:
        print(f"❌ Feature extraction demo failed: {e}")
        return {}

def demo_classification():
    """Demonstrate classification comparison"""
    print("\n" + "="*50)
    print("DEMO: Classification Methods")
    print("="*50)
    
    # Use subset of methods for demo (faster methods)
    config.classification_methods = ['random_forest', 'xgboost', 'svm']
    
    classifier = ClassificationComparator(config)
    
    print(f"🔄 Comparing classification methods: {config.classification_methods}")
    print("   This may take several minutes...")
    
    try:
        results = classifier.compare_all_methods()
        
        print(f"\nClassification comparison completed!")
        
        # Show summary
        for method, result in results.items():
            if result.get('errors'):
                print(f"   {method}: ❌ Failed - {result['errors']}")
                continue
                
            metrics = result.get('metrics', {})
            training_time = result.get('training_time', 0)
            
            print(f"   {method}:")
            print(f"     - Accuracy: {metrics.get('accuracy', 0):.4f}")
            print(f"     - F1-Score: {metrics.get('f1_score', 0):.4f}")
            print(f"     - Training time: {training_time:.2f}s")
        
        return results
        
    except Exception as e:
        print(f"❌ Classification demo failed: {e}")
        return {}

def demo_explainability():
    """Demonstrate explainable AI"""
    print("\n" + "="*50)
    print("DEMO: Explainable AI Analysis")
    print("="*50)
    
    explainer = ExplainabilityAnalyzer(config)
    
    print("🔄 Analyzing model explainability...")
    print("   Note: This is a demonstration with simulated results")
    
    try:
        results = explainer.analyze_best_models()
        
        print(f"\nExplainability analysis completed!")
        
        # Show summary
        if 'shap_analysis' in results:
            print("   SHAP Analysis: Available")
        
        if 'lime_analysis' in results:
            print("   LIME Analysis: Available")
        
        if 'permutation_importance' in results:
            print("   Permutation Importance: Available")
        
        return results
        
    except Exception as e:
        print(f"❌ Explainability demo failed: {e}")
        return {}

def demo_visualization():
    """Demonstrate visualization capabilities"""
    print("\n" + "="*50)
    print("DEMO: Results Visualization")
    print("="*50)
    
    visualizer = ResultsVisualizer(config)
    
    # Create sample results for visualization
    sample_results = {
        'classification': {
            'random_forest': {
                'metrics': {'accuracy': 0.85, 'f1_score': 0.83},
                'training_time': 45.2,
                'errors': []
            },
            'xgboost': {
                'metrics': {'accuracy': 0.88, 'f1_score': 0.86},
                'training_time': 67.3,
                'errors': []
            }
        }
    }
    
    try:
        visualizer.create_all_plots(sample_results)
        print("Visualization plots created!")
        print(f"   Plots saved in: {config.plots_dir}")
        
    except Exception as e:
        print(f"❌ Visualization demo failed: {e}")

def main():
    """Run the complete demo"""
    print("🐾 Animal Sound Detection Research Framework - DEMO")
    print("="*60)
    print("Welcome to the comprehensive research framework demo!")
    print("This will demonstrate key capabilities of the system.\n")
    
    # Setup
    print("Setting up demo environment...")
    config.create_directories()
    print("   Output directories created")
    
    # Demo sections
    all_results = {}
    
    # 1. Data Loading
    dataset_info = demo_data_loading()
    if dataset_info:
        all_results['data_info'] = dataset_info
    
    # 2. Preprocessing (optional - can be slow)
    user_input = input("\n❓ Run preprocessing demo? (y/n, default=n): ").lower().strip()
    if user_input == 'y':
        preprocessing_results = demo_preprocessing()
        if preprocessing_results:
            all_results['preprocessing'] = preprocessing_results
    
    # 3. Feature Extraction (optional - can be slow)
    user_input = input("\n❓ Run feature extraction demo? (y/n, default=n): ").lower().strip()
    if user_input == 'y':
        feature_results = demo_feature_extraction()
        if feature_results:
            all_results['features'] = feature_results
    
    # 4. Classification (optional - can be slow)
    user_input = input("\n❓ Run classification demo? (y/n, default=n): ").lower().strip()
    if user_input == 'y':
        classification_results = demo_classification()
        if classification_results:
            all_results['classification'] = classification_results
    
    # 5. Explainability (fast)
    explainability_results = demo_explainability()
    if explainability_results:
        all_results['explainability'] = explainability_results
    
    # 6. Visualization (fast)
    demo_visualization()
    
    # Summary
    print("\n" + "="*60)
    print("DEMO COMPLETED!")
    print("="*60)
    print("Demo results summary:")
    print(f"   Results directory: {config.results_dir}")
    print(f"   Plots directory: {config.plots_dir}")
    print(f"   📋 Logs directory: {config.logs_dir}")
    
    print(f"\n   Phases completed:")
    for phase in ['data_info', 'preprocessing', 'features', 'classification', 'explainability']:
        status = "Done" if phase in all_results else "Pending"
        print(f"   {status} {phase.replace('_', ' ').title()}")
    
    print(f"\nTo run the complete research framework:")
    print(f"   python main.py")
    
    print(f"\n📖 For detailed information:")
    print(f"   Check README.md")
    
    print(f"\nHappy Researching!")

if __name__ == "__main__":
    main()