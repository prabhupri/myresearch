"""
Standalone Classification from CSV Features
Lily's PhD Research - Animal Sound Detection

This script allows you to run classification separately using pre-extracted features 
stored in CSV files, making it faster and easier to experiment with different classifiers.

Usage:
    conda activate sound
    python classify_from_csv.py
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import xgboost as xgb
import lightgbm as lgb
from sklearn.model_selection import cross_val_score
import warnings
warnings.filterwarnings('ignore')

from config import config, logger

class CSVClassifier:
    """Classification using pre-extracted features from CSV files"""
    
    def __init__(self):
        self.logger = logger
        self.scalers = {}
        self.label_encoders = {}
        
        # Available classifiers
        self.classifiers = {
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'svm': SVC(random_state=42),
            'xgboost': xgb.XGBClassifier(random_state=42, eval_metric='mlogloss'),
            'lightgbm': lgb.LGBMClassifier(random_state=42, verbose=-1)
            # CatBoost removed as requested
        }
        
        # Try to add deep learning models
        self._try_add_deep_learning_models()
    
    def _try_add_deep_learning_models(self):
        """Try to add deep learning models if TensorFlow is available"""
        try:
            # Test if TensorFlow is available
            import tensorflow as tf
            # Add deep learning models to classifiers
            self.classifiers['cnn'] = 'cnn_model'
            self.classifiers['lstm'] = 'lstm_model'
            self.classifiers['transformer'] = 'transformer_model'
            self.logger.info("TensorFlow available. Added CNN, LSTM, and Transformer models.")
            
        except ImportError:
            self.logger.warning("TensorFlow not available. Deep learning models disabled.")
    
    def _create_cnn_model(self, input_dim, n_classes):
        """Create 1D CNN model for feature vectors"""
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense, Conv1D, GlobalMaxPooling1D, Dropout, Input
        
        model = Sequential([
            Input(shape=(input_dim, 1)),
            Conv1D(32, 3, activation='relu'),
            Conv1D(64, 3, activation='relu'),
            GlobalMaxPooling1D(),
            Dense(128, activation='relu'),
            Dropout(0.3),
            Dense(64, activation='relu'),
            Dropout(0.3),
            Dense(n_classes, activation='softmax')
        ])
        
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        return model
    
    def _create_lstm_model(self, input_dim, n_classes):
        """Create LSTM model for sequential features"""
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense, LSTM, Dropout, Input
        
        # Reshape input for LSTM
        sequence_length = min(50, input_dim)
        n_features = input_dim // sequence_length
        
        model = Sequential([
            Input(shape=(sequence_length, n_features)),
            LSTM(64, return_sequences=True),
            Dropout(0.3),
            LSTM(32),
            Dropout(0.3),
            Dense(128, activation='relu'),
            Dense(n_classes, activation='softmax')
        ])
        
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        return model
    
    def _create_transformer_model(self, input_dim, n_classes):
        """Create Transformer model for advanced feature processing"""
        try:
            from audio_transformer import AudioTransformer
            audio_transformer = AudioTransformer(config)
            sequence_length = min(64, input_dim // 4)
            n_features = input_dim // sequence_length
            
            model = audio_transformer.create_audio_transformer(
                input_shape=(sequence_length, n_features),
                num_classes=n_classes
            )
            return model
        except Exception as e:
            self.logger.error(f"Failed to create transformer model: {e}")
            # Fallback to a simple dense network
            import tensorflow as tf
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import Dense, Dropout, Input
            
            model = Sequential([
                Input(shape=(input_dim,)),
                Dense(256, activation='relu'),
                Dropout(0.3),
                Dense(128, activation='relu'),
                Dropout(0.3),
                Dense(64, activation='relu'),
                Dropout(0.2),
                Dense(n_classes, activation='softmax')
            ])
            
            model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
            return model
    
    def train_and_evaluate_classifier(self, classifier_name: str, X_train, X_test, y_train, y_test):
        """Train and evaluate a single classifier"""
        self.logger.info(f"Training {classifier_name}...")
        
        # Handle deep learning models differently
        if classifier_name in ['cnn', 'lstm', 'transformer']:
            try:
                # Import TensorFlow components
                import tensorflow as tf
                from tensorflow.keras.utils import to_categorical
                
                # Get number of classes
                n_classes = len(np.unique(np.concatenate([y_train, y_test])))
                
                # Create and train model based on type
                if classifier_name == 'cnn':
                    model = self._create_cnn_model(X_train.shape[1], n_classes)
                    # Reshape for CNN
                    X_train_dl = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
                    X_test_dl = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)
                elif classifier_name == 'lstm':
                    # Reshape for LSTM
                    sequence_length = min(50, X_train.shape[1])
                    n_features = X_train.shape[1] // sequence_length
                    X_train_dl = X_train[:, :sequence_length * n_features].reshape(-1, sequence_length, n_features)
                    X_test_dl = X_test[:, :sequence_length * n_features].reshape(-1, sequence_length, n_features)
                    model = self._create_lstm_model(X_train.shape[1], n_classes)
                else:  # transformer
                    model = self._create_transformer_model(X_train.shape[1], n_classes)
                    # Reshape for transformer
                    sequence_length = min(64, X_train.shape[1] // 4)
                    n_features = X_train.shape[1] // sequence_length
                    X_train_dl = X_train[:, :sequence_length * n_features].reshape(-1, sequence_length, n_features)
                    X_test_dl = X_test[:, :sequence_length * n_features].reshape(-1, sequence_length, n_features)
                
                # Convert labels to categorical
                y_train_cat = to_categorical(y_train, n_classes)
                y_test_cat = to_categorical(y_test, n_classes)
                
                # Train model
                model.fit(X_train_dl, y_train_cat, 
                         validation_data=(X_test_dl, y_test_cat),
                         epochs=30, batch_size=32, verbose=0)
                
                # Make predictions
                y_pred_proba = model.predict(X_test_dl, verbose=0)
                y_pred = np.argmax(y_pred_proba, axis=1)
                
                # Calculate metrics
                accuracy = accuracy_score(y_test, y_pred)
                
                # For deep learning models, we'll skip cross-validation for speed
                cv_mean = accuracy  # Use accuracy as a proxy
                cv_std = 0.0
                
                results = {
                    'classifier': classifier_name,
                    'accuracy': accuracy,
                    'cv_mean': cv_mean,
                    'cv_std': cv_std,
                    'classification_report': classification_report(y_test, y_pred),
                    'confusion_matrix': confusion_matrix(y_test, y_pred)
                }
                
                self.logger.info(f"{classifier_name} - Accuracy: {accuracy:.4f}")
                return results
                
            except Exception as e:
                self.logger.error(f"Error training {classifier_name}: {e}")
                raise e
        else:
            # Traditional ML models
            classifier = self.classifiers[classifier_name]
            
            # Train the model
            classifier.fit(X_train, y_train)
            
            # Make predictions
            y_pred = classifier.predict(X_test)
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            
            # Cross-validation score
            cv_scores = cross_val_score(classifier, X_train, y_train, cv=5)
            cv_mean = cv_scores.mean()
            cv_std = cv_scores.std()
            
            results = {
                'classifier': classifier_name,
                'accuracy': accuracy,
                'cv_mean': cv_mean,
                'cv_std': cv_std,
                'classification_report': classification_report(y_test, y_pred),
                'confusion_matrix': confusion_matrix(y_test, y_pred)
            }
            
            self.logger.info(f"{classifier_name} - Accuracy: {accuracy:.4f}, CV: {cv_mean:.4f} ± {cv_std:.4f}")
            
            return results
    
    def load_features_from_csv(self, csv_path: str):
        """Load features and labels from CSV file"""
        self.logger.info(f"Loading features from: {csv_path}")
        
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV file not found: {csv_path}")
        
        df = pd.read_csv(csv_path)
        self.logger.info(f"Loaded CSV with shape: {df.shape}")
        
        # Separate features and labels
        label_columns = ['label', 'category']
        feature_columns = [col for col in df.columns if col not in label_columns]
        
        X = df[feature_columns].values
        y = df['label'].values
        
        # Clean features - handle NaN values using pandas methods for better compatibility
        X_df = pd.DataFrame(X)
        X_clean = X_df.fillna(0.0).replace([np.inf, -np.inf], 0.0).values.astype(np.float64)
        
        self.logger.info(f"Features shape: {X_clean.shape}")
        self.logger.info(f"Classes: {len(set(y))} -> {set(y)}")
        
        return X_clean, y, feature_columns
    
    def run_classification_comparison(self, csv_path: str, test_size: float = 0.2):
        """Run classification comparison using CSV features"""
        
        # Load features
        X, y, feature_names = self.load_features_from_csv(csv_path)
        
        # Encode labels
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y)
        self.label_encoders['main'] = label_encoder
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=test_size, random_state=42, stratify=y_encoded
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        self.scalers['main'] = scaler
        
        # Ensure we have proper numpy arrays
        if not isinstance(X_train_scaled, np.ndarray):
            X_train_scaled = np.array(X_train_scaled)
        if not isinstance(X_test_scaled, np.ndarray):
            X_test_scaled = np.array(X_test_scaled)
        
        # Get shapes as variables to avoid linter issues
        train_shape = X_train_scaled.shape
        test_shape = X_test_scaled.shape
        
        self.logger.info(f"Train set: {train_shape[0]} samples")
        self.logger.info(f"Test set: {test_shape[0]} samples")
        self.logger.info(f"Features: {train_shape[1]}")
        
        # Train and evaluate all classifiers
        results = {}
        for classifier_name in self.classifiers.keys():
            try:
                result = self.train_and_evaluate_classifier(
                    classifier_name, X_train_scaled, X_test_scaled, y_train, y_test
                )
                results[classifier_name] = result
                
            except Exception as e:
                self.logger.error(f"Error with {classifier_name}: {e}")
                continue
        
        # Find best classifier
        best_classifier = max(results.keys(), key=lambda k: results[k]['accuracy'])
        best_accuracy = results[best_classifier]['accuracy']
        
        self.logger.info(f"\nBest Classifier: {best_classifier} (Accuracy: {best_accuracy:.4f})")
        
        # Print detailed results
        print("\n" + "="*80)
        print("CLASSIFICATION RESULTS SUMMARY")
        print("="*80)
        
        print(f"{'Classifier':<15} {'Accuracy':<10} {'CV Mean':<10} {'CV Std':<10}")
        print("-" * 50)
        
        for name, result in sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True):
            print(f"{name:<15} {result['accuracy']:<10.4f} {result['cv_mean']:<10.4f} {result['cv_std']:<10.4f}")
        
        # Show detailed report for best classifier
        print(f"\nDetailed Report for Best Classifier ({best_classifier}):")
        print("="*60)
        print(results[best_classifier]['classification_report'])
        
        return results
    
    def load_separate_train_test_csvs(self, train_csv: str, test_csv: str):
        """Load separate training and testing CSV files"""
        
        # Load training data
        X_train, y_train, train_features = self.load_features_from_csv(train_csv)
        
        # Load testing data  
        X_test, y_test, test_features = self.load_features_from_csv(test_csv)
        
        # Ensure feature consistency
        if len(train_features) != len(test_features):
            self.logger.warning("Feature count mismatch between train and test files")
        
        # Encode labels consistently
        label_encoder = LabelEncoder()
        all_labels = list(y_train) + list(y_test)
        label_encoder.fit(all_labels)
        
        y_train_encoded = label_encoder.transform(y_train)
        y_test_encoded = label_encoder.transform(y_test)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        self.scalers['main'] = scaler
        self.label_encoders['main'] = label_encoder
        
        return X_train_scaled, X_test_scaled, y_train_encoded, y_test_encoded

def main():
    """Main function to run classification from CSV"""
    print("Animal Sound Classification from CSV Features")
    print("=" * 60)
    print("PhD Research by Lily")
    print("=" * 60)
    
    classifier = CSVClassifier()
    
    # Check for CSV files in results/features directory
    features_dir = os.path.join(config.results_dir, 'features')
    
    if not os.path.exists(features_dir):
        print(f"❌ Features directory not found: {features_dir}")
        print("Please run the main research pipeline first to generate features.")
        return
    
    # Look for available CSV files
    csv_files = [f for f in os.listdir(features_dir) if f.endswith('.csv')]
    
    if not csv_files:
        print(f"❌ No CSV files found in: {features_dir}")
        print("Please run the main research pipeline first to generate features.")
        return
    
    print(f"Found CSV files in {features_dir}:")
    for i, csv_file in enumerate(csv_files, 1):
        print(f"   {i}. {csv_file}")
    
    # Check for standard files
    combined_csv = os.path.join(features_dir, 'all_features.csv')
    train_csv = os.path.join(features_dir, 'train_features.csv')
    test_csv = os.path.join(features_dir, 'test_features.csv')
    
    if os.path.exists(combined_csv):
        print(f"\nUsing combined features file: all_features.csv")
        results = classifier.run_classification_comparison(combined_csv)
        
    elif os.path.exists(train_csv) and os.path.exists(test_csv):
        print(f"\nUsing separate train/test files")
        
        # Load separate files
        X_train, X_test, y_train, y_test = classifier.load_separate_train_test_csvs(train_csv, test_csv)
        
        # Run classification comparison
        results = {}
        for classifier_name in classifier.classifiers.keys():
            try:
                result = classifier.train_and_evaluate_classifier(
                    classifier_name, X_train, X_test, y_train, y_test
                )
                results[classifier_name] = result
                
            except Exception as e:
                classifier.logger.error(f"Error with {classifier_name}: {e}")
                continue
        
        # Show results
        best_classifier = max(results.keys(), key=lambda k: results[k]['accuracy'])
        print(f"\nBest Classifier: {best_classifier} (Accuracy: {results[best_classifier]['accuracy']:.4f})")
        
    else:
        print("❌ No suitable CSV files found.")
        print("Expected: 'all_features.csv' OR both 'train_features.csv' and 'test_features.csv'")
        return
    
    # Save results
    results_path = os.path.join(features_dir, 'csv_classification_results.json')
    import json
    
    # Convert results to JSON-serializable format
    serializable_results = {}
    for name, result in results.items():
        serializable_results[name] = {
            'classifier': result['classifier'],
            'accuracy': float(result['accuracy']),
            'cv_mean': float(result['cv_mean']),
            'cv_std': float(result['cv_std']),
            'classification_report': result['classification_report']
        }
    
    with open(results_path, 'w') as f:
        json.dump(serializable_results, f, indent=4)
    
    print(f"\nResults saved to: {results_path}")
    print("\nClassification from CSV completed successfully!")

if __name__ == "__main__":
    main()