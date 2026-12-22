"""
Enhanced Classification Module for Phase-2 Implementation
PhD Research by Lily - Animal Sound Detection Framework

This module implements:
7. ADVANCED CLASSIFICATION FRAMEWORK
8. MODEL EVALUATION & VALIDATION
9. EXPLAINABLE AI & INTERPRETABILITY
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import Dict, List, Tuple, Any, Optional
import warnings
warnings.filterwarnings('ignore')

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

try:
    import catboost as cb
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, Model
    from tensorflow.keras.layers import Dense, Conv1D, Conv2D, LSTM, GRU, Bidirectional
    from tensorflow.keras.layers import GlobalMaxPooling1D, GlobalAveragePooling1D, Dropout
    from tensorflow.keras.layers import Input, Attention, MultiHeadAttention, LayerNormalization
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

from tqdm import tqdm
from config import config, logger

class EnhancedClassifier:
    """Enhanced classification with comprehensive model comparison"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logger
        self.models = {}
        self.results = {}
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
    def compare_all_classification_methods(self, features: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
        """Compare all available classification methods"""
        self.logger.info("Starting comprehensive classification comparison...")
        
        # Encode labels
        encoded_labels = self.label_encoder.fit_transform(labels)
        
        # Scale features
        scaled_features = self.scaler.fit_transform(features)
        
        results = {}
        
        # Traditional ML methods
        results.update(self._compare_traditional_ml(scaled_features, encoded_labels))
        
        # Deep Learning methods
        if TF_AVAILABLE:
            results.update(self._compare_deep_learning(scaled_features, encoded_labels))
        
        # Ensemble methods
        results.update(self._compare_ensemble_methods(scaled_features, encoded_labels))
        
        # Custom architectures
        if self.config.custom_architectures and TF_AVAILABLE:
            results.update(self._compare_custom_architectures(scaled_features, encoded_labels))
        
        # Generate comprehensive comparison
        comparison_results = self._generate_comprehensive_comparison(results)
        
        # Save results to CSV
        self._save_classification_results_to_csv(results, comparison_results)
        
        return comparison_results
    
    def _compare_traditional_ml(self, features: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
        """Compare traditional machine learning methods"""
        self.logger.info("Comparing traditional ML methods...")
        
        results = {}
        
        # Random Forest
        try:
            rf = RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42)
            results['random_forest'] = self._evaluate_model(rf, features, labels, 'Random Forest')
        except Exception as e:
            self.logger.error(f"Random Forest failed: {e}")
        
        # Support Vector Machine
        try:
            svm = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=42)
            results['svm_rbf'] = self._evaluate_model(svm, features, labels, 'SVM (RBF)')
            
            svm_poly = SVC(kernel='poly', degree=3, C=1.0, probability=True, random_state=42)
            results['svm_poly'] = self._evaluate_model(svm_poly, features, labels, 'SVM (Polynomial)')
        except Exception as e:
            self.logger.error(f"SVM failed: {e}")
        
        # XGBoost
        if XGBOOST_AVAILABLE:
            try:
                xgb_model = xgb.XGBClassifier(
                    n_estimators=200, max_depth=8, learning_rate=0.1,
                    subsample=0.8, colsample_bytree=0.8, random_state=42
                )
                results['xgboost'] = self._evaluate_model(xgb_model, features, labels, 'XGBoost')
            except Exception as e:
                self.logger.error(f"XGBoost failed: {e}")
        
        # LightGBM
        if LIGHTGBM_AVAILABLE:
            try:
                lgb_model = lgb.LGBMClassifier(
                    n_estimators=200, max_depth=8, learning_rate=0.1,
                    subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1
                )
                results['lightgbm'] = self._evaluate_model(lgb_model, features, labels, 'LightGBM')
            except Exception as e:
                self.logger.error(f"LightGBM failed: {e}")
        
        # CatBoost
        if CATBOOST_AVAILABLE:
            try:
                cat_model = cb.CatBoostClassifier(
                    iterations=200, depth=8, learning_rate=0.1,
                    random_seed=42, verbose=False
                )
                results['catboost'] = self._evaluate_model(cat_model, features, labels, 'CatBoost')
            except Exception as e:
                self.logger.error(f"CatBoost failed: {e}")
        
        return results
    
    def _compare_deep_learning(self, features: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
        """Compare deep learning methods"""
        self.logger.info("Comparing deep learning methods...")
        
        results = {}
        n_classes = len(np.unique(labels))
        
        try:
            # 1D CNN for feature vectors
            cnn_1d = self._create_cnn_1d_model(features.shape[1], n_classes)
            results['cnn_1d'] = self._evaluate_deep_model(cnn_1d, features, labels, 'CNN-1D')
            
            # Dense Neural Network
            dense_nn = self._create_dense_nn_model(features.shape[1], n_classes)
            results['dense_nn'] = self._evaluate_deep_model(dense_nn, features, labels, 'Dense NN')
            
            # Advanced architectures
            if features.shape[1] > 100:  # Only for sufficient feature dimensions
                # Residual Network
                resnet = self._create_resnet_model(features.shape[1], n_classes)
                results['resnet'] = self._evaluate_deep_model(resnet, features, labels, 'ResNet')
                
                # Attention-based model
                attention_model = self._create_attention_model(features.shape[1], n_classes)
                results['attention'] = self._evaluate_deep_model(attention_model, features, labels, 'Attention')
            
        except Exception as e:
            self.logger.error(f"Deep learning comparison failed: {e}")
        
        return results
    
    def _compare_ensemble_methods(self, features: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
        """Compare ensemble methods"""
        self.logger.info("Comparing ensemble methods...")
        
        results = {}
        
        try:
            # Base models for ensembling
            base_models = []
            
            # Random Forest
            rf = RandomForestClassifier(n_estimators=100, random_state=42)
            base_models.append(('rf', rf))
            
            # SVM
            svm = SVC(probability=True, random_state=42)
            base_models.append(('svm', svm))
            
            # XGBoost (if available)
            if XGBOOST_AVAILABLE:
                xgb_model = xgb.XGBClassifier(n_estimators=100, random_state=42)
                base_models.append(('xgb', xgb_model))
            
            # Voting Classifier (Hard and Soft)
            if len(base_models) >= 2:
                voting_hard = VotingClassifier(estimators=base_models, voting='hard')
                results['voting_hard'] = self._evaluate_model(voting_hard, features, labels, 'Voting (Hard)')
                
                voting_soft = VotingClassifier(estimators=base_models, voting='soft')
                results['voting_soft'] = self._evaluate_model(voting_soft, features, labels, 'Voting (Soft)')
            
            # Stacking Classifier
            if len(base_models) >= 2:
                stacking = StackingClassifier(
                    estimators=base_models,
                    final_estimator=RandomForestClassifier(n_estimators=50, random_state=42),
                    cv=3
                )
                results['stacking'] = self._evaluate_model(stacking, features, labels, 'Stacking')
            
        except Exception as e:
            self.logger.error(f"Ensemble methods comparison failed: {e}")
        
        return results
    
    def _compare_custom_architectures(self, features: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
        """Compare custom architectures"""
        self.logger.info("Comparing custom architectures...")
        
        results = {}
        n_classes = len(np.unique(labels))
        
        try:
            # CILNN (Custom Intelligent Learning Neural Network)
            cilnn = self._create_cilnn_model(features.shape[1], n_classes)
            results['cilnn'] = self._evaluate_deep_model(cilnn, features, labels, 'CILNN')
            
            # Hybrid CNN-RNN
            hybrid_model = self._create_hybrid_cnn_rnn_model(features.shape[1], n_classes)
            results['hybrid_cnn_rnn'] = self._evaluate_deep_model(hybrid_model, features, labels, 'Hybrid CNN-RNN')
            
            # Multi-scale feature fusion
            multiscale = self._create_multiscale_model(features.shape[1], n_classes)
            results['multiscale'] = self._evaluate_deep_model(multiscale, features, labels, 'Multi-scale')
            
        except Exception as e:
            self.logger.error(f"Custom architectures comparison failed: {e}")
        
        return results
    
    def _evaluate_model(self, model, features: np.ndarray, labels: np.ndarray, model_name: str) -> Dict[str, Any]:
        """Evaluate a single model with comprehensive metrics"""
        try:
            # Cross-validation
            cv_scores = cross_val_score(model, features, labels, cv=5, scoring='accuracy')
            
            # Train on full dataset for additional metrics
            from sklearn.model_selection import train_test_split
            X_train, X_test, y_train, y_test = train_test_split(
                features, labels, test_size=0.2, random_state=42, stratify=labels
            )
            
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            report = classification_report(y_test, y_pred, output_dict=True)
            cm = confusion_matrix(y_test, y_pred)
            
            results = {
                'model_name': model_name,
                'cv_accuracy_mean': float(cv_scores.mean()),
                'cv_accuracy_std': float(cv_scores.std()),
                'test_accuracy': float(accuracy),
                'precision_macro': float(report['macro avg']['precision']),
                'recall_macro': float(report['macro avg']['recall']),
                'f1_macro': float(report['macro avg']['f1-score']),
                'confusion_matrix': cm.tolist(),
                'classification_report': report,
                'model_object': model
            }
            
            self.logger.info(f"Completed {model_name} - Accuracy: {accuracy:.4f}, CV: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
            
            return results
            
        except Exception as e:
            self.logger.error(f"Model evaluation failed for {model_name}: {e}")
            return {'model_name': model_name, 'error': str(e)}
    
    def _evaluate_deep_model(self, model, features: np.ndarray, labels: np.ndarray, model_name: str) -> Dict[str, Any]:
        """Evaluate a deep learning model"""
        try:
            from sklearn.model_selection import train_test_split
            from tensorflow.keras.utils import to_categorical
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                features, labels, test_size=0.2, random_state=42, stratify=labels
            )
            
            # Convert labels to categorical
            n_classes = len(np.unique(labels))
            y_train_cat = to_categorical(y_train, n_classes)
            y_test_cat = to_categorical(y_test, n_classes)
            
            # Reshape features for model input
            X_train_reshaped = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
            X_test_reshaped = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)
            
            # Train model
            history = model.fit(
                X_train_reshaped, y_train_cat,
                validation_data=(X_test_reshaped, y_test_cat),
                epochs=50, batch_size=32, verbose=0
            )
            
            # Evaluate
            y_pred_proba = model.predict(X_test_reshaped, verbose=0)
            y_pred = np.argmax(y_pred_proba, axis=1)
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            report = classification_report(y_test, y_pred, output_dict=True)
            cm = confusion_matrix(y_test, y_pred)
            
            results = {
                'model_name': model_name,
                'test_accuracy': float(accuracy),
                'precision_macro': float(report['macro avg']['precision']),
                'recall_macro': float(report['macro avg']['recall']),
                'f1_macro': float(report['macro avg']['f1-score']),
                'confusion_matrix': cm.tolist(),
                'classification_report': report,
                'training_history': {
                    'loss': [float(x) for x in history.history['loss']],
                    'accuracy': [float(x) for x in history.history.get('accuracy', [])],
                    'val_loss': [float(x) for x in history.history['val_loss']],
                    'val_accuracy': [float(x) for x in history.history.get('val_accuracy', [])]
                },
                'model_object': model
            }
            
            self.logger.info(f"Completed {model_name} - Accuracy: {accuracy:.4f}")
            
            return results
            
        except Exception as e:
            self.logger.error(f"Deep model evaluation failed for {model_name}: {e}")
            return {'model_name': model_name, 'error': str(e)}
    
    # Model creation methods
    def _create_cnn_1d_model(self, input_dim: int, n_classes: int):
        """Create 1D CNN model for feature vectors"""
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
    
    def _create_dense_nn_model(self, input_dim: int, n_classes: int):
        """Create dense neural network"""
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
    
    def _create_resnet_model(self, input_dim: int, n_classes: int):
        """Create ResNet-like model for features"""
        inputs = Input(shape=(input_dim, 1))
        
        # First block
        x = Conv1D(64, 3, padding='same', activation='relu')(inputs)
        x = Conv1D(64, 3, padding='same', activation='relu')(x)
        residual = Conv1D(64, 1, padding='same')(inputs)
        x = tf.keras.layers.Add()([x, residual])
        x = tf.keras.layers.Activation('relu')(x)
        
        # Second block
        residual = x
        x = Conv1D(128, 3, padding='same', activation='relu')(x)
        x = Conv1D(128, 3, padding='same', activation='relu')(x)
        residual = Conv1D(128, 1, padding='same')(residual)
        x = tf.keras.layers.Add()([x, residual])
        x = tf.keras.layers.Activation('relu')(x)
        
        # Global pooling and classification
        x = GlobalAveragePooling1D()(x)
        x = Dense(128, activation='relu')(x)
        x = Dropout(0.3)(x)
        outputs = Dense(n_classes, activation='softmax')(x)
        
        model = Model(inputs, outputs)
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        return model
    
    def _create_attention_model(self, input_dim: int, n_classes: int):
        """Create attention-based model"""
        inputs = Input(shape=(input_dim, 1))
        
        # Multi-head attention
        attention_output = MultiHeadAttention(num_heads=4, key_dim=64)(inputs, inputs)
        attention_output = LayerNormalization()(attention_output)
        
        # Add & Norm
        x = tf.keras.layers.Add()([inputs, attention_output])
        x = LayerNormalization()(x)
        
        # Feed-forward
        ff_output = Dense(256, activation='relu')(x)
        ff_output = Dense(input_dim)(ff_output)
        
        # Add & Norm
        x = tf.keras.layers.Add()([x, ff_output])
        x = LayerNormalization()(x)
        
        # Global pooling and classification
        x = GlobalAveragePooling1D()(x)
        x = Dense(128, activation='relu')(x)
        x = Dropout(0.3)(x)
        outputs = Dense(n_classes, activation='softmax')(x)
        
        model = Model(inputs, outputs)
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        return model
    
    def _create_cilnn_model(self, input_dim: int, n_classes: int):
        """Create Custom Intelligent Learning Neural Network (CILNN)"""
        inputs = Input(shape=(input_dim, 1))
        
        # Feature extraction layers with different scales
        conv1 = Conv1D(32, 3, activation='relu', padding='same')(inputs)
        conv2 = Conv1D(32, 5, activation='relu', padding='same')(inputs)
        conv3 = Conv1D(32, 7, activation='relu', padding='same')(inputs)
        
        # Concatenate multi-scale features
        concat = tf.keras.layers.Concatenate()([conv1, conv2, conv3])
        
        # Attention mechanism
        attention = MultiHeadAttention(num_heads=8, key_dim=32)(concat, concat)
        attention = LayerNormalization()(attention)
        
        # Skip connection
        x = tf.keras.layers.Add()([concat, attention])
        
        # Global pooling
        x = GlobalMaxPooling1D()(x)
        
        # Classification head
        x = Dense(256, activation='relu')(x)
        x = Dropout(0.4)(x)
        x = Dense(128, activation='relu')(x)
        x = Dropout(0.3)(x)
        outputs = Dense(n_classes, activation='softmax')(x)
        
        model = Model(inputs, outputs)
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        return model
    
    def _create_hybrid_cnn_rnn_model(self, input_dim: int, n_classes: int):
        """Create Hybrid CNN-RNN model"""
        inputs = Input(shape=(input_dim, 1))
        
        # CNN layers for local feature extraction
        x = Conv1D(64, 3, activation='relu', padding='same')(inputs)
        x = Conv1D(64, 3, activation='relu', padding='same')(x)
        
        # LSTM layers for temporal dependencies
        x = Bidirectional(LSTM(64, return_sequences=True))(x)
        x = Bidirectional(LSTM(32))(x)
        
        # Classification head
        x = Dense(128, activation='relu')(x)
        x = Dropout(0.3)(x)
        outputs = Dense(n_classes, activation='softmax')(x)
        
        model = Model(inputs, outputs)
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        return model
    
    def _create_multiscale_model(self, input_dim: int, n_classes: int):
        """Create multi-scale feature fusion model"""
        inputs = Input(shape=(input_dim, 1))
        
        # Different scales of convolution
        scales = []
        for kernel_size in [3, 5, 7, 11]:
            scale = Conv1D(32, kernel_size, activation='relu', padding='same')(inputs)
            scale = GlobalMaxPooling1D()(scale)
            scales.append(scale)
        
        # Concatenate all scales
        concat = tf.keras.layers.Concatenate()(scales)
        
        # Classification
        x = Dense(256, activation='relu')(concat)
        x = Dropout(0.4)(x)
        x = Dense(128, activation='relu')(x)
        x = Dropout(0.3)(x)
        outputs = Dense(n_classes, activation='softmax')(x)
        
        model = Model(inputs, outputs)
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        return model
    
    def _generate_comprehensive_comparison(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate comprehensive comparison of all methods"""
        comparison = {
            'best_models': {},
            'performance_summary': {},
            'recommendations': []
        }
        
        # Extract performance metrics
        valid_results = {k: v for k, v in results.items() if 'error' not in v}
        
        if not valid_results:
            self.logger.warning("No valid results found for comparison")
            return comparison
        
        # Find best models by different metrics
        metrics = ['test_accuracy', 'cv_accuracy_mean', 'f1_macro', 'precision_macro', 'recall_macro']
        
        for metric in metrics:
            if metric in list(valid_results.values())[0]:
                best_model = max(valid_results.keys(), 
                               key=lambda k: valid_results[k].get(metric, 0))
                comparison['best_models'][metric] = {
                    'model': best_model,
                    'score': valid_results[best_model][metric]
                }
        
        # Performance summary
        comparison['performance_summary'] = {
            'total_models_tested': len(valid_results),
            'successful_models': len(valid_results),
            'failed_models': len(results) - len(valid_results)
        }
        
        # Generate recommendations
        if comparison['best_models']:
            best_overall = comparison['best_models'].get('test_accuracy', {}).get('model', 'Unknown')
            comparison['recommendations'].append(f"Best overall model: {best_overall}")
            
            # Top 3 models by accuracy
            accuracy_scores = [(k, v.get('test_accuracy', 0)) for k, v in valid_results.items()]
            accuracy_scores.sort(key=lambda x: x[1], reverse=True)
            
            comparison['top_3_models'] = accuracy_scores[:3]
            comparison['recommendations'].append(f"Top 3 models by accuracy: {[m[0] for m in accuracy_scores[:3]]}")
        
        return comparison
    
    def _save_classification_results_to_csv(self, results: Dict[str, Any], comparison: Dict[str, Any]):
        """Save classification results to CSV files"""
        try:
            output_dir = os.path.join(self.config.results_dir, 'classification')
            os.makedirs(output_dir, exist_ok=True)
            
            # Create summary DataFrame
            summary_data = []
            for model_name, result in results.items():
                if 'error' not in result:
                    summary_data.append({
                        'model_name': model_name,
                        'test_accuracy': result.get('test_accuracy', 0),
                        'cv_accuracy_mean': result.get('cv_accuracy_mean', 0),
                        'cv_accuracy_std': result.get('cv_accuracy_std', 0),
                        'f1_macro': result.get('f1_macro', 0),
                        'precision_macro': result.get('precision_macro', 0),
                        'recall_macro': result.get('recall_macro', 0)
                    })
            
            if summary_data:
                summary_df = pd.DataFrame(summary_data)
                summary_df = summary_df.sort_values('test_accuracy', ascending=False)
                
                # Save summary
                summary_path = os.path.join(output_dir, 'classification_summary.csv')
                summary_df.to_csv(summary_path, index=False)
                
                # Save detailed results
                detailed_path = os.path.join(output_dir, 'detailed_results.json')
                import json
                
                # Prepare serializable results
                serializable_results = {}
                for model_name, result in results.items():
                    serializable_result = {}
                    for key, value in result.items():
                        if key != 'model_object':  # Skip non-serializable objects
                            if isinstance(value, np.ndarray):
                                serializable_result[key] = value.tolist()
                            else:
                                serializable_result[key] = value
                    serializable_results[model_name] = serializable_result
                
                with open(detailed_path, 'w') as f:
                    json.dump({
                        'results': serializable_results,
                        'comparison': comparison
                    }, f, indent=4)
                
                self.logger.info(f"Classification results saved to {summary_path}")
                self.logger.info(f"Detailed results saved to {detailed_path}")
            
        except Exception as e:
            self.logger.error(f"Failed to save classification results: {e}")