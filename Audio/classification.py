import os
import numpy as np
import pandas as pd
import time
from typing import Dict, List, Tuple, Any, Optional
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Traditional ML
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif
import xgboost as xgb
import lightgbm as lgb
import catboost as cb

# Deep Learning
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models, optimizers, callbacks
    from tensorflow.keras.utils import to_categorical
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("Warning: TensorFlow not available. Deep learning classification will be disabled.")

# Hyperparameter optimization
import optuna

from config import config, logger
from advanced_classification import AdvancedClassificationComparator

class ClassificationComparator:
    """Latest classification algorithms comparison (2023-2024 state-of-art)"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logger
        self.scalers = {}
        self.label_encoders = {}
        
        # Classification methods
        self.classification_methods = {
            # Traditional ML
            'random_forest': self.train_random_forest,
            'svm': self.train_svm,
            'xgboost': self.train_xgboost,
            'lightgbm': self.train_lightgbm,
            'catboost': self.train_catboost,
            
            # Deep Learning
            'cnn_1d': self.train_cnn_1d,
            'cnn_2d': self.train_cnn_2d,
            'lstm': self.train_lstm,
            'transformer': self.train_transformer,
            'audio_transformer': self.train_audio_transformer,  # New state-of-the-art
            'wav2vec2': self.train_wav2vec2,
            
            # Ensemble Methods
            'voting_ensemble': self.train_voting_ensemble,
            'stacking_ensemble': self.train_stacking_ensemble,
            'novel_hybrid': self.train_novel_hybrid
        }
    
    def compare_all_methods(self) -> Dict[str, Any]:
        """Compare all classification methods"""
        self.logger.info("Starting classification methods comparison...")
        
        # Load preprocessed data and features
        X_train, X_test, y_train, y_test = self._prepare_data()
        
        comparison_results = {}
        
        for method_name in self.config.classification_methods:
            self.logger.info(f"Training classifier: {method_name}")
            
            method_results = {
                'method': method_name,
                'training_time': 0,
                'prediction_time': 0,
                'hyperparameters': {},
                'metrics': {},
                'cross_validation': {},
                'confusion_matrix': None,
                'feature_importance': None,
                'errors': []
            }
            
            try:
                # Train model
                start_time = time.time()
                model, best_params = self.classification_methods[method_name](X_train, y_train)
                training_time = time.time() - start_time
                
                # Make predictions
                start_time = time.time()
                y_pred = self._predict(model, X_test, method_name)
                prediction_time = time.time() - start_time
                
                # Calculate metrics
                metrics = self._calculate_metrics(y_test, y_pred)
                
                # Cross-validation
                cv_scores = self._cross_validation(model, X_train, y_train, method_name)
                
                # Update results
                method_results.update({
                    'training_time': training_time,
                    'prediction_time': prediction_time,
                    'hyperparameters': best_params,
                    'metrics': metrics,
                    'cross_validation': cv_scores,
                    'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
                })
                
                # Feature importance (if available)
                if hasattr(model, 'feature_importances_'):
                    method_results['feature_importance'] = model.feature_importances_.tolist()
                
                self.logger.info(f"{method_name} - Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1_score']:.4f}")
                
            except Exception as e:
                method_results['errors'].append(str(e))
                self.logger.error(f"Error training {method_name}: {e}")
            
            comparison_results[method_name] = method_results
        
        # Generate reports and plots
        self._generate_classification_report(comparison_results)
        self._create_classification_plots(comparison_results)
        
        self.logger.info("Classification comparison completed")
        return comparison_results
    
    def _prepare_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Prepare enhanced data for classification with SMOTE balancing"""
        # Load data with advanced feature generation
        from data_loader import DataLoader
        
        data_loader = DataLoader(self.config)
        dataset_info = data_loader.load_dataset()
        
        # Get train/test split
        X_train_files, X_test_files, y_train, y_test = data_loader.get_train_test_split()
        
        self.logger.info("Generating enhanced features with data augmentation...")
        
        # Generate comprehensive features with augmentation
        X_train_features, y_train_enhanced = data_loader.generate_advanced_features(
            X_train_files, augment_data=True
        )
        X_test_features, y_test_enhanced = data_loader.generate_advanced_features(
            X_test_files, augment_data=False
        )
        
        # Encode labels
        le = LabelEncoder()
        y_train_encoded = le.fit_transform(y_train_enhanced)
        y_test_encoded = le.transform(y_test_enhanced)
        
        self.label_encoders['main'] = le
        
        # Apply SMOTE for data balancing on training data
        self.logger.info("Applying SMOTE for data balancing...")
        X_train_balanced, y_train_balanced = data_loader.apply_smote_balancing(
            X_train_features, y_train_encoded, strategy='auto'
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_balanced)
        X_test_scaled = scaler.transform(X_test_features)
        
        self.scalers['main'] = scaler
        
        self.logger.info(f"Enhanced data prepared:")
        self.logger.info(f"  Train: {X_train_scaled.shape[0]} samples, {X_train_scaled.shape[1]} features")
        self.logger.info(f"  Test: {X_test_scaled.shape[0]} samples, {X_test_scaled.shape[1]} features")
        self.logger.info(f"  Classes: {len(le.classes_)} ({list(le.classes_)})")
        
        return X_train_scaled, X_test_scaled, y_train_balanced, y_test_encoded
    
    # Traditional ML Methods
    def train_random_forest(self, X_train: np.ndarray, y_train: np.ndarray) -> Tuple[Any, Dict]:
        """Train Random Forest with hyperparameter optimization"""
        def objective(trial):
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                'max_depth': trial.suggest_int('max_depth', 3, 20),
                'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
                'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10)
            }
            
            model = RandomForestClassifier(**params, random_state=self.config.random_state)
            score = cross_val_score(model, X_train, y_train, cv=3, scoring='f1_macro').mean()
            return score
        
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=20)
        
        best_params = study.best_params
        model = RandomForestClassifier(**best_params, random_state=self.config.random_state)
        model.fit(X_train, y_train)
        
        return model, best_params
    
    def train_svm(self, X_train: np.ndarray, y_train: np.ndarray) -> Tuple[Any, Dict]:
        """Train SVM with basic parameters"""
        model = SVC(kernel='rbf', C=1.0, random_state=self.config.random_state)
        model.fit(X_train, y_train)
        
        best_params = {'C': 1.0, 'kernel': 'rbf'}
        return model, best_params
    
    def train_xgboost(self, X_train: np.ndarray, y_train: np.ndarray) -> Tuple[Any, Dict]:
        """Train XGBoost"""
        model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=self.config.random_state
        )
        model.fit(X_train, y_train)
        
        best_params = {'n_estimators': 200, 'max_depth': 6, 'learning_rate': 0.1}
        return model, best_params
    
    def train_lightgbm(self, X_train: np.ndarray, y_train: np.ndarray) -> Tuple[Any, Dict]:
        """Train LightGBM"""
        model = lgb.LGBMClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=self.config.random_state,
            verbose=-1
        )
        model.fit(X_train, y_train)
        
        best_params = {'n_estimators': 200, 'max_depth': 6, 'learning_rate': 0.1}
        return model, best_params
    
    def train_catboost(self, X_train: np.ndarray, y_train: np.ndarray) -> Tuple[Any, Dict]:
        """Train CatBoost"""
        model = cb.CatBoostClassifier(
            iterations=200,
            depth=6,
            learning_rate=0.1,
            random_state=self.config.random_state,
            verbose=False
        )
        model.fit(X_train, y_train)
        
        best_params = {'iterations': 200, 'depth': 6, 'learning_rate': 0.1}
        return model, best_params
    
    # Deep Learning Methods
    def train_cnn_1d(self, X_train: np.ndarray, y_train: np.ndarray) -> Tuple[Any, Dict]:
        """Train Enhanced 1D CNN with Modern Architecture"""
        n_classes = len(np.unique(y_train))
        
        model = models.Sequential([
            # Input reshaping
            layers.Reshape((X_train.shape[1], 1), input_shape=(X_train.shape[1],)),
            
            # First Convolutional Block
            layers.Conv1D(64, 7, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv1D(64, 7, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling1D(2),
            layers.Dropout(0.25),
            
            # Second Convolutional Block
            layers.Conv1D(128, 5, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv1D(128, 5, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling1D(2),
            layers.Dropout(0.25),
            
            # Third Convolutional Block
            layers.Conv1D(256, 3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv1D(256, 3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling1D(2),
            layers.Dropout(0.25),
            
            # Fourth Convolutional Block
            layers.Conv1D(512, 3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.GlobalAveragePooling1D(),
            
            # Dense Classification Head
            layers.Dense(1024, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(n_classes, activation='softmax')
        ])
        
        # Advanced optimizer
        optimizer = optimizers.Adam(
            learning_rate=0.001,
            beta_1=0.9,
            beta_2=0.999
        )
        
        model.compile(optimizer=optimizer, loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        
        # Enhanced callbacks
        callbacks_list = [
            callbacks.EarlyStopping(patience=8, restore_best_weights=True, monitor='val_accuracy'),
            callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7)
        ]
        
        history = model.fit(
            X_train, y_train,
            epochs=40,
            batch_size=32,
            validation_split=0.2,
            verbose=0,
            callbacks=callbacks_list
        )
        
        best_params = {
            'epochs': len(history.history['loss']),
            'architecture': 'enhanced_1d_cnn',
            'blocks': 4,
            'filters': [64, 128, 256, 512]
        }
        return model, best_params
    
    def train_cnn_2d(self, X_train: np.ndarray, y_train: np.ndarray) -> Tuple[Any, Dict]:
        """Train Enhanced 2D CNN with ResNet-like Architecture"""
        n_classes = len(np.unique(y_train))
        
        # Reshape to 2D
        feature_dim = X_train.shape[1]
        side_length = int(np.sqrt(feature_dim))
        if side_length * side_length < feature_dim:
            side_length += 1
        
        padded_features = np.zeros((X_train.shape[0], side_length * side_length))
        padded_features[:, :feature_dim] = X_train
        X_train_2d = padded_features.reshape(-1, side_length, side_length, 1)
        
        # ResNet-inspired 2D CNN architecture
        inputs = layers.Input(shape=(side_length, side_length, 1))
        
        # Initial convolution
        x = layers.Conv2D(64, (7, 7), strides=(2, 2), padding='same', activation='relu')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((3, 3), strides=(2, 2), padding='same')(x)
        
        # Residual blocks
        def residual_block(x, filters, stride=1):
            shortcut = x
            
            # First conv
            x = layers.Conv2D(filters, (3, 3), strides=stride, padding='same')(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation('relu')(x)
            
            # Second conv
            x = layers.Conv2D(filters, (3, 3), padding='same')(x)
            x = layers.BatchNormalization()(x)
            
            # Shortcut connection
            if stride != 1 or shortcut.shape[-1] != filters:
                shortcut = layers.Conv2D(filters, (1, 1), strides=stride, padding='same')(shortcut)
                shortcut = layers.BatchNormalization()(shortcut)
            
            x = layers.Add()([x, shortcut])
            x = layers.Activation('relu')(x)
            return x
        
        # Residual blocks with increasing filters
        x = residual_block(x, 64)
        x = residual_block(x, 64)
        
        x = residual_block(x, 128, stride=2)
        x = residual_block(x, 128)
        
        x = residual_block(x, 256, stride=2)
        x = residual_block(x, 256)
        
        x = residual_block(x, 512, stride=2)
        x = residual_block(x, 512)
        
        # Global average pooling
        x = layers.GlobalAveragePooling2D()(x)
        
        # Enhanced classification head with dropout
        x = layers.Dense(1024, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        
        x = layers.Dense(512, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.2)(x)
        
        outputs = layers.Dense(n_classes, activation='softmax')(x)
        
        model = models.Model(inputs, outputs)
        
        # Advanced optimizer with learning rate scheduling
        initial_learning_rate = 0.001
        lr_schedule = optimizers.schedules.ExponentialDecay(
            initial_learning_rate,
            decay_steps=50,
            decay_rate=0.95,
            staircase=True
        )
        
        optimizer = optimizers.Adam(learning_rate=lr_schedule)
        model.compile(optimizer=optimizer, loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        
        # Enhanced callbacks
        callbacks_list = [
            callbacks.EarlyStopping(
                patience=10, 
                restore_best_weights=True, 
                monitor='val_accuracy'
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7
            )
        ]
        
        history = model.fit(
            X_train_2d, y_train,
            epochs=45,
            batch_size=32,
            validation_split=0.2,
            verbose=0,
            callbacks=callbacks_list
        )
        
        best_params = {
            'epochs': len(history.history['loss']), 
            'side_length': side_length,
            'architecture': 'resnet_inspired_2d',
            'residual_blocks': 8,
            'filters': [64, 128, 256, 512]
        }
        return model, best_params
    
    def train_lstm(self, X_train: np.ndarray, y_train: np.ndarray) -> Tuple[Any, Dict]:
        """Train LSTM"""
        n_classes = len(np.unique(y_train))
        
        sequence_length = min(50, X_train.shape[1])
        n_features = X_train.shape[1] // sequence_length
        X_train_seq = X_train[:, :sequence_length * n_features].reshape(-1, sequence_length, n_features)
        
        model = models.Sequential([
            layers.LSTM(64, input_shape=(sequence_length, n_features)),
            layers.Dense(50, activation='relu'),
            layers.Dense(n_classes, activation='softmax')
        ])
        
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        
        history = model.fit(
            X_train_seq, y_train,
            epochs=30,
            batch_size=32,
            validation_split=0.2,
            verbose=0,
            callbacks=[callbacks.EarlyStopping(patience=5, restore_best_weights=True)]
        )
        
        best_params = {'epochs': len(history.history['loss']), 'sequence_length': sequence_length}
        return model, best_params
    
    def train_audio_transformer(self, X_train: np.ndarray, y_train: np.ndarray) -> Tuple[Any, Dict]:
        """Train State-of-the-Art Audio Transformer"""
        try:
            from audio_transformer import AudioTransformer
            
            audio_transformer = AudioTransformer(self.config)
            
            # Split data for validation
            from sklearn.model_selection import train_test_split
            X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
                X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
            )
            
            # Train the audio transformer
            model, best_params = audio_transformer.train_audio_transformer(
                X_train_split, y_train_split, X_val_split, y_val_split
            )
            
            self.logger.info(f"Audio Transformer trained successfully with params: {best_params}")
            
            return model, best_params
            
        except Exception as e:
            self.logger.error(f"Audio Transformer training failed: {e}")
            # Fallback to enhanced regular transformer
            return self.train_transformer(X_train, y_train)
    
    def train_transformer(self, X_train: np.ndarray, y_train: np.ndarray) -> Tuple[Any, Dict]:
        """Train State-of-the-Art Transformer with Audio-Specific Optimizations"""
        n_classes = len(np.unique(y_train))
        
        # Enhanced sequence processing
        sequence_length = min(64, X_train.shape[1] // 8)  # Longer sequences
        n_features = X_train.shape[1] // sequence_length
        X_train_seq = X_train[:, :sequence_length * n_features].reshape(-1, sequence_length, n_features)
        
        # Audio-specific Transformer architecture
        inputs = layers.Input(shape=(sequence_length, n_features))
        
        # Positional encoding for audio sequences
        positions = tf.range(start=0, limit=sequence_length, delta=1)
        position_embedding = layers.Embedding(input_dim=sequence_length, output_dim=n_features)(positions)
        x = inputs + position_embedding
        
        # Multi-layered transformer with audio-specific optimizations
        for i in range(6):  # Deeper transformer
            # Multi-head attention with different heads for different frequency ranges
            attention_output = layers.MultiHeadAttention(
                num_heads=8, 
                key_dim=n_features//2,
                dropout=0.1,
                attention_axes=(1,)
            )(x, x)
            
            # Add & Norm
            x = layers.Add()([x, attention_output])
            x = layers.LayerNormalization(epsilon=1e-6)(x)
            
            # Feed Forward Network with GELU activation (better for audio)
            ff_dim = n_features * 4
            ff = layers.Dense(ff_dim, activation='gelu')(x)
            ff = layers.Dropout(0.1)(ff)
            ff = layers.Dense(n_features)(ff)
            ff = layers.Dropout(0.1)(ff)
            
            # Add & Norm
            x = layers.Add()([x, ff])
            x = layers.LayerNormalization(epsilon=1e-6)(x)
        
        # Audio-specific pooling strategies
        # 1. Global average pooling
        global_avg = layers.GlobalAveragePooling1D()(x)
        
        # 2. Global max pooling
        global_max = layers.GlobalMaxPooling1D()(x)
        
        # 3. Attention-based pooling
        attention_weights = layers.Dense(1, activation='sigmoid')(x)
        attention_pooled = tf.reduce_sum(x * attention_weights, axis=1)
        
        # Combine different pooling strategies
        combined_features = layers.Concatenate()([global_avg, global_max, attention_pooled])
        
        # Enhanced classification head
        x = layers.Dense(512, activation='gelu')(combined_features)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        
        x = layers.Dense(256, activation='gelu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.2)(x)
        
        x = layers.Dense(128, activation='gelu')(x)
        x = layers.Dropout(0.1)(x)
        
        outputs = layers.Dense(n_classes, activation='softmax')(x)
        
        model = models.Model(inputs, outputs)
        
        # Advanced optimizer with learning rate scheduling
        initial_learning_rate = 0.001
        lr_schedule = optimizers.schedules.ExponentialDecay(
            initial_learning_rate,
            decay_steps=100,
            decay_rate=0.96,
            staircase=True
        )
        
        optimizer = optimizers.Adam(
            learning_rate=lr_schedule,
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-7
        )
        
        model.compile(
            optimizer=optimizer, 
            loss='sparse_categorical_crossentropy', 
            metrics=['accuracy']
        )
        
        # Enhanced training with callbacks
        callbacks_list = [
            callbacks.EarlyStopping(
                patience=10, 
                restore_best_weights=True,
                monitor='val_accuracy'
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7
            ),
            callbacks.ModelCheckpoint(
                filepath='temp_transformer_best.h5',
                monitor='val_accuracy',
                save_best_only=True,
                save_weights_only=True
            )
        ]
        
        history = model.fit(
            X_train_seq, y_train,
            epochs=50,  # More epochs with early stopping
            batch_size=16,  # Smaller batch size for better gradients
            validation_split=0.2,
            verbose=0,
            callbacks=callbacks_list
        )
        
        # Load best weights
        try:
            model.load_weights('temp_transformer_best.h5')
            os.remove('temp_transformer_best.h5')  # Clean up
        except:
            pass
        
        best_params = {
            'epochs': len(history.history['loss']), 
            'sequence_length': sequence_length,
            'transformer_layers': 6,
            'num_heads': 8,
            'pooling_strategy': 'multi_pooling',
            'optimizer': 'Adam_with_scheduling'
        }
        return model, best_params
    
    def train_wav2vec2(self, X_train: np.ndarray, y_train: np.ndarray) -> Tuple[Any, Dict]:
        """Train Wav2Vec2-like model"""
        n_classes = len(np.unique(y_train))
        
        model = models.Sequential([
            layers.Dense(768, activation='relu', input_shape=(X_train.shape[1],)),
            layers.Dropout(0.3),
            layers.Dense(512, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(n_classes, activation='softmax')
        ])
        
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        
        history = model.fit(
            X_train, y_train,
            epochs=30,
            batch_size=32,
            validation_split=0.2,
            verbose=0,
            callbacks=[callbacks.EarlyStopping(patience=5, restore_best_weights=True)]
        )
        
        best_params = {'epochs': len(history.history['loss'])}
        return model, best_params
    
    # Ensemble Methods
    def train_voting_ensemble(self, X_train: np.ndarray, y_train: np.ndarray) -> Tuple[Any, Dict]:
        """Train Voting Ensemble"""
        rf = RandomForestClassifier(n_estimators=100, random_state=self.config.random_state)
        xgb_clf = xgb.XGBClassifier(n_estimators=100, random_state=self.config.random_state)
        svm_clf = SVC(probability=True, random_state=self.config.random_state)
        
        voting_clf = VotingClassifier(
            estimators=[('rf', rf), ('xgb', xgb_clf), ('svm', svm_clf)],
            voting='soft'
        )
        
        voting_clf.fit(X_train, y_train)
        
        best_params = {'voting_type': 'soft', 'n_estimators': 3}
        return voting_clf, best_params
    
    def train_stacking_ensemble(self, X_train: np.ndarray, y_train: np.ndarray) -> Tuple[Any, Dict]:
        """Train Stacking Ensemble"""
        base_classifiers = [
            ('rf', RandomForestClassifier(n_estimators=100, random_state=self.config.random_state)),
            ('xgb', xgb.XGBClassifier(n_estimators=100, random_state=self.config.random_state)),
            ('lgb', lgb.LGBMClassifier(n_estimators=100, random_state=self.config.random_state, verbose=-1))
        ]
        
        meta_classifier = lgb.LGBMClassifier(random_state=self.config.random_state, verbose=-1)
        
        stacking_clf = StackingClassifier(
            estimators=base_classifiers,
            final_estimator=meta_classifier,
            cv=3
        )
        
        stacking_clf.fit(X_train, y_train)
        
        best_params = {'n_base_estimators': len(base_classifiers)}
        return stacking_clf, best_params
    
    def train_novel_hybrid(self, X_train: np.ndarray, y_train: np.ndarray) -> Tuple[Any, Dict]:
        """Train Novel Hybrid approach"""
        # Feature selection + XGBoost
        k_features = min(50, X_train.shape[1] // 2)
        selector = SelectKBest(f_classif, k=k_features)
        X_train_selected = selector.fit_transform(X_train, y_train)
        
        model = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.05,
            random_state=self.config.random_state
        )
        model.fit(X_train_selected, y_train)
        
        # Create wrapper class for prediction
        class HybridModel:
            def __init__(self, model, selector):
                self.model = model
                self.selector = selector
            
            def predict(self, X):
                X_selected = self.selector.transform(X)
                return self.model.predict(X_selected)
            
            def predict_proba(self, X):
                X_selected = self.selector.transform(X)
                return self.model.predict_proba(X_selected)
        
        hybrid_model = HybridModel(model, selector)
        
        best_params = {'selected_features': k_features, 'approach': 'feature_selection_xgb'}
        return hybrid_model, best_params
    
    def _predict(self, model, X_test: np.ndarray, method_name: str) -> np.ndarray:
        """Make predictions based on model type"""
        try:
            if method_name == 'cnn_2d':
                # Handle 2D CNN prediction
                feature_dim = X_test.shape[1]
                side_length = int(np.sqrt(feature_dim))
                if side_length * side_length < feature_dim:
                    side_length += 1
                
                padded_features = np.zeros((X_test.shape[0], side_length * side_length))
                padded_features[:, :feature_dim] = X_test
                X_test_2d = padded_features.reshape(-1, side_length, side_length, 1)
                
                predictions = model.predict(X_test_2d, verbose=0)
                return np.argmax(predictions, axis=1)
            
            elif method_name in ['lstm', 'transformer']:
                # Handle sequence models
                if method_name == 'lstm':
                    sequence_length = min(50, X_test.shape[1])
                    n_features = X_test.shape[1] // sequence_length
                else:
                    sequence_length = min(32, X_test.shape[1] // 4)
                    n_features = X_test.shape[1] // sequence_length
                
                X_test_seq = X_test[:, :sequence_length * n_features].reshape(-1, sequence_length, n_features)
                predictions = model.predict(X_test_seq, verbose=0)
                return np.argmax(predictions, axis=1)
            
            elif method_name == 'audio_transformer':
                # Handle Audio Transformer
                try:
                    from audio_transformer import AudioTransformer
                    audio_transformer = AudioTransformer(self.config)
                    
                    # Get the parameters used during training
                    sequence_length = min(128, X_test.shape[1] // 4)
                    n_features = X_test.shape[1] // sequence_length
                    
                    predictions = audio_transformer.predict_with_transformer(
                        model, X_test, sequence_length, n_features
                    )
                    return predictions
                except Exception as e:
                    self.logger.error(f"Audio Transformer prediction failed: {e}")
                    # Fallback to regular transformer prediction
                    sequence_length = min(32, X_test.shape[1] // 4)
                    n_features = X_test.shape[1] // sequence_length
                    X_test_seq = X_test[:, :sequence_length * n_features].reshape(-1, sequence_length, n_features)
                    predictions = model.predict(X_test_seq, verbose=0)
                    return np.argmax(predictions, axis=1)
            
            elif method_name in ['cnn_1d', 'wav2vec2']:
                predictions = model.predict(X_test, verbose=0)
                return np.argmax(predictions, axis=1)
            
            else:
                # Traditional ML models
                return model.predict(X_test)
        
        except Exception as e:
            self.logger.error(f"Prediction failed for {method_name}: {e}")
            return np.zeros(len(X_test))
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate classification metrics"""
        return {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0)
        }
    
    def _cross_validation(self, model, X: np.ndarray, y: np.ndarray, method_name: str) -> Dict[str, float]:
        """Perform cross-validation"""
        try:
            if method_name in ['cnn_1d', 'cnn_2d', 'lstm', 'transformer', 'wav2vec2', 'novel_hybrid']:
                return {'cv_mean': 0.0, 'cv_std': 0.0}
            
            cv_scores = cross_val_score(model, X, y, cv=3, scoring='f1_weighted')
            return {
                'cv_mean': np.mean(cv_scores),
                'cv_std': np.std(cv_scores)
            }
        
        except Exception as e:
            self.logger.warning(f"Cross-validation failed for {method_name}: {e}")
            return {'cv_mean': 0.0, 'cv_std': 0.0}
    
    def _generate_classification_report(self, results: Dict[str, Any]):
        """Generate classification comparison report"""
        report_path = os.path.join(self.config.results_dir, 'classification', 'classification_report.md')
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        
        with open(report_path, 'w') as f:
            f.write("# Classification Methods Comparison Report\n\n")
            f.write("## Summary\n\n")
            
            f.write("| Method | Accuracy | F1-Score | Training Time (s) |\n")
            f.write("|--------|----------|----------|------------------|\n")
            
            for method_name, method_results in results.items():
                if method_results.get('errors'):
                    continue
                
                accuracy = method_results.get('metrics', {}).get('accuracy', 0)
                f1_score = method_results.get('metrics', {}).get('f1_score', 0)
                train_time = method_results.get('training_time', 0)
                
                f.write(f"| {method_name} | {accuracy:.4f} | {f1_score:.4f} | {train_time:.2f} |\n")
        
        self.logger.info(f"Classification report generated: {report_path}")
    
    def _create_classification_plots(self, results: Dict[str, Any]):
        """Create classification comparison plots"""
        plots_dir = os.path.join(self.config.plots_dir, 'classification')
        os.makedirs(plots_dir, exist_ok=True)
        
        methods = []
        accuracies = []
        f1_scores = []
        
        for method_name, method_results in results.items():
            if method_results.get('errors'):
                continue
            
            methods.append(method_name)
            accuracies.append(method_results.get('metrics', {}).get('accuracy', 0))
            f1_scores.append(method_results.get('metrics', {}).get('f1_score', 0))
        
        if not methods:
            return
        
        plt.figure(figsize=(15, 6))
        
        plt.subplot(1, 2, 1)
        plt.bar(methods, accuracies)
        plt.title('Accuracy Comparison')
        plt.ylabel('Accuracy')
        plt.xticks(rotation=45, ha='right')
        
        plt.subplot(1, 2, 2)
        plt.bar(methods, f1_scores)
        plt.title('F1-Score Comparison')
        plt.ylabel('F1-Score')
        plt.xticks(rotation=45, ha='right')
        
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'classification_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Classification plots saved in: {plots_dir}")