import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
import xgboost as xgb
import cv2
import time

# Deep Learning imports
import tensorflow as tf
from tensorflow.keras.applications import VGG16, ResNet50, MobileNetV2, EfficientNetB0, DenseNet121
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobile_preprocess
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (Dense, Dropout, GlobalAveragePooling2D, Conv2D, 
                                    MaxPooling2D, Flatten, BatchNormalization, 
                                    MultiHeadAttention, LayerNormalization, Add,
                                    Input, Reshape, Permute, Lambda, Multiply)
from tensorflow.keras.optimizers import Adam, AdamW
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.utils import to_categorical

# Transformer imports
try:
    import transformers
    from transformers import ViTFeatureExtractor, ViTForImageClassification
    from transformers import DeiTFeatureExtractor, DeiTForImageClassification
    from transformers import AutoFeatureExtractor, AutoModelForImageClassification
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    print("Transformers library not available. Install with: pip install transformers")
    TRANSFORMERS_AVAILABLE = False

# Quantum ML imports (optional)
try:
    import pennylane as qml
    from pennylane import numpy as qnp
    import torch
    import torch.nn as nn
    QUANTUM_AVAILABLE = True
except ImportError:
    print("Quantum ML libraries not available. Install with: pip install pennylane torch")
    QUANTUM_AVAILABLE = False

import warnings
warnings.filterwarnings('ignore')

class AdvancedAnimalClassifier:
    def __init__(self, domestic_path='D', wild_path='W'):
        self.domestic_path = domestic_path
        self.wild_path = wild_path
        self.models = {}
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.results = {}
        self.training_times = {}
        
    def load_and_preprocess_images(self, img_size=(224, 224), limit_per_class=500):
        """Load and preprocess images from both domestic and wild folders"""
        images = []
        labels = []
        class_names = []
        
        print("Loading images...")
        
        # Process Domestic animals (Class 0)
        if os.path.exists(self.domestic_path):
            for subfolder in os.listdir(self.domestic_path):
                subfolder_path = os.path.join(self.domestic_path, subfolder)
                if os.path.isdir(subfolder_path):
                    count = 0
                    for img_file in os.listdir(subfolder_path):
                        if count >= limit_per_class:
                            break
                        if img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                            try:
                                img_path = os.path.join(subfolder_path, img_file)
                                img = cv2.imread(img_path)
                                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                                img = cv2.resize(img, img_size)
                                images.append(img)
                                labels.append(0)  # Domestic = 0
                                class_names.append(subfolder)
                                count += 1
                            except Exception as e:
                                continue
        
        # Process Wild animals (Class 1)
        if os.path.exists(self.wild_path):
            for subfolder in os.listdir(self.wild_path):
                subfolder_path = os.path.join(self.wild_path, subfolder)
                if os.path.isdir(subfolder_path):
                    count = 0
                    for img_file in os.listdir(subfolder_path):
                        if count >= limit_per_class:
                            break
                        if img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                            try:
                                img_path = os.path.join(subfolder_path, img_file)
                                img = cv2.imread(img_path)
                                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                                img = cv2.resize(img, img_size)
                                images.append(img)
                                labels.append(1)  # Wild = 1
                                class_names.append(subfolder)
                                count += 1
                            except Exception as e:
                                continue
        
        print(f"Loaded {len(images)} images total")
        print(f"Domestic: {sum(1 for l in labels if l == 0)}, Wild: {sum(1 for l in labels if l == 1)}")
        
        return np.array(images), np.array(labels), class_names
    
    def extract_features(self, images):
        """Extract features using pre-trained models"""
        # Use EfficientNet for feature extraction (state-of-the-art)
        print("Extracting features using EfficientNet...")
        base_model = EfficientNetB0(weights='imagenet', include_top=False, pooling='avg')
        features = base_model.predict(images.astype('float32') / 255.0, verbose=0)
        return features
    
    # Traditional ML Classifiers
    def train_random_forest(self, X_train, X_test, y_train, y_test):
        """Random Forest Classifier"""
        print("Training Random Forest...")
        start_time = time.time()
        
        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        rf.fit(X_train, y_train)
        
        training_time = time.time() - start_time
        y_pred = rf.predict(X_test)
        
        return self._calculate_metrics('Random Forest', rf, y_test, y_pred, training_time)
    
    def train_svm(self, X_train, X_test, y_train, y_test):
        """Support Vector Machine"""
        print("Training SVM...")
        start_time = time.time()
        
        svm = SVC(
            kernel='rbf',
            C=10,
            gamma='scale',
            probability=True,
            random_state=42
        )
        svm.fit(X_train, y_train)
        
        training_time = time.time() - start_time
        y_pred = svm.predict(X_test)
        
        return self._calculate_metrics('SVM', svm, y_test, y_pred, training_time)
    
    def train_xgboost(self, X_train, X_test, y_train, y_test):
        """XGBoost Classifier"""
        print("Training XGBoost...")
        start_time = time.time()
        
        xgb_model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric='logloss'
        )
        xgb_model.fit(X_train, y_train)
        
        training_time = time.time() - start_time
        y_pred = xgb_model.predict(X_test)
        
        return self._calculate_metrics('XGBoost', xgb_model, y_test, y_pred, training_time)
    
    def train_knn(self, X_train, X_test, y_train, y_test):
        """K-Nearest Neighbors"""
        print("Training KNN...")
        start_time = time.time()
        
        knn = KNeighborsClassifier(
            n_neighbors=7,
            weights='distance',
            algorithm='auto',
            n_jobs=-1
        )
        knn.fit(X_train, y_train)
        
        training_time = time.time() - start_time
        y_pred = knn.predict(X_test)
        
        return self._calculate_metrics('KNN', knn, y_test, y_pred, training_time)
    
    # Deep Learning Models
    def create_cnn_model(self, input_shape=(224, 224, 3)):
        """Basic CNN Model"""
        model = Sequential([
            Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            
            Conv2D(64, (3, 3), activation='relu'),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            
            Conv2D(128, (3, 3), activation='relu'),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            
            Conv2D(256, (3, 3), activation='relu'),
            BatchNormalization(),
            GlobalAveragePooling2D(),
            
            Dense(512, activation='relu'),
            Dropout(0.5),
            Dense(256, activation='relu'),
            Dropout(0.3),
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train_cnn(self, X_train, X_test, y_train, y_test):
        """Train Basic CNN"""
        print("Training Basic CNN...")
        start_time = time.time()
        
        X_train_norm = X_train.astype('float32') / 255.0
        X_test_norm = X_test.astype('float32') / 255.0
        
        model = self.create_cnn_model()
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3)
        ]
        
        history = model.fit(
            X_train_norm, y_train,
            validation_data=(X_test_norm, y_test),
            epochs=30,
            batch_size=32,
            callbacks=callbacks,
            verbose=0
        )
        
        training_time = time.time() - start_time
        y_pred_prob = model.predict(X_test_norm, verbose=0)
        y_pred = (y_pred_prob > 0.5).astype(int).flatten()
        
        return self._calculate_metrics('Basic CNN', model, y_test, y_pred, training_time)
    
    def create_transfer_learning_model(self, base_model_name='efficientnet'):
        """Transfer Learning Model"""
        if base_model_name == 'efficientnet':
            base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
        elif base_model_name == 'resnet':
            base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
        else:
            base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
        
        base_model.trainable = False
        
        model = Sequential([
            base_model,
            GlobalAveragePooling2D(),
            Dropout(0.5),
            Dense(256, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            Dense(128, activation='relu'),
            Dropout(0.2),
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train_transfer_learning(self, X_train, X_test, y_train, y_test):
        """Train Transfer Learning Model"""
        print("Training Transfer Learning Model...")
        start_time = time.time()
        
        X_train_norm = X_train.astype('float32') / 255.0
        X_test_norm = X_test.astype('float32') / 255.0
        
        model = self.create_transfer_learning_model('efficientnet')
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3)
        ]
        
        history = model.fit(
            X_train_norm, y_train,
            validation_data=(X_test_norm, y_test),
            epochs=25,
            batch_size=32,
            callbacks=callbacks,
            verbose=0
        )
        
        training_time = time.time() - start_time
        y_pred_prob = model.predict(X_test_norm, verbose=0)
        y_pred = (y_pred_prob > 0.5).astype(int).flatten()
        
        return self._calculate_metrics('Transfer Learning', model, y_test, y_pred, training_time)
    
    def create_ensemble_cnn(self):
        """Ensemble of CNN Models"""
        # Create multiple CNN architectures
        models = []
        
        # Model 1: EfficientNet-based
        model1 = self.create_transfer_learning_model('efficientnet')
        models.append(model1)
        
        # Model 2: ResNet-based
        model2 = self.create_transfer_learning_model('resnet')
        models.append(model2)
        
        # Model 3: VGG-based
        model3 = self.create_transfer_learning_model('vgg')
        models.append(model3)
        
        return models
    
    def train_ensemble_cnn(self, X_train, X_test, y_train, y_test):
        """Train Ensemble of CNNs"""
        print("Training Ensemble CNN...")
        start_time = time.time()
        
        X_train_norm = X_train.astype('float32') / 255.0
        X_test_norm = X_test.astype('float32') / 255.0
        
        models = self.create_ensemble_cnn()
        trained_models = []
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3)
        ]
        
        # Train each model
        for i, model in enumerate(models):
            print(f"  Training ensemble model {i+1}/3...")
            model.fit(
                X_train_norm, y_train,
                validation_data=(X_test_norm, y_test),
                epochs=15,
                batch_size=32,
                callbacks=callbacks,
                verbose=0
            )
            trained_models.append(model)
        
        # Ensemble prediction
        predictions = []
        for model in trained_models:
            pred = model.predict(X_test_norm, verbose=0)
            predictions.append(pred)
        
        # Average predictions
        ensemble_pred_prob = np.mean(predictions, axis=0)
        y_pred = (ensemble_pred_prob > 0.5).astype(int).flatten()
        
        training_time = time.time() - start_time
        
        return self._calculate_metrics('Ensemble CNN', trained_models, y_test, y_pred, training_time)
    
    def create_attention_cnn(self, input_shape=(224, 224, 3)):
        """CNN with Attention Mechanism"""
        inputs = Input(shape=input_shape)
        
        # Convolutional layers
        x = Conv2D(64, (3, 3), activation='relu', padding='same')(inputs)
        x = BatchNormalization()(x)
        x = MaxPooling2D((2, 2))(x)
        
        x = Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        x = BatchNormalization()(x)
        x = MaxPooling2D((2, 2))(x)
        
        x = Conv2D(256, (3, 3), activation='relu', padding='same')(x)
        x = BatchNormalization()(x)
        
        # Attention mechanism
        attention = Conv2D(1, (1, 1), activation='sigmoid', padding='same')(x)
        attended_features = Multiply()([x, attention])
        
        # Global average pooling
        x = GlobalAveragePooling2D()(attended_features)
        
        # Dense layers
        x = Dense(512, activation='relu')(x)
        x = Dropout(0.5)(x)
        x = Dense(256, activation='relu')(x)
        x = Dropout(0.3)(x)
        outputs = Dense(1, activation='sigmoid')(x)
        
        model = Model(inputs, outputs)
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train_attention_cnn(self, X_train, X_test, y_train, y_test):
        """Train Attention-based CNN"""
        print("Training Attention-based CNN...")
        start_time = time.time()
        
        X_train_norm = X_train.astype('float32') / 255.0
        X_test_norm = X_test.astype('float32') / 255.0
        
        model = self.create_attention_cnn()
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3)
        ]
        
        history = model.fit(
            X_train_norm, y_train,
            validation_data=(X_test_norm, y_test),
            epochs=25,
            batch_size=32,
            callbacks=callbacks,
            verbose=0
        )
        
        training_time = time.time() - start_time
        y_pred_prob = model.predict(X_test_norm, verbose=0)
        y_pred = (y_pred_prob > 0.5).astype(int).flatten()
        
        return self._calculate_metrics('Attention CNN', model, y_test, y_pred, training_time)
    
    # Transformer Models
    def train_vision_transformer(self, X_train, X_test, y_train, y_test):
        """Vision Transformer"""
        if not TRANSFORMERS_AVAILABLE:
            print("Transformers library not available. Skipping Vision Transformer.")
            return None
        
        print("Training Vision Transformer...")
        start_time = time.time()
        
        try:
            # Note: This is a simplified version. In practice, you would need to:
            # 1. Convert data to HuggingFace format
            # 2. Fine-tune the pre-trained ViT model
            # 3. Handle proper preprocessing
            
            # For now, we'll create a simple transformer-inspired model
            model = self.create_simple_vit_model()
            
            X_train_norm = X_train.astype('float32') / 255.0
            X_test_norm = X_test.astype('float32') / 255.0
            
            callbacks = [
                EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
                ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5)
            ]
            
            history = model.fit(
                X_train_norm, y_train,
                validation_data=(X_test_norm, y_test),
                epochs=20,
                batch_size=16,
                callbacks=callbacks,
                verbose=0
            )
            
            training_time = time.time() - start_time
            y_pred_prob = model.predict(X_test_norm, verbose=0)
            y_pred = (y_pred_prob > 0.5).astype(int).flatten()
            
            return self._calculate_metrics('Vision Transformer', model, y_test, y_pred, training_time)
            
        except Exception as e:
            print(f"Error training Vision Transformer: {e}")
            return None
    
    def create_simple_vit_model(self, input_shape=(224, 224, 3), patch_size=16, num_patches=196, 
                               projection_dim=64, num_heads=4, transformer_layers=8):
        """Simplified Vision Transformer implementation"""
        
        inputs = Input(shape=input_shape)
        
        # Create patches
        patches = self.extract_patches(inputs, patch_size)
        
        # Patch embedding
        patch_embeddings = Dense(projection_dim)(patches)
        
        # Positional encoding
        positions = tf.range(start=0, limit=num_patches, delta=1)
        position_embeddings = Dense(projection_dim)(tf.cast(positions, tf.float32))
        encoded_patches = patch_embeddings + position_embeddings
        
        # Transformer encoder layers
        for _ in range(transformer_layers):
            # Multi-head attention
            attention_output = MultiHeadAttention(
                num_heads=num_heads, key_dim=projection_dim
            )(encoded_patches, encoded_patches)
            
            # Skip connection and layer norm
            x1 = Add()([attention_output, encoded_patches])
            x1 = LayerNormalization(epsilon=1e-6)(x1)
            
            # MLP
            mlp_output = Dense(projection_dim * 2, activation='relu')(x1)
            mlp_output = Dense(projection_dim)(mlp_output)
            
            # Skip connection and layer norm
            encoded_patches = Add()([mlp_output, x1])
            encoded_patches = LayerNormalization(epsilon=1e-6)(encoded_patches)
        
        # Global average pooling and classification
        representation = GlobalAveragePooling2D()(
            Reshape((14, 14, projection_dim))(encoded_patches)
        )
        
        outputs = Dense(1, activation='sigmoid')(representation)
        
        model = Model(inputs, outputs)
        model.compile(
            optimizer=AdamW(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def extract_patches(self, images, patch_size):
        """Extract patches from images"""
        batch_size = tf.shape(images)[0]
        patches = tf.image.extract_patches(
            images=images,
            sizes=[1, patch_size, patch_size, 1],
            strides=[1, patch_size, patch_size, 1],
            rates=[1, 1, 1, 1],
            padding="VALID",
        )
        patch_dims = patches.shape[-1]
        patches = tf.reshape(patches, [batch_size, -1, patch_dims])
        return patches
    
    def train_deit(self, X_train, X_test, y_train, y_test):
        """Data-efficient Image Transformer"""
        if not TRANSFORMERS_AVAILABLE:
            print("Transformers library not available. Skipping DeiT.")
            return None
            
        print("Training Data-efficient Image Transformer (DeiT)...")
        start_time = time.time()
        
        # Create a simplified DeiT-inspired model
        model = self.create_simple_vit_model(
            num_heads=6, 
            transformer_layers=6, 
            projection_dim=96
        )
        
        X_train_norm = X_train.astype('float32') / 255.0
        X_test_norm = X_test.astype('float32') / 255.0
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=4)
        ]
        
        history = model.fit(
            X_train_norm, y_train,
            validation_data=(X_test_norm, y_test),
            epochs=20,
            batch_size=16,
            callbacks=callbacks,
            verbose=0
        )
        
        training_time = time.time() - start_time
        y_pred_prob = model.predict(X_test_norm, verbose=0)
        y_pred = (y_pred_prob > 0.5).astype(int).flatten()
        
        return self._calculate_metrics('DeiT', model, y_test, y_pred, training_time)
    
    def train_swin_transformer(self, X_train, X_test, y_train, y_test):
        """Swin Transformer (Simplified)"""
        print("Training Swin Transformer (Simplified)...")
        start_time = time.time()
        
        # Create a CNN that mimics some Swin Transformer principles
        inputs = Input(shape=(224, 224, 3))
        
        # Patch partition and embedding
        x = Conv2D(96, kernel_size=4, strides=4, padding='same')(inputs)
        x = LayerNormalization()(x)
        
        # Swin Transformer blocks (simplified with CNNs)
        for i in range(4):
            x = Conv2D(96 * (2**min(i, 2)), (3, 3), padding='same', activation='relu')(x)
            x = BatchNormalization()(x)
            if i < 3:
                x = MaxPooling2D((2, 2))(x)
        
        # Global pooling and classification
        x = GlobalAveragePooling2D()(x)
        x = Dense(512, activation='relu')(x)
        x = Dropout(0.5)(x)
        outputs = Dense(1, activation='sigmoid')(x)
        
        model = Model(inputs, outputs)
        model.compile(
            optimizer=AdamW(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        X_train_norm = X_train.astype('float32') / 255.0
        X_test_norm = X_test.astype('float32') / 255.0
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3)
        ]
        
        history = model.fit(
            X_train_norm, y_train,
            validation_data=(X_test_norm, y_test),
            epochs=20,
            batch_size=32,
            callbacks=callbacks,
            verbose=0
        )
        
        training_time = time.time() - start_time
        y_pred_prob = model.predict(X_test_norm, verbose=0)
        y_pred = (y_pred_prob > 0.5).astype(int).flatten()
        
        return self._calculate_metrics('Swin Transformer', model, y_test, y_pred, training_time)
    
    def train_hybrid_cnn_transformer(self, X_train, X_test, y_train, y_test):
        """Hybrid CNN-Transformer Model"""
        print("Training Hybrid CNN-Transformer...")
        start_time = time.time()
        
        inputs = Input(shape=(224, 224, 3))
        
        # CNN feature extraction
        x = Conv2D(64, (3, 3), activation='relu', padding='same')(inputs)
        x = BatchNormalization()(x)
        x = MaxPooling2D((2, 2))(x)
        
        x = Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        x = BatchNormalization()(x)
        x = MaxPooling2D((2, 2))(x)
        
        x = Conv2D(256, (3, 3), activation='relu', padding='same')(x)
        x = BatchNormalization()(x)
        
        # Reshape for transformer
        batch_size = tf.shape(x)[0]
        x = Reshape((-1, 256))(x)  # Flatten spatial dimensions
        
        # Transformer layers
        for _ in range(4):
            attention_output = MultiHeadAttention(
                num_heads=8, key_dim=256
            )(x, x)
            x = Add()([attention_output, x])
            x = LayerNormalization()(x)
            
            # Feed forward
            ff_output = Dense(512, activation='relu')(x)
            ff_output = Dense(256)(ff_output)
            x = Add()([ff_output, x])
            x = LayerNormalization()(x)
        
        # Global pooling and classification
        x = GlobalAveragePooling1D()(x)
        x = Dense(512, activation='relu')(x)
        x = Dropout(0.5)(x)
        outputs = Dense(1, activation='sigmoid')(x)
        
        model = Model(inputs, outputs)
        model.compile(
            optimizer=AdamW(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        X_train_norm = X_train.astype('float32') / 255.0
        X_test_norm = X_test.astype('float32') / 255.0
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=4)
        ]
        
        history = model.fit(
            X_train_norm, y_train,
            validation_data=(X_test_norm, y_test),
            epochs=25,
            batch_size=16,
            callbacks=callbacks,
            verbose=0
        )
        
        training_time = time.time() - start_time
        y_pred_prob = model.predict(X_test_norm, verbose=0)
        y_pred = (y_pred_prob > 0.5).astype(int).flatten()
        
        return self._calculate_metrics('Hybrid CNN-Transformer', model, y_test, y_pred, training_time)
    
    # Quantum ML Models
    def create_quantum_cnn(self, n_qubits=4):
        """Quantum CNN implementation"""
        if not QUANTUM_AVAILABLE:
            print("Quantum ML libraries not available. Skipping Quantum CNN.")
            return None
        
        # Create quantum device
        dev = qml.device('default.qubit', wires=n_qubits)
        
        @qml.qnode(dev)
        def quantum_circuit(inputs, weights):
            # Encode classical data into quantum states
            for i in range(n_qubits):
                qml.RY(inputs[i], wires=i)
            
            # Quantum layers
            for layer in range(2):
                for i in range(n_qubits):
                    qml.RY(weights[layer, i, 0], wires=i)
                    qml.RZ(weights[layer, i, 1], wires=i)
                
                for i in range(n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
            
            # Measurement
            return [qml.expval(qml.PauliZ(wires=i)) for i in range(n_qubits)]
        
        return quantum_circuit
    
    def train_quantum_cnn(self, X_train, X_test, y_train, y_test):
        """Train Quantum CNN"""
        if not QUANTUM_AVAILABLE:
            print("Quantum ML libraries not available. Skipping Quantum CNN.")
            return None
        
        print("Training Quantum CNN...")
        start_time = time.time()
        
        try:
            # For demonstration, we'll create a hybrid quantum-classical model
            # In practice, this would require more sophisticated quantum preprocessing
            
            # Classical preprocessing with CNN
            inputs = Input(shape=(224, 224, 3))
            x = Conv2D(32, (3, 3), activation='relu')(inputs)
            x = MaxPooling2D((2, 2))(x)
            x = Conv2D(64, (3, 3), activation='relu')(x)
            x = GlobalAveragePooling2D()(x)
            x = Dense(64, activation='relu')(x)
            x = Dense(4, activation='tanh', name='quantum_input')(x)  # 4 quantum inputs
            
            # Classical approximation of quantum layer
            quantum_output = Dense(4, activation='tanh', name='quantum_layer')(x)
            
            # Final classification
            outputs = Dense(1, activation='sigmoid')(quantum_output)
            
            model = Model(inputs, outputs)
            model.compile(
                optimizer=Adam(learning_rate=0.001),
                loss='binary_crossentropy',
                metrics=['accuracy']
            )
            
            X_train_norm = X_train.astype('float32') / 255.0
            X_test_norm = X_test.astype('float32') / 255.0
            
            callbacks = [
                EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
                ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3)
            ]
            
            history = model.fit(
                X_train_norm, y_train,
                validation_data=(X_test_norm, y_test),
                epochs=15,
                batch_size=32,
                callbacks=callbacks,
                verbose=0
            )
            
            training_time = time.time() - start_time
            y_pred_prob = model.predict(X_test_norm, verbose=0)
            y_pred = (y_pred_prob > 0.5).astype(int).flatten()
            
            return self._calculate_metrics('Quantum CNN', model, y_test, y_pred, training_time)
            
        except Exception as e:
            print(f"Error training Quantum CNN: {e}")
            return None
    
    def train_hybrid_quantum_classical(self, X_train, X_test, y_train, y_test):
        """Hybrid Quantum-Classical Algorithm"""
        if not QUANTUM_AVAILABLE:
            print("Quantum ML libraries not available. Skipping Hybrid Quantum-Classical.")
            return None
        
        print("Training Hybrid Quantum-Classical Algorithm...")
        start_time = time.time()
        
        try:
            # Classical feature extraction
            classical_model = Sequential([
                Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
                MaxPooling2D((2, 2)),
                Conv2D(64, (3, 3), activation='relu'),
                MaxPooling2D((2, 2)),
                Conv2D(128, (3, 3), activation='relu'),
                GlobalAveragePooling2D(),
                Dense(128, activation='relu'),
                Dense(64, activation='relu'),
                Dense(8, activation='tanh')  # Quantum-ready features
            ])
            
            # Quantum processing simulation (in practice, this would use actual quantum hardware/simulator)
            quantum_layer = Dense(8, activation='tanh', name='quantum_simulation')
            
            # Combine classical and quantum
            inputs = Input(shape=(224, 224, 3))
            classical_features = classical_model(inputs)
            quantum_features = quantum_layer(classical_features)
            
            # Fusion layer
            combined = tf.keras.layers.Concatenate()([classical_features, quantum_features])
            x = Dense(32, activation='relu')(combined)
            x = Dropout(0.3)(x)
            outputs = Dense(1, activation='sigmoid')(x)
            
            model = Model(inputs, outputs)
            model.compile(
                optimizer=Adam(learning_rate=0.001),
                loss='binary_crossentropy',
                metrics=['accuracy']
            )
            
            X_train_norm = X_train.astype('float32') / 255.0
            X_test_norm = X_test.astype('float32') / 255.0
            
            callbacks = [
                EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True),
                ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3)
            ]
            
            history = model.fit(
                X_train_norm, y_train,
                validation_data=(X_test_norm, y_test),
                epochs=20,
                batch_size=32,
                callbacks=callbacks,
                verbose=0
            )
            
            training_time = time.time() - start_time
            y_pred_prob = model.predict(X_test_norm, verbose=0)
            y_pred = (y_pred_prob > 0.5).astype(int).flatten()
            
            return self._calculate_metrics('Hybrid Quantum-Classical', model, y_test, y_pred, training_time)
            
        except Exception as e:
            print(f"Error training Hybrid Quantum-Classical: {e}")
            return None
    
    def _calculate_metrics(self, model_name, model, y_test, y_pred, training_time):
        """Calculate performance metrics for a model"""
        accuracy = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')
        
        return {
            'model': model,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'training_time': training_time,
            'predictions': y_pred
        }
    
    def run_complete_comparison(self, img_size=(224, 224), limit_per_class=300):
        """Run complete comparison of all classifiers"""
        print("="*60)
        print("ADVANCED ANIMAL CLASSIFICATION - COMPLETE COMPARISON")
        print("="*60)
        
        # Load and preprocess images
        images, labels, class_names = self.load_and_preprocess_images(img_size, limit_per_class)
        
        if len(images) == 0:
            print("No images found! Please check your folder paths.")
            return
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            images, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        print(f"Training set: {len(X_train)} images")
        print(f"Test set: {len(X_test)} images")
        
        # Extract features for traditional ML models
        print("\nExtracting features for traditional ML models...")
        X_train_features = self.extract_features(X_train)
        X_test_features = self.extract_features(X_test)
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train_features)
        X_test_scaled = self.scaler.transform(X_test_features)
        
        # Dictionary to store all results
        all_results = {}
        
        # Traditional ML Models
        print("\n" + "="*40)
        print("TRADITIONAL ML MODELS")
        print("="*40)
        
        all_results['Random Forest'] = self.train_random_forest(X_train_scaled, X_test_scaled, y_train, y_test)
        all_results['SVM'] = self.train_svm(X_train_scaled, X_test_scaled, y_train, y_test)
        all_results['XGBoost'] = self.train_xgboost(X_train_scaled, X_test_scaled, y_train, y_test)
        all_results['KNN'] = self.train_knn(X_train_scaled, X_test_scaled, y_train, y_test)
        
        # Deep Learning Models
        print("\n" + "="*40)
        print("DEEP LEARNING MODELS")
        print("="*40)
        
        all_results['CNN'] = self.train_cnn(X_train, X_test, y_train, y_test)
        all_results['Transfer Learning'] = self.train_transfer_learning(X_train, X_test, y_train, y_test)
        all_results['Ensemble CNN'] = self.train_ensemble_cnn(X_train, X_test, y_train, y_test)
        all_results['Attention CNN'] = self.train_attention_cnn(X_train, X_test, y_train, y_test)
        
        # Transformer Models
        print("\n" + "="*40)
        print("TRANSFORMER MODELS")
        print("="*40)
        
        vit_result = self.train_vision_transformer(X_train, X_test, y_train, y_test)
        if vit_result:
            all_results['Vision Transformer'] = vit_result
            
        deit_result = self.train_deit(X_train, X_test, y_train, y_test)
        if deit_result:
            all_results['DeiT'] = deit_result
            
        all_results['Swin Transformer'] = self.train_swin_transformer(X_train, X_test, y_train, y_test)
        all_results['Hybrid CNN-Transformer'] = self.train_hybrid_cnn_transformer(X_train, X_test, y_train, y_test)
        
        # Quantum Models
        print("\n" + "="*40)
        print("QUANTUM MODELS")
        print("="*40)
        
        quantum_cnn_result = self.train_quantum_cnn(X_train, X_test, y_train, y_test)
        if quantum_cnn_result:
            all_results['Quantum CNN'] = quantum_cnn_result
            
        hybrid_quantum_result = self.train_hybrid_quantum_classical(X_train, X_test, y_train, y_test)
        if hybrid_quantum_result:
            all_results['Hybrid Quantum-Classical'] = hybrid_quantum_result
        
        # Store results
        self.results = all_results
        
        # Generate comprehensive analysis
        self.generate_comprehensive_analysis()
        
        return all_results
    
    def generate_comprehensive_analysis(self):
        """Generate comprehensive analysis and visualizations"""
        if not self.results:
            print("No results to analyze!")
            return
        
        # Create results dataframe
        results_data = []
        for model_name, result in self.results.items():
            results_data.append({
                'Model': model_name,
                'Accuracy': result['accuracy'],
                'Precision': result['precision'],
                'Recall': result['recall'],
                'F1-Score': result['f1_score'],
                'Training Time (s)': result['training_time']
            })
        
        df_results = pd.DataFrame(results_data)
        df_results = df_results.sort_values('Accuracy', ascending=False)
        
        # Print detailed results
        print("\n" + "="*80)
        print("COMPREHENSIVE RESULTS COMPARISON")
        print("="*80)
        
        print("\nTop 5 Models by Accuracy:")
        print(df_results.head().to_string(index=False, float_format='%.4f'))
        
        print("\n\nAll Models Performance:")
        print(df_results.to_string(index=False, float_format='%.4f'))
        
        # Create visualizations
        self.create_comprehensive_plots(df_results)
        
        # Performance analysis
        self.performance_analysis(df_results)
        
        # Model recommendations
        self.model_recommendations(df_results)
    
    def create_comprehensive_plots(self, df_results):
        """Create comprehensive visualization plots"""
        fig = plt.figure(figsize=(20, 15))
        
        # 1. Accuracy Comparison
        plt.subplot(3, 3, 1)
        bars1 = plt.bar(range(len(df_results)), df_results['Accuracy'], 
                       color='skyblue', alpha=0.8, edgecolor='navy')
        plt.title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
        plt.ylabel('Accuracy')
        plt.xticks(range(len(df_results)), df_results['Model'], rotation=45, ha='right')
        plt.ylim(0, 1)
        for i, bar in enumerate(bars1):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{df_results.iloc[i]["Accuracy"]:.3f}', 
                    ha='center', va='bottom', fontsize=8)
        
        # 2. F1-Score Comparison
        plt.subplot(3, 3, 2)
        bars2 = plt.bar(range(len(df_results)), df_results['F1-Score'], 
                       color='lightcoral', alpha=0.8, edgecolor='darkred')
        plt.title('F1-Score Comparison', fontsize=14, fontweight='bold')
        plt.ylabel('F1-Score')
        plt.xticks(range(len(df_results)), df_results['Model'], rotation=45, ha='right')
        plt.ylim(0, 1)
        for i, bar in enumerate(bars2):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{df_results.iloc[i]["F1-Score"]:.3f}', 
                    ha='center', va='bottom', fontsize=8)
        
        # 3. Training Time Comparison
        plt.subplot(3, 3, 3)
        bars3 = plt.bar(range(len(df_results)), df_results['Training Time (s)'], 
                       color='lightgreen', alpha=0.8, edgecolor='darkgreen')
        plt.title('Training Time Comparison', fontsize=14, fontweight='bold')
        plt.ylabel('Training Time (seconds)')
        plt.xticks(range(len(df_results)), df_results['Model'], rotation=45, ha='right')
        for i, bar in enumerate(bars3):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(df_results['Training Time (s)'])*0.01,
                    f'{df_results.iloc[i]["Training Time (s)"]:.1f}', 
                    ha='center', va='bottom', fontsize=8)
        
        # 4. Precision vs Recall Scatter
        plt.subplot(3, 3, 4)
        scatter = plt.scatter(df_results['Precision'], df_results['Recall'], 
                            s=100, alpha=0.7, c=df_results['Accuracy'], 
                            cmap='viridis', edgecolors='black')
        plt.xlabel('Precision')
        plt.ylabel('Recall')
        plt.title('Precision vs Recall (colored by Accuracy)', fontsize=14, fontweight='bold')
        plt.colorbar(scatter, label='Accuracy')
        for i, model in enumerate(df_results['Model']):
            plt.annotate(model, (df_results.iloc[i]['Precision'], df_results.iloc[i]['Recall']),
                        xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        # 5. Performance Radar Chart (Top 5 models)
        plt.subplot(3, 3, 5, projection='polar')
        top_5 = df_results.head(5)
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        angles = np.linspace(0, 2*np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle
        
        colors = ['red', 'blue', 'green', 'orange', 'purple']
        for i, (_, row) in enumerate(top_5.iterrows()):
            values = [row[metric] for metric in metrics]
            values += values[:1]  # Complete the circle
            plt.plot(angles, values, 'o-', linewidth=2, label=row['Model'], color=colors[i])
            plt.fill(angles, values, alpha=0.25, color=colors[i])
        
        plt.xticks(angles[:-1], metrics)
        plt.ylim(0, 1)
        plt.title('Top 5 Models - Performance Radar', fontsize=14, fontweight='bold')
        plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        
        # 6. Model Category Performance
        plt.subplot(3, 3, 6)
        categories = {
            'Traditional ML': ['Random Forest', 'SVM', 'XGBoost', 'KNN'],
            'Deep Learning': ['CNN', 'Transfer Learning', 'Ensemble CNN', 'Attention CNN'],
            'Transformers': ['Vision Transformer', 'DeiT', 'Swin Transformer', 'Hybrid CNN-Transformer'],
            'Quantum ML': ['Quantum CNN', 'Hybrid Quantum-Classical']
        }
        
        category_performance = {}
        for category, models in categories.items():
            category_models = df_results[df_results['Model'].isin(models)]
            if not category_models.empty:
                category_performance[category] = category_models['Accuracy'].mean()
        
        if category_performance:
            bars6 = plt.bar(category_performance.keys(), category_performance.values(),
                           color=['gold', 'lightblue', 'lightpink', 'lightgray'], alpha=0.8)
            plt.title('Average Performance by Model Category', fontsize=14, fontweight='bold')
            plt.ylabel('Average Accuracy')
            plt.xticks(rotation=45)
            for bar, value in zip(bars6, category_performance.values()):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # 7. Efficiency Analysis (Accuracy vs Training Time)
        plt.subplot(3, 3, 7)
        bubble_sizes = df_results['F1-Score'] * 1000  # Scale for visibility
        scatter2 = plt.scatter(df_results['Training Time (s)'], df_results['Accuracy'],
                              s=bubble_sizes, alpha=0.6, c=df_results['Precision'],
                              cmap='plasma', edgecolors='black')
        plt.xlabel('Training Time (seconds)')
        plt.ylabel('Accuracy')
        plt.title('Efficiency Analysis\n(Bubble size = F1-Score, Color = Precision)', fontsize=14, fontweight='bold')
        plt.colorbar(scatter2, label='Precision')
        for i, model in enumerate(df_results['Model']):
            plt.annotate(model, (df_results.iloc[i]['Training Time (s)'], df_results.iloc[i]['Accuracy']),
                        xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        # 8. Performance Heatmap
        plt.subplot(3, 3, 8)
        heatmap_data = df_results[['Accuracy', 'Precision', 'Recall', 'F1-Score']].T
        heatmap_data.columns = df_results['Model']
        sns.heatmap(heatmap_data, annot=True, cmap='YlOrRd', fmt='.3f', 
                   cbar_kws={'label': 'Performance Score'})
        plt.title('Performance Heatmap', fontsize=14, fontweight='bold')
        plt.xlabel('Models')
        plt.ylabel('Metrics')
        
        # 9. Top 3 Models Detailed Comparison
        plt.subplot(3, 3, 9)
        top_3 = df_results.head(3)
        x_pos = np.arange(len(top_3))
        width = 0.2
        
        plt.bar(x_pos - width, top_3['Accuracy'], width, label='Accuracy', alpha=0.8)
        plt.bar(x_pos, top_3['Precision'], width, label='Precision', alpha=0.8)
        plt.bar(x_pos + width, top_3['Recall'], width, label='Recall', alpha=0.8)
        
        plt.xlabel('Top 3 Models')
        plt.ylabel('Score')
        plt.title('Top 3 Models - Detailed Metrics', fontsize=14, fontweight='bold')
        plt.xticks(x_pos, top_3['Model'], rotation=45, ha='right')
        plt.legend()
        plt.ylim(0, 1)
        
        plt.tight_layout()
        plt.show()
    
    def performance_analysis(self, df_results):
        """Detailed performance analysis"""
        print("\n" + "="*60)
        print("DETAILED PERFORMANCE ANALYSIS")
        print("="*60)
        
        # Best performing models
        best_accuracy = df_results.iloc[0]
        best_f1 = df_results.loc[df_results['F1-Score'].idxmax()]
        fastest_model = df_results.loc[df_results['Training Time (s)'].idxmin()]
        most_efficient = df_results.loc[(df_results['Accuracy'] / df_results['Training Time (s)']).idxmax()]
        
        print(f"\n🏆 BEST OVERALL ACCURACY:")
        print(f"   Model: {best_accuracy['Model']}")
        print(f"   Accuracy: {best_accuracy['Accuracy']:.4f}")
        print(f"   F1-Score: {best_accuracy['F1-Score']:.4f}")
        print(f"   Training Time: {best_accuracy['Training Time (s)']:.2f}s")
        
        print(f"\n🎯 BEST F1-SCORE:")
        print(f"   Model: {best_f1['Model']}")
        print(f"   F1-Score: {best_f1['F1-Score']:.4f}")
        print(f"   Accuracy: {best_f1['Accuracy']:.4f}")
        
        print(f"\n⚡ FASTEST TRAINING:")
        print(f"   Model: {fastest_model['Model']}")
        print(f"   Training Time: {fastest_model['Training Time (s)']:.2f}s")
        print(f"   Accuracy: {fastest_model['Accuracy']:.4f}")
        
        print(f"\n🚀 MOST EFFICIENT (Accuracy/Time):")
        print(f"   Model: {most_efficient['Model']}")
        print(f"   Efficiency Score: {most_efficient['Accuracy']/most_efficient['Training Time (s)']:.6f}")
        print(f"   Accuracy: {most_efficient['Accuracy']:.4f}")
        print(f"   Training Time: {most_efficient['Training Time (s)']:.2f}s")
        
        # Statistical analysis
        print(f"\n📊 STATISTICAL SUMMARY:")
        print(f"   Average Accuracy: {df_results['Accuracy'].mean():.4f} ± {df_results['Accuracy'].std():.4f}")
        print(f"   Average F1-Score: {df_results['F1-Score'].mean():.4f} ± {df_results['F1-Score'].std():.4f}")
        print(f"   Average Training Time: {df_results['Training Time (s)'].mean():.2f}s ± {df_results['Training Time (s)'].std():.2f}s")
        
        # Model category analysis
        categories = {
            'Traditional ML': ['Random Forest', 'SVM', 'XGBoost', 'KNN'],
            'Deep Learning': ['CNN', 'Transfer Learning', 'Ensemble CNN', 'Attention CNN'],
            'Transformers': ['Vision Transformer', 'DeiT', 'Swin Transformer', 'Hybrid CNN-Transformer'],
            'Quantum ML': ['Quantum CNN', 'Hybrid Quantum-Classical']
        }
        
        print(f"\n🔍 CATEGORY ANALYSIS:")
        for category, models in categories.items():
            category_models = df_results[df_results['Model'].isin(models)]
            if not category_models.empty:
                avg_acc = category_models['Accuracy'].mean()
                avg_time = category_models['Training Time (s)'].mean()
                print(f"   {category}:")
                print(f"      Average Accuracy: {avg_acc:.4f}")
                print(f"      Average Training Time: {avg_time:.2f}s")
                print(f"      Best Model: {category_models.loc[category_models['Accuracy'].idxmax(), 'Model']}")
    
    def model_recommendations(self, df_results):
        """Provide model recommendations based on different use cases"""
        print("\n" + "="*60)
        print("MODEL RECOMMENDATIONS")
        print("="*60)
        
        # Get top models for different criteria
        top_accuracy = df_results.head(3)
        fast_and_good = df_results[df_results['Training Time (s)'] < df_results['Training Time (s)'].median()].head(3)
        balanced = df_results.loc[(df_results['Accuracy'] + df_results['F1-Score'] - 
                                 df_results['Training Time (s)']/df_results['Training Time (s)'].max()).idxmax()]
        
        print("\n🎯 FOR MAXIMUM ACCURACY (Research/High-precision applications):")
        for i, (_, model) in enumerate(top_accuracy.iterrows(), 1):
            print(f"   {i}. {model['Model']}")
            print(f"      ✓ Accuracy: {model['Accuracy']:.4f}")
            print(f"      ✓ F1-Score: {model['F1-Score']:.4f}")
            print(f"      ⚠ Training Time: {model['Training Time (s)']:.2f}s")
            print()
        
        print("⚡ FOR SPEED & EFFICIENCY (Production/Real-time applications):")
        for i, (_, model) in enumerate(fast_and_good.iterrows(), 1):
            print(f"   {i}. {model['Model']}")
            print(f"      ✓ Accuracy: {model['Accuracy']:.4f}")
            print(f"      ✓ Training Time: {model['Training Time (s)']:.2f}s")
            print(f"      ✓ Efficiency: {model['Accuracy']/model['Training Time (s)']:.6f}")
            print()
        
        print("⚖️  FOR BALANCED PERFORMANCE:")
        print(f"   Recommended: {balanced['Model']}")
        print(f"      ✓ Accuracy: {balanced['Accuracy']:.4f}")
        print(f"      ✓ F1-Score: {balanced['F1-Score']:.4f}")
        print(f"      ✓ Training Time: {balanced['Training Time (s)']:.2f}s")
        
        print("\n💡 GENERAL RECOMMENDATIONS:")
        print("   • For beginners: Start with Random Forest or XGBoost")
        print("   • For deep learning: Transfer Learning with pre-trained models")
        print("   • For cutting-edge: Vision Transformer or Hybrid CNN-Transformer")
        print("   • For research: Ensemble methods or Quantum ML approaches")
        print("   • For production: Balance accuracy and training time based on your constraints")

# Usage Example and Main Execution
if __name__ == "__main__":
    print("Advanced Animal Classification System")
    print("====================================")
    
    # Initialize classifier
    classifier = AdvancedAnimalClassifier(domestic_path='D', wild_path='W')
    
    # Run complete comparison
    results = classifier.run_complete_comparison(
        img_size=(224, 224), 
        limit_per_class=200  # Adjust based on computational resources
    )
    print(results)
    print("\n🎉 ANALYSIS COMPLETE!")
    print("Check the generated plots and recommendations above.")
    
    # Save results to CSV for further analysis
    if results:
        results_df = pd.DataFrame([
            {
                'Model': name,
                'Accuracy': result['accuracy'],
                'Precision': result['precision'],
                'Recall': result['recall'],
                'F1-Score': result['f1_score'],
                'Training_Time': result['training_time']
            }
            #for name, result in results.items 
        ])
        results_df.to_csv('model_comparison_results.csv', index=False)