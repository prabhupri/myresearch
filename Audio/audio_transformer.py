import numpy as np
try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("Warning: TensorFlow not available. Transformer models will be disabled.")
    from tensorflow.keras import layers, models, optimizers, callbacks
except ImportError:
    pass  # Already handled above
from typing import Dict, Tuple, Any, Optional
import math
from config import config, logger

class AudioTransformer:
    """State-of-the-art Audio Transformer for Animal Sound Classification"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logger
        
    def create_audio_transformer(self, input_shape: Tuple[int, ...], num_classes: int) -> tf.keras.Model:
        """Create advanced Audio Transformer architecture"""
        
        # Model hyperparameters
        d_model = 256  # Model dimension
        num_heads = 8  # Number of attention heads
        num_layers = 6  # Number of transformer layers
        dff = 1024  # Feed-forward dimension
        dropout_rate = 0.1
        
        inputs = layers.Input(shape=input_shape, name='audio_input')
        
        # === AUDIO-SPECIFIC PREPROCESSING ===
        # Convert to spectrogram-like representation
        x = layers.Dense(d_model, activation='relu', name='input_projection')(inputs)
        x = layers.LayerNormalization(epsilon=1e-6, name='input_norm')(x)
        
        # Positional encoding for audio sequences
        x = self._add_positional_encoding(x, d_model)
        
        # === TRANSFORMER ENCODER STACK ===
        for i in range(num_layers):
            x = self._transformer_encoder_layer(
                x, d_model, num_heads, dff, dropout_rate, name=f'encoder_layer_{i}'
            )
        
        # === AUDIO-SPECIFIC POOLING ===
        # Multi-scale temporal pooling
        pooled_outputs = []
        
        # Global average pooling
        global_avg = layers.GlobalAveragePooling1D(name='global_avg_pool')(x)
        pooled_outputs.append(global_avg)
        
        # Global max pooling
        global_max = layers.GlobalMaxPooling1D(name='global_max_pool')(x)
        pooled_outputs.append(global_max)
        
        # Attention-based pooling
        attention_weights = layers.Dense(1, activation='sigmoid', name='attention_weights')(x)
        attention_pooled = tf.reduce_sum(x * attention_weights, axis=1, name='attention_pool')
        pooled_outputs.append(attention_pooled)
        
        # Combine all pooling strategies
        combined = layers.Concatenate(name='combined_pooling')(pooled_outputs)
        
        # === CLASSIFICATION HEAD ===
        x = layers.Dense(512, activation='gelu', name='classifier_dense1')(combined)
        x = layers.BatchNormalization(name='classifier_bn1')(x)
        x = layers.Dropout(dropout_rate * 2, name='classifier_dropout1')(x)
        
        x = layers.Dense(256, activation='gelu', name='classifier_dense2')(x)
        x = layers.BatchNormalization(name='classifier_bn2')(x)
        x = layers.Dropout(dropout_rate, name='classifier_dropout2')(x)
        
        x = layers.Dense(128, activation='gelu', name='classifier_dense3')(x)
        x = layers.Dropout(dropout_rate * 0.5, name='classifier_dropout3')(x)
        
        # Output layer
        outputs = layers.Dense(num_classes, activation='softmax', name='predictions')(x)
        
        model = models.Model(inputs=inputs, outputs=outputs, name='AudioTransformer')
        
        return model
    
    def _add_positional_encoding(self, x: tf.Tensor, d_model: int) -> tf.Tensor:
        """Add positional encoding to input embeddings"""
        
        class PositionalEncoding(layers.Layer):
            def __init__(self, d_model, **kwargs):
                super().__init__(**kwargs)
                self.d_model = d_model
                
            def call(self, inputs):
                seq_len = tf.shape(inputs)[1]
                pos = tf.range(seq_len, dtype=tf.float32)[:, tf.newaxis] 
                
                # Create positional encoding
                div_term = tf.exp(tf.range(0, self.d_model, 2, dtype=tf.float32) * 
                                -(math.log(10000.0) / self.d_model))
                
                pe = tf.zeros((seq_len, self.d_model))
                
                # Apply sin to even indices
                pe_sin = tf.sin(pos * div_term)
                pe_cos = tf.cos(pos * div_term)
                
                # Interleave sin and cos
                pe_list = []
                for i in range(self.d_model // 2):
                    pe_list.append(pe_sin[:, i:i+1])
                    pe_list.append(pe_cos[:, i:i+1])
                
                if self.d_model % 2 == 1:
                    pe_list.append(pe_sin[:, -1:])
                
                pe = tf.concat(pe_list, axis=1)
                pe = pe[tf.newaxis, :, :]
                
                return inputs + pe
        
        return PositionalEncoding(d_model, name='positional_encoding')(x)
    
    def _transformer_encoder_layer(self, x: tf.Tensor, d_model: int, num_heads: int, 
                                  dff: int, dropout_rate: float, name: str) -> tf.Tensor:
        """Single transformer encoder layer with audio optimizations"""
        
        # Multi-head self-attention
        attn_output = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=d_model // num_heads,
            dropout=dropout_rate,
            name=f'{name}_mha'
        )(x, x, x)
        
        # Add & Norm
        attn_output = layers.Dropout(dropout_rate, name=f'{name}_attn_dropout')(attn_output)
        out1 = layers.Add(name=f'{name}_add1')([x, attn_output])
        out1 = layers.LayerNormalization(epsilon=1e-6, name=f'{name}_norm1')(out1)
        
        # Feed Forward Network
        ffn_output = layers.Dense(dff, activation='gelu', name=f'{name}_ffn1')(out1)
        ffn_output = layers.Dropout(dropout_rate, name=f'{name}_ffn_dropout')(ffn_output)
        ffn_output = layers.Dense(d_model, name=f'{name}_ffn2')(ffn_output)
        
        # Add & Norm
        ffn_output = layers.Dropout(dropout_rate, name=f'{name}_ffn_final_dropout')(ffn_output)
        out2 = layers.Add(name=f'{name}_add2')([out1, ffn_output])
        out2 = layers.LayerNormalization(epsilon=1e-6, name=f'{name}_norm2')(out2)
        
        return out2
    
    def train_audio_transformer(self, X_train: np.ndarray, y_train: np.ndarray, 
                               X_val: Optional[np.ndarray] = None, 
                               y_val: Optional[np.ndarray] = None) -> Tuple[tf.keras.Model, Dict[str, Any]]:
        """Train the Audio Transformer with advanced techniques"""
        
        num_classes = len(np.unique(y_train))
        
        # Prepare input shape (assuming feature vectors need to be reshaped)
        sequence_length = min(128, X_train.shape[1] // 4)  # Longer sequences for better context
        n_features = X_train.shape[1] // sequence_length
        
        # Reshape data for transformer input
        X_train_seq = X_train[:, :sequence_length * n_features].reshape(-1, sequence_length, n_features)
        
        if X_val is not None:
            X_val_seq = X_val[:, :sequence_length * n_features].reshape(-1, sequence_length, n_features)
            validation_data = (X_val_seq, y_val)
        else:
            validation_data = None
        
        # Create model
        model = self.create_audio_transformer(
            input_shape=(sequence_length, n_features),
            num_classes=num_classes
        )
        
        # Advanced optimizer with learning rate scheduling
        initial_learning_rate = 0.001
        lr_schedule = optimizers.schedules.CosineDecay(
            initial_learning_rate=initial_learning_rate,
            decay_steps=1000,
            alpha=0.1
        )
        
        optimizer = optimizers.AdamW(
            learning_rate=lr_schedule,
            weight_decay=0.01,
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-7
        )
        
        # Compile model
        model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        # Advanced callbacks
        callbacks_list = [
            callbacks.EarlyStopping(
                monitor='val_accuracy' if validation_data else 'accuracy',
                patience=15,
                restore_best_weights=True,
                mode='max'
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss' if validation_data else 'loss',
                factor=0.5,
                patience=7,
                min_lr=1e-7,
                verbose=1
            ),
            callbacks.ModelCheckpoint(
                filepath='best_audio_transformer.h5',
                monitor='val_accuracy' if validation_data else 'accuracy',
                save_best_only=True,
                save_weights_only=True,
                mode='max'
            )
        ]
        
        # Train model
        history = model.fit(
            X_train_seq, y_train,
            validation_data=validation_data,
            epochs=100,  # More epochs with early stopping
            batch_size=16,  # Smaller batch size for better gradients
            callbacks=callbacks_list,
            verbose=1
        )
        
        # Load best weights
        try:
            model.load_weights('best_audio_transformer.h5')
            import os
            os.remove('best_audio_transformer.h5')  # Clean up
        except:
            pass
        
        # Training parameters
        best_params = {
            'model_type': 'audio_transformer',
            'sequence_length': sequence_length,
            'n_features': n_features,
            'd_model': 256,
            'num_heads': 8,
            'num_layers': 6,
            'epochs_trained': len(history.history['loss']),
            'optimizer': 'AdamW',
            'scheduler': 'CosineDecay'
        }
        
        return model, best_params
    
    def predict_with_transformer(self, model: tf.keras.Model, X_test: np.ndarray, 
                                sequence_length: int, n_features: int) -> np.ndarray:
        """Make predictions with the trained transformer"""
        
        # Reshape test data
        X_test_seq = X_test[:, :sequence_length * n_features].reshape(-1, sequence_length, n_features)
        
        # Get predictions
        predictions = model.predict(X_test_seq, verbose=0)
        
        return np.argmax(predictions, axis=1)