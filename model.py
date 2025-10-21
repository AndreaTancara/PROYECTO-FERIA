import tensorflow as tf
from tensorflow import keras
import numpy as np
import cv2
import os

class EmotionDetector:
    def __init__(self):
        self.model = None
        self.emotions = ['feliz', 'triste', 'enojado', 'asustado']
        self.img_size = 64
        
    def build_model(self):
        """Construye el modelo de IA"""
        self.model = keras.Sequential([
            keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(self.img_size, self.img_size, 3)),
            keras.layers.MaxPooling2D(2,2),
            keras.layers.Conv2D(64, (3,3), activation='relu'),
            keras.layers.MaxPooling2D(2,2),
            keras.layers.Conv2D(128, (3,3), activation='relu'),
            keras.layers.MaxPooling2D(2,2),
            keras.layers.Flatten(),
            keras.layers.Dense(512, activation='relu'),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(4, activation='softmax')
        ])
        
        self.model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return self.model
    
    def preprocess_image(self, image_path):
        """Preprocesa la imagen para la IA"""
        try:
            # Leer y redimensionar imagen
            img = cv2.imread(image_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (self.img_size, self.img_size))
            img = img / 255.0  # Normalizar
            return np.expand_dims(img, axis=0)
        except Exception as e:
            print(f"Error procesando imagen: {e}")
            return None
    
    def predict_emotion(self, image_path):
        """Predice la emoción en el dibujo"""
        if self.model is None:
            return "Modelo no entrenado"
        
        processed_img = self.preprocess_image(image_path)
        if processed_img is None:
            return "Error procesando imagen"
        
        prediction = self.model.predict(processed_img)
        emotion_index = np.argmax(prediction[0])
        confidence = prediction[0][emotion_index]
        
        return {
            'emotion': self.emotions[emotion_index],
            'confidence': float(confidence),
            'all_predictions': {
                self.emotions[i]: float(prediction[0][i]) for i in range(len(self.emotions))
            }
        }

# Instancia global del detector
detector = EmotionDetector()