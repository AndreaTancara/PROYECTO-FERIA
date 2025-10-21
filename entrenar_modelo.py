import numpy as np
import os
import cv2
from model import detector
import matplotlib.pyplot as plt

def crear_dataset_simple():
    """Crea un dataset simple de ejemplo para entrenamiento"""
    print("Creando dataset de ejemplo...")
    
    # Crear directorios si no existen
    os.makedirs('dataset/feliz', exist_ok=True)
    os.makedirs('dataset/triste', exist_ok=True)
    os.makedirs('dataset/enojado', exist_ok=True)
    os.makedirs('dataset/asustado', exist_ok=True)
    
    print("Dataset creado. Ahora necesitas agregar imágenes de dibujos:")
    print("- feliz: caras sonrientes, sol, arcoíris")
    print("- triste: lágrimas, caras tristes, nubes grises")
    print("- enojado: ceño fruncido, colores rojos, rayos")
    print("- asustado: ojos grandes, bocas abiertas, colores oscuros")

def cargar_y_preparar_datos():
    """Carga y prepara los datos para entrenamiento"""
    X = []
    y = []
    
    emociones = ['feliz', 'triste', 'enojado', 'asustado']
    
    for emotion_idx, emotion in enumerate(emociones):
        emotion_path = f'dataset/{emotion}'
        if not os.path.exists(emotion_path):
            continue
            
        for img_file in os.listdir(emotion_path):
            if img_file.endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(emotion_path, img_file)
                try:
                    img = cv2.imread(img_path)
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, (detector.img_size, detector.img_size))
                    img = img / 255.0
                    
                    X.append(img)
                    y.append(emotion_idx)
                except Exception as e:
                    print(f"Error cargando {img_path}: {e}")
    
    return np.array(X), np.array(y)

def entrenar_modelo():
    """Entrena el modelo con los datos disponibles"""
    print("Cargando datos...")
    X, y = cargar_y_preparar_datos()
    
    if len(X) == 0:
        print("No hay datos para entrenar. Creando modelo base...")
        detector.build_model()
        # Guardar modelo base
        detector.model.save('modelo_emociones.h5')
        print("Modelo base creado y guardado.")
        return
    
    print(f"Datos cargados: {len(X)} imágenes")
    
    # Construir y entrenar modelo
    model = detector.build_model()
    
    # Dividir datos (simple)
    split_idx = int(0.8 * len(X))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print("Entrenando modelo...")
    history = model.fit(
        X_train, y_train,
        epochs=20,
        validation_data=(X_test, y_test),
        batch_size=32,
        verbose=1
    )
    
    # Guardar modelo
    model.save('modelo_emociones.h5')
    print("Modelo entrenado y guardado!")
    
    # Mostrar resultados
    plt.plot(history.history['accuracy'], label='Precisión entrenamiento')
    plt.plot(history.history['val_accuracy'], label='Precisión validación')
    plt.legend()
    plt.savefig('entrenamiento_resultados.png')
    plt.show()

if __name__ == "__main__":
    crear_dataset_simple()
    entrenar_modelo()