from flask import Flask, render_template, request, jsonify, session
import os
import cv2
import numpy as np
import base64
from PIL import Image
import io
import tensorflow as tf
from tensorflow import keras
import json
from datetime import datetime

app = Flask(__name__)
app.secret_key = 'clave_secreta_feria_cientifica'
app.config['UPLOAD_FOLDER'] = 'static/uploads'

# Crear directorio de uploads
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

class AnalizadorDibujos:
    def __init__(self):
        self.modelo = None
        self.cargar_modelo()
        
    def cargar_modelo(self):
        """Carga o crea el modelo de análisis"""
        try:
            self.modelo = tf.keras.models.load_model('modelo_analizador.h5')
            print("✅ Modelo cargado exitosamente")
        except:
            print("⚠️  Modelo no encontrado, creando modelo base...")
            self.crear_modelo_base()
    
    def crear_modelo_base(self):
        """Crea un modelo base simple"""
        self.modelo = keras.Sequential([
            keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(128, 128, 3)),
            keras.layers.MaxPooling2D(2,2),
            keras.layers.Conv2D(64, (3,3), activation='relu'),
            keras.layers.MaxPooling2D(2,2),
            keras.layers.Conv2D(128, (3,3), activation='relu'),
            keras.layers.MaxPooling2D(2,2),
            keras.layers.Flatten(),
            keras.layers.Dense(512, activation='relu'),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(5, activation='sigmoid')  # 5 características a analizar
        ])
        
        self.modelo.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
    def preprocesar_imagen(self, imagen_path):
        """Preprocesa la imagen para el análisis"""
        try:
            img = cv2.imread(imagen_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (128, 128))
            img = img / 255.0
            return np.expand_dims(img, axis=0)
        except Exception as e:
            print(f"Error procesando imagen: {e}")
            return None
    
    def analizar_dibujo(self, imagen_path):
        """Analiza el dibujo y devuelve resultados"""
        if self.modelo is None:
            return self.generar_resultado_simulado()
        
        img_procesada = self.preprocesar_imagen(imagen_path)
        if img_procesada is None:
            return self.generar_resultado_simulado()
        
        # Para el prototipo, usamos análisis simulado
        return self.analizar_caracteristicas_manual(imagen_path)
    
    def analizar_caracteristicas_manual(self, imagen_path):
        """Analiza características visuales del dibujo"""
        try:
            img = cv2.imread(imagen_path)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Análisis de colores
            colores_oscuros = np.mean(img_rgb) < 100
            variacion_colores = np.std(img_rgb)
            
            # Análisis de contornos
            img_gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            bordes = cv2.Canny(img_gris, 50, 150)
            densidad_bordes = np.sum(bordes > 0) / bordes.size
            
            # Análisis de tamaño y posición
            altura, ancho = img_gris.shape
            centro_x, centro_y = ancho // 2, altura // 2
            
            # Generar puntuaciones basadas en características
            puntuaciones = {
                'colores_oscuros': float(colores_oscuros) * 0.7,
                'baja_variacion_color': float(variacion_colores < 50) * 0.6,
                'alta_densidad_bordes': float(densidad_bordes > 0.1) * 0.5,
                'trazos_fuertes': float(densidad_bordes > 0.05) * 0.4,
                'desproporcion': float(abs(ancho - altura) / max(ancho, altura) > 0.3) * 0.3
            }
            
            puntuacion_total = sum(puntuaciones.values()) / len(puntuaciones)
            
            return {
                'puntuacion_total': min(puntuacion_total, 1.0),
                'caracteristicas': puntuaciones,
                'recomendaciones': self.generar_recomendaciones(puntuaciones),
                'nivel_alerta': self.determinar_nivel_alerta(puntuacion_total)
            }
            
        except Exception as e:
            print(f"Error en análisis manual: {e}")
            return self.generar_resultado_simulado()
    
    def determinar_nivel_alerta(self, puntuacion):
        """Determina el nivel de alerta basado en la puntuación"""
        if puntuacion < 0.3:
            return "bajo"
        elif puntuacion < 0.6:
            return "medio"
        else:
            return "alto"
    
    def generar_recomendaciones(self, caracteristicas):
        """Genera recomendaciones basadas en las características detectadas"""
        recomendaciones = []
        
        if caracteristicas['colores_oscuros'] > 0.5:
            recomendaciones.append("El dibujo utiliza colores predominantemente oscuros")
        
        if caracteristicas['baja_variacion_color'] > 0.5:
            recomendaciones.append("Poca variedad de colores en el dibujo")
        
        if caracteristicas['alta_densidad_bordes'] > 0.4:
            recomendaciones.append("Líneas muy marcadas y repetitivas")
        
        if caracteristicas['trazos_fuertes'] > 0.3:
            recomendaciones.append("Trazos muy fuertes y presionados")
        
        if caracteristicas['desproporcion'] > 0.2:
            recomendaciones.append("Figuras desproporcionadas o desorganizadas")
        
        if not recomendaciones:
            recomendaciones.append("El dibujo no muestra características preocupantes significativas")
        
        return recomendaciones
    
    def generar_resultado_simulado(self):
        """Genera un resultado simulado para demostración"""
        return {
            'puntuacion_total': 0.35,
            'caracteristicas': {
                'colores_oscuros': 0.3,
                'baja_variacion_color': 0.2,
                'alta_densidad_bordes': 0.4,
                'trazos_fuertes': 0.3,
                'desproporcion': 0.5
            },
            'recomendaciones': [
                "El dibujo muestra algunas características que merecen atención",
                "Recomendamos observar el comportamiento general del niño"
            ],
            'nivel_alerta': 'medio'
        }

# Inicializar analizador
analizador = AnalizadorDibujos()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analizar')
def analizar():
    return render_template('analizar.html')

@app.route('/info')
def info():
    return render_template('info.html')

@app.route('/procesar_dibujo', methods=['POST'])
def procesar_dibujo():
    """Procesa el dibujo subido o dibujado"""
    try:
        data = request.get_json()
        
        if 'imagen' not in data:
            return jsonify({'error': 'No se recibió imagen'})
        
        # Decodificar imagen base64
        imagen_data = data['imagen'].split(',')[1]
        img_bytes = base64.b64decode(imagen_data)
        img = Image.open(io.BytesIO(img_bytes))
        
        # Guardar imagen temporal
        filename = f"dibujo_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        img.save(filepath)
        
        # Analizar dibujo
        resultado = analizador.analizar_dibujo(filepath)
        
        # Guardar en sesión para mostrar en resultados
        session['ultimo_resultado'] = resultado
        session['imagen_analizada'] = filename
        
        return jsonify({
            'success': True,
            'resultado': resultado
        })
        
    except Exception as e:
        print(f"Error procesando dibujo: {e}")
        return jsonify({'error': str(e)})

@app.route('/resultados')
def resultados():
    """Muestra los resultados del análisis"""
    resultado = session.get('ultimo_resultado', {})
    imagen = session.get('imagen_analizada', '')
    
    return render_template('resultados.html', 
                         resultado=resultado, 
                         imagen=imagen)

@app.route('/api/analizar', methods=['POST'])
def api_analizar():
    """API para análisis de dibujos"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No se subió archivo'})
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'Nombre de archivo vacío'})
        
        # Guardar archivo
        filename = f"upload_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Analizar
        resultado = analizador.analizar_dibujo(filepath)
        
        return jsonify({
            'success': True,
            'resultado': resultado
        })
        
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)