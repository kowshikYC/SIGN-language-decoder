"""
Demo Web App for ISL Recognition (without trained model)
Shows the interface and basic functionality
"""

import cv2
import numpy as np
from flask import Flask, render_template, jsonify, request
import threading
import base64
import pyttsx3
import time
import random

app = Flask(__name__, template_folder='inference/templates')

# Global state
class State:
    def __init__(self):
        self.cap = None
        self.current_frame_jpg = None
        self.predictions = []
        self.sentence = []
        self.speech_enabled = True
        self.volume = 0.8
        self.auto_speak = False
        self.lock = threading.Lock()

state = State()

# Demo labels (A-Z, 1-9)
DEMO_LABELS = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
    'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
    '1', '2', '3', '4', '5', '6', '7', '8', '9'
]

# Speech lock
speech_lock = threading.Lock()

def speak_async(text):
    """Speak text in background"""
    def _speak():
        try:
            with speech_lock:
                engine = pyttsx3.init()
                engine.setProperty('rate', 150)
                engine.setProperty('volume', state.volume)
                engine.say(text)
                engine.runAndWait()
                engine.stop()
                del engine
        except Exception as e:
            print(f"Speech error: {e}")
    
    if state.speech_enabled and text:
        threading.Thread(target=_speak, daemon=True).start()

def generate_demo_predictions():
    """Generate random demo predictions"""
    # Simulate realistic predictions
    predictions = []
    
    # Pick a random "top" prediction
    top_label = random.choice(DEMO_LABELS)
    top_confidence = random.uniform(0.7, 0.95)
    predictions.append({'label': top_label, 'confidence': top_confidence})
    
    # Add 4 more random predictions with lower confidence
    remaining_labels = [l for l in DEMO_LABELS if l != top_label]
    for i in range(4):
        label = random.choice(remaining_labels)
        remaining_labels.remove(label)
        confidence = random.uniform(0.1, top_confidence - 0.1)
        predictions.append({'label': label, 'confidence': confidence})
    
    # Sort by confidence
    predictions.sort(key=lambda x: x['confidence'], reverse=True)
    return predictions

def init_camera():
    """Initialize camera"""
    print("Initializing camera...")
    state.cap = cv2.VideoCapture(0)
    if state.cap.isOpened():
        state.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        state.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        print("Camera ready")
    else:
        print("Warning: Camera not available - using demo mode")

@app.route('/')
def index():
    return render_template('webapp.html')

@app.route('/get_frame')
def get_frame():
    """Get current frame with demo predictions"""
    # Try to get frame from camera
    frame = None
    if state.cap and state.cap.isOpened():
        ret, frame = state.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
    
    # If no camera, create a demo frame
    if frame is None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(frame, "DEMO MODE", (200, 200), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
        cv2.putText(frame, "Camera not available", (150, 250), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(frame, "Showing random predictions", (120, 300), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    # Generate demo predictions
    predictions = generate_demo_predictions()
    
    # Encode frame
    _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    frame_b64 = base64.b64encode(buffer).decode('utf-8')
    
    with state.lock:
        state.predictions = predictions
    
    return jsonify({
        'frame': frame_b64,
        'predictions': predictions,
        'sentence': state.sentence
    })

@app.route('/add_word', methods=['POST'])
def add_word():
    """Add top prediction to sentence"""
    with state.lock:
        if state.predictions:
            word = state.predictions[0]['label']
            state.sentence.append(word)
            if state.auto_speak:
                speak_async(word)
    
    return jsonify({'sentence': state.sentence})

@app.route('/delete_last', methods=['POST'])
def delete_last():
    """Delete last word"""
    with state.lock:
        if state.sentence:
            state.sentence.pop()
    
    return jsonify({'sentence': state.sentence})

@app.route('/clear_sentence', methods=['POST'])
def clear_sentence():
    """Clear sentence"""
    with state.lock:
        state.sentence = []
    
    return jsonify({'sentence': state.sentence})

@app.route('/speak_sentence', methods=['POST'])
def speak_sentence():
    """Speak full sentence"""
    with state.lock:
        sentence_text = ' '.join(state.sentence)
    
    if sentence_text:
        speak_async(sentence_text)
    
    return jsonify({'success': True})

@app.route('/speak_word', methods=['POST'])
def speak_word():
    """Speak specific word"""
    data = request.json
    word = data.get('word', '')
    
    if word:
        speak_async(word)
    
    return jsonify({'success': True})

@app.route('/update_settings', methods=['POST'])
def update_settings():
    """Update settings"""
    data = request.json
    
    with state.lock:
        if 'speech_enabled' in data:
            state.speech_enabled = data['speech_enabled']
        if 'volume' in data:
            state.volume = max(0.0, min(1.0, data['volume']))
        if 'auto_speak' in data:
            state.auto_speak = data['auto_speak']
    
    return jsonify({'success': True})

if __name__ == '__main__':
    print("="*70)
    print("ISL RECOGNITION - DEMO MODE")
    print("="*70)
    print("This is a demo version showing the interface")
    print("Random predictions will be generated")
    print("To use real AI recognition, train the model first")
    print("="*70)
    
    init_camera()
    
    print("\nStarting web server...")
    print("Open: http://localhost:8080")
    print("Speech: Enabled")
    print("Mode: Demo (random predictions)")
    print("="*70 + "\n")
    
    app.run(host='0.0.0.0', port=8080, debug=False, threaded=True)