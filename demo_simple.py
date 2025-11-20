"""
Simple ISL Recognition Demo
Works without MediaPipe - uses basic computer vision
"""

import cv2
import numpy as np
import time
import random
from flask import Flask, render_template, jsonify
import threading
import base64

app = Flask(__name__)

# Global state
class DemoState:
    def __init__(self):
        self.cap = None
        self.current_frame = None
        self.predictions = []
        self.sentence = []
        self.lock = threading.Lock()
        
        # Demo labels (ISL alphabet and numbers)
        self.labels = [
            'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
            'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
            '1', '2', '3', '4', '5', '6', '7', '8', '9'
        ]

state = DemoState()

def detect_hand_gesture(frame):
    """
    Simple hand detection using basic computer vision
    Returns mock predictions for demo purposes
    """
    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Simple hand detection using contours
    blurred = cv2.GaussianBlur(gray, (35, 35), 0)
    _, thresh = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # Find largest contour (assumed to be hand)
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        
        if area > 5000:  # Minimum hand size
            # Draw contour
            cv2.drawContours(frame, [largest_contour], -1, (0, 255, 0), 2)
            
            # Mock predictions based on hand area and position
            # In a real system, this would be ML model predictions
            predictions = generate_mock_predictions(area, largest_contour)
            return predictions, True
    
    return [], False

def generate_mock_predictions(area, contour):
    """Generate realistic mock predictions for demo"""
    # Get contour properties
    x, y, w, h = cv2.boundingRect(contour)
    aspect_ratio = w / h if h > 0 else 1
    
    # Simple heuristics for demo
    if aspect_ratio > 1.5:  # Wide gesture
        primary_labels = ['B', 'C', 'D', '5', '8']
    elif aspect_ratio < 0.7:  # Tall gesture
        primary_labels = ['I', 'J', 'L', '1', '7']
    elif area > 15000:  # Large gesture
        primary_labels = ['A', 'S', 'T', '9', '0']
    else:  # Medium gesture
        primary_labels = ['E', 'F', 'G', 'H', '2', '3', '4', '6']
    
    # Create predictions with realistic confidence scores
    predictions = []
    
    # Primary prediction (highest confidence)
    primary = random.choice(primary_labels)
    predictions.append({
        'label': primary,
        'confidence': random.uniform(0.7, 0.95)
    })
    
    # Secondary predictions
    remaining_labels = [l for l in state.labels if l != primary]
    for i in range(4):  # Top 5 total
        label = random.choice(remaining_labels)
        remaining_labels.remove(label)
        confidence = random.uniform(0.1, 0.6) * (1 - i * 0.1)
        predictions.append({
            'label': label,
            'confidence': confidence
        })
    
    # Sort by confidence
    predictions.sort(key=lambda x: x['confidence'], reverse=True)
    return predictions

def initialize_camera():
    """Initialize webcam"""
    print("Initializing camera...")
    state.cap = cv2.VideoCapture(0)
    if not state.cap.isOpened():
        print("Error: Could not open webcam")
        return False
    
    # Set resolution
    state.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    state.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    print("Camera ready!")
    return True

@app.route('/')
def index():
    return '''
    <!DOCTYPE html>
    <html>
    <head>
        <title>ISL Recognition Demo</title>
        <style>
            body { 
                font-family: Arial, sans-serif; 
                margin: 0; 
                padding: 20px; 
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
            }
            .container { 
                max-width: 1200px; 
                margin: 0 auto; 
                text-align: center;
            }
            .video-container { 
                background: rgba(255,255,255,0.1); 
                border-radius: 15px; 
                padding: 20px; 
                margin: 20px 0;
                backdrop-filter: blur(10px);
            }
            #videoFeed { 
                max-width: 100%; 
                border-radius: 10px; 
                box-shadow: 0 8px 32px rgba(0,0,0,0.3);
            }
            .predictions { 
                background: rgba(255,255,255,0.1); 
                border-radius: 15px; 
                padding: 20px; 
                margin: 20px 0;
                backdrop-filter: blur(10px);
            }
            .prediction-item { 
                display: flex; 
                justify-content: space-between; 
                align-items: center; 
                margin: 10px 0; 
                padding: 10px;
                background: rgba(255,255,255,0.1);
                border-radius: 8px;
            }
            .confidence-bar { 
                width: 200px; 
                height: 20px; 
                background: rgba(255,255,255,0.2); 
                border-radius: 10px; 
                overflow: hidden;
            }
            .confidence-fill { 
                height: 100%; 
                background: linear-gradient(90deg, #ff6b6b, #4ecdc4, #45b7d1); 
                transition: width 0.3s ease;
            }
            .sentence { 
                background: rgba(255,255,255,0.1); 
                border-radius: 15px; 
                padding: 20px; 
                margin: 20px 0;
                backdrop-filter: blur(10px);
                min-height: 60px;
                font-size: 24px;
                font-weight: bold;
            }
            .controls { 
                margin: 20px 0; 
            }
            button { 
                background: linear-gradient(45deg, #ff6b6b, #4ecdc4); 
                border: none; 
                color: white; 
                padding: 12px 24px; 
                margin: 5px; 
                border-radius: 25px; 
                cursor: pointer; 
                font-size: 16px;
                transition: transform 0.2s ease;
            }
            button:hover { 
                transform: translateY(-2px); 
            }
            .status { 
                font-size: 18px; 
                margin: 10px 0; 
            }
            h1 { 
                font-size: 3em; 
                margin-bottom: 10px; 
                text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
            }
            .subtitle { 
                font-size: 1.2em; 
                opacity: 0.9; 
                margin-bottom: 30px;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🤟 ISL Recognition Demo</h1>
            <p class="subtitle">Indian Sign Language to Speech - Live Demo</p>
            
            <div class="video-container">
                <img id="videoFeed" src="" alt="Video Feed">
                <div class="status" id="status">Starting camera...</div>
            </div>
            
            <div class="predictions">
                <h3>🎯 Top 5 Predictions</h3>
                <div id="predictionsList">
                    <div class="prediction-item">
                        <span>Show your hand to start recognition...</span>
                    </div>
                </div>
            </div>
            
            <div class="sentence">
                <h3>📝 Sentence Builder</h3>
                <div id="sentenceDisplay">Your sentence will appear here...</div>
            </div>
            
            <div class="controls">
                <button onclick="addTopPrediction()">➕ Add Top Prediction</button>
                <button onclick="deleteLast()">⬅️ Delete Last</button>
                <button onclick="clearSentence()">🗑️ Clear All</button>
                <button onclick="speakSentence()">🔊 Speak Sentence</button>
            </div>
        </div>

        <script>
            let currentPredictions = [];
            let currentSentence = [];

            function updateFrame() {
                fetch('/get_frame')
                    .then(response => response.json())
                    .then(data => {
                        if (data.frame) {
                            document.getElementById('videoFeed').src = 'data:image/jpeg;base64,' + data.frame;
                            currentPredictions = data.predictions || [];
                            currentSentence = data.sentence || [];
                            updatePredictions();
                            updateSentence();
                            document.getElementById('status').textContent = 
                                currentPredictions.length > 0 ? '✅ Hand detected - Recognizing...' : '👋 Show your hand';
                        }
                    })
                    .catch(error => {
                        console.error('Error:', error);
                        document.getElementById('status').textContent = '❌ Connection error';
                    });
            }

            function updatePredictions() {
                const container = document.getElementById('predictionsList');
                if (currentPredictions.length === 0) {
                    container.innerHTML = '<div class="prediction-item"><span>No hand detected</span></div>';
                    return;
                }

                container.innerHTML = '';
                currentPredictions.forEach((pred, index) => {
                    const item = document.createElement('div');
                    item.className = 'prediction-item';
                    item.innerHTML = `
                        <span><strong>${index + 1}. ${pred.label}</strong></span>
                        <div class="confidence-bar">
                            <div class="confidence-fill" style="width: ${pred.confidence * 100}%"></div>
                        </div>
                        <span>${(pred.confidence * 100).toFixed(1)}%</span>
                    `;
                    container.appendChild(item);
                });
            }

            function updateSentence() {
                const display = document.getElementById('sentenceDisplay');
                if (currentSentence.length === 0) {
                    display.textContent = 'Your sentence will appear here...';
                } else {
                    display.textContent = currentSentence.join(' ');
                }
            }

            function addTopPrediction() {
                if (currentPredictions.length > 0) {
                    fetch('/add_word', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({word: currentPredictions[0].label})
                    });
                }
            }

            function deleteLast() {
                fetch('/delete_last', {method: 'POST'});
            }

            function clearSentence() {
                fetch('/clear_sentence', {method: 'POST'});
            }

            function speakSentence() {
                if (currentSentence.length > 0) {
                    const text = currentSentence.join(' ');
                    if ('speechSynthesis' in window) {
                        const utterance = new SpeechSynthesisUtterance(text);
                        utterance.rate = 0.8;
                        utterance.pitch = 1;
                        speechSynthesis.speak(utterance);
                    } else {
                        alert('Speech synthesis not supported in this browser');
                    }
                }
            }

            // Start video feed
            setInterval(updateFrame, 100); // 10 FPS
        </script>
    </body>
    </html>
    '''

@app.route('/get_frame')
def get_frame():
    """Get current frame with predictions"""
    if not state.cap or not state.cap.isOpened():
        return jsonify({'error': 'Camera not available'}), 500
    
    ret, frame = state.cap.read()
    if not ret:
        return jsonify({'error': 'Failed to capture frame'}), 500
    
    # Mirror frame
    frame = cv2.flip(frame, 1)
    
    # Detect hand and get predictions
    predictions, hand_detected = detect_hand_gesture(frame)
    
    # Add status text to frame
    status_text = "Hand Detected" if hand_detected else "Show Hand"
    cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, 
                (0, 255, 0) if hand_detected else (0, 0, 255), 2)
    
    # Add prediction text to frame
    if predictions:
        y_offset = 70
        for i, pred in enumerate(predictions[:3]):  # Show top 3 on frame
            text = f"{i+1}. {pred['label']} ({pred['confidence']:.1%})"
            cv2.putText(frame, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 
                       (255, 255, 255), 2)
            y_offset += 30
    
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
    """Add word to sentence"""
    from flask import request
    data = request.json
    word = data.get('word')
    
    with state.lock:
        if word:
            state.sentence.append(word)
    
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

if __name__ == '__main__':
    print("\n" + "="*60)
    print("ISL RECOGNITION DEMO")
    print("="*60)
    print("Note: This is a DEMO version using basic computer vision")
    print("For full accuracy, use the trained ML model with MediaPipe")
    print("="*60)
    
    if initialize_camera():
        print("\nStarting web server...")
        print("Open: http://localhost:8080")
        print("Show your hand to the camera to start recognition")
        print("This demo uses mock predictions for demonstration")
        print("\nPress Ctrl+C to stop")
        print("="*60 + "\n")
        
        try:
            app.run(host='0.0.0.0', port=8080, debug=False)
        except KeyboardInterrupt:
            print("\nShutting down...")
        finally:
            if state.cap:
                state.cap.release()
    else:
        print("Failed to initialize camera")