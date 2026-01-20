import os
import json
import time
import logging
import threading
from datetime import datetime
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import face_recognition
import requests

from flask import Flask, request, jsonify, send_file, send_from_directory
from flask_socketio import SocketIO, emit
from flask_cors import CORS

# ===========================================
# Configuration
# ===========================================
class Config:
    # Server settings
    HOST = '0.0.0.0'
    PORT = 5000
    DEBUG = False
    
    # Paths
    BASE_DIR = Path(__file__).parent
    KNOWN_FACES_DIR = BASE_DIR / 'known_faces'
    ALERTS_DIR = BASE_DIR / 'alerts'
    LOGS_DIR = BASE_DIR / 'logs'
    DASHBOARD_DIR = BASE_DIR / 'dashboard'
    
    # Face recognition settings
    FACE_RECOGNITION_TOLERANCE = 0.6  # Lower = stricter matching
    FACE_RECOGNITION_MODEL = 'hog'    # 'hog' for CPU, 'cnn' for GPU
    
    # Relay controller
    RELAY_CONTROLLER_IP = '192.168.100.73'
    RELAY_CONTROLLER_PORT = 80
    
    # Alert settings
    ALERT_COOLDOWN_SECONDS = 10
    MAX_ALERTS_STORED = 100
    
    # Door unlock duration (ms)
    DOOR_UNLOCK_DURATION = 5000

# Create directories
Config.KNOWN_FACES_DIR.mkdir(exist_ok=True)
Config.ALERTS_DIR.mkdir(exist_ok=True)
Config.LOGS_DIR.mkdir(exist_ok=True)

# ===========================================
# Logging Setup
# ===========================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(Config.LOGS_DIR / 'server.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger('SecurityServer')

# ===========================================
# Flask App Setup
# ===========================================
app = Flask(__name__, static_folder='dashboard')
app.config['SECRET_KEY'] = 'your-secret-key-change-this'
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='eventlet')

# ===========================================
# Global State
# ===========================================
class SystemState:
    def __init__(self):
        self.door_locked = True
        self.alarm_active = False
        self.system_armed = True
        self.cameras = {}
        self.alerts = []
        self.logs = []
        self.known_faces = {}
        self.known_face_encodings = []
        self.known_face_names = []
        self.last_alert_time = {}
        self.relay_online = False
        
state = SystemState()

# ===========================================
# Face Recognition Module
# ===========================================
class FaceRecognitionEngine:
    def __init__(self):
        self.load_known_faces()
    
    def load_known_faces(self):
        """Load all known faces from the known_faces directory"""
        state.known_faces = {}
        state.known_face_encodings = []
        state.known_face_names = []
        
        logger.info(f"Loading known faces from {Config.KNOWN_FACES_DIR}")
        
        for image_path in Config.KNOWN_FACES_DIR.glob('*'):
            if image_path.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                name = image_path.stem.replace('_', ' ').title()
                
                try:
                    image = face_recognition.load_image_file(str(image_path))
                    encodings = face_recognition.face_encodings(image)
                    
                    if encodings:
                        state.known_face_encodings.append(encodings[0])
                        state.known_face_names.append(name)
                        state.known_faces[name] = str(image_path)
                        logger.info(f"Loaded face: {name}")
                    else:
                        logger.warning(f"No face found in {image_path}")
                        
                except Exception as e:
                    logger.error(f"Error loading face {image_path}: {e}")
        
        logger.info(f"Loaded {len(state.known_face_names)} known faces")
    
    def recognize_face(self, image_data):
        """
        Recognize faces in image data
        Returns: dict with face_detected, recognized, name, confidence
        """
        try:
            # Convert image data to numpy array
            nparr = np.frombuffer(image_data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                return {'face_detected': False, 'error': 'Invalid image'}
            
            # Convert BGR to RGB
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Find faces
            face_locations = face_recognition.face_locations(
                rgb_image, 
                model=Config.FACE_RECOGNITION_MODEL
            )
            
            if not face_locations:
                return {'face_detected': False}
            
            # Get face encodings
            face_encodings = face_recognition.face_encodings(rgb_image, face_locations)
            
            results = []
            for face_encoding, face_location in zip(face_encodings, face_locations):
                # Compare with known faces
                if state.known_face_encodings:
                    face_distances = face_recognition.face_distance(
                        state.known_face_encodings, 
                        face_encoding
                    )
                    best_match_idx = np.argmin(face_distances)
                    best_distance = face_distances[best_match_idx]
                    
                    if best_distance < Config.FACE_RECOGNITION_TOLERANCE:
                        name = state.known_face_names[best_match_idx]
                        confidence = 1 - best_distance
                        results.append({
                            'recognized': True,
                            'name': name,
                            'confidence': float(confidence),
                            'location': face_location
                        })
                    else:
                        results.append({
                            'recognized': False,
                            'name': 'unknown',
                            'confidence': 0,
                            'location': face_location
                        })
                else:
                    results.append({
                        'recognized': False,
                        'name': 'unknown',
                        'confidence': 0,
                        'location': face_location
                    })
            
            # Return primary result (first face)
            primary = results[0] if results else {'recognized': False, 'name': 'unknown'}
            primary['face_detected'] = True
            primary['faces_count'] = len(results)
            primary['all_faces'] = results
            
            return primary
            
        except Exception as e:
            logger.error(f"Face recognition error: {e}")
            return {'face_detected': False, 'error': str(e)}
    
    def add_face(self, name, image_data):
        """Add a new face to the known faces database"""
        try:
            # Validate image has a face
            nparr = np.frombuffer(image_data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            face_locations = face_recognition.face_locations(rgb_image)
            if not face_locations:
                return False, "No face detected in image"
            
            # Save image
            filename = name.lower().replace(' ', '_') + '.jpg'
            filepath = Config.KNOWN_FACES_DIR / filename
            
            with open(filepath, 'wb') as f:
                f.write(image_data)
            
            # Reload faces
            self.load_known_faces()
            
            return True, f"Face added for {name}"
            
        except Exception as e:
            logger.error(f"Error adding face: {e}")
            return False, str(e)

face_engine = FaceRecognitionEngine()

# ===========================================
# Relay Controller Integration
# ===========================================
def send_relay_command(endpoint, method='POST', data=None):
    """Send command to relay controller"""
    try:
        url = f"http://{Config.RELAY_CONTROLLER_IP}:{Config.RELAY_CONTROLLER_PORT}/{endpoint}"
        
        if method == 'POST':
            response = requests.post(url, json=data, timeout=3)
        else:
            response = requests.get(url, timeout=3)
        
        state.relay_online = True
        return response.json() if response.text else {}
        
    except Exception as e:
        logger.error(f"Relay command failed: {e}")
        state.relay_online = False
        return None

def unlock_door(duration=None):
    """Unlock door via relay controller"""
    if duration is None:
        duration = Config.DOOR_UNLOCK_DURATION
    
    result = send_relay_command(f'unlock?duration={duration}')
    if result:
        state.door_locked = False
        add_log('action', 'Door unlocked')
        socketio.emit('door_status', {'locked': False})
    return result

def lock_door():
    """Lock door via relay controller"""
    result = send_relay_command('lock')
    if result:
        state.door_locked = True
        add_log('action', 'Door locked')
        socketio.emit('door_status', {'locked': True})
    return result

def activate_alarm():
    """Activate alarm via relay controller"""
    result = send_relay_command('alarm/on')
    if result:
        state.alarm_active = True
        add_log('alert', 'Alarm activated')
        socketio.emit('alarm_status', {'active': True})
    return result

def deactivate_alarm():
    """Deactivate alarm via relay controller"""
    result = send_relay_command('alarm/off')
    if result:
        state.alarm_active = False
        add_log('action', 'Alarm deactivated')
        socketio.emit('alarm_status', {'active': False})
    return result

def arm_system():
    """Arm the security system"""
    result = send_relay_command('arm')
    if result:
        state.system_armed = True
        add_log('action', 'System armed')
        socketio.emit('system_status', {'armed': True})
    return result

def disarm_system():
    """Disarm the security system"""
    result = send_relay_command('disarm')
    if result:
        state.system_armed = False
        add_log('action', 'System disarmed')
        socketio.emit('system_status', {'armed': False})
    return result

# ===========================================
# Alert Management
# ===========================================
def add_alert(alert_type, message, image_data=None, camera_name=None):
    """Add a new alert"""
    # Check cooldown
    cooldown_key = f"{alert_type}_{camera_name}"
    now = time.time()
    
    if cooldown_key in state.last_alert_time:
        if now - state.last_alert_time[cooldown_key] < Config.ALERT_COOLDOWN_SECONDS:
            return None
    
    state.last_alert_time[cooldown_key] = now
    
    # Save image if provided
    image_filename = None
    if image_data:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        image_filename = f"{alert_type}_{camera_name}_{timestamp}.jpg"
        image_path = Config.ALERTS_DIR / image_filename
        
        with open(image_path, 'wb') as f:
            f.write(image_data)
    
    # Create alert
    alert = {
        'id': len(state.alerts) + 1,
        'type': alert_type,
        'message': message,
        'camera': camera_name,
        'image': image_filename,
        'timestamp': datetime.now().isoformat(),
        'acknowledged': False
    }
    
    state.alerts.insert(0, alert)
    
    # Trim old alerts
    if len(state.alerts) > Config.MAX_ALERTS_STORED:
        state.alerts = state.alerts[:Config.MAX_ALERTS_STORED]
    
    # Emit to connected clients
    socketio.emit('new_alert', alert)
    
    logger.info(f"Alert: {message}")
    add_log('alert', message)
    
    return alert

def add_log(log_type, message):
    """Add a log entry"""
    log = {
        'type': log_type,
        'message': message,
        'timestamp': datetime.now().isoformat()
    }
    
    state.logs.insert(0, log)
    
    # Trim old logs
    if len(state.logs) > 500:
        state.logs = state.logs[:500]
    
    socketio.emit('new_log', log)

# ===========================================
# API Routes
# ===========================================

@app.route('/')
def index():
    """Serve dashboard"""
    return send_from_directory('dashboard', 'index.html')

@app.route('/<path:path>')
def static_files(path):
    """Serve static files"""
    return send_from_directory('dashboard', path)

@app.route('/alerts/<path:filename>')
def serve_alert_image(filename):
    """Serve alert images"""
    return send_from_directory(Config.ALERTS_DIR, filename)

# --- Status API ---

@app.route('/api/status')
def get_status():
    """Get system status"""
    return jsonify({
        'door_locked': state.door_locked,
        'alarm_active': state.alarm_active,
        'system_armed': state.system_armed,
        'relay_online': state.relay_online,
        'cameras': state.cameras,
        'known_faces_count': len(state.known_face_names)
    })

# --- Control API ---

@app.route('/api/unlock', methods=['POST'])
def api_unlock():
    """Unlock door"""
    result = unlock_door()
    return jsonify({'success': result is not None})

@app.route('/api/lock', methods=['POST'])
def api_lock():
    """Lock door"""
    result = lock_door()
    return jsonify({'success': result is not None})

@app.route('/api/alarm/on', methods=['POST'])
def api_alarm_on():
    """Activate alarm"""
    result = activate_alarm()
    return jsonify({'success': result is not None})

@app.route('/api/alarm/off', methods=['POST'])
def api_alarm_off():
    """Deactivate alarm"""
    result = deactivate_alarm()
    return jsonify({'success': result is not None})

@app.route('/api/arm', methods=['POST'])
def api_arm():
    """Arm system"""
    result = arm_system()
    return jsonify({'success': result is not None})

@app.route('/api/disarm', methods=['POST'])
def api_disarm():
    """Disarm system"""
    result = disarm_system()
    return jsonify({'success': result is not None})

# --- Alerts API ---

@app.route('/api/alerts')
def get_alerts():
    """Get all alerts"""
    return jsonify(state.alerts)

@app.route('/api/alerts/<int:alert_id>/acknowledge', methods=['POST'])
def acknowledge_alert(alert_id):
    """Acknowledge an alert"""
    for alert in state.alerts:
        if alert['id'] == alert_id:
            alert['acknowledged'] = True
            socketio.emit('alert_acknowledged', {'id': alert_id})
            return jsonify({'success': True})
    return jsonify({'success': False, 'error': 'Alert not found'}), 404

# --- Logs API ---

@app.route('/api/logs')
def get_logs():
    """Get activity logs"""
    return jsonify(state.logs[-100:])

# --- Face Recognition API ---

@app.route('/api/face_detect', methods=['POST'])
def face_detect():
    """
    Receive frame from entrance camera, perform face recognition
    If recognized: unlock door
    If unknown: send alert
    """
    if not state.system_armed:
        return jsonify({'face_detected': False, 'message': 'System disarmed'})
    
    camera_name = request.headers.get('X-Camera-Name', 'unknown')
    image_data = request.data
    
    # Perform face recognition
    result = face_engine.recognize_face(image_data)
    
    if result.get('face_detected'):
        if result.get('recognized'):
            name = result.get('name')
            confidence = result.get('confidence', 0)
            
            logger.info(f"Face recognized: {name} (confidence: {confidence:.2f})")
            add_log('access', f"Face recognized: {name}")
            
            # Unlock door for recognized person
            unlock_door()
            
            # Emit event
            socketio.emit('face_recognized', {
                'name': name,
                'confidence': confidence,
                'camera': camera_name
            })
            
        else:
            logger.info("Unknown face detected")
            
            # Create alert for unknown face
            add_alert(
                'unknown_face',
                'Unknown person detected at entrance',
                image_data,
                camera_name
            )
            
            # Optionally activate alarm
            if state.system_armed:
                # activate_alarm()  # Uncomment to auto-activate alarm
                pass
            
            socketio.emit('unknown_face', {
                'camera': camera_name,
                'timestamp': datetime.now().isoformat()
            })
    
    return jsonify(result)

@app.route('/api/known_faces')
def get_known_faces():
    """Get list of known faces"""
    return jsonify(list(state.known_faces.keys()))

@app.route('/api/known_faces', methods=['POST'])
def add_known_face():
    """Add a new known face"""
    if 'image' not in request.files or 'name' not in request.form:
        return jsonify({'error': 'Missing image or name'}), 400
    
    name = request.form['name']
    image = request.files['image']
    image_data = image.read()
    
    success, message = face_engine.add_face(name, image_data)
    
    if success:
        add_log('config', f"Added known face: {name}")
        socketio.emit('known_faces_updated', {'faces': list(state.known_faces.keys())})
        return jsonify({'success': True, 'message': message})
    else:
        return jsonify({'success': False, 'error': message}), 400

@app.route('/api/known_faces/<name>', methods=['DELETE'])
def remove_known_face(name):
    """Remove a known face"""
    if name in state.known_faces:
        filepath = Path(state.known_faces[name])
        if filepath.exists():
            filepath.unlink()
        
        face_engine.load_known_faces()
        add_log('config', f"Removed known face: {name}")
        socketio.emit('known_faces_updated', {'faces': list(state.known_faces.keys())})
        
        return jsonify({'success': True})
    
    return jsonify({'success': False, 'error': 'Face not found'}), 404

# --- Motion Alert API ---

@app.route('/api/motion_alert', methods=['POST'])
def motion_alert():
    """Receive motion alert from perimeter camera"""
    if not state.system_armed:
        return jsonify({'success': True, 'message': 'System disarmed'})
    
    camera_name = request.headers.get('X-Camera-Name', 'unknown')
    image_data = request.data
    
    logger.info(f"Motion detected by {camera_name}")
    
    # Create alert
    add_alert(
        'motion',
        f'Motion detected on {camera_name} camera',
        image_data,
        camera_name
    )
    
    # Optionally check for faces in motion frame
    result = face_engine.recognize_face(image_data)
    
    if result.get('face_detected') and not result.get('recognized'):
        add_alert(
            'intrusion',
            f'Possible intruder detected by {camera_name}',
            image_data,
            camera_name
        )
        
        # Auto-activate alarm for intrusion
        if state.system_armed:
            activate_alarm()
    
    return jsonify({'success': True})

# --- Camera Registration API ---

@app.route('/api/camera/register', methods=['POST'])
def register_camera():
    """Register a camera"""
    data = request.json
    camera_name = data.get('name')
    
    state.cameras[camera_name] = {
        'ip': data.get('ip'),
        'type': data.get('type'),
        'stream_port': data.get('stream_port', 81),
        'capture_port': data.get('capture_port', 80),
        'face_detection': data.get('face_detection', False),
        'online': True,
        'last_seen': datetime.now().isoformat()
    }
    
    logger.info(f"Camera registered: {camera_name} at {data.get('ip')}")
    add_log('system', f"Camera registered: {camera_name}")
    
    socketio.emit('camera_registered', {
        'name': camera_name,
        'info': state.cameras[camera_name]
    })
    
    return jsonify({'success': True})

# --- Relay Controller API ---

@app.route('/api/relay/event', methods=['POST'])
def relay_event():
    """Receive event from relay controller"""
    data = request.json
    event = data.get('event')
    
    logger.info(f"Relay event: {event}")
    
    # Update state based on event
    if event == 'door_locked':
        state.door_locked = True
    elif event == 'door_unlocked':
        state.door_locked = False
    elif event == 'alarm_activated':
        state.alarm_active = True
    elif event == 'alarm_deactivated':
        state.alarm_active = False
    elif event == 'system_armed':
        state.system_armed = True
    elif event == 'system_disarmed':
        state.system_armed = False
    
    state.relay_online = True
    
    # Broadcast to clients
    socketio.emit('relay_event', data)
    
    return jsonify({'success': True})

@app.route('/api/relay/heartbeat', methods=['POST'])
def relay_heartbeat():
    """Receive heartbeat from relay controller"""
    data = request.json
    
    state.door_locked = data.get('door_locked', state.door_locked)
    state.alarm_active = data.get('alarm_active', state.alarm_active)
    state.system_armed = data.get('system_armed', state.system_armed)
    state.relay_online = True
    
    return jsonify({'success': True})

# ===========================================
# WebSocket Events
# ===========================================

@socketio.on('connect')
def handle_connect():
    """Handle client connection"""
    logger.info(f"Client connected: {request.sid}")
    
    # Send current state
    emit('initial_state', {
        'door_locked': state.door_locked,
        'alarm_active': state.alarm_active,
        'system_armed': state.system_armed,
        'relay_online': state.relay_online,
        'cameras': state.cameras,
        'known_faces': list(state.known_faces.keys())
    })

@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection"""
    logger.info(f"Client disconnected: {request.sid}")

@socketio.on('command')
def handle_command(data):
    """Handle commands from dashboard"""
    command = data.get('command')
    
    if command == 'unlock':
        unlock_door()
    elif command == 'lock':
        lock_door()
    elif command == 'alarm_on':
        activate_alarm()
    elif command == 'alarm_off':
        deactivate_alarm()
    elif command == 'arm':
        arm_system()
    elif command == 'disarm':
        disarm_system()

# ===========================================
# Main Entry Point
# ===========================================
if __name__ == '__main__':
    logger.info("="*50)
    logger.info("Security System Server Starting")
    logger.info("="*50)
    logger.info(f"Known faces directory: {Config.KNOWN_FACES_DIR}")
    logger.info(f"Alerts directory: {Config.ALERTS_DIR}")
    logger.info(f"Loaded {len(state.known_face_names)} known faces")
    logger.info(f"Server running on http://{Config.HOST}:{Config.PORT}")
    logger.info("="*50)
    
    # Start server
    socketio.run(
        app, 
        host=Config.HOST, 
        port=Config.PORT, 
        debug=Config.DEBUG
    )
