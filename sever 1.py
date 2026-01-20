"""
IoT Security System Server (No Face Recognition)
================================================
This version works without face_recognition library.
Face recognition is simulated for testing.

To add real face recognition later:
1. Install Python 3.10 or 3.11 (not 3.14)
2. conda install -c conda-forge dlib face_recognition

Setup:
    pip install flask flask-cors flask-socketio requests opencv-python

Run:
    python security_server.py
"""

import os
import json
import time
import logging
import threading
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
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
    
    # Face recognition settings (simulated)
    FACE_RECOGNITION_ENABLED = False  # Set to True when you install face_recognition
    FACE_RECOGNITION_TOLERANCE = 0.6
    
    # Relay controller - UPDATE THESE TO YOUR ESP32 IP
    RELAY_CONTROLLER_IP = '192.168.100.73'
    RELAY_CONTROLLER_PORT = 80
    
    # Camera settings - UPDATE THESE TO YOUR ESP32-CAM IPs
    PERIMETER_CAMERA_IP = '172.16.89.125'
    PERIMETER_CAMERA_PORT = 81
    ENTRANCE_CAMERA_IP = '172.16.93.81'
    ENTRANCE_CAMERA_PORT = 80
    
    # Alert settings
    ALERT_COOLDOWN_SECONDS = 10
    MAX_ALERTS_STORED = 100
    
    # Door settings
    DOOR_UNLOCK_DURATION = 5
    AUTO_LOCK_DELAY = 30
    
    # Admin password (CHANGE THIS!)
    ADMIN_PASSWORD = 'admin123'
    
    # Secret key
    SECRET_KEY = 'change-this-secret-key-in-production'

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
app.config['SECRET_KEY'] = Config.SECRET_KEY
CORS(app, supports_credentials=True)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# ===========================================
# Global State
# ===========================================
class SystemState:
    def __init__(self):
        self.door_locked = True
        self.alarm_active = False
        self.alarm_armed = True
        self.alarm_triggered = False
        self.system_armed = True
        self.cameras = {}
        self.alerts = []
        self.logs = []
        self.known_faces = {}
        self.last_alert_time = {}
        self.relay_online = False
        self.last_recognized_face = None
        self.auto_lock_delay = Config.AUTO_LOCK_DELAY
        self.admin_sessions = set()
        self.auto_lock_timer = None
        
state = SystemState()

# ===========================================
# Face Recognition Module (Simplified)
# ===========================================
class FaceRecognitionEngine:
    """Simplified face recognition - stores faces but recognition is simulated"""
    
    def __init__(self):
        self.load_known_faces()
    
    def load_known_faces(self):
        """Load face images from directory"""
        state.known_faces = {}
        
        logger.info(f"Loading known faces from {Config.KNOWN_FACES_DIR}")
        
        for image_path in Config.KNOWN_FACES_DIR.glob('*'):
            if image_path.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                name = image_path.stem.replace('_', ' ').title()
                state.known_faces[name] = {
                    'path': str(image_path),
                    'filename': image_path.name
                }
                logger.info(f"Loaded face: {name}")
        
        logger.info(f"Loaded {len(state.known_faces)} known faces")
    
    def recognize_face(self, image_data):
        """
        Simplified face detection using OpenCV
        Returns face detected but not recognized (for demo)
        """
        try:
            # Decode image
            nparr = np.frombuffer(image_data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                return {'face_detected': False, 'error': 'Invalid image'}
            
            # Use OpenCV's face detector
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            
            if len(faces) == 0:
                return {'face_detected': False}
            
            # Face detected - in demo mode, we don't recognize
            # When you add real face_recognition, this will match faces
            return {
                'face_detected': True,
                'recognized': False,
                'name': 'unknown',
                'confidence': 0,
                'faces_count': len(faces),
                'message': 'Face detection only - install face_recognition for full functionality'
            }
            
        except Exception as e:
            logger.error(f"Face detection error: {e}")
            return {'face_detected': False, 'error': str(e)}
    
    def add_face(self, name, image_data):
        """Add a face image to the database"""
        try:
            # Validate image
            nparr = np.frombuffer(image_data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                return False, "Invalid image data"
            
            # Check for face using OpenCV
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            
            if len(faces) == 0:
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
    
    def remove_face(self, name):
        """Remove a face from the database"""
        try:
            if name in state.known_faces:
                filepath = Path(state.known_faces[name]['path'])
                if filepath.exists():
                    filepath.unlink()
                self.load_known_faces()
                return True, f"Removed {name}"
            return False, "Face not found"
        except Exception as e:
            logger.error(f"Error removing face: {e}")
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
        return response.json() if response.text else {'success': True}
        
    except Exception as e:
        logger.error(f"Relay command failed: {e}")
        state.relay_online = False
        return None

def cancel_auto_lock():
    """Cancel pending auto-lock timer"""
    if state.auto_lock_timer:
        state.auto_lock_timer.cancel()
        state.auto_lock_timer = None

def schedule_auto_lock():
    """Schedule auto-lock after delay"""
    cancel_auto_lock()
    
    def do_lock():
        if not state.door_locked:
            lock_door()
            logger.info("Auto-locked door")
    
    state.auto_lock_timer = threading.Timer(state.auto_lock_delay, do_lock)
    state.auto_lock_timer.start()

def unlock_door(duration=None):
    """Unlock door"""
    result = send_relay_command(f'unlock?duration={duration or Config.DOOR_UNLOCK_DURATION}')
    state.door_locked = False
    add_log('action', 'Door unlocked')
    socketio.emit('door_status', {'locked': False})
    socketio.emit('status_update', get_system_state())
    schedule_auto_lock()
    return result

def lock_door():
    """Lock door"""
    cancel_auto_lock()
    result = send_relay_command('lock')
    state.door_locked = True
    add_log('action', 'Door locked')
    socketio.emit('door_status', {'locked': True})
    socketio.emit('status_update', get_system_state())
    return result

def activate_alarm():
    """Activate alarm"""
    result = send_relay_command('alarm/on')
    state.alarm_active = True
    state.alarm_triggered = True
    add_log('alert', 'Alarm activated')
    socketio.emit('alarm_status', {'active': True, 'triggered': True})
    socketio.emit('intrusion_detected', {})
    socketio.emit('status_update', get_system_state())
    return result

def deactivate_alarm():
    """Deactivate alarm"""
    result = send_relay_command('alarm/off')
    state.alarm_active = False
    state.alarm_triggered = False
    add_log('action', 'Alarm deactivated')
    socketio.emit('alarm_status', {'active': False, 'triggered': False})
    socketio.emit('status_update', get_system_state())
    return result

def silence_alarm():
    """Silence alarm but keep armed"""
    result = send_relay_command('alarm/off')
    state.alarm_active = False
    state.alarm_triggered = False
    add_log('action', 'Alarm silenced')
    socketio.emit('alarm_status', {'active': False, 'triggered': False})
    socketio.emit('status_update', get_system_state())
    return result

def arm_system():
    """Arm system"""
    result = send_relay_command('arm')
    state.system_armed = True
    state.alarm_armed = True
    add_log('action', 'System armed')
    socketio.emit('system_status', {'armed': True})
    socketio.emit('status_update', get_system_state())
    return result

def disarm_system():
    """Disarm system"""
    result = send_relay_command('disarm')
    state.system_armed = False
    state.alarm_armed = False
    state.alarm_triggered = False
    state.alarm_active = False
    add_log('action', 'System disarmed')
    socketio.emit('system_status', {'armed': False})
    socketio.emit('status_update', get_system_state())
    return result

# ===========================================
# Alert Management
# ===========================================
def add_alert(alert_type, message, image_data=None, camera_name=None):
    """Add a new alert"""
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
    
    # Determine alert class
    alert_class = 'danger' if alert_type in ['intrusion', 'unknown_face'] else 'warning'
    if alert_type == 'access_granted':
        alert_class = 'success'
    
    alert = {
        'id': len(state.alerts) + 1,
        'type': alert_class,
        'alert_type': alert_type,
        'message': message,
        'camera': camera_name,
        'image': image_filename,
        'timestamp': datetime.now().isoformat(),
        'acknowledged': False
    }
    
    state.alerts.insert(0, alert)
    
    if len(state.alerts) > Config.MAX_ALERTS_STORED:
        state.alerts = state.alerts[:Config.MAX_ALERTS_STORED]
    
    socketio.emit('new_alert', alert)
    logger.info(f"Alert: {message}")
    add_log('alert', message)
    
    return alert

def add_log(log_type, message):
    """Add log entry"""
    log = {
        'type': log_type,
        'message': message,
        'timestamp': datetime.now().isoformat()
    }
    
    state.logs.insert(0, log)
    
    if len(state.logs) > 500:
        state.logs = state.logs[:500]
    
    socketio.emit('new_log', log)

def get_system_state():
    """Get current system state"""
    known_faces_list = []
    for name, info in state.known_faces.items():
        known_faces_list.append({
            'name': name,
            'filename': info['filename']
        })
    
    return {
        'door_locked': state.door_locked,
        'alarm_active': state.alarm_active,
        'alarm_armed': state.alarm_armed,
        'alarm_triggered': state.alarm_triggered,
        'system_armed': state.system_armed,
        'relay_online': state.relay_online,
        'cameras': state.cameras,
        'known_faces': known_faces_list,
        'known_faces_count': len(state.known_faces),
        'last_recognized_face': state.last_recognized_face,
        'auto_lock_delay': state.auto_lock_delay,
        'face_recognition_enabled': Config.FACE_RECOGNITION_ENABLED
    }

# ===========================================
# API Routes
# ===========================================

@app.route('/')
def index():
    return send_from_directory('dashboard', 'index.html')

@app.route('/<path:path>')
def static_files(path):
    return send_from_directory('dashboard', path)

@app.route('/alerts/<path:filename>')
def serve_alert_image(filename):
    return send_from_directory(Config.ALERTS_DIR, filename)

# --- Status API ---
@app.route('/api/status')
def get_status():
    return jsonify(get_system_state())

# --- Admin Authentication ---
@app.route('/api/admin/check')
def admin_check():
    session_id = request.cookies.get('session_id', '')
    return jsonify({'authenticated': session_id in state.admin_sessions})

@app.route('/api/admin/login', methods=['POST'])
def admin_login():
    data = request.json
    password = data.get('password', '')
    
    if password == Config.ADMIN_PASSWORD:
        import uuid
        session_id = str(uuid.uuid4())
        state.admin_sessions.add(session_id)
        
        response = jsonify({'success': True, 'message': 'Login successful'})
        response.set_cookie('session_id', session_id, httponly=True, samesite='Lax')
        return response
    else:
        return jsonify({'success': False, 'message': 'Invalid password'}), 401

@app.route('/api/admin/logout', methods=['POST'])
def admin_logout():
    session_id = request.cookies.get('session_id', '')
    state.admin_sessions.discard(session_id)
    response = jsonify({'success': True})
    response.delete_cookie('session_id')
    return response

# --- Door Control ---
@app.route('/api/door/unlock', methods=['POST'])
def api_door_unlock():
    unlock_door()
    return jsonify({
        'success': True,
        'message': 'Door unlocked',
        'auto_lock_in': state.auto_lock_delay
    })

@app.route('/api/door/lock', methods=['POST'])
def api_door_lock():
    lock_door()
    return jsonify({'success': True, 'message': 'Door locked'})

@app.route('/api/unlock', methods=['POST'])
def api_unlock():
    return api_door_unlock()

@app.route('/api/lock', methods=['POST'])
def api_lock():
    return api_door_lock()

# --- Alarm Control ---
@app.route('/api/alarm/arm', methods=['POST'])
def api_alarm_arm():
    arm_system()
    return jsonify({'success': True, 'message': 'System armed'})

@app.route('/api/alarm/disarm', methods=['POST'])
def api_alarm_disarm():
    disarm_system()
    return jsonify({'success': True, 'message': 'System disarmed'})

@app.route('/api/alarm/silence', methods=['POST'])
def api_alarm_silence():
    silence_alarm()
    return jsonify({'success': True, 'message': 'Alarm silenced'})

@app.route('/api/alarm/on', methods=['POST'])
def api_alarm_on():
    activate_alarm()
    return jsonify({'success': True})

@app.route('/api/alarm/off', methods=['POST'])
def api_alarm_off():
    deactivate_alarm()
    return jsonify({'success': True})

@app.route('/api/arm', methods=['POST'])
def api_arm():
    return api_alarm_arm()

@app.route('/api/disarm', methods=['POST'])
def api_disarm():
    return api_alarm_disarm()

# --- Relay API ---
@app.route('/api/relay/config')
def relay_config():
    return jsonify({
        'ip': Config.RELAY_CONTROLLER_IP,
        'port': Config.RELAY_CONTROLLER_PORT,
        'online': state.relay_online
    })

@app.route('/api/relay/status')
def relay_status():
    try:
        url = f"http://{Config.RELAY_CONTROLLER_IP}:{Config.RELAY_CONTROLLER_PORT}/status"
        response = requests.get(url, timeout=2)
        state.relay_online = response.status_code == 200
    except:
        state.relay_online = False
    
    return jsonify({
        'ip': Config.RELAY_CONTROLLER_IP,
        'port': Config.RELAY_CONTROLLER_PORT,
        'online': state.relay_online
    })

@app.route('/api/relay/test/door', methods=['POST'])
def relay_test_door():
    result = send_relay_command('test/door')
    return jsonify({'success': result is not None})

@app.route('/api/relay/test/alarm', methods=['POST'])
def relay_test_alarm():
    result = send_relay_command('test/alarm')
    return jsonify({'success': result is not None})

# --- Camera API ---
@app.route('/api/cameras/config')
def cameras_config():
    return jsonify({
        'perimeter': {
            'ip': Config.PERIMETER_CAMERA_IP,
            'port': Config.PERIMETER_CAMERA_PORT,
            'stream_url': f"http://{Config.PERIMETER_CAMERA_IP}:{Config.PERIMETER_CAMERA_PORT}/stream"
        },
        'entrance': {
            'ip': Config.ENTRANCE_CAMERA_IP,
            'port': Config.ENTRANCE_CAMERA_PORT,
            'stream_url': f"http://{Config.ENTRANCE_CAMERA_IP}:{Config.ENTRANCE_CAMERA_PORT}/stream"
        }
    })

# --- Settings API ---
@app.route('/api/settings', methods=['GET'])
def get_settings():
    return jsonify({
        'auto_lock_delay': state.auto_lock_delay,
        'face_recognition_enabled': Config.FACE_RECOGNITION_ENABLED
    })

@app.route('/api/settings', methods=['POST'])
def update_settings():
    data = request.json
    if 'auto_lock_delay' in data:
        state.auto_lock_delay = int(data['auto_lock_delay'])
    return jsonify({'success': True})

# --- Alerts API ---
@app.route('/api/alerts')
def get_alerts():
    return jsonify({'alerts': state.alerts})

@app.route('/api/alerts/clear', methods=['POST'])
def clear_alerts():
    state.alerts = []
    return jsonify({'success': True})

@app.route('/api/alerts/<int:alert_id>/acknowledge', methods=['POST'])
def acknowledge_alert(alert_id):
    for alert in state.alerts:
        if alert['id'] == alert_id:
            alert['acknowledged'] = True
            socketio.emit('alert_acknowledged', {'id': alert_id})
            return jsonify({'success': True})
    return jsonify({'success': False, 'error': 'Alert not found'}), 404

# --- Logs API ---
@app.route('/api/logs')
def get_logs():
    return jsonify(state.logs[-100:])

# --- Face Management API ---
@app.route('/api/faces', methods=['GET'])
def get_faces():
    faces_list = []
    for name, info in state.known_faces.items():
        faces_list.append({
            'name': name,
            'filename': info['filename']
        })
    return jsonify(faces_list)

@app.route('/api/faces', methods=['POST'])
def add_face():
    if 'image' not in request.files or 'name' not in request.form:
        return jsonify({'success': False, 'message': 'Missing image or name'}), 400
    
    name = request.form['name'].strip()
    if not name:
        return jsonify({'success': False, 'message': 'Name cannot be empty'}), 400
    
    image = request.files['image']
    image_data = image.read()
    
    success, message = face_engine.add_face(name, image_data)
    
    if success:
        add_log('config', f"Added known face: {name}")
        socketio.emit('status_update', get_system_state())
        return jsonify({'success': True, 'message': message})
    else:
        return jsonify({'success': False, 'message': message}), 400

@app.route('/api/faces/bulk', methods=['POST'])
def add_faces_bulk():
    if 'images' not in request.files:
        return jsonify({'success': False, 'message': 'No images provided'}), 400
    
    images = request.files.getlist('images')
    names = request.form.getlist('names')
    
    if len(images) != len(names):
        return jsonify({'success': False, 'message': 'Images and names count mismatch'}), 400
    
    added = []
    failed = []
    
    for image, name in zip(images, names):
        name = name.strip()
        if not name:
            failed.append({'name': 'unnamed', 'error': 'Empty name'})
            continue
        
        image_data = image.read()
        success, message = face_engine.add_face(name, image_data)
        
        if success:
            added.append(name)
        else:
            failed.append({'name': name, 'error': message})
    
    if added:
        add_log('config', f"Bulk added faces: {', '.join(added)}")
        socketio.emit('status_update', get_system_state())
    
    return jsonify({
        'success': len(added) > 0,
        'added': added,
        'failed': failed,
        'message': f"Added {len(added)} face(s), {len(failed)} failed"
    })

@app.route('/api/faces/<name>', methods=['DELETE'])
def delete_face(name):
    success, message = face_engine.remove_face(name)
    
    if success:
        add_log('config', f"Removed known face: {name}")
        socketio.emit('status_update', get_system_state())
        return jsonify({'success': True, 'message': message})
    
    return jsonify({'success': False, 'message': message}), 404

@app.route('/api/faces/image/<filename>')
def get_face_image(filename):
    return send_from_directory(Config.KNOWN_FACES_DIR, filename)

@app.route('/api/known_faces')
def get_known_faces():
    return jsonify(list(state.known_faces.keys()))

@app.route('/api/known_faces', methods=['POST'])
def add_known_face():
    return add_face()

@app.route('/api/known_faces/<name>', methods=['DELETE'])
def remove_known_face(name):
    return delete_face(name)

# --- Face Detection Endpoint (from cameras) ---
@app.route('/api/face_detect', methods=['POST'])
def face_detect():
    if not state.system_armed:
        return jsonify({'face_detected': False, 'message': 'System disarmed'})
    
    camera_name = request.headers.get('X-Camera-Name', 'entrance')
    image_data = request.data
    
    result = face_engine.recognize_face(image_data)
    
    if result.get('face_detected'):
        if result.get('recognized'):
            name = result.get('name')
            state.last_recognized_face = name
            add_log('access', f"Face recognized: {name}")
            add_alert('access_granted', f'Access granted: {name}', image_data, camera_name)
            unlock_door()
            socketio.emit('face_recognized', {'name': name, 'camera': camera_name})
        else:
            add_alert('unknown_face', 'Unknown person detected at entrance', image_data, camera_name)
            socketio.emit('unknown_face', {'camera': camera_name, 'timestamp': datetime.now().isoformat()})
    
    return jsonify(result)

# --- Motion Alert API ---
@app.route('/api/motion_alert', methods=['POST'])
def motion_alert():
    if not state.system_armed:
        return jsonify({'success': True, 'message': 'System disarmed'})
    
    camera_name = request.headers.get('X-Camera-Name', 'perimeter')
    image_data = request.data
    
    logger.info(f"Motion detected by {camera_name}")
    
    add_alert('motion', f'Motion detected on {camera_name} camera', image_data, camera_name)
    
    result = face_engine.recognize_face(image_data)
    
    if result.get('face_detected') and not result.get('recognized'):
        add_alert('intrusion', f'Possible intruder detected by {camera_name}', image_data, camera_name)
        if state.system_armed:
            activate_alarm()
    
    return jsonify({'success': True})

# --- Camera Registration ---
@app.route('/api/camera/register', methods=['POST'])
def register_camera():
    data = request.json
    camera_name = data.get('name')
    
    state.cameras[camera_name] = {
        'ip': data.get('ip'),
        'type': data.get('type'),
        'stream_port': data.get('stream_port', 81),
        'capture_port': data.get('capture_port', 80),
        'online': True,
        'last_seen': datetime.now().isoformat()
    }
    
    logger.info(f"Camera registered: {camera_name}")
    add_log('system', f"Camera registered: {camera_name}")
    socketio.emit('camera_registered', {'name': camera_name, 'info': state.cameras[camera_name]})
    
    return jsonify({'success': True})

# --- Relay Events ---
@app.route('/api/relay/event', methods=['POST'])
def relay_event():
    data = request.json
    event = data.get('event')
    
    logger.info(f"Relay event: {event}")
    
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
    socketio.emit('relay_event', data)
    socketio.emit('status_update', get_system_state())
    
    return jsonify({'success': True})

@app.route('/api/relay/heartbeat', methods=['POST'])
def relay_heartbeat():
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
    logger.info(f"Client connected: {request.sid}")
    emit('initial_state', get_system_state())
    emit('status_update', get_system_state())

@socketio.on('disconnect')
def handle_disconnect():
    logger.info(f"Client disconnected: {request.sid}")

@socketio.on('request_status')
def handle_request_status():
    emit('status_update', get_system_state())

@socketio.on('command')
def handle_command(data):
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
    print("="*60)
    print("  SECURITY SYSTEM SERVER")
    print("="*60)
    print(f"  Dashboard:    http://localhost:{Config.PORT}")
    print(f"  Relay IP:     {Config.RELAY_CONTROLLER_IP}")
    print(f"  Perimeter:    {Config.PERIMETER_CAMERA_IP}")
    print(f"  Entrance:     {Config.ENTRANCE_CAMERA_IP}")
    print(f"  Admin Pass:   {Config.ADMIN_PASSWORD}")
    print(f"  Face Recog:   {'Enabled' if Config.FACE_RECOGNITION_ENABLED else 'DISABLED (demo mode)'}")
    print("="*60)
    print("  NOTE: Face recognition requires Python 3.10/3.11 + dlib")
    print("  Current mode uses OpenCV for face detection only")
    print("="*60)
    
    socketio.run(app, host=Config.HOST, port=Config.PORT, debug=Config.DEBUG)
