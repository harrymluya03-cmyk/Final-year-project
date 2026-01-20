"""
Face Recognition Module using OpenCV's YuNet and SFace
======================================================
- YuNet: Face detection
- SFace: Face embedding/recognition
"""

import cv2
import numpy as np
import os
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.backends import default_backend
import base64

# =============================================================================
# MODEL PATHS
# =============================================================================
YUNET_MODEL_PATH = "models/face_detection_yunet_2023mar.onnx"
SFACE_MODEL_PATH = "models/face_recognition_sface_2021dec.onnx"

# =============================================================================
# ENCRYPTION SETTINGS
# =============================================================================
ENCRYPTION_PASSWORD = "12345"
SALT = b'iot_security_salt_2024'

def get_encryption_key():
    """Derive encryption key from password"""
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=SALT,
        iterations=100000,
        backend=default_backend()
    )
    return kdf.derive(ENCRYPTION_PASSWORD.encode())

def encrypt_embedding(embedding):
    """Encrypt face embedding for storage"""
    key = get_encryption_key()
    iv = os.urandom(16)
    cipher = Cipher(algorithms.AES(key), modes.CBC(iv), backend=default_backend())
    encryptor = cipher.encryptor()
    
    # Convert embedding to bytes and pad
    data = embedding.tobytes()
    padding_length = 16 - (len(data) % 16)
    padded_data = data + bytes([padding_length] * padding_length)
    
    encrypted = encryptor.update(padded_data) + encryptor.finalize()
    return base64.b64encode(iv + encrypted).decode()

def decrypt_embedding(encrypted_data):
    """Decrypt face embedding from storage"""
    key = get_encryption_key()
    raw = base64.b64decode(encrypted_data)
    iv = raw[:16]
    encrypted = raw[16:]
    
    cipher = Cipher(algorithms.AES(key), modes.CBC(iv), backend=default_backend())
    decryptor = cipher.decryptor()
    
    padded_data = decryptor.update(encrypted) + decryptor.finalize()
    padding_length = padded_data[-1]
    data = padded_data[:-padding_length]
    
    return np.frombuffer(data, dtype=np.float32)

# =============================================================================
# FACE RECOGNITION CLASS
# =============================================================================
class FaceRecognizer:
    def __init__(self, faces_dir="known_faces", match_threshold=0.4):
        """
        Initialize face recognizer with YuNet and SFace models.
        
        Args:
            faces_dir: Directory containing known face images
            match_threshold: Cosine distance threshold (lower = stricter)
        """
        self.faces_dir = faces_dir
        self.match_threshold = match_threshold
        self.known_faces = {}  # {name: embedding}
        self.face_detector = None
        self.face_recognizer = None
        self.model_loaded = False
        
        self._load_models()
        self.load_known_faces()
    
    def _load_models(self):
        """Load YuNet and SFace models"""
        try:
            # Check if model files exist
            if not os.path.exists(YUNET_MODEL_PATH):
                print(f"⚠️ YuNet model not found at {YUNET_MODEL_PATH}")
                print("   Downloading model...")
                self._download_models()
            
            if not os.path.exists(SFACE_MODEL_PATH):
                print(f"⚠️ SFace model not found at {SFACE_MODEL_PATH}")
                print("   Downloading model...")
                self._download_models()
            
            # Load YuNet face detector
            self.face_detector = cv2.FaceDetectorYN.create(
                YUNET_MODEL_PATH,
                "",
                (320, 320),  # Input size
                0.9,         # Score threshold
                0.3,         # NMS threshold
                5000         # Top K
            )
            
            # Load SFace recognizer
            self.face_recognizer = cv2.FaceRecognizerSF.create(
                SFACE_MODEL_PATH,
                ""
            )
            
            self.model_loaded = True
            print("✅ Face recognition models loaded successfully")
            
        except Exception as e:
            print(f"❌ Failed to load face recognition models: {e}")
            self.model_loaded = False
    
    def _download_models(self):
        """Download model files if not present"""
        import urllib.request
        
        os.makedirs("models", exist_ok=True)
        
        models = {
            YUNET_MODEL_PATH: "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            SFACE_MODEL_PATH: "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
        }
        
        for path, url in models.items():
            if not os.path.exists(path):
                print(f"   Downloading {os.path.basename(path)}...")
                try:
                    urllib.request.urlretrieve(url, path)
                    print(f"   ✓ Downloaded {os.path.basename(path)}")
                except Exception as e:
                    print(f"   ✗ Failed to download: {e}")
    
    def load_known_faces(self):
        """Load and encode all known faces from directory"""
        self.known_faces = {}
        
        if not os.path.exists(self.faces_dir):
            os.makedirs(self.faces_dir, exist_ok=True)
            print(f"📁 Created faces directory: {self.faces_dir}")
            return
        
        embeddings_file = os.path.join(self.faces_dir, "embeddings.json")
        
        # Try to load cached embeddings first
        if os.path.exists(embeddings_file):
            try:
                import json
                with open(embeddings_file, 'r') as f:
                    cached = json.load(f)
                
                for name, encrypted in cached.items():
                    self.known_faces[name] = decrypt_embedding(encrypted)
                
                print(f"✅ Loaded {len(self.known_faces)} cached face embeddings")
                return
            except Exception as e:
                print(f"⚠️ Failed to load cached embeddings: {e}")
        
        # Generate embeddings from images
        if not self.model_loaded:
            print("⚠️ Models not loaded, cannot generate embeddings")
            return
        
        for filename in os.listdir(self.faces_dir):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                name = os.path.splitext(filename)[0]
                filepath = os.path.join(self.faces_dir, filename)
                
                img = cv2.imread(filepath)
                if img is None:
                    continue
                
                embedding = self._get_embedding(img)
                if embedding is not None:
                    self.known_faces[name] = embedding
                    print(f"   ✓ Loaded face: {name}")
        
        # Cache embeddings
        self._save_embeddings()
        print(f"✅ Loaded {len(self.known_faces)} known faces")
    
    def _save_embeddings(self):
        """Save encrypted embeddings to file"""
        if not self.known_faces:
            return
        
        try:
            import json
            embeddings_file = os.path.join(self.faces_dir, "embeddings.json")
            
            encrypted = {}
            for name, embedding in self.known_faces.items():
                encrypted[name] = encrypt_embedding(embedding)
            
            with open(embeddings_file, 'w') as f:
                json.dump(encrypted, f)
            
            print("💾 Embeddings cached")
        except Exception as e:
            print(f"⚠️ Failed to cache embeddings: {e}")
    
    def _get_embedding(self, image):
        """Get face embedding from image"""
        if not self.model_loaded:
            return None
        
        try:
            h, w = image.shape[:2]
            self.face_detector.setInputSize((w, h))
            
            # Detect faces
            _, faces = self.face_detector.detect(image)
            
            if faces is None or len(faces) == 0:
                return None
            
            # Get the largest face (closest to camera)
            largest_face = max(faces, key=lambda f: f[2] * f[3])
            
            # Align and get embedding
            aligned = self.face_recognizer.alignCrop(image, largest_face)
            embedding = self.face_recognizer.feature(aligned)
            
            return embedding.flatten()
            
        except Exception as e:
            print(f"❌ Error getting embedding: {e}")
            return None
    
    def detect_faces(self, image):
        """
        Detect all faces in image.
        
        Returns:
            List of face detections with format:
            [x, y, w, h, landmarks..., confidence]
        """
        if not self.model_loaded:
            return []
        
        try:
            h, w = image.shape[:2]
            self.face_detector.setInputSize((w, h))
            
            _, faces = self.face_detector.detect(image)
            
            return faces if faces is not None else []
            
        except Exception as e:
            print(f"❌ Error detecting faces: {e}")
            return []
    
    def recognize(self, image):
        """
        Detect and recognize faces in image.
        
        Returns:
            List of dicts: [{'name': str, 'confidence': float, 'bbox': tuple, 'authorized': bool}]
        """
        if not self.model_loaded:
            return []
        
        results = []
        
        try:
            h, w = image.shape[:2]
            self.face_detector.setInputSize((w, h))
            
            # Detect faces
            _, faces = self.face_detector.detect(image)
            
            if faces is None or len(faces) == 0:
                return []
            
            for face in faces:
                x, y, fw, fh = int(face[0]), int(face[1]), int(face[2]), int(face[3])
                detection_conf = face[-1]
                
                # Get embedding for this face
                aligned = self.face_recognizer.alignCrop(image, face)
                embedding = self.face_recognizer.feature(aligned).flatten()
                
                # Compare against known faces
                best_match = None
                best_score = float('inf')
                
                for name, known_embedding in self.known_faces.items():
                    # Cosine distance (lower = more similar)
                    score = self.face_recognizer.match(
                        embedding.reshape(1, -1), 
                        known_embedding.reshape(1, -1),
                        cv2.FaceRecognizerSF_FR_COSINE
                    )
                    
                    if score < best_score:
                        best_score = score
                        best_match = name
                
                # Determine if authorized
                authorized = best_score < self.match_threshold if best_match else False
                
                results.append({
                    'name': best_match if authorized else 'Unknown',
                    'confidence': 1 - best_score if best_match else 0,
                    'match_score': best_score,
                    'bbox': (x, y, fw, fh),
                    'authorized': authorized,
                    'detection_confidence': detection_conf
                })
            
            return results
            
        except Exception as e:
            print(f"❌ Error in recognition: {e}")
            return []
    
    def enroll_face(self, name, image):
        """
        Enroll a new face.
        
        Args:
            name: Person's name
            image: Face image (numpy array)
            
        Returns:
            tuple: (success: bool, message: str)
        """
        if not self.model_loaded:
            return False, "Face recognition models not loaded"
        
        embedding = self._get_embedding(image)
        if embedding is None:
            print(f"❌ No face detected in image for {name}")
            return False, "No face detected in image"
        
        self.known_faces[name] = embedding
        
        # Save image
        os.makedirs(self.faces_dir, exist_ok=True)
        filepath = os.path.join(self.faces_dir, f"{name}.jpg")
        cv2.imwrite(filepath, image)
        
        # Update cached embeddings
        self._save_embeddings()
        
        print(f"✅ Enrolled face: {name}")
        return True, f"Face enrolled: {name}"
    
    def delete_face(self, name):
        """Delete an enrolled face"""
        if name in self.known_faces:
            del self.known_faces[name]
        
        filepath = os.path.join(self.faces_dir, f"{name}.jpg")
        if os.path.exists(filepath):
            os.remove(filepath)
        
        self._save_embeddings()
        print(f"🗑️ Deleted face: {name}")
    
    def draw_results(self, image, results):
        """Draw recognition results on image"""
        annotated = image.copy()
        
        for result in results:
            x, y, w, h = result['bbox']
            authorized = result['authorized']
            name = result['name']
            conf = result['confidence']
            
            # Color based on authorization
            color = (0, 255, 0) if authorized else (0, 0, 255)  # Green or Red
            
            # Draw bounding box
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            
            # Draw label
            label = f"{name} ({conf:.0%})" if authorized else "UNKNOWN"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            
            # Label background
            cv2.rectangle(annotated, (x, y - 25), (x + label_size[0] + 10, y), color, -1)
            cv2.putText(annotated, label, (x + 5, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Status indicator
            status = "✓ AUTHORIZED" if authorized else "✗ DENIED"
            cv2.putText(annotated, status, (x, y + h + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        return annotated


# =============================================================================
# QUICK TEST
# =============================================================================
if __name__ == "__main__":
    print("Testing Face Recognition Module...")
    
    recognizer = FaceRecognizer()
    
    if recognizer.model_loaded:
        print(f"Known faces: {list(recognizer.known_faces.keys())}")
    else:
        print("Models not loaded")
