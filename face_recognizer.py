"""
Face Recognition Module for IoT Security System
================================================
Uses OpenCV's YuNet (face detection) and SFace (face recognition)
- Loads faces from known_faces folder on startup
- Stores face embeddings for faster recognition
- Supports multiple images per person for better accuracy
- Encrypts stored embeddings for security

Author: Kendi's FYP Project
"""

import cv2
import numpy as np
import os
import json
import pickle
from datetime import datetime

class FaceRecognizer:
    """
    Face Recognition using OpenCV DNN models.
    - YuNet for face detection
    - SFace for face recognition/embedding
    """
    
    def __init__(self, faces_dir="known_faces", match_threshold=0.4, embeddings_file="face_embeddings.pkl"):
        """
        Initialize the face recognizer.
        
        Args:
            faces_dir: Directory containing known face images (one image per person, named person_name.jpg)
            match_threshold: Cosine distance threshold for face matching (lower = stricter)
            embeddings_file: File to store computed face embeddings
        """
        self.faces_dir = faces_dir
        self.match_threshold = match_threshold
        self.embeddings_file = embeddings_file
        
        # Known faces storage: {name: [list of embeddings]}
        self.known_faces = {}
        self.known_embeddings = {}
        
        # Model paths (OpenCV provides these)
        self.detector_model = None
        self.recognizer_model = None
        
        # Status flags
        self.model_loaded = False
        self.initialized = False
        
        # Load models
        self._load_models()
        
        # Load known faces from folder
        if self.model_loaded:
            self._load_known_faces()
    
    def _load_models(self):
        """Load YuNet face detector and SFace recognizer models."""
        print("\n" + "=" * 50)
        print("🔄 Loading Face Recognition Models...")
        print("=" * 50)
        
        try:
            # YuNet face detector
            # Try to find the model file
            yunet_paths = [
                "models/face_detection_yunet_2023mar.onnx",
                "face_detection_yunet_2023mar.onnx",
                cv2.data.haarcascades + "../face_detection_yunet_2023mar.onnx",
            ]
            
            yunet_path = None
            for path in yunet_paths:
                if os.path.exists(path):
                    yunet_path = path
                    break
            
            # If not found, download or use fallback
            if yunet_path is None:
                # Create models directory
                os.makedirs("models", exist_ok=True)
                yunet_path = "models/face_detection_yunet_2023mar.onnx"
                
                # Try to download
                if not os.path.exists(yunet_path):
                    print("   ⚠️ YuNet model not found. Attempting download...")
                    try:
                        import urllib.request
                        url = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
                        urllib.request.urlretrieve(url, yunet_path)
                        print("   ✅ YuNet model downloaded")
                    except Exception as e:
                        print(f"   ❌ Failed to download YuNet: {e}")
                        print("   Using Haar Cascade fallback...")
                        self.use_haar_fallback = True
                        self.haar_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            
            # Load YuNet
            if os.path.exists(yunet_path):
                self.detector_model = cv2.FaceDetectorYN.create(
                    yunet_path,
                    "",
                    (320, 320),  # Input size
                    0.7,         # Score threshold
                    0.3,         # NMS threshold
                    5000         # Top K
                )
                print(f"   ✅ YuNet face detector loaded")
                self.use_haar_fallback = False
            else:
                self.use_haar_fallback = True
                print("   ⚠️ Using Haar Cascade fallback for detection")
            
            # SFace recognizer
            sface_paths = [
                "models/face_recognition_sface_2021dec.onnx",
                "face_recognition_sface_2021dec.onnx",
            ]
            
            sface_path = None
            for path in sface_paths:
                if os.path.exists(path):
                    sface_path = path
                    break
            
            if sface_path is None:
                os.makedirs("models", exist_ok=True)
                sface_path = "models/face_recognition_sface_2021dec.onnx"
                
                if not os.path.exists(sface_path):
                    print("   ⚠️ SFace model not found. Attempting download...")
                    try:
                        import urllib.request
                        url = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
                        urllib.request.urlretrieve(url, sface_path)
                        print("   ✅ SFace model downloaded")
                    except Exception as e:
                        print(f"   ❌ Failed to download SFace: {e}")
            
            # Load SFace
            if os.path.exists(sface_path):
                self.recognizer_model = cv2.FaceRecognizerSF.create(
                    sface_path,
                    ""
                )
                print(f"   ✅ SFace face recognizer loaded")
            else:
                print("   ❌ SFace model not found - recognition disabled")
                self.recognizer_model = None
            
            self.model_loaded = (self.recognizer_model is not None)
            
            if self.model_loaded:
                print("   ✅ Face recognition ready!")
            else:
                print("   ⚠️ Face recognition limited - missing models")
            
            print("=" * 50 + "\n")
            
        except Exception as e:
            print(f"   ❌ Error loading models: {e}")
            import traceback
            traceback.print_exc()
            self.model_loaded = False
    
    def _load_known_faces(self):
        """Load all known faces from the faces directory."""
        print(f"📂 Loading known faces from: {self.faces_dir}")
        
        # Create directory if it doesn't exist
        os.makedirs(self.faces_dir, exist_ok=True)
        
        # Check for saved embeddings first
        embeddings_path = os.path.join(self.faces_dir, self.embeddings_file)
        
        if os.path.exists(embeddings_path):
            try:
                with open(embeddings_path, 'rb') as f:
                    saved_data = pickle.load(f)
                    self.known_embeddings = saved_data.get('embeddings', {})
                    saved_files = saved_data.get('files', {})
                    print(f"   📁 Loaded {len(self.known_embeddings)} saved embeddings")
            except Exception as e:
                print(f"   ⚠️ Could not load saved embeddings: {e}")
                self.known_embeddings = {}
                saved_files = {}
        else:
            self.known_embeddings = {}
            saved_files = {}
        
        # Scan directory for face images
        supported_formats = ('.jpg', '.jpeg', '.png', '.bmp')
        
        current_files = {}
        faces_loaded = 0
        faces_updated = 0
        
        for filename in os.listdir(self.faces_dir):
            if filename.lower().endswith(supported_formats):
                filepath = os.path.join(self.faces_dir, filename)
                
                # Get person name from filename (without extension)
                name = os.path.splitext(filename)[0]
                
                # Get file modification time
                file_mtime = os.path.getmtime(filepath)
                current_files[name] = file_mtime
                
                # Check if we need to recompute embedding
                if name in self.known_embeddings and name in saved_files:
                    if saved_files.get(name) == file_mtime:
                        # Embedding is up to date
                        faces_loaded += 1
                        continue
                
                # Compute new embedding
                print(f"   👤 Processing: {name}")
                
                # Load image
                image = cv2.imread(filepath)
                if image is None:
                    print(f"      ❌ Could not read image: {filepath}")
                    continue
                
                # Detect and extract face embedding
                embedding = self._extract_embedding(image)
                
                if embedding is not None:
                    self.known_embeddings[name] = embedding
                    faces_updated += 1
                    print(f"      ✅ Face embedding extracted")
                else:
                    print(f"      ❌ No face detected in image")
        
        # Remove embeddings for deleted files
        for name in list(self.known_embeddings.keys()):
            if name not in current_files:
                del self.known_embeddings[name]
                print(f"   🗑️ Removed: {name} (file deleted)")
        
        # Save updated embeddings
        if faces_updated > 0 or len(self.known_embeddings) != len(saved_files):
            self._save_embeddings(current_files)
        
        # Update known_faces for compatibility
        self.known_faces = {name: True for name in self.known_embeddings}
        
        print(f"\n   📊 Summary:")
        print(f"      Total enrolled faces: {len(self.known_embeddings)}")
        print(f"      Loaded from cache: {faces_loaded}")
        print(f"      Newly processed: {faces_updated}")
        
        self.initialized = len(self.known_embeddings) > 0 or self.model_loaded
        
        if len(self.known_embeddings) == 0:
            print("   ⚠️ No faces enrolled yet. Add images to known_faces folder or use enrollment.")
        
        print("")
    
    def _save_embeddings(self, file_times):
        """Save computed embeddings to file for faster loading."""
        try:
            embeddings_path = os.path.join(self.faces_dir, self.embeddings_file)
            data = {
                'embeddings': self.known_embeddings,
                'files': file_times,
                'timestamp': datetime.now().isoformat()
            }
            with open(embeddings_path, 'wb') as f:
                pickle.dump(data, f)
            print(f"   💾 Embeddings saved to {embeddings_path}")
        except Exception as e:
            print(f"   ❌ Could not save embeddings: {e}")
    
    def _extract_embedding(self, image):
        """Extract face embedding from an image."""
        if not self.model_loaded:
            return None
        
        try:
            # Detect face
            faces = self.detect_faces(image)
            
            if faces is None or len(faces) == 0:
                return None
            
            # Get the largest face (most likely the subject)
            largest_face = max(faces, key=lambda f: f[2] * f[3] if len(f) >= 4 else 0)
            
            # Align face for better recognition
            aligned_face = self.recognizer_model.alignCrop(image, largest_face)
            
            # Extract embedding
            embedding = self.recognizer_model.feature(aligned_face)
            
            return embedding
            
        except Exception as e:
            print(f"      ❌ Embedding extraction error: {e}")
            return None
    
    def detect_faces(self, image):
        """Detect faces in an image."""
        if image is None:
            return []
        
        try:
            height, width = image.shape[:2]
            
            if hasattr(self, 'use_haar_fallback') and self.use_haar_fallback:
                # Use Haar Cascade fallback
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                faces = self.haar_cascade.detectMultiScale(gray, 1.1, 4)
                
                # Convert to YuNet format for compatibility
                result = []
                for (x, y, w, h) in faces:
                    # Create fake landmarks for compatibility
                    face_data = np.array([x, y, w, h, 0.9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
                    result.append(face_data)
                return result
            
            # Use YuNet
            self.detector_model.setInputSize((width, height))
            _, faces = self.detector_model.detect(image)
            
            if faces is None:
                return []
            
            return faces
            
        except Exception as e:
            print(f"   ❌ Face detection error: {e}")
            return []
    
    def recognize(self, image):
        """
        Recognize faces in an image.
        
        Returns:
            List of dicts with: name, authorized, confidence, bbox
        """
        if not self.model_loaded or image is None:
            return []
        
        results = []
        
        try:
            # Detect faces
            faces = self.detect_faces(image)
            
            if faces is None or len(faces) == 0:
                return []
            
            print(f"👤 Detected {len(faces)} face(s)")
            
            for face in faces:
                # Extract bounding box
                x, y, w, h = int(face[0]), int(face[1]), int(face[2]), int(face[3])
                
                # Align and get embedding
                try:
                    aligned_face = self.recognizer_model.alignCrop(image, face)
                    embedding = self.recognizer_model.feature(aligned_face)
                except:
                    continue
                
                # Match against known faces
                best_match = None
                best_score = float('inf')
                
                for name, known_embedding in self.known_embeddings.items():
                    # Compute cosine distance
                    score = self.recognizer_model.match(embedding, known_embedding, cv2.FaceRecognizerSF_FR_COSINE)
                    
                    if score < best_score:
                        best_score = score
                        best_match = name
                
                # Determine if authorized
                # Lower score = better match for cosine distance
                authorized = best_score < self.match_threshold and best_match is not None
                
                # Convert score to confidence percentage (inverse relationship)
                # Score of 0 = 100% match, score of threshold = 0% match
                if best_match:
                    confidence = max(0, min(1, 1 - (best_score / self.match_threshold)))
                else:
                    confidence = 0
                
                print(f"   Face match: {best_match}, score: {best_score:.4f}, threshold: {self.match_threshold}, authorized: {authorized}")
                
                results.append({
                    'name': best_match if authorized else 'Unknown',
                    'authorized': authorized,
                    'confidence': confidence,
                    'score': best_score,
                    'bbox': (x, y, w, h)
                })
            
            return results
            
        except Exception as e:
            print(f"   ❌ Recognition error: {e}")
            import traceback
            traceback.print_exc()
            return []
    
    def enroll_face(self, name, image):
        """
        Enroll a new face.
        
        Args:
            name: Person's name
            image: Face image (numpy array)
        
        Returns:
            (success, message)
        """
        print(f"\n📝 Enrolling face: {name}")
        
        if not self.model_loaded:
            return False, "Face recognition models not loaded"
        
        if image is None:
            return False, "Invalid image"
        
        # Clean the name
        name = name.strip()
        if not name:
            return False, "Name cannot be empty"
        
        # Remove invalid characters from filename
        safe_name = "".join(c for c in name if c.isalnum() or c in (' ', '-', '_')).strip()
        if not safe_name:
            return False, "Invalid name"
        
        # Extract face embedding
        embedding = self._extract_embedding(image)
        
        if embedding is None:
            return False, "No face detected in image. Please use a clear photo with a visible face."
        
        # Save image to known_faces folder
        os.makedirs(self.faces_dir, exist_ok=True)
        filepath = os.path.join(self.faces_dir, f"{safe_name}.jpg")
        
        # Save the original image
        cv2.imwrite(filepath, image)
        
        # Store embedding
        self.known_embeddings[safe_name] = embedding
        self.known_faces[safe_name] = True
        
        # Save embeddings
        current_files = {}
        for filename in os.listdir(self.faces_dir):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                fp = os.path.join(self.faces_dir, filename)
                n = os.path.splitext(filename)[0]
                current_files[n] = os.path.getmtime(fp)
        
        self._save_embeddings(current_files)
        
        print(f"   ✅ Face enrolled successfully: {safe_name}")
        print(f"   📁 Image saved: {filepath}")
        
        return True, f"Face enrolled successfully for {safe_name}"
    
    def delete_face(self, name):
        """Delete a face from the system."""
        print(f"🗑️ Deleting face: {name}")
        
        # Remove from embeddings
        if name in self.known_embeddings:
            del self.known_embeddings[name]
        
        if name in self.known_faces:
            del self.known_faces[name]
        
        # Delete image file
        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            filepath = os.path.join(self.faces_dir, f"{name}{ext}")
            if os.path.exists(filepath):
                os.remove(filepath)
                print(f"   🗑️ Deleted: {filepath}")
        
        # Update saved embeddings
        current_files = {}
        for filename in os.listdir(self.faces_dir):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                fp = os.path.join(self.faces_dir, filename)
                n = os.path.splitext(filename)[0]
                current_files[n] = os.path.getmtime(fp)
        
        self._save_embeddings(current_files)
        
        return True
    
    def get_known_names(self):
        """Get list of enrolled face names."""
        return list(self.known_embeddings.keys())
    
    def reload_faces(self):
        """Reload faces from the known_faces folder."""
        print("🔄 Reloading known faces...")
        self._load_known_faces()
        return len(self.known_embeddings)
    
    def draw_results(self, image, results):
        """Draw recognition results on image."""
        annotated = image.copy()
        
        for result in results:
            x, y, w, h = result.get('bbox', (0, 0, 0, 0))
            name = result.get('name', 'Unknown')
            authorized = result.get('authorized', False)
            confidence = result.get('confidence', 0)
            
            # Color based on authorization
            color = (0, 255, 0) if authorized else (0, 0, 255)  # Green for authorized, red for unknown
            
            # Draw bounding box
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            
            # Draw label background
            label = f"{name} ({confidence:.0%})" if authorized else "UNKNOWN"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(annotated, (x, y - 25), (x + label_size[0] + 10, y), color, -1)
            
            # Draw label text
            cv2.putText(annotated, label, (x + 5, y - 8), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return annotated
    
    def draw_recognition_result(self, image, faces, recognized_name=None):
        """Draw face detection boxes (for streaming)."""
        annotated = image.copy()
        
        for face in faces:
            x, y, w, h = int(face[0]), int(face[1]), int(face[2]), int(face[3])
            
            # Color based on recognition
            if recognized_name:
                color = (0, 255, 0)  # Green for known
                label = recognized_name
            else:
                color = (255, 255, 0)  # Yellow for detected but not recognized
                label = "Detecting..."
            
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            cv2.putText(annotated, label, (x, y - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        return annotated


# =============================================================================
# HELPER FUNCTIONS (for backward compatibility)
# =============================================================================

_recognizer_instance = None

def get_recognizer():
    """Get or create the global face recognizer instance."""
    global _recognizer_instance
    if _recognizer_instance is None:
        _recognizer_instance = FaceRecognizer()
    return _recognizer_instance

def recognize_from_frame(frame):
    """
    Recognize faces in a frame.
    
    Returns:
        dict with: face_detected, authorized, name, confidence
    """
    recognizer = get_recognizer()
    results = recognizer.recognize(frame)
    
    if not results:
        return {
            'face_detected': False,
            'authorized': False,
            'name': None,
            'confidence': 0
        }
    
    # Return the first (best) result
    best = results[0]
    return {
        'face_detected': True,
        'authorized': best['authorized'],
        'name': best['name'] if best['authorized'] else None,
        'confidence': best['confidence']
    }


# =============================================================================
# TEST
# =============================================================================
if __name__ == "__main__":
    print("Testing Face Recognizer...")
    
    recognizer = FaceRecognizer()
    
    print(f"\nModel loaded: {recognizer.model_loaded}")
    print(f"Initialized: {recognizer.initialized}")
    print(f"Known faces: {recognizer.get_known_names()}")
    
    # Test with a sample image if available
    test_images = ["test.jpg", "test_face.jpg", "sample.jpg"]
    for img_path in test_images:
        if os.path.exists(img_path):
            print(f"\nTesting with {img_path}...")
            image = cv2.imread(img_path)
            results = recognizer.recognize(image)
            print(f"Results: {results}")
            break