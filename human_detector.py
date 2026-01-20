"""
Human Detection Module for IoT Security System
===============================================
Uses MobileNet-SSD to detect humans vs animals
Reduces false alarms by filtering out dogs, cats, birds, etc.

Author: Kendi (FYP Project)
"""

import cv2
import numpy as np
import os
import urllib.request

# =============================================================================
# CONFIGURATION
# =============================================================================
MODEL_DIR = "models"
PROTOTXT_URL = "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt"
CAFFEMODEL_URL = "https://github.com/chuanqi305/MobileNet-SSD/raw/master/mobilenet_iter_73000.caffemodel"

PROTOTXT_PATH = f"{MODEL_DIR}/MobileNetSSD_deploy.prototxt"
CAFFEMODEL_PATH = f"{MODEL_DIR}/MobileNetSSD_deploy.caffemodel"

# COCO class labels for MobileNet-SSD
CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
    "dog", "horse", "motorbike", "person", "pottedplant", "sheep",
    "sofa", "train", "tvmonitor"
]

# Categories
HUMAN_CLASSES = ["person"]
ANIMAL_CLASSES = ["bird", "cat", "cow", "dog", "horse", "sheep"]
VEHICLE_CLASSES = ["aeroplane", "bicycle", "boat", "bus", "car", "motorbike", "train"]

# Detection colors (BGR)
COLORS = {
    "person": (0, 0, 255),      # Red for humans
    "bird": (0, 255, 255),      # Yellow for animals
    "cat": (0, 255, 255),
    "dog": (0, 255, 255),
    "cow": (0, 255, 255),
    "horse": (0, 255, 255),
    "sheep": (0, 255, 255),
    "default": (0, 255, 0)      # Green for other
}

# Global model variable
_net = None


# =============================================================================
# MODEL LOADING
# =============================================================================
def download_model():
    """Download MobileNet-SSD model files if not present"""
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # Download prototxt
    if not os.path.exists(PROTOTXT_PATH):
        print(f"📥 Downloading MobileNet-SSD prototxt...")
        try:
            urllib.request.urlretrieve(PROTOTXT_URL, PROTOTXT_PATH)
            print(f"   ✅ Saved to {PROTOTXT_PATH}")
        except Exception as e:
            print(f"   ❌ Failed to download prototxt: {e}")
            return False
    
    # Download caffemodel
    if not os.path.exists(CAFFEMODEL_PATH):
        print(f"📥 Downloading MobileNet-SSD model (~23MB)...")
        print(f"   This may take a minute...")
        try:
            urllib.request.urlretrieve(CAFFEMODEL_URL, CAFFEMODEL_PATH)
            print(f"   ✅ Saved to {CAFFEMODEL_PATH}")
        except Exception as e:
            print(f"   ❌ Failed to download model: {e}")
            return False
    
    return True


def load_model():
    """Load the MobileNet-SSD model"""
    global _net
    
    if _net is not None:
        return _net
    
    # Download model if needed
    if not os.path.exists(PROTOTXT_PATH) or not os.path.exists(CAFFEMODEL_PATH):
        print("\n" + "=" * 50)
        print("🤖 SETTING UP HUMAN DETECTION AI")
        print("=" * 50)
        if not download_model():
            print("❌ Failed to download model files")
            return None
    
    # Load the model
    try:
        print("📦 Loading MobileNet-SSD model...")
        _net = cv2.dnn.readNetFromCaffe(PROTOTXT_PATH, CAFFEMODEL_PATH)
        print("✅ Model loaded successfully!")
        print(f"   Classes: {len(CLASSES)}")
        print(f"   Human classes: {HUMAN_CLASSES}")
        print(f"   Animal classes: {ANIMAL_CLASSES}")
        return _net
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return None


# =============================================================================
# DETECTION FUNCTIONS
# =============================================================================
def detect_objects(frame, min_confidence=0.5, min_area=3000):
    """
    Detect all objects in frame using MobileNet-SSD
    
    Args:
        frame: BGR image (numpy array)
        min_confidence: Minimum confidence threshold (0-1)
        min_area: Minimum bounding box area in pixels
    
    Returns:
        List of detections: [{"class": str, "confidence": float, "box": (x,y,w,h)}]
    """
    global _net
    
    if _net is None:
        _net = load_model()
        if _net is None:
            return []
    
    (h, w) = frame.shape[:2]
    
    # Create blob from image
    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)), 
        0.007843,  # Scale factor
        (300, 300),  # Size
        127.5  # Mean subtraction
    )
    
    # Run forward pass
    _net.setInput(blob)
    detections_raw = _net.forward()
    
    detections = []
    
    # Process detections
    for i in range(detections_raw.shape[2]):
        confidence = detections_raw[0, 0, i, 2]
        
        if confidence > min_confidence:
            class_id = int(detections_raw[0, 0, i, 1])
            
            if class_id < len(CLASSES):
                class_name = CLASSES[class_id]
                
                # Skip background
                if class_name == "background":
                    continue
                
                # Get bounding box
                box = detections_raw[0, 0, i, 3:7] * np.array([w, h, w, h])
                (x1, y1, x2, y2) = box.astype("int")
                
                # Ensure coordinates are valid
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(w, x2)
                y2 = min(h, y2)
                
                box_w = x2 - x1
                box_h = y2 - y1
                area = box_w * box_h
                
                # Filter by minimum area
                if area >= min_area:
                    detections.append({
                        "class": class_name,
                        "confidence": float(confidence),
                        "box": (x1, y1, box_w, box_h),
                        "area": area
                    })
    
    return detections


def detect_humans(frame, min_confidence=0.5, min_area=3000):
    """
    Detect only humans in frame
    
    Returns:
        List of human detections
    """
    all_detections = detect_objects(frame, min_confidence, min_area)
    return [d for d in all_detections if d["class"] in HUMAN_CLASSES]


def detect_animals(frame, min_confidence=0.5, min_area=2000):
    """
    Detect only animals in frame
    
    Returns:
        List of animal detections
    """
    all_detections = detect_objects(frame, min_confidence, min_area)
    return [d for d in all_detections if d["class"] in ANIMAL_CLASSES]


# =============================================================================
# ANALYSIS FUNCTIONS
# =============================================================================
def analyze_motion_event(frame, min_confidence=0.5, min_area=3000):
    """
    Analyze a motion event to determine if it's human, animal, or unknown
    
    Args:
        frame: BGR image where motion was detected
        min_confidence: Minimum confidence threshold
        min_area: Minimum detection area
    
    Returns:
        dict with analysis results:
        {
            "humans": [...],
            "animals": [...],
            "other": [...],
            "is_human": bool,
            "is_animal": bool,
            "should_alarm": bool,
            "description": str
        }
    """
    all_detections = detect_objects(frame, min_confidence, min_area)
    
    humans = [d for d in all_detections if d["class"] in HUMAN_CLASSES]
    animals = [d for d in all_detections if d["class"] in ANIMAL_CLASSES]
    other = [d for d in all_detections if d["class"] not in HUMAN_CLASSES + ANIMAL_CLASSES]
    
    is_human = len(humans) > 0
    is_animal = len(animals) > 0 and not is_human
    
    # Determine if alarm should be triggered
    # Only trigger for humans, NOT for animals
    should_alarm = is_human
    
    # Generate description
    if is_human:
        conf = humans[0]["confidence"]
        description = f"🚨 HUMAN DETECTED ({conf:.0%} confidence)"
    elif is_animal:
        animal_types = list(set([a["class"] for a in animals]))
        description = f"🐕 Animal detected: {', '.join(animal_types)} - No alarm"
    elif len(other) > 0:
        other_types = list(set([o["class"] for o in other]))
        description = f"📦 Object detected: {', '.join(other_types)}"
    else:
        description = "❓ Motion detected but nothing identified"
    
    return {
        "humans": humans,
        "animals": animals,
        "other": other,
        "is_human": is_human,
        "is_animal": is_animal,
        "should_alarm": should_alarm,
        "description": description,
        "total_detections": len(all_detections)
    }


# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================
def draw_detections(frame, detections, show_confidence=True):
    """
    Draw detection boxes on frame
    
    Args:
        frame: BGR image
        detections: List of detection dicts
        show_confidence: Whether to show confidence percentage
    
    Returns:
        Annotated frame
    """
    annotated = frame.copy()
    
    for det in detections:
        class_name = det["class"]
        confidence = det["confidence"]
        (x, y, w, h) = det["box"]
        
        # Get color based on class
        color = COLORS.get(class_name, COLORS["default"])
        
        # Draw rectangle
        thickness = 3 if class_name in HUMAN_CLASSES else 2
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, thickness)
        
        # Prepare label
        if show_confidence:
            label = f"{class_name.upper()}: {confidence:.0%}"
        else:
            label = class_name.upper()
        
        # Draw label background
        (label_w, label_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )
        cv2.rectangle(
            annotated, 
            (x, y - label_h - 10), 
            (x + label_w + 10, y), 
            color, 
            -1
        )
        
        # Draw label text
        cv2.putText(
            annotated, 
            label, 
            (x + 5, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.6, 
            (255, 255, 255), 
            2
        )
    
    return annotated


def draw_analysis_result(frame, result):
    """
    Draw full analysis result on frame
    
    Args:
        frame: BGR image
        result: Analysis result dict from analyze_motion_event()
    
    Returns:
        Annotated frame
    """
    # Draw all detections
    all_detections = result["humans"] + result["animals"] + result["other"]
    annotated = draw_detections(frame, all_detections)
    
    # Add status banner at top
    banner_color = (0, 0, 255) if result["should_alarm"] else (0, 255, 0)
    cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 35), banner_color, -1)
    
    # Add status text
    status_text = "⚠️ INTRUDER ALERT!" if result["should_alarm"] else "✓ No Threat"
    cv2.putText(
        annotated,
        status_text,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )
    
    # Add detection counts
    count_text = f"Humans: {len(result['humans'])} | Animals: {len(result['animals'])}"
    cv2.putText(
        annotated,
        count_text,
        (annotated.shape[1] - 250, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )
    
    return annotated


# =============================================================================
# TEST FUNCTION
# =============================================================================
def test_detection():
    """Test the detection module with a sample image or webcam"""
    print("\n" + "=" * 50)
    print("🧪 TESTING HUMAN DETECTION MODULE")
    print("=" * 50)
    
    # Load model
    net = load_model()
    if net is None:
        print("❌ Test failed: Could not load model")
        return False
    
    # Create a test image (black with white rectangle simulating a person)
    test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.rectangle(test_frame, (200, 100), (400, 400), (255, 255, 255), -1)
    
    print("\n📸 Running detection on test frame...")
    result = analyze_motion_event(test_frame, min_confidence=0.3)
    
    print(f"\n📊 Results:")
    print(f"   Humans detected: {len(result['humans'])}")
    print(f"   Animals detected: {len(result['animals'])}")
    print(f"   Should alarm: {result['should_alarm']}")
    print(f"   Description: {result['description']}")
    
    print("\n✅ Detection module test complete!")
    return True


# =============================================================================
# MAIN (for testing)
# =============================================================================
if __name__ == "__main__":
    test_detection()
