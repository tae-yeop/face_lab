"""
Facial Landmark Detection Module
Provides unified interface for different landmark detection methods
"""

from abc import ABC, abstractmethod
from typing import List, Tuple, Optional
import numpy as np
import cv2


class LandmarkDetector(ABC):
    """Base class for facial landmark detection"""
    
    @abstractmethod
    def detect(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Detect facial landmarks in an image
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Array of landmarks [(x, y), ...] or None if no face detected
        """
        pass
    
    @abstractmethod
    def visualize(self, image: np.ndarray, landmarks: np.ndarray, 
                  indices: Optional[List[int]] = None) -> np.ndarray:
        """
        Visualize landmarks on image
        
        Args:
            image: Input image
            landmarks: Detected landmarks
            indices: Specific landmark indices to visualize (None for all)
            
        Returns:
            Image with landmarks drawn
        """
        pass


class MediaPipeLandmarkDetector(LandmarkDetector):
    """MediaPipe-based facial landmark detector (468 landmarks)"""
    
    def __init__(self, static_image_mode: bool = True, 
                 max_num_faces: int = 1,
                 min_detection_confidence: float = 0.5,
                 refine_landmarks: bool = True):
        """
        Initialize MediaPipe Face Mesh detector
        
        Args:
            static_image_mode: Whether to treat input as static images
            max_num_faces: Maximum number of faces to detect
            min_detection_confidence: Minimum confidence threshold
            refine_landmarks: Whether to refine landmarks around eyes and lips
        """
        import mediapipe as mp
        
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=static_image_mode,
            max_num_faces=max_num_faces,
            min_detection_confidence=min_detection_confidence,
            refine_landmarks=refine_landmarks
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
    def detect(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Detect facial landmarks using MediaPipe
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Landmarks as numpy array of shape (468, 2) or None
        """
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(image_rgb)
        
        if not results.multi_face_landmarks:
            return None
        
        # Get first face landmarks
        face_landmarks = results.multi_face_landmarks[0]
        height, width = image.shape[:2]
        
        # Convert normalized coordinates to pixel coordinates
        landmarks = np.array([
            (lm.x * width, lm.y * height) 
            for lm in face_landmarks.landmark
        ])
        
        return landmarks
    
    def visualize(self, image: np.ndarray, landmarks: np.ndarray,
                  indices: Optional[List[int]] = None) -> np.ndarray:
        """
        Visualize landmarks on image
        
        Args:
            image: Input image
            landmarks: Detected landmarks
            indices: Specific landmark indices to visualize
            
        Returns:
            Image with landmarks drawn
        """
        vis_image = image.copy()
        
        if indices is None:
            indices = range(len(landmarks))
        
        for idx in indices:
            if idx < len(landmarks):
                x, y = landmarks[idx].astype(int)
                cv2.circle(vis_image, (x, y), 2, (0, 255, 0), -1)
                cv2.putText(vis_image, str(idx), (x, y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        
        return vis_image


class DlibLandmarkDetector(LandmarkDetector):
    """Dlib-based facial landmark detector (68 landmarks)"""
    
    def __init__(self, predictor_path: str = "shape_predictor_68_face_landmarks.dat"):
        """
        Initialize Dlib detector
        
        Args:
            predictor_path: Path to dlib's shape predictor model
        """
        import dlib
        
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(predictor_path)
    
    def detect(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Detect facial landmarks using Dlib
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Landmarks as numpy array of shape (68, 2) or None
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.detector(gray)
        
        if len(faces) == 0:
            return None
        
        # Use first detected face
        face = faces[0]
        landmarks = self.predictor(gray, face)
        
        # Convert to numpy array
        landmarks_array = np.array([
            (landmarks.part(i).x, landmarks.part(i).y)
            for i in range(68)
        ])
        
        return landmarks_array
    
    def visualize(self, image: np.ndarray, landmarks: np.ndarray,
                  indices: Optional[List[int]] = None) -> np.ndarray:
        """
        Visualize landmarks on image
        
        Args:
            image: Input image
            landmarks: Detected landmarks
            indices: Specific landmark indices to visualize
            
        Returns:
            Image with landmarks drawn
        """
        vis_image = image.copy()
        
        if indices is None:
            indices = range(len(landmarks))
        
        for idx in indices:
            if idx < len(landmarks):
                x, y = landmarks[idx].astype(int)
                cv2.circle(vis_image, (x, y), 3, (0, 255, 0), -1)
                cv2.putText(vis_image, str(idx), (x, y + 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        
        return vis_image
