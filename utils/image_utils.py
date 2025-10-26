"""
Utility Functions for Face Lab
얼굴 처리를 위한 유틸리티 함수들
"""

import cv2
import numpy as np
from typing import Tuple, Optional


def create_mask(image: np.ndarray, landmarks: np.ndarray, 
                indices: list) -> np.ndarray:
    """
    Create a binary mask from landmarks
    
    Args:
        image: Input image
        landmarks: Facial landmarks
        indices: Landmark indices to use for mask
        
    Returns:
        Binary mask
    """
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    points = np.array([landmarks[i] for i in indices], dtype=np.int32)
    cv2.fillPoly(mask, [points], 255)
    return mask


def apply_gaussian_blur(mask: np.ndarray, kernel_size: int = 15) -> np.ndarray:
    """
    Apply Gaussian blur to smooth mask edges
    
    Args:
        mask: Input mask
        kernel_size: Kernel size (must be odd)
        
    Returns:
        Blurred mask
    """
    if kernel_size % 2 == 0:
        kernel_size += 1
    return cv2.GaussianBlur(mask, (kernel_size, kernel_size), 0)


def blend_images(foreground: np.ndarray, background: np.ndarray, 
                 mask: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """
    Blend two images using a mask
    
    Args:
        foreground: Foreground image
        background: Background image
        mask: Blending mask (0-255)
        alpha: Blending strength (0.0-1.0)
        
    Returns:
        Blended image
    """
    # Normalize mask to 0-1
    mask_normalized = (mask / 255.0 * alpha).astype(np.float32)
    
    # Expand mask to match image channels
    if len(mask_normalized.shape) == 2:
        mask_normalized = mask_normalized[:, :, np.newaxis]
    
    # Blend
    blended = (foreground * mask_normalized + 
               background * (1 - mask_normalized)).astype(np.uint8)
    
    return blended


def resize_keep_aspect(image: np.ndarray, target_size: int, 
                      dimension: str = 'width') -> Tuple[np.ndarray, float]:
    """
    Resize image keeping aspect ratio
    
    Args:
        image: Input image
        target_size: Target size for specified dimension
        dimension: 'width' or 'height'
        
    Returns:
        Tuple of (resized_image, scale_factor)
    """
    height, width = image.shape[:2]
    
    if dimension == 'width':
        scale = target_size / width
        new_width = target_size
        new_height = int(height * scale)
    else:  # height
        scale = target_size / height
        new_height = target_size
        new_width = int(width * scale)
    
    resized = cv2.resize(image, (new_width, new_height), 
                        interpolation=cv2.INTER_AREA)
    
    return resized, scale


def crop_face_region(image: np.ndarray, landmarks: np.ndarray,
                    padding: float = 0.2) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    Crop face region with padding
    
    Args:
        image: Input image
        landmarks: Facial landmarks
        padding: Padding ratio (0.0-1.0)
        
    Returns:
        Tuple of (cropped_image, (x, y, w, h))
    """
    # Get bounding box
    x_min = int(np.min(landmarks[:, 0]))
    x_max = int(np.max(landmarks[:, 0]))
    y_min = int(np.min(landmarks[:, 1]))
    y_max = int(np.max(landmarks[:, 1]))
    
    width = x_max - x_min
    height = y_max - y_min
    
    # Add padding
    pad_x = int(width * padding)
    pad_y = int(height * padding)
    
    x_min = max(0, x_min - pad_x)
    x_max = min(image.shape[1], x_max + pad_x)
    y_min = max(0, y_min - pad_y)
    y_max = min(image.shape[0], y_max + pad_y)
    
    # Crop
    cropped = image[y_min:y_max, x_min:x_max]
    
    return cropped, (x_min, y_min, x_max - x_min, y_max - y_min)


def visualize_side_by_side(images: list, titles: Optional[list] = None,
                           output_path: Optional[str] = None) -> np.ndarray:
    """
    Visualize multiple images side by side
    
    Args:
        images: List of images
        titles: Optional list of titles
        output_path: Optional path to save result
        
    Returns:
        Combined image
    """
    # Resize all images to same height
    max_height = max(img.shape[0] for img in images)
    resized_images = []
    
    for img in images:
        if img.shape[0] != max_height:
            scale = max_height / img.shape[0]
            new_width = int(img.shape[1] * scale)
            resized = cv2.resize(img, (new_width, max_height))
            resized_images.append(resized)
        else:
            resized_images.append(img)
    
    # Concatenate horizontally
    combined = np.hstack(resized_images)
    
    # Add titles if provided
    if titles:
        combined = combined.copy()
        x_offset = 0
        for i, (img, title) in enumerate(zip(resized_images, titles)):
            cv2.putText(combined, title, (x_offset + 10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            x_offset += img.shape[1]
    
    # Save if path provided
    if output_path:
        cv2.imwrite(output_path, combined)
    
    return combined


def get_landmark_groups():
    """
    Get predefined landmark groups for MediaPipe 468-point model
    
    Returns:
        Dictionary of landmark groups
    """
    return {
        'left_cheekbone': [117, 116, 123, 50, 118, 143, 35, 31, 111, 101, 36, 205],
        'right_cheekbone': [346, 347, 280, 352, 345, 261, 265, 372, 340, 330, 266, 425],
        'nose_center': [228],
        'chin': [152],
        'left_temple': [156],
        'right_temple': [383],
        'nose_top': [9],
        'nose_middle': [1],
    }


def get_dlib_landmark_groups():
    """
    Get predefined landmark groups for Dlib 68-point model
    
    Returns:
        Dictionary of landmark groups
    """
    return {
        'left_eye': list(range(36, 42)),
        'right_eye': list(range(42, 48)),
        'left_eyebrow': list(range(17, 22)),
        'right_eyebrow': list(range(22, 27)),
        'nose': list(range(27, 36)),
        'mouth_outer': list(range(48, 60)),
        'mouth_inner': list(range(60, 68)),
        'jaw': list(range(0, 17)),
    }
