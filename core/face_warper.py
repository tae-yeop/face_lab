"""
Face Warping Module
Provides functionality for warping faces based on landmarks
"""

from typing import Tuple, Dict, Optional
import numpy as np
import cv2
import scipy.interpolate
from skimage.transform import AffineTransform


class FaceWarper:
    """Face warping using landmark-based deformation"""
    
    def __init__(self, interpolation_function: str = 'linear'):
        """
        Initialize face warper
        
        Args:
            interpolation_function: RBF interpolation function ('linear', 'cubic', etc.)
        """
        self.interpolation_function = interpolation_function
    
    def warp_with_displacement(self, 
                               image: np.ndarray,
                               landmarks: np.ndarray,
                               displacement_map: Dict[int, Tuple[float, float]]) -> np.ndarray:
        """
        Warp face using displacement vectors for specific landmarks
        
        Args:
            image: Input image
            landmarks: Facial landmarks array
            displacement_map: Dict mapping landmark indices to (dx, dy) displacement
            
        Returns:
            Warped image
        """
        height, width = image.shape[:2]
        
        # Create offset array
        offsets = np.zeros((len(landmarks), 2))
        for idx, (dx, dy) in displacement_map.items():
            if idx < len(landmarks):
                offsets[idx] = [dx, dy]
        
        # Calculate new landmark positions
        new_landmarks = landmarks + offsets
        
        # Interpolate displacement field using RBF
        rbf_x = scipy.interpolate.Rbf(
            new_landmarks[:, 0], new_landmarks[:, 1], -offsets[:, 0],
            function=self.interpolation_function
        )
        rbf_y = scipy.interpolate.Rbf(
            new_landmarks[:, 0], new_landmarks[:, 1], -offsets[:, 1],
            function=self.interpolation_function
        )
        
        # Create meshgrid
        x_grid, y_grid = np.meshgrid(range(width), range(height))
        x_grid_r, y_grid_r = x_grid.ravel(), y_grid.ravel()
        
        # Calculate displacement for all pixels
        delta_x = rbf_x(x_grid_r, y_grid_r).reshape(height, width)
        delta_y = rbf_y(x_grid_r, y_grid_r).reshape(height, width)
        
        # Create transformation maps
        map_x = (delta_x + x_grid).astype(np.float32)
        map_y = (delta_y + y_grid).astype(np.float32)
        
        # Apply warping
        warped = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR)
        
        return warped
    
    def warp_with_angle_scale(self,
                              image: np.ndarray,
                              landmarks: np.ndarray,
                              transform_specs: Dict[int, Tuple[float, float]],
                              reference_transform: Optional[AffineTransform] = None) -> np.ndarray:
        """
        Warp face using angle and scale specifications
        
        Args:
            image: Input image
            landmarks: Facial landmarks array
            transform_specs: Dict mapping landmark index to (angle_degrees, scale)
            reference_transform: Optional reference space transformation
            
        Returns:
            Warped image
        """
        height, width = image.shape[:2]
        
        # Use identity transform if none provided
        if reference_transform is None:
            reference_transform = AffineTransform()
        
        # Transform landmarks to reference space
        ref_points = reference_transform(landmarks)
        
        # Calculate offsets
        offsets = np.zeros((len(landmarks), 2))
        
        for idx, (angle, scale) in transform_specs.items():
            if idx >= len(landmarks):
                continue
            
            # Calculate shift in reference space
            ref_shift = np.array([[
                np.cos(np.radians(angle)),
                np.sin(np.radians(angle))
            ]]) * scale
            
            # Transform back to input space
            new_point = reference_transform.inverse(ref_points[idx] + ref_shift)[0]
            shift = new_point - landmarks[idx]
            
            offsets[idx] = shift
        
        # Apply warping using displacement
        displacement_map = {i: tuple(offsets[i]) for i in range(len(offsets)) 
                          if not np.allclose(offsets[i], 0)}
        
        return self.warp_with_displacement(image, landmarks, displacement_map)
    
    def warp_region(self,
                   image: np.ndarray,
                   landmarks: np.ndarray,
                   source_indices: list,
                   target_indices: list,
                   effect_radius: float = 50.0,
                   scale_factor: float = 0.5) -> np.ndarray:
        """
        Warp specific facial regions
        
        Args:
            image: Input image
            landmarks: Facial landmarks array
            source_indices: Indices of source landmarks
            target_indices: Indices of target landmarks
            effect_radius: Radius of warping effect
            scale_factor: Strength of warping effect
            
        Returns:
            Warped image
        """
        height, width = image.shape[:2]
        
        # Create displacement maps
        x_displacement, y_displacement = np.meshgrid(
            np.arange(width), np.arange(height), indexing='xy'
        )
        x_displacement = x_displacement.astype(np.float32)
        y_displacement = y_displacement.astype(np.float32)
        
        # Apply displacement for each landmark pair
        for source_idx, target_idx in zip(source_indices, target_indices):
            if source_idx >= len(landmarks) or target_idx >= len(landmarks):
                continue
            
            source_point = landmarks[source_idx]
            target_point = landmarks[target_idx]
            displacement_vector = target_point - source_point
            
            # Apply radial basis function for smooth displacement
            for y in range(height):
                for x in range(width):
                    distance = np.sqrt(
                        (x - source_point[0])**2 + (y - source_point[1])**2
                    )
                    
                    if distance < effect_radius:
                        # Smooth falloff
                        weight = scale_factor * (1 - distance / effect_radius)
                        displacement = displacement_vector * weight
                        x_displacement[y, x] += displacement[0]
                        y_displacement[y, x] += displacement[1]
        
        # Apply warping
        warped = cv2.remap(image, x_displacement, y_displacement, cv2.INTER_LINEAR)
        
        return warped


class AffineWarper:
    """Affine transformation-based face warping"""
    
    @staticmethod
    def get_transform_matrix(source_points: np.ndarray, 
                            target_points: np.ndarray) -> np.ndarray:
        """
        Calculate affine transformation matrix
        
        Args:
            source_points: Source landmark points
            target_points: Target landmark points
            
        Returns:
            2x3 transformation matrix
        """
        M = cv2.estimateAffinePartial2D(
            np.array(source_points, dtype=np.float32),
            np.array(target_points, dtype=np.float32)
        )[0]
        
        return M
    
    @staticmethod
    def warp_image(image: np.ndarray, 
                   transform_matrix: np.ndarray,
                   output_shape: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """
        Apply affine transformation to image
        
        Args:
            image: Input image
            transform_matrix: 2x3 affine transformation matrix
            output_shape: Output image shape (width, height), defaults to input shape
            
        Returns:
            Transformed image
        """
        if output_shape is None:
            output_shape = (image.shape[1], image.shape[0])
        
        warped = cv2.warpAffine(
            image, transform_matrix, output_shape,
            flags=cv2.INTER_CUBIC
        )
        
        return warped
