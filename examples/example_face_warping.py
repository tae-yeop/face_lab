"""
Example: Face Warping - Cheekbone Adjustment
광대뼈 조정을 위한 얼굴 워핑 예제
"""

import cv2
from core import MediaPipeLandmarkDetector, FaceWarper


def main():
    # 이미지 경로
    image_path = 'data/sample_face.jpg'
    
    # 초기화
    detector = MediaPipeLandmarkDetector()
    warper = FaceWarper(interpolation_function='linear')
    
    # 이미지 로드 및 랜드마크 감지
    image = cv2.imread(image_path)
    if image is None:
        print(f"이미지를 불러올 수 없습니다: {image_path}")
        return
    
    landmarks = detector.detect(image)
    if landmarks is None:
        print("얼굴을 감지하지 못했습니다.")
        return
    
    # 광대뼈 축소 예제
    # 좌측 광대뼈 랜드마크를 안쪽으로 이동
    displacement_map = {
        117: (10, 0),   # 좌측 광대뼈
        116: (8, 0),
        123: (8, 0),
        50: (6, 0),
        346: (-10, 0),  # 우측 광대뼈
        347: (-8, 0),
        280: (-8, 0),
        352: (-6, 0),
    }
    
    # 워핑 적용
    warped = warper.warp_with_displacement(image, landmarks, displacement_map)
    
    # 원본과 비교를 위해 나란히 배치
    import numpy as np
    comparison = np.hstack([image, warped])
    
    # 결과 저장
    cv2.imwrite('data/warped_cheekbone.jpg', warped)
    cv2.imwrite('data/comparison_cheekbone.jpg', comparison)
    
    print("워핑 완료!")
    print("- 워핑 결과: data/warped_cheekbone.jpg")
    print("- 비교 이미지: data/comparison_cheekbone.jpg")


if __name__ == '__main__':
    main()
