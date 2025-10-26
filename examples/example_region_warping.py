"""
Example: Region-based Face Warping
특정 영역을 대상으로 하는 얼굴 워핑 예제
"""

import cv2
from core import MediaPipeLandmarkDetector, FaceWarper


def main():
    # 이미지 경로
    image_path = 'data/sample_face.jpg'
    
    # 초기화
    detector = MediaPipeLandmarkDetector()
    warper = FaceWarper()
    
    # 이미지 로드
    image = cv2.imread(image_path)
    if image is None:
        print(f"이미지를 불러올 수 없습니다: {image_path}")
        return
    
    # 랜드마크 감지
    landmarks = detector.detect(image)
    if landmarks is None:
        print("얼굴을 감지하지 못했습니다.")
        return
    
    # 광대뼈 영역 랜드마크
    left_cheekbone = [117, 116, 123, 50, 118]
    right_cheekbone = [346, 347, 280, 352, 345]
    
    # 타겟 랜드마크 (얼굴 중심 쪽)
    target_left = [228] * len(left_cheekbone)  # 코 중심
    target_right = [228] * len(right_cheekbone)
    
    # 좌측 광대뼈 워핑
    warped = warper.warp_region(
        image, 
        landmarks,
        source_indices=left_cheekbone,
        target_indices=target_left,
        effect_radius=80.0,
        scale_factor=0.3
    )
    
    # 우측 광대뼈 워핑
    warped = warper.warp_region(
        warped,
        landmarks,
        source_indices=right_cheekbone,
        target_indices=target_right,
        effect_radius=80.0,
        scale_factor=0.3
    )
    
    # 결과 저장
    cv2.imwrite('data/warped_region.jpg', warped)
    print("영역 기반 워핑 완료: data/warped_region.jpg")
    
    # 원본과 비교
    import numpy as np
    comparison = np.hstack([image, warped])
    cv2.imwrite('data/comparison_region.jpg', comparison)
    print("비교 이미지 저장: data/comparison_region.jpg")


if __name__ == '__main__':
    main()
