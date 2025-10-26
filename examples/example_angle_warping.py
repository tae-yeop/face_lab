"""
Example: Angle-based Face Warping
각도 기반 얼굴 워핑 예제 - 특정 방향으로 랜드마크 이동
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
    
    # 각도와 스케일로 변환 지정
    # 형식: {landmark_index: (angle_degrees, scale_pixels)}
    transform_specs = {
        117: (-80, 100),   # 117번 랜드마크를 -80도 방향으로 100픽셀
        346: (80, 100),    # 346번 랜드마크를 80도 방향으로 100픽셀
    }
    
    # 워핑 적용
    warped = warper.warp_with_angle_scale(image, landmarks, transform_specs)
    
    # 결과 저장
    cv2.imwrite('data/warped_angle.jpg', warped)
    print("각도 기반 워핑 완료: data/warped_angle.jpg")


if __name__ == '__main__':
    main()
