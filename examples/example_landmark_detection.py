"""
Example: Basic Landmark Detection with MediaPipe
MediaPipe를 사용한 기본 랜드마크 감지 예제
"""

import cv2
from core import MediaPipeLandmarkDetector


def main():
    # 이미지 경로 설정
    image_path = 'data/sample_face.jpg'  # 실제 이미지 경로로 변경하세요
    
    # 감지기 초기화
    detector = MediaPipeLandmarkDetector(
        static_image_mode=True,
        max_num_faces=1,
        min_detection_confidence=0.5,
        refine_landmarks=True
    )
    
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
    
    print(f"감지된 랜드마크 수: {len(landmarks)}")
    
    # 특정 랜드마크만 시각화 (광대뼈 영역)
    cheekbone_indices = [117, 116, 123, 50, 118, 346, 347, 280, 352, 345]
    vis_image = detector.visualize(image, landmarks, indices=cheekbone_indices)
    
    # 결과 저장
    output_path = 'data/output_landmarks.jpg'
    cv2.imwrite(output_path, vis_image)
    print(f"결과 저장: {output_path}")
    
    # 모든 랜드마크 시각화
    vis_all = detector.visualize(image, landmarks)
    cv2.imwrite('data/output_landmarks_all.jpg', vis_all)
    print("모든 랜드마크 저장: data/output_landmarks_all.jpg")


if __name__ == '__main__':
    main()
