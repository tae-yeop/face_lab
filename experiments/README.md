# Experiments 폴더

이 폴더에는 다양한 테스트와 연습 코드가 포함되어 있습니다.

## 파일 설명

### landmark_mp_test.py
- MediaPipe를 사용한 광대뼈 조작 테스트
- RBF 보간을 사용한 이미지 워핑 실험
- 특정 랜드마크를 타겟 위치로 이동

### landmark_mp_ref.py
- 참조 공간(reference space) 변환 테스트
- AffineTransform을 사용한 좌표계 변환
- 각도와 스케일을 기반으로 한 랜드마크 이동

### landmark_mp_angle.py
- 각도 기반 얼굴 변형 테스트
- 광대뼈 영역 조정 실험
- 여러 랜드마크에 대한 동시 변환

### landmark_mp_vec.py
- 벡터 기반 변위를 사용한 워핑
- 역거리 가중치(Inverse Distance Weighting) 테스트
- 픽셀 단위 변위 필드 생성

### landmark_test.py
- Dlib를 사용한 68 랜드마크 감지
- 눈 영역 추출 및 변환
- Affine 변환을 통한 얼굴 부위 이식

### test.py
- 얼굴 파싱(face parsing) 테스트
- 얼굴 부위 합성 실험
- FaceSimSwap 모델 통합 테스트

## 사용법

이 파일들은 실험 및 학습 목적으로 작성되었습니다. 
실제 사용을 위해서는 `examples/` 폴더의 정리된 예제를 참고하세요.

각 파일은 독립적으로 실행 가능하지만, 일부는 특정 이미지 경로나 모델 파일이 필요할 수 있습니다.

```bash
# 실행 예시
cd /home/tyk/face_lab
python experiments/landmark_mp_test.py
```

## 주의사항

- 하드코딩된 이미지 경로가 포함되어 있을 수 있습니다
- 일부 코드는 주석 처리된 실험적 기능을 포함합니다
- 프로덕션 사용을 위해서는 리팩토링이 필요합니다
