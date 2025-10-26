# Face Lab 🧪

얼굴 분석, 조작 및 변환을 위한 종합 도구 모음입니다.

## 📁 프로젝트 구조

```
face_lab/
├── core/                    # 핵심 재사용 가능한 모듈
│   ├── __init__.py
│   ├── landmark_detector.py    # 얼굴 랜드마크 감지 (MediaPipe, Dlib)
│   ├── face_warper.py          # 얼굴 워핑 및 변형
│   └── face_parser.py          # 얼굴 세그멘테이션
│
├── experiments/             # 테스트 및 연습용 코드
│   ├── landmark_mp_test.py     # MediaPipe 랜드마크 테스트
│   ├── landmark_mp_ref.py      # 참조 변환 테스트
│   ├── landmark_mp_angle.py    # 각도 기반 변환
│   ├── landmark_mp_vec.py      # 벡터 기반 변환
│   ├── landmark_test.py        # Dlib 랜드마크 테스트
│   └── test.py                 # 통합 테스트
│
├── examples/                # 실제 사용 예제
│   ├── mp_landmark.py          # MediaPipe 랜드마크 추출 예제
│   └── surgen.py               # 얼굴 수술 시뮬레이션
│
├── notebooks/               # Jupyter 노트북
│   ├── landmark.ipynb
│   ├── landmark_mp.ipynb
│   ├── landmark_dlib.ipynb
│   ├── landmark_chub_test.ipynb
│   ├── landmark_mp_liq.ipynb
│   └── draw_bbox.ipynb
│
├── face_opencv/            # OpenCV 기반 face swap
│   └── (다양한 face swap 구현)
│
├── preprocessing/          # 전처리 도구
│   ├── make_grid.py
│   └── multi_view_syn.py
│
├── utils/                  # 유틸리티 함수
│
├── data/                   # 데이터 폴더
│
├── requirements.txt        # 의존성 목록
└── README.md              # 이 파일
```

## 🚀 시작하기

### 설치

```bash
# 의존성 설치
pip install -r requirements.txt

# Optional: Dlib 설치 (68-landmark detection)
# pip install dlib

# Optional: shape_predictor 모델 다운로드 (Dlib 사용시)
# wget http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
# bunzip2 shape_predictor_68_face_landmarks.dat.bz2
```

## 💡 사용 예제

### 1. 랜드마크 감지 (MediaPipe)

```python
from core import MediaPipeLandmarkDetector
import cv2

# 감지기 초기화
detector = MediaPipeLandmarkDetector()

# 이미지 로드
image = cv2.imread('face.jpg')

# 랜드마크 감지
landmarks = detector.detect(image)

# 시각화
vis_image = detector.visualize(image, landmarks)
cv2.imwrite('output.jpg', vis_image)
```

### 2. 랜드마크 감지 (Dlib - 68 landmarks)

```python
from core import DlibLandmarkDetector
import cv2

# 감지기 초기화
detector = DlibLandmarkDetector('shape_predictor_68_face_landmarks.dat')

# 이미지 로드
image = cv2.imread('face.jpg')

# 랜드마크 감지
landmarks = detector.detect(image)

# 시각화
vis_image = detector.visualize(image, landmarks)
cv2.imwrite('output.jpg', vis_image)
```

### 3. 얼굴 워핑

```python
from core import MediaPipeLandmarkDetector, FaceWarper
import cv2

# 랜드마크 감지
detector = MediaPipeLandmarkDetector()
image = cv2.imread('face.jpg')
landmarks = detector.detect(image)

# 워퍼 초기화
warper = FaceWarper()

# 특정 랜드마크 이동 (예: 광대뼈)
displacement_map = {
    117: (10, -5),  # 랜드마크 117을 (10, -5) 픽셀 이동
    346: (-10, -5), # 랜드마크 346을 (-10, -5) 픽셀 이동
}

# 워핑 적용
warped = warper.warp_with_displacement(image, landmarks, displacement_map)
cv2.imwrite('warped.jpg', warped)
```

### 4. 각도와 스케일 기반 워핑

```python
from core import MediaPipeLandmarkDetector, FaceWarper
import cv2

detector = MediaPipeLandmarkDetector()
warper = FaceWarper()

image = cv2.imread('face.jpg')
landmarks = detector.detect(image)

# 각도와 스케일 지정 (각도는 도 단위)
transform_specs = {
    117: (-80, 100),  # 랜드마크 117: -80도 방향으로 100 픽셀
}

warped = warper.warp_with_angle_scale(image, landmarks, transform_specs)
cv2.imwrite('warped.jpg', warped)
```

## 📚 모듈 설명

### Core Modules

#### `landmark_detector.py`
- **LandmarkDetector**: 추상 베이스 클래스
- **MediaPipeLandmarkDetector**: MediaPipe 기반 (468 landmarks)
- **DlibLandmarkDetector**: Dlib 기반 (68 landmarks)

#### `face_warper.py`
- **FaceWarper**: RBF 보간 기반 얼굴 워핑
  - `warp_with_displacement()`: 직접 변위 벡터 지정
  - `warp_with_angle_scale()`: 각도와 스케일 기반 변환
  - `warp_region()`: 특정 영역 워핑
- **AffineWarper**: Affine 변환 기반 워핑

#### `face_parser.py`
- **FaceParser**: 얼굴 세그멘테이션 (구현 예정)
- **fuse_face_components()**: 얼굴 부위 합성

## 🔬 실험 (Experiments)

`experiments/` 폴더에는 다양한 테스트와 연습 코드가 포함되어 있습니다:

- `landmark_mp_test.py`: 광대뼈 조작 테스트
- `landmark_mp_ref.py`: 참조 공간 변환 테스트
- `landmark_mp_angle.py`: 각도 기반 변환
- `landmark_mp_vec.py`: 벡터 기반 변환

## 📓 Notebooks

Jupyter 노트북들은 `notebooks/` 폴더에서 확인할 수 있습니다.

## 🎯 주요 랜드마크 인덱스 (MediaPipe 468-point)

### 얼굴 윤곽
- Chin: 152
- Temples: 156 (left), 383 (right)

### 광대뼈
- Left: 117, 116, 123, 50, 118, 143, 35, 31, 111, 101, 36, 205
- Right: 346, 347, 280, 352, 345, 261, 265, 372, 340, 330, 266, 425

### 코
- Uppermost: 9
- Middle nostril: 1
- Center: 228

### 눈 (Dlib 68-point)
- Left eye: 36-41
- Right eye: 42-47

## 🛠️ 개발

### 새로운 모듈 추가

핵심 기능을 추가하려면 `core/` 폴더에 모듈을 생성하고 `core/__init__.py`에 import를 추가하세요.

### 테스트

새로운 아이디어를 테스트하려면 `experiments/` 폴더에 스크립트를 추가하세요.

## 📝 TODO

- [ ] FaceParser 실제 모델 통합 (BiSeNet 등)
- [ ] Face swap 기능 모듈화
- [ ] 더 많은 사용 예제 추가
- [ ] 단위 테스트 작성
- [ ] 성능 최적화

## 📄 라이선스

내부 사용

## 🤝 기여

CUBOX 내부 프로젝트

---

**Note**: 이 프로젝트는 얼굴 조작 및 분석 연구를 위한 것입니다. 윤리적으로 사용해주세요.
