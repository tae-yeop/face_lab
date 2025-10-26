# Face Lab - 프로젝트 구조 요약

## 📊 리팩토링 완료!

### 변경 사항

#### ✅ 새로운 폴더 구조
```
face_lab/
├── core/                       # 핵심 모듈 (NEW!)
│   ├── __init__.py
│   ├── landmark_detector.py    # 랜드마크 감지 (MediaPipe, Dlib)
│   ├── face_warper.py          # 얼굴 워핑 기능
│   └── face_parser.py          # 얼굴 파싱
│
├── experiments/                # 테스트/연습 코드 (MOVED!)
│   ├── README.md
│   ├── landmark_mp_test.py
│   ├── landmark_mp_ref.py
│   ├── landmark_mp_angle.py
│   ├── landmark_mp_vec.py
│   ├── landmark_test.py
│   └── test.py
│
├── examples/                   # 실제 사용 예제 (NEW!)
│   ├── example_landmark_detection.py
│   ├── example_face_warping.py
│   ├── example_angle_warping.py
│   ├── example_region_warping.py
│   ├── mp_landmark.py
│   └── surgen.py
│
├── notebooks/                  # Jupyter 노트북 (ORGANIZED!)
│   ├── landmark.ipynb
│   ├── landmark_mp.ipynb
│   ├── landmark_dlib.ipynb
│   ├── landmark_chub_test.ipynb
│   ├── landmark_mp_liq.ipynb
│   └── draw_bbox.ipynb
│
├── utils/                      # 유틸리티 (NEW!)
│   ├── __init__.py
│   └── image_utils.py
│
├── face_opencv/               # 기존 face swap (유지)
├── preprocessing/             # 전처리 도구 (유지)
├── data/                      # 데이터 폴더 (NEW!)
│   └── .gitkeep
│
├── requirements.txt           # 의존성 (NEW!)
├── .gitignore                # Git 설정 (NEW!)
├── run_examples.sh           # 예제 실행 스크립트 (NEW!)
└── README.md                 # 상세 문서 (UPDATED!)
```

### 🎯 주요 개선사항

1. **모듈화된 코어 기능**
   - `landmark_detector.py`: 통합된 랜드마크 감지 인터페이스
   - `face_warper.py`: 다양한 워핑 알고리즘
   - `face_parser.py`: 얼굴 세그멘테이션 기능

2. **명확한 폴더 분리**
   - `core/`: 재사용 가능한 핵심 기능
   - `experiments/`: 테스트 및 연습 코드
   - `examples/`: 깔끔한 사용 예제
   - `notebooks/`: Jupyter 노트북 정리

3. **유틸리티 함수**
   - 마스크 생성, 블렌딩, 크롭 등 공통 기능
   - 랜드마크 그룹 정의

4. **문서화**
   - 상세한 README.md
   - 각 모듈별 docstring
   - 실행 가능한 예제 코드

### 🚀 사용 방법

#### 설치
```bash
cd /home/tyk/face_lab
pip install -r requirements.txt
```

#### 예제 실행
```bash
# 개별 예제 실행
python examples/example_landmark_detection.py

# 모든 예제 한번에 실행
./run_examples.sh
```

#### 코어 모듈 사용
```python
from core import MediaPipeLandmarkDetector, FaceWarper
import cv2

# 감지기와 워퍼 초기화
detector = MediaPipeLandmarkDetector()
warper = FaceWarper()

# 이미지 처리
image = cv2.imread('face.jpg')
landmarks = detector.detect(image)
warped = warper.warp_with_displacement(image, landmarks, displacement_map)
```

### 📝 다음 단계

1. **코어 기능 확장**
   - FaceParser 실제 모델 통합
   - Face swap 기능 모듈화

2. **테스트 작성**
   - 단위 테스트 추가
   - 통합 테스트 작성

3. **성능 최적화**
   - NumPy 벡터화
   - GPU 가속 (선택적)

4. **문서 보강**
   - API 문서 생성
   - 튜토리얼 추가

### 🎨 장점

- ✨ **깔끔한 구조**: 목적별로 명확히 분리
- 🔧 **재사용성**: 모듈화된 코어 기능
- 📚 **학습 친화적**: 예제와 실험 코드 분리
- 🚀 **확장 가능**: 새로운 기능 추가 용이
- 📖 **잘 문서화**: 상세한 설명과 예제

---

**리팩토링 완료 일자**: 2025-10-26
**작업자**: GitHub Copilot
