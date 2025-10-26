#!/bin/bash

# Face Lab - 모든 예제 실행 스크립트

echo "======================================"
echo "Face Lab Examples Runner"
echo "======================================"
echo ""

# 샘플 이미지 확인
if [ ! -f "data/sample_face.jpg" ]; then
    echo "⚠️  경고: data/sample_face.jpg 파일이 없습니다."
    echo "테스트를 위해 샘플 얼굴 이미지를 data/ 폴더에 추가해주세요."
    echo ""
fi

# 1. 랜드마크 감지
echo "1️⃣  랜드마크 감지 예제 실행..."
python examples/example_landmark_detection.py
echo "✅ 완료"
echo ""

# 2. 얼굴 워핑 (광대뼈)
echo "2️⃣  얼굴 워핑 (광대뼈 조정) 예제 실행..."
python examples/example_face_warping.py
echo "✅ 완료"
echo ""

# 3. 각도 기반 워핑
echo "3️⃣  각도 기반 워핑 예제 실행..."
python examples/example_angle_warping.py
echo "✅ 완료"
echo ""

# 4. 영역 기반 워핑
echo "4️⃣  영역 기반 워핑 예제 실행..."
python examples/example_region_warping.py
echo "✅ 완료"
echo ""

echo "======================================"
echo "모든 예제 실행 완료!"
echo "결과는 data/ 폴더에서 확인하세요."
echo "======================================"
