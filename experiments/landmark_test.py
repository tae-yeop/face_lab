import cv2
import dlib
import numpy as np

def get_landmarks(image, detector, predictor):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)
    for face in faces:
        landmarks = predictor(gray, face)
        landmarks_points = []
        for n in range(0, 68):
            x = landmarks.part(n).x
            y = landmarks.part(n).y
            landmarks_points.append((x, y))
        return landmarks_points
    return []

source_image = cv2.imread("/purestorage/project/tyk/3_CUProjects/FacePuzzleAI_Backend/samples/source01.jpg")
target_image = cv2.imread("/purestorage/project/tyk/3_CUProjects/FacePuzzleAI_Backend/samples/target00.jpg")

detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

source_landmarks = get_landmarks(source_image, detector, predictor)
target_landmarks = get_landmarks(target_image, detector, predictor)

print("source_landmarks", source_landmarks)
print("target_landmarks", target_landmarks)


def get_largest_components(mask, num_components=2):
    # 연결된 구성 요소 분석
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    # 가장 큰 구성 요소의 인덱스를 얻기 (배경 제외)
    largest_components = np.argsort(-stats[1:, cv2.CC_STAT_AREA])[:num_components] + 1
    # 가장 큰 구성 요소만 포함하는 새로운 마스크 생성
    new_mask = np.zeros_like(mask)
    for i in largest_components:
        new_mask[labels == i] = 255
    return new_mask


def transform_points(points, M):
    points = np.float32(points).reshape(-1, 1, 2)
    transformed = cv2.transform(points, M)
    return transformed.reshape(-1, 2)

def get_face_mask(image, landmarks):
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    points = np.array(landmarks, dtype=np.int32)
    cv2.fillPoly(mask, [points], (255))
    mask = get_largest_components(mask)
    return mask

def get_eye_mask(image, landmarks, left_eye_indices, right_eye_indices, dilation_pixels=20):
    # 이미지와 같은 크기의 마스크 초기화
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    
    # 왼쪽 눈의 랜드마크로 마스크 생성
    left_eye_pts = np.array([landmarks[i] for i in left_eye_indices], dtype=np.int32)
    cv2.fillPoly(mask, [left_eye_pts], 255)
    
    # 오른쪽 눈의 랜드마크로 마스크 생성
    right_eye_pts = np.array([landmarks[i] for i in right_eye_indices], dtype=np.int32)
    cv2.fillPoly(mask, [right_eye_pts], 255)

    # 마스크 팽창을 위한 커널 정의
    kernel = np.ones((dilation_pixels, dilation_pixels), np.uint8)

    # 마스크 팽창
    dilated_mask = cv2.dilate(mask, kernel, iterations=1)

    
    return dilated_mask

# Affine 변환을 위한 함수
def get_affine_transform_matrix(source_points, target_points):
    M = cv2.estimateAffinePartial2D(np.array(source_points), np.array(target_points))[0]
    return M

def extract_face_feature(image, landmarks, feature_indices):
    mask = get_face_mask(image, [landmarks[i] for i in feature_indices])
    return cv2.bitwise_and(image, image, mask=mask), mask

# 그리고 extract_face_feature 함수에서는 get_face_mask를 호출할 때 왼쪽 눈과 오른쪽 눈의 인덱스를 별도로 전달해야 합니다.
def extract_eye_feature(image, landmarks, left_eye_indices, right_eye_indices):
    # 랜드마크를 기반으로 마스크 생성
    mask = get_eye_mask(image, landmarks, left_eye_indices, right_eye_indices)
    # 이미지와 마스크를 이용하여 특징 추출
    feature_image = cv2.bitwise_and(image, image, mask=mask)
    return feature_image, mask


def expand_landmarks(landmarks, eye_indices, expansion_ratio=100):
    # 중심점 계산
    eye_center = np.mean([landmarks[i] for i in eye_indices], axis=0)
    expanded_landmarks = []
    for i in eye_indices:
        # 각 랜드마크로부터 중심점까지의 벡터를 계산
        vector = landmarks[i] - eye_center
        # 벡터를 확장하고, 중심점에 다시 더함
        expanded_landmark = eye_center + vector * (1 + expansion_ratio)
        expanded_landmarks.append(expanded_landmark.astype(int))
    return expanded_landmarks


# 눈 랜드마크 인덱스 (dlib 68개 랜드마크 기준)
EYE_INDICES = list(range(36, 42)) + list(range(42, 48))
left_eye_indices = list(range(36, 42))  # 왼쪽 눈 인덱스
right_eye_indices = list(range(42, 48)) # 오른쪽 눈 인덱스


# 랜드마크 추출, 변환, 병합 로직
source_landmarks = get_landmarks(source_image, detector, predictor)
target_landmarks = get_landmarks(target_image, detector, predictor)

# 소스 이미지에서 눈 부위 추출
# source_eye_image, source_eye_mask = extract_face_feature(source_image, source_landmarks, EYE_INDICES)

source_eye_image, source_eye_mask = extract_eye_feature(source_image, source_landmarks, left_eye_indices, right_eye_indices)

# 원본 이미지에서 눈을 뜯어냄
cv2.imwrite('extracted_eye2.jpg', source_eye_image) 
cv2.imwrite('eye_mask2.jpg', source_eye_mask)

# target landmark expansion
expanded_source_landmarks = expand_landmarks(source_landmarks, EYE_INDICES)
expanded_target_landmarks = expand_landmarks(target_landmarks, EYE_INDICES)

print('expanded_source_landmarks', expanded_source_landmarks)
print('expanded_target_landmarks', expanded_target_landmarks)
# Affine 변환 매트릭스 계산
transformation_matrix = get_affine_transform_matrix([source_landmarks[i] for i in EYE_INDICES], [target_landmarks[i] for i in EYE_INDICES])
# transformation_matrix = get_affine_transform_matrix(expanded_source_landmarks, expanded_target_landmarks)


# 소스 눈 이미지를 타겟 눈 위치로 변환
# Affine 변환은 이동(translation), 회전(rotation), 크기 조정(scaling), 그리고 기울기(shearing)와 같은 선형 변환과 함께 한 점에서의 이동을 포함할 수 있는 변환
transformed_eye = cv2.warpAffine(source_eye_image, transformation_matrix, (target_image.shape[1], target_image.shape[0]), flags=cv2.INTER_CUBIC)
transformed_mask = cv2.warpAffine(source_eye_mask, transformation_matrix, (target_image.shape[1], target_image.shape[0]), flags=cv2.INTER_CUBIC)

def apply_mask_blur(mask, kernel_size=15):
    """ 마스크에 가우시안 블러 적용 """
    return cv2.GaussianBlur(mask, (kernel_size, kernel_size), 0)

# transformed_mask = apply_mask_blur(transformed_mask)

# 뜯어낸 눈을 타겟 이미지 위치에 붙히도록 함 (크기가 타겟 이미지 크기임)
cv2.imwrite('transformed_eye2.jpg', transformed_eye)
cv2.imwrite('transformed_mask2.jpg', transformed_mask)

# 변환된 눈 이미지를 타겟 이미지에 병합
# target_face = cv2.bitwise_and(target_image, target_image, mask=255 - transformed_mask)
target_face = target_image * (255 - transformed_mask)[:, :, None] // 255
cv2.imwrite('target_face2.jpg', target_face) # 눈 제거
# inverse_mask = cv2.bitwise_not(transformed_mask)
# target_face = cv2.bitwise_and(target_image, target_image, mask=inverse_mask)

def blend_images(image1, image2, mask):
    """ 두 이미지를 마스크를 사용하여 블렌딩 """
    weighted_sum = cv2.addWeighted(image1, 1, image2, 1, 0)
    return cv2.bitwise_and(weighted_sum, weighted_sum, mask=mask)

# result_image = cv2.add(target_image, transformed_eye)
# result_image = blend_images(target_face, transformed_eye, transformed_mask)
# result_image = target_face.paste(transformed_eye,(0,0)) 
result_image = target_face + (transformed_eye * transformed_mask[:, :, None] // 255)

# 결과 이미지 저장 또는 표시
cv2.imwrite("result6.jpg", result_image)