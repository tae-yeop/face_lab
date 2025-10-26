import cv2
import numpy as np
import mediapipe as mp

# def get_landmarks(img, part_indices):
#     # MediaPipe FaceMesh 설정
#     mp_face_mesh = mp.solutions.face_mesh
#     face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, min_detection_confidence=0.5)
#     results = face_mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

#     # 눈 랜드마크 추출
#     part_landmarks = []
#     if results.multi_face_landmarks:
#         for face_landmarks in results.multi_face_landmarks:
#             for idx, mp_idx in enumerate(part_indices):
#                 lm = face_landmarks.landmark
#                 part_landmarks.append((int(lm[mp_idx].x * img.shape[1]), int(lm[mp_idx].y * img.shape[0])))
#             # landmarks = [(int(lm.x * img.shape[1]), int(lm.y * img.shape[0])) for lm in face_landmarks.landmark]
#             # eye_landmarks = np.array([landmarks[i] for i in eye_indices], dtype=np.int32)
#             return part_landmarks
#     return None


def get_landmarks_mp_68(img):
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, min_detection_confidence=0.5)# , refine_landmarks=True)
    height, width, _ = img.shape
    results = face_mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    landmark_points_68 = [162,234,93,58,172,136,149,148,152,377,378,365,397,288,323,454,389,71,63,105,66,107,336,
                  296,334,293,301,168,197,5,4,75,97,2,326,305,33,160,158,133,153,144,362,385,387,263,373,
                  380,61,39,37,0,267,269,291,405,314,17,84,181,78,82,13,312,308,317,14,87]
    
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            landmarks = np.zeros((68, 2))
            for idx, mp_idx in enumerate(landmark_points_68):
                lm = face_landmarks.landmark[mp_idx]
                landmarks[idx] = np.array([(lm.x * width, lm.y * height) ]).astype(np.int32)    
    else:
        raise ValueError("No landmarks detected.")

    return landmarks

def modified_liquify(img, src_point, tgt_point, size=10):
    # 관심 영역 설정
    x, y = src_point
    w, h = size, size
    x = int(x)
    y = int(y)
    print(x,y, w,h)
    roi = img[y-h:y+h, x-w:x+w].copy()
    out = roi.copy()

    # 어파인 변환 적용
    offset_src = (w, h)
    offset_tgt = (w + tgt_point[0] - src_point[0], h + tgt_point[1] - src_point[1])
    
    tri1 = [[(0, 0), (2*w, 0), offset_src], [(0, 0), (0, 2*h), offset_src], [(2*w, 0), offset_src, (2*w, 2*h)], [(0, 2*h), offset_src, (2*w, 2*h)]]
    tri2 = [[(0, 0), (2*w, 0), offset_tgt], [(0, 0), (0, 2*h), offset_tgt], [(2*w, 0), offset_tgt, (2*w, 2*h)], [(0, 2*h), offset_tgt, (2*w, 2*h)]]

    for i in range(4):
        matrix = cv2.getAffineTransform(np.float32(tri1[i]), np.float32(tri2[i]))
        warped = cv2.warpAffine(roi.copy(), matrix, (2*w, 2*h), None, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

        mask = np.zeros((2*h, 2*w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.int32(tri2[i]), (255, 255, 255))
        warped = cv2.bitwise_and(warped, warped, mask=mask)
        out = cv2.bitwise_and(out, out, mask=cv2.bitwise_not(mask))
        out = out + warped

    img[y-h:y+h, x-w:x+w] = out
    return img


# 이미지 로드 및 랜드마크 추출
src_img = cv2.imread('/purestorage/project/tyk/1_FaceProjects/face_opencv/img3.jpg')
tgt_img = cv2.imread('/purestorage/project/tyk/1_FaceProjects/face_opencv/img5.jpg')


src_landmarks = get_landmarks_mp_68(src_img)
tgt_landmarks = get_landmarks_mp_68(tgt_img)

# 각 랜드마크에 대한 리퀴파이 적용
warped_img = np.copy(src_img)
for src_point, tgt_point in zip(src_landmarks, tgt_landmarks):
    warped_img = modified_liquify(warped_img, src_point, tgt_point, size=10)

cv2.imwrite('warped_img.png', warped_img)