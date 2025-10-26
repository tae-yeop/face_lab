import cv2
import mediapipe as mp
import csv

import cv2
import mediapipe as mp
import glob
import os
import json 

mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_face_mesh = mp.solutions.face_mesh
def draw_mesh(image, mesh, connections, color=(0, 255, 0), thickness=2):
    for connection in connections:
        start_point = mesh[connection[0]]
        end_point = mesh[connection[1]]
        cv2.line(image, start_point, end_point, color, thickness)
def save_3d_point_cloud(points, file_path):
    data = []
    json_path = file_path+'.json'
    obj_path = file_path+'.obj'
    for point in points:
        data.append([point.x, point.y, point.z])
'''
obj파일 사용, json은 반전
'''
    with open(json_path, 'w') as json_file:
        json.dump(data, json_file)
    with open(obj_path, 'w') as obj_file:
        for point in points:
            obj_file.write(f"v {point.x} {-point.y} {point.z}\n")

save_folder = './result2'
os.makedirs(save_folder, exist_ok=True)

img_list = glob.glob('./images/**.*', recursive=True)

# IMAGE_FILES = ['./9.jpg']
IMAGE_FILES = img_list
drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1)
with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5) as face_mesh:
    for idx, file in enumerate(IMAGE_FILES):
        image = cv2.imread(file)
        # 작업 전에 BGR 이미지를 RGB로 변환합니다.
        results = face_mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        # 이미지에 출력하고 그 위에 얼굴 그물망 경계점을 그립니다.
        if not results.multi_face_landmarks:
            continue
        annotated_image = image.copy()
        for face_landmarks in results.multi_face_landmarks:
            # print('face_landmarks:', face_landmarks)
            mp_drawing.draw_landmarks(
                image=annotated_image,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles
                .get_default_face_mesh_tesselation_style())
            mp_drawing.draw_landmarks(
                image=annotated_image,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles
                .get_default_face_mesh_contours_style())
            mp_drawing.draw_landmarks(
                image=annotated_image,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_IRISES,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles
                .get_default_face_mesh_iris_connections_style())

        cv2.imwrite(save_folder+ '/' + str(idx) + '.png', annotated_image)
        save_3d_point_cloud(face_landmarks.landmark, save_folder + '/' + str(idx))