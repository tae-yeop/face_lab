import cv2
import mediapipe as mp
import numpy as np
import scipy

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True,
                               max_num_faces=1,
                               min_detection_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


# drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1)

# img_list = glob.glob('./samples/*.*', recursive=True)
# img_path = "/purestorage/project/tyk/3_CUProjects/FacePuzzleAI_Backend/samples/source00.jpg"
img_path = "/purestorage/project/tyk/3_CUProjects/FacePuzzleAI_Backend/samples/side.jpg"
image = cv2.imread(img_path)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
results = face_mesh.process(image)

height, width, _ = image.shape
print('height, width :', height, width)

left_cheekbone_list = [117, 116, 123, 50, 118] + [143, 35, 31, 111] + [101, 36, 205] # 옆윗앞
right_cheekbone_list = [346, 347, 280, 352, 345] + [261, 265, 372, 340] + [330, 266, 425]

target_cheekbone_list = [228] * 12
cheekbone_list = left_cheekbone_list# + right_cheekbone_list


displacement_magnitude = -5 

x_displacement, y_displacement = np.meshgrid(np.arange(width), np.arange(height), indexing='xy')
x_displacement = x_displacement.astype(np.float32)
y_displacement = y_displacement.astype(np.float32)
print("x_displacement:", x_displacement)
# x_displacement = np.zeros((height, width), dtype=np.float32)
# # y_displacement = np.zeros((height, width), dtype=np.float32)
# print("x_displacement:", x_displacement)

effect_radius = 5  # Adjust as needed
scale_factor = 100  # Adjust as needed
        
if results.multi_face_landmarks:
    for face_landmarks in results.multi_face_landmarks:
        for idx, lm in enumerate(face_landmarks.landmark):
            x = int(lm.x * width)
            y = int(lm.y * height)
            print('landmark_x', x, 'landmark_y', y, 'landmark_z', lm.z)
            if idx in cheekbone_list:
                cv2.circle(image, (x, y), 2, (0, 0, 255), -1)
                cv2.putText(image, str(idx), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)

            if idx in target_cheekbone_list:
                cv2.circle(image, (x, y), 2, (0, 255, 0), -1)
                cv2.putText(image, str(idx), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 0), 1)

        # landmarks = np.array([(landmark.x * width, landmark.y * height) 
        #                        for landmark in face_landmarks.landmark])

        # for idx in left_cheekbone_list + right_cheekbone_list:
        #     x, y = landmarks[idx]
        #     angle = np.arctan2(height / 2 - y, width / 2 - x)
        #     dx = displacement_magnitude * np.cos(angle)
        #     dy = displacement_magnitude * np.sin(angle)
        #     landmarks[idx] = (x + dx, y + dy)

        # x_grid, y_grid = np.mgrid[0:height, 0:width]
        # x_grid_new = scipy.interpolate.griddata(landmarks, landmarks[:, 0], (x_grid, y_grid), method='cubic')
        # y_grid_new = scipy.interpolate.griddata(landmarks, landmarks[:, 1], (x_grid, y_grid), method='cubic')

        # map_x_32 = x_grid_new.astype('float32')
        # map_y_32 = y_grid_new.astype('float32')
        # print("map_x_32", map_x_32)
        # image = cv2.remap(image, map_x_32, map_y_32, cv2.INTER_CUBIC)
        # image = cv2.remap(image, x_displacement, y_displacement, cv2.INTER_LINEAR)
        
        # mp_drawing.draw_landmarks(
        #     image=image,
        #     landmark_list=face_landmarks,
        #     connections=mp_face_mesh.FACEMESH_TESSELATION,
        #     landmark_drawing_spec=mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=1),
        #     connection_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=1))

        # mp_drawing.draw_landmarks(
        #         image=image,
        #         landmark_list=face_landmarks,
        #         connections=mp_face_mesh.FACEMESH_TESSELATION,
        #         landmark_drawing_spec=None,
        #         connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style())

        # mp_drawing.draw_landmarks(
        #         image=image,
        #         landmark_list=face_landmarks,
        #         connections=mp_face_mesh.FACEMESH_CONTOURS,
        #         landmark_drawing_spec=None,
        #         connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style())

        # mp_drawing.draw_landmarks(
        #         image=image,
        #         landmark_list=face_landmarks,
        #         connections=mp_face_mesh.FACEMESH_IRISES,
        #         landmark_drawing_spec=None,
        #         connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_iris_connections_style())

        landmarks = np.array([(landmark.x * width, landmark.y * height) 
                              for landmark in face_landmarks.landmark])


        for source_idx, target_idx in zip(cheekbone_list, target_cheekbone_list):
            source_point = landmarks[source_idx]
            target_point = landmarks[target_idx]
            displacement_vector = target_point - source_point

        for y in range(height):
            for x in range(width):
                distance = np.sqrt((x - source_point[0])**2 + (y - source_point[1])**2)
                if distance < effect_radius:
                    scale = scale_factor * (1 - distance / effect_radius)
                    displacement = displacement_vector * scale
                    x_displacement[y, x] -= displacement[0]
                    y_displacement[y, x] -= displacement[1]

        image = cv2.remap(image, x_displacement, y_displacement, cv2.INTER_LINEAR)

image.flags.writeable = True
image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
cv2.imwrite('mp_test13.png', image)
