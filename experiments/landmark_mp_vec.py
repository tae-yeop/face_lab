import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe FaceMesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, min_detection_confidence=0.5)

# Load the image
img_path = '/purestorage/project/tyk/3_CUProjects/FacePuzzleAI_Backend/samples/style01.jpg'  # Update with the path to your image
image = cv2.imread(img_path)
height, width, _ = image.shape

results = face_mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

source_idx = 117
cheekbone_list = [117]
target_idx = 228
target_cheekbone_list = [228]
scale = 10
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

                
        landmarks = np.array([(landmark.x * width, landmark.y * height) 
                              for landmark in face_landmarks.landmark])

        # Calculate the displacement vector
        source_point = landmarks[source_idx]
        target_point = landmarks[target_idx]
        displacement_vector = target_point - source_point

        map_x, map_y = np.meshgrid(np.arange(width), np.arange(height))
        map_x = map_x.astype(np.float32) + displacement_vector[0]
        map_y = map_y.astype(np.float32) + displacement_vector[1]
        
        for y in range(height):
            for x in range(width):
                distance = np.sqrt((x - source_point[0])**2 + (y - source_point[1])**2)
                if distance != 0:  # Avoid division by zero
                    inverse_distance = 1 / distance
                    displacement = displacement_vector * scale
                    map_x[y, x] += displacement[0]
                    map_y[y, x] += displacement[1]

                    
        # Apply the displacement field to warp the image
        warped_image = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR)

        # Save or display the warped image
        cv2.imwrite('warped_image3.png', warped_image)