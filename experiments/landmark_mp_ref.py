import cv2
import mediapipe as mp
import numpy as np
import scipy
from skimage.transform import AffineTransform



mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, min_detection_confidence=0.5)

CHIN = 152
UPPER_TEMPLE_L = 156
UPPER_TEMPLE_R = 383
UPPERMOST_NOSE = 9
MIDDLE_NOSTRIL = 1 

# Load the image
img_path = '/purestorage/project/tyk/3_CUProjects/FacePuzzleAI_Backend/samples/style01.jpg'  # Update with the path to your image
image = cv2.imread(img_path)
height, width, _ = image.shape
tform = AffineTransform()
results = face_mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

if results.multi_face_landmarks:
    for face_landmarks in results.multi_face_landmarks:

        landmarks = np.array([(landmark.x * width, landmark.y * height) 
                            for landmark in face_landmarks.landmark])

        
        src = [landmarks[CHIN], landmarks[UPPER_TEMPLE_L], landmarks[UPPER_TEMPLE_R], landmarks[UPPERMOST_NOSE], landmarks[MIDDLE_NOSTRIL]]
        dst = [(0, 1), (-1, -1), (1, -1), (0, -1), (0, 0)]

        for coord in src:
            coord = coord.astype(np.int32)
            cv2.circle(image, (coord[0], coord[1]), 2, (0, 255, 0), -1)

        
        src = np.array(src)
        dst = np.array(dst)

        print(tform.estimate(src, dst))

        # inp->ref
        ref_points = tform(landmarks)

        angle = -130
        scale = 1
        LM = 123

        x, y = landmarks[LM].astype(np.int32)
        cv2.circle(image, (x,y), 2, (0, 0, 255), -1)
        
        ref_shift = (
            np.array([[np.cos(np.radians(angle)), np.sin(np.radians(angle))]])
            * scale
        )
        new_inp_point = tform.inverse(ref_points[LM] + ref_shift)[0]
        shift = new_inp_point - landmarks[LM]

        print('shift', shift)

        offsets = np.zeros((468, 2))
        # print("offsets", offsets)
        print("offsets[LM]", offsets[LM])
        offsets[LM] = shift
        print("offsets[LM]", offsets[LM])
        print(landmarks.shape)
        points_delta_x = offsets[:,0]
        points_delta_y = offsets[:,1]
        new_points = landmarks + offsets
        print("landmarks[LM]", landmarks[LM])
        print("new_points[LM]", new_points[LM])

        
        # anchor_corners = True
        # if anchor_corners:

        #     corners = np.array([[0, 0],
        #                         [0, height - 1],
        #                         [width - 1, 0],
        #                         [width - 1, height - 1]])
        #     new_points = np.vstack([new_points, corners])
        #     old_points = np.vstack([landmarks, corners])
        #     points_delta_x = np.concatenate([points_delta_x, [0, 0, 0, 0]])
        #     points_delta_y = np.concatenate([points_delta_y, [0, 0, 0, 0]])

        interpolation_kwargs = {'function': 'linear'}
        rbf_x = scipy.interpolate.Rbf(new_points[:, 0], new_points[:, 1], points_delta_x,
                                    **interpolation_kwargs)
        rbf_y = scipy.interpolate.Rbf(new_points[:, 0], new_points[:, 1], points_delta_y,
                                        **interpolation_kwargs)

        x_grid, y_grid = np.meshgrid(range(width), range(height))
        x_grid_r, y_grid_r = x_grid.ravel(), y_grid.ravel()
        print("image.shape", image.shape)
        print("x_grid_r", x_grid_r)
        print("y_grid_r", y_grid_r)
        delta_x = rbf_x(x_grid_r, y_grid_r).reshape((height, width)).astype(np.float32)
        delta_y = rbf_y(x_grid_r, y_grid_r).reshape((height, width)).astype(np.float32)

        print("delta_x", delta_x)

        x, y = np.meshgrid(range(width), range(height))
        tform_x = delta_x + x.astype('float32')
        tform_y = delta_y + y.astype('float32')

        warped_img = cv2.remap(image, tform_x, tform_y, 1)

        x, y = landmarks[LM].astype(np.int32)
        cv2.circle(warped_img, (x,y), 2, (255, 0, 0), -1)
        
cv2.imwrite('ref_test.png', image)
cv2.imwrite('ref_test_warp.png', warped_img)