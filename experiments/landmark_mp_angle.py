# cheek keypoint를 얻어서 각도를 설정하도록 한다.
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

img_path = "/purestorage/project/tyk/3_CUProjects/FacePuzzleAI_Backend/samples/source00.jpg"
image = cv2.imread(img_path)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
results = face_mesh.process(image)

height, width, _ = image.shape

tranform_info = {117 :(-80, 100),}
                #  116 : (10, 50),
                #  123 : (10, 100),
                #  50 : (10, 100),
                #  118 : (10, 100)}

left_cheekbone_list = [117, 116, 123, 50, 118] + [143, 35, 31, 111] + [101, 36, 205] 
cheekbone_list = left_cheekbone_list

if results.multi_face_landmarks:
    for face_landmarks in results.multi_face_landmarks:
        for idx, lm in enumerate(face_landmarks.landmark):
            x = int(lm.x * width)
            y = int(lm.y * height)
            if idx in cheekbone_list:
                cv2.circle(image, (x, y), 2, (0, 0, 255), -1)
                cv2.putText(image, str(idx), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)

                
        landmarks = np.array([(landmark.x * width, landmark.y * height) 
                                      for landmark in face_landmarks.landmark]) # face_landmarks.landmark: np array가 아님

        offsets = np.zeros((468, 2))
        print("landmarks", [landmarks[f] for f in [117, 116, 123, 50, 118]])
        from skimage.transform import AffineTransform
        tform = AffineTransform()

        ref_points = tform(landmarks)
        print("ref_points:", [ref_points[f] for f in [117, 116, 123, 50, 118]], type(ref_points))

        for idx, (angle, scale) in tranform_info.items():
            # print(idx, angle, scale)
            ref_shift = np.array(np.array([[np.cos(np.radians(angle)), np.sin(np.radians(angle))]]) * scale)
            new_inp_point = tform.inverse(ref_points[idx] + ref_shift)[0]
            print(f"ref_shift{idx} : {ref_shift}", f"new_inp_point : ", new_inp_point) # 얼만큼 픽셀 차원에서 이동해야할지 나옴
            shift = new_inp_point - landmarks[idx]
            print("shift", shift)
            offsets[idx, 0] = shift[0]
            offsets[idx,1] = shift[1]


        new_landmarks = landmarks + offsets

        print(new_landmarks[117])

        interpolation_kwargs = {'function': 'linear'}
        rbf_x = scipy.interpolate.Rbf(new_landmarks[:, 0], new_landmarks[:, 1], -offsets[:, 0], **interpolation_kwargs)
        rbf_y = scipy.interpolate.Rbf(new_landmarks[:, 0], new_landmarks[:, 1], -offsets[:, 1], **interpolation_kwargs)

        x_grid, y_grid = np.meshgrid(range(width), range(height))
        x_grid_r, y_grid_r = x_grid.ravel(), y_grid.ravel()

        delta_x = rbf_x(x_grid_r, y_grid_r).reshape(height, width)
        delta_y = rbf_y(x_grid_r, y_grid_r).reshape(height, width)

        # test
        x_displacement, y_displacement = np.meshgrid(np.arange(width), np.arange(height), indexing='xy')

        print("rbf_x", rbf_x, type(rbf_x))
        print("x_grid", x_grid)
        print("x_grid_r", x_grid_r)
        print("x_displacement", x_displacement)
        print("delta_x", delta_x)

        tform_x = delta_x +  x_grid.astype('float32')
        tform_y = delta_y + y_grid.astype('float32')

        print("tform_x", tform_x.dtype)
        print("tform_y", tform_y.dtype)
        # transform_map = np.stack((tform_x, tform_y), axis=-1)
        image = cv2.remap(image, tform_x.astype('float32'), tform_y.astype('float32'), None, 2)


image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
cv2.imwrite('mp_test17.png', image)
# key = 
# ref_shift = np.array(np.array([[np.cos(np.radians(angle)), np.sin(np.radians(angle))]]) * scale)
# new_inp_point = tform.inverse(ref_points[key] + ref_shift)[0]
# shift = new_inp_point - landmarks

# offsets = np.zeros((438, 2))
# for k, v in self.x_shifts.items():
#     offsets[k, 0] = v
# for k, v in self.y_shifts.items():
#     offsets[k, 1] = v

# # index별로 offset이 얼만지 저장
# new_points = prev_points + offsets

# interpolation_kwargs = {'function': 'linear'}
# rbf_x = scipy.interpolate.Rbf(new_points[:, 0], new_points[:, 1], offsets[:, 0], )
    



# x_shifts = {}
# y_shifts = {}

# for k, (angle, prop) in self.specs.items():
#     key = k if isinstance(k, int) else LANDMARK_NAMES[k]

#     ref_shift = (
#         np.array([[np.cos(np.radians(angle)), np.sin(np.radians(angle))]])
#         * prop
#         * self.scale
#     )
#     new_inp_point = self.reference_space.ref2inp(ref_points[key] + ref_shift)[0]
#     shift = new_inp_point - lf.points[key]

#     x_shifts[key] = shift[0]
#     y_shifts[key] = shift[1]

# am = AbsoluteMove(x_shifts=x_shifts, y_shifts=y_shifts)

# return am.perform(lf)
            