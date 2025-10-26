import cv2
import mediapipe as mp
import numpy as np
import facer
import torch

def calculateDelaunayTriangles(rect, points):
    #create subdiv
    subdiv = cv2.Subdiv2D(rect)
    
    # Insert points into subdiv
    for p in points:
        subdiv.insert(p) 
    
    triangleList = subdiv.getTriangleList()
    
    delaunayTri = []
    
    pt = []    
        
    for t in triangleList:        
        pt.append((t[0], t[1]))
        pt.append((t[2], t[3]))
        pt.append((t[4], t[5]))
        
        pt1 = (t[0], t[1])
        pt2 = (t[2], t[3])
        pt3 = (t[4], t[5])        
        
        if rectContains(rect, pt1) and rectContains(rect, pt2) and rectContains(rect, pt3):
            ind = []
            #Get face-points (from 68 face detector) by coordinates
            for j in range(0, 3):
                for k in range(0, len(points)):                    
                    if(abs(pt[j][0] - points[k][0]) < 1.0 and abs(pt[j][1] - points[k][1]) < 1.0):
                        ind.append(k)    
            # Three points form a triangle. Triangle array corresponds to the file tri.txt in FaceMorph 
            if len(ind) == 3:                                                
                delaunayTri.append((ind[0], ind[1], ind[2]))
        
        pt = []        
            
    
    return delaunayTri

def rectContains(rect, point) :
    if point[0] < rect[0] :
        return False
    elif point[1] < rect[1] :
        return False
    elif point[0] > rect[0] + rect[2] :
        return False
    elif point[1] > rect[1] + rect[3] :
        return False
    return True

def applyAffineTransform(src, srcTri, dstTri, size) :
    
    # Given a pair of triangles, find the affine transform.
    warpMat = cv2.getAffineTransform( np.float32(srcTri), np.float32(dstTri) )
    
    # Apply the Affine Transform just found to the src image
    dst = cv2.warpAffine( src, warpMat, (size[0], size[1]), None, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101 )

    return dst

def warpTriangle(img1, img2, t1, t2) :

    # Find bounding rectangle for each triangle
    r1 = cv2.boundingRect(np.float32([t1]))
    r2 = cv2.boundingRect(np.float32([t2]))

    # Offset points by left top corner of the respective rectangles
    t1Rect = [] 
    t2Rect = []
    t2RectInt = []

    for i in range(0, 3):
        t1Rect.append(((t1[i][0] - r1[0]),(t1[i][1] - r1[1])))
        t2Rect.append(((t2[i][0] - r2[0]),(t2[i][1] - r2[1])))
        t2RectInt.append(((t2[i][0] - r2[0]),(t2[i][1] - r2[1])))


    # Get mask by filling triangle
    mask = np.zeros((r2[3], r2[2], 3), dtype = np.float32)
    cv2.fillConvexPoly(mask, np.int32(t2RectInt), (1.0, 1.0, 1.0), 16, 0);

    # Apply warpImage to small rectangular patches
    img1Rect = img1[r1[1]:r1[1] + r1[3], r1[0]:r1[0] + r1[2]]
    #img2Rect = np.zeros((r2[3], r2[2]), dtype = img1Rect.dtype)
    
    size = (r2[2], r2[3])

    img2Rect = applyAffineTransform(img1Rect, t1Rect, t2Rect, size)
    
    img2Rect = img2Rect * mask

    # Copy triangular region of the rectangular patch to the output image
    img2[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] = img2[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] * ( (1.0, 1.0, 1.0) - mask )
     
    img2[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] = img2[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] + img2Rect 


def get_landmarks(img, part_indices):
    # MediaPipe FaceMesh 설정
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, min_detection_confidence=0.5)
    results = face_mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    # 눈 랜드마크 추출
    part_landmarks = []
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            for idx, mp_idx in enumerate(part_indices):
                lm = face_landmarks.landmark
                part_landmarks.append((int(lm[mp_idx].x * img.shape[1]), int(lm[mp_idx].y * img.shape[0])))
            # landmarks = [(int(lm.x * img.shape[1]), int(lm.y * img.shape[0])) for lm in face_landmarks.landmark]
            # eye_landmarks = np.array([landmarks[i] for i in eye_indices], dtype=np.int32)
            return part_landmarks
    return None

def get_original_hair(img, device='cpu'):
    original_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    image = facer.hwc2bchw(torch.from_numpy(original_image)).to(device=device)
    
    face_detector = facer.face_detector('retinaface/mobilenet', device=device)
    face_parser = facer.face_parser('farl/lapa/448', device=device)

    with torch.inference_mode():
        faces = face_detector(image)
        faces = face_parser(image, faces)

    seg_logits = faces['seg']['logits']
    seg_probs = seg_logits.softmax(dim=1)

    hair_class_index = faces['seg']['label_names'].index('hair')

    hair_mask = seg_probs[:, hair_class_index, :, :] # [1,1,860,600]
    hair_mask = hair_mask > 0.5
    hair_mask_np = hair_mask.squeeze(0).cpu().numpy().astype(np.uint8)

    hair_only = cv2.bitwise_and(original_image, original_image, mask=hair_mask_np)
    return hair_only#cv2.cvtColor(hair_only, cv2.COLOR_RGB2BGR)

def warp_local_area(src_img, src_point, tgt_point, size=20):
    x, y = src_point
    dx, dy = tgt_point[0] - src_point[0], tgt_point[1] - src_point[1]
    matrix = cv2.getRotationMatrix2D((x, y), 0, 1)
    matrix[0, 2] += dx
    matrix[1, 2] += dy

    warped = cv2.warpAffine(src_img, matrix, (src_img.shape[1], src_img.shape[0]))
    mask = np.zeros_like(src_img)
    cv2.circle(mask, (x, y), size, (255, 255, 255), -1)
    return cv2.bitwise_and(warped, mask) + cv2.bitwise_and(src_img, cv2.bitwise_not(mask))



def get_original_face(img, device='cpu'):
    original_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    image = facer.hwc2bchw(torch.from_numpy(original_image)).to(device=device)
    
    face_detector = facer.face_detector('retinaface/mobilenet', device=device)
    face_parser = facer.face_parser('farl/celebm/448', device=device)

    with torch.inference_mode():
        faces = face_detector(image)
        faces = face_parser(image, faces)

    seg_logits = faces['seg']['logits']
    seg_probs = seg_logits.softmax(dim=1)

    label_names = faces['seg']['label_names']

    # 'background', 'neck', 'face', 'cloth', 'rr', 'lr', 'rb', 'lb', 're',
    #                 'le', 'nose', 'imouth', 'llip', 'ulip', 'hair',
    #                 'eyeg', 'hat', 'earr', 'neck_l
    interested_classes = ['face', 'rr', 'lr', 'nose', 'llip', 'ulip', 're', 'le']
    class_indices = [label_names.index(part) for part in interested_classes]


    combined_mask = torch.zeros_like(seg_probs[:, 0, :, :])
    for idx in class_indices:
        combined_mask = torch.max(combined_mask, seg_probs[:, idx, :, :])

    combined_mask_np = (combined_mask.squeeze(0) > 0.5).cpu().numpy().astype(np.uint8)
    # all_mask_np = face_mask_np + eye_mask_np + nose_mask_np + mouth_mask_np

    face_only = cv2.bitwise_and(original_image, original_image, mask=combined_mask_np)
    cv2.imwrite('extracted_face.png', cv2.cvtColor(face_only, cv2.COLOR_RGB2BGR))
    return face_only


def chin_swap(src_img, tgt_img):

    landmark_points_68 = [162,234,93,58,172,136,149,148,152,377,378,365,397,288,323,454,389,71,63,105,66,107,336,
                  296,334,293,301,168,197,5,4,75,97,2,326,305,33,160,158,133,153,144,362,385,387,263,373,
                  380,61,39,37,0,267,269,291,405,314,17,84,181,78,82,13,312,308,317,14,87]

    chin_indices = landmark_points_68[:27]
    face_landmarks1 = get_landmarks(src_img, chin_indices)
    face_landmarks2 = get_landmarks(tgt_img, chin_indices)
    # tgt_original_hair_img = get_original_hair(tgt_img)
    face_img = get_original_face(src_img)
    # warped_img = np.copy(tgt_img)
    # warped_img = np.copy(src_img)

    # warped_img = warp_local_area(src_img, face_landmarks1, face_landmarks2)

    warped_img = np.copy(src_img)
    # for src_point, tgt_point in zip(face_landmarks1, face_landmarks2):
    #     warped_img = warp_local_area(warped_img, src_point, tgt_point, size=20)
    
    # cv2.imwrite('warped_img_tmp2.png', warped_img)
    warped_img = swap_with_lm(face_landmarks1, face_landmarks2, src_img, tgt_img, warped_img)


    # hair_mask = cv2.cvtColor(tgt_original_hair_img, cv2.COLOR_BGR2GRAY)
    # _, hair_mask = cv2.threshold(hair_mask, 1, 255, cv2.THRESH_BINARY)
    # center = (warped_img.shape[1] // 2, warped_img.shape[0] // 2)

    height, width = warped_img.shape[:2]
    center = (width//2, height//2)
    # print("warped_img center", center)
    # height, width = tgt_original_hair_img.shape[:2]
    # print("tgt_original_hair_img center", height, width)


    # monoMaskImage = cv2.split(hair_mask)[0] # reducing the mask to a monochrome
    # br = cv2.boundingRect(monoMaskImage) # bounding rect (x,y,width,height)
    # center = (br[0] + br[2] // 2, br[1] + br[3] // 2)
    # poissonImage = cv2.seamlessClone(srcImage, dstImage, maskImage, centerOfBR )
    
    # warped_img = cv2.seamlessClone(tgt_original_hair_img, warped_img, hair_mask, center, cv2.NORMAL_CLONE)

    
    # height, width = warped_img.shape[:2]
    # center = (width//2, height//2)
    # mask = np.full_like(tgt_original_hair_img, 255)
    
    # warped_img = cv2.seamlessClone(warped_img, tgt_original_hair_img, mask, center, cv2.MIXED_CLONE)

    # warped_img = cv2.addWeighted(warped_img, 0.5, tgt_original_hair_img, 0.5, 0) 

    
    # for lm in face_landmarks2:
    #     cv2.circle(warped_img, (lm[0], lm[1]), 2, (0, 0, 255), -1)
    return warped_img

def eye_swap(src_img, tgt_img):
    """
    src_img : my face
    tgt_img : wanabee face
    """
    # 눈 영역의 랜드마크 인덱스 (예시)
    left_eye_indices = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
    right_eye_indices = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]

    warped_img = np.copy(tgt_img)


    left_eye_landmarks1 = get_landmarks(src_img, left_eye_indices)
    left_eye_landmarks2 = get_landmarks(tgt_img, left_eye_indices)

    right_eye_landmarks1 = get_landmarks(src_img, right_eye_indices)
    right_eye_landmarks2 = get_landmarks(tgt_img, right_eye_indices)

    warped_img = warp_with_lm(left_eye_landmarks1, left_eye_landmarks2, src_img, tgt_img, warped_img)
    warped_img = warp_with_lm(right_eye_landmarks1, right_eye_landmarks2, src_img, warped_img, warped_img)


    return warped_img

def chin_warp(src_img, tgt_img):
    landmark_points_68 = [162,234,93,58,172,136,149,148,152,377,378,365,397,288,323,454,389,71,63,105,66,107,336,
                  296,334,293,301,168,197,5,4,75,97,2,326,305,33,160,158,133,153,144,362,385,387,263,373,
                  380,61,39,37,0,267,269,291,405,314,17,84,181,78,82,13,312,308,317,14,87]

    chin_indices = landmark_points_68[:27]
    face_landmarks1 = get_landmarks(src_img, chin_indices)
    face_landmarks2 = get_landmarks(tgt_img, chin_indices)

    warped_img = np.copy(tgt_img)
    warped_img = warp_with_lm(face_landmarks1, face_landmarks2, src_img, tgt_img, warped_img)

    return warped_img


def swap_with_lm(src_lm, tgt_lm, src_img, tgt_img, warped_img):
    hull1 = []
    hull2 = []
    hullIndex = cv2.convexHull(np.array(tgt_lm, dtype=np.int32), returnPoints = False)
    for i in range(0, len(hullIndex)):
        hull1.append(src_lm[int(hullIndex[i])])
        hull2.append(tgt_lm[int(hullIndex[i])])

    rect = (0, 0, warped_img.shape[1], warped_img.shape[0])
    hull2 = [(float(x[0]), float(x[1])) for x in hull2]
    dt = calculateDelaunayTriangles(rect, hull2)

    for i in range(0, len(dt)):
        t1 = []
        t2 = []
        
        #get points for img1, img2 corresponding to the triangles
        for j in range(0, 3):
            t1.append(hull1[dt[i][j]])
            t2.append(hull2[dt[i][j]])
        
        warpTriangle(src_img, warped_img, t1, t2)
        
    hull8U = []
    for i in range(0, len(hull2)):
        hull8U.append((hull2[i][0], hull2[i][1]))


    for lm in tgt_lm:
        cv2.circle(warped_img, (lm[0], lm[1]), 2, (0, 0, 255), -1)
        
    cv2.imwrite('warped_img_tmp.png', warped_img)
    mask = np.zeros(tgt_img.shape, dtype = tgt_img.dtype)  
    cv2.fillConvexPoly(mask, np.int32(hull8U), (255, 255, 255))
    r = cv2.boundingRect(np.float32([hull2]))
    center = ((r[0]+int(r[2]/2), r[1]+int(r[3]/2)))

    warped_img = cv2.seamlessClone(np.uint8(warped_img), tgt_img, mask, center, cv2.NORMAL_CLONE)
    return warped_img


# def warp_with_lm(src_lm, tgt_lm, src_img, tgt_img, warped_img):
#     hull1 = []
#     hull2 = []
#     hullIndex = cv2.convexHull(np.array(tgt_lm, dtype=np.int32), returnPoints = False)
#     for i in range(0, len(hullIndex)):
#         hull1.append(src_lm[int(hullIndex[i])])
#         hull2.append(tgt_lm[int(hullIndex[i])])

    
#     rect = (0, 0, src_img.shape[1], src_img.shape[0])
#     dt = calculateDelaunayTriangles(rect, src_lm)
#     print(dt)
#     print('dt[19]',dt[19])
#     for i in range(0, len(dt)):
#         t1 = []
#         t2 = []
#         print(i, len(dt), dt[i][0], dt[i][1], dt[i][2])
#         for j in range(0, 3):
#             # print(dt[i][j])
#             # print()
#             t1.append(hull1[dt[i][j]])
#             t2.append(hull2[dt[i][j]])

#         warpTriangle(src_img, warped_img, t1, t2)

#     return warped_img

def warp_with_lm(src_lm, tgt_lm, src_img, tgt_img, warped_img):
    rect = (0, 0, src_img.shape[1], src_img.shape[0])
    dt = calculateDelaunayTriangles(rect, src_lm)

    # 어파인 변환 적용 및 이미지 왜곡
    warped_img = np.copy(src_img)
    for triangle in dt:
        t1 = [src_lm[i] for i in triangle]
        t2 = [tgt_lm[i] for i in triangle]

        warpTriangle(src_img, warped_img, t1, t2)

    return warped_img
# cv2.imwrite('eye_test1.png', img1)
# cv2.imwrite('eye_test2.png', img2)
# cv2.imwrite('eye_test3.png', img1Warped)
# cv2.imwrite('eye_test4.png', output)
# cv2.imwrite('eye_test2.png', img2)


if __name__ == '__main__':
    img1 = cv2.imread('/purestorage/project/tyk/1_FaceProjects/face_opencv/img3.jpg')
    img2 = cv2.imread('/purestorage/project/tyk/1_FaceProjects/face_opencv/img4.jpg')
    # output = eye_swap(img1, img2)
    # output = chin_warp(img1, img2)
    output = chin_swap(img1, img2)
    cv2.imwrite('swap_warp_mp.png', output)