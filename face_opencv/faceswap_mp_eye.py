import cv2
import mediapipe as mp
import numpy as np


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


def get_eye_landmarks(img, eye_indices):
    # MediaPipe FaceMesh 설정
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, min_detection_confidence=0.5)
    results = face_mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    # 눈 랜드마크 추출
    eye_landmarks = []
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            for idx, mp_idx in enumerate(eye_indices):
                lm = face_landmarks.landmark
                eye_landmarks.append((int(lm[mp_idx].x * img.shape[1]), int(lm[mp_idx].y * img.shape[0])))
            # landmarks = [(int(lm.x * img.shape[1]), int(lm.y * img.shape[0])) for lm in face_landmarks.landmark]
            # eye_landmarks = np.array([landmarks[i] for i in eye_indices], dtype=np.int32)
            return eye_landmarks
    return None


# 눈 영역의 랜드마크 인덱스 (예시)
left_eye_indices = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
right_eye_indices = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]

# 이미지 로드
img1 = cv2.imread('/purestorage/project/tyk/1_FaceProjects/face_opencv/img3.jpg')
img2 = cv2.imread('/purestorage/project/tyk/1_FaceProjects/face_opencv/img4.jpg')
img1Warped = np.copy(img2)


# 각 이미지에서 눈 랜드마크 추출
eye_landmarks1 = get_eye_landmarks(img1, left_eye_indices)
eye_landmarks2 = get_eye_landmarks(img2, left_eye_indices)

print("eye_landmarks1", eye_landmarks1)
# for idx,pts in enumerate(eye_landmarks1):
#     cv2.circle(img1, (pts[0], pts[1]), 2, (0, 0, 255), -1)
#     cv2.putText(img1, str(idx), (pts[0], pts[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)

hull1 = []
hull2 = []
hullIndex = cv2.convexHull(np.array(eye_landmarks2, dtype=np.int32), returnPoints = False)
for i in range(0, len(hullIndex)):
    hull1.append(eye_landmarks1[int(hullIndex[i])])
    hull2.append(eye_landmarks2[int(hullIndex[i])])

# hull1 = [eye_landmarks1[i] for i in cv2.convexHull(np.array(eye_landmarks1), returnPoints=False)]
# hull2 = [eye_landmarks2[i] for i in cv2.convexHull(np.array(eye_landmarks2), returnPoints=False)]

print("hull1", hull1)

rect = (0, 0, img2.shape[1], img2.shape[0])

hull2 = [(float(x[0]), float(x[1])) for x in hull2]
dt = calculateDelaunayTriangles(rect, hull2)

for triangle in dt:
    pt1 = eye_landmarks2[triangle[0]]
    pt2 = eye_landmarks2[triangle[1]]
    pt3 = eye_landmarks2[triangle[2]]

    print("print(pt1, pt2, pt3)", pt1, pt2, pt3)

    cv2.line(img2, pt1, pt2, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.line(img2, pt2, pt3, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.line(img2, pt3, pt1, (0, 0, 255), 1, cv2.LINE_AA)


for i in range(0, len(dt)):
    t1 = []
    t2 = []
    
    #get points for img1, img2 corresponding to the triangles
    for j in range(0, 3):
        t1.append(hull1[dt[i][j]])
        t2.append(hull2[dt[i][j]])
    
    warpTriangle(img1, img1Warped, t1, t2)


# Calculate Mask
hull8U = []
for i in range(0, len(hull2)):
    hull8U.append((hull2[i][0], hull2[i][1]))

mask = np.zeros(img2.shape, dtype = img2.dtype)  

cv2.fillConvexPoly(mask, np.int32(hull8U), (255, 255, 255))

r = cv2.boundingRect(np.float32([hull2]))    

center = ((r[0]+int(r[2]/2), r[1]+int(r[3]/2)))
    

# Clone seamlessly.
output = cv2.seamlessClone(np.uint8(img1Warped), img2, mask, center, cv2.NORMAL_CLONE)

cv2.imwrite('eye_test1.png', img1)
cv2.imwrite('eye_test2.png', img2)
cv2.imwrite('eye_test3.png', img1Warped)
cv2.imwrite('eye_test4.png', output)
# cv2.imwrite('eye_test2.png', img2)