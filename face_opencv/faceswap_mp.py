import cv2
import numpy as np
import mediapipe as mp
import matplotlib.pyplot as plt
from skimage.util import img_as_ubyte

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
            landmarks = np.zeros((68, 2), dtype=np.int32)
            for idx, mp_idx in enumerate(landmark_points_68):
                lm = face_landmarks.landmark[mp_idx]
                landmarks[idx] = np.array([(int(lm.x * width), int(lm.y * height)) ])# .astype(np.int32)    
    else:
        raise ValueError("No landmarks detected.")

    return landmarks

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


img1 = cv2.imread('/purestorage/project/tyk/1_FaceProjects/face_opencv/img3.jpg')
img2 = cv2.imread('/purestorage/project/tyk/1_FaceProjects/face_opencv/img4.jpg')
img1Warped = np.copy(img2)

points1_68 = get_landmarks_mp_68(img1)
points2_68 = get_landmarks_mp_68(img2)

print("points1_68", points1_68)
points1_68 = [tuple(row) for row in points1_68]
points2_68 = [tuple(row) for row in points2_68]

# print(points1_68[:27].shape)

points1 = points1_68[:27]
points2 = points2_68[:27]

hull1 = []
hull2 = []


# print("points2", points2)
hullIndex = cv2.convexHull(np.array(points2), returnPoints = False)

for i in range(0, len(hullIndex)):
    hull1.append(points1[int(hullIndex[i])])
    hull2.append(points2[int(hullIndex[i])])

# hull1 = np.array(hull1)
# hull2 = np.array(hull2)

cv2.polylines(img1, [np.array(hull1, dtype=np.int32)], True, (0, 255, 0), 2)
cv2.polylines(img2, [np.array(hull2, dtype=np.int32)], True, (0, 255, 0), 2)

sizeImg2 = img2.shape
rect = (0, 0, sizeImg2[1], sizeImg2[0])

# .astype(np.float32)
print("hull2", hull2)
hull2 = [(float(x), float(y)) for x, y in hull2]
dt = calculateDelaunayTriangles(rect, hull2)

# for triangle in dt:
#     pt1 = points2[triangle[0]]
#     pt2 = points2[triangle[1]]
#     pt3 = points2[triangle[2]]

#     print(pt1, pt2, pt3)
#     cv2.line(img2, pt1, pt2, (0, 0, 255), 1, cv2.LINE_AA)
#     cv2.line(img2, pt2, pt3, (0, 0, 255), 1, cv2.LINE_AA)
#     cv2.line(img2, pt3, pt1, (0, 0, 255), 1, cv2.LINE_AA)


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

cv2.imwrite('mp_img1.png', img1)
cv2.imwrite('mp_img2.png', img2)
cv2.imwrite('mp_img_out.png', output)