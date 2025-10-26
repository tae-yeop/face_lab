# donald_trump.jpg  donald_trump.jpg.txt  faceSwap.cpp  faceSwap.py  hillary_clinton.jpg  hillary_clinton.jpg.txt  ted_cruz.jpg  ted_cruz.jpg.txt
# /purestorage/project/tyk/1_FaceProjects/learnopencv/FaceSwap


import cv2
import numpy as np
import os
import sys


def readPoints(path) :
    # Create an array of points.
    points = []
    
    # Read points
    with open(path) as file :
        for line in file :
            x, y = line.split()
            points.append((int(x), int(y)))
    

    return points

def rectContains(rect, point) :
    # x, y 가 사각형 좌상단 꼭짓점 보다 더 큰지 (사각형 안에 있는지 판단)
    if point[0] < rect[0] :
        return False
    elif point[1] < rect[1] :
        return False
    elif point[0] > rect[0] + rect[2] :
        return False
    elif point[1] > rect[1] + rect[3] :
        return False
    return True


def applyAffineTransform(src, srcTri, dstTri, size):
    warpMat = cv2.getAffineTransform(np.float32(srcTri), np.float32(dstTri))
    dst = cv2.warpAffine( src, warpMat, (size[0], size[1]), None, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101 )
    return dst


def warpTriangle(img1, img2, t1, t2):
    r1 = cv2.boundingRect(np.float32([t1]))
    r2 = cv2.boundingRect(np.float32([t2]))

    t1Rect = []
    t2Rect = []
    t2RectInt = []

    for i in range(0, 3):
        t1Rect.append(( (t1[i][0] - r1[0]), (t1[i][1] - r1[1]) ))
        t2Rect.append(( (t2[i][0] - r2[0]), (t2[i][1] - r2[1]) ))
        t2RectInt.append(((t2[i][0] - r2[0]),(t2[i][1] - r2[1])))

    mask = np.zeros((r2[3], r2[2], 3), dtype = np.float32)
    cv2.fillConvexPoly(mask, np.int32(t2RectInt), (1.0, 1.0, 1.0), 16, 0);

    # cv2.imwrite(f'test{t1}.png', mask)

    img1Rect = img1[r1[1]:r1[1]+r1[3], r1[0]:r1[0]+r1[2]]

    size = (r2[2], r2[3])

    img2Rect = applyAffineTransform(img1Rect, t1Rect, t2Rect, size)

    print("img2Rect", img2Rect.shape)

    img2Rect = img2Rect * mask

    img2[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] = img2[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] * ( (1.0, 1.0, 1.0) - mask )
     
    img2[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] = img2[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] + img2Rect

filename1 = '/purestorage/project/tyk/1_FaceProjects/learnopencv/FaceSwap/ted_cruz.jpg'
filename2 = '/purestorage/project/tyk/1_FaceProjects/learnopencv/FaceSwap/donald_trump.jpg'
# filename2 = '/purestorage/project/tyk/1_FaceProjects/face_opencv/img5.jpg'
img1 = cv2.imread(filename1)
img2 = cv2.imread(filename2)
img1Warped = np.copy(img2)

points1 = readPoints(filename1 + '.txt')
points2 = readPoints(filename2 + '.txt')

print("points1", points1[:10])


for idx,pts in enumerate(points1):
    cv2.circle(img1, (pts[0], pts[1]), 2, (0, 0, 255), -1)
    cv2.putText(img1, str(idx), (pts[0], pts[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)


hull1 = []
hull2 = []


hullIndex = cv2.convexHull(np.array(points2), returnPoints = False)

for i in range(0, len(hullIndex)):
    hull1.append(points1[int(hullIndex[i])])
    hull2.append(points2[int(hullIndex[i])])


cv2.polylines(img1, [np.array(hull1)], True, (0, 255, 0), 2)
cv2.polylines(img2, [np.array(hull2)], True, (0, 255, 0), 2)



sizeImg2 = img2.shape
rect = (0, 0, sizeImg2[1], sizeImg2[0])
# dt = calculateDelaunayTriangles(rect, hull2)

print("hull2", hull2)
subdiv = cv2.Subdiv2D(rect)

points = hull2
for p in points:
    subdiv.insert(p)

    img_copy = img2.copy()
    for t in subdiv.getTriangleList():
        pt1 = (int(t[0]), int(t[1]))
        pt2 = (int(t[2]), int(t[3]))
        pt3 = (int(t[4]), int(t[5]))
        cv2.line(img_copy, pt1, pt2, (255,0,0), 1, cv2.LINE_AA, 0)
        cv2.line(img_copy, pt2, pt3, (255,0,0), 1, cv2.LINE_AA, 0)
        cv2.line(img_copy, pt3, pt1, (255,0,0), 1, cv2.LINE_AA, 0)
triangleList = subdiv.getTriangleList()
delaunayTri = []
pt = []

for t in triangleList:
    pt.append((t[0], t[1]))
    pt.append((t[2], t[3]))
    pt.append((t[4], t[5]))

    # 삼각형이 사각형안에 있는지 판단
    if rectContains(rect, pt1) and rectContains(rect, pt2) and rectContains(rect, pt3):
        # 꼭짓점과 일치하는 특징점 찾기
        ind = []
        for j in range(0, 3):
            for k in range(0, len(points)):
                # 거의 근방에 있으면 그 점의 인덱스를 얻음
                if (abs(pt[j][0] - points[k][0]) < 1.0 and abs(pt[j][1] - points[k][1]) < 1.0):
                    ind.append(k)

        if len(ind) == 3:
           delaunayTri.append((ind[0], ind[1], ind[2]))

    pt = []

# print(delaunayTri)


dt = delaunayTri
for triangle in delaunayTri:
    pt1 = points[triangle[0]]
    pt2 = points[triangle[1]]
    pt3 = points[triangle[2]]

    print("print(pt1, pt2, pt3)", pt1, pt2, pt3)

#     cv2.line(img_copy, pt1, pt2, (0, 0, 255), 1, cv2.LINE_AA)
#     cv2.line(img_copy, pt2, pt3, (0, 0, 255), 1, cv2.LINE_AA)
#     cv2.line(img_copy, pt3, pt1, (0, 0, 255), 1, cv2.LINE_AA)

for i in range(0, len(dt)):
    t1 = []
    t2 = []

    for j in range(0, 3):
        t1.append(hull1[dt[i][j]])
        t2.append(hull2[dt[i][j]])

    # print('t1', t1) # 인덱스 3개가 나와서 삼각형 하나를 지칭한다
    warpTriangle(img1, img1Warped, t1, t2)
    cv2.imwrite(f'test4_{i}.png', img1Warped)

hull8U = []
for i in range(0, len(hull2)):
    hull8U.append((hull2[i][0], hull2[i][1]))

mask = np.zeros(img2.shape, dtype = img2.dtype)  
cv2.fillConvexPoly(mask, np.int32(hull8U), (255, 255, 255))

cv2.imwrite('test_hull.png', mask)
r = cv2.boundingRect(np.float32([hull2]))    

center = ((r[0]+int(r[2]/2), r[1]+int(r[3]/2)))

output = cv2.seamlessClone(np.uint8(img1Warped), img2, mask, center, cv2.NORMAL_CLONE)
cv2.circle(output, (center[0], center[1]), 2, (0, 255, 255), -1)
cv2.imwrite('test_output.png', output)

cv2.imwrite('test3.png', img_copy)
cv2.imwrite('test.png', img1)
cv2.imwrite('test2.png', img2)