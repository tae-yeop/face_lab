import cv2
import numpy as np

# 이미지 로드
image = cv2.imread('your_image.jpg')

# 그레이스케일로 변환 및 에지 검출
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray, 50, 150, apertureSize=3)

# 윤곽선 찾기
contours, hierarchy = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
