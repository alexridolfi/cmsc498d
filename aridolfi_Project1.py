import matplotlib.pyplot as plt
import numpy as np
import cv2 as cv2
import os
import scipy

img1 = cv2.imread("./set1/1.jpg")
img2 = cv2.imread("./set1/2.jpg")
img3 = cv2.imread("./set1/3.jpg")

rotate_matrix = np.float32([[np.cos(np.radians(10)), -(np.sin(np.radians(10))), 0], [np.sin(np.radians(10)), np.cos(np.radians(10)), 0], [0, 0, 1]])
translate_matrix = np.float32([[1, 0, 100], [0, 1, 0], [0, 0, 1]])
shrink_matrix = np.float32([[.5, 0, 0], [0, .5, 0], [0, 0, 1]])

img1_rotated = cv2.warpPerspective(img1, rotate_matrix, (1000, 800))
img2_translated = cv2.warpPerspective(img2, translate_matrix, (1000, 800))
img3_shrink = cv2.warpPerspective(img3, shrink_matrix, (1000, 800))

plt.imshow(img1_rotated)
plt.show()
plt.imshow(img2_translated)
plt.show()
plt.imshow(img3_shrink)
plt.show()

sift = cv2.SIFT_create()
f1, des1 = sift.detectAndCompute(img1, None)
f2, des2 = sift.detectAndCompute(img2, None)
f3, des3 = sift.detectAndCompute(img3, None)

dis2_1 = scipy.spatial.distance_matrix(des1, des2, p=2, threshold = 1000000)
dis2_3 = scipy.spatial.distance_matrix(des3, des2, p=2, threshold = 1000000)

lowest_100_2_1 = sorted(dis2_1.flatten())[:100]
lowest_100_2_3 = sorted(dis2_3.flatten())[:100]

for i in range(len(dis2_1)):
    for j in range(len(dis2_1[i])):
        if not dis2_1[i][j] in lowest_100_2_1:
            dis2_1[i][j] = 0
for i in range(len(dis2_3)):
    for j in range(len(dis2_3[i])):
        if not dis2_3[i][j] in lowest_100_2_3:
            dis2_3[i][j] = 0

image_1_features = []
image_2_1_features = []
image_3_features = []
image_2_3_features = []

for i in range(len(dis2_1)):
    for j in range(len(dis2_1[i])):
        if dis2_1[i][j] > 0:
            image_1_features.append(i)
            image_2_1_features.append(j)
for i in range(len(dis2_3)):
    for j in range(len(dis2_3[i])):
        if dis2_3[i][j] > 0:
            image_3_features.append(i)
            image_2_3_features.append(j)

feature_1_points = []
feature_2_1_points = []
feature_3_points = []
feature_2_3_points = []

for vals in image_1_features:
    feature_1_points.append(f1[vals].pt)
for vals in image_2_1_features:
    feature_2_1_points.append(f2[vals].pt)
for vals in image_3_features:
    feature_3_points.append(f3[vals].pt)
for vals in image_2_3_features:
    feature_2_3_points.append(f2[vals].pt)

xs_1 = [x for x, y in feature_1_points]
ys_1 = [y for x, y in feature_1_points]
plt.plot(xs_1, ys_1, 'o', color = 'blue')
plt.imshow(img1)
plt.show()
xs_2_1 = [x for x, y in feature_2_1_points]
ys_2_1 = [y for x, y in feature_2_1_points]
plt.plot(xs_2_1, ys_2_1, 'o', color = 'red')
plt.imshow(img2)
plt.show()

xs_3 = [x for x, y in feature_3_points]
ys_3 = [y for x, y in feature_3_points]
plt.plot(xs_3, ys_3, 'o', color = 'blue')
plt.imshow(img3)
plt.show()
xs_2_3 = [x for x, y in feature_2_3_points]
ys_2_3 = [y for x, y in feature_2_3_points]
plt.plot(xs_2_3, ys_2_3, 'o', color = 'red')
plt.imshow(img2)
plt.show()

feature_1_array = np.array([list(item) for item in feature_1_points])
feature_2_1_array = np.array([list(item) for item in feature_2_1_points])
feature_3_array = np.array([list(item) for item in feature_3_points])
feature_2_3_array = np.array([list(item) for item in feature_2_3_points])

H1, mask1 = cv2.findHomography(feature_1_array, feature_2_1_array, cv2.RANSAC, 2.0)
H3, mask3 = cv2.findHomography(feature_3_array, feature_2_3_array, cv2.RANSAC, 2.0)

translate_matrix_2 = np.float32([[1, 0, 350], [0, 1, 300], [0, 0, 1]])
img1_warp = cv2.warpPerspective(img1, np.matmul(translate_matrix_2, H1), (1000, 800))
img3_warp = cv2.warpPerspective(img3, np.matmul(translate_matrix_2, H3), (1000, 800))
img2_warp = cv2.warpPerspective(img2, translate_matrix_2, (1000, 800))
final_image_warped = np.maximum(img1_warp, img2_warp)
final_image_warped = np.maximum(final_image_warped, img3_warp)
plt.imshow(img1_warp)
plt.show()
plt.imshow(img2_warp)
plt.show()
plt.imshow(img3_warp)
plt.show()
plt.imshow(final_image_warped)
plt.show()