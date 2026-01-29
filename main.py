import cv2
import numpy as np

img = cv2.imread("coins.jpg", cv2.IMREAD_GRAYSCALE)
img = cv2.dilate(img, np.ones((4, 4), np.uint8))
img = cv2.erode(img, np.ones((8, 8), np.uint8))
borders = cv2.Canny(img, 100, 200)
_, img = cv2.threshold(img, 150, 255, cv2.THRESH_BINARY)
img = cv2.bitwise_and(img, ~borders)
img = ~img
num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(img, connectivity=8)
for i in range(1, num_labels):
    x, y, w, h, area = stats[i]
    cv2.rectangle(img, (x, y), (x + w, y + h), (255, 255, 255), 2)
cv2.imshow('image', img)
cv2.waitKey(0)
cv2.destroyAllWindows()