## Replace Foreground by another

import cv2
import numpy as np

img1 = cv2.imread('image.jpg')
img2 = cv2.imread('image 2.jpg')
roi = cv2.selectROI("image", img1)
imROI = img1[int(roi[1]):int(roi[1]+roi[3]), int(roi[0]):int(roi[0]+roi[2])]
low = np.min(np.min(imROI, axis=0), axis=0)
high = np.max(np.max(imROI, axis=0), axis=0)
mask = cv2.inRange(img1, low, high)
img = img1.copy()
img[mask != 0] = img2[mask != 0]
cv2.imshow("image", img)
cv2.waitKey(0)
cv2.destroyAllWindows()

img1 = cv2.imread('image.jpg')
img2 = cv2.imread('image 2.jpg')
roi = cv2.selectROI("image", img1)
imROI = img1[int(roi[1]):int(roi[1]+roi[3]), int(roi[0]):int(roi[0]+roi[2])]
mean = np.mean(np.mean(imROI, axis=0), axis=0)
mask = np.mean(np.abs(img1-mean), axis=2) < 50
img = img1.copy()
img[mask] = img2[mask]
cv2.imshow("image", img)
cv2.waitKey(0)
cv2.destroyAllWindows()


img1 = cv2.imread('image.jpg')
img2 = cv2.imread('image 2.jpg')
img1GS = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
kernel = np.ones((25,25), np.uint8)
bg = cv2.morphologyEx(img1GS, cv2.MORPH_CLOSE, kernel)
mask = cv2.absdiff(bg, img1GS)
_, mask = cv2.threshold(mask, 20, 255, cv2.THRESH_BINARY)
mask = cv2.dilate(mask, kernel, iterations=1)
cv2.imshow("mask", mask)
img = img1.copy()
img[mask != 0] = img2[mask != 0]
cv2.imshow("image", img)
cv2.waitKey(0)
cv2.destroyAllWindows()