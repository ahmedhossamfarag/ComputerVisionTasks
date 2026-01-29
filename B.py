## Draw Shapes (Rectangle | Circle)
## Use Trackbars for Rotation & Thresholding

import cv2

def callback(event,x,y,flags,param):
    global x0, y0, x1, y1
    if event == cv2.EVENT_LBUTTONDOWN:
        if (x0 == -1) and (y0 == -1):
            x0, y0 = (x, y)
    if event == cv2.EVENT_MOUSEMOVE:
        if (x0 != -1) and (y0 != -1) and (x1 == -1) and (y1 == -1):
            _img = img.copy()
            if shape == 'r':
                cv2.rectangle(_img, (x0, y0), (x, y), (0, 255, 0), 2)
            elif shape == 'c':
                r = ((x - x0) ** 2 + (y - y0) ** 2) ** 0.5 // 2
                c = ((x + x0)//2, (y + y0)//2)
                cv2.circle(_img, c, int(r), (0, 255, 0), 2)

            cv2.imshow(window_name, _img)
    if event == cv2.EVENT_LBUTTONUP:
        if (x1 == -1) and (y1 == -1):
            x1, y1 = (x, y)
    if event == cv2.EVENT_RBUTTONUP:
        x0 = y0 = x1 = y1 = -1


x0, y0 = (-1, -1)
x1, y1 = (-1, -1)
shape = ''
window_name = "image"
img = cv2.imread("image.jpg", cv2.IMREAD_COLOR)
cv2.namedWindow(window_name)
cv2.setMouseCallback(window_name, callback)
while 1:
    cv2.imshow(window_name, img)
    k = cv2.waitKey(0)
    if k == ord('r'):
        shape = 'r'
    if k == ord('c'):
        shape = 'c'
    if k == ord('q'):
        break

cv2.destroyAllWindows()


def rotate(x):
    h, w = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), x, 1)
    _img = cv2.warpAffine(img, matrix, (img.shape[1], img.shape[0]))
    cv2.imshow("image", _img)



img = cv2.imread("image.jpg", cv2.IMREAD_COLOR)
cv2.imshow("image", img)
cv2.createTrackbar('R', 'image', 0, 360, rotate)
cv2.waitKey(0)
cv2.destroyAllWindows()

def threshold(x):
    h, w = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), x, 1)
    _, _img = cv2.threshold(img, x, 255, cv2.THRESH_BINARY)
    cv2.imshow("image", _img)



img = cv2.imread("image.jpg", cv2.IMREAD_GRAYSCALE)
_, img0 = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY)
cv2.imshow("image", img0)
cv2.createTrackbar('T', 'image', 0, 255, threshold)
cv2.waitKey(0)
cv2.destroyAllWindows()


img1 = cv2.imread('image.jpg')

img2 = cv2.warpAffine(img1, cv2.getRotationMatrix2D((200,200), 30, 1), (500,500))

# Convert it to grayscale
img1_bw = cv2.cvtColor(img1,cv2.COLOR_BGR2GRAY)
img2_bw = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

orb = cv2.ORB_create()

queryKeypoints, queryDescriptors = orb.detectAndCompute(img1_bw,None)
trainKeypoints, trainDescriptors = orb.detectAndCompute(img2_bw,None)

matcher = cv2.BFMatcher()
matches = matcher.match(queryDescriptors,trainDescriptors)

img = cv2.drawMatches(img1, queryKeypoints, img2, trainKeypoints, matches[:20],None)

img = cv2.resize(img, (1000,650))

cv2.imshow("Feature Match", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
