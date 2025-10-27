import cv2
import pytesseract
import numpy as np
import imutils
import random
import imutils.contours as imutils_contours

pytesseract.tesseract_cmd = r"/usr/bin/tesseract"
img = cv2.imread("./static/3.jpg", cv2.IMREAD_COLOR)
img = cv2.resize(img, (600, 400))

grayscaled = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
grayscaled = cv2.GaussianBlur(grayscaled, (5, 5), 0)


edged = cv2.Canny(grayscaled, 150, 200)

contours, _ = cv2.findContours(
    edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
matched_contours = [c for c in contours if (lambda contour: len(
    cv2.approxPolyDP(contour, 0.018 * cv2.arcLength(contour, True), True)) == 4)(c)]

big_contour = max(matched_contours, key=cv2.contourArea)


mask = np.zeros_like(grayscaled)
cv2.drawContours(mask, [big_contour], -1, 255, cv2.FILLED)

contoured = cv2.drawContours(grayscaled, matched_contours, -1, (0, 255, 0), 2)
contoured = cv2.bitwise_and(contoured, contoured, mask=mask)

ret, processed_img = cv2.threshold(
    np.array(contoured), 150, 255, cv2.THRESH_BINARY)

cv2.imshow('car', processed_img)

text = pytesseract.image_to_string(
    processed_img, config="--psm 7 --oem 3 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", lang='eng')
print("Recognised number is:", text)
cv2.waitKey(0)
cv2.destroyAllWindows()


# class PiCamera():
#     def __init__(self, src=0, img_size=(680, 400), fps=30, rotate_180=False):
#         self.img_size = img_size
#         self.fps = fps
#         self.cap = cv2.VideoCapture(src)
#         self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.img_size[0])
#         self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.img_size[1])
#         self.rotate_180 = rotate_180

#     def run(self):
#         ret, image = self.cap.read()
#         if self.rotate_180:
#             image = cv2.rotate(image, cv2.ROTATE_180)
#         if not ret:
#             # TODO: implement logic
#             raise RuntimeError("failed to read frame")
