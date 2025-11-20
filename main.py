import cv2
import pytesseract
import numpy as np
import imutils
import random
import imutils.contours as imutils_contours


class ImageReader:
    def __init__(self, img_src):
        self.img_src = img_src
        self.cap = cv2.VideoCapture(0)

    def show(self):
        while self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                print("Can't receive frame. Stream end?")
                return
            cv2.resize(frame, (600, 400))
            self.process(frame)
            if cv2.waitKey(1) == ord('q'):
                return
        return

    def process(self, img):
        grayscaled = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        grayscaled = cv2.GaussianBlur(grayscaled, (5, 5), 0)
        edged = cv2.Canny(grayscaled, 150, 200)
        contours, _ = cv2.findContours(
            edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        matched_contours = [c.astype(int) for c in contours if (lambda contour: len(
            cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)) == 4)(c)]
        big_contour = max(matched_contours, key=cv2.contourArea, default=[])

        contoured = cv2.drawContours(
            grayscaled, matched_contours, -1, (0, 255, 0), 2)
        mask = np.zeros_like(grayscaled)
        cv2.drawContours(mask, matched_contours, -1, 255, cv2.FILLED)
        cv2.imshow('frame',contoured)

    def __del__(self):
        self.cap.release()
        cv2.destroyAllWindows()


# pytesseract.tesseract_cmd = r"/usr/bin/tesseract"
# img = cv2.imread("./static/3.jpg", cv2.IMREAD_COLOR)
# img = cv2.resize(img, (600, 400))

# grayscaled = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
# grayscaled = cv2.GaussianBlur(grayscaled, (5, 5), 0)


# edged = cv2.Canny(grayscaled, 150, 200)

# contours, _ = cv2.findContours(
#     edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
# matched_contours = [c for c in contours if (lambda contour: len(
#     cv2.approxPolyDP(contour, 0.018 * cv2.arcLength(contour, True), True)) == 4)(c)]

# big_contour = max(matched_contours, key=cv2.contourArea)


# mask = np.zeros_like(grayscaled)
# cv2.drawContours(mask, [big_contour], -1, 255, cv2.FILLED)

# contoured = cv2.drawContours(grayscaled, matched_contours, -1, (0, 255, 0), 2)
# contoured = cv2.bitwise_and(contoured, contoured, mask=mask)

# ret, processed_img = cv2.threshold(
#     np.array(contoured), 150, 255, cv2.THRESH_BINARY)

# cv2.imshow('car', processed_img)

# text = pytesseract.image_to_string(
#     processed_img, config="--psm 7 --oem 3 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", lang='eng')
# print("Recognised number is:", text)
# cv2.waitKey(0)
# cv2.destroyAllWindows()

reader = ImageReader("")
reader.show()
