import cv2
import numpy as np
import random
<<<<<<< HEAD
# import picamera2


import torch
import torch.nn as nn


class CRNN(nn.Module):
    def __init__(self, num_classes):
        super(CRNN, self).__init__()
=======
import picamera2
import torch
import torch.nn as nn
from torchvision import transforms


class CRNN(nn.Module):
    def __init__(self, num_classes):
        super(CRNN, self).__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),  # height 16
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),  # height 8
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d((2, 1), (2, 1)),  # height 4
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d((2, 1), (2, 1)),  # height 2
        )

        self.rnn = nn.LSTM(
            512 * 2, 256, bidirectional=True, num_layers=2, batch_first=True
        )

        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.cnn(x)  # (batch, 512, 2, 32)

        batch, channels, height, width = x.size()

        x = x.reshape(batch, channels * height, width)

        x = x.permute(0, 2, 1)  # (batch, 32, 1024)

        x, _ = self.rnn(x)  # (batch, 32, 512)

        x = self.classifier(x)  # (batch, 32, num_classes)

        x = x.permute(1, 0, 2)  # (32, batch, num_classes)
        x = nn.functional.log_softmax(x, dim=2)

        return x


class NeuralEngine:
    def __init__(self):
        self.model = CRNN(23)

        self.model.load_state_dict(
            torch.load("crnn_ocr_model_int8_fx.pth", map_location=torch.device("cpu"))
        )
        self.model.eval()

    def show(self, x):
        res = self.model(x)


class ImageReader:
    def __init__(self, img_src):
        self.img_src = img_src
        self.cap = picamera2.Picamera2()
        self.cap.start()
        if not self.cap.is_open:
            print("God, why")
            exit()

    def show(self):
        while self.cap.is_open:
            frame = self.cap.capture_array()
            frame = cv2.resize(frame, (600, 400))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.process(frame)
            if cv2.waitKey(1) == ord("q"):
                return
        return

    def process(self, img):
        grayscaled = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        grayscaled = cv2.GaussianBlur(grayscaled, (5, 5), 0)
        edged = cv2.Canny(grayscaled, 150, 200)
        contours, _ = cv2.findContours(
            edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
        )
        matched_contours = [
            c.astype(int)
            for c in contours
            if (
                lambda contour: len(
                    cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
                )
                == 4
            )(c)
        ]
        big_contour = max(matched_contours, key=cv2.contourArea, default=[])
        contoured = cv2.drawContours(grayscaled, big_contour, -1, (0, 255, 0), 2)

        cv2.imshow("frame", contoured)
>>>>>>> 6c9b1d74ecb478264c9f52783b2afdac54fa7979

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),  # height 16

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),  # height 8

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),

            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d((2, 1), (2, 1)),  # height 4``

            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(True),

            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d((2, 1), (2, 1))  # height 2
        )

        self.rnn = nn.LSTM(512 * 2, 256, bidirectional=True,
                           num_layers=2, batch_first=True)

        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.cnn(x)  # (batch, 512, 2, 32)

        batch, channels, height, width = x.size()

        x = x.reshape(batch, channels * height, width)

        x = x.permute(0, 2, 1)  # (batch, 32, 1024)

        x, _ = self.rnn(x)  # (batch, 32, 512)

        x = self.classifier(x)  # (batch, 32, num_classes)

        x = x.permute(1, 0, 2)  # (32, batch, num_classes)
        x = nn.functional.log_softmax(x, dim=2)

        return x


class NeuralEngine:
    def __init__(self):
        self.model = CRNN(23)
        self.model.load_state_dict(torch.load('crnn_ocr_model_best.pth'))
        self.model.eval()

    def res(self, img) -> str:
        return self.model(img)

# class ImageReader:
#     def __init__(self, img_src):
#         self.img_src = img_src
#         self.cap = picamera2.Picamera2()
#         self.cap.start()
#         if not self.cap.is_open:
#             print("God, why")
#             exit()
#     def show(self):
#         while self.cap.is_open:
#             frame = self.cap.capture_array()
#             frame = cv2.resize(frame, (600, 400))
#             frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#             self.process(frame)
#             if cv2.waitKey(1) == ord('q'):
#                 return
#         return

#     def process(self, img):
#         grayscaled = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#         grayscaled = cv2.GaussianBlur(grayscaled, (5, 5), 0)
#         edged = cv2.Canny(grayscaled, 150, 200)
#         contours, _ = cv2.findContours(
#             edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
#         matched_contours = [c.astype(int) for c in contours if (lambda contour: len(
#             cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)) == 4)(c)]
#         big_contour = max(matched_contours, key=cv2.contourArea, default=[])

#         contoured = cv2.drawContours(
#             grayscaled, big_contour, -1, (0, 255, 0), 2)

#         cv2.imshow('frame',contoured)

#     def __del__(self):
#         self.cap.release()
#         cv2.destroyAllWindows()


# reader = ImageReader("")
# reader.show()

# def preprocessImg(img) -> np.ndarray:
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#     blurred = cv2.GaussianBlur(gray, (5, 5), 0)
#     _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
#     contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#     if not contours: return img
#     contours = sorted(contours, key=cv2.contourArea, reverse=True)
#     for contour in contours:
#      peri = cv2.arcLength(contour, True)
#      approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
#      if len(approx) == 4:
#         return self._four_point_transform(img, approx.reshape(4, 2))
#     return img

torch.set_default_device("cpu")
IMG_HEIGHT = 32
IMG_WIDTH = 128
model = NeuralEngine()

transform = transforms.Compose(
    [
        transforms.ToPILImage(),
        transforms.Grayscale(),
        transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ]
)

<<<<<<< HEAD
# # contours, _ = cv2.findContours(
# #     edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
# # matched_contours = [c for c in contours if (lambda contour: len(
# #     cv2.approxPolyDP(contour, 0.018 * cv2.arcLength(contour, True), True)) == 4)(c)]

# # big_contour = max(matched_contours, key=cv2.contourArea)


# # mask = np.zeros_like(grayscaled)
# # cv2.drawContours(mask, [big_contour], -1, 255, cv2.FILLED)

# # contoured = cv2.drawContours(grayscaled, matched_contours, -1, (0, 255, 0), 2)
# # contoured = cv2.bitwise_and(contoured, contoured, mask=mask)

# # ret, processed_img = cv2.threshold(
# #     np.array(contoured), 150, 255, cv2.THRESH_BINARY)

# # cv2.imshow('car', processed_img)

# # text = pytesseract.image_to_string(
# #     processed_img, config="--psm 7 --oem 3 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", lang='eng')
# # print("Recognised number is:", text)
# # cv2.waitKey(0)
# # cv2.destroyAllWindows()

img = cv2.imread("./static/3.jpg", cv2.IMREAD_COLOR)
img = cv2.resize(np.array(img), dsize=(600, 400))
img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

engine = NeuralEngine()
print(engine.res(torch.from_numpy(img).float()))
cv2.imshow("recognized", img)


# picam2 = picamera2.Picamera2()
# picam2.set_controls({'ColourGains': (0.8,1.2)})
# picam2.start()

# while True:
#     frame = picam2.capture_array()

#     frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#     cv2.imshow('camera feed', frame)
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# cv2.destroyAllWindows()
# picam2.stop()
=======
a = cv2.imread("static/3.jpg")
model.show(transform(cv2.imread("static/3.jpg")).unsqueeze(0))
>>>>>>> 6c9b1d74ecb478264c9f52783b2afdac54fa7979
