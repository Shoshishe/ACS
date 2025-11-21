import cv2
import numpy as np
import random
import picamera2
import torch
import torch.nn as nn
from torchvision import transforms
import torch.ao.quantization.quantize_fx as quantize_fx
from torch.ao.quantization import QConfigMapping

IMG_HEIGHT = 32
IMG_WIDTH = 128
ALPHABET: str = "0123456789ABCEHIKMOPTX"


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
        self.int_to_char = {i + 1: char for i, char in enumerate(ALPHABET)}
        self.int_to_char[0] = ""  # CTC Blank token
        self.transform = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Grayscale(),
                transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5]),
            ]
        )

        model_to_load = CRNN(23).eval()

        qconfig_mapping = QConfigMapping().set_global(
            torch.ao.quantization.get_default_qconfig("fbgemm")
        )
        example_inputs = (torch.randn(1, 1, IMG_HEIGHT, IMG_WIDTH),)
        model_prepared = quantize_fx.prepare_fx(
            model_to_load, qconfig_mapping, example_inputs
        )
        model_quantized = quantize_fx.convert_fx(model_prepared)

        model_quantized.load_state_dict(
            torch.load("crnn_ocr_model_int8_fx.pth", map_location="cpu")
        )

        self.model = model_quantized

    def show(self, img) -> str:
        return self.decode(self.model(self.transform(img).unsqueeze(0)))

    def decode(self, preds: torch.Tensor) -> str:
        preds = preds.permute(1, 0, 2).argmax(dim=2)[0]
        decoded_seq = []
        last_char_idx = 0
        for char_idx in preds:
            char_idx = char_idx.item()
            if char_idx != 0 and char_idx != last_char_idx:
                decoded_seq.append(self.int_to_char.get(char_idx, ""))  # type: ignore
            last_char_idx = char_idx
        return "".join(decoded_seq)


class ImageReader:
    def __init__(self, engine: NeuralEngine):
        self.engine = engine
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
        contoured = grayscaled
        big_contour = max(matched_contours, key=cv2.contourArea, default=np.array([]))
        if big_contour.any():
            x, y, w, h = cv2.boundingRect(big_contour)  # type: ignore
            roi = img[y : y + h, x : x + w]
            print(self.engine.show(roi))
            contoured = cv2.drawContours(grayscaled, big_contour, -1, (0, 255, 0), 2)  # type: ignore

        cv2.imshow("frame", contoured)


torch.set_default_device("cpu")
model = NeuralEngine()
reader = ImageReader(model)
reader.show()
