from typing import Tuple
import cv2
import numpy as np
import random
import picamera2
import torch
import torch.nn as nn
from torchvision import transforms
import torch.ao.quantization.quantize_fx as quantize_fx
from torch.ao.quantization import QConfigMapping
import torch.nn.functional as f
import re
from abc import ABC, abstractmethod
from numpy.typing import NDArray
from numpy import uint8
from cv2_enumerate_cameras import enumerate_cameras
import cv2_enumerate_cameras
from cv2.videoio_registry import getBackendName
from ultralytics import Yolo

IMG_HEIGHT = 32
IMG_WIDTH = 128
ALPHABET: str = "0123456789ABCEHIKMOPTX"

regexTypes = [
    ("Old car plate", re.compile(r"\d{4}[a-zA-Z]{2}\d")),
    ("Modern car plate", re.compile(r"[a-zA-Z]\d{3}[a-zA-Z]{2}\d")),
    ("Electro car plate", re.compile(r"[a-zA-Z]{3}\d{4}")),
    ("Truck plate", re.compile(r"[a-zA-Z]{2}\d{5}")),
    ("Electro truck plate", re.compile(r"[a-zA-Z]{3}\d{4}")),
    ("Trailer number plates", re.compile(r"[a-zA-Z]\d{4}[a-zA-z]\d")),
]


def recognizeType(predicted: str) -> str:
    for regex in regexTypes:
        if re.search(regex[1], predicted):
            return regex[0]
    return "Not recognized type"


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

    def analyze(self, img) -> tuple[str, float]:
        # type: ignore
        return self.decode(self.model(self.transform(img).unsqueeze(0)))

    def decode(self, preds: torch.Tensor) -> tuple:
        probs = f.softmax(preds, dim=2)
        max_probs, max_inds = torch.max(probs, dim=2)

        max_inds = max_inds.permute(1, 0)[0]
        max_probs = max_probs.permute(1, 0)[0]
        decoded_seq = []
        confidences = []
        last_char_idx = 0

        for i, char_idx in enumerate(max_inds):
            char_idx = char_idx.item()

            if char_idx != 0 and char_idx != last_char_idx:
                decoded_seq.append(self.int_to_char.get(
                    char_idx, ""))  # type: ignore

                confidences.append(max_probs[i].item())

            last_char_idx = char_idx

        final_text = "".join(decoded_seq)

        if confidences:
            avg_confidence = sum(confidences) / len(confidences)
        else:
            avg_confidence = 0.0
        # print(avg_confidence)
        return final_text, avg_confidence  # type: ignore


class CameraCapture(ABC):
    @abstractmethod
    def capture_array(self) -> tuple[NDArray[uint8], bool]:
        pass

    @abstractmethod
    def is_open(self) -> bool:
        pass


class PiCamera(CameraCapture):
    def __init__(self):
        self.cap = picamera2.Picamera2()
        self.cap.start()

    def is_open(self):
        return self.cap.is_open

    def capture_array(self) -> tuple[NDArray[uint8], bool]:
        try:
            return self.cap.capture_array(wait=False).get_result(), True
        except (TimeoutError):
            return cv2.imread("static/error.jpg"), False  # type: ignore


class Camera(CameraCapture):
    def __init__(self):
        self.is_gstreamer = False
        self.reopen()

    def is_open(self) -> bool:
        if not self.is_gstreamer:
            return self.cap.isOpened()
        else:
            return self.cap.is_open

    def capture_array(self) -> tuple[NDArray[uint8], bool]:
        if self.is_gstreamer:
            try:
                return self.cap.capture_array(wait=False).get_result(), True
            except (TimeoutError):
                return cv2.imread("static/error.jpg"), False
        else:
            ret, img = self.cap.read()
            if not ret:
                return cv2.imread("static/error.jpg"), False
            return img, True

    def reopen(self):
        for camera in enumerate_cameras():
            if not "cfe" in camera.name:
                self.cap = cv2.VideoCapture(camera.index)
                if self.cap.isOpened():
                    break
            else:
                self.is_gstreamer = True
                self.cap = picamera2.Picamera2()
                self.cap.start()
                if self.cap.is_open:
                    break
class YOLODetector:
    """Обертка для модели детекции YOLO."""
    def __init__(self, model_path: str, device: torch.device):
        self.model = YOLO(model_path)
        self.model.to(device)
        self.device = device
        print("✅ Детектор YOLO успешно загружен.")

    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        detections = self.model.predict(frame, verbose=False, device=self.device)
        results = []
        for det in detections[0].boxes.data:
            x1, y1, x2, y2, conf, _ = det.cpu().numpy()
            if conf >= 0.6:
                results.append({ "bbox": [int(x1), int(y1), int(x2), int(y2)], "confidence": float(conf) })
        return results
        
    def track(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        detections = self.model.track(frame, persist=True, verbose=False, device=self.device)
        results = []
        if detections[0].boxes.id is None:
            return results
            
        track_ids = detections[0].boxes.id.int().cpu().tolist()
        boxes = detections[0].boxes.xyxy.cpu().numpy()
        confs = detections[0].boxes.conf.cpu().numpy()

        for box, track_id, conf in zip(boxes, track_ids, confs):
             if conf >= 0.6:
                results.append({
                    "bbox": [int(box[0]), int(box[1]), int(box[2]), int(box[3])],
                    "confidence": float(conf),
                    "track_id": track_id
                })
        return results

class ImageReader:
    def __init__(self, engine: NeuralEngine):
        self.engine = engine
        self.cap = Camera()
        self.wr_four = cv2.VideoWriter_fourcc(*"MJPG")
        self.out = cv2.VideoWriter('out2.avi', self.wr_four, 20.0, (600, 400))
        if not self.cap.is_open:
            print("God, why")
            exit()

    def show(self):
        while True:
            frame, ret = self.cap.capture_array()
            if not ret:
                cv2.imshow("error", frame)
                self.cap.reopen()
                if cv2.waitKey(1) == ord("q"):
                    return
                continue
            frame = cv2.resize(frame, (600, 400))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.process(frame)
            if cv2.waitKey(1) == ord("q"):
                return

    def adjust_gamma(self, image, gamma=1.5):
        invGamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** invGamma) * 255
                         for i in np.arange(0, 256)]).astype("uint8")
        return cv2.LUT(image, table)

    def process(self, img):
        # grayscaled = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # gray_gamma = self.adjust_gamma(grayscaled, gamma=1.5)
        # clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        # gray_clahe = clahe.apply(gray_gamma)

        # grayscaled = cv2.bilateralFilter(grayscaled, 11, 17, 17)
        # edged = cv2.Canny(grayscaled, 20, 200)
        # contours, _ = cv2.findContours(
        #     edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE
        # )
        grayscaled = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        grayscaled = cv2.equalizeHist(grayscaled)

        # grayscaled = cv2.bilateralFilter(grayscaled, 11, 17, 17)
        grayscaled = cv2.GaussianBlur(grayscaled, (3, 3), 0)

        edged = cv2.Canny(grayscaled, 30, 150)
        contours, _ = cv2.findContours(
            edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE
        )
        matched_contours = []

        for c in contours:
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            if len(approx) == 4:
                x, y, w, h = cv2.boundingRect(approx)
                aspect_ratio = w / h
                if 2.0 <= aspect_ratio <= 6.0 and w > 50 and h > 10:
                    matched_contours.append(c)

        roi = grayscaled
        contoured = img
        big_contour = max(matched_contours,
                          key=cv2.contourArea, default=np.array([]))
        if big_contour.any():
            x, y, w, h = cv2.boundingRect(big_contour)  # type: ignore
            roi = img[y: y + h, x: x + w]
            prediction, confidence = self.engine.analyze(roi)
            contoured = cv2.drawContours(
                img, big_contour, -1, (0, 255, 0), 2)  # type: ignore
            cv2.putText(
                contoured,
                prediction,
                (x + w // 2 - 40, y - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 0),
            )
            cv2.putText(
                contoured,
                recognizeType(prediction),
                (x + w // 2 - 50, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 0),
            )
            # type: ignore
            if confidence < 0.6:
                cv2.putText(
                    contoured,
                    "(Model is not confident enough)",
                    (x + w // 2 - 50, y - 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 0, 0),
                )
        self.out.write(contoured)
        cv2.imshow("frame", contoured)


torch.set_default_device("cpu")
model = NeuralEngine()
reader = ImageReader(model)
# a = cv2.imread("static/sample.jpg")
reader.process(cv2.imread("static/sample.jpg"))
reader.show()
