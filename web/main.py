# webapp/main.py
from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from typing import List, Tuple
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from src.model import HairPoseNet
import io, time, base64
import torch
import torchvision.transforms as T
import numpy as np
import cv2
from PIL import Image
from ultralytics import YOLO  # YOLOv8 (Ultralytics)
import os, sys

# Lấy thư mục gốc của project (nhảy từ web/ ra ngoài DETECTPSandExtract/)
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# Thêm vào sys.path
sys.path.append(BASE_DIR)
app = FastAPI(title="DETECTPS - AI Analysis Platform")
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
RESULT_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
# Mount static + uploads + results
#app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="index.html")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")
app.mount("/results", StaticFiles(directory=RESULT_DIR), name="results")
#print("BASE_DIR added to sys.path:", BASE_DIR)

# ==== Storage folders ====
UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
RESULT_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- Nạp mô hình ---
# YOLO phát hiện người (COCO class 0 = person)
yolo = YOLO("models/yolov8n.pt")  # thay bằng checkpoint người của bạn nếu có
# Phân loại thuộc tính
attr_model = HairPoseNet(num_posture=2, num_hair=3).to(DEVICE)  # điều chỉnh theo model bạn định nghĩa
state = torch.load("models/model_best.pt", map_location=DEVICE)
# Tùy bạn lưu state_dict trực tiếp hay chứa trong dict:
if "state_dict" in state:
    attr_model.load_state_dict(state["state_dict"])
else:
    attr_model.load_state_dict(state)
attr_model.eval()

# Chuẩn hoá ảnh đầu vào cho ResNet18
tfm = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

POSE_LABELS = ["sitting", "standing"]        # đảm bảo đúng thứ tự khi train
HAIR_LABELS = ["black", "brown", "blonde"]

@torch.inference_mode()
def infer_image(pil_img: Image.Image, return_annotated=True):
    """
    Trả về:
      boxes: List[[x1,y1,x2,y2]]
      attrs: List[{"pose":..., "hair":..., "score": float}]
      annotated_bgr: ảnh đã vẽ bbox (BGR - dùng cho OpenCV)
    """
    # YOLO detect người (classes=[0] => person)
    yolo_res = yolo.predict(pil_img, classes=[0], conf=0.4, verbose=False)
    boxes = []
    attrs = []
    annotated_bgr = None

    if len(yolo_res) > 0:
        r = yolo_res[0]
        # xyxy: (N,4)
        xyxy = r.boxes.xyxy.cpu().numpy().astype(int) if r.boxes is not None else np.empty((0,4), dtype=int)

        if return_annotated:
            annotated_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        for i, b in enumerate(xyxy):
            x1, y1, x2, y2 = map(int, b.tolist())
            x1, y1 = max(0, x1), max(0, y1)

            crop = pil_img.crop((x1, y1, x2, y2))
            inp = tfm(crop).unsqueeze(0).to(DEVICE)
            out = attr_model(inp)

            # Tùy forward() của bạn trả về:
            if isinstance(out, (list, tuple)) and len(out) == 2:
                pose_logits, hair_logits = out
            elif isinstance(out, dict):
                pose_logits = out["pose"]
                hair_logits = out["hair"]
            else:
                raise RuntimeError("Không xác định định dạng output của HairPoseNet, hãy điều chỉnh ở đây.")

            pose_idx = int(pose_logits.argmax(1).item())
            hair_idx = int(hair_logits.argmax(1).item())
            attrs.append({
                "id": i+1,  # 🔥 thêm ID
                "bbox": [x1, y1, x2, y2],
                "pose": POSE_LABELS[pose_idx],
                "hair": HAIR_LABELS[hair_idx],
                "pose_score": float(torch.softmax(pose_logits, dim=1)[0, pose_idx].item()),
                "hair_score": float(torch.softmax(hair_logits, dim=1)[0, hair_idx].item())
            })

            if return_annotated and annotated_bgr is not None:
                cv2.rectangle(annotated_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"ID {i+1}: {attrs[-1]['pose']} | {attrs[-1]['hair']}"
                cv2.putText(annotated_bgr, label, (x1, max(0, y1-6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
    return boxes, attrs, annotated_bgr

# ---------- REST: ẢNH ----------
# API: ẢNH
# ==============================
@app.post("/analyze/image")
async def analyze_image(file: UploadFile = File(...)):
    raw = await file.read()

    # Lưu file gốc
    orig_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(orig_path, "wb") as f:
        f.write(raw)

    pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
    boxes, attrs, annotated_bgr = infer_image(pil_img, return_annotated=True)

    # Lưu file kết quả
    result_name = file.filename.rsplit(".", 1)[0] + "_out.jpg"
    result_path = os.path.join(RESULT_DIR, result_name)
    if annotated_bgr is not None:
        cv2.imwrite(result_path, annotated_bgr)

    return {
        "original_url": f"/uploads/{file.filename}",
        "processed_url": f"/results/{result_name}",
        "objects": attrs  # 🔥 trả về tất cả đối tượng
    }
# API: VIDEO
# ==============================
@app.post("/analyze/video")
async def analyze_video(file: UploadFile = File(...)):
    raw = await file.read()

    # Lưu file gốc
    orig_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(orig_path, "wb") as f:
        f.write(raw)

    cap = cv2.VideoCapture(orig_path)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    result_name = file.filename.rsplit(".", 1)[0] + "_out.mp4"
    result_path = os.path.join(RESULT_DIR, result_name)

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(result_path, fourcc, fps, (w, h))

    video_info = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        _, _, attrs, annotated = infer_image(pil, return_annotated=True)
        if annotated is not None:
            frame = annotated
        writer.write(frame)
        video_info.append(attrs)

    cap.release()
    writer.release()

    return {
        "original_url": f"/uploads/{file.filename}",
        "processed_url": f"/results/{result_name}",
        "objects": video_info[:5]
    }

# ---------- WEBSOCKET: REALTIME CAMERA ----------
@app.websocket("/ws/live")
async def ws_live(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            # Client gửi BINARY (blob JPEG/PNG)
            data = await ws.receive_bytes()
            pil_img = Image.open(io.BytesIO(data)).convert("RGB")
            t0 = time.time()
            boxes, attrs, annotated_bgr = infer_image(pil_img, return_annotated=False)
            latency_ms = int((time.time() - t0) * 1000)
            await ws.send_json({
                "boxes": boxes,
                "attributes": attrs,
                "latency_ms": latency_ms
            })
    except WebSocketDisconnect:
        return

# ==== Root route để load index.html ====
@app.get("/", include_in_schema=False)
async def root():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))