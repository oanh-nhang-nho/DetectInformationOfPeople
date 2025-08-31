import torch, torchvision, cv2
from PIL import Image
import fastapi, uvicorn
import ultralytics

print("torch:", torch.__version__, "cuda:", torch.cuda.is_available())
print("torchvision:", torchvision.__version__)
print("opencv:", cv2.__version__)
print("Pillow:", Image.__version__)
print("fastapi:", fastapi.__version__)
print("uvicorn:", uvicorn.__version__)
print("ultralytics:", ultralytics.__version__)
