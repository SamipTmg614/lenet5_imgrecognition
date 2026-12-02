import tkinter as tk
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageOps

# ---- Same model definition as Part 2 ----
class LeNet5(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5), nn.Tanh(),
            nn.AvgPool2d(2),
            nn.Conv2d(6, 16, kernel_size=5), nn.Tanh(),
            nn.AvgPool2d(2),
            nn.Conv2d(16, 120, kernel_size=5), nn.Tanh(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(120, 84), nn.Tanh(),
            nn.Linear(84, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))

model = LeNet5()
model.load_state_dict(torch.load("lenet5.pth", map_location="cpu"))
model.eval()

# ---- Preprocessing: make the drawing look like an MNIST image ----
def preprocess(img):
    arr = np.array(img)
    if arr.max() == 0:
        return None  # nothing drawn

    # crop to the digit's bounding box
    ys, xs = np.where(arr > 0)
    img = img.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))

    # scale so the longest side is 20 px, keeping aspect ratio
    w, h = img.size
    scale = 20.0 / max(w, h)
    img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)

    # paste centered on a 28x28 black image, then pad to 32x32
    img28 = Image.new("L", (28, 28), 0)
    img28.paste(img, ((28 - img.width) // 2, (28 - img.height) // 2))
    img32 = ImageOps.expand(img28, border=2, fill=0)

    # same normalization as training
    x = torch.tensor(np.array(img32), dtype=torch.float32) / 255.0
    x = (x - 0.1307) / 0.3081
    return x.unsqueeze(0).unsqueeze(0)  # shape [1, 1, 32, 32]

# ---- GUI ----
CANVAS_SIZE = 280
BRUSH = 20

class App:
    def __init__(self, root):
        root.title("LeNet-5 digit recognizer")

        self.canvas = tk.Canvas(root, width=CANVAS_SIZE, height=CANVAS_SIZE,
                                bg="black", cursor="cross")
        self.canvas.pack(padx=10, pady=10)

        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
        self.pil_draw = ImageDraw.Draw(self.image)
        self.last = None

        self.canvas.bind("<B1-Motion>", self.draw)
        self.canvas.bind("<ButtonRelease-1>", self.release)

        self.result = tk.Label(root, text="Draw a digit", font=("Arial", 22))
        self.result.pack()
        self.details = tk.Label(root, text="", font=("Arial", 11), justify="left")
        self.details.pack(pady=5)

        tk.Button(root, text="Clear", command=self.clear, width=12).pack(pady=8)

    def draw(self, event):
        x, y = event.x, event.y
        if self.last:
            lx, ly = self.last
            self.canvas.create_line(lx, ly, x, y, fill="white",
                                    width=BRUSH, capstyle=tk.ROUND, smooth=True)
            self.pil_draw.line([lx, ly, x, y], fill=255, width=BRUSH)
        r = BRUSH / 2
        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill="white", outline="white")
        self.pil_draw.ellipse([x - r, y - r, x + r, y + r], fill=255)
        self.last = (x, y)

    def release(self, event):
        self.last = None
        self.predict()

    def predict(self):
        x = preprocess(self.image)
        if x is None:
            return
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)[0]
        top = probs.topk(3)
        self.result.config(text=f"Prediction: {top.indices[0].item()}")
        self.details.config(text="\n".join(
            f"{i.item()}: {p.item() * 100:.1f}%" for p, i in zip(top.values, top.indices)))

    def clear(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
        self.pil_draw = ImageDraw.Draw(self.image)
        self.result.config(text="Draw a digit")
        self.details.config(text="")

root = tk.Tk()
App(root)
root.mainloop()