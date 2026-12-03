"""CyNoLitter litter detector - thesis prototype.

Upload a photo, get the detected litter boxes and an item count.
Run:  pip install ultralytics gradio
      python app.py            (then open the link it prints)
Put the trained TPB weights next to this file as best.pt
(Kaggle: notebook 04-cross-dataset, Output tab, yolo26m_TPB/best.pt).
"""
import os
import time
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from ultralytics import YOLO

HERE = Path(__file__).parent
LITTER_WEIGHTS = os.environ.get('LITTER_WEIGHTS', str(HERE / 'best.pt'))
PERSON_WEIGHTS = os.environ.get('PERSON_WEIGHTS', 'yolo26m.pt')   # COCO model, downloaded automatically
PERSON_CONF, PERSON_IOA = 0.40, 0.60                              # same as the thesis (E6)

litter_model = YOLO(LITTER_WEIGHTS)
person_model = YOLO(PERSON_WEIGHTS)


def ioa(a, b):
    """Share of each box in a that lies inside each box in b."""
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(2)
    return inter / ((a[:, 2:] - a[:, :2]).prod(1)[:, None] + 1e-9)


def detect(image, conf, use_filter):
    if image is None:
        return None, 'Upload a photo first.'
    image = ImageOps.exif_transpose(image).convert('RGB')
    t0 = time.time()
    r = litter_model.predict(image, imgsz=640, conf=conf, verbose=False)[0]
    boxes = r.boxes.xyxy.cpu().numpy()
    scores = r.boxes.conf.cpu().numpy()
    people = np.zeros((0, 4))
    removed = 0
    if use_filter and len(boxes):
        people = person_model.predict(image, imgsz=640, conf=PERSON_CONF, classes=[0], verbose=False)[0].boxes.xyxy.cpu().numpy()
        if len(people):
            keep = ioa(boxes, people).max(1) < PERSON_IOA
            removed = int((~keep).sum())
            boxes, scores = boxes[keep], scores[keep]
    ms = (time.time() - t0) * 1000

    out = image.copy()
    d = ImageDraw.Draw(out)
    lw = max(2, out.width // 300)
    for b in people:
        d.rectangle(b.tolist(), outline=(0, 120, 255), width=lw)
    for b, s in zip(boxes, scores):
        d.rectangle(b.tolist(), outline=(230, 30, 30), width=lw)
        d.text((b[0] + lw, b[1] + lw), f'{s:.2f}', fill=(230, 30, 30))

    n = len(boxes)
    level = 'clean' if n == 0 else 'light' if n <= 5 else 'moderate' if n <= 20 else 'heavy'
    text = (f'Litter items detected: {n}\n'
            f'Litter level: {level}\n'
            f'Boxes removed by the person filter: {removed}\n'
            f'Processing time: {ms:.0f} ms')
    return out, text


demo = gr.Interface(
    fn=detect,
    inputs=[gr.Image(type='pil', label='Photo'),
            gr.Slider(0.05, 0.9, value=0.25, step=0.05, label='Confidence threshold'),
            gr.Checkbox(value=True, label='Ignore people (person filter)')],
    outputs=[gr.Image(type='pil', label='Detections (red = litter, blue = person)'),
             gr.Textbox(label='Result', lines=4)],
    title='CyNoLitter Litter Detector',
    description='Upload a photo of a picnic area, beach or roadside. The model marks each litter item and counts them. '
                'Thesis prototype: YOLO26m trained on TACO, PlastOPol and BePLi.',
    flagging_mode='never',
)

if __name__ == '__main__':
    demo.launch()
