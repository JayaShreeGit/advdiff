import numpy as np
from PIL import Image
import os

NPZ = os.path.join('advdiff', 'AdvDiff.npz')
OUT = os.path.join('advdiff', 'samples_png')
os.makedirs(OUT, exist_ok=True)

z = np.load(NPZ)
# guess images array is first array
imgs = z[z.files[0]]   # shape (N,H,W,C)
labels = z[z.files[1]] if len(z.files) > 1 else None

# convert floats in [0,1] to uint8
def to_pil(img):
    arr = (img * 255.0).round().astype('uint8')
    if arr.shape[2] == 1:
        arr = arr[:,:,0]
    return Image.fromarray(arr)

N = min(20, imgs.shape[0])
for i in range(N):
    img = imgs[i]
    pil = to_pil(img)
    fname = f'sample_{i:03d}'
    if labels is not None:
        fname += f'_lbl{int(labels[i])}'
    fname += '.png'
    pil.save(os.path.join(OUT, fname))
print('wrote', N, 'images to', OUT)