import numpy as np
import tonic
from PIL import Image
import imageio.v2 as imageio

dataset = tonic.datasets.DVSGesture(save_to="../Datasets/DVSGESTURE", train=True)
sample_index = 500
events, label = dataset[sample_index]

to_frame = tonic.transforms.ToFrame(
    sensor_size=tonic.datasets.DVSGesture.sensor_size,
    n_time_bins=50,
)
frames = to_frame(events)
# Palette indices: background, negative, positive, both polarities.
palette = [
    15, 23, 42,      # navy
    251, 146, 60,    # orange
    56, 189, 248,    # blue
    255, 255, 255,   # white
]

images = []
for negative, positive in frames:
    pixels = (negative > 0).astype(np.uint8)
    pixels += 2 * (positive > 0).astype(np.uint8)
    image = Image.fromarray(pixels).convert("P")
    image.putpalette(palette)
    images.append(image.resize((512, 512), Image.Resampling.NEAREST))
filename = f"dvsgesture_class_{label}.mp4"

with imageio.get_writer(
    filename,
    fps=20,
    codec="libx264",
    pixelformat="yuv420p",
    macro_block_size=1,
    output_params=["-movflags", "+faststart"],
    format="FFMPEG"
) as writer:
    for frame in images:
        writer.append_data(np.asarray(frame.convert("RGB")))

print(f"Saved {filename}")