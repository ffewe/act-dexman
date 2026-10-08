import h5py
from pathlib import Path
from PIL import Image

input_path = "/home/kira/act-dexman/runtime_logs/act_input_20261006.h5"
output_dir = Path("/home/kira/act-dexman/runtime_logs/act_input_images")
output_dir.mkdir(parents=True, exist_ok=True)

with h5py.File(input_path, "r") as f:
    images = f["images/color"]

    for index in range(min(10, len(images))):
        Image.fromarray(images[index], mode="RGB").save(
            output_dir / f"frame_{index:06d}.png"
        )
