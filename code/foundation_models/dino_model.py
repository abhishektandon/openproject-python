import torch
from transformers import AutoImageProcessor, AutoModel
from PIL import Image
import requests
from pathlib import Path

model_id = "facebook/dinov2-base"
processor = AutoImageProcessor.from_pretrained(model_id)
model = AutoModel.from_pretrained(model_id)
model.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Get current script directory
BASE_DIR = Path(__file__).resolve().parent

# Navigate to images/session1
image_dir = BASE_DIR.parent / "images" / "session1"

print(image_dir)

# image_dir = Path("../images/session1/")  # change this
batch_size = 10
# print(image_dir)
image_paths = sorted(image_dir.glob("*.bmp"))

embeddings_dict = {}

for i in range(0, len(image_paths), batch_size):
    batch_paths = image_paths[i:i + batch_size]

    batch_images = []
    valid_paths = []

    for img_path in batch_paths:
        try:
            image = Image.open(img_path).convert("RGB")
            batch_images.append(image)
            valid_paths.append(img_path)
        except Exception as e:
            print(f"Skipping {img_path.name} due to error: {e}")

    if not batch_images:
        continue

    try:
        inputs = processor(images=batch_images, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        # CLS token embedding: shape [batch_size, hidden_dim]
        batch_embeddings = outputs.last_hidden_state[:, 0, :]

        for path, emb in zip(valid_paths, batch_embeddings):
            embeddings_dict[path.name] = emb.cpu()

        print(
            f"Processed batch {i // batch_size + 1} "
            f"with {len(valid_paths)} images"
        )

    except Exception as e:
        print(f"Batch starting at index {i} failed: {e}")

# 7. Save embeddings
output_file = "dinoV2_bmp_embeddings.pt"
torch.save(embeddings_dict, output_file)

print(f"\nStored embeddings for {len(embeddings_dict)} images in {output_file}")
