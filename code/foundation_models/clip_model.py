import open_clip
import torch
from PIL import Image
from pathlib import Path

foundational_models_list = ['hf-hub:timm/PE-Core-bigG-14-448']

# Get current script directory
BASE_DIR = Path(__file__).resolve().parent

# Navigate to images/session1
image_dir = BASE_DIR.parent / "images" / "session1"
print("Image directory:", image_dir)

image_paths = sorted(image_dir.glob("*.bmp"))
batch_size = 10

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

for model_id in foundational_models_list:
    print(f"\nLoading model: {model_id}")
    safe_model_name = model_id.replace("/", "_").replace(":", "_")
    model, _, preprocess = open_clip.create_model_and_transforms(model_id)
    model = model.to(device)
    model.eval()

    embeddings_dict = {}

    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i:i + batch_size]

        batch_images = []
        valid_paths = []

        for img_path in batch_paths:
            try:
                image = Image.open(img_path).convert("RGB")
                image_tensor = preprocess(image)
                batch_images.append(image_tensor)
                valid_paths.append(img_path)
            except Exception as e:
                print(f"Skipping {img_path.name} due to error: {e}")

        if not batch_images:
            continue

        try:
            batch_tensor = torch.stack(batch_images).to(device)

            with torch.no_grad():
                if device.type == "cuda":
                    with torch.autocast(device_type="cuda"):
                        image_features = model.encode_image(batch_tensor)
                else:
                    image_features = model.encode_image(batch_tensor)

                # Normalize features
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            for path, emb in zip(valid_paths, image_features):
                embeddings_dict[path.name] = emb.cpu()

            print(
                f"Processed batch {i // batch_size + 1} "
                f"with {len(valid_paths)} images"
            )

            batch_output_file = f"{safe_model_name}_bmp_embeddings_{i}.pt"
            torch.save(embeddings_dict, batch_output_file)

        except Exception as e:
            print(f"Batch starting at index {i} failed: {e}")

    # Save embeddings
    output_file = f"{safe_model_name}_bmp_embeddings.pt"
    torch.save(embeddings_dict, output_file)

    print(f"\nStored embeddings for {len(embeddings_dict)} images in {output_file}")