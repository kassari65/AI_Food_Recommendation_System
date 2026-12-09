from pathlib import Path
import modal

BASE = Path(__file__).parent

app = modal.App("aichef-food-recommendation")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .run_commands(
        "pip install --no-cache-dir torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu"
    )
    .pip_install(
        "flask==3.1.2",
        "ultralytics==8.4.63",
        "transformers==4.46.3",
        "underthesea==9.5.0",
        "scikit-learn==1.7.2",
        "numpy==1.26.4",
        "pillow==11.3.0",
    )
    .env(
        {
            "HF_HOME": "/root/.cache/huggingface",
            "YOLO_CONFIG_DIR": "/tmp/ultralytics",
        }
    )
    # Tải sẵn PhoBERT và khởi tạo underthesea vào image để không phải tải lại khi cold start
    .run_commands(
        'python -c "'
        "from transformers import AutoTokenizer, AutoModel; "
        "from underthesea import word_tokenize; "
        "AutoTokenizer.from_pretrained('vinai/phobert-base-v2'); "
        "AutoModel.from_pretrained('vinai/phobert-base-v2'); "
        "word_tokenize('bắp cải cà rốt', format='text')"
        '"'
    )
    # Đóng gói sẵn model + dataset + vector cache vào layer image (tránh upload lại mỗi lần sửa code)
    .add_local_file(BASE / "models" / "best.pt", "/app/models/best.pt", copy=True)
    .add_local_file(
        BASE / "datasets" / "cookpad_dataset_cleaned.json",
        "/app/datasets/cookpad_dataset_cleaned.json",
        copy=True,
    )
    .add_local_file(
        BASE / "cache" / "recipe_vectors_cache.pkl",
        "/app/cache/recipe_vectors_cache.pkl",
        copy=True,
    )
    .add_local_file(
        BASE / "cache" / "recipe_vectors_cache.meta.json",
        "/app/cache/recipe_vectors_cache.meta.json",
        copy=True,
    )
    # Gắn code & giao diện (thay đổi nhanh mà không phải build lại layer nặng phía trên)
    .add_local_file(BASE / "app.py", "/app/app.py")
    .add_local_file(BASE / "yolo_recipe_xai.py", "/app/yolo_recipe_xai.py")
    .add_local_file(BASE / "templates" / "index.html", "/app/templates/index.html")
    .add_local_file(BASE / "static" / "template.jpg", "/app/static/template.jpg")
)


@app.function(
    image=image,
    cpu=2.0,
    memory=4096,
    scaledown_window=300,
    timeout=300,
)
@modal.wsgi_app()
def web():
    import os
    import sys

    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, "/app")
    from app import app as flask_app

    return flask_app
