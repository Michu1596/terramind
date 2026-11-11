import os

# huggingface_hub and its xet backend read these when first imported, so they are set before any submodule loads it.
os.environ.setdefault("HF_HOME", os.environ.get("TM_HF_HOME", "/home/mn448378/data/terramind/hf"))
os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", "0")
