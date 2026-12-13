"""Extract Derm Foundation embeddings with TensorFlow for every image of both domains (G1).

The SavedModel is compiled for CPU only (XLA), so this always runs on CPU, at about 6 s per
image on 4 cores. --device is accepted and ignored. Not part of the Kaggle chain (ADR 0007).
"""

import io
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from skinshift.data.common import sample_ids
from skinshift.data.loading import load_splits, split_files
from skinshift.features.backbones import local_weights
from skinshift.runtime import base_parser, load_config, start_run


def encode(path: Path, size: int) -> bytes:
    """Serialized tf.train.Example holding a PNG resized and centre-cropped to size x size."""
    import tensorflow as tf

    with Image.open(path) as image:
        rgb = image.convert("RGB")
    scale = size / min(rgb.size)
    w, h = max(size, round(rgb.width * scale)), max(size, round(rgb.height * scale))
    rgb = rgb.resize((w, h), Image.Resampling.BICUBIC)
    left, top = (w - size) // 2, (h - size) // 2
    rgb = rgb.crop((left, top, left + size, top + size))
    buffer = io.BytesIO()
    rgb.save(buffer, format="PNG")
    feature = tf.train.Feature(bytes_list=tf.train.BytesList(value=[buffer.getvalue()]))
    example = tf.train.Example(features=tf.train.Features(feature={"image/encoded": feature}))
    return example.SerializeToString()


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--weights-dir", type=Path, help="Copy of google/derm-foundation.")
    args = parser.parse_args()
    config = load_config(args.config, args.smoke)
    log = start_run(args, config, inputs=split_files(args.inputs))

    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    model_dir = local_weights(args.weights_dir, config["repo"])
    if not Path(model_dir).is_dir():
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(config["repo"])
    log.info("Derm Foundation from %s on CPU", model_dir)
    infer = tf.saved_model.load(model_dir).signatures["serving_default"]
    frame = pd.concat(load_splits(args.inputs).values(), ignore_index=True)
    paths = [args.data_dir / p for p in frame["path"]]
    size, batch = int(config["size"]), int(config["batch_size"])
    chunks = []
    for start in range(0, len(paths), batch):
        examples = [encode(p, size) for p in paths[start : start + batch]]
        output = infer(inputs=tf.constant(examples))
        chunks.append(output["embedding"].numpy().reshape(len(examples), -1))
        if (start // batch) % 20 == 0:
            log.info("images %d/%d", start + len(examples), len(paths))
    X = np.concatenate(chunks).astype(np.float32)
    if X.shape[1] != int(config["dim"]) or not np.isfinite(X).all():
        raise RuntimeError(f"Unexpected Derm Foundation features {X.shape}.")
    out = args.output_dir / "features"
    out.mkdir(exist_ok=True)
    np.savez(out / "derm_foundation.npz", ids=np.array(sample_ids(frame)), X=X)
    log.info("derm_foundation: %s. Done", X.shape)


if __name__ == "__main__":
    main()
