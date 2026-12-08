"""시뮬레이터 잠재 취향용 상품 임베딩 만들기 (simulator/taste.py 가 읽는 폴더).

두 가지 모드 — 실험 조건 (b) · (c) 에 하나씩:

  (c) 독립 인코더 — 기본, 권장. 서비스가 쓰지 않는 DINOv2 로 상품 사진을 임베딩한다.
      python -m simulator.build_taste_embeddings --images data/dev_subset/images --out data/taste/dinov2_small
      (images/{source}/{item_id}.jpg 폴더 또는 같은 구조의 images.zip)
      필요: torch · transformers · pillow. 10만 장은 GPU(Colab)에서 수 분, CPU 에서는 1 ~ 2시간 걸린다.

  (b) 서비스 인코더 — 비교용 상한. 서비스 임베딩(Marqo-FashionSigLIP → PCA 256, data/embeddings/v2)을 그대로 변환한다.
      python -m simulator.build_taste_embeddings --from-service-embeddings data/embeddings/v2 --out data/taste/fashionsiglip
      info.json 에 shares_service_encoder=true 가 남아, 이 조건의 결과는 "서비스 모델에 유리한 상한"으로 표시된다.

결과 폴더: embeddings.npy (float32, L2 정규화) · keys.json ("source:item_id") · info.json
"""
from __future__ import annotations

import argparse
import io
import json
import time
from datetime import date
from pathlib import Path
from zipfile import ZipFile

import numpy as np

SERVICE_ENCODER_MARKERS = ("fashionsiglip", "fashion-siglip", "marqo")


def _write(out: Path, embeddings: np.ndarray, keys: list[str], info: dict) -> dict:
    embeddings = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    keep = (norms[:, 0] > 0) & np.isfinite(embeddings).all(axis=1)
    embeddings, keys = embeddings[keep] / norms[keep], [k for k, ok in zip(keys, keep) if ok]
    out.mkdir(parents=True, exist_ok=False)
    np.save(out / "embeddings.npy", embeddings)
    (out / "keys.json").write_text(json.dumps(keys), encoding="utf-8")
    info = {**info, "rows": len(keys), "dim": int(embeddings.shape[1]), "dropped_invalid": int((~keep).sum()),
            "created": date.today().isoformat(), "normalization": "L2"}
    (out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


def list_images(images: Path) -> list[tuple[str, callable]]:
    """[(item_key, bytes 읽기 함수)] — images/{source}/{item_id}.jpg 폴더 또는 images.zip."""
    entries = []
    if images.is_dir():
        for path in sorted(images.glob("*/*.jpg")):
            entries.append((f"{path.parent.name}:{int(path.stem)}", path.read_bytes))
    elif images.suffix == ".zip":
        z = ZipFile(images)
        for name in sorted(z.namelist()):
            parts = Path(name).parts
            if name.endswith(".jpg") and len(parts) >= 2 and parts[-1][:-4].isdigit():
                entries.append((f"{parts[-2]}:{int(parts[-1][:-4])}", lambda n=name: z.read(n)))
    else:
        raise SystemExit(f"{images}: images/{{source}}/{{item_id}}.jpg 폴더나 images.zip 이 필요합니다")
    if not entries:
        raise SystemExit(f"{images}: 사진이 없습니다")
    return entries


def from_images(images: Path, out: Path, model_name: str, batch_size: int, limit: int | None) -> dict:
    import torch
    from PIL import Image, ImageOps
    from transformers import AutoImageProcessor, AutoModel

    if any(m in model_name.lower() for m in SERVICE_ENCODER_MARKERS):
        raise SystemExit("서비스와 같은 인코더는 --from-service-embeddings 로 만드세요 (조건 b 표시를 남기기 위해)")
    entries = list_images(images)[:limit] if limit else list_images(images)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    keys, chunks, failed = [], [], []
    started = time.perf_counter()
    for start in range(0, len(entries), batch_size):
        batch_keys, pictures = [], []
        for key, read in entries[start:start + batch_size]:
            try:
                pictures.append(ImageOps.exif_transpose(Image.open(io.BytesIO(read()))).convert("RGB"))
                batch_keys.append(key)
            except Exception as error:                              # 깨진 사진은 건너뛰고 센다 (taste 0.5 중립)
                failed.append({"item_key": key, "error": type(error).__name__})
        if not pictures:
            continue
        with torch.inference_mode():
            inputs = processor(images=pictures, return_tensors="pt").to(device)
            hidden = model(**inputs).last_hidden_state
            # DINOv2 관례: CLS 토큰과 패치 토큰 평균을 이어 붙인다 (전역 모양 + 질감)
            vectors = torch.cat([hidden[:, 0], hidden[:, 1:].mean(dim=1)], dim=1)
        chunks.append(vectors.float().cpu().numpy())
        keys += batch_keys
        done = min(start + batch_size, len(entries))
        if done % (batch_size * 20) < batch_size or done == len(entries):
            print(f"[{done}/{len(entries)}] {time.perf_counter() - started:.0f}s", flush=True)
    info = {"encoder": model_name, "shares_service_encoder": False, "mode": "images",
            "pooling": "concat(CLS, mean(patch tokens))", "source_images": str(images), "failed_images": len(failed),
            "device": device, "elapsed_sec": round(time.perf_counter() - started, 1)}
    return _write(out, np.concatenate(chunks), keys, info)


def from_service(directory: Path, out: Path) -> dict:
    import pandas as pd

    meta = json.loads((directory / "info.json").read_text(encoding="utf-8"))
    catalog = pd.read_parquet(directory / "catalog.parquet")
    matrix = np.load(directory / "image_pca256.npy", mmap_mode="r")
    has = np.load(directory / "has_image.npy") if (directory / "has_image.npy").exists() else np.ones(len(catalog), bool)
    if not (len(catalog) == len(matrix) == len(has)):
        raise SystemExit("catalog.parquet · image_pca256.npy · has_image.npy 행 수가 다릅니다")
    rows = np.flatnonzero(has.astype(bool))
    keys = [f"{s}:{int(i)}" for s, i in zip(catalog.source.to_numpy()[rows], catalog.item_id.to_numpy()[rows])]
    info = {"encoder": meta.get("image_model", "service image encoder"), "shares_service_encoder": True,
            "mode": "service_embeddings", "source_embeddings": str(directory),
            "warning": "same encoder as the service model: favorable upper bound, not a fair test"}
    return _write(out, np.asarray(matrix[rows]), keys, info)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="새 폴더 (덮어쓰지 않음)")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--images", type=Path, help="(c) images/{source}/{item_id}.jpg 폴더 또는 images.zip")
    mode.add_argument("--from-service-embeddings", type=Path, help="(b) 서비스 임베딩 폴더 (data/embeddings/v2)")
    ap.add_argument("--model", default="facebook/dinov2-small", help="(c) Hugging Face 이미지 모델 (기본 DINOv2 ViT-S/14)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None, help="앞에서 N장만 (점검용)")
    args = ap.parse_args()
    if args.out.exists():
        ap.error(f"{args.out} 이미 있음 — 새 폴더를 주세요")
    info = (from_images(args.images, args.out, args.model, args.batch_size, args.limit) if args.images
            else from_service(args.from_service_embeddings, args.out))
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
