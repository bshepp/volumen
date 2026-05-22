"""Upload nnU-Net model weights to Kaggle Models.

Creates a Kaggle Model with the nnU-Net checkpoint files needed for inference.
Uses the Kaggle v2 API (metadata-file based).

Usage:
    python scripts/upload_kaggle_model.py
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

OWNER = "briansheppard"
MODEL_SLUG = "vesuvius-nnunet"
MODEL_TITLE = "Vesuvius nnU-Net Surface Detection"
INSTANCE_SLUG = "default"
FRAMEWORK = "pyTorch"
LICENSE = "CC BY-SA 4.0"

NNUNET_DIR = Path(r"f:\kaggle\vesuvius_challenge\outputs_aws\nnunet")

FILES_TO_UPLOAD = {
    "plans.json": NNUNET_DIR / "plans.json",
    "dataset.json": NNUNET_DIR / "dataset.json",
    "dataset_fingerprint.json": NNUNET_DIR / "dataset_fingerprint.json",
    "fold_all/checkpoint_best.pth": NNUNET_DIR / "fold_all" / "checkpoint_best.pth",
    "fold_all/checkpoint_final.pth": NNUNET_DIR / "fold_all" / "checkpoint_final.pth",
    "fold_all/debug.json": NNUNET_DIR / "fold_all" / "debug.json",
}


def main():
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    print("Authenticated with Kaggle API")

    existing = api.model_list(owner=OWNER)
    model_exists = any(m.slug == MODEL_SLUG for m in existing)

    with tempfile.TemporaryDirectory() as staging:
        staging_path = Path(staging)

        for dest_rel, src_path in FILES_TO_UPLOAD.items():
            dest = staging_path / dest_rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not src_path.exists():
                print(f"  WARNING: {src_path} not found, skipping")
                continue
            size_mb = src_path.stat().st_size / (1024 * 1024)
            print(f"  Staging {dest_rel} ({size_mb:.1f} MB)")
            shutil.copy2(str(src_path), str(dest))

        if not model_exists:
            print(f"\nCreating model {OWNER}/{MODEL_SLUG}...")
            model_meta = {
                "ownerSlug": OWNER,
                "title": MODEL_TITLE,
                "slug": MODEL_SLUG,
                "subtitle": "nnU-Net v2 3D surface detection for Vesuvius Challenge",
                "isPrivate": False,
                "description": (
                    "nnU-Net v2 (3d_fullres, PlainConvUNet) trained for 200 epochs "
                    "on the Vesuvius Challenge Surface Detection dataset. "
                    "6-stage encoder, 128^3 patches, Dice+CE loss with deep supervision."
                ),
                "publishTime": "",
                "provenanceSources": "",
            }
            meta_path = staging_path / "model-metadata.json"
            meta_path.write_text(json.dumps(model_meta, indent=2))
            api.model_create_new(str(staging_path))
            print("Model created!")

        print(f"\nCreating instance '{INSTANCE_SLUG}' with model files...")
        instance_meta = {
            "ownerSlug": OWNER,
            "modelSlug": MODEL_SLUG,
            "instanceSlug": INSTANCE_SLUG,
            "framework": FRAMEWORK,
            "overview": (
                "nnU-Net v2 PlainConvUNet (3D), 6 stages [32,64,128,256,320,320], "
                "128^3 patches, trained 200 epochs on 786 volumes. "
                "Best EMA pseudo Dice: 0.4676. "
                "Includes checkpoint_best.pth, checkpoint_final.pth, and plans.json."
            ),
            "usage": "",
            "licenseName": LICENSE,
            "fineTunable": True,
            "trainingData": [],
            "modelInstanceType": "Unspecified",
            "baseModelInstanceId": 0,
            "externalBaseModelUrl": "",
        }
        inst_meta_path = staging_path / "model-instance-metadata.json"
        inst_meta_path.write_text(json.dumps(instance_meta, indent=2))

        try:
            result = api.model_instance_create(
                str(staging_path), dir_mode="tar"
            )
            print(f"Instance created and files uploaded! Result: {result}")
        except Exception as e:
            if "already exists" in str(e).lower() or "409" in str(e):
                print(f"Instance already exists, creating new version...")
                model_instance_str = (
                    f"{OWNER}/{MODEL_SLUG}/{FRAMEWORK}/{INSTANCE_SLUG}"
                )
                result = api.model_instance_version_create(
                    model_instance_str,
                    str(staging_path),
                    version_notes="nnU-Net 200 epoch checkpoint (best + final)",
                    dir_mode="tar",
                )
                print(f"New version uploaded! Result: {result}")
            else:
                raise

    print(f"\nDone! Model at: https://www.kaggle.com/models/{OWNER}/{MODEL_SLUG}")
    kaggle_path = (
        f"/kaggle/input/models/{OWNER}/{MODEL_SLUG}/{FRAMEWORK}/{INSTANCE_SLUG}/1"
    )
    print(f"Notebook MODEL_DIR: '{kaggle_path}'")


if __name__ == "__main__":
    main()
