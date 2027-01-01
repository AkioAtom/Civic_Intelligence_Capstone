"""Verify that all 12 original raw files are unchanged (SHA-256 checksums)."""
from __future__ import annotations

import hashlib

EXPECTED_RAW_SHA256 = {
    "data/raw/bbmp/413fa9ec-8d06-4ecb-884e-1436c5a0f5dd.csv": "ddb1cf8081dca5ed02ad0390e0cec4c86f96f73c3919c3d6cfed0e0eab49bcd2",
    "data/raw/bbmp/82f88d50-71c5-4203-92ac-5ccb5cabc7a2.csv": "a627f7d8fc806f3cb8e84723040ea7e3ac10f5c9836c8c9fa3db44001c5bde33",
    "data/raw/bbmp/9e7e6892-06b6-4fdc-967a-e4787562f155.csv": "35406ac3fe5d222565dbcb2cbd234db14a227f47e2904ac737bd0cdf60f3700b",
    "data/raw/bbmp/b0d6e9ff-5eef-48bf-ba86-985dbe8112d1.csv": "56793f672e0bef58bd0dd256245c6fae7047bb3bb1d59426ffed052385121db8",
    "data/raw/bbmp/b4dd8dd1-1628-4f35-9247-ef5afaad214d.csv": "cdba2ced038cebc3df2a65406f3c1b007d9be3ecbb95e07ba736a3c6a5d65448",
    "data/raw/bbmp/d4419a76-e2af-44b3-aa25-369c85126f0f.csv": "c942902b429cacc49371695c25c8ce89ca5092868243d0bbb3ef498e6c0120e2",
    "data/raw/boundaries/1c5bbd4e-006c-4130-b278-fd6680fef91b.kml": "83ef157474a60708df41a3b97e3a2b06d8356313485b90a8c7f6bf107833474f",
    "data/raw/boundaries/806d6b9c-e8d9-4eb0-a3a3-b2ba68ec3cda.kml": "44c721814b0bcf9faab48a09f621cb1a27cf5fc081c49d5dc1ecba0c85bee4cc",
    "data/raw/boundaries/gba-369-wards-december-2025.kml": "b61575248b0492a65d7fb06773c11a21b0e46539f4dff46f1b3021894c146c28",
    "data/raw/population/3bfa8af5-49dc-479f-8ec2-c7dbde791eef.csv": "92fd5bbc15de3c2ddc3861e19d0be59295fad2fcf111d5e35b29a84853ac2b1f",
    "data/raw/population/83390055-d933-420f-82b7-608e139336c2.csv": "06a1b1d6c4641c79373fa29c812f7e0746e626bd8b7c0249c97dc7ac7b1e0116",
    "data/raw/population/92ec504c-877e-44bf-a580-5ef8111d799f.csv": "742cb96cfb96c0f011775e2bacab0a730a6fb07a6e5c07b4cb64964a6a286c0d",
}


def test_all_twelve_raw_files_unchanged(root):
    assert len(EXPECTED_RAW_SHA256) == 12
    for relative_path, expected in EXPECTED_RAW_SHA256.items():
        path = root / relative_path
        assert path.exists(), f"Missing raw file: {relative_path}"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == expected, f"Raw file changed: {relative_path}"
