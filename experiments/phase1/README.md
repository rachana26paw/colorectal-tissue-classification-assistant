# Phase 1 Data Report

## NCT-CRC-HE-100K
- Image count: 100000
- Split: train=80002, validation=19998, seed=42

## Class counts

| Class | Count |
|---|---:|
| ADI | 10407 |
| BACK | 10566 |
| DEB | 11512 |
| LYM | 11557 |
| MUC | 8896 |
| MUS | 13536 |
| NORM | 8763 |
| STR | 10446 |
| TUM | 14317 |

## Files and image checks
- Corrupt files: 0
- Wrong-size files: 0
- Duplicate files found in checked sample: 0
- NCT files inspected: 100000 images
- NCT color sample size: 900 images
- NCT RGB mean (0-255): [188.62, 135.69, 179.84]
- NCT RGB spread (0-255): [42.42, 55.71, 40.42]

## CRC-VAL-HE-7K
- Status: FOUND
- Official download: https://zenodo.org/records/1214456/files/CRC-VAL-HE-7K.zip

The test CSV was created and locked for Phase 4.

## Limit
NCT-CRC-HE-100K has no patient IDs. Patches from the same patient or slide can appear in both train and validation.
