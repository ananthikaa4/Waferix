# Annotation guidelines

For labelling real images in CVAT, Label Studio or Roboflow.

## Classes

| ID | Class | Label when |
|---|---|---|
| 0 | particle | Foreign material sitting on the surface |
| 1 | scratch | A long, smooth, thin line of surface damage |
| 2 | crack | A jagged or branching fracture |
| 3 | pattern_irregularity | A structure is distorted, bridged or misshapen |
| 4 | missing_structure | A feature that should exist is absent or largely absent |

## Rules

1. One box and one mask per connected defect. Two separate defects get two labels.
2. Draw the box tight around the visible defect.
3. Masks cover changed pixels only, not the surrounding pattern.
4. If the class is unclear, leave the image out of supervised training.
5. Do not label harmless brightness or noise variation.

## Quality checks

- Have a second annotator label at least 10% of images and compare mask IoU.
- Check that every mask matches its image size and every label ID is 0 to 4.
- Split train, validation and test by wafer or batch, never by tile.
