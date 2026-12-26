## particle
A particle is foreign material resting on the wafer surface. Commonly suggested sources include deposition chambers, wafer handling and incomplete cleaning. An image alone cannot establish which.

## scratch
A scratch is a long, thin line of surface damage. Common candidates are mechanical handling and chemical mechanical polishing. An image alone cannot establish which.

## crack
A crack is a jagged, often branching fracture. Thermal or mechanical stress are common candidates. Cracks can propagate, which is why the prototype weights them highest.

## pattern irregularity
A pattern irregularity is a distorted or bridged circuit structure. Lithography and etch process variation are common candidates.

## missing structure
A missing or malformed structure is a feature that should be present but is absent or incomplete. Lithography, etch or lift-off problems are common candidates.

## unknown anomaly
An unknown anomaly is a region that differs from normal images but matches no trained defect class. It is deliberately not given a known category.

## severity score
The severity score is a prototype risk estimate from 0 to 100 combining area, category, shape and location. It has not been validated against engineering criteria.

## anomaly score
The anomaly score is the distance between image features and the normal-image memory bank (PatchCore). Above the threshold, the image differs from the normal images used to build the bank.

## confidence
Model confidence is not a probability that the defect is physically real. It only ranks how strongly the model matched a class.

## measurements
Area is the number of mask pixels, perimeter follows the mask boundary, and circularity is 4πA/P². Physical units appear only when a pixels-per-micrometre calibration is supplied.
