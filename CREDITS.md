# Credits: the real photograph

`data/real/sunset.jpg` is the only photographic asset in this repository, and the whole
real-data section is built from it.

| file | what it is | author | licence | source | changes |
| --- | --- | --- | --- | --- | --- |
| `data/real/sunset.jpg` | sunset behind a line of conifers, 1920x1280 in the original | Torsten Behrens (Tarbek, Schleswig-Holstein, Germany) | **CC BY 4.0** (<https://creativecommons.org/licenses/by/4.0/>) | Wikimedia Commons, <https://commons.wikimedia.org/wiki/File:The_image_captures_a_serene_and_dramatic_sunset_scene,_showcasing_a_silhouetted_landscape_dominated_by_tall_trees_against_a_vibrant_sky._-_Flickr_-_torstenbehrens.jpg> | resized to 960x640, re-encoded as JPEG at quality 88. No crop, no colour change, no tone adjustment |

Attribution as the licence requires: the photograph is by Torsten Behrens, used under
CC BY 4.0, resized for this repository.

## Why this photograph

A bracket only makes sense on a scene whose dynamic range does not fit in one 8-bit frame.
This one does not: the sky runs to code 249 while 7.3% of the frame sits at code 5 or below,
and the whole frame has a median of 58. It is a real sunset, photographed with a real camera,
with detail in the sky and structure in the trees.

## What is derived, and what is not

- **Real, unmodified:** every pixel of `sunset.jpg` that this project shows. It is the source
  photograph, resized and re-encoded, nothing else.
- **Derived, and labelled as derived everywhere:** the three-exposure bracket. The photograph
  is already tone-mapped by its camera, so the only honest recovery of scene radiance is to
  invert a plain power law on the code values. The bracket is then *shot* from that recovered
  radiance with the same camera model the synthetic path uses (response curve, read noise,
  shot noise, 8-bit quantisation), at exposures of -2, 0 and +2 EV relative to the photograph's
  own.

**This is not a real bracket.** It is one real photograph, with a bracket derived from it. A
photographer's real bracket would carry shadow detail that this source cannot: an 8-bit JPEG
quantises the deepest shadows to one or two code values, so no amount of fusion can recover
information that was never recorded. The README says the same thing in the results section, and
the numbers there show the consequence.
