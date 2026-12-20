# HDR Exposure Fusion with Deghosting

Author: Loay Abdelgayed - ID 220469
Built for the CSE381 Computer Vision capstone, Project 10 of 18, Tier 2

A three-exposure bracket, merged into one 8-bit image that keeps the highlights and the
shadows at the same time. Each frame is linearised through a known camera response
curve, the frames are merged in radiance space with per-pixel weights that throw away
clipped and noisy samples, a moving object is detected and the frames that disagree
with it are dropped, and the merged radiance is tone-mapped back to 8 bits with a
global curve. Everything is classical numpy and OpenCV: no deep learning, no network.

Two brackets ship with it. The first is a desert scene the module renders, with a
ground-truth radiance map, so every stage can be scored exactly; it is what the
synthetic numbers below are measured on. The second is derived from **one real
photograph**, a CC BY sunset behind a line of trees (credited in
[CREDITS.md](CREDITS.md)): the photograph's radiance is recovered by inverting its tone
curve and the bracket is shot from that, at -2, 0 and +2 EV. That is not a real
bracket and the README says so wherever it matters; what it does buy is a scene whose
dynamic range is genuinely wider than 8 bits, with real sensor noise and a real tone
curve in it. **0.017 decades of radiance error on the rendered scene, 0.034 decades on
the real photograph.**

![Pipeline](docs/pipeline.png)

## How it works

1. **Synthesise the scene.** `build_scene()` renders a 360x540 radiance map: a sky
   that dims into the horizon haze, a sun with a wide glow, a ridged ground plane with
   sand-ripple texture, two boulders, and one small sunlit object whose position can be
   moved between exposures.
2. **Render the bracket.** `render_bracket()` shoots the scene at 0.02, 0.15 and 1.2
   through the response curve `code = 255 * clip(radiance * exposure)^(1/2.2)`, adds
   read noise plus a little shot noise, and quantises to 8 bits. The brightest frame
   blows the sky out; the darkest frame crushes the ground.
3. **Linearise.** `linearise()` inverts the same response curve, so each frame becomes
   `radiance x exposure time`. Clipped samples saturate and are marked unreliable
   rather than silently trusted.
4. **Weight every sample.** `sample_weights()` builds a hat that peaks at mid grey and
   is exactly zero at the two ends of the code range: a sample at 255 has no highlight
   information, a sample at 0 is read noise.
5. **Merge in radiance space.** `merge_radiance()` returns `sum(w * L/t) / sum(w)` per
   channel. Where every frame clipped, it falls back to the shortest exposure, which
   still bounds the radiance from below.
6. **Deghost.** `detect_ghosts()` tests each frame against the consensus of the other
   two: if the others agree with each other and this one's log10 radiance sits more
   than 0.40 decades away, this frame is the outlier and its weight is zeroed there.
   Disagreement blobs smaller than 40 pixels are treated as noise, not an object.
7. **Tone-map.** `tone_map()` scales the scene so its log-average luminance lands on a
   key, compresses it with the extended Reinhard curve and a white point, and gamma
   encodes to 8 bits.

## How to run

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python hdr_fusion.py --report
python hdr_fusion.py --outdir outputs --docs docs
```

The real photograph is the same command with `--source real`:

```bash
python hdr_fusion.py --source real --report
python hdr_fusion.py --source real --outdir outputs --docs docs
python hdr_fusion.py --source real --key 0.03      # a different tone-mapping key
```

`--real-dir` points at another folder holding `sunset.jpg`.

`--report` prints the table below. `--outdir` writes the three frames, the fused
result, the ghost mask and `report.txt`; `--docs` regenerates the figures in this
README. `--no-deghost`, `--seed` and `--noise` change one knob each.

## Results

Measured on one bracket at the default seed. The shadow region is the ground plane
(true radiance below 0.08, eroded 3 px): 106,983 pixels, 55% of the frame. The ghost
region is the dilated disagreement mask: 1,505 pixels, 0.77% of the frame.

**Clipped at white** (any channel at 254 or above)

| Frame | % of pixels |
| --- | --- |
| darkest input (0.02) | 0.00 % |
| brightest input (1.2) | 37.20 % |
| fused output | 0.44 % |

The 0.44% that survives is the sun's disc, where the tone curve's white point
saturates; the tone-mapped ground truth clips 0.55% in the same place, so the fusion
is not losing anything the reference keeps.

**Shadow region: local entropy and local contrast** (32-bin local histogram in a
33x33 window; RMS contrast in code values)

| Frame | Local entropy | RMS contrast |
| --- | --- | --- |
| darkest input (0.02) | 0.191 bits | 2.21 codes |
| brightest input (1.2) | 1.246 bits | 9.91 codes |
| fused output | 1.094 bits | 7.38 codes |
| ground truth, tone-mapped | 1.022 bits | 7.19 codes |

The darkest frame has almost no shadow detail left (0.191 bits, 2.21 codes). The fused
result recovers 1.094 bits and 7.38 codes, which is slightly *above* the tone-mapped
ground truth rather than short of it: the fusion is not inventing detail, it is
averaging out noise that the ground truth does not carry. The brightest frame scores
higher raw contrast only because gamma encoding at a higher code level has a steeper
local slope; it pays for that with 37% of the frame clipped.

**Whole-image entropy** (8-bit luminance histogram)

| Frame | Entropy |
| --- | --- |
| darkest input (0.02) | 4.473 bits |
| brightest input (1.2) | 4.717 bits |
| fused output | 5.741 bits |
| ground truth, tone-mapped | 5.652 bits |

**Radiance error against the synthesised ground truth** (mean absolute log10 error,
in decades)

| Region | Error |
| --- | --- |
| whole frame, deghosted | 0.0171 |
| whole frame, no deghosting | 0.0183 |
| shadow region | 0.0205 |
| ghost region, deghosted | 0.0184 |
| ghost region, no deghosting | 0.1715 |

Deghosting is worth 0.153 decades in the ghost region and leaves the rest of the frame
untouched.

![Deghosting](docs/ghost_removal.png)

**Tone-mapped MAE against the tone-mapped ground truth** (code values, 0-255)

| Frame | MAE |
| --- | --- |
| fused output | 1.66 |
| brightest input | 25.24 |
| darkest input | 89.73 |

## Results on real data

Measured on the derived bracket from `data/real/sunset.jpg`: one real photograph, radiance
recovered by inverting its tone curve, three frames shot from it at -2, 0 and +2 EV with the
same camera model the synthetic path uses. The ground truth is the recovered radiance map, so
the error numbers below are exact up to that recovery, and the recovery is where the honest
caveats live.

**Clipped at white** (any channel at 254 or above)

| Frame | % of pixels |
| --- | --- |
| darkest input (-2 EV) | 0.00 % |
| brightest input (+2 EV) | 11.73 % |
| fused output | 11.28 % |

**Shadow region: local entropy and local contrast** (same 33x33 window as the synthetic table)

| Frame | Local entropy | RMS contrast |
| --- | --- | --- |
| darkest input (-2 EV) | 0.741 bits | 4.17 codes |
| brightest input (+2 EV) | 1.970 bits | 12.78 codes |
| fused output | 1.695 bits | 9.95 codes |
| ground truth, tone-mapped | 1.683 bits | 9.97 codes |

**Whole-image entropy** (8-bit luminance histogram)

| Frame | Entropy |
| --- | --- |
| darkest input (-2 EV) | 5.679 bits |
| brightest input (+2 EV) | 7.185 bits |
| fused output | 6.886 bits |
| ground truth, tone-mapped | 6.876 bits |

The fused output tracks the tone-mapped ground truth to within 0.03 bits of entropy and 0.02
codes of shadow contrast, while neither input does: the -2 EV frame crushes the shadows to
0.741 bits and the +2 EV frame clips 11.7% of the picture. That is the fusion working on a real
scene.

**Radiance error against the recovered ground truth** (mean absolute log10 error, decades)

| Region | Error |
| --- | --- |
| whole frame, deghosted | 0.0341 |
| whole frame, no deghosting | 0.0338 |
| shadow region | 0.0389 |
| ghost region, deghosted | 0.0298 |
| ghost region, no deghosting | 0.0280 |

**Tone-mapped MAE against the tone-mapped ground truth** (code values, 0-255, at the key used
for the real figure)

| Frame | MAE |
| --- | --- |
| fused output | 1.20 |
| brightest input | 15.39 |
| darkest input | 52.58 |

Three things went wrong on real data, and all three are kept.

**1. The tone-mapping key from the rendered scene over-exposes a real sunset.** The synthetic
scene is tone-mapped at key 0.193, where 0.44% of the output clips. A real sunset averages far
darker, so the same key lifts everything and burns the sky: 26.90% of the fused output clipped
at white. The key is a reference-free knob (clipping fraction and entropy are both measurable
without a ground truth), so it was re-chosen that way:

| Key | Clipped at white | Image entropy | MAE vs ground truth |
| --- | --- | --- | --- |
| 0.193 (rendered scene's value) | 26.90% | 6.983 | 1.66 |
| 0.120 | 18.05% | 7.030 | 1.50 |
| **0.050 (used for the real path)** | **11.28%** | 6.886 | **1.20** |
| 0.030 | 4.94% | 6.693 | 1.04 |

0.05 is the compromise: it more than halves the clipping and keeps the entropy within 0.1 bits
of the best row. The MAE column is shown for completeness and was not used to choose it.

**2. Deghosting false-fires on real shadows.** The ghost detector flags 101,246 pixels (16.5% of
the frame) on a bracket in which nothing moved, and deghosting makes the radiance error slightly
*worse* (0.0341 against 0.0338). The cause is quantisation, not motion: in the -2 EV frame the
deep trees sit at one or two code values, which is the noise floor, so their log radiance is
wildly unreliable and the frames "disagree" by far more than the 0.40-decade threshold. The
detector's own weight test should have suppressed those samples (`GHOST_MIN_WEIGHT`), but a
large dark region gives the majority vote two agreeing frames and one absurd one, which is
exactly the case the vote was built to catch. On a derived bracket the honest reading is: the
deghosting stage needs a real bracket to be meaningful, and on this data it costs more than it
saves.

**3. The shadows are as good as the source allows, and no better.** The +2 EV frame reveals tree
structure that the source photograph only recorded as one or two code values, so the recovered
radiance in the deepest shadows is coarse by construction. The 0.039 decades of shadow error is
that floor showing through. A real bracket would do better here; this method cannot.

![The real photograph and the bracket derived from it](docs/fusion_real.png)

Top row: the source photograph and the three derived exposures. The -2 EV frame keeps the sky
but loses the trees; the +2 EV frame does the opposite. Bottom row: the fused, tone-mapped
result, the fused radiance in false colour, and the weight maps the merge used for the two
extreme frames, which show exactly that division of labour.

## Limitations

- **The rendered demo data is synthetic.** The scene, the bracket and the ground truth are all
  generated by this module, so those numbers describe this pipeline on that scene, not what a
  camera would produce. The real-data section puts a number on the difference: 0.017 decades of
  radiance error rendered, 0.034 on the real photograph.
- **The real bracket is derived from one photograph, not shot as a bracket.** The photograph is
  already tone-mapped by its camera, so the recovered radiance is only relative and the deepest
  shadows are quantised to one or two code values. Everything about shadow recovery here is
  bounded by that, and no fusion method can beat it.
- **One real photograph is one scene.** The tone-mapping key had to be re-chosen for it, which is
  evidence that the key is scene-dependent rather than a constant.
- **The camera model uses the same response curve the pipeline undoes.** That makes
  linearisation exact, which a real bracket is not: a real camera's curve is measured
  with error, has per-channel differences and drifts with temperature. A real bracket
  would score worse than the 0.017 decades above.
- **Three frames, one moving object.** Ghost detection needs at least two reliable
  frames to form a consensus; a pixel where only one frame carries information is left
  alone rather than guessed at. Two moving objects in different frames, or an object
  that stays put for two frames, would defeat the majority vote.
- **The merge is not noise-optimal.** The weights depend on the code value only, not on
  a per-exposure noise model, so a long exposure is trusted as much as a short one at
  the same code value.
- **One global tone curve.** No local operator, no detail layer, so the sky is a smooth
  gradient and fine shadow texture is compressed together with everything else.
- Frames are 360x540 and the whole run takes about a second; this is a demonstration,
  not a production HDR stack.

## License

MIT. See [LICENSE](LICENSE). The photograph in `data/real/` is CC BY 4.0 by Torsten Behrens,
credited in [CREDITS.md](CREDITS.md).
