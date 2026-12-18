# Part 2b: Testing on new data

<!-- SCAFFOLD-STUB: owner Dev C, written in Step C5. -->

## UI notes: Figma camera view vs the OpenCV overlay (Step C3)

`inference.py` draws the camera view from the Figma file [Color Identifier v2 – Camera-First UI](https://www.figma.com/design/s6fJHJ3O55y6w5MWbHoCBo/Color-Identifier-v2-%E2%80%93-Camera-First-UI?node-id=0-1), frame "A1 · Daylight (Light)".

Matches the Figma:
- **Yellow (#FACC15) rounded boxes**, and a yellow label chip above each box: `<class> <conf> · <Family> <pct>%` (e.g. `box 0.91 · Orange 62%`) with a dot in the dominant color.
- **Status pill** at the top left: `Live · <fps> FPS · <n> objects` (green dot; orange while frozen).
- **Toolbar** at the bottom center on a white pill: Freeze, Calibrate white, Switch camera, Mirror, Save. Active toggles turn blue (#1D4ED8).
- **"Selected object" side panel** (`--show`, or `--panel` for saved files): class and confidence, the color share bar, top-3 color rows (swatch, family, shade · HEX, percent), "In this frame" list, and the white-balance / smoothing footer.

Differences, and why:
| Figma | OpenCV overlay | Reason |
|---|---|---|
| Top bar (brand, Camera/Upload/Learn tabs, "How it works") | not drawn | page navigation belongs to the optional web demo (C6) |
| Object title is a human name ("Vitamin box") | class name ("Box") | the detector only knows its class names |
| "Speak color" and "Copy HEX" buttons | not drawn | OpenCV has no text-to-speech or clipboard; the HEX is printed in the color rows |
| Inter font | Segoe UI / Arial / DejaVu Sans (first one installed) | Inter is not installed with Python or Colab |
| Toolbar is touch/click only | click **or** keys F, C, S, M, P (Q quits) | keyboard is faster in a desktop window |
| Labels of nearby boxes can overlap | chips stack upward (or inside the box) when they would overlap | keeps every label readable in crowded frames |
| "Calibrate white" (not specified) | locks white-patch gains measured on the current frame; click again to clear | hold a white sheet in view, then click |
| "Save" (not specified) | saves a PNG snapshot of the full view to `<save-dir>/annotated/` | |

For still images the pill reads `<n> objects`, and for videos it reads `Video · <fps> FPS · <n> objects`.
