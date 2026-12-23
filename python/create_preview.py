#!/usr/bin/env python3
"""
Author : Ken Youens-Clark <kyclark@arizona.edu>
Date   : 2025-09-17
Purpose: Create preview images

Renders the thumbnail with Mol* (molstar) the same way the elm-mdrepo web
viewer does -- Viewer.create + loadTrajectory(structure + sampled.xtc) -- so
the depiction and chain coloring match the site. White background. The molstar
build (5.14.0, build/viewer of the npm package) is checked in alongside this
script as molstar.js / molstar.css.

Keep the Mol* version and COLOR_JS in step with the site's viewer (elm-mdrepo,
src/web-components/molstar.js), or thumbnails and viewer differ in color.

The structure is minimal.mmcif or minimal.pdb, as the site's viewer loads
minimal.mmcif when the media host has it and minimal.pdb otherwise
(mdrepo-rs#141): --format names it, else the file's extension does
(`structure_format`). mdr-process passes --format mmcif outright, so a copy
of this script from before mmCIF refuses it (exit 2) rather than drawing an
mmCIF read as a PDB.
"""

import argparse
import base64
import contextlib
import fcntl
import os
import subprocess
import sys
import tempfile
import time
import warnings
from typing import NamedTuple, Iterator
from PIL import Image
from playwright.sync_api import sync_playwright

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
MOLSTAR_JS = os.path.join(HERE, "molstar.js")
MOLSTAR_CSS = os.path.join(HERE, "molstar.css")
MAX_RENDER_TRIES = 4

# Mol*'s name for each structure format, by file extension (lower case)
STRUCTURE_FORMATS = {
    ".pdb": "pdb",
    ".ent": "pdb",
    ".mmcif": "mmcif",
    ".cif": "mmcif",
}

# The reprocess pipeline renders a thumbnail for every representative
# trajectory at once -- a dozen-plus headed-Chromium + Xvfb instances
# concurrently -- which exhausts resources: a render crashes and then the Xvfb
# itself dies ("Missing X server or $DISPLAY"). A cross-process flock semaphore
# caps how many renders run simultaneously regardless of how many the pipeline
# spawns. Tune with CREATE_PREVIEW_SLOTS; the lock dir with CREATE_PREVIEW_SEM_DIR.
SEM_DIR = os.environ.get("CREATE_PREVIEW_SEM_DIR", "/tmp/create_preview_sem")
SEM_SLOTS = max(1, int(os.environ.get("CREATE_PREVIEW_SLOTS", "8")))


class Args(NamedTuple):
    """Command-line arguments"""

    structure: str
    format: str
    trajectory: str
    out_file: str
    height: int
    width: int


# --------------------------------------------------
def get_args() -> Args:
    """Get command-line arguments"""

    parser = argparse.ArgumentParser(
        description="Create preview images",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "-s",
        "--structure",
        help="Structure file (.pdb, .ent, .mmcif or .cif)",
        metavar="FILE",
        required=True,
    )

    parser.add_argument(
        "-f",
        "--format",
        help="Structure format (default: from the structure's extension)",
        choices=sorted(set(STRUCTURE_FORMATS.values())),
    )

    parser.add_argument(
        "-t",
        "--trajectory",
        help="Trajectory file",
        metavar="FILE",
        required=True,
    )

    parser.add_argument(
        "-o", "--out-file", help="Output file", metavar="FILE", required=True
    )

    parser.add_argument(
        "-H",
        "--height",
        help="Image height",
        metavar="INT",
        type=int,
        default=500,
    )

    parser.add_argument(
        "-w",
        "--width",
        help="Image width",
        metavar="INT",
        type=int,
        default=500,
    )

    args = parser.parse_args()

    fmt = args.format
    if fmt is None:
        try:
            fmt = structure_format(args.structure)
        except ValueError as err:
            parser.error(str(err))

    return Args(
        structure=args.structure,
        format=fmt,
        trajectory=args.trajectory,
        out_file=args.out_file,
        height=args.height,
        width=args.width,
    )


# --------------------------------------------------
@contextlib.contextmanager
def ensure_display() -> Iterator[None]:
    """Start Xvfb if no DISPLAY is set, and clean up afterward."""
    for num in range(99, 200):
        lock = f"/tmp/.X{num}-lock"
        if not os.path.exists(lock):
            display = f":{num}"
            proc = subprocess.Popen(
                ["Xvfb", display, "-screen", "0", "1024x768x24"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            # Accept this display only once OUR Xvfb is confirmed alive AND owns
            # the lock. Xvfb takes the lock with O_EXCL, so under a concurrent
            # race the loser's process exits; if ours died, move to the next
            # number instead of binding to a display we don't own.
            ready = False
            for _ in range(50):
                if proc.poll() is not None:
                    break
                if os.path.exists(lock):
                    ready = True
                    break
                time.sleep(0.1)
            if not ready:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
                continue
            prev_display = os.environ.get("DISPLAY")
            os.environ["DISPLAY"] = display
            try:
                yield
            finally:
                proc.terminate()
                proc.wait()
                if prev_display is None:
                    del os.environ["DISPLAY"]
                else:
                    os.environ["DISPLAY"] = prev_display
            return

    raise RuntimeError("No free display number found for Xvfb")


# --------------------------------------------------
@contextlib.contextmanager
def render_slot() -> Iterator[None]:
    """Acquire one of SEM_SLOTS cross-process render slots (flock semaphore)."""
    os.makedirs(SEM_DIR, exist_ok=True)
    while True:
        for i in range(SEM_SLOTS):
            fh = open(os.path.join(SEM_DIR, f"slot_{i}.lock"), "w")
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                fh.close()
                continue
            try:
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)
                fh.close()
            return
        time.sleep(0.5)


# --------------------------------------------------
def structure_format(path: str) -> str:
    """Mol*'s format name for a structure file, from its extension.

    >>> structure_format("minimal.mmcif")
    'mmcif'
    >>> structure_format("/x/minimal.PDB")
    'pdb'
    """

    ext = os.path.splitext(path)[1].lower()
    if ext not in STRUCTURE_FORMATS:
        known = ", ".join(sorted(STRUCTURE_FORMATS))
        raise ValueError(
            f'Unknown structure file type "{ext or path}" (expected {known})'
        )
    return STRUCTURE_FORMATS[ext]


# What the site's createViewer does after loading: color each polymer by its
# label_asym_id (auth_asym_id, Mol*'s default, is blank in many PDBs, which
# made every chain one color), and draw as ball-and-stick a polymer chain of
# one residue, which the cartoon leaves out. Mol*'s own colors, in order from
# the first, so they do not depend on how many chains there are. A copy of the
# viewer's code, with its MolScript query written out: the prebuilt bundle
# does not export the query builder.
COLOR_JS = r"""
async (plugin) => {
  const loneResidueChains = (model) => {
    const ah = model.atomicHierarchy;
    const { offsets } = ah.chainAtomSegments;
    const residueOf = ah.residueAtomSegments.index;
    const trace = ah.derived.residue.traceElementIndex;
    const counts = new Map();
    for (let cI = 0; cI < ah.chains._rowCount; cI++) {
      const entity = model.entities.getEntityIndex(ah.chains.label_entity_id.value(cI));
      if (model.entities.data.type.value(entity) !== 'polymer') continue;
      const id = ah.chains.label_asym_id.value(cI);
      let count = counts.get(id) ?? 0;
      const last = residueOf[offsets[cI + 1] - 1];
      for (let rI = residueOf[offsets[cI]]; rI <= last; rI++) {
        if (trace[rI] >= 0) count++;
      }
      counts.set(id, count);
    }
    return [...counts].filter(([, count]) => count === 1).map(([id]) => id);
  };
  const property = (name) =>
    ({ head: { name: 'structure-query.atom-property.macromolecular.' + name } });
  const call = (name, args) => ({ head: { name }, args });

  const { component, hierarchy } = plugin.managers.structure;
  for (const s of hierarchy.current.structures) {
    const polymers = s.components.filter(c =>
      c.representations.some(r => r.cell.transform.params?.type?.name === 'cartoon'));
    // With no cartoon, Mol* chose a preset that draws every atom already
    if (!polymers.length) continue;
    await component.updateRepresentationsTheme(polymers, {
      color: 'chain-id', colorParams: { asymId: 'label' },
    });
    const chainIds = loneResidueChains(s.cell.obj.data.model);
    if (!chainIds.length) continue;
    const lone = await plugin.builders.structure.tryCreateComponentFromExpression(
      s.cell,
      call('structure-query.generator.atom-groups', {
        'chain-test': call('core.set.has', [
          call('core.type.set', chainIds), property('label_asym_id')]),
        'residue-test': call('core.logic.not', [property('is-non-standard')]),
      }),
      'lone-residues',
      { label: 'Single-residue chains' });
    if (lone) {
      await plugin.builders.structure.representation.addRepresentation(
        lone, { type: 'ball-and-stick' });
    }
  }
}
"""


# Mirror the site: Viewer.create + loadTrajectory(model + coordinates), with all
# panels/overlays off so the screenshot is just the molecule on a white
# background.
LOAD_JS = r"""
async ({structure, format, xtcB64}) => {
  const viewer = await molstar.Viewer.create('app', {
    layoutIsExpanded: false,
    layoutShowControls: false,
    layoutShowLeftPanel: false,
    layoutShowSequence: false,
    layoutShowLog: false,
    layoutShowRemoteState: false,
    viewportShowExpand: false,
    viewportShowAnimation: false,
    viewportShowSelectionMode: false,
    viewportShowControls: false,
    pdbProvider: 'rcsb',
    emdbProvider: 'rcsb',
  });
  window.molViewer = viewer;
  viewer.plugin.canvas3d?.setProps({
    renderer: { backgroundColor: 0xffffff },
    camera: { helper: { axes: { name: 'off', params: {} } } },
  });
  if (xtcB64) {
    const bin = atob(xtcB64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    await viewer.loadTrajectory({
      model: { kind: 'model-data', data: structure, format },
      coordinates: { kind: 'coordinates-data', data: bytes, format: 'xtc' },
    });
  } else {
    await viewer.loadStructureFromData(structure, format);
  }
  await (__COLOR_JS__)(viewer.plugin);
  viewer.plugin.managers.camera.reset();
  return true;
}
""".replace("__COLOR_JS__", COLOR_JS.strip())


# --------------------------------------------------
def make_transparent(image: Image.Image) -> Image.Image:
    """Make a white background transparent.

    Every fully-white pixel becomes fully transparent; anti-aliased edges
    (off-white) are left opaque so the molecule keeps clean borders. Mirrors
    the behavior the NGL preview used before the Mol* switch.
    """

    image = image.convert("RGBA")
    data = image.load()
    width, height = image.size

    for y in range(height):
        for x in range(width):
            item = data[x, y]  # type: ignore
            if all(i == 255 for i in item):
                data[x, y] = (255, 255, 255, 0)  # type: ignore

    return image


# --------------------------------------------------
def first_frame_xtc(path: str) -> bytes:
    """The trajectory's first frame, as an XTC of its own.

    The thumbnail is a still: Mol* shows the first frame of what it is given
    and nothing plays. Passing the whole trajectory as base64 killed the
    browser on large systems: zenodo:6797842's pore_33mer, 548,478 atoms and
    a 176 MB sampled.xtc (about 234 MB as a string), ended every attempt in
    "Target page, context or browser has been closed", and 21 systems in
    three records failed their import (#42). Its first frame is about 2 MB.

    Read and written with XTCFile, which leaves no offsets cache beside the
    trajectory as MDAnalysis's XTC reader does.
    """

    from MDAnalysis.lib.formats.libmdaxdr import XTCFile

    with XTCFile(path) as src:
        frame = src.read()
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "first.xtc")
        with XTCFile(out, "w") as dst:
            dst.write(frame.x, frame.box, frame.step, frame.time, frame.prec)
        with open(out, "rb") as fh:
            return fh.read()


# --------------------------------------------------
def main() -> None:
    """Make a jazz noise here"""

    args = get_args()
    width = int(args.width)
    height = int(args.height)

    fmt = args.format
    with open(args.structure) as fh:
        structure = fh.read()

    xtc_b64 = None
    if args.trajectory and os.path.isfile(args.trajectory):
        xtc_b64 = base64.b64encode(first_frame_xtc(args.trajectory)).decode(
            "ascii"
        )

    # Under the concurrent render storm an individual render can crash
    # (TargetClosedError) and even take its Xvfb down. Retry a few times; each
    # attempt holds a concurrency slot and gets its OWN fresh Xvfb + browser so
    # a dead display recovers and the system isn't overloaded.
    last_err = None
    for attempt in range(1, MAX_RENDER_TRIES + 1):
        try:
            with render_slot():
                render_once(
                    structure, fmt, xtc_b64, width, height, args.out_file
                )
            last_err = None
            break
        except Exception as err:  # noqa: BLE001 - retry any render failure
            last_err = err
            print(
                f"[create_preview] render attempt {attempt}/{MAX_RENDER_TRIES} "
                f"failed: {err}",
                file=sys.stderr,
            )
            time.sleep(2)
    if last_err is not None:
        raise last_err

    print(f"Wrote '{args.out_file}'")


# --------------------------------------------------
def render_once(
    structure: str, fmt: str, xtc_b64, width: int, height: int, out_file: str
) -> None:
    """Render a single thumbnail in a fresh Xvfb + browser (one attempt)."""

    with ensure_display(), sync_playwright() as p:
        browser = p.chromium.launch(
            headless=False,
            args=[
                "--enable-unsafe-swiftshader",
                "--ignore-gpu-blocklist",
                "--no-sandbox",
                "--disable-setuid-sandbox",
                "--disable-dev-shm-usage",
            ],
        )
        try:
            page = browser.new_page(
                viewport={"width": width, "height": height}
            )
            page.on(
                "pageerror",
                lambda err: print(f"[browser error] {err}", file=sys.stderr),
            )
            page.set_content(
                "<html><head></head><body style='margin:0'>"
                f"<div id='app' style='position:absolute;inset:0;width:{width}px;height:{height}px'></div>"
                "</body></html>"
            )
            page.add_style_tag(path=MOLSTAR_CSS)
            page.add_style_tag(
                content=".msp-viewport-controls,.msp-viewport-top-left-controls{display:none!important}"
            )
            page.add_script_tag(path=MOLSTAR_JS)
            page.set_default_timeout(180 * 10**3)
            page.evaluate(
                LOAD_JS,
                {"structure": structure, "format": fmt, "xtcB64": xtc_b64},
            )
            page.wait_for_timeout(2500)
            # Screenshot the molstar canvas directly (no HTML overlays).
            canvas = page.query_selector(
                "canvas.msp-canvas"
            ) or page.query_selector("canvas")
            canvas.screenshot(path=out_file)
            # The render is on a white background; turn that background
            # transparent so the thumbnail composites cleanly on the site.
            make_transparent(Image.open(out_file)).save(out_file)
        finally:
            browser.close()


# --------------------------------------------------
if __name__ == "__main__":
    main()
