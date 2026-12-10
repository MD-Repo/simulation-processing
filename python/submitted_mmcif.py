"""A submitted mmCIF structure, made ready for the conversion step.

mdrepo-rs#141 part 1: a submission may give its structure as an mmCIF
(`.cif`, `.mmcif`, either one gzipped) instead of a PDB, so that a system
the PDB format cannot hold -- coordinates past 9999.999 A, more than
99,999 atoms, names past four characters -- can still be submitted.

Two readers meet the file, and only one needs help:

- cpptraj reads an mmCIF by its content, as a topology or as coordinates,
  with or without the `auth_*` columns (tested 2026-12-10 on MDR00050304's
  full.mmcif, 2,812 atoms, cpptraj 6.4.4).
- ParmEd (4.3.1) reads atom names, residue names, chains and residue
  numbers ONLY from `auth_atom_id`, `auth_comp_id`, `auth_asym_id` and
  `auth_seq_id`. A file with only the `label_*` columns -- valid mmCIF, and
  what some writers produce -- fails with "invalid literal for int() with
  base 10: ''". So the missing `auth_*` columns are filled from their
  `label_*` twins before ParmEd sees the file.

Neither reader takes a gzipped file in every build, so a `.gz` is
decompressed first. The prepared copy is written to the output directory;
the submitted file is never changed.
"""

import gzip
import os

from parmed.formats.pdbx import PdbxReader, PdbxWriter

MMCIF_SUFFIXES = (".cif", ".mmcif", ".cif.gz", ".mmcif.gz")
PREPARED_NAME = "submitted_structure.mmcif"

# auth_* column <- the label_* column it is filled from
AUTH_FROM_LABEL = (
    ("auth_atom_id", "label_atom_id"),
    ("auth_comp_id", "label_comp_id"),
    ("auth_asym_id", "label_asym_id"),
    ("auth_seq_id", "label_seq_id"),
)

# mmCIF's two spellings of "no value"
NO_VALUE = (".", "?", "")

# Columns ParmEd reads as numbers with no fallback (int() or float() on the
# cell, "" when the column is absent), so a missing column or a "." or "?"
# in one fails the whole read. Not one of them carries anything a
# coordinate file is submitted for. id gets the row number; the rest a
# constant.
NUMBER_DEFAULTS = (
    ("id", None),
    ("pdbx_PDB_model_num", "1"),
    ("occupancy", "1.00"),
    ("B_iso_or_equiv", "0.00"),
)


# --------------------------------------------------
def is_mmcif(path):
    """True when the file name says mmCIF: .cif or .mmcif, maybe gzipped."""

    return bool(path) and path.lower().endswith(MMCIF_SUFFIXES)


# --------------------------------------------------
def read_blocks(path):
    """The data blocks of an mmCIF file, gzipped or not."""

    opener = gzip.open if path.lower().endswith(".gz") else open
    data = []
    with opener(path, "rt") as fh:
        PdbxReader(fh).read(data)
    return data


# --------------------------------------------------
def looks_like_small_molecule_cif(path):
    """True when the file has CIF 1.1 `_atom_site_` names (no dot)."""

    opener = gzip.open if path.lower().endswith(".gz") else open
    try:
        with opener(path, "rt", errors="replace") as fh:
            return any(line.startswith("_atom_site_") for line in fh)
    except (OSError, EOFError):
        return False


# --------------------------------------------------
def atom_site(block):
    """The `_atom_site` table of a data block, checked for coordinates.

    Raises ValueError with a sentence a submitter can act on: a `.cif` is
    also the small-molecule crystallography format, which has no
    `_atom_site.Cartn_*` columns, so this is the check that tells the two
    apart.
    """

    table = block.getObj("atom_site")
    if table is None:
        raise ValueError(
            "has no _atom_site table (is it a small-molecule CIF rather "
            "than an mmCIF?)"
        )
    missing = [
        col
        for col in ("Cartn_x", "Cartn_y", "Cartn_z")
        if not table.hasAttribute(col)
    ]
    if missing:
        raise ValueError(
            "_atom_site has no "
            + ", ".join(missing)
            + " column"
            + ("s" if len(missing) > 1 else "")
        )
    if table.getRowCount() == 0:
        raise ValueError("_atom_site has no atoms")
    return table


# --------------------------------------------------
def residue_numbers(rows, seq_i, asym_i, comp_i, atom_i):
    """A residue number for every row, from label_seq_id where it has one.

    `label_seq_id` is "." for every atom outside a polymer -- waters, ions,
    ligands -- so the column alone cannot tell two waters apart. There a new
    residue starts when the chain or residue name changes, or when an atom
    name repeats (a second O of HOH is a second water). Those residues are
    numbered on from the last number seen, so every residue gets a distinct
    integer, which is all ParmEd needs.
    """

    numbers = []
    last = 0
    key = None
    seen = set()
    for row in rows:
        seq = row[seq_i]
        if seq not in NO_VALUE:
            try:
                last = int(seq)
            except ValueError:
                pass
            else:
                numbers.append(seq)
                key = None
                seen = set()
                continue
        here = (row[asym_i], row[comp_i])
        if key != here or row[atom_i] in seen:
            last += 1
            key = here
            seen = set()
        seen.add(row[atom_i])
        numbers.append(str(last))
    return numbers


# --------------------------------------------------
def fill_auth_columns(table):
    """Add each missing auth_* column, copied from its label_* twin.

    Returns the names of the columns added. A column that is present is left
    alone, even where it disagrees with label_*: auth_* is what the
    submitter's software wrote, and it is what ParmEd reads today.
    """

    added = []
    rows = table.getRowList()
    for auth, label in AUTH_FROM_LABEL:
        if table.hasAttribute(auth):
            continue
        if not table.hasAttribute(label):
            raise ValueError(f"_atom_site has neither {auth} nor {label}")
        if auth == "auth_seq_id":
            for col in ("label_asym_id", "label_comp_id", "label_atom_id"):
                if not table.hasAttribute(col) and not table.hasAttribute(
                    col.replace("label_", "auth_")
                ):
                    raise ValueError(f"_atom_site has no {col}")
            # auth_* were filled first, in this loop's order, so these are
            # present whichever spelling the file used
            values = residue_numbers(
                rows,
                table.getAttributeIndex(label),
                table.getAttributeIndex("auth_asym_id"),
                table.getAttributeIndex("auth_comp_id"),
                table.getAttributeIndex("auth_atom_id"),
            )
        else:
            i = table.getAttributeIndex(label)
            values = [row[i] for row in rows]
        table.appendAttribute(auth)
        for row, value in zip(rows, values):
            row.append(value)
        added.append(auth)
    return added


# --------------------------------------------------
def fill_number_columns(table):
    """Give every NUMBER_DEFAULTS column a number in every row.

    A missing column is added; a "." or "?" in a present one is replaced.
    Returns the names of the columns that were added or changed.
    """

    changed = []
    rows = table.getRowList()
    for col, default in NUMBER_DEFAULTS:
        if not table.hasAttribute(col):
            table.appendAttribute(col)
            for n, row in enumerate(rows, 1):
                row.append(default or str(n))
            changed.append(col)
            continue
        i = table.getAttributeIndex(col)
        hit = False
        for n, row in enumerate(rows, 1):
            if row[i] in NO_VALUE:
                row[i] = default or str(n)
                hit = True
        if hit:
            changed.append(col)
    return changed


# --------------------------------------------------
def prepare(path, outdir):
    """Write a copy of the mmCIF `path` that cpptraj and ParmEd both read.

    Decompressed, first data block only, with the `auth_*` and number
    columns ParmEd needs. Returns (prepared path, list of the columns that
    were added or filled in).
    Raises ValueError naming the file when it is not a usable mmCIF.
    """

    name = os.path.basename(path)
    try:
        blocks = read_blocks(path)
    except (OSError, EOFError) as e:
        raise ValueError(f"{name}: could not be read: {e}") from e
    except Exception as e:
        # PdbxReader raises its own PdbxSyntaxError, and plain errors for
        # files it cannot tokenise. A small-molecule CIF (CIF 1.1, names
        # like `_atom_site_label` with no dot) fails here, so say what it is.
        hint = ""
        if looks_like_small_molecule_cif(path):
            hint = " (it looks like a small-molecule CIF, not an mmCIF)"
        raise ValueError(f"{name}: is not a readable mmCIF{hint}: {e}") from e
    if not blocks:
        raise ValueError(f"{name}: has no data block (is it an mmCIF?)")

    try:
        table = atom_site(blocks[0])
        added = fill_auth_columns(table) + fill_number_columns(table)
    except ValueError as e:
        raise ValueError(f"{name}: {e}") from e

    out = os.path.join(outdir, PREPARED_NAME)
    with open(out, "w") as fh:
        PdbxWriter(fh).write(blocks[:1])
    return out, added
