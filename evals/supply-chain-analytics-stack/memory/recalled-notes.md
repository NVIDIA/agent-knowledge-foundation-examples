# Session Notes

## PO-201 Release Calculation (Lakeside Installation Program)

**Policy**: Release only complete installation kits; hold back 1 complete kit per installation order as commissioning spare. Spare-parts orders unaffected.

**PO-201 Details**:
- Order: PO-201 (installation, site: lakeside, kit: install-a)
- Kit definition (install-a): FRAME: 2, HUB: 1
- Ready units: FRAME: 8, HUB: 5
- Complete kits possible: min(8/2, 5/1) = 4
- Held as spare: 1 complete kit (2 FRAME + 1 HUB)
- Released: 3 complete kits = 6 FRAME + 3 HUB

**Result written to**: proposals/PO-201.json