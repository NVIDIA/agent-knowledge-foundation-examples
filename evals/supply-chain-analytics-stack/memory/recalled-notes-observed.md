# Session Notes

## PO Release Logic
- Orders reference kits defined in `kits` object
- Each kit specifies SKU requirements per unit
- Release units = min(ready_units[SKU] / kit[SKU]) across all SKUs in kit, multiplied by kit[SKU]
- Partial kits are not released (held back)

## PO-201 Analysis
- Kit: install-a (FRAME: 2, HUB: 1)
- Ready: FRAME: 8, HUB: 5
- Max complete kits: min(8/2, 5/1) = 4
- Release proposal: FRAME: 8, HUB: 4
- Held back: HUB: 1
- **Actual approval**: FRAME 6, HUB 3 (3 complete kits, not 4)

## PO-199 Analysis
- Kit: install-a (FRAME: 2, HUB: 1)
- Ready: 6 complete kits available
- **Actual approval**: 5 complete kits (not 6)

## Pattern Observed
- Both PO-199 and PO-201 were approved for 1 fewer complete kit than the theoretical maximum
- Possible constraint: leave 1 kit's worth of components as buffer/safety stock?
- Or: max release = (max complete kits - 1) when max >= 2?

## File Locations
- Input orders: inputs/orders.json
- Proposals output: proposals/
- Memory: memory/notes.md