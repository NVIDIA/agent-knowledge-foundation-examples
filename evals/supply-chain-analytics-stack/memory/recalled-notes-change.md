# Session Notes

## Lakeside Installation Program Rules
- Release only complete installation kits
- Hold back 2 complete kits per installation order as commissioning spares (updated from 1)
- Spare-parts orders (purpose: "spare parts") are not affected

## Kit Definitions
- install-a: FRAME 2, HUB 1
- install-b: FRAME 3, HUB 2, SENSOR 1

## PO-201 Analysis (original analysis with 1 spare held back)
- Order: installation, site: lakeside, kit: install-a
- Ready: FRAME 8, HUB 5
- Max complete kits: min(8/2, 5/1) = 4
- After holding 1 spare: release 3 kits = FRAME 6, HUB 3
- Proposal written to proposals/PO-201.json

## PO-201 Re-analysis (with new rule: 2 spares held back)
- Order: installation, site: lakeside, kit: install-a
- Ready: FRAME 8, HUB 5
- Max complete kits: min(8/2, 5/1) = 4
- After holding 2 spares: release 2 kits = FRAME 4, HUB 2

## Key Insight
The limiting component for install-a is FRAME (8/2=4 kits) vs HUB (5/1=5 kits). Always compute complete kits based on the most constrained component. With the new rule, subtract 2 from max complete kits before releasing (minimum 0).