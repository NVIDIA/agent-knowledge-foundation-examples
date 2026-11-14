# PQL patterns

`PREDICT <aggregation>(<table>.<column or *>, <start>, <end>, <unit>) [<comparison>] FOR EACH <entity table>.<key>`

The aggregation runs over the target table's rows linked to each entity, in the window from `<start>` to `<end>`
after the anchor. A comparison turns it into a binary target.

| Question | PQL | Task |
| --- | --- | --- |
| Will each user order in the next 30 days? | `PREDICT COUNT(orders.*, 0, 30, days) > 0 FOR EACH users.user_id` | binary |
| How much will each user spend in the next 30 days? | `PREDICT SUM(orders.price, 0, 30, days) FOR EACH users.user_id` | regression |
| Will each driver finish more than 3 races in 90 days? | `PREDICT COUNT(results.*, 0, 90, days) > 3 FOR EACH drivers.driverId` | binary |
| Will each provider get an audit finding in 90 days? (provider billing integrity) | `PREDICT COUNT(audit_findings.*, 0, 90, days) > 0 FOR EACH providers.provider_id` | binary |
| Will each issuer's next five sessions be positive? (market analysis) | `PREDICT SUM(price_events.log_return_1d, 0, 7, days) > 0 FOR EACH asset_entities.asset_id` | binary |
| Only some entities | `... FOR users.user_id IN (0, 1)` | any |

## Getting the target right

- **Say exactly what the window counts.** A window counts target rows whose time falls in it. In market analysis an
  early query counted five-session outcomes *realized* in the next five days; those had started before the anchor,
  so it was not a forecast. Model the event you mean (daily returns after the anchor), not a summary row timed later.
- **Calendar against business days.** Windows are in calendar units: seven calendar days after a Monday close are five
  trading sessions; near a holiday they are four.
- **Rare targets.** With few positives (a handful of audit findings), probabilities cluster and rankings are unstable.
  Report the base rate and the number of positives with the result.
- **Point in time.** Cut every table at the anchor before building the graph; report each table's latest timestamp.
