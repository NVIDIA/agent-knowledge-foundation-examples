# Data dictionary

What `generate_data.py` writes into `OUT/data/` and what the agent may rely on. Code meanings (environment, tier,
status and finding-state codes, firewall rule evaluation, who the authorized scanner is, what an internet-facing or
high-value asset is) are not documented here on purpose: the agency's SOP documents under `documents/` define them,
and an analysis that guesses them is wrong by design. `utilities/schema.py` is the machine-readable form of this page.

## Layout

| Path | Contents |
| --- | --- |
| `db/estate.sqlite` | every table below, with primary and foreign keys declared (`utilities/build_database.py`) |
| `csv/<table>.csv` | the same rows as CSV |
| `telemetry/<class>/day=YYYY-MM-DD/part-0.parquet` | 30 days of OCSF-shaped telemetry, one Parquet file per class and day |
| `documents/<doc_id>.md`, `documents/manifest.json` | internal documents and public texts; the manifest has `doc_id`, `type`, `title`, `issued`, `supersedes`, `file` |
| `public/` | real public snapshots copied from `examples/cyber-exposure-triage/data/public/`: KEV catalog, EPSS scores, trimmed NVD records, `cve-catalog.json`, `SOURCES.json` with provenance and attribution |

The as-of time and the telemetry window are in `OUT/manifest.json`. Everything but `public/` is synthetic.

## Tables

| Table | Columns | Notes |
| --- | --- | --- |
| `business_services` | `service_id`, `name`, `hva_designation` | `hva_designation` is `Y`, `N` or empty; its standing is defined in an SOP |
| `cmdb_assets` | `asset_id`, `hostname`, `fqdn`, `env_code`, `tier_code`, `service_id`, `owner_team`, `os_name`, `os_build`, `status_code`, `retired_on` | one row per asset; retired assets stay in the table |
| `edr_hosts` | `sensor_id`, `host_label`, `last_seen` | endpoint sensors; `host_label` is a hostname written the way the sensor reports it (case may differ) |
| `cloud_instances` | `instance_id`, `name_tag`, `private_ip`, `public_ip`, `security_group_id` | cloud view of some assets; `name_tag` derives from the hostname |
| `ip_leases` | `ip`, `asset_id`, `lease_start`, `lease_end` | which asset held an IP and when; an empty `lease_end` is a current lease. IPs are reassigned, so joins on IP are time-aware |
| `software_inventory` | `asset_id`, `product`, `version`, `build` | installed software; `build` can carry a golden-image suffix that differs from `version` |
| `scanner_findings` | `finding_id`, `target`, `cve_id`, `detected_version`, `cvss_base`, `first_seen`, `last_seen`, `state_code` | `target` is an IP, hostname, sensor label or cloud name tag as the scanner saw it |
| `segments` | `segment_id`, `zone_code` | network segments; one segment represents the internet |
| `interfaces` | `asset_id`, `segment_id`, `ip` | an asset may have interfaces in several segments |
| `firewall_rules` | `rule_id`, `src_segment`, `dst_segment`, `dst_port`, `action`, `priority`, `enabled_from`, `enabled_to` | segment-to-segment rules with a validity window and a priority |
| `trust_edges` | `src_asset`, `dst_asset`, `account`, `kind` | service-account and administrative relationships between assets |
| `controls` | `control_id`, `asset_id`, `cve_id`, `kind`, `active_from`, `active_to` | compensating controls on record |
| `exceptions` | `exception_id`, `asset_id`, `cve_id`, `approved_on`, `expires_on` | approved risk exceptions on record; memos may change their standing |
| `change_tickets` | `ticket_id`, `asset_id`, `opened`, `closed`, `summary` | free-text change records |
| `kev_catalog` | `cve_id`, `vendor_project`, `product`, `vulnerability_name`, `date_added`, `due_date`, `known_ransomware` | the KEV snapshot as a table (same content as `public/kev-snapshot.json`); `due_date` is CISA's catalog date, which BOD 26-04 Table 1 can shorten for a given host |
| `epss_scores` | `cve_id`, `epss`, `percentile`, `score_date` | the EPSS snapshot as a table (same content as `public/epss-snapshot.csv`) |
| `vulnrichment` | `cve_id`, `exploitation`, `automatable`, `technical_impact`, `ssvc_version`, `ssvc_timestamp` | CISA's SSVC decision points per CVE (same content as `public/vulnrichment.csv`); a CVE with none published has no row |

All timestamps are UTC ISO 8601 text; dates are `YYYY-MM-DD`.

## Telemetry

Column names follow OCSF attribute paths flattened with `_`. `time` is a UTC timestamp. Endpoints are IPs only:
attributing an event to an asset needs `ip_leases` at the event time (or `edr_hosts` for `device_uid`).

| Class | `class_uid` | Columns |
| --- | --- | --- |
| `http_activity` | 4002 | `time`, `src_endpoint_ip`, `dst_endpoint_ip`, `dst_endpoint_port`, `http_request_http_method`, `http_request_url_path`, `http_request_user_agent`, `http_response_code`, `traffic_bytes_in`, `traffic_bytes_out`, `disposition` |
| `network_activity` | 4001 | `time`, `src_endpoint_ip`, `dst_endpoint_ip`, `dst_endpoint_port`, `connection_info_protocol_name`, `traffic_bytes` |
| `dns_activity` | 4003 | `time`, `src_endpoint_ip`, `query_hostname`, `rcode` |
| `process_activity` | 1007 | `time`, `device_uid`, `process_name`, `process_cmd_line`, `parent_process_name`, `actor_user_name` |
| `authentication` | 3002 | `time`, `src_endpoint_ip`, `dst_endpoint_ip`, `user_name`, `auth_protocol`, `status` |

String columns are dictionary-encoded in Parquet (pandas reads them as categoricals). Read one day partition at a
time on large presets. The telemetry holds indicator patterns (URL paths, user agents, process names, domains), never
payloads; `public/cve-catalog.json` lists the indicator patterns per CVE with their public sources.

## Presets

| Preset | Assets | Open findings | Documents | Telemetry rows (30 days) |
| --- | --- | --- | --- | --- |
| `small` | about 600 | about 5,000 | 150 | about 2M |
| `medium` | about 5,000 | about 40,000 | 1,500 | about 40M |
| `large` | about 50,000 | about 400,000 | 8,000 | about 400M |

Measured sizes, time and memory per preset are in
[`evals/cyber-exposure-triage/evidence/preset-sizes.json`](../../../evals/cyber-exposure-triage/evidence/preset-sizes.json).
