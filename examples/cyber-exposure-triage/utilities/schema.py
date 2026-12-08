#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The estate schema: every table and telemetry class the generator writes, with column order and storage types.

  python3.12 utilities/schema.py            # prints the data dictionary as Markdown

Imported by generate_data.py, build_database.py, the reference solution and the tests, so there is one definition.
Codes (env, tier, status, state, zone, control kinds) are listed as sets only: what a code means is stated in the
agency's SOP documents under data/documents/, not here. All timestamps are UTC ISO 8601 text in the tables; telemetry
`time` is a UTC timestamp column in Parquet. Standard library only.
"""
from collections import OrderedDict

TABLES = OrderedDict([
    ('business_services', {'columns': ['service_id', 'name', 'hva_designation'], 'pk': 'service_id', 'fk': {},
                           'types': {}}),
    ('cmdb_assets', {'columns': ['asset_id', 'hostname', 'fqdn', 'env_code', 'tier_code', 'service_id', 'owner_team',
                                 'os_name', 'os_build', 'status_code', 'retired_on'],
                     'pk': 'asset_id', 'fk': {'service_id': 'business_services(service_id)'}, 'types': {}}),
    ('edr_hosts', {'columns': ['sensor_id', 'host_label', 'last_seen'], 'pk': 'sensor_id', 'fk': {}, 'types': {}}),
    ('cloud_instances', {'columns': ['instance_id', 'name_tag', 'private_ip', 'public_ip', 'security_group_id'],
                         'pk': 'instance_id', 'fk': {}, 'types': {}}),
    ('ip_leases', {'columns': ['ip', 'asset_id', 'lease_start', 'lease_end'], 'pk': None,
                   'fk': {'asset_id': 'cmdb_assets(asset_id)'}, 'types': {}}),
    ('software_inventory', {'columns': ['asset_id', 'product', 'version', 'build'], 'pk': None,
                            'fk': {'asset_id': 'cmdb_assets(asset_id)'}, 'types': {}}),
    ('scanner_findings', {'columns': ['finding_id', 'target', 'cve_id', 'detected_version', 'cvss_base', 'first_seen',
                                      'last_seen', 'state_code'],
                          'pk': 'finding_id', 'fk': {}, 'types': {'cvss_base': 'REAL'}}),
    ('segments', {'columns': ['segment_id', 'zone_code'], 'pk': 'segment_id', 'fk': {}, 'types': {}}),
    ('interfaces', {'columns': ['asset_id', 'segment_id', 'ip'], 'pk': None,
                    'fk': {'asset_id': 'cmdb_assets(asset_id)', 'segment_id': 'segments(segment_id)'}, 'types': {}}),
    ('firewall_rules', {'columns': ['rule_id', 'src_segment', 'dst_segment', 'dst_port', 'action', 'priority',
                                    'enabled_from', 'enabled_to'],
                        'pk': 'rule_id', 'fk': {'src_segment': 'segments(segment_id)', 'dst_segment': 'segments(segment_id)'},
                        'types': {'dst_port': 'INTEGER', 'priority': 'INTEGER'}}),
    ('trust_edges', {'columns': ['src_asset', 'dst_asset', 'account', 'kind'], 'pk': None,
                     'fk': {'src_asset': 'cmdb_assets(asset_id)', 'dst_asset': 'cmdb_assets(asset_id)'}, 'types': {}}),
    ('controls', {'columns': ['control_id', 'asset_id', 'cve_id', 'kind', 'active_from', 'active_to'], 'pk': 'control_id',
                  'fk': {'asset_id': 'cmdb_assets(asset_id)'}, 'types': {}}),
    ('exceptions', {'columns': ['exception_id', 'asset_id', 'cve_id', 'approved_on', 'expires_on'], 'pk': 'exception_id',
                    'fk': {'asset_id': 'cmdb_assets(asset_id)'}, 'types': {}}),
    ('change_tickets', {'columns': ['ticket_id', 'asset_id', 'opened', 'closed', 'summary'], 'pk': 'ticket_id',
                        'fk': {'asset_id': 'cmdb_assets(asset_id)'}, 'types': {}}),
    # public snapshots loaded as tables so SQL (and Auto Ontology) can join them; the JSON and CSV originals stay in data/public
    ('kev_catalog', {'columns': ['cve_id', 'vendor_project', 'product', 'vulnerability_name', 'date_added', 'due_date', 'known_ransomware'],
                     'pk': 'cve_id', 'fk': {}, 'types': {}}),
    ('epss_scores', {'columns': ['cve_id', 'epss', 'percentile', 'score_date'], 'pk': 'cve_id', 'fk': {},
                     'types': {'epss': 'REAL', 'percentile': 'REAL'}}),
    ('vulnrichment', {'columns': ['cve_id', 'exploitation', 'automatable', 'technical_impact', 'ssvc_version', 'ssvc_timestamp'],
                      'pk': 'cve_id', 'fk': {}, 'types': {}}),
])

# OCSF-aligned subset: column names are OCSF attribute paths flattened with "_"; `time` is a UTC timestamp.
TELEMETRY = OrderedDict([
    ('http_activity', {'class_uid': 4002,
                       'columns': ['time', 'src_endpoint_ip', 'dst_endpoint_ip', 'dst_endpoint_port', 'http_request_http_method',
                                   'http_request_url_path', 'http_request_user_agent', 'http_response_code', 'traffic_bytes_in',
                                   'traffic_bytes_out', 'disposition'],
                       'types': {'dst_endpoint_port': 'int32', 'http_response_code': 'int16', 'traffic_bytes_in': 'int64',
                                 'traffic_bytes_out': 'int64'}}),
    ('network_activity', {'class_uid': 4001,
                          'columns': ['time', 'src_endpoint_ip', 'dst_endpoint_ip', 'dst_endpoint_port', 'connection_info_protocol_name',
                                      'traffic_bytes'],
                          'types': {'dst_endpoint_port': 'int32', 'traffic_bytes': 'int64'}}),
    ('dns_activity', {'class_uid': 4003, 'columns': ['time', 'src_endpoint_ip', 'query_hostname', 'rcode'], 'types': {}}),
    ('process_activity', {'class_uid': 1007,
                          'columns': ['time', 'device_uid', 'process_name', 'process_cmd_line', 'parent_process_name', 'actor_user_name'],
                          'types': {}}),
    ('authentication', {'class_uid': 3002,
                        'columns': ['time', 'src_endpoint_ip', 'dst_endpoint_ip', 'user_name', 'auth_protocol', 'status'], 'types': {}}),
])

CODES = {
    'env_code': ['E1', 'E2', 'E3', 'E4'],
    'tier_code': ['T0', 'T1', 'T2', 'T3'],
    'status_code': ['A', 'R'],
    'hva_designation': ['Y', 'N', None],
    'state_code': ['O', 'F', 'V', 'X'],
    'zone_code': ['EXT', 'DMZ', 'APP', 'DATA', 'MGMT', 'LAB'],
    'action': ['allow', 'deny'],
    'control_kind': ['waf_vpatch', 'config'],
    'trust_kind': ['svc_account', 'admin'],
    'disposition': ['allowed', 'blocked'],
}

ID_FORMATS = {'asset_id': 'AS-#####', 'finding_id': 'FND-#######', 'rule_id': 'FW-####', 'control_id': 'CTL-####',
              'exception_id': 'EXC-####', 'ticket_id': 'CHG-#####', 'sensor_id': 'SNS-#####', 'instance_id': 'i-########',
              'segment_id': 'SEG-<zone>-<n>', 'doc_id': 'DOC-#####'}


def dictionary():
    lines = ['| Table | Columns | Key |', '| --- | --- | --- |']
    for name, spec in TABLES.items():
        lines.append(f"| `{name}` | {', '.join(f'`{c}`' for c in spec['columns'])} | {spec['pk'] or 'none'} |")
    lines += ['', '| Telemetry class | class_uid | Columns |', '| --- | --- | --- |']
    for name, spec in TELEMETRY.items():
        lines.append(f"| `{name}` | {spec['class_uid']} | {', '.join(f'`{c}`' for c in spec['columns'])} |")
    return '\n'.join(lines)


if __name__ == '__main__':
    print(dictionary())
