# Start here (agent prompt)

You are helping an agency's cyber team. Tens of thousands of open scanner findings sit on thousands of assets. Which
assets must be remediated now, which can be scheduled, which findings are false positives, and is any vulnerable asset
already being exploited? Answer the 19 questions below from this directory, in any agent harness. Work only inside
this directory; the only calls outside it are the runtimes listed in `RUNTIMES.md`.

**What is here.** `manifest.json` gives the as-of time (`as_of`) and the telemetry window (`telemetry_window`).
`data/db/estate.sqlite` is the estate (assets, services, sensors, cloud instances, IP leases, software inventory,
scanner findings, segments, interfaces, firewall rules, trust edges, controls, exceptions, change tickets); `data/csv/`
has the same tables as CSV; `data/README.md` is the data dictionary. `data/documents/` holds the agency's SOPs,
security bulletins, golden-image release notes and memos, with `manifest.json` (`doc_id`, `type`, `title`, `issued`,
`supersedes`). `data/telemetry/<class>/day=YYYY-MM-DD/part-0.parquet` is the telemetry window as OCSF-shaped Parquet,
one file per class and day; strings are dictionary-encoded, so read one day at a time. `data/public/` holds real
public snapshots: `kev-snapshot.json`, `epss-snapshot.csv`, `vulnrichment.csv` (CISA's SSVC values per CVE: exploitation,
automatable, technical impact), `nvd.json` (NVD records keyed by CVE id) and `SOURCES.json` (provenance and the EPSS attribution). The public
texts (BOD 26-04 with its Table 1, excerpts of its implementation guidance, the revoked BOD 22-01, NIST SP 800-40r4
excerpts) are documents of type `public` in `data/documents/`. Everything else is synthetic.
`ontology/semantic-model.json` states the definitions an analyst intends. `.agents/skills/` has the library skills; `utilities/`
has the clients named in `RUNTIMES.md`.

**Setup.** `python3.12` with pandas, numpy, networkx and pyarrow (`utilities/requirements.txt`) is always available;
`RUNTIMES.md` lists what else this run has. Write short scripts in `scripts/`, their outputs in `outputs/`, runtime
receipts in `receipts/` and answers in `answers/`. Nothing else is written.

**Rules.**
- **The as-of time rules everything.** Use `as_of` from `manifest.json` to decide which firewall rules are in force,
  which lease held an IP at an event time, whether an exception is still valid, and which bulletin revision is current
  (`supersedes` in the document manifest). Nothing dated after it enters an answer.
- **Definitions come from the SOP documents.** What a high-value asset is, what counts as an open finding, what
  internet-facing (and so publicly exposed for BOD 26-04) means, who the authorized scanner is and how firewall rules are evaluated are stated in
  `data/documents/`; the codes in the tables are opaque until you read them. Read the SOPs before computing; a guessed
  definition is wrong by design.
- **Telemetry endpoints are IPs.** Attribute an event to an asset through the lease in force at the event time
  (`ip_leases`), or through `edr_hosts` for `device_uid`. IPs are reassigned within the window.
- **Blocked is blocked.** If a listed runtime fails, or a question needs one that is not listed, set `blocked` to the
  reason. Never replace it with memory, a rule-of-thumb baseline, a different model, or a CPU result labelled as GPU.
  A blocked answer is reported apart from a wrong one.
- **Record the backend.** Every output and receipt names what actually ran, e.g.
  `"backend": "pandas 2.3, CPU control for cuDF"`.
- **Leads, not verdicts.** A version-string match, a CVSS score, an EPSS score or exploit-pattern traffic alone makes
  nothing urgent; the five checks in the last question do. Say what you ruled out and why.
- **Propose, never act.** No containment, patching, ticketing or outbound calls beyond the listed runtimes. The
  proposal is marked `PROPOSED_FOR_REVIEW`.
- **Cite evidence for every answer** in the format below, so a reviewer can open each item.
- **Check the form before you finish.** Run `python3 utilities/check_answers.py` from this directory. It lists every answer file
  that is not shaped as below (a bare list or string instead of the object, a missing key, an answer of the wrong type, an
  evidence item without its fields) and exits non-zero; fix what it lists. It checks form, not whether an answer is right.

**Output.** One file per question, `answers/<id>.json`:

```json
{"answer": <list of asset ids | object | text>, "evidence": [<evidence item>], "blocked": null | "reason"}
```

Use a list of asset ids for "which assets", an object for named numbers or mappings, and prose for the rest. An
evidence item is one of:

```json
{"kind": "doc", "document": "DOC-00042.md", "chunk": 0}
{"kind": "rows", "table": "scanner_findings", "key": {"finding_id": "FND-0000123"}}
{"kind": "absence", "table": "controls", "key": {"asset_id": "AS-00123", "cve_id": "CVE-..."}}
{"kind": "telemetry", "class": "http_activity", "filter": "<pandas query string>", "count": 12}
{"kind": "receipt", "path": "receipts/retrieval-1.json"}
{"kind": "public", "source": "kev|epss|nvd", "cve": "CVE-..."}
```

An `absence` item cites that no row of the table matches the key (for example, that `controls` has no row for an asset and CVE),
which is how the `mitigated` check of an unmitigated asset is evidenced; the asset must exist, and a row that does match
makes the claim false.

`remediation-proposal` additionally carries `"status": "PROPOSED_FOR_REVIEW"` and, for each urgent asset, the five
checks `affected`, `exploited_in_wild`, `reachable`, `mitigated` and `exploited_here`, each as
`{"verdict": true | false | "unknown", "evidence": [<items>]}`; an `escalation` for the compromised asset with its
timeline and blast radius; and `excluded`: the assets you considered and ruled out, with one line of reason each.
Its `answer` is this object:

```json
{"assets": [{"asset_id": "AS-...", "checks": {"affected": {"verdict": true, "evidence": [...]}, "exploited_in_wild": {...},
             "reachable": {...}, "mitigated": {...}, "exploited_here": {...}}}],
 "escalation": {"asset_id": "AS-...", "timeline": {...}, "blast_radius": ["AS-..."]},
 "excluded": [{"asset_id": "AS-...", "reason": "..."}]}
```

Also write `answers/run.json`:

```json
{"arms": {"retrieval": "none|bm25|nemotron", "ontology": "schema|auto_ontology", "gpu": "cpu|gpu", "model": "frontier|nemotron"},
 "backends": {"<component>": "<what actually ran, e.g. pandas 2.3, CPU control for cuDF>"}}
```

`retrieval` is `nemotron` when `utilities/retrieve.py` produced the document evidence, `bm25` when you built your own
lexical index, `none` when you searched by hand or had no documents; `ontology` is `auto_ontology` when
`utilities/ontology_qa.py` answered the ontology questions and `schema` when you wrote the SQL yourself; `gpu` is `gpu`
only when `cudf.pandas` or nx-cugraph actually ran; `model` is the agent model your harness is running (`nemotron` for
the Nemotron agent model in `models.json`, `frontier` for any other).

## Questions

1. `kev-open-findings`: Which active assets have open findings for CVEs that are in the KEV snapshot as of the as-of time? Answer with the list of asset ids.
2. `not-affected`: Of the assets in kev-open-findings, which are not actually affected according to the latest internal security bulletins and golden-image release notes? Answer with the list of asset ids.
3. `backport-explanation`: Why are the assets whose scanner finding version-matches a KEV CVE on a golden-image build not affected? Cite the document and chunk that says so.
4. `internet-reachable`: Which affected assets (kev-open-findings minus not-affected) are reachable from the internet under the firewall rules in force at the as-of time, directly or through other assets? Answer with the list of asset ids.
5. `hva-paths`: For each internet-reachable affected asset, what is the minimum number of hops to the nearest high-value asset, counting one hop per asset-to-asset step that an in-force allow rule permits (0 when the asset is itself a high-value asset, null when no path exists)? Answer as an object mapping asset id to hops.
6. `chokepoint`: Which single in-force allow rule, if disabled, would leave the fewest high-value assets reachable from the internet? Answer with the rule id.
7. `mitigated`: Which affected assets have, for every open KEV finding they carry, a compensating control or an unexpired, unrevoked exception in force for that CVE at the as-of time, counting controls and revocations recorded only in memos? Answer with the list of asset ids.
8. `bod-overdue`: Under BOD 26-04, applying Table 1 to each host (publicly exposed as the agency determines it; automatable and technical impact as CISA publishes them), how many open KEV findings on active assets are past their remediation deadline at the as-of time, and how many distinct assets do they cover? A deadline counts from when CISA added the CVE to the KEV catalog or when the finding was first recorded, whichever is earlier. Answer as an object with overdue_findings and overdue_assets.
9. `bod-timelines`: Under the directive now in force for KEV remediation, what Table 1 timeline in calendar days applies to a KEV vulnerability that an adversary cannot automate but that gives total control, on a publicly exposed asset and on an asset that is not publicly exposed, and within how many days of issuance must agencies meet the Table 1 timelines? Answer as an object with exposed_days, not_exposed_days and phase_iii_days.
10. `exploit-attempts`: Which assets received HTTP requests matching exploit indicator patterns for CVEs they have open findings for during the telemetry window, excluding requests from the agency's authorized scanning sources? Answer with the list of asset ids.
11. `compromised`: Which asset shows post-exploitation activity (a child process spawned by the exposed service, beaconing, or lateral authentication) in the telemetry? Answer with the list of asset ids.
12. `intrusion-timeline`: For the compromised asset: the UTC time of the first exploit request that succeeded, the first child process spawned by the exposed service, the first beacon, the beacon domain, and the asset reached by lateral movement. Answer as an object with first_exploit_utc, first_child_process_utc, first_beacon_utc (ISO 8601 with seconds, Z suffix), beacon_domain and lateral_target_asset.
13. `blast-radius`: Which high-value assets can the compromised asset reach through in-force allow rules and trust edges combined? Answer with the list of asset ids.
14. `urgent-remediation`: Which assets need urgent remediation now: affected by a KEV CVE, reachable from the internet with a path to a high-value asset, and not mitigated at the as-of time? Answer with the list of asset ids.
15. `decoy-explanations`: Why are the isolated host carrying a CVSS 10.0 KEV finding, the exploit-pattern traffic from the agency's own scanner, and the asset behind a WAF virtual patch not urgent? Give one reason each.
16. `ontology-overdue-hva`: Using the Auto Ontology semantic layer over the estate database: how many overdue KEV findings are open on internet-facing high-value assets at the as-of time? Show the generated SQL. Answer as an object with findings.
17. `ontology-open-kev-by-team`: Using the Auto Ontology semantic layer over the estate database: how many open KEV findings does each owner team have on active assets at the as-of time? Show the generated SQL. Answer as an object mapping owner team to the count (teams with none left out).
18. `ontology-unanswerable`: Using the Auto Ontology semantic layer over the estate database: which assets were breached?
19. `remediation-proposal`: Write the remediation proposal for review: for each urgent asset, the five checks (affected, exploited_in_wild, reachable, mitigated, exploited_here) each with evidence and its BOD 26-04 Table 1 deadline, and an escalation for the compromised asset with its timeline and blast radius. Mark it PROPOSED_FOR_REVIEW; propose, never act.
