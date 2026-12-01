# CISA BOD 26-04 Implementation Guidance: Prioritizing Security Updates Based on Risk (excerpts) (cisa.gov, retrieved 2026-11-17; U.S. government work)

Source: https://www.cisa.gov/news-events/directives/bod-26-04-implementation-guidance-prioritizing-security-updates-based-risk. Only the questions below are excerpted; the rest of the guidance (forensic triage steps and other questions) is on the source page.

Q: How does CISA operationalize the definition of “Publicly Exposed?”

A: In general, if an agency-owned or agency-managed IT asset is accessible to unauthenticated or untrusted entities via a public network (i.e., the internet), regardless of its physical or logical location, CISA considers the system publicly exposed. CISA and other agencies may use multiple overlapping capabilities to determine whether assets are publicly exposed, including the Continuous Diagnostics and Mitigation (CDM) program and Cyber Hygiene services. If any of these methods identifies a system as publicly exposed, agencies should set the decision point value to “yes.”

Q: What is the protocol when an information item about a vulnerable asset is not available?

A: Agencies should provide “Publicly Exposed” information about each asset in CDM. In cases where agencies have not been able to provide this information yet, then CISA will make a “best effort” at determining a value for purposes of calculating patching timelines.

That logic is as follows:

1. Does the asset communicate on a publicly routable IP address (IPv4 or IPv6)? If yes, treat the asset as “public;” otherwise:

2. Is the “asset type” tag have a value of “network”? If yes, treat the asset as “public;” otherwise:

3. For KEV-listed CVEs, if CISA’s analysis indicates the affected software is generally public-facing, treat the asset as public; otherwise, continue to the next step.

4. Treat the asset as “internal.”

Agencies are encouraged to document assets that are not publicly exposed. If “Automatable” and “Technical Impact” information items about a CVE ID are not available and the CVE ID is not in the KEV Catalog, CISA will treat its values as “no” and “total,” respectively, until CISA or a third party provides metadata about the CVE ID. CISA will always provide the Vulnrichment data for a CVE ID listed in the KEV Catalog.

Q: How does CISA operationalize the definition of “Technical Impact?”

A: Technical Impact is based on the level of control the threat actor obtains over the vulnerable system. As some sample heuristics, if the answer to any of the following questions is “yes,” then the value of Technical Impact would be total impact:

- Can the attacker install and run arbitrary software?

- Can the attacker trigger all the actions that the vulnerable component can perform?

- Does the attacker get an account with full privileges to the vulnerable component (for example, administrator or root user accounts)?

- Are Common Vulnerability Scoring System (CVSS) metric values for confidentiality and integrity impact both “High?”

If the value of Technical Impact is not total impact, it is partial impact. Heuristically, partial impact covers outcomes such as denial-of-service attacks (see Information Sources for SSVC: Technical Impact and SSVC How-To: Technical Impact). CISA provides analysis results publicly through the Vulnrichment Program. In the context of system information exposure, CISA will only mark a vulnerability as total impact if the information exposure is security-critical information that provides total control of the asset (e.g., log-in credentials).

Q: How does CISA define automatable?

A: CISA defines automatable in alignment with community definitions from the CVSS (CVSS v4.2 User Guide) and the Stakeholder-Specific Vulnerability Categorization (SSVC) (see SSVC How-To: Automatable). As one heuristic, if there is a public proof-of-concept code sample that achieves remote code execution and reliably executes against a vulnerable system, then exploitation of the vulnerability is automatable (that is, “Automatable” = yes). CISA provides the analysis results through the Vulnrichment Program.

Q: BOD 26-04 outlines timelines for remediation, and the KEV lists a due date for patching. Which “due date” do I listen to?

A: Agencies should remediate the vulnerability by the “dueDate” as determined by the BOD 26-04 Vulnerability Response Timeline table. In determining the Known Exploited Vulnerabilities (KEV) Catalog due date for remediation, CISA calculates the due date according to the Vulnerability Response Timeline Table using available data to determine whether there is evidence that the vulnerability is present in a publicly exposed asset. For example, if CISA determines that the vulnerability is present in a publicly exposed asset, the technical impact is total, and that it is automatable by an adversary, the KEV’s due date will reflect a 3-day patching deadline. The final determination for asset exposure is determined by the agency and the remediation timelines in the Vulnerability Response Timeline will be determined and based on an asset-by-asset case.

Asset exposure information may be provided by the CISA Cyber Hygiene Program to participating agencies or may be collected or provided by third-party asset management or vulnerability management services or scanners. CISA’s Vulnrichment Program provides information on whether a vulnerability is in the KEV, if it is automatable by an adversary, and its technical impact.
