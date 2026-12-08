# Contributing

> **Internal note (remove before this repository is made public):** an Auto Ontology refactor is landing soon that
> moves its answer flow to ReAct tools. Run the examples' Auto Ontology steps (and the ontology studies) against that
> version once it lands, and update the `nvidia-ontology-*` skills with `python3 scripts/install_skills.py --refresh`.

Keep examples lightweight: a prompt, small or generated data, the utilities the agent may call, and an eval kit kept
apart from what the agent sees.

- **Add an example:** `examples/<name>/` (README with a quickstart, prompt, data or generator, `models.json`) and
  `evals/<name>/` (reference answers and scoring). Add a row to the README's example table and its value matrix, and
  tests under `tests/`.
- **Skills:** use the libraries' own skills (`python3 scripts/install_skills.py --refresh` updates them from each
  library's main). Write one here only when the library publishes none, as for Kumo and cuGraph.
- **Results:** put each study's spec in `evals/studies/` before running it, and its evidence under
  `evals/<example>/evidence/`. A test fails if an ignore rule hides an evidence file. Report what didn't work too.
- **Before a pull request:** `pip install -r requirements-dev.txt && python3.12 -m pytest -q tests`. Never commit
  keys, `.env` files or raw traces.

## Signing Off Your Work

We require contributors to sign off on every commit under the Developer Certificate of Origin (DCO).
Your sign-off certifies that the contribution is your original work or that you have the right to
submit it under the same or a compatible license. Pull requests must contain only signed-off commits.

Use the Git sign-off option when creating a commit.

```bash
git commit -s -m "Describe your change"
```

Git adds a trailer using the name and email from your Git configuration.

```text
Signed-off-by: Your Name <your.email@example.com>
```

### Full text of the DCO

```text
Developer Certificate of Origin
Version 1.1

Copyright (C) 2004, 2006 The Linux Foundation and its contributors.

Everyone is permitted to copy and distribute verbatim copies of this
license document, but changing it is not allowed.


Developer's Certificate of Origin 1.1

By making a contribution to this project, I certify that:

(a) The contribution was created in whole or in part by me and I
    have the right to submit it under the open source license
    indicated in the file; or

(b) The contribution is based upon previous work that, to the best
    of my knowledge, is covered under an appropriate open source
    license and I have the right under that license to submit that
    work with modifications, whether created in whole or in part
    by me, under the same open source license (unless I am
    permitted to submit under a different license), as indicated
    in the file; or

(c) The contribution was provided directly to me by some other
    person who certified (a), (b) or (c) and I have not modified
    it.

(d) I understand and agree that this project and the contribution
    are public and that a record of the contribution (including all
    personal information I submit with it, including my sign-off) is
    maintained indefinitely and may be redistributed consistent with
    this project or the open source license(s) involved.
```

[Developer Certificate of Origin](https://developercertificate.org/)
