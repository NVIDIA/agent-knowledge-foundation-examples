# Third-party license and source notices

The root [Apache 2.0 license](LICENSE.md) applies to NVIDIA-authored source unless a component declares its own license.
Copied components retain their upstream attribution and notices. The [dependency manifest](DEPENDENCIES.md)
identifies licenses and versions for packages that users install.

## Copied source in the repository

- The [skill lockfile](skills.lock.json) records the origins and pinned source revisions for cuDF, cuML,
  cuOpt, and Auto Ontology. See their upstream texts below and the notices retained alongside copied files.
- The `accelerated-computing-cudf` skill is copyright © 2026 NVIDIA CORPORATION & AFFILIATES.
  The skill is distributed under `CC-BY-4.0 AND Apache-2.0`, as declared by the
  [pinned upstream skill](https://github.com/NVIDIA/cudf/blob/26d20b66654c3594c553d99a9efddbfb94c1c7ee/skills/accelerated-computing-cudf/SKILL.md).
- The cuGraph skill was first proposed in [rapidsai/cugraph#5674](https://github.com/rapidsai/cugraph/pull/5674)
  and is maintained here. The NVIDIA-authored snapshot uses Apache 2.0.
- The NVIDIA-authored market analytics files are adapted from the market demo. Their
  [component license](evals/market-analysis/gpu/market_analytics/LICENSE) and
  [NOTICE](evals/market-analysis/gpu/market_analytics/NOTICE) identify the source and modifications.

## License and notice texts

Package entries contain the publisher's license and notice files from the linked distribution. GPU project
entries link the upstream source texts. Check the notices in the artifacts actually installed for platform-specific
bundled components and transitive dependencies. The proprietary CUDA wheels are installed separately under
the applicable [NVIDIA terms](https://docs.nvidia.com/cuda/eula/index.html).

| Component | Upstream evidence | Texts in this repository |
| --- | --- | --- |
| auto-ontology | [8ff3060a29bb8cb7c301ecf3945fc0a5fab009eb](https://raw.githubusercontent.com/NVIDIA/auto-ontology/8ff3060a29bb8cb7c301ecf3945fc0a5fab009eb/LICENSE) — Copied skills at the lockfile revision and optional evaluator source | [LICENSE](licenses/auto-ontology/LICENSE) |
| cuda-pathfinder | [1.9.1](https://files.pythonhosted.org/packages/62/8e/e6101ff068e7e78b362879ffc0c7cbfe68c9742943c9b034f009fe19f88f/cuda_pathfinder-1.9.1-py3-none-any.whl) | [licenses/LICENSE](licenses/cuda-pathfinder/licenses/LICENSE) |
| `accelerated-computing-cudf` skill | [Pinned cuDF skill source](https://github.com/NVIDIA/cudf/blob/26d20b66654c3594c553d99a9efddbfb94c1c7ee/skills/accelerated-computing-cudf/SKILL.md) | [CC-BY-4.0 legal text](licenses/cudf/CC-BY-4.0.txt) and [Apache-2.0 license](licenses/cudf/LICENSE) |
| cuDF project and GPU package source | [Upstream Apache-2.0 license](https://raw.githubusercontent.com/NVIDIA/cudf/26d20b66654c3594c553d99a9efddbfb94c1c7ee/LICENSE) | [Apache-2.0 license](licenses/cudf/LICENSE) |
| cugraph | [main](https://raw.githubusercontent.com/rapidsai/cugraph/main/LICENSE) — cuGraph project source for the graph wheels | [LICENSE](licenses/cugraph/LICENSE) |
| cuml | [8c48fcb8929bb564bd7286c06ec9ba130e821d3c](https://raw.githubusercontent.com/NVIDIA/cuml/8c48fcb8929bb564bd7286c06ec9ba130e821d3c/LICENSE) — Copied skill at the lockfile revision and cuML project source | [LICENSE](licenses/cuml/LICENSE) |
| cuopt | [d9c73c82fcd58276b8a5842bf227f4548c63aa53](https://raw.githubusercontent.com/NVIDIA/cuopt/d9c73c82fcd58276b8a5842bf227f4548c63aa53/LICENSE) — Copied skills at the lockfile revision and cuOpt project source | [LICENSE](licenses/cuopt/LICENSE) |
| cupy | [v14.2.0](https://raw.githubusercontent.com/cupy/cupy/v14.2.0/LICENSE) — CuPy project source for the listed CUDA wheels | [LICENSE](licenses/cupy/LICENSE) |
| cuvs | [main](https://raw.githubusercontent.com/NVIDIA/cuvs/main/LICENSE) — cuVS project source for the vector search wheels | [LICENSE](licenses/cuvs/LICENSE) |
| kumo-connectors | [1.0.2](https://files.pythonhosted.org/packages/d4/b3/39d3d84291e2a195caef5a1a25e29e83b138618cf48f6093a1fe2e172b91/kumo_connectors-1.0.2-py3-none-any.whl) | [licenses/LICENSE](licenses/kumo-connectors/licenses/LICENSE) · [licenses/NOTICE](licenses/kumo-connectors/licenses/NOTICE) |
| kumo-relational-client | [1.0.2](https://files.pythonhosted.org/packages/0c/50/f9696cd7eee6f278baeea06acc006c06c99b82d2623445ea9ec98ce1b9aa/kumo_relational_client-1.0.2-py3-none-any.whl) | [licenses/LICENSE](licenses/kumo-relational-client/licenses/LICENSE) · [licenses/NOTICE](licenses/kumo-relational-client/licenses/NOTICE) |
| kumo-relational-engine | [1.0.2](https://files.pythonhosted.org/packages/42/5b/dedd609ab8344b64136641bd841469529648fa483c10e8538fffb145e777/kumo_relational_engine-1.0.2-cp310-cp310-macosx_11_0_arm64.whl) | [licenses/LICENSE](licenses/kumo-relational-engine/licenses/LICENSE) · [licenses/NOTICE](licenses/kumo-relational-engine/licenses/NOTICE) |
| nemo-gym | [0.7.0](https://files.pythonhosted.org/packages/6c/bc/961a0a2e373c3eef49e53ec0216f93c4ade66b5e610cacdff43886d9bb18/nemo_gym-0.7.0-py3-none-any.whl) | [licenses/LICENSE](licenses/nemo-gym/licenses/LICENSE) |
| nemo-retriever | [26.8.2](https://files.pythonhosted.org/packages/58/b3/6c190210d71307d753cbd9b2d4fc07856a890f61d9c56a330fa8eb5d4e00/nemo_retriever-26.8.2-py3-none-any.whl) | [licenses/LICENSE](licenses/nemo-retriever/licenses/LICENSE) |
| networkx | [3.6.1](https://files.pythonhosted.org/packages/9e/c9/b2622292ea83fbb4ec318f5b9ab867d0a28ab43c5717bb85b0a5f6b3b0a4/networkx-3.6.1-py3-none-any.whl) | [licenses/LICENSE.txt](licenses/networkx/licenses/LICENSE.txt) |
| numpy | [2.4.6](https://files.pythonhosted.org/packages/97/12/70b5d0d7c15e1ebb8a6a84a8caa1d19e181d84fb58bb6d70aca29099dec1/numpy-2.4.6-cp313-cp313-macosx_14_0_arm64.whl) | [licenses/LICENSE.txt](licenses/numpy/licenses/LICENSE.txt) · [licenses/numpy/linalg/lapack_lite/LICENSE.txt](licenses/numpy/licenses/numpy/linalg/lapack_lite/LICENSE.txt) · [licenses/numpy/ma/LICENSE](licenses/numpy/licenses/numpy/ma/LICENSE) · [licenses/numpy/_core/include/numpy/libdivide/LICENSE.txt](licenses/numpy/licenses/numpy/_core/include/numpy/libdivide/LICENSE.txt) · [licenses/numpy/_core/src/npysort/x86-simd-sort/LICENSE.md](licenses/numpy/licenses/numpy/_core/src/npysort/x86-simd-sort/LICENSE.md) · [licenses/numpy/_core/src/highway/LICENSE](licenses/numpy/licenses/numpy/_core/src/highway/LICENSE) · [licenses/numpy/_core/src/multiarray/dragon4_LICENSE.txt](licenses/numpy/licenses/numpy/_core/src/multiarray/dragon4_LICENSE.txt) · [licenses/numpy/_core/src/common/pythoncapi-compat/COPYING](licenses/numpy/licenses/numpy/_core/src/common/pythoncapi-compat/COPYING) · [licenses/numpy/_core/src/umath/svml/LICENSE](licenses/numpy/licenses/numpy/_core/src/umath/svml/LICENSE) · [licenses/numpy/fft/pocketfft/LICENSE.md](licenses/numpy/licenses/numpy/fft/pocketfft/LICENSE.md) · [licenses/numpy/random/LICENSE.md](licenses/numpy/licenses/numpy/random/LICENSE.md) · [licenses/numpy/random/src/mt19937/LICENSE.md](licenses/numpy/licenses/numpy/random/src/mt19937/LICENSE.md) · [licenses/numpy/random/src/sfc64/LICENSE.md](licenses/numpy/licenses/numpy/random/src/sfc64/LICENSE.md) · [licenses/numpy/random/src/pcg64/LICENSE.md](licenses/numpy/licenses/numpy/random/src/pcg64/LICENSE.md) · [licenses/numpy/random/src/philox/LICENSE.md](licenses/numpy/licenses/numpy/random/src/philox/LICENSE.md) · [licenses/numpy/random/src/splitmix64/LICENSE.md](licenses/numpy/licenses/numpy/random/src/splitmix64/LICENSE.md) · [licenses/numpy/random/src/distributions/LICENSE.md](licenses/numpy/licenses/numpy/random/src/distributions/LICENSE.md) |
| nx-cugraph | [main](https://raw.githubusercontent.com/rapidsai/nx-cugraph/main/LICENSE) — nx-cugraph project source for the graph wheels | [LICENSE](licenses/nx-cugraph/LICENSE) |
| openai | [3.66.0](https://files.pythonhosted.org/packages/48/5b/4e59853072e27be02f6b5f8f4b0a5e0cec5ef3505b385358f77e2137d243/openai-3.66.0-py3-none-any.whl) | [licenses/LICENSE](licenses/openai/licenses/LICENSE) |
| pandas | [2.3.3](https://files.pythonhosted.org/packages/31/94/72fac03573102779920099bcac1c3b05975c2cb5f01eac609faf34bed1ca/pandas-2.3.3-cp313-cp313-macosx_11_0_arm64.whl) | [LICENSE](licenses/pandas/LICENSE) |
| Pillow | [13.0.0](https://files.pythonhosted.org/packages/41/9f/e5b51f2ce8ef4563215334035403ce61a244f93a2e65c24a940131618f87/pillow-13.0.0-cp314-cp314-win_arm64.whl) | [licenses/LICENSE](licenses/Pillow/licenses/LICENSE) |
| pydantic | [2.14.4](https://files.pythonhosted.org/packages/8a/8c/824a686c4ba815ddb0722f9e66272088bccd4e1ae1d2f7015375e4a4fc7f/pydantic-2.14.4-py3-none-any.whl) | [licenses/LICENSE](licenses/pydantic/licenses/LICENSE) |
| pytest | [9.2.0](https://files.pythonhosted.org/packages/51/39/1f5d8c8877a0fa327db959c19341d4be61660de1ab6b7391f9eb805bcd67/pytest-9.2.0-py3-none-any.whl) | [licenses/LICENSE](licenses/pytest/licenses/LICENSE) |
| PyYAML | [6.0.4](https://files.pythonhosted.org/packages/c1/5a/6b53e1711a78fcc14619a341618c36b862ad8c634e7bc43ae18e6a7376b2/pyyaml-6.0.4-cp313-cp313-win32.whl) | [licenses/LICENSE](licenses/PyYAML/licenses/LICENSE) |
| requests | [2.34.2](https://files.pythonhosted.org/packages/a0/f4/c67b0b3f1b9245e8d266f0f112c500d50e5b4e83cb6f3b71b6528104182a/requests-2.34.2-py3-none-any.whl) | [licenses/LICENSE](licenses/requests/licenses/LICENSE) · [licenses/NOTICE](licenses/requests/licenses/NOTICE) |
| scikit-learn | [1.9.1](https://files.pythonhosted.org/packages/9e/08/7a89bcdadd1fff0d464d01056417b646c9abcbc54f7297a0a1203bba5ebb/scikit_learn-1.9.1-cp313-cp313-win_arm64.whl) | [licenses/COPYING](licenses/scikit-learn/licenses/COPYING) |
| scipy | [1.18.1](https://files.pythonhosted.org/packages/9a/d7/21d890274f75ea37a8209d5519e72da3da90302e3b9fb8397a0918386a62/scipy-1.18.1-cp313-cp313-macosx_14_0_arm64.whl) | [LICENSE.txt](licenses/scipy/LICENSE.txt) |

## Cyber exposure triage inputs and tools

The example ships synthetic records alongside separately sourced public data. [SOURCES.json](examples/cyber-exposure-triage/data/public/SOURCES.json) records the retrieval dates, file hashes, and terms for the nine snapshots and derived files. The project license applies to the NVIDIA-authored example code. The public snapshots retain their source terms.

| Material | Source and license |
| --- | --- |
| CISA KEV catalog snapshot | [CC0 1.0 dedication](licenses/cisa-kev/LICENSE) |
| FIRST EPSS score snapshot | Attribution to [FIRST EPSS](https://www.first.org/epss/) and its score provider, Empirical Security. See the [EPSS attribution guidance](https://www.first.org/epss/faq) and the snapshot manifest. |
| NVD records and derived excerpts | [NVD API terms](https://nvd.nist.gov/developers/terms-of-use). This product uses the NVD API but is not endorsed or certified by the NVD. |
| CISA Vulnrichment fields from CVE records | [CVE Program terms](https://www.cve.org/Legal/TermsOfUse) and [CISA Vulnrichment](https://github.com/cisagov/vulnrichment). |
| CISA directives and NIST guidance excerpts | U.S. government works as identified in the snapshot manifest. |
| `pyarrow` 26.0.0 | [Apache 2.0 license](licenses/pyarrow/LICENSE.txt) and [publisher notice](licenses/pyarrow/NOTICE.txt). |
| `pypdf` 7.3.1 | [BSD-3-Clause license](licenses/pypdf/LICENSE). |
| `@earendil-works/pi-coding-agent` 0.84.0 | [MIT license](licenses/pi-coding-agent/LICENSE). |
| NeMo Relay CLI 0.11.0 | [Apache 2.0 source license](licenses/nemo-relay/LICENSE). |
