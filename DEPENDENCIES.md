# Dependency license manifest

The Python packages below are installed into the user's environment. The repository distributes source and examples. Its copied source is documented in [skills.lock.json](skills.lock.json) and the [market analytics notice](evals/market-analysis/gpu/market_analytics/NOTICE). Installation constraints live in the requirements files and setup code. The metadata versions cited below are evidence for the license entries and do not change those constraints.
See [third-party notices and license texts](THIRD_PARTY_NOTICES.md) for the publisher's notices and upstream texts.

## CPU, evaluation, and development

| Package | Use | License evidence |
| --- | --- | --- |
| `pandas` | Examples and evaluation | [BSD-3-Clause (2.3.3)](https://pypi.org/project/pandas/2.3.3/) |
| `numpy` | Numeric arrays and evaluation | [BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 (2.4.6 package metadata)](https://pypi.org/project/numpy/2.4.6/) |
| `scipy` | CPU analytics and solver paths | [BSD-3-Clause (1.18.1 project license)](https://pypi.org/project/scipy/1.18.1/) |
| `scikit-learn` | CPU analytics, imported as `sklearn` | [BSD-3-Clause (1.9.1)](https://pypi.org/project/scikit-learn/1.9.1/) |
| `networkx` | Graph analysis | [BSD-3-Clause (3.6.1)](https://pypi.org/project/networkx/3.6.1/) |
| `pydantic` | Data models | [MIT (2.14.4)](https://pypi.org/project/pydantic/2.14.4/) |
| `requests` | HTTP client | [Apache-2.0 (2.34.2)](https://pypi.org/project/requests/2.34.2/) |
| `pyarrow` | Cyber exposure data generation and evaluation | [Apache-2.0 (26.0.0)](https://pypi.org/project/pyarrow/26.0.0/) |
| `pypdf` | Optional public-document snapshot refresh | [BSD-3-Clause (7.3.1)](https://pypi.org/project/pypdf/7.3.1/) |
| `PyYAML` | RelBench manifest loading, imported as `yaml` | [MIT (6.0.4)](https://pypi.org/project/PyYAML/6.0.4/) |
| `pytest` | Offline tests | [MIT (9.2.0)](https://pypi.org/project/pytest/9.2.0/) |
| `kumo-relational-client[relational]` | Optional Kumo client, pinned to 1.0.2 | [Apache-2.0 (1.0.2)](https://pypi.org/project/kumo-relational-client/1.0.2/) |
| `kumo-connectors` | Installed by the Kumo client | [Apache-2.0 (1.0.2)](https://pypi.org/project/kumo-connectors/1.0.2/) |
| `kumo-relational-engine` | Installed by the client's `relational` extra | [Apache-2.0 (1.0.2)](https://pypi.org/project/kumo-relational-engine/1.0.2/) |
| `nemo-gym` | Optional supply-chain resource servers, pinned to 0.7.0 | [Apache-2.0 (0.7.0)](https://pypi.org/project/nemo-gym/0.7.0/) |
| `Pillow` | Image generation and parser evaluation, imported as `PIL` | [MIT-CMU (13.0.0 package metadata)](https://pypi.org/project/Pillow/13.0.0/) |
| `nemo-retriever` | Optional parser evaluation | [Apache-2.0 (26.8.2)](https://pypi.org/project/nemo-retriever/26.8.2/) |
| `openai` | Optional Auto Ontology evaluation client | [Apache-2.0 (3.66.0)](https://pypi.org/project/openai/3.66.0/) |

## Optional GPU packages

The market and billing [GPU requirements](examples/market-analysis/utilities/requirements-gpu.txt) use CUDA 12 wheels. The [billing GPU requirements](examples/provider-billing-integrity/utilities/requirements-gpu.txt) also list CUDA runtime libraries. The [supply-chain GPU setup](evals/supply-chain-analytics-stack/fullstack/gpu_setup.py) selects CUDA 12 or 13 wheels. The RAPIDS entries cite the source project license. Check the notices shipped with the wheel versions used for a release to review any bundled components.

| Package | License evidence |
| --- | --- |
| `cudf-cu12`, `cudf-cu13` | [Apache-2.0 (cuDF source)](https://github.com/NVIDIA/cudf/blob/main/LICENSE) |
| `cuml-cu12`, `cuml-cu13` | [Apache-2.0 (cuML source)](https://github.com/NVIDIA/cuml/blob/main/LICENSE) |
| `nx-cugraph-cu12`, `nx-cugraph-cu13` | [Apache-2.0 (nx-cugraph source)](https://github.com/rapidsai/nx-cugraph/blob/main/LICENSE) |
| `libcugraph-cu12`, `pylibcugraph-cu12` | [Apache-2.0 (cuGraph source)](https://github.com/rapidsai/cugraph/blob/main/LICENSE) |
| `libcuvs-cu12` | [Apache-2.0 (cuVS source)](https://github.com/NVIDIA/cuvs/blob/main/LICENSE) |
| `cuopt-cu12`, `cuopt-cu13` | [Apache-2.0 (cuOpt source)](https://github.com/NVIDIA/cuopt/blob/main/LICENSE) |
| `cuda-pathfinder` | [Apache-2.0 (1.9.1)](https://pypi.org/project/cuda-pathfinder/1.9.1/) |
| `cupy-cuda12x`, `cupy-cuda13x` | MIT ([CUDA 12 metadata](https://pypi.org/project/cupy-cuda12x/14.2.0/), [CUDA 13 metadata](https://pypi.org/project/cupy-cuda13x/14.2.0/)) |
| `nvidia-cuda-nvrtc-cu12` | [NVIDIA proprietary](https://pypi.org/project/nvidia-cuda-nvrtc-cu12/12.9.86/) |
| `nvidia-cublas-cu12` | [NVIDIA proprietary](https://pypi.org/project/nvidia-cublas-cu12/12.9.3.13/) |
| `nvidia-cusolver-cu12` | [NVIDIA proprietary](https://pypi.org/project/nvidia-cusolver-cu12/11.7.5.82/) |
| `nvidia-cusparse-cu12` | [NVIDIA proprietary](https://pypi.org/project/nvidia-cusparse-cu12/12.5.10.65/) |
| `nvidia-curand-cu12` | [NVIDIA proprietary](https://pypi.org/project/nvidia-curand-cu12/10.3.10.19/) |
| `nvidia-cufft-cu12` | [NVIDIA proprietary](https://pypi.org/project/nvidia-cufft-cu12/11.4.1.4/) |
| `nvidia-nvjitlink-cu12` | [NVIDIA proprietary](https://pypi.org/project/nvidia-nvjitlink-cu12/12.9.86/) |

See the [NVIDIA CUDA Toolkit EULA](https://docs.nvidia.com/cuda/eula/index.html) for CUDA Toolkit terms and the individual wheels for their included terms.

## External evaluation prerequisites

| Component | Use | License evidence |
| --- | --- | --- |
| `auto-ontology-server` 1.1.0 | Optional external evaluator installed in a separate worktree for the [recorded run](evals/supply-chain-analytics-stack/docs/ITERATION.md). The server build is outside this source distribution. | [Apache-2.0 license](https://github.com/NVIDIA/auto-ontology/blob/eb8dd0621d07db3033fe3fddc68f62ff72614610/LICENSE) and [source third-party notices](https://github.com/NVIDIA/auto-ontology/blob/eb8dd0621d07db3033fe3fddc68f62ff72614610/THIRD_PARTY_NOTICES.md) at the recorded Auto Ontology revision. A wheel rebuilt from that revision contains `.dist-info/licenses/LICENSE`. The upstream third-party notices are provided separately in the source repository. |
| Auto Ontology Eval (`ontology-sql-eval` in package metadata) | External evaluation worktree used for the [recorded run](evals/supply-chain-analytics-stack/docs/ITERATION.md). The harness is outside this source distribution. | [Apache-2.0 license](https://github.com/NVIDIA/auto-ontology-eval/blob/152cbe95c85b49f627e79519cb84e71effdf4c88/LICENSE) and [third-party notices](https://github.com/NVIDIA/auto-ontology-eval/blob/152cbe95c85b49f627e79519cb84e71effdf4c88/THIRD_PARTY_NOTICES.md) from `NVIDIA/auto-ontology-eval` at the recorded revision. |
| `evals.nemo_gym.relbench` | External adapter referenced by the [standalone Kumo RelBench runner](scripts/run_kumo_relbench.py). | The adapter source is outside this release. The repository ships the runner, which requires a separate copy of the adapter for grading and execution. |


## Cyber exposure sandbox build tools

The [sandbox Dockerfile](evals/cyber-exposure-triage/sandbox/Dockerfile) installs the following tools when users build the image locally. The base images and Debian packages have their own package notices. Review those notices for the resolved image before distributing a built container.

| Tool | Use | License evidence |
| --- | --- | --- |
| `@earendil-works/pi-coding-agent` | Eval harness, pinned to 0.84.0 | [MIT (v0.84.0)](https://github.com/earendil-works/pi/blob/v0.84.0/LICENSE) |
| `nemo-relay-cli-bin` | Eval runner, pinned to 0.11.0 | [Apache-2.0 (upstream 0.11.0)](https://github.com/NVIDIA/NeMo-Relay/blob/0.11.0/LICENSE) |

This inventory covers the declared Python requirements and identified setup and optional evaluation imports. Transitive dependencies and bundled notices vary with the resolved versions and platform. Hosted APIs have their own service terms.
