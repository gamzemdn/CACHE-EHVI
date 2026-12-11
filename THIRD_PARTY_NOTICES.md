# Third-party notices

CACHE-EHVI v0.2.0 references third-party software for installation and execution. The referenced projects retain their own copyright and license terms. This notice covers the references in the release. The distribution does not include their runtimes, Python wheels, GitHub Actions source, matching adapters, or container images.

| Dependency | Attribution and terms |
| --- | --- |
| Nextflow 25.10.9 | Nextflow contributors. The installer retrieves the upstream binary and verifies its recorded digest. The tagged source carries Apache-2.0 terms. [Tagged terms](https://github.com/nextflow-io/nextflow/blob/v25.10.9/COPYING) |
| CPython 3.11.16 and Java 17 | Python Software Foundation, Python contributors, and the applicable Java/OpenJDK distributor and contributors. Consult the terms for the exact runtime installed. [Python terms](https://docs.python.org/3/license.html) · [OpenJDK terms](https://openjdk.org/legal/gplv2+ce.html) |
| Python dependencies | Versions and hashes are in the [lock](envs/linux-x86_64-py311.lock). The [dependency inventory](docs/REDISTRIBUTION.md) records the package attributions and terms observed during validation. |
| GitHub Actions | The workflow references pinned revisions of GitHub's checkout, Python setup, and Java setup actions. These upstream revisions carry MIT terms. [Checkout](https://github.com/actions/checkout/blob/11d5960a326750d5838078e36cf38b85af677262/LICENSE) · [Python setup](https://github.com/actions/setup-python/blob/7f4fc3e22c37d6ff65e88745f38bd3157c663f7c/LICENSE) · [Java setup](https://github.com/actions/setup-java/blob/cf277c60eb25467037889841efdb72551f06f6c3/LICENSE) |
