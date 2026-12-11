# Redistribution and dependency inventory

This research distribution contains CACHE-EHVI project source and synthetic fixtures. The [MIT license](../LICENSE) covers the original project material in this distribution. Installers fetch third-party dependencies separately under their own terms. No upstream binary, wheel, container image, or historical research data is bundled. See [third-party notices](../THIRD_PARTY_NOTICES.md).

| Material | Origin and treatment |
| --- | --- |
| Original optimization, bounds and checkpoint code, release adapter and fixtures | CACHE-EHVI research implementation and release support materials. The citation file lists the approved authors. Fictional fixture generation uses no human data or downloaded assets. |
| EvalSVcallers and modified Perl code | Upstream `stat-lab/EvalSVcallers` provides the matcher and converters. The reviewed upstream root listed no license. The study's modified truthtrace matcher, Perl adapters for DELLY, LUMPY, Manta and WHAM, and associated source and reference assets lack cleared redistribution provenance. All are excluded. Establish upstream revision, modification history and permission for each exact copy before redistribution. [Upstream listing](https://github.com/stat-lab/EvalSVcallers) |
| Truvari 3.0.0 | Spiral Genetics and upstream contributors. MIT in the tagged source. Preserve the notices and verify exact binary dependencies before distribution. Excluded. [Tagged license](https://github.com/ACEnglish/truvari/blob/v3.0.0/LICENSE) |
| SVanalyzer/SVbenchmark 0.36 | NIH/NHGRI contributors. The tag has a US Government Work public-domain notice requesting acknowledgement. The build metadata also declares Perl terms. Resolve exact build and dependency lineage before distribution. Excluded. [Tagged notice](https://github.com/nhansen/SVanalyzer/blob/v0.36/LICENSE) · [Build metadata](https://github.com/nhansen/SVanalyzer/blob/v0.36/Build.PL) |
| HGSVC and caller data, exact rows, annotation, masks, composer and GP states | External data providers and research contributors. Review truth, clinical and population resources, unpublished outputs and derivative rights separately. Excluded together with the defense deposit and private canary. |
| Nextflow 25.10.9 | Nextflow contributors. Apache-2.0 in the exact tag. Download an unmodified, hash-verified build. Retain notices and review its bundled components before binary distribution. [Tagged terms](https://github.com/nextflow-io/nextflow/blob/v25.10.9/COPYING) |
| CPython 3.11.16 and OpenJDK 17 | Python Software Foundation and Python contributors, and OpenJDK contributors and build packagers. CPython carries PSF and historical notices. OpenJDK carries GPLv2 with Classpath Exception for covered components. Installed separately. [Python licenses](https://docs.python.org/3/license.html) · [OpenJDK terms](https://openjdk.org/legal/gplv2+ce.html) |
| GitHub Actions | GitHub maintainers and contributors. MIT on the exact checkout, Python setup and Java setup revisions. These are workflow references. [Checkout](https://github.com/actions/checkout/blob/11d5960a326750d5838078e36cf38b85af677262/LICENSE) · [Python setup](https://github.com/actions/setup-python/blob/7f4fc3e22c37d6ff65e88745f38bd3157c663f7c/LICENSE) · [Java setup](https://github.com/actions/setup-java/blob/cf277c60eb25467037889841efdb72551f06f6c3/LICENSE) |

## Locked Python distributions

The [environment lock](../envs/linux-x86_64-py311.lock) pins the exact versions and artifact hashes from the [Python Package Index](https://pypi.org/) and the [PyTorch CPU wheel publisher](https://download.pytorch.org/whl/cpu/torch/). Future binary or image redistribution requires the applicable license texts and notices for the entire binary, including compiled and vendored components. The following records come from wheel metadata and license files.

| Distribution | Project or owner attribution | Recorded terms |
| --- | --- | --- |
| BoTorch | Meta Platforms and contributors | MIT |
| cloudpickle | cloudpickle developers | BSD-3-Clause |
| filelock | py-filelock contributors | MIT |
| fsspec | fsspec contributors | BSD-3-Clause |
| GPyTorch | Jake Gardner, Geoff Pleiss and contributors | MIT |
| Jinja2 | Pallets | BSD-3-Clause |
| joblib | Joblib contributors | BSD-3-Clause |
| linear-operator | Geoff Pleiss and contributors | MIT |
| MarkupSafe | Pallets | BSD-3-Clause |
| mpmath | Fredrik Johansson and contributors | BSD terms |
| multipledispatch | Matthew Rocklin and contributors | BSD terms |
| mypy-extensions | Mypy contributors | MIT |
| narwhals | Marco Gorelli and contributors | MIT |
| NetworkX | NetworkX developers | BSD-3-Clause |
| ninja | Ninja and wheel maintainers | Apache-2.0, see bundled notices |
| NumPy | NumPy developers | BSD-3-Clause with 0BSD, MIT, Zlib and CC0 components |
| pandas | AQR Capital Management and pandas developers | BSD-3-Clause |
| pyre-extensions | Facebook/Meta and Pyre contributors | MIT |
| python-dateutil | Gustavo Niemeyer, Paul Ganssle and contributors | Dual BSD and Apache-2.0 terms |
| scikit-learn | Scikit-learn developers | BSD-3-Clause, see compiled dependency notices |
| SciPy | Enthought and SciPy developers | BSD-3-Clause, see compiled dependency notices |
| setuptools | Python Packaging Authority and contributors | MIT, see bundled notices |
| six | Benjamin Peterson and contributors | MIT |
| SymPy | SymPy development team | BSD-3-Clause |
| threadpoolctl | threadpoolctl contributors | BSD-3-Clause |
| PyTorch CPU | PyTorch and CPU wheel contributors | Wheel expression includes Apache-2.0, Apache-2.0 with LLVM exception, BSD-2-Clause, BSD-3-Clause, BSL-1.0 and MIT. See bundled notices. |
| typing-extensions | Python typing and typing-extensions contributors | PSF-2.0 |
| typing-inspect | Ivan Levkivskyi and contributors | MIT |
