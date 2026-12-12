<h1 align="center">TPySC</h1>
<p align="center">
<img src="https://img.shields.io/badge/-Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
<a href="https://groupe-tremblay.github.io/TPySC/"><img src="https://img.shields.io/badge/docs-online-purple?style=for-the-badge" alt="Documentation"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green?style=for-the-badge" alt="License: MIT"></a>
</p>
<p align="center">
A Python library that allows the computation of Hubbard model related functions and quantities (such as the self-energy and Green's function) using the Two-Particle-Self-Consistent (TPSC) approach first described in
<a href="https://arxiv.org/abs/cond-mat/9702188">Vilk and Tremblay, 1997</a>. See additional references in the documentation.
</p>

## Table of contents

- [Installation](#installation)
- [Documentation and tutorials](#documentation-and-tutorials)
- [Tests](#tests)
- [Licence and citation](#license-and-citation)


## Installation

This package will be soon available on PyPI.
Meanwhile, you can install it by cloning this repository and using pip:

```bash
git clone https://github.com/Groupe-Tremblay/TPySC.git
cd TPySC
pip install .
```

## Documentation and tutorials

See the [online documentation](https://groupe-tremblay.github.io/TPySC/). It contains tutorials, examples and details on the modules and functions.

Documentation can also be build locally with the sources located in the ``docs`` folder.
To build the documentation locally:

```bash
pip install .[docs]
cd docs
make html
```

You can access the documentation in your browser by opening ``docs/build/html/index.html``.


## Tests

The ``tests`` folder provides automated tests that can be run to ensure TPySC is behaving correctly on your system.
To run the tests:

```bash
pip install .[tests]
cd tests
pytest
```

Every test should pass.
If not, please create an issue with the output of the above code and a description of your system.


## License and citation

This software is released under the MIT License. See [LICENSE](LICENSE) for details.

If you use this software in your research, please see the [citation page](https://groupe-tremblay.github.io/TPySC/about/citation.html) of the documentation for the references to cite.
