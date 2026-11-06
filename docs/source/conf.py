import os
import sys
sys.path.insert(0, os.path.abspath('../../'))

# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'TPySC'
copyright = '2026, Jérôme Leblanc, Chloé-Aminata Gauvin-Ndiaye, Nicolas Martin, Camille Lahaie, Yury M. Vilk, André-Marie Tremblay'
author = 'Jérôme Leblanc, Chloé-Aminata Gauvin-Ndiaye, Nicolas Martin, Camille Lahaie, Yury M. Vilk, André-Marie Tremblay'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = ['sphinx.ext.autodoc', 'sphinx.ext.todo']

autodoc_mock_imports = ["scipy", "numpy", "sparse_ir", "h5py"]

templates_path = ['_templates']
exclude_patterns = []



# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'sphinx_rtd_theme'
html_static_path = ['_static']
