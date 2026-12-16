"""Sphinx configuration for arithcohom documentation."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src")))

project = "arithcohom"
author = "Anh Tuan Bui"
copyright = "2026, Anh Tuan Bui"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
]

napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_include_init_with_doc = True

autodoc_member_order = "bysource"
autodoc_mock_imports = ["sage", "numpy"]
autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
}

templates_path = ["_templates"]
exclude_patterns = []

html_theme = "furo"
html_title = "arithcohom documentation"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
