Fourier Toolkit
===============

.. |gh-badge| image:: https://img.shields.io/badge/GitHub-Repo-black?logo=github
   :alt: GitHub repository
   :target: https://github.com/SepandKashani/fourier_toolkit

.. |docs-badge| image:: https://img.shields.io/badge/Docs-GitHub%20Pages-blue?logo=github
   :alt: Documentation
   :target: https://SepandKashani.github.io/fourier_toolkit/

|gh-badge| |docs-badge|


Fourier Toolkit (FTK) is a collection of utilities to compute Fourier sums.


Setup
-----

.. code-block:: bash

   # user install (choose one of the following)
   pip install "fourier_toolkit[cpu_numpy] @ git+https://github.com/SepandKashani/fourier_toolkit.git"
   pip install "fourier_toolkit[cpu_jax]   @ git+https://github.com/SepandKashani/fourier_toolkit.git"
   pip install "fourier_toolkit[gpu12_cupy]  @ git+https://github.com/SepandKashani/fourier_toolkit.git"
   pip install "fourier_toolkit[gpu12_jax]   @ git+https://github.com/SepandKashani/fourier_toolkit.git"

   # developer install
   git clone https://github.com/SepandKashani/fourier_toolkit.git
   cd fourier_toolkit/
   uv sync --extra dev_cpu  # or `dev_gpu12`
   uv run prek install

   # run test suite
   uv run pytest -v

   # build HTML docs
   uv run make -C doc/ html

   # creating a release
   uv run dev/create_release.py <version>
