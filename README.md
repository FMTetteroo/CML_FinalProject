## **Gaining confidence from confidence bounds:** Finding the treatment effect in a job training scheme under minimal assumptions

**Course: Causal Machine Learning, Hertie School | Final Project | By: Franka Tetteroo**

## Package requirements 
All requirements of the repository can be installed through an (editable) package. This ensures the
application can run locally and all package requirements are satisfied.

```text
    cd <application-root-directory>
    python -m pip install pip --upgrade
    pip install -e .
```

> [!CAUTION]
>  My installation requires me to install the package `llvm-openmp` using conda-forge. Not all
>  laptops require this but in case the error "You are running 32-bit Python on a 64-bit OS" appears
>  run this command in your terminal: `conda install conda-forge::llvm-openmp`

> [!NOTE]
>   A python installation of 3.11 or higher is required to run this application. 
>   Python version 3.12 is recommended.

> [!NOTE]
>   The pdf is rendered using Quarto. If interested in rendering the document yourself, please first
>   install the necessary quarto extensions. Check the [Quarto installation guide](https://quarto.org/docs/get-started/) 
>   for more information. Try running `source ./opt/anaconda3/bin/activate sths` and then
>   `quarto preview ./CML_FinalProject/confidence_bounds_tutorial.qmd --no-browser --no-watch-inputs` 
>   if the preview function does not function easily.

## **Outline:**
- Why do we need partial identification and confidence bounds?
- Case study: Job Training Program
- Manski bounds
- Entropy bounds
- Yadlowski bounds
- Comparing the constructed bounds


## Repository structure

```text
.
├── bound_explanation.png
├── pyproject.toml
├── README.md
├── src
│   ├── __init__.py
│   ├── figures.py
│   ├── manski_entropy_b.py
│   ├── utils.py
│   └── yadlowsky_b.py
├── confidence_bounds_tutorial.pdf
└── confidence_bounds_tutorial.qmd
```
