## **Gaining confidence from confidence bounds:** Finding the treatment effect in a job training scheme under minimal assumptions

**Course: Causal Machine Learning, Hertie School | Final Project | By: Franka Tetteroo**

## Package requirements 
All requirements of the repository can be installed through an (editable) package. This ensures the
application can run locally and all package requirements are satisfied.

.. code-block::
    cd <application-root-directory>
    python -m pip install pip --upgrade
    pip install -e .

.. note::
    A python installation of 3.11 or higher is required to run this application. 
    3.12 is recommended.

## **Outline:**
- Why do we need partial identification and confidence bounds?
- Case study: Job Training Program
- Manski bounds
- Entropy bounds
- Yadlowski bounds
- Comparing the constructed bounds


## Repository structure
.
├── Figure_2_Yadlowski.png
├── final_project.ipynb
├── pyproject.toml
├── README.md
└── src
    ├── __pycache__
    │   ├── figures.cpython-312.pyc
    │   ├── manski_entropy_b.cpython-312.pyc
    │   ├── utils.cpython-312.pyc
    │   └── yadlowsky_b.cpython-312.pyc
    ├── _init_.py
    ├── figures.py
    ├── manski_entropy_b.py
    ├── utils.py
    └── yadlowsky_b.py
