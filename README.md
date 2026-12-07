# demo-session10
Demo of Partial Identification for Causal Machine Learning

**Course: Causal Machine Learning, Hertie School | Session 10: Partial Identification | By: Franka Tetteroo**

## Package requirements 
All requirements of the repository can be installed through an (editable) package. This ensures the
application can run locally and all package requirements are satisfied.

.. code-block::
    cd <application-root-directory>
    python -m pip install pip --upgrade
    pip install -e .


### **Outline:**
- Why do we need partial identification and bounds?
- Our case study today: Job Training Program
- Manski bounds
- Entropy bounds
- Yadlowski bounds
- Comparing the bound constructors

### **Learning goals:**
1. Understand the justification for partial identification and bounds on the ATE.
1. Compare the benefits and trade-offs between different bounding methods.
1. Develop an intuition on the impact of different gamma-sizes in Yadlowski bounds.
1. Assess whether bounds contain enough informational power for conclusion on direction/size of ATE.

### **Main Findings:**
1. Partial identification is necessary when we expect unobserved confounding in our data. 
It helps us make credible claims under minimal assumptions.
1. The Manski bounds are the safest and most honest but do not deliver very strong claims, hindering their inferential power.
1. The bigger $\Gamma$, the wider our bounds and the less strong our claim in terms of size and direction of the ATE becomes.
1. The bounds rarely give a clear answer on the direction/size of the true ATE. However, if you can claim a smaller gamma, you might be able to make some stronger inferences.

For any questions, please reach out to the author.