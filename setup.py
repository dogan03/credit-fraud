from setuptools import setup, find_packages

setup(
    name="credit-fraud-detection",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "pandas==2.2.3",
        "numpy==2.1.3",
        "scikit-learn==1.5.2",
        "xgboost==2.1.3",
        "imbalanced-learn==0.12.4",
        "pandera==0.20.4",
        "pytest==8.3.3",
        "setuptools==75.6.0",
    ],
)
