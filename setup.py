from setuptools import setup, find_packages

setup(
    name="lookout",
    version="1.0.0",
    description="LookOut: Diverse Multi-Future Prediction and Planning for Self-Driving",
    author="LookOut Team",
    packages=find_packages(),
    install_requires=[
        "torch>=1.9.0",
        "torchvision>=0.10.0",
        "numpy>=1.21.0",
        "scipy>=1.7.0",
        "matplotlib>=3.4.0",
        "tqdm>=4.62.0",
        "pyyaml>=5.4.0",
        "tensorboard>=2.7.0",
        "scikit-learn>=0.24.0",
    ],
    python_requires=">=3.7",
)

