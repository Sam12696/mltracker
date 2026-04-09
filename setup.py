from setuptools import setup, find_packages

setup(
    name="mltracker",
    version="0.1.0",
    description="A lightweight Python SDK and REST API for tracking ML experiments",
    author="Sam",
    packages=find_packages(exclude=["tests*", "examples*"]),
    package_data={"mltracker": ["server/templates/*.html"]},
    python_requires=">=3.9",
    install_requires=[
        "fastapi>=0.100",
        "uvicorn>=0.22",
        "pydantic>=2.0",
    ],
    extras_require={
        "dev": ["pytest>=7.0", "pytest-cov", "httpx"],
    },
    entry_points={
        "console_scripts": [
            "mltracker-server=mltracker.cli:main",
        ],
    },
)
