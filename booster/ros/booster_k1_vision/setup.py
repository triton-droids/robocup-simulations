from glob import glob

from setuptools import find_packages, setup

name = "booster_k1_vision"
setup(
    name=name,
    version="0.1.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + name]),
        ("share/" + name, ["package.xml", "README.md", "requirements.txt"]),
        ("share/" + name + "/assets", glob("assets/*.onnx") + glob("assets/*.json")
         + glob("assets/*.bin") + glob("assets/*.so")),
        ("share/" + name + "/config", glob("config/*.yaml")),
        ("share/" + name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    extras_require={"test": ["pytest", "pyyaml"]},
    zip_safe=False,
    license="MIT (code), AGPL-3.0 (ONNX models)",
    maintainer="Triton Droids",
    maintainer_email="maxf6.283@gmail.com",
    description="Booster K1 ball detection, ranging and tracking",
    entry_points={
        "console_scripts": [
            "ball_chase_vision = booster_k1_vision.vision_node:main",
        ]
    },
)
