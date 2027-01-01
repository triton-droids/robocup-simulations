from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'booster_platform_adapter'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='rcli',
    maintainer_email='rul039@ucsd.edu',
    description='ROS 2 adapter from platform_interfaces actions to Booster K1/T1 SDK calls.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'booster_adapter_node = booster_platform_adapter.adapter_node:main',
        ],
    },
)
