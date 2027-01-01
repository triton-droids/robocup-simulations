from glob import glob

from setuptools import find_packages, setup

package_name = 'booster_sdk_client'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    package_data={package_name: ['caps/*.yaml']},
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # Also under share/, so launch files can read the manifests without importing Python.
        ('share/' + package_name + '/caps', glob(package_name + '/caps/*.yaml')),
    ],
    install_requires=['setuptools', 'PyYAML'],
    zip_safe=False,
    maintainer='rcli',
    maintainer_email='rul039@ucsd.edu',
    description='Booster K1/T1 SDK client without ROS imports, and a MuJoCo K1 behind the same calls.',
    license='MIT',
    tests_require=['pytest'],
)
