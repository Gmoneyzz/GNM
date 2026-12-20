# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Packaging tests for GNM-378: TensorFlow extra and pruned base deps."""

import email.parser
import importlib
import os
import pathlib
import re
import tempfile
import tomllib
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
from packaging.requirements import Requirement
from setuptools import build_meta

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
_PYPROJECT_PATH = _REPO_ROOT / 'pyproject.toml'
_SHAPE_README_PATH = _REPO_ROOT / 'gnm' / 'shape' / 'README.md'

# Dependencies removed from the base install by GNM-378.
_REMOVED_BASE_DEPENDENCIES = frozenset([
    'importlib-resources',
    'notebook',
    'opt-einsum',
    'rtree',
    'tensorflow',
    'trimesh',
])

# Core runtime dependencies that must remain in the base install.
_EXPECTED_CORE_DEPENDENCIES = frozenset([
    'absl-py',
    'etils',
    'imageio',
    'immutabledict',
    'ipywidgets',
    'jaxtyping',
    'numpy',
    'opencv-python',
    'scipy',
    'tqdm',
    'typeguard',
    'typing-extensions',
])

_CORE_IMPORTS = ('gnm', 'gnm.shape', 'gnm.prediction', 'gnm.shape.gnm_numpy')

_SHAPE_ALL_REQUIREMENT = 'google-gnm[jax,pytorch,tensorflow,mitsuba]'

_EXTRA_MARKER_RE = re.compile(r"""extra == ['"]([^'"]+)['"]""")


def _normalize_name(name: str) -> str:
  """Returns the PEP 503 normalized distribution name."""
  return re.sub(r'[-_.]+', '-', name).lower()


def _requirement_name(requirement: str) -> str:
  """Returns the PEP 503 normalized name of a requirement string."""
  return _normalize_name(Requirement(requirement).name)


def _load_pyproject() -> dict[str, Any]:
  with _PYPROJECT_PATH.open('rb') as f:
    return tomllib.load(f)


def _build_wheel_metadata() -> email.message.Message:
  """Builds the wheel metadata in a temporary directory and parses it."""
  cwd = os.getcwd()
  with tempfile.TemporaryDirectory() as tmp_dir:
    try:
      # Build from the repository root so the metadata reflects this checkout.
      os.chdir(_REPO_ROOT)
      dist_info = build_meta.prepare_metadata_for_build_wheel(tmp_dir)
    finally:
      os.chdir(cwd)
    metadata_text = (pathlib.Path(tmp_dir) / dist_info / 'METADATA').read_text(
        encoding='utf-8'
    )
  return email.parser.Parser().parsestr(metadata_text)


class PyprojectTest(parameterized.TestCase):
  """Tests for the dependency declarations in pyproject.toml."""

  def setUp(self):
    super().setUp()
    self.pyproject = _load_pyproject()
    self.base_dependencies = self.pyproject['project']['dependencies']
    self.extras = self.pyproject['project']['optional-dependencies']

  def test_pyproject_parses_with_tomllib(self):
    self.assertIn('project', self.pyproject)
    self.assertIsInstance(self.base_dependencies, list)

  @parameterized.parameters(*sorted(_REMOVED_BASE_DEPENDENCIES))
  def test_base_dependencies_exclude_removed_dependency(self, removed: str):
    names = {_requirement_name(dep) for dep in self.base_dependencies}
    self.assertNotIn(removed, names)

  def test_base_dependencies_are_alphabetically_sorted(self):
    names = [_requirement_name(dep) for dep in self.base_dependencies]
    self.assertEqual(names, sorted(names))

  def test_base_dependencies_have_no_duplicates(self):
    names = [_requirement_name(dep) for dep in self.base_dependencies]
    self.assertLen(names, len(set(names)))

  def test_base_dependencies_retain_core_dependencies(self):
    names = {_requirement_name(dep) for dep in self.base_dependencies}
    self.assertContainsSubset(_EXPECTED_CORE_DEPENDENCIES, names)

  def test_tensorflow_extra_is_defined(self):
    self.assertIn('tensorflow', self.extras)
    self.assertEqual(self.extras['tensorflow'], ['tensorflow'])

  def test_shape_all_includes_tensorflow(self):
    self.assertEqual(self.extras['shape-all'], [_SHAPE_ALL_REQUIREMENT])

  @parameterized.parameters('tensorflow', 'trimesh')
  def test_dev_extra_includes_test_dependency(self, dependency: str):
    names = {_requirement_name(dep) for dep in self.extras['dev']}
    self.assertIn(dependency, names)

  def test_dev_extra_is_alphabetically_sorted(self):
    names = [_requirement_name(dep) for dep in self.extras['dev']]
    self.assertEqual(names, sorted(names))

  def test_predict_extra_includes_tensorflow(self):
    names = {_requirement_name(dep) for dep in self.extras['predict']}
    self.assertIn('tensorflow', names)


class WheelMetadataTest(parameterized.TestCase):
  """Tests for the metadata produced by the build backend."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.metadata = _build_wheel_metadata()
    cls.requires_dist = [
        Requirement(req) for req in cls.metadata.get_all('Requires-Dist', [])
    ]

  def _unconditional_requires(self) -> set[str]:
    return {
        _normalize_name(req.name)
        for req in self.requires_dist
        if req.marker is None or 'extra' not in str(req.marker)
    }

  def _tensorflow_extras(self) -> set[str]:
    """Returns the extras under which tensorflow is conditionally required."""
    return {
        _normalize_name(extra)
        for req in self.requires_dist
        if _normalize_name(req.name) == 'tensorflow' and req.marker is not None
        for extra in _EXTRA_MARKER_RE.findall(str(req.marker))
    }

  def test_metadata_provides_tensorflow_extra(self):
    extras = {
        _normalize_name(extra)
        for extra in self.metadata.get_all('Provides-Extra', [])
    }
    self.assertIn('tensorflow', extras)

  def test_tensorflow_is_extra_conditional(self):
    tensorflow_reqs = [
        req
        for req in self.requires_dist
        if _normalize_name(req.name) == 'tensorflow'
    ]
    self.assertNotEmpty(tensorflow_reqs)
    for req in tensorflow_reqs:
      self.assertIsNotNone(req.marker, msg=f'{req} is unconditional')
      self.assertIn('extra', str(req.marker), msg=f'{req} is unconditional')

  @parameterized.parameters('tensorflow', 'dev', 'predict')
  def test_tensorflow_is_required_under_extra(self, extra: str):
    self.assertIn(extra, self._tensorflow_extras())

  @parameterized.parameters(*sorted(_REMOVED_BASE_DEPENDENCIES))
  def test_removed_dependency_is_not_unconditional(self, removed: str):
    self.assertNotIn(removed, self._unconditional_requires())

  def test_unconditional_requires_retain_core_dependencies(self):
    self.assertContainsSubset(
        _EXPECTED_CORE_DEPENDENCIES, self._unconditional_requires()
    )


class ShapeReadmeTest(absltest.TestCase):
  """Tests for the install instructions in gnm/shape/README.md."""

  def setUp(self):
    super().setUp()
    self.readme = _SHAPE_README_PATH.read_text(encoding='utf-8')

  def test_core_install_is_documented_as_numpy_only(self):
    self.assertIn('Core (NumPy only):', self.readme)
    self.assertNotIn('Core (NumPy + TensorFlow only):', self.readme)

  def test_tensorflow_extra_install_is_documented(self):
    self.assertIn('pip install -e ".[tensorflow]"', self.readme)

  def test_tensorflow_bullet_mentions_openxr_conversion(self):
    bullets = [
        line
        for line in self.readme.splitlines()
        if 'TensorFlow support' in line
    ]
    self.assertLen(bullets, 1)
    self.assertRegex(bullets[0], r'(?i)openxr')
    self.assertIn('gnm.shape.conversion.openxr', bullets[0])

  def test_loading_section_documents_trimesh_dev_extra(self):
    heading = '### Loading the GNM Model'
    self.assertIn(heading, self.readme)
    section = self.readme.split(heading, 1)[1]
    # Only the prose before the first code example belongs to this section.
    intro = section.split('```', 1)[0]
    self.assertIn('trimesh', intro)
    self.assertRegex(intro, r'\bdev\b')


class CoreImportTest(parameterized.TestCase):
  """Tests that the core package modules import successfully."""

  @parameterized.parameters(*_CORE_IMPORTS)
  def test_core_module_imports(self, module_name: str):
    module = importlib.import_module(module_name)
    self.assertIsNotNone(module)


if __name__ == '__main__':
  absltest.main()
