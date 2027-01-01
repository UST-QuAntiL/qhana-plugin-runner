# Copyright 2027 QHAna plugin runner contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
from importlib import import_module

import pytest

from tests.utils import MockResponse, run_plugin_task

# three groups with 2, 3 and 5 points
_POINTS = [
    *[(0, 0), (0, 1)],
    *[(20, 0), (20, 1), (21, 0)],
    *[(50, 0), (50, 1), (51, 0), (51, 1), (52, 0)],
]


def _run_optics(monkeypatch, min_cluster_size: float):
    # The hyphen in the folder name rules out a normal import. The plugin is
    # importable here because the celery_worker fixture has loaded all plugins.
    calculation_task = import_module("optics-clustering.tasks").calculation_task
    # pytest and the plugin runner import the plugin under different names,
    # open_url has to be patched in the one that registered the task
    plugin = calculation_task.run.__module__.removesuffix(".tasks")

    url = "http://example.com/points.json"
    points = [
        {"ID": str(i), "href": "", "dim0": x, "dim1": y}
        for i, (x, y) in enumerate(_POINTS)
    ]

    return run_plugin_task(
        monkeypatch,
        calculation_task,
        f"{plugin}.backend.load_utils",
        {url: MockResponse(url, "application/json", json_data=points)},
        {
            "entityPointsUrl": url,
            "methodEnum": "xi",
            "minSamples": 2,
            "maxEpsilon": -1,
            "epsilon": -1,
            "xi": 0.05,
            "minClusterSize": min_cluster_size,
            "algorithmEnum": "auto",
            "leafSize": 30,
            "metricEnum": "euclidean",
            "minkowskiP": 2,
        },
    )


@pytest.mark.usefixtures("celery_worker")
@pytest.mark.parametrize(
    "min_cluster_size, expected_labels",
    [
        # absolute number, the group with 2 points is noise
        (3, [-1, -1, 0, 0, 0, 1, 1, 1, 1, 1]),
        # fraction, at least 4 of the 10 points
        (0.4, [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]),
        # fraction, all points and not the absolute number 1
        (1.0, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        # negative, uses min_samples (2) instead
        (-1, [0, 0, 1, 1, 1, 2, 2, 2, 2, 2]),
    ],
)
def test_min_cluster_size(monkeypatch, min_cluster_size, expected_labels):
    output = _run_optics(monkeypatch, min_cluster_size)

    with open(output.file_storage_data) as file:
        labels = [entity["label"] for entity in json.load(file)]
    assert labels == expected_labels


@pytest.mark.usefixtures("celery_worker")
def test_min_cluster_size_rejects_fraction_above_one(monkeypatch):
    with pytest.raises(ValueError, match="Got 2.5 instead"):
        _run_optics(monkeypatch, 2.5)
