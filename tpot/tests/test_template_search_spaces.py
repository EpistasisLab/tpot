"""Tests for the defaults applied by get_template_search_spaces."""

from unittest import mock

import pytest

from tpot.config import template_search_spaces as tss


@pytest.mark.parametrize("search_space,builder", [
    ("linear-light", "get_light_search_space"),
    ("graph-light", "get_graph_search_space_light"),
])
@pytest.mark.parametrize("classification", [True, False])
def test_light_search_spaces_default_to_no_inner_predictors(search_space, builder, classification):
    # Documented defaults for the light search spaces: no inner predictors
    # and cross_val_predict_cv=0.
    with mock.patch.object(tss, builder) as mocked:
        tss.get_template_search_spaces(search_space, classification=classification)
    args, kwargs = mocked.call_args
    assert args[0] is classification
    assert args[1] is False
    assert kwargs["cross_val_predict_cv"] == 0


@pytest.mark.parametrize("search_space,builder", [
    ("linear-light", "get_light_search_space"),
    ("graph-light", "get_graph_search_space_light"),
])
def test_light_search_spaces_respect_explicit_arguments(search_space, builder):
    with mock.patch.object(tss, builder) as mocked:
        tss.get_template_search_spaces(search_space, inner_predictors=True, cross_val_predict_cv=3)
    args, kwargs = mocked.call_args
    assert args[1] is True
    assert kwargs["cross_val_predict_cv"] == 3


@pytest.mark.parametrize("search_space,builder", [
    ("linear", "get_linear_search_space"),
    ("graph", "get_graph_search_space"),
])
def test_full_search_spaces_keep_inner_predictors_by_default(search_space, builder):
    with mock.patch.object(tss, builder) as mocked:
        tss.get_template_search_spaces(search_space)
    args, kwargs = mocked.call_args
    assert args[1] is True
    assert kwargs["cross_val_predict_cv"] != 0
