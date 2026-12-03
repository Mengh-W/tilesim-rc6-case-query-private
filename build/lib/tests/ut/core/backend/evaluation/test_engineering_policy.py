"""Packaged defaults, explicit overrides and engineering/theoretical isolation."""
from copy import deepcopy
from dataclasses import replace, asdict
import pytest
from core.common.backend_config import EvalConfig, L2CachePolicy, theoretical_eval_config
from core.common.engineering_policy import load_engineering_policy
from core.pipeline.basic_operator import OperatorExtraParam


def test_packaged_defaults_work_outside_repository(monkeypatch,tmp_path):
    monkeypatch.chdir(tmp_path)
    import yaml
    from importlib.resources import files
    raw=yaml.safe_load(files('core').joinpath('config/engineering.yaml').read_text())
    assert set(raw)=={'copy_overlap','strict_costmodel_status','l2_cache'}
    assert raw['l2_cache']['model']=='sdcm'
    config=EvalConfig()
    assert config.l2_cache.model=='sdcm'
    assert config.copy_overlap is True
    assert config.strict_costmodel_status is False
    assert asdict(config.l2_cache)=={**load_engineering_policy()['l2_cache'], 'model_source':'engineering_default'}


def test_partial_override_preserves_yaml_budget_and_explicit_false():
    config=EvalConfig(l2_cache={'shared_mode':'replay','shared_max_seconds':3},copy_overlap=False)
    assert config.l2_cache.model=='sdcm'
    assert config.l2_cache.shared_mode=='replay'
    assert config.l2_cache.shared_max_seconds==3
    assert config.l2_cache.shared_max_steps==200000000
    assert config.copy_overlap is False
    assert EvalConfig(l2_cache={'model':'off'}).l2_cache.model=='off'


def test_operator_extra_params_do_not_prematurely_fill_defaults():
    extra=OperatorExtraParam.from_dict({'l2_cache':{'shared_max_seconds':3},'copy_overlap':False})
    assert extra.l2_cache=={'shared_max_seconds':3}
    assert EvalConfig(l2_cache=extra.l2_cache,copy_overlap=extra.copy_overlap).l2_cache.model=='sdcm'
    assert OperatorExtraParam().l2_cache is None


def test_theoretical_defaults_ignore_sdcm_even_after_copy_or_replace():
    for config in (EvalConfig(),deepcopy(EvalConfig()),replace(EvalConfig(),copy_overlap=False),
                   EvalConfig(**asdict(EvalConfig()))):
        assert theoretical_eval_config(config).l2_cache.model=='off'
        assert config.l2_cache.model=='sdcm'
    with pytest.raises(ValueError,match='engineering'):
        theoretical_eval_config(EvalConfig(l2_cache={'model':'sdcm'}))
    with pytest.raises(ValueError,match='engineering'):
        theoretical_eval_config(EvalConfig(l2_cache={'shared_mode':'replay'}))
    assert theoretical_eval_config(EvalConfig(l2_cache=L2CachePolicy('off'))).l2_cache.model=='off'


@pytest.mark.parametrize('data',[
 {'evaluation':{}},
 {'copy_overlap':True,'strict_costmodel_status':False,'l2_cache':{},'typo':True},
])
def test_invalid_packaged_schema_is_rejected(monkeypatch,data):
    import core.common.engineering_policy as policy
    import yaml
    class Resource:
        def joinpath(self,*args):return self
        def read_text(self,**kwargs):return yaml.safe_dump(data)
    monkeypatch.setattr(policy,'files',lambda name:Resource())
    with pytest.raises(ValueError):EvalConfig()


def test_effective_defaults_and_policy_are_recorded():
    from tests.ut.core.backend.evaluation.test_l2_sdcm import backend,repeated_copy
    from core.backend.evaluation.engine import evaluate
    from core.backend.evaluation.request import EvaluationRequest
    from core.backend.planning import DefaultExecutionPlanner
    from core.frontend.dsl.ast_to_mir import dsl_to_mir
    b=backend()
    b=replace(b,eval_config=EvalConfig(fit_param=b.eval_config.fit_param))
    module=dsl_to_mir(repeated_copy)
    plan=DefaultExecutionPlanner(cv_group_num=b.cv_group_num,aiv_lanes_per_group=b.aiv_lanes_per_group).build_func(module.funcs[0])
    result=evaluate(module,EvaluationRequest(backend=b,execution=plan))
    assert result.tuning_result['engineering_policy']['l2_cache']['model']=='sdcm'
    assert result.tuning_result['engineering_policy']['copy_overlap'] is True


def test_explicit_sdcm_stays_explicit_after_dict_roundtrip():
    config = EvalConfig(l2_cache={'model': 'sdcm'})
    with pytest.raises(ValueError, match='engineering'):
        theoretical_eval_config(EvalConfig(**asdict(config)))
