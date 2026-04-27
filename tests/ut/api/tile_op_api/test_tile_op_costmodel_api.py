from types import SimpleNamespace

from api.tile_op_api import tile_op_costmodel as api
from core.common.tile_op_enum import TileOpCode, TileOpType


class _FakeReq:
    @staticmethod
    def model_validate(_data):
        return SimpleNamespace(to_domain=lambda: "DOMAIN")


class _FakeResp:
    def __init__(self, latency, cycles=0):
        self.latency = latency
        self.cycles = cycles

    @classmethod
    def from_domain(cls, lat):
        return cls(latency=lat.latency, cycles=lat.cycles)

    def model_dump(self):
        return {"latency": self.latency, "cycles": self.cycles}


def test_unsupported_opcode_returns_zero_latency(monkeypatch):
    monkeypatch.setattr(api, "TIleOpPredictResponse", _FakeResp)

    out = api.tile_op_latency_predict_pypto(
        {
            "magic": 1,
            "opcode": "NOT_SUPPORT",
            "iOperand": [],
            "oOperand": [],
        }
    )

    assert out == {"latency": 0, "cycles": 0}


def test_supported_opcode_uses_pypto_dispatch(monkeypatch):
    monkeypatch.setattr(api, "TileOpPredictRequest", _FakeReq)
    monkeypatch.setattr(api, "TIleOpPredictResponse", _FakeResp)

    calls = []

    def _dispatch(tile_op_entity, op_type):
        calls.append((tile_op_entity, op_type))
        return SimpleNamespace(latency=12.5, cycles=88)

    monkeypatch.setattr(api, "tile_op_dispatch", _dispatch)

    out = api.tile_op_latency_predict_pypto(
        {
            "magic": 1,
            "opcode": "ADD",
            "iOperand": [],
            "oOperand": [],
        }
    )

    assert out == {"latency": 12.5, "cycles": 88}
    assert calls == [("DOMAIN", TileOpType.PyPTO)]


def test_fallback_to_plain_when_pypto_dispatch_fails(monkeypatch):
    monkeypatch.setattr(api, "TileOpPredictRequest", _FakeReq)
    monkeypatch.setattr(api, "TIleOpPredictResponse", _FakeResp)

    calls = []

    def _dispatch(tile_op_entity, op_type):
        calls.append((tile_op_entity, op_type))
        if op_type == TileOpType.PyPTO:
            raise RuntimeError("pypto backend unavailable")
        return SimpleNamespace(latency=3.0, cycles=9)

    monkeypatch.setattr(api, "tile_op_dispatch", _dispatch)

    out = api.tile_op_latency_predict_pypto(
        {
            "magic": 1,
            "opcode": "MUL",
            "iOperand": [],
            "oOperand": [],
        }
    )

    assert out == {"latency": 3.0, "cycles": 9}
    assert calls == [
        ("DOMAIN", TileOpType.PyPTO),
        ("DOMAIN", TileOpType.PLAIN),
    ]


def test_opcode_convert_mapping_is_uppercase_and_complete_for_common_ops():
    assert api._OP_CODE_CONVERT["ADD"] == TileOpCode.ADD
    assert api._OP_CODE_CONVERT["MUL"] == TileOpCode.MUL
    assert api._OP_CODE_CONVERT["COPY_IN"] == TileOpCode.COPY
    assert api._OP_CODE_CONVERT["UB_COPY_OUT"] == TileOpCode.COPY
