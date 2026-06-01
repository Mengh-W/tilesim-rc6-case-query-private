# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from copy import copy
from dataclasses import field, dataclass


@dataclass
class PhiFuncEntity:
    id: str
    result_name: str
    referred_name: list[str]
    activated_name: str = None
    # key: scope_id, value: referred_name，表示 scope_id 激活 referred_name
    scope_referrers: dict[str, str] = field(default_factory=dict)

    def activate(self, scope_id: str):
        if scope_id not in self.scope_referrers.keys():
            raise ValueError(f'scope_id {scope_id} not in phi func scope_referrers')
        self.activated_name = self.scope_referrers[scope_id]


def bind_version(name: str, version: int):
    if version == 0:
        return name
    else:
        return f'{name}.{version}'


def resolve_versioned_name(name: str, version_info):
    """Resolve a name with version info.

    version_info can be:
    - ('use_activated_name', activated_name): use the phi activated name directly
    - int: traditional version binding
    """
    if isinstance(version_info, tuple):
        use_activated_name, activated_name = version_info
        if use_activated_name:
            # Phi function is activated, use the activated name directly
            return activated_name
        # Traditional version binding
        return bind_version(name, activated_name)
    return bind_version(name, version_info)


@dataclass
class EvalCtxEntity:
    env: dict[str, int | float | bool]
    version_manager: dict[str, int] = field(default_factory=dict)
    # k - scope_id, v - 对应的，需要激活的phi func
    phi_func_by_scope: dict[str, list[PhiFuncEntity]] = field(default_factory=dict)
    # k - phi merge后的变量名， v - 对应的phi func
    phi_func_by_name: dict[str, PhiFuncEntity] = field(default_factory=dict)

    def assign(self, name: str, value: int | float | bool):
        self.env[name] = value

    def assign_dict(self, kv_dict: dict[str, int | float | bool]):
        for k, v in kv_dict.items():
            self.env[k] = v

    def update_version(self, name: str, version: int):
        self.version_manager[name] = version

    def get_version(self, name: str):
        merged_name = self._try_get_phi_name(name)
        if merged_name not in self.version_manager:
            self.version_manager[merged_name] = 0
        return self.version_manager[merged_name]

    def get_version_by_phi(self, name: str):
        """Check if a variable has an activated PHI and return resolved name."""
        activated_name = self._try_get_phi_name(name)
        if activated_name != name:
            return True, activated_name
        return False, self.get_version(name)

    def create_tmp_ctx(self) -> 'EvalCtxEntity':
        """Create a temporary context for loop iteration.
        Shares version_manager and PHI dictionaries with parent context."""
        return EvalCtxEntity(
            env=copy(self.env),
            version_manager=self.version_manager,
            phi_func_by_scope=self.phi_func_by_scope,
            phi_func_by_name=self.phi_func_by_name,
        )

    def activate_phi(self, scope_id: str):
        phi_func_list = self.phi_func_by_scope.get(scope_id, [])
        for phi_func in phi_func_list:
            phi_func.activate(scope_id=scope_id)

    def _try_get_phi_name(self, name: str):
        """Try to resolve variable name through PHI function.
        Returns original name if no PHI exists or PHI is not activated,
        instead of crashing. PHI resolution is only needed inside IfEntity."""
        if name in self.phi_func_by_name:
            phi_func = self.phi_func_by_name[name]
            if phi_func.activated_name is not None:
                return phi_func.activated_name
        return name

    def _get_merge_phi_name(self, name: str):
        """Strict PHI resolution - raises if PHI exists but not activated.
        Used only where PHI must be resolved (inside IfEntity branches)."""
        if name in self.phi_func_by_name.keys():
            phi_func = self.phi_func_by_name[name]
            if phi_func.activated_name is None:
                raise ValueError(f'phi func {name} is not activated')
            return phi_func.activated_name
        return name
