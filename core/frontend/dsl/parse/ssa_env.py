# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.frontend.ir.core.ir_logistic import PhiFuncIR

from core.frontend.ir.core.ir_entity import EntityIR


# ============================================================
# Data structures
# ============================================================
@dataclass
class Scope:
    """
    A naming scope. Tracks which variables have been *written* in this scope,
    and what their latest versioned name is.

    - var_map: {original_name -> latest versioned name}  (inherited + local writes)
    """
    scope_id: str
    # origin name and latest version ir
    var_map: dict[str, EntityIR] = field(default_factory=dict)
    # origin name and latest version name
    version_map: dict[str, str] = field(default_factory=dict)
    sub_scopes: list[Scope] = field(default_factory=list)

    def lookup(self, name: str) -> EntityIR | None:
        return self.var_map.get(name)

    def bind(self, name: str, versioned: EntityIR):
        self.var_map[name] = versioned
        self.version_map[name] = versioned.name

    def update_var_map(self, version_map: dict[str, str], var_map: dict[str, EntityIR]):
        self.version_map.update(version_map)
        for k, v in version_map.items():
            self.var_map[k] = var_map[v]


# ============================================================
# Main SSA Environment
# ============================================================

def _generate_phi(var_name: str, versions: set[str], scope_referrers: dict[str, str]) -> PhiFuncIR:
    """Generate a PhiFuncIR - lazy import to avoid circular dependency"""
    from core.frontend.ir.core.ir_logistic import PhiFuncIR
    return PhiFuncIR(
        id=uuid.uuid4().__str__(),
        result_name=var_name,
        referred_name=list(versions),
        scope_referrers=scope_referrers,
    )


class SSAEnv:
    """
    Maintains SSA variable versioning during an on-the-fly AST -> IR lowering.

    Key ideas:
      1. A global counter per original variable name ensures unique versions.
      2. A "current scope" (Scope) tracks the latest version of each variable.
      3. On control-flow splits (if branches, loop body), we snapshot the scope
         and restore/merge at join points, emitting phi functions as needed.
    """

    def __init__(self):
        # Global version counter: {"x": 3} means next version of x is x.3
        self._version_counter: dict[str, int] = {}
        self._scope = [Scope(uuid.uuid4().__str__())]
        self.phi_func_list: list[PhiFuncIR] = []

    # ----------------------------------------------------------
    # Version helpers
    # ----------------------------------------------------------

    def _next_version(self, name: str) -> str:
        """Allocate and return the next versioned name for `name`."""
        ver = self._version_counter.get(name, 0)
        self._version_counter[name] = ver + 1
        if ver == 0:
            return name
        return f"{name}.{ver}"

    def _current_version(self, name: str) -> str | None:
        """Return the latest versioned name visible in the current scope."""
        current_scope = self._scope[-1]
        var = current_scope.lookup(name)
        return var.name if var else None

    # ----------------------------------------------------------
    # Public API: read / write / push stack / pop stack
    # ----------------------------------------------------------

    def read_var(self, name: str) -> EntityIR:
        """
        Read a variable. Returns its current versioned name.
        Raises if the variable has never been defined.
        """
        v = None
        for scope in reversed(self._scope):
            v = scope.lookup(name)
            if v is not None:
                break
        if v is None:
            raise NameError(
                f"Variable '{name}' used before definition in current scope"
            )
        return v

    def write_var(self, var: EntityIR):
        """
        Write (define) a variable. Allocates a fresh version, updates scope.
        Returns the new versioned name (e.g. "x.3").
        """
        name = var.origin_name
        versioned = self._next_version(name)
        var.name = versioned
        current_scope = self._scope[-1]
        current_scope.bind(name, var)

    def push_stack(self, scope_id: str | None = None):
        scope_id = scope_id if scope_id else uuid.uuid4().__str__()
        new_scope = Scope(scope_id)
        self._scope[-1].sub_scopes.append(new_scope)
        self._scope.append(new_scope)

    def pop_scope_no_phi(self) -> Scope | None:
        """
        Pop current scope, propagate versions to parent WITHOUT generating PHI.

        Used by for-loops and tasks: since TileSim evaluates by unrolling,
        loops don't need PHI functions. Version progression is handled by
        the backend's version_manager during expansion.
        """
        if len(self._scope) <= 1:
            return None

        popped = self._scope.pop()
        parent = self._scope[-1]
        # Build var_entity_map keyed by versioned names
        # (update_var_map expects var_map keyed by versioned name, not original name)
        var_entity_map = {}
        for k, v in popped.version_map.items():
            var_entity_map[v] = popped.var_map[k]
        parent.update_var_map(popped.version_map, var_entity_map)
        return popped

    def pop_stack(self) -> Scope | None:
        """
        Pop current stack, merge different version and insert a phi function

        Returns the scope that was popped
        """
        if len(self._scope) <= 1:
            return None

        last_scope = self._scope[-1]
        current_scope = self._scope[-2]
        merged_version_map = {}
        var_entity_map = {}
        # Track scope_id → version_name per variable, for phi scope_referrers.
        # Unlike a simple activation_map (version→scope_id), this correctly
        # handles multiple scopes mapping to the same version.
        var_scope_map: dict[str, dict[str, str]] = {}

        # Collect variables from the popped scope.
        # When sub-scopes exist, skip entries that overlap with sub-scope
        # variables — they were propagated via update_var_map during
        # sub-scope pops and are not independent versions.
        if last_scope.sub_scopes:
            sub_scope_var_names: set[str] = set()
            for scope in last_scope.sub_scopes:
                sub_scope_var_names.update(scope.version_map.keys())
        else:
            sub_scope_var_names = set()

        for k, v in last_scope.version_map.items():
            if k in sub_scope_var_names:
                continue
            var_scope_map.setdefault(k, {})[last_scope.scope_id] = v
            merged_version_map[k] = {v}
            var_entity_map.update({v: last_scope.var_map[k]})

        # If there are no sub-scopes, just propagate and return
        if not last_scope.sub_scopes:
            self._scope.pop()
            current_scope.update_var_map(last_scope.version_map, var_entity_map)
            return last_scope

        # Collect versions from sub-scopes
        all_versions = {k: set() for k in merged_version_map.keys()}
        for scope in last_scope.sub_scopes:
            for k, v in scope.version_map.items():
                var_scope_map.setdefault(k, {})[scope.scope_id] = v
                if k in all_versions:
                    all_versions[k].add(v)
                else:
                    all_versions[k] = {v}
                var_entity_map.update({v: scope.var_map[k]})

        # Add last_scope's own versions
        for k, v in last_scope.version_map.items():
            all_versions[k].add(v)

        # Handle partially-modified variables: if a variable was modified in
        # some sub-scopes but not all (e.g. only in the else-branch of an
        # if/else), the unmodified sub-scopes should still see the pre-scope
        # version.  Without this, no phi function is created and the variable
        # always resolves to the modified branch's version regardless of which
        # branch was actually taken at runtime.
        all_sub_scope_ids = {s.scope_id for s in last_scope.sub_scopes}
        for var_name in list(all_versions.keys()):
            scopes_with = {s.scope_id for s in last_scope.sub_scopes
                           if var_name in s.version_map}
            scopes_without = all_sub_scope_ids - scopes_with

            if scopes_without and scopes_with:
                # Look up the version visible before entering the sub-scopes
                pre_scope_var = None
                for s in reversed(self._scope[:-1]):  # skip last_scope itself
                    pre_scope_var = s.lookup(var_name)
                    if pre_scope_var is not None:
                        break
                if pre_scope_var is not None:
                    pre_name = pre_scope_var.name
                    all_versions[var_name].add(pre_name)
                    var_entity_map.setdefault(pre_name, pre_scope_var)
                    for sid in scopes_without:
                        var_scope_map.setdefault(var_name, {})[sid] = pre_name

        # Insert phi functions
        final_version_map = {}
        for var_name, versions in all_versions.items():
            if len(versions) == 1:
                # Single version, no phi needed
                final_version_map[var_name] = list(versions)[0]
                continue

            # Multiple versions - need phi function
            scope_referrers = var_scope_map.get(var_name, {})

            # Get the variable before the merge (from parent scope)
            try:
                var = self.read_var(var_name)
            except NameError:
                # Variable not defined in parent, create a placeholder
                from core.frontend.ir.core.ir_entity import VarIR
                from core.frontend.ir.core.ir_math import ConstExprIR
                var = VarIR(name=var_name, origin_name=var_name, value=ConstExprIR(0))

            # Write a new version for the phi result
            self.write_var(var)
            phi_func = _generate_phi(var.name, versions, scope_referrers)
            self.phi_func_list.append(phi_func)
            final_version_map[var_name] = var.name
            var_entity_map.update({var.name: var})

        self._scope.pop()
        current_scope.update_var_map(final_version_map, var_entity_map)

        return last_scope
