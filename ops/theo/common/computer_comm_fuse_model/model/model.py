import ast
import json
import math

from pathlib import Path

import numpy as np


PIPES = ("mte2", "mte3", "scalar", "vec")

LEVELS = ("mean", "persistent", "critical")

COMM_BASE = (
    "inter_payload_bytes",
    "intra_payload_bytes",
    "node_injection_bytes",
    "inter_peers",
    "intra_peers",
    "inter_route_count",
    "intra_route_count",
    "remote_nodes",
)

META_NUM = (
    "P", "B", "H", "K", "E", "Ps",
    "shared_experts", "N", "G", "dx",
    "do", "q", "scale_bytes", "nodes",
)

META_CAT = (
    "domain", "path", "quant", "dtype"
)


class ComputerCommFuseModel:

    def __init__(self, model):

        self.model = model

        self.pipes = tuple(model["pipelines"])
        self.levels = tuple(model["target_levels"])
        self.scales = tuple(model["node_scales"])

        self.stage1_models = model["stage1"]["models"]
        self.stage2_models = model["stage2"]["models"]

        self._validate()

    @classmethod
    def load(cls, path):

        with Path(path).open(
            "r", encoding="utf-8"
        ) as f:

            model = json.load(f)

        return cls(model)

    @staticmethod
    def _num(value, default=None):

        try:
            x = float(value)

            return x if math.isfinite(x) else default

        except (ValueError, TypeError):

            return default

    @classmethod
    def _required(cls, metadata, name):

        value = cls._num(metadata.get(name))

        if value is None or value < 0:

            raise ValueError(
                f"Invalid required metadata: {name}"
            )

        return value

    @staticmethod
    def _truth(value):

        return str(value).lower() in (
            "1", "1.0", "true", "yes"
        )

    @staticmethod
    def _operator(metadata):

        value = str(
            metadata.get(
                "operator",
                metadata.get("op", "")
            )
        ).lower()

        if "dispatch" in value:
            return "dispatch"

        if "combine" in value:
            return "combine"

        raise ValueError(
            f"Unknown operator: {value}"
        )

    def _validate(self):

        if self.pipes != PIPES:
            raise ValueError("Pipeline schema mismatch")

        if self.levels != LEVELS:
            raise ValueError("Target schema mismatch")

        allowed = {
            "M2_PIPE_COMM",
            "M3_INTERACTION",
            "M4_PARTIAL_POOL",
        }

        for pipe in PIPES:

            if pipe not in self.stage1_models:
                raise ValueError(
                    f"Missing Stage1 model: {pipe}"
                )

        for level in LEVELS:

            selected = set()

            for scale in self.scales:

                key = f"{scale}::{level}"

                if key not in self.stage2_models:
                    raise ValueError(
                        f"Missing Stage2 model: {key}"
                    )

                spec = self.stage2_models[key]

                if spec["selected_model"] not in allowed:
                    raise ValueError(
                        "Forbidden model architecture"
                    )

                selected.add(spec["selected_model"])

            if len(selected) != 1:
                raise ValueError(
                    f"Architecture differs across scales: {level}"
                )


    # -------------------------------------------------
    # Stage 1: source-derived physical feature creation
    # -------------------------------------------------

    def _manual_hybrid_features(self, r):

        B = self._required(r, "B")
        H = self._required(r, "H")
        K = self._required(r, "K")
        P = self._required(r, "P")
        N = self._required(r, "N")

        if P <= 0 or N <= 0:
            raise ValueError("P and N must be positive")

        G = self._num(r.get("G"), B * P)

        E = self._num(r.get("E"))

        Ps = self._num(r.get("Ps"), 0.)

        shared = self._num(
            r.get("shared_experts"), 0.
        )

        dx = self._required(r, "dx")
        do = self._required(r, "do")

        q = self._num(r.get("q"), 0.)

        scale_bytes = self._num(
            r.get("scale_bytes"), 0.
        )

        op = self._operator(r)

        try:

            quant = ast.literal_eval(
                str(r["quant"])
            )

            if isinstance(quant, (tuple, list)):

                idx = 0 if op == "dispatch" else 1

                q = float(
                    str(quant[idx]).lower() not in (
                        "bf16",
                        "fp16",
                        "float16",
                        "bfloat16",
                        "none",
                    )
                )

        except (
            ValueError,
            SyntaxError,
            IndexError,
            KeyError,
            TypeError,
        ):
            pass

        gs = self._truth(r.get("gs"))

        phi = (
            2 * (P / 4) - 3
            if gs and P > 8
            else 1.
        )

        R = G * K / P
        S = B * K

        w = (
            P * E / max(P - Ps, 1) / N
            if E is not None and E > 0
            else 0.
        )

        e = B * K / N

        if op == "dispatch":

            Nc = (
                max(
                    1.,
                    min(
                        8.,
                        math.floor((Ps + E) / 16),
                        N / 2
                    )
                )
                if E is not None and E > 0
                else min(8., N / 2)
            )

            Nall = min(N - Nc, 40.)

            used = (
                max(
                    1.,
                    Nall * shared / max(K + shared, 1)
                )
                if Ps > 0
                else 0.
            )

            Ns = max(1., Nall - used)

            s = S / Ns
            rr = R / N

            f = {

                "mte2": {
                    "read_payload":
                        (B*H*dx + R*H*do)/N,
                    "index_state": e+w,
                    "quant": B*H*q/N,
                },

                "mte3": {
                    "write_payload":
                        H*do*(s+rr),
                    "copy": s+w,
                    "phase": phi,
                    "peer": P,
                    "scale": S*scale_bytes,
                },

                "scalar": {
                    "index": s,
                    "phase": phi,
                    "state": w,
                    "scan": e,
                },

                "vec": {
                    "route_reduce": S*s,
                    "phase_scan": phi*S,
                    "quant": B*H*q/N,
                    "state": w,
                    "gather": e,
                },
            }

            read_window = R*H*do/N
            send_payload = H*do*s

        else:

            Nr = max(
                1.,
                min(G/P, 32., N/2)
            )

            Ns = max(1., N-Nr)

            s = R/Ns
            t = B/Nr
            u = B*K/Nr

            f = {

                "mte2": {
                    "read_payload": H*(dx*s+do*u),
                    "copy": s+u,
                    "state": w,
                    "peer": P,
                    "quant": B*K*q/Nr,
                },

                "mte3": {
                    "write_payload": H*do*(s+t),
                    "copy": s,
                    "phase": phi,
                    "peer": P,
                    "state": w,
                },

                "scalar": {
                    "index": s,
                    "phase_rescan": (phi-1)*s,
                    "receive": u,
                    "state": w,
                    "peer": P,
                },

                "vec": {
                    "reduce": H*(s+u),
                    "row": s+u,
                    "quant": B*K*q/Nr,
                    "state": w,
                },
            }

            read_window = H*do*u
            send_payload = H*do*s

        # Same topology split as original Computer-Comm-Fuse-Model.
        nlocal = 1.
        nintra = min(P, 8.) - 1.
        ninter = max(P - 8., 0.)

        fractions = {
            "local": nlocal/P,
            "intra": nintra/P,
            "inter": ninter/P,
        }

        hybrid = {
            p: dict(v)
            for p, v in f.items()
        }

        for name, frac in fractions.items():

            hybrid["mte2"][
                "window_" + name
            ] = read_window * frac

            hybrid["mte3"][
                "send_" + name
            ] = send_payload * frac

            hybrid["scalar"][
                "route_" + name
            ] = s * frac

        hybrid["mte3"]["intra_peer"] = nintra
        hybrid["mte3"]["inter_peer"] = ninter

        hybrid["scalar"]["remote_peer"] = ninter

        return hybrid

    # -------------------------------------------------
    # Physical ledger and communication features
    # -------------------------------------------------

    def _collect_ledger(self, ledger_rows):

        ledger = {
            p: {} for p in PIPES
        }

        comm = {}
        comm_seen = set()

        comm_enabled = False

        for r in ledger_rows:

            pipe = str(
                r["pipe"]
            ).strip().lower()

            name = str(
                r["feature"]
            ).strip().lower()

            value = self._num(r.get("value"))

            if value is None or value < 0:
                raise ValueError(
                    f"Invalid ledger value: {r}"
                )

            enabled = self._truth(
                r.get("communication_enabled")
            )

            if enabled:
                comm_enabled = True

            if pipe in PIPES:
                ledger[pipe][name] = value

            if (
                pipe == "communication"
                and enabled
                and name in COMM_BASE
            ):

                if name in comm_seen:

                    if not np.isclose(
                        comm[name],
                        value,
                        rtol=1e-7,
                        atol=1e-8
                    ):
                        raise ValueError(
                            f"Conflicting communication feature: {name}"
                        )

                else:

                    comm[name] = value
                    comm_seen.add(name)

            # Recover intra_peers from MTE3.
            if (
                pipe == "mte3"
                and name == "intra_peers"
            ):

                if name in comm_seen:

                    if not np.isclose(
                        comm[name],
                        value,
                        rtol=1e-7,
                        atol=1e-8
                    ):
                        raise ValueError(
                            "MTE3/communication intra_peers conflict"
                        )

                else:

                    comm[name] = value
                    comm_seen.add(name)

        for p in PIPES:

            if not ledger[p]:
                raise ValueError(
                    f"Missing physical ledger: {p}"
                )

        missing = set(COMM_BASE) - comm_seen

        if comm_enabled and missing:
            raise ValueError(
                f"Missing enabled communication features: {missing}"
            )

        for name in missing:
            comm[name] = 0.

        for name in COMM_BASE:

            if name not in comm:
                raise ValueError(
                    f"Missing communication feature: {name}"
                )

        comm["total_payload_bytes"] = (
            comm["inter_payload_bytes"]
            + comm["intra_payload_bytes"]
        )

        comm["remote_fraction"] = (
            comm["inter_payload_bytes"]
            / max(comm["total_payload_bytes"], 1e-9)
        )

        comm["total_routes"] = (
            comm["inter_route_count"]
            + comm["intra_route_count"]
        )

        comm["total_peers"] = (
            comm["inter_peers"]
            + comm["intra_peers"]
        )

        return ledger, comm

    # -------------------------------------------------
    # Stage 1 inference
    # -------------------------------------------------

    def _stage1_design(
        self,
        feature_map,
        metadata,
        feature_names
    ):

        path = str(metadata.get("path", ""))
        domain = str(metadata.get("domain", ""))

        result = []

        for name in feature_names:

            if "::" not in name:
                raise ValueError(
                    f"Unknown Stage1 feature: {name}"
                )

            group, suffix = name.split("::", 1)

            base = (
                1.
                if suffix == "__INTERCEPT__"
                else float(feature_map.get(suffix, 0.))
            )

            if group == "shared":
                value = base

            elif group.startswith("path="):

                value = (
                    base
                    if path == group[len("path="):]
                    else 0.
                )

            elif group.startswith("domain="):

                value = (
                    base
                    if domain == group[len("domain="):]
                    else 0.
                )

            else:
                raise ValueError(
                    f"Unknown Stage1 group: {group}"
                )

            result.append(value)

        return np.asarray(result, dtype=float)

    def _predict_stage1_pipe(
        self,
        pipe,
        features,
        metadata
    ):

        spec = self.stage1_models[pipe]

        x = self._stage1_design(
            features,
            metadata,
            spec["feature_names"]
        )

        rms = np.asarray(
            spec["rms"],
            dtype=float
        )

        coef = np.asarray(
            spec["coefficients_normalized"],
            dtype=float
        )

        if x.shape[0] != rms.shape[0]:
            raise ValueError(
                f"Stage1 dimension mismatch: {pipe}"
            )

        if coef.shape != (len(x), 3):
            raise ValueError(
                f"Stage1 coefficient shape mismatch: {pipe}"
            )

        prediction = np.maximum(
            (x/rms) @ coef,
            0.
        )

        return prediction

    # -------------------------------------------------
    # Stage 2 feature construction
    # -------------------------------------------------

    def _stage2_features(
        self,
        metadata,
        comm,
        stage1_matrix,
        feature_names
    ):

        meta_features = {

            k: max(
                self._num(metadata.get(k), 0.),
                0.
            )

            for k in META_NUM
        }

        meta_features["E_missing"] = float(
            self._num(metadata.get("E"), 0.) <= 0.
        )

        meta_features["groupsend"] = float(
            self._truth(metadata.get("gs"))
        )

        # Reconstruct training-time categorical one-hot columns.
        # Every category in the frozen model schema must be present.
        # Active category = 1; all other categories = 0.

        for name in feature_names:

            for category in META_CAT:

                prefix = category + "="

                if name.startswith(prefix):

                    meta_features[name] = float(
                        str(metadata.get(category, ""))
                        == name[len(prefix):]
                    )

                    break

        for k in META_CAT:

            meta_features[
                k + "=" + str(metadata.get(k, ""))
            ] = 1.

        mean = stage1_matrix[0]
        critical = stage1_matrix[2]

        mean_sum = float(mean.sum())
        crit_sum = float(critical.sum())
        crit_max = float(critical.max())

        ps_features = {}

        for j, p in enumerate(PIPES):

            ps_features[f"mean_{p}"] = float(mean[j])

            ps_features[f"critical_{p}"] = float(
                critical[j]
            )

        ps_features.update({

            "mean_sum": mean_sum,

            "critical_sum": crit_sum,

            "critical_max": crit_max,

            "critical_mean": float(
                critical.mean()
            ),

            "critical_cv": float(
                critical.std()
                / max(float(critical.mean()), 1e-9)
            ),

            "critical_max_over_mean_sum":
                crit_max / max(mean_sum, 1e-9),

            "critical_sum_over_mean_sum":
                crit_sum / max(mean_sum, 1e-9),
        })

        a_names = (
            "mean_sum",
            "critical_sum",
            "critical_max",
            "mean_mte2",
            "critical_mte2",
        )

        b_names = (
            "inter_payload_bytes",
            "intra_payload_bytes",
            "node_injection_bytes",
            "inter_peers",
            "remote_fraction",
        )

        a_values = [
            mean_sum,
            crit_sum,
            crit_max,
            float(mean[0]),
            float(critical[0]),
        ]

        b_values = [
            comm[k] for k in b_names
        ]

        interaction = {}

        for an, av in zip(a_names, a_values):

            for bn, bv in zip(b_names, b_values):

                interaction[
                    f"interaction::{an}*{bn}"
                ] = (
                    np.log1p(max(av, 0.))
                    * np.log1p(max(bv, 0.))
                )

        dev = {

            "mean_sum": np.log1p(mean_sum),

            "critical_sum": np.log1p(crit_sum),

            "critical_max": np.log1p(crit_max),

            "inter_payload_bytes": np.log1p(
                comm["inter_payload_bytes"]
            ),

            "remote_fraction": np.log1p(
                comm["remote_fraction"]
            ),
        }

        domain = str(metadata.get("domain", ""))

        result = []

        for name in feature_names:

            # M4 partial-pooling terms are already log1p
            # transformed before being appended.
            if "::partial::" in name:

                group, suffix = name.split(
                    "::partial::", 1
                )

                if not group.startswith("domain="):
                    raise ValueError(
                        f"Invalid partial feature: {name}"
                    )

                feature_domain = group[len("domain="):]

                value = (
                    dev[suffix]
                    if domain == feature_domain
                    else 0.
                )

            # Interaction terms receive the outer log1p.
            elif name.startswith("interaction::"):

                if name not in interaction:
                    raise ValueError(
                        f"Unknown interaction: {name}"
                    )

                value = np.log1p(
                    max(interaction[name], 0.)
                )

            else:

                if name in meta_features:
                    raw = meta_features[name]

                elif name in ps_features:
                    raw = ps_features[name]

                elif name in comm:
                    raw = comm[name]

                else:
                    raise ValueError(
                        f"Unknown Stage2 feature: {name}"
                    )

                value = np.log1p(
                    max(float(raw), 0.)
                )

            result.append(float(value))

        result = np.asarray(result, dtype=float)

        if not np.all(np.isfinite(result)):
            raise ValueError(
                "Non-finite Stage2 features"
            )

        return result

    # -------------------------------------------------
    # Public inference API
    # -------------------------------------------------

    def predict_case(
        self,
        metadata,
        physical_feature_rows,
        *,
        stage1_adjustment: dict[str, float] | None = None,
    ):

        scale = str(
            metadata.get("node_scale", "")
        ).lower()

        if scale not in self.scales:
            raise ValueError(
                f"Unsupported node scale: {scale}"
            )

        # Preserve original Computer-Comm-Fuse-Model missing-E semantics:
        # E_missing=1, state terms=0, Nc=8 fallback.

        ledger, comm = self._collect_ledger(
            physical_feature_rows
        )

        hybrid = self._manual_hybrid_features(
            metadata
        )

        for p in PIPES:

            for name, value in ledger[p].items():

                hybrid[p]["rc4_" + name] = value

        stage1_uncalibrated = {
            level: {}
            for level in self.levels
        }

        for pipe in PIPES:

            pred = self._predict_stage1_pipe(
                pipe,
                hybrid[pipe],
                metadata
            )

            for j, level in enumerate(self.levels):

                stage1_uncalibrated[level][pipe] = float(
                    pred[j]
                )

        # Hardware adjustment is applied to Stage 1 pipeline predictions, not
        # to the frozen coefficient artifact. Stage 2 is then recomputed from
        # the adjusted Stage 1 matrix so the two-stage contract remains intact.
        stage1_adjustment = stage1_adjustment or {}
        unknown_adjustments = set(stage1_adjustment) - set(PIPES)
        if unknown_adjustments:
            raise ValueError(f"Unknown Stage1 hardware adjustment pipelines: {sorted(unknown_adjustments)}")
        stage1_out = {
            level: {
                pipe: stage1_uncalibrated[level][pipe] * float(stage1_adjustment.get(pipe, 1.0))
                for pipe in PIPES
            }
            for level in self.levels
        }
        for pipe in PIPES:
            factor = float(stage1_adjustment.get(pipe, 1.0))
            if not math.isfinite(factor) or factor <= 0:
                raise ValueError(f"Invalid Stage1 hardware adjustment for {pipe}: {factor!r}")

        stage1_matrix = np.asarray([
            [
                stage1_out[level][pipe]
                for pipe in PIPES
            ]
            for level in self.levels
        ])

        e2e = {}

        for level in self.levels:

            key = f"{scale}::{level}"

            spec = self.stage2_models[key]

            x = self._stage2_features(
                metadata,
                comm,
                stage1_matrix,
                spec["feature_names"]
            )

            mu = np.asarray(
                spec["feature_mean"],
                dtype=float
            )

            sd = np.asarray(
                spec["feature_sd"],
                dtype=float
            )

            coef = np.asarray(
                spec["coefficients"],
                dtype=float
            )

            if len(x) != len(mu):
                raise ValueError(
                    f"Stage2 dimension mismatch: {key}"
                )

            if len(coef) != len(x)+1:
                raise ValueError(
                    f"Stage2 coefficient mismatch: {key}"
                )

            eta = (
                coef[0]
                + np.dot(
                    (x-mu)/sd,
                    coef[1:]
                )
            )

            prediction = max(
                float(
                    np.expm1(
                        np.clip(eta, -10., 15.)
                    )
                ),
                0.
            )

            e2e[level] = prediction

        return {

            "case_id": str(
                metadata.get("case_id", "")
            ),

            "operator": self._operator(metadata),

            "node_scale": scale,

            "stage1": stage1_out,

            "stage1_uncalibrated": stage1_uncalibrated,

            "e2e": e2e,
        }
