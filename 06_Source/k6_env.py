"""K=6 R3 environment. Actions and observations use float64 throughout."""
from decimal import Decimal, localcontext
from itertools import chain
from math import fsum
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml
from scipy.optimize import minimize


CONFIG = Path(__file__).resolve().parents[1] / "07_Configs/K6_R3_PARAMETER_TABLE.yaml"
MODES = ("strict", "weak", "projection", "direct")


class SearchDeadline(Exception):
    pass


class K6Env:
    def __init__(self, mechanism="strict", scenario="K6-R3-S0", fixed_split=False,
                 timing="nominal", config=CONFIG):
        if mechanism not in MODES or timing not in ("nominal", "profile"):
            raise ValueError("Unknown mechanism or timing mode")
        with open(config, encoding="utf-8-sig") as stream:
            spec = yaml.safe_load(stream)
        self.cfg = c = {r["id"]: r["value"] for r in spec["records"]}
        selected = next((item for item in spec["scenarios"] if item["id"] == scenario), None)
        if selected is None:
            raise ValueError("Unknown R3 scenario")
        self.mechanism, self.scenario, self.timing = mechanism, scenario, timing
        self.strict, self.fixed_split = mechanism == "strict", fixed_split
        self.pairs = np.asarray(selected["pairs"]) - 1
        self.K, self.N, self.dt = c["K"], c["N"], c["delta"]
        self.Lmax, self.Omax, self.Qmax = (np.array(c[f"{q}_max"]) for q in "LOQ")
        self.cL, self.cU = np.array(c["c_local"]), np.array(c["c_edge"])
        self.kL, self.kU = np.array(c["kappa_local"]), c["kappa_uav"]
        self.fmax, self.qmax = c["f_shared_max"], c["Q_shared_max"]
        self.scale = np.r_[c["pmax"], c["f_local_max"], [self.fmax] * 6, np.ones(6)]
        self.b, self.B, self.noise = c["b_slot"], c["group_bandwidth"], c["N0"] * c["group_bandwidth"]
        self.beta = c["fixed_beta_and_fallback"]
        self.order = np.argsort(self.cU, kind="stable")
        distance = np.linalg.norm(np.array(c["user_xyz"]) - c["uav_xyz"], axis=1)
        self.gbar = c["g_ref_1m"] * (c["reference_distance"] / distance) ** c["path_loss_exponent"]
        s = c["observer_scales"]
        self.observation_scale = np.repeat(
            [s[k] for k in ("t", "queues", "E_UE", "E_U", "arrivals", "gain", "last_batch", "Z")],
            [1, 18, 6, 1, 6, 6, 6, 1],
        )

    def reset(self, seed=None):
        c = self.cfg
        regime_seed, arrival_seed, gain_seed = np.random.SeedSequence(seed).spawn(3)
        self._regime_rng, self._arrival_rng, self._gain_rng = (
            np.random.default_rng(s) for s in (regime_seed, arrival_seed, gain_seed)
        )
        self.t = self.Z = 0
        self.L, self.O, self.Q = (np.full(6, x, dtype=float) for x in c["queues_initial"])
        self.h = np.full(6, c["last_upload_batch_initial"], dtype=float)
        self.E, self.Eu = np.array(c["E_user_initial"], dtype=float), float(c["E_uav_initial"])
        self._disclose()
        return self.observe(), {}

    def _disclose(self):
        c = self.cfg
        self.A = (np.array(c["arrival_base"]) * c["arrival_regime_factor"][self.Z]
                  * self._arrival_rng.uniform(*c["arrival_uniform_factor"], 6))
        self.g = (self.gbar * c["gain_regime_factor"][self.Z]
                  * self._gain_rng.uniform(*c["gain_uniform_factor"], 6))

    def observe(self):
        raw = np.r_[self.t, self.L, self.O, self.Q, self.E, self.Eu, self.A, self.g, self.h, self.Z]
        return raw / self.observation_scale

    @property
    def reserve(self):
        return (self.N - self.t) * self.b

    @property
    def final(self):
        return self.t == self.N - 1

    def _sic(self, p):
        priority = self.g * p if self.scenario == "K6-R3-S1-RX" else self.g
        return [sorted(pair, key=lambda i: (-priority[i], i)) for pair in self.pairs]

    def rates(self, p, order=None):
        received = self.g * p
        rates = np.zeros(6)
        for first, last in self._sic(p) if order is None else order:
            rates[first] = self.B * np.log1p(received[first] / (self.noise + received[last])) / np.log(2)
            rates[last] = self.B * np.log1p(received[last] / self.noise) / np.log(2)
        return rates

    def _edge_energy(self, f):
        return self.dt * self.kU * fsum(f) ** 3

    def _capacity(self, energy):
        budget = self.dt * self.fmax
        if self.kU:
            budget = min(budget, self.dt * np.cbrt(max(0, energy) / (self.dt * self.kU)))
        return budget

    def _allocate(self, upper, room, cycles):
        load = np.zeros(6)
        for i in self.order:
            load[i] = max(0, min(upper[i], room, cycles / self.cU[i]))
            room -= load[i]
            cycles -= load[i] * self.cU[i]
        return load

    def _services(self, x):
        p, fl, fu, beta = x.reshape(4, 6)
        local = np.minimum((1 - beta) * self.A, self.Lmax - self.L)
        offload = np.minimum(beta * self.A, self.Omax - self.O)
        return p, fl, fu, beta, local, offload, self.dt * fl / self.cL, self.dt * fu / self.cU

    def _margins(self, x, d, order=None, u_override=None):
        p, fl, fu, _, local, offload, ell, u = self._services(x)
        if u_override is not None:
            u = u_override
        q = self.Q - u + d
        edge = self._edge_energy(fu)
        margins = [
            (self.L + local - ell) / 1e6, (self.O + offload - d) / 1e6,
            (self.Q - u) / 1e6, (self.Qmax - q) / 1e6,
            [(self.qmax - fsum(q)) / 1e6, (self.fmax - fsum(fu)) / self.fmax],
            (self.dt * self.rates(p, order) - d) / 1e6,
            self.E - self.dt * (p + self.kL * fl ** 3),
            [self.Eu - self.reserve - edge],
        ]
        if self.strict:
            margins += [(u - self.h) / 1e6,
                        [(self.dt * self.fmax - fsum(self.cU * d)) / (self.dt * self.fmax),
                         self.Eu - self.reserve - edge - self._edge_energy(self.cU * d / self.dt)]]
        return np.concatenate(margins)

    def _precise(self, x, d, anchored, places):
        """Independent high-precision check of physical and rounded successor bounds."""
        def dec(value):
            return Decimal.from_float(float(value))

        def vector(values):
            return list(map(dec, values))

        with localcontext() as context:
            context.prec = places
            p, fl, fu, beta = map(vector, x.reshape(4, 6))
            L, O, Q, A, E, h, g = map(vector, (self.L, self.O, self.Q, self.A, self.E, self.h, self.g))
            Lmax, Omax, Qmax, cL, cU, kL = map(vector, (self.Lmax, self.Omax, self.Qmax, self.cL, self.cU, self.kL))
            d = vector(d)
            dt, B, kU, available = map(dec, (self.dt, self.B, self.kU, self.Eu))
            local = [min((1 - b) * a, cap - l) for b, a, cap, l in zip(beta, A, Lmax, L)]
            offload = [min(b * a, cap - o) for b, a, cap, o in zip(beta, A, Omax, O)]
            ell = [dt * f / c for f, c in zip(fl, cL)]
            fu = [c * m / dt if anchor else f for c, m, f, anchor in zip(cU, h, fu, anchored)]
            u = [m if anchor else dt * f / c for m, f, c, anchor in zip(h, fu, cU, anchored)]
            l_next = [l + a - v for l, a, v in zip(L, local, ell)]
            o_next = [o + a - v for o, a, v in zip(O, offload, d)]
            old = [q - v for q, v in zip(Q, u)]
            q_next = [q + v for q, v in zip(old, d)]
            e_used = [dt * (power + k * f ** 3) for power, k, f in zip(p, kL, fl)]
            e_next = [e - cost for e, cost in zip(E, e_used)]
            edge = dt * kU * sum(fu) ** 3
            eu_next = available - dec(self.b) - edge
            reserve_next = dec(self.reserve - self.b)
            next_cycles = sum(c * v for c, v in zip(cU, d))
            promised = dt * kU * (next_cycles / dt) ** 3 if self.strict else Decimal(0)
            noise = dec(self.cfg["N0"]) * B
            received = [gain * power for gain, power in zip(g, p)]
            key = received if self.scenario == "K6-R3-S1-RX" else g
            order = [sorted(pair, key=lambda i: (-key[i], i)) for pair in self.pairs]
            rates = [Decimal(0)] * 6
            for first, last in order:
                for i, interference in ((first, received[last]), (last, 0)):
                    if p[i]:
                        rates[i] = B * (1 + received[i] / (noise + interference)).ln() / Decimal(2).ln()

            rounded_q = [dec(float(v)) for v in q_next]
            margins = list(chain(
                l_next, o_next, old, (cap - q for cap, q in zip(Qmax, q_next)), (cap - q for cap, q in zip(Qmax, rounded_q)),
                (dt * rate - v for rate, v in zip(rates, d)), e_next,
                [dec(self.qmax) - sum(q_next), dec(self.qmax) - sum(rounded_q), dec(self.fmax) - sum(fu),
                 eu_next - reserve_next - promised, dec(float(eu_next)) - reserve_next - promised],
            ))
            if self.strict:
                margins.extend(v - m for v, m in zip(u, h))
                margins.append(dt * dec(self.fmax) - next_cycles)
            values = (local, offload, ell, u, l_next, o_next, q_next, e_used, e_next, rates)
            return margins, order, ([np.array(v, dtype=float) for v in values], float(edge), float(eu_next))

    def _certify(self, candidate, fallback=False):
        x = np.array(candidate, dtype=float, copy=True)
        if not np.all(np.isfinite(x)) or np.any(x < 0) or np.any(x > self.scale):
            return None, "bounds"
        p = x[:6]
        if self.final:
            p[:] = 0
        if self.fixed_split:
            x[18:] = self.beta
        fu = x[12:18]
        commitment_frequency = self.cU * self.h / self.dt
        anchored = np.full(6, fallback and self.strict)
        if self.strict:
            # Represent the batch equality in bit units. Decode/encode around zero
            # can perturb its equivalent frequency by a few machine units.
            anchored |= (self.h > 0) & (np.abs(fu - commitment_frequency) <= 8 * np.spacing(self.fmax))
            fu[anchored] = commitment_frequency[anchored]
        for _ in range(7):
            _, _, _, _, _, offload, _, u = self._services(x)
            u[anchored] = self.h[anchored]
            old = self.Q - u
            upper = np.minimum.reduce([self.O + offload, self.Qmax - old, self.dt * self.rates(p)])
            remaining = self.Eu - self.reserve - self._edge_energy(fu)
            cycles = self._capacity(remaining) if self.strict else np.inf
            d = self._allocate(upper, self.qmax - fsum(old), cycles)
            # The inner optimum often lands on a bound. Move inward by a few ULPs
            # before independently checking the actual represented load.
            for _ in range(8):
                d = np.nextafter(d, 0)
            inactive = (p > 0) & (d == 0)
            if not inactive.any():
                break
            p[inactive] = 0
        margins = self._margins(x, d, u_override=u)
        trigger = self.cfg["nominal_validation_trigger"]
        if not np.all(np.isfinite(margins)) or np.any(margins < -trigger):
            return None, "physical"
        # Inactive coordinates and fallback create exact equalities, so even an
        # ordinary admissible action commonly reaches this branch.
        low, order_low, _ = self._precise(x, d, anchored, 50)
        high, order_high, ledger = self._precise(x, d, anchored, 70)
        order = self._sic(p)
        if order_low != order or order_high != order:
            return None, "sic_order"
        if any(a < 0 or b < 0 or (b != 0 and b <= abs(a - b)) for a, b in zip(low, high)):
            return None, "boundary"
        values, edge, Eu_next = ledger
        local, offload, ell, u, L_next, O_next, Q_next, user_energy, E_next, rates = values
        beta = x[18:]
        reject_local = np.maximum(0, (1 - beta) * self.A - local)
        reject_offload = np.maximum(0, beta * self.A - offload)
        residual = L_next + O_next + Q_next - self.L - self.O - self.Q
        residual -= self.A - reject_local - reject_offload - ell - u
        if np.max(np.abs(residual)) / self.cfg["constraint_scales"]["queue_bit"] > trigger:
            return None, "conservation"
        return dict(action=x, d=d, ell=ell, u=u, L_next=L_next, O_next=O_next, Q_next=Q_next,
                    user_energy=user_energy, E_next=E_next, edge_energy=edge, Eu_next=Eu_next,
                    batch_frequency_anchored=anchored,
                    admission_local=local, admission_offload=offload, reject_local=reject_local,
                    reject_offload=reject_offload, rates=rates, sic=order, residual=residual), None

    def _distance(self, x, request):
        dims = 18 if self.fixed_split else 24
        return float(np.mean(((x[:dims] - request[:dims]) / self.scale[:dims]) ** 2))

    def _solve(self, seed, request, guard):
        order = self._sic(seed[:6])
        load_scale = self.cfg["reward_scale"]

        def objective(v):
            guard()
            return self._distance(v[:24] * self.scale, request)

        def constraints(v):
            guard()
            return self._margins(v[:24] * self.scale, v[24:] * load_scale, order=order)

        bounds = [(0, 0 if self.final and i < 6 else 1) for i in range(24)]
        if self.fixed_split:
            bounds[18:] = [(self.beta, self.beta)] * 6
        bounds += [(0, 0 if self.final else self.Qmax[i] / load_scale) for i in range(6)]
        return minimize(objective, np.r_[seed / self.scale, np.zeros(6)], method="SLSQP",
                        bounds=bounds, constraints={"type": "ineq", "fun": constraints},
                        options={k: self.cfg["slsqp_" + k] for k in ("ftol", "eps", "maxiter")})

    def _select(self, request, started):
        fallback = np.r_[np.zeros(12), self.cU * self.h / self.dt if self.strict else np.zeros(6),
                         np.full(6, self.beta)]
        accepted, reason = self._certify(fallback, fallback=True)
        if accepted is None:
            raise RuntimeError(f"Certified fallback unavailable at slot {self.t}: {reason}")
        anchor_ms = (perf_counter() - started) * 1000
        pool, events = [(1, accepted)], []
        timed_out = False
        profile = self.timing == "profile"

        def guard():
            if profile and (perf_counter() - started) * 1000 >= self.cfg["runtime_search_cutoff_ms"]:
                raise SearchDeadline

        def add(candidate, index, event):
            guard()
            decision, reason = self._certify(candidate)
            guard()
            events.append(dict(event, index=index, certified=decision is not None, rejection=reason))
            if decision is not None:
                pool.append((index, decision))

        try:
            add(request, 0, {"kind": "direct"})
            if self.mechanism != "direct":
                seeds = [request, fallback]
                for k in range(6):
                    point = fallback.copy()
                    if not self.final:
                        point[k] = 0.1 * self.scale[k]
                    if not self.fixed_split:
                        point[18 + k] = 1
                    seeds.append(point)
                seen = set()
                for index, seed in enumerate(seeds[:self.cfg["max_solver_starts"]], start=2):
                    if tuple(seed) in seen:
                        continue
                    seen.add(tuple(seed))
                    result = self._solve(seed, request, guard)
                    add(result.x[:24] * self.scale, index,
                        {"kind": "slsqp", "status": int(result.status), "success": bool(result.success),
                         "iterations": int(result.nit), "message": str(result.message)})
        except SearchDeadline:
            timed_out = True
            events.append({"kind": "search_deadline", "certified": False})
        except (FloatingPointError, ArithmeticError, ValueError, RuntimeError) as exc:
            events.append({"kind": "solver_failure", "message": str(exc), "certified": False})
        distances = {i: self._distance(item["action"], request) for i, item in pool}
        best = min(distances.values())
        if self.mechanism == "weak":
            near = [(i, item) for i, item in pool if distances[i] <= best + self.cfg["score_distance_band"]]
            scores = {}
            for i, item in near:
                capacity = self._capacity(item["Eu_next"] - (self.reserve - self.b))
                scores[i] = fsum(self._allocate(item["d"], np.inf, capacity)) / self.cfg["weak_score_scale"]
            index, chosen = min(near, key=lambda v: (-scores[v[0]], distances[v[0]], v[0]))
        else:
            index, chosen = min(pool, key=lambda v: (distances[v[0]], v[0]))
        elapsed_ms = (perf_counter() - started) * 1000
        if profile and elapsed_ms >= self.cfg["runtime_total_ms"]:
            index, chosen = 1, accepted
        return chosen, dict(candidate_index=index, distance=distances[index], certified_count=len(pool),
                            anchor_ms=anchor_ms, search_timeout=timed_out, events=events, fallback=index == 1)

    def step(self, action):
        started = perf_counter()
        if self.t >= self.N:
            raise RuntimeError("Episode ended; reset before step")
        z = np.asarray(action, dtype=float)
        if z.shape != (24,) or not np.all(np.isfinite(z)) or np.any(np.abs(z) > 1):
            raise ValueError("Expected 24 finite normalized coordinates in [-1, 1]")
        request = self.scale * (z + 1) / 2
        if self.fixed_split:
            request[18:] = self.beta
        mapping_started = perf_counter()
        decision, search = self._select(request, started)
        search["safety_mapping_ms"] = (perf_counter() - mapping_started) * 1000
        info = dict(decision, **search, t=self.t, Z=self.Z, A=self.A.copy(), g=self.g.copy(),
                    request_z=z.copy(), request=request, L=self.L.copy(), O=self.O.copy(),
                    Q=self.Q.copy(), E=self.E.copy(), Eu=self.Eu, h=self.h.copy(),
                    fulfilled=np.minimum(self.h, decision["u"]), old_edge=self.Q - decision["u"],
                    overhead_energy=self.b, reserve=self.reserve, reserve_next=self.reserve - self.b)
        info["completed_bit"] = fsum(chain(decision["ell"], decision["u"]))
        info["new_commitment_energy"] = (
            self._edge_energy(self.cU * decision["d"] / self.dt) if self.strict else 0.0
        )
        self.L, self.O, self.Q, self.E, self.h = (
            decision[k].copy() for k in ("L_next", "O_next", "Q_next", "E_next", "d")
        )
        self.Eu = decision["Eu_next"]
        self.t += 1
        terminated = self.t == self.N
        if terminated:
            self.A, self.g = np.zeros(6), np.zeros(6)
        else:
            self.Z = int(self._regime_rng.choice(2, p=self.cfg["regime_transition"][self.Z]))
            self._disclose()
        info["elapsed_ms"] = (perf_counter() - started) * 1000
        info["total_deadline_miss"] = self.timing == "profile" and info["elapsed_ms"] > self.cfg["runtime_total_ms"]
        return self.observe(), info["completed_bit"] / self.cfg["reward_scale"], terminated, False, info


