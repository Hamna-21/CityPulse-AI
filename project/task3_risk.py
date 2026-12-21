"""Task 3: simulated data, learned Bayesian tables, exact and rejection inference."""
from itertools import product
import random


class DeliveryRisk:
    def __init__(self, causes, seed=370):
        self.causes = list(causes)
        if len(self.causes) != 2:
            raise ValueError("The instance must provide exactly two additional causes")
        self.nodes = ["weather", "rush_hour", "congestion", *self.causes, "delay"]
        self.parents = {"weather": [], "rush_hour": [], "congestion": ["weather", "rush_hour"],
                        self.causes[0]: [], self.causes[1]: [],
                        "delay": ["congestion", *self.causes]}
        self.rng = random.Random(seed)
        self.rows = []
        self.tables = {}

    def simulate(self, n=2000):
        rows = []
        for _ in range(n):
            weather = int(self.rng.random() < .28)
            rush = int(self.rng.random() < .42)
            extra = [int(self.rng.random() < p) for p in (.18, .14)]
            congestion = int(self.rng.random() < (.08 + .44 * weather + .48 * rush - .10 * weather * rush))
            delay = int(self.rng.random() < min(.95, .04 + .62 * congestion + .24 * extra[0] + .18 * extra[1]))
            rows.append(dict(weather=weather, rush_hour=rush, congestion=congestion,
                             **{self.causes[0]: extra[0], self.causes[1]: extra[1]}, delay=delay))
        self.rows = rows
        self.fit()
        return rows

    def fit(self, alpha=1.0):
        if not self.rows:
            raise ValueError("Call simulate before fitting tables")
        for node in self.nodes:
            ps = self.parents[node]
            keys = list(product((0, 1), repeat=len(ps))) if ps else [()]
            self.tables[node] = {}
            for key in keys:
                subset = [r for r in self.rows if all(r[p] == v for p, v in zip(ps, key))]
                # symmetric Laplace smoothing; each table row sums to one
                yes = sum(r[node] for r in subset)
                den = len(subset) + 2 * alpha
                self.tables[node][key] = ((len(subset) - yes + alpha) / den,
                                          (yes + alpha) / den)
        return self.tables

    def _prob(self, node, value, sample):
        key = tuple(sample[p] for p in self.parents[node])
        return self.tables[node][key][value]

    def sample(self):
        row = {}
        for node in self.nodes:
            row[node] = int(self.rng.random() < self._prob(node, 1, row))
        return row

    def exact(self, evidence, target="delay"):
        from pgmpy.models import DiscreteBayesianNetwork
        from pgmpy.factors.discrete import TabularCPD
        from pgmpy.inference import VariableElimination
        model = DiscreteBayesianNetwork([(p, n) for n, ps in self.parents.items() for p in ps])
        cpds = []
        for node in self.nodes:
            ps = self.parents[node]
            keys = list(product((0, 1), repeat=len(ps))) if ps else [()]
            values = [[self.tables[node][k][v] for k in keys] for v in (0, 1)]
            kwargs = {"variable": node, "variable_card": 2, "values": values}
            if ps:
                kwargs.update(evidence=ps, evidence_card=[2] * len(ps))
            cpds.append(TabularCPD(**kwargs))
        model.add_cpds(*cpds)
        if not model.check_model():
            raise ValueError("Learned Bayesian model is not normalized")
        factor = VariableElimination(model).query([target], evidence=evidence, show_progress=False)
        return float(factor.values[1])

    def rejection(self, evidence, n, target="delay"):
        accepted = hits = 0
        for _ in range(n):
            row = self.sample()
            if all(row[k] == v for k, v in evidence.items()):
                accepted += 1
                hits += row[target]
        return {"estimate": hits / accepted if accepted else None, "accepted": accepted,
                "rejected": n - accepted, "samples": n}

    def query_set(self):
        return [
            ("delay", {"weather": 1, "rush_hour": 1}),
            ("delay", {"congestion": 1}),
            (self.causes[0], {"delay": 1}),
            (self.causes[0], {"delay": 1, self.causes[1]: 1}),
        ]
