import numpy as np
import gate_lib as g

class Gate:
    def gate(self, fit, val, s):
        active = self.Y[fit].sum(0)>0
        q = self.case[val]
        assert q.min() >= 0
        raw = self.logp[q].copy()
        raw[:,~active] = g.MASKED_SCORE
        z = g.row_z(raw)
        p = s.astype(float)
        base = g.log_distribution(p/p.sum(1,keepdims=True), active)
        cr = g.threshold_for_first_swap(base,z)
        counts = np.bincount(self.case[fit]+1, minlength=len(self.logp)+1)[1:]
        unknown = np.zeros_like(counts)
        unknown[q] = self.X[val][:,self.X[fit].sum(0)==0].sum(1)
        shift = np.zeros(len(counts), np.float32)
        shift[q] = self.shift[val]
        profile = dict(count=counts,unknown=unknown)
        adj = []
        for shape in g.SHAPES[2:6]:
            a = g.lambda_vector(profile,q,shift,shape)
            strength = g.strength_at_budget(cr,a,(.22,.30),.26)
            adj.append(g.adjust(base,z,a,strength))
        return np.mean(adj,axis=0)
